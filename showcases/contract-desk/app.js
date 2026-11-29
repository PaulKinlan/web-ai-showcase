// Contract Desk Studio Controller (/showcases/contract-desk/, standalone PWA: contract.webai.show)
// Chains 3 audited on-device CPU WASM Web Workers off the main thread with zero duplicate runtimes:
//   1. Entity NER (65.77 MB q8 WASM):        ../../models/distilbert-ner/worker.js
//   2. Clause Risk NLI (87.25 MB q8 WASM):   ../../models/zero-shot-text/worker.js (terminate() release)
//   3. Extractive Clause Q&A (66.98 MB q8):  ../../models/distilbert-base-uncased-distilled-squad/worker.js
//
// Zero DOM access at module top level so Node unit tests can import StageWorkerClient,
// WORKER_URLS, isDisposedError, applyClauseHighlights, and registerContractDeskWebMcpTools cleanly.

import {
  aggregatePartiesAndJurisdictions,
  buildClauseHighlightSpans,
  buildClauseRiskMatrix,
  CLAUSE_RISK_LABELS,
  computeClausePosture,
  computeContractRiskScore,
  CONTRACT_PRESETS,
  DEFAULT_QA_MAX_ANSWER_LEN,
  DEFAULT_QA_QUESTIONS,
  DEFAULT_QA_TOPK,
  DEFAULT_RISK_THRESHOLD,
  DISCLAIMER_TEXT,
  formatContractAuditJson,
  formatContractRiskCsv,
  formatRedlineMemoMarkdown,
  getContractPresetById,
  mapNliClassProbabilities,
  MAX_UPLOAD_BYTES,
  parseContractUpload,
  RISK_POSTURE_MODES,
  scoreClauseQuestionRelevance,
  segmentContractClauses,
  segmentTextByHighlights,
  STAGE1_DTYPE,
  STAGE1_SIZE_MB,
  STAGE2_DTYPE,
  STAGE2_SIZE_MB,
  STAGE3_DTYPE,
  STAGE3_SIZE_MB,
} from "./contract-core.mjs";

export const WORKER_URLS = Object.freeze({
  stage1: new URL("../../models/distilbert-ner/worker.js", import.meta.url),
  stage2: new URL("../../models/zero-shot-text/worker.js", import.meta.url),
  stage3: new URL(
    "../../models/distilbert-base-uncased-distilled-squad/worker.js",
    import.meta.url,
  ),
});

function makeDisposedError(message) {
  const err = new Error(message || "Model released from memory");
  err.code = "DISPOSED";
  err.isDisposed = true;
  return err;
}

export function isDisposedError(err) {
  return Boolean(
    err && (err.isDisposed === true || err.code === "DISPOSED" || err.cancelledByEpoch === true),
  );
}

export function yieldToMain() {
  if (globalThis.scheduler && typeof globalThis.scheduler.yield === "function") {
    return globalThis.scheduler.yield();
  }
  return new Promise((resolve) => setTimeout(resolve, 0));
}

// ── Lifecycle-Safe FIFO Stage Worker Client ──────────────────────────────────

export class StageWorkerClient {
  constructor({
    label,
    workerUrl,
    workerFactory = null,
    resultTypes = ["result"],
    supportsDispose = true,
  }) {
    this.label = label;
    this.workerUrl = workerUrl;
    this._workerFactory = workerFactory;
    this._resultTypes = new Set(resultTypes);
    this._supportsDispose = Boolean(supportsDispose);
    this.worker = null;
    this.ready = false;
    this.readyInfo = null;
    this.disposeSeq = 0;
    this.onProgress = null;
    this._loading = false;
    this._loadWaiters = [];
    this._pending = new Map();
    this._queue = [];
    this._inFlight = null;
    this._id = 0;
  }

  _ensureWorker() {
    if (this.worker) return this.worker;
    const worker = this._workerFactory
      ? this._workerFactory(this.workerUrl)
      : new Worker(this.workerUrl, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this.disposeSeq += 1;
      this._teardown(worker, err, { sendDispose: false });
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data, worker);
    });
    worker.addEventListener("error", (e) => {
      e?.preventDefault?.();
      onFatal(new Error(e?.message || `${this.label} worker crashed or failed to start`));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error(`${this.label} worker sent an unreadable message`));
    });

    this.worker = worker;
    return worker;
  }

  _teardown(worker, err, { sendDispose = false } = {}) {
    if (this.worker === worker) this.worker = null;
    this.ready = false;
    this.readyInfo = null;
    this._loading = false;
    if (worker) {
      if (sendDispose && this._supportsDispose) {
        try {
          worker.postMessage({ type: "dispose" });
        } catch {
          // Worker already closing.
        }
      }
      try {
        worker.terminate();
      } catch {
        // Worker already terminated.
      }
    }
    this._rejectAll(err);
  }

  _rejectAll(err) {
    this._inFlight = null;
    const waiters = this._loadWaiters;
    this._loadWaiters = [];
    for (const w of waiters) w.reject(err);
    const pending = [...this._pending.values()];
    this._pending.clear();
    for (const p of pending) p.reject(err);
    const queued = this._queue;
    this._queue = [];
    for (const q of queued) q.reject(err);
  }

  _pumpQueue() {
    while (this._inFlight == null && this._queue.length > 0) {
      const job = this._queue.shift();
      if (!this.worker || !this.ready || job.worker !== this.worker) {
        job.reject(makeDisposedError(`${this.label} was released before job started`));
        continue;
      }
      this._inFlight = job.id;
      this._pending.set(job.id, job);
      try {
        job.worker.postMessage(job.payload);
        return;
      } catch (err) {
        this._pending.delete(job.id);
        if (this._inFlight === job.id) this._inFlight = null;
        job.reject(err instanceof Error ? err : new Error(String(err)));
      }
    }
  }

  _onMessage(msg, worker) {
    if (!msg || typeof msg !== "object" || this.worker !== worker) return;
    if (msg.type === "progress") {
      if (this._loading) this.onProgress?.(msg.p);
      return;
    }
    if (msg.type === "ready") {
      this.ready = true;
      this._loading = false;
      this.readyInfo = { ...msg, device: msg.device || "wasm" };
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      for (const w of waiters) w.resolve(this.readyInfo);
      this._pumpQueue();
      return;
    }
    if (this._resultTypes.has(msg.type)) {
      if (msg.id == null) return;
      const job = this._pending.get(msg.id);
      if (!job) return;
      this._pending.delete(msg.id);
      if (this._inFlight === msg.id) this._inFlight = null;
      job.resolve(msg);
      this._pumpQueue();
      return;
    }
    if (msg.type === "error") {
      const err = new Error(msg.message || `${this.label} worker error`);
      if (msg.id != null && this._pending.has(msg.id)) {
        const job = this._pending.get(msg.id);
        this._pending.delete(msg.id);
        if (this._inFlight === msg.id) this._inFlight = null;
        job.reject(err);
        this._pumpQueue();
      } else if (!this.ready || this._loadWaiters.length > 0) {
        this.disposeSeq += 1;
        this._teardown(worker, err, { sendDispose: false });
      } else if (this._inFlight != null && this._pending.has(this._inFlight)) {
        const job = this._pending.get(this._inFlight);
        this._pending.delete(this._inFlight);
        this._inFlight = null;
        job.reject(err);
        this._pumpQueue();
      } else {
        const firstKey = this._pending.keys().next().value;
        if (firstKey != null) {
          const job = this._pending.get(firstKey);
          this._pending.delete(firstKey);
          this._inFlight = null;
          job.reject(err);
          this._pumpQueue();
        }
      }
    }
  }

  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) {
      return Promise.resolve(this.readyInfo || { device: "wasm" });
    }
    const worker = this._ensureWorker();
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (this._loadWaiters.length === 1 && !this._loading) {
        this._loading = true;
        try {
          worker.postMessage({ type: "load" });
        } catch (err) {
          this.disposeSeq += 1;
          this._teardown(worker, err instanceof Error ? err : new Error(String(err)), {
            sendDispose: false,
          });
        }
      }
    });
  }

  request(type, payload = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(makeDisposedError(`${this.label} is not initialised yet.`));
    }
    const worker = this.worker;
    const id = ++this._id;
    const msg = { ...payload, type, id };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, worker, payload: msg, resolve, reject });
      this._pumpQueue();
    });
  }

  dispose(reason = "Model released from memory") {
    this.disposeSeq += 1;
    const w = this.worker;
    this._teardown(w, makeDisposedError(reason), { sendDispose: this._supportsDispose });
  }
}

// ── CSS Custom Highlight API + Accessible <mark> DOM Fallback ────────────────

export const HIGHLIGHT_NAMES = Object.freeze([
  "cd-ner-org",
  "cd-ner-per",
  "cd-ner-loc",
  "cd-ner-misc",
  "cd-qa-answer",
]);

export function supportsCustomHighlights(
  cssObj = globalThis.CSS,
  HighlightCtor = globalThis.Highlight,
) {
  return Boolean(
    cssObj &&
      cssObj.highlights &&
      typeof cssObj.highlights.set === "function" &&
      typeof cssObj.highlights.delete === "function" &&
      typeof HighlightCtor === "function" &&
      typeof globalThis.Range === "function",
  );
}

export function applyClauseHighlights(
  surfaceEl,
  clauseText,
  highlightSpans,
  {
    preferCustomHighlights = true,
    cssObj = globalThis.CSS,
    HighlightCtor = globalThis.Highlight,
    doc = globalThis.document,
  } = {},
) {
  if (!surfaceEl || !doc) return { mode: "none", rangeCount: 0 };
  const text = String(clauseText ?? "");
  const spans = Array.isArray(highlightSpans) ? highlightSpans : [];

  if (cssObj?.highlights && typeof cssObj.highlights.delete === "function") {
    for (const key of HIGHLIGHT_NAMES) {
      cssObj.highlights.delete(key);
    }
  }

  if (preferCustomHighlights && supportsCustomHighlights(cssObj, HighlightCtor)) {
    surfaceEl.textContent = text;
    if (!spans.length || !text.length) {
      return { mode: "css-highlights", rangeCount: 0 };
    }

    const walker = doc.createTreeWalker(surfaceEl, 4); // NodeFilter.SHOW_TEXT = 4
    const textNodes = [];
    let cur = walker.nextNode();
    let offset = 0;
    while (cur) {
      const len = cur.nodeValue ? cur.nodeValue.length : 0;
      textNodes.push({ node: cur, start: offset, end: offset + len });
      offset += len;
      cur = walker.nextNode();
    }

    const byKind = new Map();
    let rangeCount = 0;
    for (const sp of spans) {
      const startInfo = textNodes.find((n) => sp.start >= n.start && sp.start < n.end);
      const endInfo = textNodes.find((n) => sp.end > n.start && sp.end <= n.end);
      if (!startInfo || !endInfo) continue;
      const range = new Range();
      range.setStart(startInfo.node, sp.start - startInfo.start);
      range.setEnd(endInfo.node, sp.end - endInfo.start);
      const key = `cd-${sp.kind}`;
      if (!byKind.has(key)) byKind.set(key, []);
      byKind.get(key).push(range);
      rangeCount += 1;
    }

    for (const [key, ranges] of byKind.entries()) {
      const hl = new HighlightCtor(...ranges);
      hl.priority = key === "cd-qa-answer" ? 2 : 1;
      cssObj.highlights.set(key, hl);
    }
    return { mode: "css-highlights", rangeCount };
  }

  // Accessible <mark> DOM fallback using pure TextNode + <mark> nodes (no HTML string assignment).
  const segments = segmentTextByHighlights(text, spans);
  const nodes = segments.map((seg) => {
    if (!seg.kind) return doc.createTextNode(seg.text);
    const mark = doc.createElement("mark");
    mark.className = `cd-mark cd-mark-${seg.kind}`;
    mark.setAttribute("data-highlight-kind", seg.kind);
    if (seg.category) mark.setAttribute("aria-label", `${seg.category}: ${seg.text}`);
    mark.textContent = seg.text;
    return mark;
  });
  surfaceEl.replaceChildren(...nodes);
  return {
    mode: "mark-fallback",
    rangeCount: segments.filter((s) => Boolean(s.kind)).length,
  };
}

// ── WebMCP Progressive Registration (2-Arg registerTool + AbortController) ───

export function registerContractDeskWebMcpTools(
  api,
  { doc = globalThis.document, nav = globalThis.navigator, controller = null } = {},
) {
  const mc = doc?.modelContext || nav?.modelContext;
  if (!mc || typeof mc.registerTool !== "function") {
    return { registered: [], cleanup: () => {} };
  }
  const ac = controller || new AbortController();
  const signal = ac.signal;
  const toolDefs = [
    {
      name: "contract_desk_get_snapshot",
      description:
        "Return the current Contract Desk audit summary, Risk Score (0-100), Clause x Risk Matrix, extracted parties & jurisdictions, and latest extractive Q&A finding.",
      inputSchema: { type: "object", properties: {} },
      annotations: { readOnlyHint: true },
      execute: async () => api.getSnapshot(),
    },
    {
      name: "contract_desk_select_preset",
      description:
        "Load one of the 4 contract presets (saas-msa, mutual-nda, enterprise-dpa, creator-license).",
      inputSchema: {
        type: "object",
        properties: {
          presetId: {
            type: "string",
            enum: ["saas-msa", "mutual-nda", "enterprise-dpa", "creator-license"],
          },
        },
        required: ["presetId"],
      },
      execute: async ({ presetId } = {}) => api.selectPreset(presetId),
    },
    {
      name: "contract_desk_select_clause",
      description: "Inspect a specific segmented clause by 1-based clause index.",
      inputSchema: {
        type: "object",
        properties: {
          clauseIndex: { type: "number" },
        },
        required: ["clauseIndex"],
      },
      execute: async ({ clauseIndex } = {}) => api.selectClause(clauseIndex),
    },
    {
      name: "contract_desk_ask_question",
      description:
        "Run Stage 3 DistilBERT SQuAD extractive due-diligence Q&A across the selected clause or all contract clauses.",
      inputSchema: {
        type: "object",
        properties: {
          question: { type: "string" },
          scope: { type: "string", enum: ["selected", "all-clauses"] },
        },
        required: ["question"],
      },
      execute: async ({ question, scope } = {}) => api.askQuestion(question, scope),
    },
    {
      name: "contract_desk_export",
      description:
        "Build a local export from Contract Desk: Negotiation Redline Memo (.md), OWASP formula-safe Risk Matrix (.csv), or JSON telemetry snapshot (.json).",
      inputSchema: {
        type: "object",
        properties: {
          kind: { type: "string", enum: ["md", "csv", "json"] },
        },
        required: ["kind"],
      },
      annotations: { readOnlyHint: true },
      execute: async ({ kind } = {}) => api.buildExport(kind),
    },
  ];

  const registered = [];
  for (const def of toolDefs) {
    try {
      mc.registerTool(def, { signal });
      registered.push(def.name);
    } catch {
      // Progressive enhancement: ignore unsupported signature or duplicate name.
    }
  }

  let cleaned = false;
  const cleanup = () => {
    if (cleaned) return;
    cleaned = true;
    try {
      if (!ac.signal.aborted) ac.abort();
    } catch {
      // Ignore abort errors.
    }
    if (typeof mc.unregisterTool === "function") {
      for (const name of registered) {
        try {
          mc.unregisterTool(name);
        } catch {
          // Ignore unregister errors.
        }
      }
    }
  };
  signal.addEventListener("abort", cleanup, { once: true });
  return { registered, controller: ac, cleanup };
}

// ── DOM & Blob Helpers (Pure DOM Nodes, Tracked Blob Cleanup) ───────────────

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === undefined || v === null || v === false) continue;
    if (k === "class") node.className = String(v);
    else if (k === "textContent") node.textContent = String(v);
    else if (k === "hidden") node.hidden = Boolean(v);
    else if (k === "disabled") node.disabled = Boolean(v);
    else if (k.startsWith("data-")) node.setAttribute(k, String(v));
    else node.setAttribute(k, v === true ? "" : String(v));
  }
  for (const child of children) {
    if (child === undefined || child === null || child === false) continue;
    node.append(typeof child === "string" ? document.createTextNode(child) : child);
  }
  return node;
}

const pendingBlobUrls = new Set();

function triggerBlobDownload(filename, content, mimeType) {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  pendingBlobUrls.add(url);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.rel = "noopener";
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => {
    URL.revokeObjectURL(url);
    pendingBlobUrls.delete(url);
  }, 60_000);
}

function revokePendingDownloads() {
  for (const url of pendingBlobUrls) {
    try {
      URL.revokeObjectURL(url);
    } catch {
      // Ignore revoke errors.
    }
  }
  pendingBlobUrls.clear();
}

function hasFileTransfer(ev) {
  const dt = ev.dataTransfer;
  if (!dt) return false;
  const types = dt.types;
  if (types && typeof types.includes === "function") return types.includes("Files");
  if (types && typeof types.contains === "function") return types.contains("Files");
  return Boolean(dt.files && dt.files.length > 0);
}

// ── Main Studio Initialiser ──────────────────────────────────────────────────

export function initContractDesk({ createModelLoader, createModelPack, initStudioBar = null }) {
  const $ = (id) => document.getElementById(id);

  const shell = initStudioBar ? initStudioBar() : { isStandalone: false };
  if (shell?.isStandalone) {
    const back = $("studioBack");
    if (back) back.href = "https://webai.show/showcases/";
  }

  const presetRow = $("presetRow");
  const contractFileInput = $("contractFileInput");
  const workspaceFrame = $("workspaceFrame");
  const statusEl = $("deskStatus");
  const batchProgressEl = $("batchProgress");
  const sourceMetaPill = $("sourceMetaPill");

  const thresholdDial = $("thresholdDial");
  const thresholdValuePill = $("thresholdValuePill");
  const postureChips = $("postureChips");
  const riskFilterSelect = $("riskFilterSelect");
  const auditBtn = $("auditBtn");
  const cancelBtn = $("cancelBtn");

  const diagClausesEl = $("diagClauses");
  const diagRiskEl = $("diagRisk");
  const diagEntitiesEl = $("diagEntities");
  const diagTimingEl = $("diagTiming");
  const diagQaEl = $("diagQa");

  const postureHeadlineEl = $("postureHeadline");
  const postureBadgeEl = $("postureBadge");
  const postureTrackFillEl = $("postureTrackFill");
  const matrixSummaryEl = $("matrixSummary");
  const matrixBody = $("matrixBody");

  const entitySummaryEl = $("entitySummary");
  const entityMapEl = $("entityMap");

  const inspectorHeadingEl = $("inspectorHeading");
  const inspectorScorePill = $("inspectorScorePill");
  const clauseOutlineStrip = $("clauseOutlineStrip");
  const clauseFolioEl = $("clauseFolio");
  const highlightModeToggle = $("highlightModeToggle");
  const highlightModePill = $("highlightModePill");
  const clauseHighlightSurface = $("clauseHighlightSurface");
  const inspectorNliBars = $("inspectorNliBars");
  const inspectorRedlines = $("inspectorRedlines");

  const rawContractEditor = $("rawContractEditor");
  const applyContractBtn = $("applyContractBtn");

  const quickQuestionsEl = $("quickQuestions");
  const qaForm = $("qaForm");
  const qaInput = $("qaInput");
  const qaAskSelectedBtn = $("qaAskSelectedBtn");
  const qaAskAllBtn = $("qaAskAllBtn");
  const qaBatchBtn = $("qaBatchBtn");
  const qaVerdictCard = $("qaVerdictCard");
  const qaAnswerText = $("qaAnswerText");
  const qaMetricsMeta = $("qaMetricsMeta");
  const qaFindingsSummary = $("qaFindingsSummary");
  const qaFindingsBody = $("qaFindingsBody");

  const copyMemoBtn = $("copyMemoBtn");
  const exportMdBtn = $("exportMdBtn");
  const exportCsvBtn = $("exportCsvBtn");
  const exportJsonBtn = $("exportJsonBtn");
  const disclaimerText = $("disclaimerText");

  const clients = {
    stage1: new StageWorkerClient({
      label: "Stage 1 · Entity NER (DistilBERT-NER)",
      workerUrl: WORKER_URLS.stage1,
      resultTypes: ["result", "batchResult"],
      supportsDispose: true,
    }),
    stage2: new StageWorkerClient({
      label: "Stage 2 · Clause Risk NLI (DeBERTa-v3)",
      workerUrl: WORKER_URLS.stage2,
      resultTypes: ["result"],
      supportsDispose: false,
    }),
    stage3: new StageWorkerClient({
      label: "Stage 3 · Clause Q&A (DistilBERT SQuAD)",
      workerUrl: WORKER_URLS.stage3,
      resultTypes: ["result"],
      supportsDispose: true,
    }),
  };

  const STAGE_LABELS = {
    stage1: "Entity NER (DistilBERT-NER)",
    stage2: "Clause Risk NLI (DeBERTa-v3)",
    stage3: "Clause Q&A (DistilBERT SQuAD)",
  };

  let s1ReleasedAt = -Infinity;
  let s2ReleasedAt = -Infinity;
  let s3ReleasedAt = -Infinity;

  const state = {
    presetId: CONTRACT_PRESETS[0].id,
    contractTitle: CONTRACT_PRESETS[0].label,
    fileName: CONTRACT_PRESETS[0].fileName,
    rawText: CONTRACT_PRESETS[0].rawText,
    format: "txt",
    hasInputError: false,
    inputErrorMsg: null,
    readingFile: false,

    clauses: [],
    selectedClauseId: null,
    threshold: DEFAULT_RISK_THRESHOLD,
    riskFilterLabel: "all",
    preferCustomHighlights: supportsCustomHighlights(),

    activeQuestion: DEFAULT_QA_QUESTIONS[0].question,
    activeQaResult: null,
    qaFindings: [],

    uploadSeq: 0,
    batchSeq: 0,
    qaSeq: 0,
    sourceVersion: 0,
    busy: { batch: false, qa: false },

    ready: { stage1: false, stage2: false, stage3: false },
    stageSnap: { stage1: null, stage2: null, stage3: null },
    stageInfo: { stage1: null, stage2: null, stage3: null },
    timings: { stage1Ms: null, stage2Ms: null, stage3Ms: null },
    packing: false,
    autoRunTimer: null,
  };

  const loaders = {};
  let packBar = null;

  disclaimerText.textContent = DISCLAIMER_TEXT;
  qaInput.value = state.activeQuestion;
  thresholdDial.value = state.threshold.toFixed(2);
  highlightModeToggle.checked = state.preferCustomHighlights;
  highlightModeToggle.disabled = !supportsCustomHighlights();

  function anyStageReady() {
    return state.ready.stage1 || state.ready.stage2 || state.ready.stage3;
  }

  function anyBusy() {
    return state.busy.batch || state.busy.qa;
  }

  function setStatus(text, tone = "neutral") {
    if (state.hasInputError && tone !== "err") {
      statusEl.textContent = state.inputErrorMsg || "Invalid contract input.";
      statusEl.classList.toggle("ok", false);
      statusEl.classList.toggle("err", true);
      return;
    }
    statusEl.textContent = text;
    statusEl.classList.toggle("ok", tone === "ok");
    statusEl.classList.toggle("err", tone === "err");
  }

  function setBatchProgress(done, total) {
    if (!total || done >= total) {
      batchProgressEl.hidden = true;
      batchProgressEl.value = 0;
      batchProgressEl.max = 100;
      return;
    }
    batchProgressEl.hidden = false;
    batchProgressEl.max = total;
    batchProgressEl.value = done;
  }

  function getSelectedClause() {
    return state.clauses.find((c) => c.id === state.selectedClauseId) || state.clauses[0] || null;
  }

  function syncControls() {
    const validDoc = !state.hasInputError && !state.readingFile && state.clauses.length > 0;
    const busyNow = anyBusy();
    const auditReady = state.ready.stage1 || state.ready.stage2;
    const packSnap = packBar?.getSnapshot?.() || null;
    const packState = packSnap?.state || "idle";

    if (auditReady) {
      auditBtn.textContent = state.busy.batch ? "Auditing…" : "Audit Clauses";
      auditBtn.disabled = !validDoc || busyNow;
    } else if (packState === "busy" || state.packing) {
      const pct = packSnap?.progress?.percent;
      auditBtn.textContent = Number.isFinite(pct) ? `Downloading… ${pct}%` : "Loading models…";
      auditBtn.disabled = true;
    } else if (packState === "unsupported") {
      auditBtn.textContent = "Unsupported device";
      auditBtn.disabled = true;
    } else {
      const kind = packSnap?.primaryAction?.kind;
      if (kind === "load") auditBtn.textContent = "Load & Audit";
      else if (kind === "retry") auditBtn.textContent = "Retry & Audit";
      else {
        auditBtn.textContent = `Download & Audit (~${
          Math.round(STAGE1_SIZE_MB + STAGE2_SIZE_MB + STAGE3_SIZE_MB)
        } MB)`;
      }
      auditBtn.disabled = !validDoc || busyNow;
    }

    cancelBtn.disabled = !busyNow;
    cancelBtn.hidden = !busyNow;

    const hasQ = Boolean(qaInput.value.trim());
    qaAskSelectedBtn.disabled = !validDoc || !state.ready.stage3 || busyNow || !hasQ;
    qaAskAllBtn.disabled = !validDoc || !state.ready.stage3 || busyNow || !hasQ;
    qaBatchBtn.disabled = !validDoc || !state.ready.stage3 || busyNow;

    copyMemoBtn.disabled = !validDoc;
    exportMdBtn.disabled = !validDoc;
    exportCsvBtn.disabled = !validDoc;
    exportJsonBtn.disabled = !validDoc;

    thresholdValuePill.textContent = `τ = ${state.threshold.toFixed(2)}`;
    for (const btn of postureChips.querySelectorAll("button[data-threshold]")) {
      const val = Number(btn.dataset.threshold);
      btn.setAttribute("aria-pressed", String(Math.abs(val - state.threshold) < 0.001));
    }
    for (const btn of presetRow.querySelectorAll("button[data-preset-id]")) {
      btn.setAttribute("aria-pressed", String(btn.dataset.presetId === state.presetId));
    }
    for (const btn of quickQuestionsEl.querySelectorAll("button[data-question]")) {
      btn.setAttribute("aria-pressed", String(btn.dataset.question === qaInput.value.trim()));
    }
  }

  function renderDiagnostics() {
    const valid = !state.hasInputError && state.clauses.length > 0;
    diagClausesEl.textContent = valid
      ? `${state.clauses.length} clauses · ${state.format.toUpperCase()}`
      : "0";

    const risk = computeContractRiskScore(state.clauses, state.threshold);
    if (risk.ready) {
      diagRiskEl.textContent = `${risk.score}/100 · ${risk.flaggedCells} flags`;
      diagRiskEl.className = risk.tier === "high"
        ? "bad"
        : risk.tier === "elevated"
        ? "warn"
        : "good";
      postureHeadlineEl.textContent = `Contract Risk Posture: ${risk.score}/100`;
      postureBadgeEl.textContent = `${risk.label} · ${risk.highRiskClauses} high-risk`;
      postureTrackFillEl.style.inlineSize = `${Math.max(4, risk.score)}%`;
      postureTrackFillEl.dataset.tier = risk.tier;
    } else {
      diagRiskEl.textContent = "–";
      diagRiskEl.className = "";
      postureHeadlineEl.textContent = "Contract Risk Posture: Awaiting Audit";
      postureBadgeEl.textContent = `Threshold τ = ${state.threshold.toFixed(2)}`;
      postureTrackFillEl.style.inlineSize = "0%";
      postureTrackFillEl.dataset.tier = "guarded";
    }

    const ent = aggregatePartiesAndJurisdictions(state.clauses);
    if (ent.totalUnique > 0) {
      diagEntitiesEl.textContent =
        `${ent.orgs.length} org · ${ent.locations.length} loc · ${ent.people.length} per`;
    } else {
      diagEntitiesEl.textContent = state.clauses.some((c) => c.entities) ? "0 above 0.55" : "–";
    }

    const tParts = [];
    if (state.timings.stage1Ms != null) tParts.push(`S1 ${state.timings.stage1Ms} ms`);
    if (state.timings.stage2Ms != null) tParts.push(`S2 ${state.timings.stage2Ms} ms`);
    if (state.timings.stage3Ms != null) tParts.push(`S3 ${state.timings.stage3Ms} ms`);
    if (risk.ready || state.clauses.some((c) => c.entities || c.qa)) {
      tParts.push(`${risk.nanTotal} NaN`);
    }
    diagTimingEl.textContent = tParts.length ? tParts.join(" · ") : "–";

    diagQaEl.textContent = state.qaFindings.length
      ? `${state.qaFindings.length} answered`
      : state.activeQaResult
      ? "1 answered"
      : "–";
  }

  function renderMatrix() {
    if (state.hasInputError || !state.clauses.length) {
      matrixSummaryEl.textContent = state.hasInputError ? "Invalid input" : "0 clauses";
      matrixBody.replaceChildren(
        el(
          "tr",
          {},
          el("td", {
            colspan: "9",
            class: "cd-empty-msg",
            textContent: state.hasInputError
              ? state.inputErrorMsg || "Unable to parse contract."
              : "Select a contract preset or upload a local file.",
          }),
        ),
      );
      return;
    }

    const matrix = buildClauseRiskMatrix(state.clauses, state.threshold);
    matrixSummaryEl.textContent =
      `${matrix.scoredCount}/${matrix.totalClauses} clauses audited · τ = ${
        state.threshold.toFixed(2)
      }`;

    const filterLabel = state.riskFilterLabel;
    const filteredRows = filterLabel && filterLabel !== "all"
      ? matrix.rows.filter((r) => {
        if (!r.posture) return true;
        if (filterLabel === "flagged-only") return r.posture.flaggedCount > 0;
        return (r.posture.scoreByLabel[filterLabel] ?? 0) >= state.threshold;
      })
      : matrix.rows;

    if (!filteredRows.length) {
      matrixBody.replaceChildren(
        el(
          "tr",
          {},
          el("td", {
            colspan: "9",
            class: "cd-empty-msg",
            textContent: `No clauses exceed τ = ${
              state.threshold.toFixed(2)
            } for "${filterLabel}". Lower the threshold dial or choose "All clauses".`,
          }),
        ),
      );
      return;
    }

    const rows = filteredRows.map((r) => {
      const isSelected = r.clauseId === state.selectedClauseId;
      const clauseBtn = el("button", {
        type: "button",
        class: "secondary cd-matrix-clause-btn",
        "aria-pressed": String(isSelected),
        title: `${r.clauseNumber} ${r.heading}`,
        textContent: `${r.clauseNumber} ${
          r.heading.length > 18 ? `${r.heading.slice(0, 17)}…` : r.heading
        }`,
      });
      clauseBtn.addEventListener("click", () => {
        state.selectedClauseId = r.clauseId;
        renderMatrix();
        renderInspector();
      });

      const riskCells = CLAUSE_RISK_LABELS.map((lbl) => {
        if (!r.posture) {
          const pendingText = r.status === "cancelled" ? "–" : r.status === "running" ? "…" : "·";
          const cellBtn = el("button", {
            type: "button",
            class: "secondary cd-matrix-cell tone-muted",
            "aria-label": `${r.clauseNumber} ${lbl}: ${r.status}`,
            textContent: pendingText,
          });
          cellBtn.addEventListener("click", () => {
            state.selectedClauseId = r.clauseId;
            renderMatrix();
            renderInspector();
          });
          return el("td", {}, cellBtn);
        }

        const score = r.posture.scoreByLabel[lbl] ?? 0;
        const pct = Math.round(score * 100);
        const tone = score >= state.threshold
          ? "bad"
          : score >= Math.max(0.2, state.threshold - 0.16)
          ? "warn"
          : "good";
        const pressed = isSelected && state.riskFilterLabel === lbl;
        const cellBtn = el("button", {
          type: "button",
          class: `secondary cd-matrix-cell tone-${tone}`,
          "aria-pressed": String(pressed),
          "aria-label": `${r.clauseNumber} ${lbl}: ${pct}%`,
          textContent: `${pct}%`,
        });
        cellBtn.addEventListener("click", () => {
          state.selectedClauseId = r.clauseId;
          renderMatrix();
          renderInspector();
        });
        return el("td", {}, cellBtn);
      });

      const scoreBadge = r.posture
        ? el("span", {
          class: `cd-mono ${
            r.posture.tier === "high" ? "bad" : r.posture.tier === "elevated" ? "warn" : "good"
          }`,
          textContent: `${r.posture.clauseRiskScore}`,
        })
        : el("span", {
          class: "cd-mono muted",
          textContent: r.status === "cancelled" ? "Stop" : "–",
        });

      return el(
        "tr",
        { "data-selected": String(isSelected), "data-clause-id": r.clauseId },
        el("th", { scope: "row" }, clauseBtn),
        ...riskCells,
        el("td", {}, scoreBadge),
      );
    });

    matrixBody.replaceChildren(...rows);
  }

  function renderEntityMap() {
    const ent = aggregatePartiesAndJurisdictions(state.clauses);
    if (!ent.all.length) {
      const anyNer = state.clauses.some((c) => Boolean(c.entities));
      entitySummaryEl.textContent = anyNer ? "0 entities" : "Awaiting Stage 1 NER";
      entityMapEl.replaceChildren(
        el("p", {
          class: "cd-empty-msg",
          textContent: anyNer
            ? "No ORG, PER, LOC, or MISC entities crossed 0.55 confidence."
            : "Load & audit with Stage 1 (DistilBERT-NER) to map contracting parties and jurisdictions.",
        }),
      );
      return;
    }

    entitySummaryEl.textContent = `${ent.totalUnique} unique · ${ent.totalMentions} mentions`;
    entityMapEl.replaceChildren(
      ...ent.all.map((item) => {
        const btn = el(
          "button",
          {
            type: "button",
            class: "secondary cd-entity-chip",
            "data-entity-type": item.type,
            title: `Jump to ${item.clauseNumbers.join(", ")} (max ${
              (item.maxScore * 100).toFixed(0)
            }%)`,
          },
          el("span", { class: "cd-entity-tag", textContent: item.type }),
          el("span", { textContent: item.text }),
          el("span", {
            class: "cd-mono muted",
            textContent: `${item.clauseNumbers[0]}`,
          }),
        );
        btn.addEventListener("click", () => {
          if (item.clauseIds[0]) {
            state.selectedClauseId = item.clauseIds[0];
            renderMatrix();
            renderInspector();
          }
        });
        return btn;
      }),
    );
  }

  function renderClauseOutline() {
    if (!clauseOutlineStrip) return;
    if (state.hasInputError || !state.clauses.length) {
      clauseOutlineStrip.replaceChildren();
      return;
    }
    clauseOutlineStrip.replaceChildren(
      ...state.clauses.map((c) => {
        const posture = c.risk?.scored
          ? computeClausePosture(c.risk.scored, state.threshold)
          : null;
        const tier = posture ? posture.tier : "pending";
        const isSelected = c.id === state.selectedClauseId;
        const btn = el(
          "button",
          {
            type: "button",
            class: "cd-outline-btn",
            "data-tier": tier,
            "aria-pressed": String(isSelected),
            title: `${c.clauseNumber} ${c.heading}`,
          },
          el("span", { class: "cd-outline-num", textContent: c.clauseNumber }),
          el("span", {
            class: "cd-outline-title",
            textContent: c.heading.length > 20 ? `${c.heading.slice(0, 19)}…` : c.heading,
          }),
        );
        btn.addEventListener("click", () => {
          state.selectedClauseId = c.id;
          renderMatrix();
          renderInspector();
        });
        return btn;
      }),
    );
  }

  function renderInspector() {
    renderClauseOutline();
    const clause = getSelectedClause();
    if (!clause || state.hasInputError) {
      if (clauseFolioEl) clauseFolioEl.dataset.tier = "pending";
      inspectorHeadingEl.textContent = "Clause Reader & Redline Sheet";
      inspectorScorePill.textContent = "No clause selected";
      highlightModePill.textContent = "Highlight: idle";
      clauseHighlightSurface.textContent = state.hasInputError
        ? state.inputErrorMsg || "Invalid contract input."
        : "Select an agreement or upload a file to inspect clauses.";
      inspectorNliBars.replaceChildren();
      inspectorRedlines.replaceChildren();
      return;
    }

    inspectorHeadingEl.textContent = `${clause.clauseNumber} · ${clause.heading}`;
    const posture = clause.risk?.scored
      ? computeClausePosture(clause.risk.scored, state.threshold)
      : null;

    if (clauseFolioEl) {
      clauseFolioEl.dataset.tier = posture ? posture.tier : "pending";
    }

    if (posture) {
      inspectorScorePill.textContent =
        `Risk ${posture.clauseRiskScore}/100 · ${posture.flaggedCount} flagged`;
    } else if (clause.riskStatus === "cancelled") {
      inspectorScorePill.textContent = "Cancelled — partial";
    } else {
      inspectorScorePill.textContent = `${clause.wordCount} words · Not audited yet`;
    }

    const entitySpans = clause.entities?.spans || [];
    const qaSpan = clause.qa && clause.qa.located && clause.qa.end > clause.qa.start
      ? { start: clause.qa.start, end: clause.qa.end, score: clause.qa.score }
      : null;
    const highlightSpans = buildClauseHighlightSpans(clause.text, entitySpans, qaSpan);

    const hlRes = applyClauseHighlights(clauseHighlightSurface, clause.text, highlightSpans, {
      preferCustomHighlights: state.preferCustomHighlights,
    });
    highlightModePill.textContent = `${hlRes.rangeCount} highlight${
      hlRes.rangeCount === 1 ? "" : "s"
    }`;

    if (posture) {
      const sorted = [...posture.entries].sort((a, b) => b.score - a.score);
      inspectorNliBars.replaceChildren(
        ...sorted.map((item) => {
          const pct = Math.round(item.score * 100);
          const fillClass = item.flagged
            ? "cd-nli-bar-fill is-flagged"
            : item.score < 0.25
            ? "cd-nli-bar-fill is-low"
            : "cd-nli-bar-fill";
          return el(
            "div",
            { class: "cd-nli-row" },
            el("span", { class: "cd-nli-row-label", textContent: item.label }),
            el(
              "div",
              { class: "cd-nli-bar-track", role: "presentation" },
              el("div", { class: fillClass, style: `inline-size:${pct}%` }),
            ),
            el("span", { class: "cd-nli-row-score", textContent: `${pct}%` }),
          );
        }),
      );

      if (posture.flagged.length) {
        inspectorRedlines.replaceChildren(
          ...posture.flagged.map((f) =>
            el(
              "li",
              {},
              el("strong", { textContent: `${f.label} (${(f.score * 100).toFixed(0)}%): ` }),
              el("span", { textContent: f.redlineHint }),
            )
          ),
        );
      } else {
        inspectorRedlines.replaceChildren(
          el("li", {
            class: "muted",
            textContent: `No risk labels crossed τ = ${
              state.threshold.toFixed(2)
            } for this clause.`,
          }),
        );
      }
    } else {
      inspectorNliBars.replaceChildren(
        el("p", {
          class: "cd-empty-msg",
          textContent: clause.riskStatus === "cancelled"
            ? "Cancelled — partial audit."
            : "Click Download & Audit above to score clause risks locally.",
        }),
      );
      inspectorRedlines.replaceChildren();
    }
  }

  function renderQaPanel() {
    const res = state.activeQaResult;
    if (!res) {
      qaVerdictCard.dataset.state = "idle";
      qaAnswerText.textContent = state.ready.stage3
        ? "Pick a common legal question or type your own to extract an exact citation."
        : "Click Download & Audit above to extract exact citations from the agreement.";
      qaMetricsMeta.textContent = "Extractive answer span and confidence score";
    } else {
      qaVerdictCard.dataset.state = res.logitMargin >= 1 ? "answered" : "low-margin";
      qaAnswerText.textContent = res.answer
        ? `${res.clauseNumber}: "${res.answer}"`
        : "No valid span extracted.";
      qaMetricsMeta.textContent =
        `Score ${(res.score * 100).toFixed(1)}% · Δmargin ${res.logitMargin.toFixed(2)} · ` +
        `[${res.start}:${res.end}] · ${res.tokenCount}/${res.maxSeqLength} tok · ${res.ms} ms · ${res.nanCount} NaN`;
    }

    qaFindingsSummary.textContent = `${state.qaFindings.length} finding${
      state.qaFindings.length === 1 ? "" : "s"
    }`;

    if (!state.qaFindings.length) {
      qaFindingsBody.replaceChildren(
        el(
          "tr",
          {},
          el("td", {
            colspan: "4",
            class: "cd-empty-msg",
            textContent:
              "Run any question or 'Run Due-Diligence Batch' to populate the Q&A ledger.",
          }),
        ),
      );
      return;
    }

    qaFindingsBody.replaceChildren(
      ...state.qaFindings.map((f) => {
        const jumpBtn = el("button", {
          type: "button",
          class: "secondary cd-qa-jump-btn",
          textContent: f.clauseNumber || "§1",
          "aria-label": `Jump to ${f.clauseNumber} for ${f.question}`,
        });
        jumpBtn.addEventListener("click", () => {
          if (f.clauseId) {
            state.selectedClauseId = f.clauseId;
            const c = getSelectedClause();
            if (c) {
              c.qa = {
                question: f.question,
                answer: f.answer,
                score: f.score,
                start: f.start,
                end: f.end,
                located: f.located,
                nanCount: f.nanCount,
              };
            }
            state.activeQaResult = f;
            renderMatrix();
            renderInspector();
            renderQaPanel();
          }
        });
        return el(
          "tr",
          {},
          el("td", { textContent: f.question }),
          el("td", {}, jumpBtn),
          el("td", { textContent: f.answer || "–" }),
          el("td", {
            class: "cd-mono",
            textContent: `${(f.score * 100).toFixed(0)}% (Δ${f.logitMargin.toFixed(1)})`,
          }),
        );
      }),
    );
  }

  function renderAll() {
    renderDiagnostics();
    renderMatrix();
    renderEntityMap();
    renderInspector();
    renderQaPanel();
    syncControls();
  }

  // ── Input Loading (Presets, Multi-File Upload, Drag-Drop, Paste) ───────────

  function loadContractDocument({ rawText, fileName, title, presetId = null }) {
    const parsed = parseContractUpload(rawText, fileName);
    const clauses = segmentContractClauses(parsed.text);
    if (!clauses.length) {
      throw new Error("Could not segment any contract clauses from input.");
    }

    state.uploadSeq += 1;
    state.batchSeq += 1;
    state.qaSeq += 1;
    state.sourceVersion += 1;
    state.readingFile = false;
    state.hasInputError = false;
    state.inputErrorMsg = null;
    state.busy.batch = false;
    state.busy.qa = false;

    state.presetId = presetId;
    state.contractTitle = title;
    state.fileName = fileName;
    state.rawText = parsed.text;
    state.format = parsed.format;
    state.clauses = clauses.map((c) => ({
      ...c,
      entities: null,
      entityStatus: "pending",
      risk: null,
      riskStatus: "pending",
      qa: null,
    }));
    state.selectedClauseId = state.clauses[0]?.id || null;
    state.activeQaResult = null;
    state.qaFindings = [];
    state.timings = { stage1Ms: null, stage2Ms: null, stage3Ms: null };

    rawContractEditor.value = parsed.text;
    sourceMetaPill.textContent =
      `${parsed.format.toUpperCase()} · ${state.clauses.length} clauses · 0 bytes uploaded`;
    setBatchProgress(0, 0);
    renderAll();

    if ((state.ready.stage1 || state.ready.stage2) && !state.packing) {
      void runContractAudit();
    } else {
      setStatus(
        `${title} loaded (${state.clauses.length} clauses). Click Download & Audit above to map parties, score risk, and run due-diligence Q&A locally.`,
      );
    }
  }

  function handleInputError(err) {
    state.uploadSeq += 1;
    state.batchSeq += 1;
    state.qaSeq += 1;
    state.sourceVersion += 1;
    state.readingFile = false;
    state.busy.batch = false;
    state.busy.qa = false;
    state.hasInputError = true;
    state.inputErrorMsg = String(err?.message || err || "Unable to read contract.");
    state.clauses = [];
    sourceMetaPill.textContent = "Invalid input";
    setBatchProgress(0, 0);
    renderAll();
    setStatus(state.inputErrorMsg, "err");
  }

  async function selectPreset(presetId) {
    const preset = getContractPresetById(presetId) || CONTRACT_PRESETS[0];
    try {
      loadContractDocument({
        rawText: preset.rawText,
        fileName: preset.fileName,
        title: preset.label,
        presetId: preset.id,
      });
      return { ok: true, presetId: preset.id, clauses: state.clauses.length };
    } catch (err) {
      handleInputError(err);
      return { ok: false, error: state.inputErrorMsg };
    }
  }

  async function selectClause(clauseIndex) {
    const idx = Number(clauseIndex);
    const found = state.clauses.find((c) => c.index === idx) || state.clauses[0];
    if (!found) return { ok: false, error: "No clause available" };
    state.selectedClauseId = found.id;
    renderMatrix();
    renderInspector();
    return { ok: true, clauseId: found.id, clauseNumber: found.clauseNumber };
  }

  async function handleIncomingFiles(fileList) {
    const files = Array.from(fileList || []).filter(Boolean);
    if (!files.length) return;
    const myUploadSeq = ++state.uploadSeq;
    state.readingFile = true;
    syncControls();
    try {
      const combinedParts = [];
      let totalSize = 0;
      for (const file of files) {
        totalSize += file.size || 0;
        if (totalSize > MAX_UPLOAD_BYTES) {
          throw new Error("Uploaded contract selection exceeds the 2 MB local limit.");
        }
        const raw = await file.text();
        if (myUploadSeq !== state.uploadSeq) return;
        const parsed = parseContractUpload(raw, file.name || "");
        combinedParts.push(parsed.text);
      }
      state.readingFile = false;
      const primaryName = files.length === 1 ? files[0].name : `${files.length} Contracts`;
      loadContractDocument({
        rawText: combinedParts.join("\n\n"),
        fileName: files[0].name || "",
        title: primaryName || "Uploaded Contract",
        presetId: null,
      });
    } catch (err) {
      if (myUploadSeq !== state.uploadSeq) return;
      handleInputError(err);
    } finally {
      if (myUploadSeq === state.uploadSeq) {
        state.readingFile = false;
        syncControls();
      }
    }
  }

  // ── 3-Stage Off-Main-Thread Pipeline & Mid-Batch Cancel ────────────────────

  async function runContractAudit() {
    if (
      state.readingFile ||
      state.hasInputError ||
      !state.clauses.length ||
      (!state.ready.stage1 && !state.ready.stage2)
    ) {
      return null;
    }

    const myBatchSeq = ++state.batchSeq;
    const mySourceVer = state.sourceVersion;
    const myDispose1 = clients.stage1.disposeSeq;
    const myDispose2 = clients.stage2.disposeSeq;

    state.busy.batch = true;
    const runS1 = state.ready.stage1;
    const runS2 = state.ready.stage2;
    let s1Ms = 0;
    let s2Ms = 0;
    let audited = 0;
    syncControls();

    const isStale = () => myBatchSeq !== state.batchSeq || mySourceVer !== state.sourceVersion;

    try {
      for (let i = 0; i < state.clauses.length; i++) {
        if (isStale()) return null;
        const clause = state.clauses[i];
        setBatchProgress(i, state.clauses.length);
        setStatus(
          `Auditing ${clause.clauseNumber} (${i + 1}/${state.clauses.length}) locally via ${
            [runS1 && "NER", runS2 && "Risk NLI"].filter(Boolean).join(" + ")
          }…`,
        );

        if (runS1 && state.ready.stage1 && myDispose1 === clients.stage1.disposeSeq) {
          clause.entityStatus = "running";
          try {
            const res1 = await clients.stage1.request("extract", {
              text: clause.text,
              withProbs: true,
              strategy: "average",
            });
            if (isStale() || myDispose1 !== clients.stage1.disposeSeq) return null;
            clause.entities = {
              spans: Array.isArray(res1.allSpans) ? res1.allSpans : [],
              tokenCount: Number(res1.tokenCount || 0),
              disagreements: Number(res1.disagreements || 0),
              nanCount: Number(res1.nanCount || 0),
              ms: Number(res1.ms || 0),
            };
            clause.entityStatus = "done";
            s1Ms += Number(res1.ms || 0);
          } catch (err) {
            if (isDisposedError(err) || myDispose1 !== clients.stage1.disposeSeq) {
              clause.entityStatus = "pending";
            } else {
              throw err;
            }
          }
        }

        if (isStale()) return null;

        if (runS2 && state.ready.stage2 && myDispose2 === clients.stage2.disposeSeq) {
          clause.riskStatus = "running";
          try {
            const res2 = await clients.stage2.request("run", {
              text: clause.text,
              labels: CLAUSE_RISK_LABELS,
              multiLabel: true,
            });
            if (isStale() || myDispose2 !== clients.stage2.disposeSeq) return null;
            const nliMapped = mapNliClassProbabilities(res2.nli, res2.classNames);
            clause.risk = {
              scored: Array.isArray(res2.scored) ? res2.scored : [],
              classNames: nliMapped.classNames,
              nliRows: nliMapped.rows,
              nanCount: nliMapped.nanCount,
              ms: Number(res2.ms || 0),
            };
            clause.riskStatus = "done";
            s2Ms += Number(res2.ms || 0);
          } catch (err) {
            if (isDisposedError(err) || myDispose2 !== clients.stage2.disposeSeq) {
              clause.riskStatus = "pending";
            } else {
              throw err;
            }
          }
        }

        audited += 1;
        if (runS1 && s1Ms > 0) state.timings.stage1Ms = s1Ms;
        if (runS2 && s2Ms > 0) state.timings.stage2Ms = s2Ms;

        renderAll();
        await yieldToMain();
      }

      if (isStale()) return null;
      setBatchProgress(state.clauses.length, state.clauses.length);
      const summary = computeContractRiskScore(state.clauses, state.threshold);
      const ent = aggregatePartiesAndJurisdictions(state.clauses);
      setStatus(
        `Audited ${audited} clauses: Risk ${summary.score}/100 (${summary.flaggedCells} flags), ` +
          `${ent.totalUnique} entities, ${summary.nanTotal} NaN.`,
        "ok",
      );

      if (state.ready.stage3 && !state.qaFindings.length && !state.busy.qa) {
        void askClauseQuestion(state.activeQuestion, "all-clauses");
      }
      return summary;
    } catch (err) {
      if (isStale() || isDisposedError(err)) return null;
      setStatus(`Contract audit failed: ${String(err?.message || err)}`, "err");
      return null;
    } finally {
      if (myBatchSeq === state.batchSeq) {
        state.busy.batch = false;
        setBatchProgress(0, 0);
        syncControls();
      }
    }
  }

  async function askClauseQuestion(questionOverride = null, scope = "all-clauses") {
    const question = String(questionOverride ?? qaInput.value ?? "").trim();
    if (!question) {
      setStatus("Enter a due-diligence question to extract from the contract.", "err");
      return null;
    }
    if (state.readingFile || state.hasInputError || !state.clauses.length || !state.ready.stage3) {
      return null;
    }

    state.activeQuestion = question;
    qaInput.value = question;
    const myQaSeq = ++state.qaSeq;
    const mySourceVer = state.sourceVersion;
    const myDispose3 = clients.stage3.disposeSeq;

    state.busy.qa = true;
    syncControls();

    const targetClauses = scope === "selected"
      ? [getSelectedClause()].filter(Boolean)
      : state.clauses;

    let bestFinding = null;
    let totalMs = 0;

    try {
      for (let i = 0; i < targetClauses.length; i++) {
        if (myQaSeq !== state.qaSeq || mySourceVer !== state.sourceVersion) return null;
        const clause = targetClauses[i];
        setBatchProgress(i, targetClauses.length);
        setStatus(
          `Stage 3 Q&A scanning ${clause.clauseNumber} (${
            i + 1
          }/${targetClauses.length}) for "${question}"…`,
        );

        const res = await clients.stage3.request("answer", {
          question,
          context: clause.text,
          topK: DEFAULT_QA_TOPK,
          maxAnswerLen: DEFAULT_QA_MAX_ANSWER_LEN,
          includeInternals: false,
        });
        if (
          myQaSeq !== state.qaSeq ||
          mySourceVer !== state.sourceVersion ||
          myDispose3 !== clients.stage3.disposeSeq
        ) {
          return null;
        }

        const top = res.answers?.[0] || null;
        const ms = Number(res.ms || 0);
        totalMs += ms;
        const relevance = scoreClauseQuestionRelevance(question, clause.text);
        const bestSpanLogitSum = Number(res.bestSpanLogitSum ?? 0);
        const candidate = {
          question,
          clauseId: clause.id,
          clauseNumber: clause.clauseNumber,
          answer: top?.answer || res.pipeTopAnswer || "",
          score: Number(res.topScore ?? top?.score ?? res.pipeTopScore ?? 0),
          logitMargin: Number(res.logitMargin ?? 0),
          bestSpanLogitSum,
          _rankScore: bestSpanLogitSum + relevance * 6,
          start: Number.isInteger(top?.start) ? top.start : -1,
          end: Number.isInteger(top?.end) ? top.end : -1,
          located: Boolean(top?.located),
          tokenCount: Number(res.tokenCount ?? 0),
          maxSeqLength: Number(res.maxSeqLength ?? 512),
          nanCount: Number(res.nanCount ?? 0),
          ms,
        };

        if (
          !bestFinding ||
          candidate._rankScore > bestFinding._rankScore ||
          (candidate._rankScore === bestFinding._rankScore &&
            candidate.score > bestFinding.score)
        ) {
          bestFinding = candidate;
        }
        await yieldToMain();
      }

      if (!bestFinding || myQaSeq !== state.qaSeq || mySourceVer !== state.sourceVersion) {
        return null;
      }

      state.timings.stage3Ms = totalMs;
      state.selectedClauseId = bestFinding.clauseId;
      for (const c of state.clauses) {
        c.qa = c.id === bestFinding.clauseId ? bestFinding : null;
      }
      state.activeQaResult = bestFinding;

      const existingIdx = state.qaFindings.findIndex((f) => f.question === question);
      if (existingIdx >= 0) state.qaFindings[existingIdx] = bestFinding;
      else state.qaFindings.unshift(bestFinding);

      setBatchProgress(0, 0);
      renderAll();
      setStatus(
        `Extracted ${bestFinding.clauseNumber}: "${bestFinding.answer}" (${
          (bestFinding.score * 100).toFixed(1)
        }%, ${bestFinding.nanCount} NaN).`,
        "ok",
      );
      return bestFinding;
    } catch (err) {
      if (
        isDisposedError(err) || myQaSeq !== state.qaSeq || myDispose3 !== clients.stage3.disposeSeq
      ) {
        return null;
      }
      setStatus(`Stage 3 Clause Q&A failed: ${String(err?.message || err)}`, "err");
      return null;
    } finally {
      if (myQaSeq === state.qaSeq) {
        state.busy.qa = false;
        setBatchProgress(0, 0);
        syncControls();
      }
    }
  }

  async function runAllDueDiligenceQuestions() {
    if (state.readingFile || state.hasInputError || !state.clauses.length || !state.ready.stage3) {
      return null;
    }
    const myQaSeq = ++state.qaSeq;
    const mySourceVer = state.sourceVersion;
    const myDispose3 = clients.stage3.disposeSeq;
    state.busy.qa = true;
    syncControls();

    const collected = [];
    let totalMs = 0;

    try {
      for (let qi = 0; qi < DEFAULT_QA_QUESTIONS.length; qi++) {
        const qDef = DEFAULT_QA_QUESTIONS[qi];
        if (myQaSeq !== state.qaSeq || mySourceVer !== state.sourceVersion) return null;
        setBatchProgress(qi, DEFAULT_QA_QUESTIONS.length);
        setStatus(
          `Due-diligence batch (${qi + 1}/${DEFAULT_QA_QUESTIONS.length}): "${qDef.question}"…`,
        );

        let best = null;
        for (const clause of state.clauses) {
          if (myQaSeq !== state.qaSeq || mySourceVer !== state.sourceVersion) return null;
          const res = await clients.stage3.request("answer", {
            question: qDef.question,
            context: clause.text,
            topK: DEFAULT_QA_TOPK,
            maxAnswerLen: DEFAULT_QA_MAX_ANSWER_LEN,
            includeInternals: false,
          });
          if (myQaSeq !== state.qaSeq || myDispose3 !== clients.stage3.disposeSeq) return null;
          const top = res.answers?.[0] || null;
          totalMs += Number(res.ms || 0);
          const relevance = scoreClauseQuestionRelevance(qDef.question, clause.text);
          const bestSpanLogitSum = Number(res.bestSpanLogitSum ?? 0);
          const cand = {
            question: qDef.question,
            clauseId: clause.id,
            clauseNumber: clause.clauseNumber,
            answer: top?.answer || res.pipeTopAnswer || "",
            score: Number(res.topScore ?? top?.score ?? res.pipeTopScore ?? 0),
            logitMargin: Number(res.logitMargin ?? 0),
            bestSpanLogitSum,
            _rankScore: bestSpanLogitSum + relevance * 6,
            start: Number.isInteger(top?.start) ? top.start : -1,
            end: Number.isInteger(top?.end) ? top.end : -1,
            located: Boolean(top?.located),
            tokenCount: Number(res.tokenCount ?? 0),
            maxSeqLength: Number(res.maxSeqLength ?? 512),
            nanCount: Number(res.nanCount ?? 0),
            ms: Number(res.ms || 0),
          };
          if (!best || cand._rankScore > best._rankScore) best = cand;
          await yieldToMain();
        }
        if (best) collected.push(best);
      }

      if (myQaSeq !== state.qaSeq || mySourceVer !== state.sourceVersion) return null;
      state.qaFindings = collected;
      state.timings.stage3Ms = totalMs;
      if (collected[0]) {
        state.activeQaResult = collected[0];
        state.selectedClauseId = collected[0].clauseId;
        for (const c of state.clauses) {
          c.qa = c.id === collected[0].clauseId ? collected[0] : null;
        }
      }
      setBatchProgress(0, 0);
      renderAll();
      setStatus(
        `Due-diligence batch complete: ${collected.length} questions answered (${totalMs} ms).`,
        "ok",
      );
      return collected;
    } catch (err) {
      if (isDisposedError(err) || myQaSeq !== state.qaSeq) return null;
      setStatus(`Due-diligence batch failed: ${String(err?.message || err)}`, "err");
      return null;
    } finally {
      if (myQaSeq === state.qaSeq) {
        state.busy.qa = false;
        setBatchProgress(0, 0);
        syncControls();
      }
    }
  }

  function cancelActiveRun() {
    if (!anyBusy()) return;
    state.batchSeq += 1;
    state.qaSeq += 1;
    state.busy.batch = false;
    state.busy.qa = false;

    let scoredCount = 0;
    for (const c of state.clauses) {
      if (c.entities || c.risk) scoredCount += 1;
      if (!c.entities && c.entityStatus !== "done") c.entityStatus = "cancelled";
      if (!c.risk && c.riskStatus !== "done") c.riskStatus = "cancelled";
    }
    setBatchProgress(0, 0);
    renderAll();
    setStatus(
      `Run cancelled mid-batch (${scoredCount}/${state.clauses.length} clauses scored). Partial findings kept cleanly.`,
    );
  }

  // ── Loader & Pack Bar Lifecycle Handlers ───────────────────────────────────

  function scheduleAutoAudit() {
    if (state.autoRunTimer) clearTimeout(state.autoRunTimer);
    state.autoRunTimer = setTimeout(() => {
      state.autoRunTimer = null;
      if (
        state.packing ||
        state.hasInputError ||
        state.readingFile ||
        anyBusy() ||
        !state.clauses.length
      ) {
        return;
      }
      const needsAudit = state.clauses.some((c) =>
        (state.ready.stage1 && !c.entities) || (state.ready.stage2 && !c.risk)
      );
      if (needsAudit) {
        void runContractAudit();
      } else if (state.ready.stage3 && !state.qaFindings.length) {
        void askClauseQuestion(state.activeQuestion, "all-clauses");
      }
    }, 50);
  }

  function onStageReady(stageId, info) {
    state.ready[stageId] = true;
    state.stageInfo[stageId] = info;
    syncControls();
    if (state.hasInputError || state.readingFile || state.packing) return;
    scheduleAutoAudit();
  }

  function formatSiblingReleaseMessage(releasedId) {
    const releaseTimes = {
      stage1: s1ReleasedAt,
      stage2: s2ReleasedAt,
      stage3: s3ReleasedAt,
    };
    const remaining = Object.entries(STAGE_LABELS)
      .filter(([id]) => {
        if (id === releasedId) return false;
        const snap = loaders[id]?.getSnapshot?.();
        if (snap) {
          return (
            !snap.isReleased &&
            snap.operation !== "releasing" &&
            snap.operation !== "clearing" &&
            Boolean(snap.isReady) &&
            !(performance.now() - releaseTimes[id] < 2000 && !snap.isReady)
          );
        }
        return Boolean(state.ready[id]);
      })
      .map(([, label]) => label);
    if (!remaining.length) {
      return "All loaded models released from memory. Weights stay cached on your device.";
    }
    return `${STAGE_LABELS[releasedId]} released from memory. ${
      remaining.join(" & ")
    } remain ready.`;
  }

  function onStageDispose(stageId) {
    const now = performance.now();
    if (stageId === "stage1") s1ReleasedAt = now;
    if (stageId === "stage2") s2ReleasedAt = now;
    if (stageId === "stage3") s3ReleasedAt = now;

    state.ready[stageId] = false;
    state.stageInfo[stageId] = null;
    if (anyBusy()) {
      state.batchSeq += 1;
      state.qaSeq += 1;
      state.busy.batch = false;
      state.busy.qa = false;
      setBatchProgress(0, 0);
    }
    if (!state.hasInputError) {
      setStatus(formatSiblingReleaseMessage(stageId));
    }
    renderAll();
  }

  function onStageError(stageId, err) {
    state.ready[stageId] = false;
    if (anyBusy()) {
      state.batchSeq += 1;
      state.qaSeq += 1;
      state.busy.batch = false;
      state.busy.qa = false;
      setBatchProgress(0, 0);
    }
    syncControls();
    setStatus(`${STAGE_LABELS[stageId] || stageId} failed: ${String(err?.message || err)}`, "err");
  }

  loaders.stage1 = createModelLoader({
    mount: $("loader-stage1"),
    group: false,
    label: "Stage 1 · Entity NER",
    model: {
      modelId: "onnx-community/distilbert-NER-ONNX",
      runtime: "transformers.js",
      dtype: STAGE1_DTYPE,
      sizeMB: STAGE1_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => clients.stage1.load(onProgress),
    onReady: (info) => onStageReady("stage1", info),
    onError: (err) => onStageError("stage1", err),
    dispose: () => clients.stage1.dispose("Stage 1 Entity NER released from memory"),
    onDispose: () => onStageDispose("stage1"),
  });

  loaders.stage2 = createModelLoader({
    mount: $("loader-stage2"),
    group: false,
    label: "Stage 2 · Clause Risk NLI",
    model: {
      modelId: "Xenova/nli-deberta-v3-xsmall",
      runtime: "transformers.js",
      dtype: STAGE2_DTYPE,
      sizeMB: STAGE2_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => clients.stage2.load(onProgress),
    onReady: (info) => onStageReady("stage2", info),
    onError: (err) => onStageError("stage2", err),
    dispose: () => clients.stage2.dispose("Stage 2 Clause Risk NLI released from memory"),
    onDispose: () => onStageDispose("stage2"),
  });

  loaders.stage3 = createModelLoader({
    mount: $("loader-stage3"),
    group: false,
    label: "Stage 3 · Clause Q&A",
    model: {
      modelId: "Xenova/distilbert-base-uncased-distilled-squad",
      runtime: "transformers.js",
      dtype: STAGE3_DTYPE,
      sizeMB: STAGE3_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => clients.stage3.load(onProgress),
    onReady: (info) => onStageReady("stage3", info),
    onError: (err) => onStageError("stage3", err),
    dispose: () => clients.stage3.dispose("Stage 3 Clause Q&A released from memory"),
    onDispose: () => onStageDispose("stage3"),
  });

  for (const [id, ldr] of Object.entries(loaders)) {
    ldr.subscribe((snap) => {
      state.stageSnap[id] = snap;
      state.ready[id] = Boolean(snap?.isReady);
      syncControls();
    });
  }

  const packMount = document.querySelector("[data-model-pack]");
  if (packMount && typeof createModelPack === "function") {
    packBar = createModelPack({
      mount: packMount,
      loaders: [loaders.stage1, loaders.stage2, loaders.stage3],
      title: "Contract Desk Local Model Pack (~220 MB · CPU WASM)",
      description:
        "Downloads & initialises DistilBERT-NER (65.8 MB), DeBERTa-v3 Clause Risk NLI (87.3 MB), and DistilBERT SQuAD Q&A (67.0 MB) strictly off the main thread.",
      tuckIndividual: true,
    });
    let packTeardownSeen = false;
    packBar.subscribe((packSnap) => {
      const wasPacking = state.packing;
      const isBusy = packSnap.state === "busy";
      if (isBusy) {
        const anyTeardown = Boolean(
          packSnap.loaders?.some((l) => l.operation === "releasing" || l.operation === "clearing"),
        );
        if (anyTeardown) packTeardownSeen = true;
        if (!anyTeardown && !anyBusy()) {
          const pct = packSnap.progress?.percent;
          batchProgressEl.hidden = false;
          if (packSnap.progress?.indeterminate || pct == null) {
            batchProgressEl.removeAttribute("value");
          } else {
            batchProgressEl.max = 100;
            batchProgressEl.value = pct;
          }
          setStatus(packSnap.activeStageText || packSnap.statusText || "Loading local models…");
        }
      }
      state.packing = isBusy;
      syncControls();
      if (wasPacking && !state.packing) {
        if (!anyBusy()) setBatchProgress(0, 0);
        const wasTeardown = packTeardownSeen;
        packTeardownSeen = false;
        if (wasTeardown) return;
        queueMicrotask(() => {
          if (state.packing || state.hasInputError || state.readingFile || anyBusy()) return;
          if ((state.ready.stage1 || state.ready.stage2) && state.clauses.length) {
            void runContractAudit();
          } else if (state.ready.stage3 && state.clauses.length) {
            void askClauseQuestion(state.activeQuestion, "all-clauses");
          }
        });
      }
    });
  }

  // ── UI Event Bindings ──────────────────────────────────────────────────────

  presetRow.replaceChildren(
    ...CONTRACT_PRESETS.map((p) => {
      const btn = el(
        "button",
        {
          type: "button",
          class: "cd-preset-btn",
          "data-preset-id": p.id,
          "aria-pressed": String(p.id === state.presetId),
          title: `${p.label} — ${p.summary}`,
        },
        el("span", { class: "cd-preset-title", textContent: p.label }),
        el("span", { class: "cd-preset-badge", textContent: p.badge }),
      );
      btn.addEventListener("click", () => {
        void selectPreset(p.id);
      });
      return btn;
    }),
  );

  postureChips.replaceChildren(
    ...RISK_POSTURE_MODES.map((m) => {
      const btn = el("button", {
        type: "button",
        class: "secondary cd-posture-btn",
        "data-threshold": String(m.threshold),
        "aria-pressed": String(Math.abs(m.threshold - state.threshold) < 0.001),
        textContent: m.label,
      });
      btn.addEventListener("click", () => {
        state.threshold = m.threshold;
        thresholdDial.value = m.threshold.toFixed(2);
        renderAll();
      });
      return btn;
    }),
  );

  riskFilterSelect.replaceChildren(
    el("option", { value: "all", textContent: "All clauses" }),
    el("option", { value: "flagged-only", textContent: "Flagged clauses only" }),
    ...CLAUSE_RISK_LABELS.map((lbl) => el("option", { value: lbl, textContent: lbl })),
  );
  riskFilterSelect.addEventListener("change", () => {
    state.riskFilterLabel = riskFilterSelect.value || "all";
    renderMatrix();
  });

  thresholdDial.addEventListener("input", () => {
    const val = Number(thresholdDial.value);
    if (Number.isFinite(val)) {
      state.threshold = Math.max(0.25, Math.min(0.85, val));
      renderAll();
    }
  });

  highlightModeToggle.addEventListener("change", () => {
    state.preferCustomHighlights = Boolean(highlightModeToggle.checked);
    renderInspector();
  });

  auditBtn.addEventListener("click", async () => {
    if (state.ready.stage1 || state.ready.stage2) {
      void runContractAudit();
      return;
    }
    if (packBar?.triggerPrimaryAction) {
      if (packBar.getSnapshot?.().state === "checking") {
        await new Promise((resolve) => {
          const timer = setTimeout(() => {
            unsub();
            resolve();
          }, 3000);
          const unsub = packBar.subscribe((s) => {
            if (s.state !== "checking") {
              clearTimeout(timer);
              unsub();
              resolve();
            }
          });
        });
      }
      if (state.ready.stage1 || state.ready.stage2) {
        void runContractAudit();
        return;
      }
      setStatus("Starting local model download (~220 MB, cached for offline reuse)…");
      await packBar.triggerPrimaryAction();
    }
  });
  cancelBtn.addEventListener("click", cancelActiveRun);

  applyContractBtn.addEventListener("click", () => {
    if (state.readingFile) return;
    try {
      loadContractDocument({
        rawText: rawContractEditor.value,
        fileName: "",
        title: "Custom Contract Draft",
        presetId: null,
      });
    } catch (err) {
      handleInputError(err);
    }
  });

  quickQuestionsEl.replaceChildren(
    ...DEFAULT_QA_QUESTIONS.map((q) => {
      const btn = el("button", {
        type: "button",
        class: "secondary cd-quick-q-btn",
        "data-question": q.question,
        "aria-pressed": String(q.question === state.activeQuestion),
        textContent: q.label,
      });
      btn.addEventListener("click", () => {
        qaInput.value = q.question;
        state.activeQuestion = q.question;
        syncControls();
        if (state.ready.stage3 && !anyBusy()) {
          void askClauseQuestion(q.question, "all-clauses");
        }
      });
      return btn;
    }),
  );

  qaInput.addEventListener("input", syncControls);
  qaForm.addEventListener("submit", (e) => {
    e.preventDefault();
    void askClauseQuestion(qaInput.value, "selected");
  });
  qaAskAllBtn.addEventListener("click", () => {
    void askClauseQuestion(qaInput.value, "all-clauses");
  });
  qaBatchBtn.addEventListener("click", () => {
    void runAllDueDiligenceQuestions();
  });

  function buildExport(kind) {
    if (state.readingFile || state.hasInputError || !state.clauses.length) return null;
    if (kind === "csv") {
      return {
        filename: "contract-desk-risk-matrix.csv",
        mime: "text/csv;charset=utf-8",
        content: formatContractRiskCsv(state.clauses, state.threshold),
      };
    }
    if (kind === "md") {
      return {
        filename: "contract-desk-redline-memo.md",
        mime: "text/markdown;charset=utf-8",
        content: formatRedlineMemoMarkdown({
          contractTitle: state.contractTitle,
          format: state.format,
          clauses: state.clauses,
          qaFindings: state.qaFindings,
          threshold: state.threshold,
          timings: state.timings,
        }),
      };
    }
    return {
      filename: "contract-desk-audit-snapshot.json",
      mime: "application/json;charset=utf-8",
      content: formatContractAuditJson({
        contractTitle: state.contractTitle,
        format: state.format,
        threshold: state.threshold,
        clauses: state.clauses,
        qaFindings: state.qaFindings,
        timings: state.timings,
        stageInfo: state.stageInfo,
      }),
    };
  }

  copyMemoBtn.addEventListener("click", async () => {
    const exp = buildExport("md");
    if (!exp) return;
    try {
      if (!navigator.clipboard?.writeText) {
        throw new Error("Clipboard API unavailable in this browser context.");
      }
      await navigator.clipboard.writeText(exp.content);
      setStatus("Copied Markdown Negotiation Redline Memo to clipboard.", "ok");
    } catch (err) {
      setStatus(`Clipboard copy failed: ${String(err?.message || err)}`, "err");
    }
  });

  exportMdBtn.addEventListener("click", () => {
    const exp = buildExport("md");
    if (exp) triggerBlobDownload(exp.filename, exp.content, exp.mime);
  });
  exportCsvBtn.addEventListener("click", () => {
    const exp = buildExport("csv");
    if (exp) triggerBlobDownload(exp.filename, exp.content, exp.mime);
  });
  exportJsonBtn.addEventListener("click", () => {
    const exp = buildExport("json");
    if (exp) triggerBlobDownload(exp.filename, exp.content, exp.mime);
  });

  let dragDepth = 0;
  function clearDropHover() {
    dragDepth = 0;
    delete workspaceFrame.dataset.dropHover;
  }

  contractFileInput.addEventListener("change", () => {
    clearDropHover();
    const files = Array.from(contractFileInput.files || []);
    contractFileInput.value = "";
    if (files.length) void handleIncomingFiles(files);
  });

  // Drag-drop: preventDefault() WITHOUT stopPropagation() + capture-phase window drop & dragend cleanup.
  window.addEventListener("dragenter", (e) => {
    if (!hasFileTransfer(e)) return;
    dragDepth += 1;
    workspaceFrame.dataset.dropHover = "true";
  });
  window.addEventListener("dragover", (e) => {
    if (!hasFileTransfer(e)) return;
    e.preventDefault();
    workspaceFrame.dataset.dropHover = "true";
  });
  window.addEventListener("dragleave", () => {
    dragDepth = Math.max(0, dragDepth - 1);
    if (dragDepth === 0) delete workspaceFrame.dataset.dropHover;
  });
  window.addEventListener("dragend", clearDropHover, { capture: true });
  window.addEventListener("drop", clearDropHover, { capture: true });
  window.addEventListener("drop", (e) => {
    clearDropHover();
    const files = e.dataTransfer?.files;
    if (!files || !files.length) return;
    e.preventDefault();
    void handleIncomingFiles(files);
  });

  // Window paste: check e.defaultPrevented & ignore editable targets for plain text.
  window.addEventListener("paste", (e) => {
    if (e.defaultPrevented) return;
    const files = e.clipboardData?.files;
    if (files && files.length > 0) {
      e.preventDefault();
      void handleIncomingFiles(files);
      return;
    }
    const active = document.activeElement;
    if (
      active &&
      (active.tagName === "TEXTAREA" || active.tagName === "INPUT" || active.isContentEditable)
    ) {
      return;
    }
    const text = e.clipboardData?.getData("text/plain");
    if (text && text.trim()) {
      e.preventDefault();
      try {
        loadContractDocument({
          rawText: text,
          fileName: "",
          title: "Pasted Contract",
          presetId: null,
        });
      } catch (err) {
        handleInputError(err);
      }
    }
  });

  if (typeof window !== "undefined" && window.launchQueue?.setConsumer) {
    window.launchQueue.setConsumer(async (launchParams) => {
      const handles = Array.from(launchParams?.files || []);
      if (!handles.length) return;
      try {
        const files = await Promise.all(handles.map((h) => h.getFile()));
        await handleIncomingFiles(files);
      } catch (err) {
        handleInputError(err);
      }
    });
  }

  const webMcp = registerContractDeskWebMcpTools({
    getSnapshot: () => ({
      contractTitle: state.contractTitle,
      presetId: state.presetId,
      format: state.format,
      threshold: state.threshold,
      ready: { ...state.ready },
      riskSummary: computeContractRiskScore(state.clauses, state.threshold),
      entities: aggregatePartiesAndJurisdictions(state.clauses),
      matrix: buildClauseRiskMatrix(state.clauses, state.threshold),
      activeQaResult: state.activeQaResult,
      qaFindings: state.qaFindings,
    }),
    selectPreset: (id) => selectPreset(id),
    selectClause: (idx) => selectClause(idx),
    askQuestion: (q, scope) => askClauseQuestion(q, scope || "all-clauses"),
    buildExport: (kind) => buildExport(kind),
  });

  const scrollHints = setupTableScrollHints(document);

  window.addEventListener("pagehide", () => {
    if (state.autoRunTimer) clearTimeout(state.autoRunTimer);
    scrollHints.destroy();
    shell?.destroy?.();
    webMcp.cleanup();
    clients.stage1.dispose("Page unloading");
    clients.stage2.dispose("Page unloading");
    clients.stage3.dispose("Page unloading");
    revokePendingDownloads();
  });

  // Boot initial contract preset
  void selectPreset(CONTRACT_PRESETS[0].id);
  scrollHints.refresh();

  return {
    state,
    clients,
    loaders,
    packBar,
    selectPreset,
    selectClause,
    handleIncomingFiles,
    runContractAudit,
    askClauseQuestion,
    runAllDueDiligenceQuestions,
    cancelActiveRun,
    buildExport,
  };
}

/**
 * Progressive horizontal scrollability affordances (edge shadows, visible directional cue,
 * and keyboard-focusable scroll region when overflowing) for `.cd-table-wrap`.
 */
export function setupTableScrollHints(root = globalThis.document) {
  if (!root || typeof root.querySelectorAll !== "function") {
    return { refresh: () => {}, destroy: () => {} };
  }
  const cleanups = [];
  const updaters = [];

  for (const shell of root.querySelectorAll("[data-scroll-shell]")) {
    const wrap = shell.querySelector("[data-scroll-wrap]");
    if (!wrap) continue;
    const table = wrap.querySelector("table");
    const hint = shell.querySelector("[data-scroll-hint]");
    const hintText = shell.querySelector("[data-scroll-hint-text]") || hint;
    const baseLabel = table?.getAttribute("aria-label") || "Scrollable data table";
    let rafId = 0;

    const update = () => {
      rafId = 0;
      const isHidden = Boolean(wrap.hidden);
      const maxScroll = Math.max(0, wrap.scrollWidth - wrap.clientWidth);
      const scrollable = !isHidden && maxScroll > 2;
      const left = wrap.scrollLeft;
      const canLeft = scrollable && left > 2;
      const canRight = scrollable && left < maxScroll - 2;

      shell.dataset.scrollable = scrollable ? "true" : "false";
      shell.dataset.canScrollLeft = canLeft ? "true" : "false";
      shell.dataset.canScrollRight = canRight ? "true" : "false";

      if (scrollable) {
        wrap.setAttribute("tabindex", "0");
        wrap.setAttribute("role", "region");
        wrap.setAttribute("aria-label", `${baseLabel} (horizontally scrollable)`);
        if (hint?.id) wrap.setAttribute("aria-describedby", hint.id);
        if (hint) hint.hidden = false;
        if (hintText) {
          hintText.textContent = canLeft && canRight
            ? "← Swipe or scroll columns →"
            : canRight
            ? "Scroll horizontally for all columns →"
            : "← Scrolled to last column";
        }
      } else {
        wrap.removeAttribute("tabindex");
        wrap.removeAttribute("role");
        wrap.removeAttribute("aria-label");
        wrap.removeAttribute("aria-describedby");
        if (hint) hint.hidden = true;
      }
    };

    const schedule = () => {
      if (rafId || typeof requestAnimationFrame !== "function") {
        if (!rafId) update();
        return;
      }
      rafId = requestAnimationFrame(update);
    };

    wrap.addEventListener("scroll", schedule, { passive: true });
    cleanups.push(() => wrap.removeEventListener("scroll", schedule));

    if (typeof ResizeObserver === "function") {
      const ro = new ResizeObserver(schedule);
      ro.observe(wrap);
      if (table) ro.observe(table);
      cleanups.push(() => ro.disconnect());
    }
    if (typeof MutationObserver === "function") {
      const mo = new MutationObserver(schedule);
      mo.observe(wrap, {
        childList: true,
        subtree: true,
        attributes: true,
        attributeFilter: ["hidden"],
      });
      cleanups.push(() => mo.disconnect());
    }
    cleanups.push(() => {
      if (rafId && typeof cancelAnimationFrame === "function") cancelAnimationFrame(rafId);
    });

    updaters.push(update);
    update();
  }

  const onResize = () => {
    for (const fn of updaters) fn();
  };
  if (typeof window !== "undefined" && typeof window.addEventListener === "function") {
    window.addEventListener("resize", onResize, { passive: true });
    cleanups.push(() => window.removeEventListener("resize", onResize));
  }

  return {
    refresh: onResize,
    destroy() {
      for (const fn of cleanups) fn();
    },
  };
}
