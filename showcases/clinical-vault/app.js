// Clinical Vault Studio Controller (/showcases/clinical-vault/)
// Chains two audited on-device CPU WASM Web Workers with zero duplicate runtimes:
//   1. Stage 1 (108.51 MB q8 WASM): ../../models/deid-bert-i2b2/worker.js (onnx-community/deid_bert_i2b2-ONNX)
//   2. Stage 2 (26.90 MB q8 WASM):  ../../models/mobilebert-squad2/worker.js (onnx-community/mobilebert-uncased-squad-v2-ONNX)
//
// Zero DOM access at module top level so Node unit tests can import StageWorkerClient,
// WORKER_URLS, isDisposedError, and registerClinicalWebMcpTools cleanly.

import {
  ALL_HIPAA_CATEGORY_IDS,
  applyRedactionPolicy,
  CLINICAL_PRESETS,
  DEFAULT_QA_THRESHOLD,
  DEFAULT_QA_TOPK,
  DEFAULT_QUICK_QUESTIONS,
  formatCleanNoteTxt,
  formatClinicalAuditJson,
  formatClinicalAuditMarkdown,
  formatPhiLedgerCsv,
  getClinicalPresetById,
  HIPAA_CATEGORIES,
  MAX_UPLOAD_BYTES,
  normalizeDetectedSpans,
  parseUploadedClinicalInput,
  REDACTION_MODES,
  SAFETY_NOTICE,
  segmentContextBySpan,
  STAGE1_DTYPE,
  STAGE1_SIZE_MB,
  STAGE2_DTYPE,
  STAGE2_SIZE_MB,
  TOTAL_PACK_SIZE_MB,
} from "./clinical-core.mjs";

export const WORKER_URLS = Object.freeze({
  stage1: new URL("../../models/deid-bert-i2b2/worker.js", import.meta.url),
  stage2: new URL("../../models/mobilebert-squad2/worker.js", import.meta.url),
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
  constructor({ label, workerUrl, workerFactory = null, resultTypes = ["result"] }) {
    this.label = label;
    this.workerUrl = workerUrl;
    this._workerFactory = workerFactory;
    this._resultTypes = new Set(resultTypes);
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
      if (sendDispose) {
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
    this._teardown(w, makeDisposedError(reason), { sendDispose: true });
  }
}

// ── WebMCP Progressive Registration (2-Arg registerTool + AbortController) ───

export function registerClinicalWebMcpTools(
  api,
  { nav = globalThis.navigator, controller = null } = {},
) {
  const mc = nav?.modelContext;
  if (!mc || typeof mc.registerTool !== "function") {
    return { registered: [], cleanup: () => {} };
  }
  const ac = controller || new AbortController();
  const signal = ac.signal;
  const toolDefs = [
    {
      name: "clinical_vault_get_snapshot",
      description:
        "Return the current Clinical Vault de-identification snapshot, HIPAA category toggles, Zero-PHI handoff check, and Stage 2 MobileBERT Q&A result (de-identified text only).",
      inputSchema: { type: "object", properties: {} },
      execute: async () => api.getSnapshot(),
    },
    {
      name: "clinical_vault_select_preset",
      description:
        "Switch Clinical Vault to one of the 4 synthetic clinical presets (cardiology-discharge, er-triage, oncology-pathology, pediatric-referral).",
      inputSchema: {
        type: "object",
        properties: {
          presetId: {
            type: "string",
            enum: ["cardiology-discharge", "er-triage", "oncology-pathology", "pediatric-referral"],
          },
        },
        required: ["presetId"],
      },
      execute: async ({ presetId } = {}) => api.selectPreset(presetId),
    },
    {
      name: "clinical_vault_ask_clean_chart",
      description:
        "Ask an extractive SQuAD v2 question against the de-identified Stage 1 clinical note using Stage 2 MobileBERT.",
      inputSchema: {
        type: "object",
        properties: { question: { type: "string" } },
        required: ["question"],
      },
      execute: async ({ question } = {}) => api.askQuestion(question),
    },
    {
      name: "clinical_vault_export",
      description:
        "Generate a clean or audit export (txt, md, json, or formula-safe csv) from the current Clinical Vault session.",
      inputSchema: {
        type: "object",
        properties: {
          kind: { type: "string", enum: ["txt", "md", "json", "csv"] },
        },
        required: ["kind"],
      },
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

// ── DOM & Blob Helpers (Zero innerHTML, Tracked Blob Cleanup) ────────────────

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

export function initClinicalVault({ createModelLoader, createModelPack, initStudioBar = null }) {
  const $ = (id) => document.getElementById(id);

  const shell = initStudioBar ? initStudioBar() : { isStandalone: false };
  if (shell?.isStandalone) {
    const back = $("studioBack");
    if (back) back.href = "https://webai.show/showcases/";
  }

  const presetRow = $("presetRow");
  const noteFileInput = $("noteFileInput");
  const workspaceFrame = $("workspaceFrame");
  const statusEl = $("vaultStatus");
  const vaultProgressEl = $("vaultProgress");
  const sourceMetaPill = $("sourceMetaPill");
  const workbenchTitleEl = $("workbench-h");

  const modeGroup = $("modeGroup");
  const hipaaToggles = $("hipaaToggles");
  const deidBtn = $("deidBtn");
  const resetOverridesBtn = $("resetOverridesBtn");
  const workbenchEl = $("phiWorkbench");
  const noteEditor = $("noteEditor");
  const applyNoteBtn = $("applyNoteBtn");
  const truncationBanner = $("truncationBanner");

  const ledgerSummary = $("ledgerSummary");
  const ledgerBody = $("ledgerBody");

  const zeroPhiBadge = $("zeroPhiBadge");
  const quickQuestionsEl = $("quickQuestions");
  const qaForm = $("qaForm");
  const qaInput = $("qaInput");
  const qaAskBtn = $("qaAskBtn");
  const qaThresholdSelect = $("qaThresholdSelect");
  const qaVerdictCard = $("qaVerdictCard");
  const qaAnswerText = $("qaAnswerText");
  const qaMetricsMeta = $("qaMetricsMeta");
  const qaContextEl = $("qaCleanContext");

  const diagRuntimes = $("diagRuntimes");
  const diagSizes = $("diagSizes");
  const diagLatencies = $("diagLatencies");
  const diagNanCount = $("diagNanCount");
  const diagPhiCoverage = $("diagPhiCoverage");
  const disclaimerText = $("disclaimerText");

  const copyCleanBtn = $("copyCleanBtn");
  const downloadTxtBtn = $("downloadTxtBtn");
  const downloadMdBtn = $("downloadMdBtn");
  const downloadJsonBtn = $("downloadJsonBtn");
  const downloadCsvBtn = $("downloadCsvBtn");

  const clients = {
    stage1: new StageWorkerClient({
      label: "Stage 1 · DeID-BERT i2b2",
      workerUrl: WORKER_URLS.stage1,
      resultTypes: ["result"],
    }),
    stage2: new StageWorkerClient({
      label: "Stage 2 · MobileBERT SQuAD2",
      workerUrl: WORKER_URLS.stage2,
      resultTypes: ["result"],
    }),
  };

  const STAGE_LABELS = {
    stage1: "Stage 1 (DeID-BERT i2b2)",
    stage2: "Stage 2 (MobileBERT SQuAD2)",
  };

  const state = {
    presetId: CLINICAL_PRESETS[0].id,
    sourceTitle: CLINICAL_PRESETS[0].label,
    sourceText: CLINICAL_PRESETS[0].text,
    sourceFormat: "preset",
    hasInputError: false,
    inputErrorMsg: null,
    readingFile: false,

    uploadSeq: 0,
    stage1Seq: 0,
    stage2Seq: 0,
    stage1Busy: false,
    stage2Busy: false,

    ready: { stage1: false, stage2: false },
    stageSnap: { stage1: null, stage2: null },
    stage1Meta: null,
    stage2Meta: null,
    packing: false,
    autoRanCore: false,

    redactionMode: "pseudonym",
    enabledCategories: new Set(ALL_HIPAA_CATEGORY_IDS),
    spanOverrides: new Map(),
    minPhiScore: 0.5,

    stage1Snapshot: null,
    redaction: applyRedactionPolicy(CLINICAL_PRESETS[0].text, [], {
      mode: "pseudonym",
      enabledCategories: ALL_HIPAA_CATEGORY_IDS,
    }),

    activeQuestion: DEFAULT_QUICK_QUESTIONS[0].question,
    qaThreshold: DEFAULT_QA_THRESHOLD,
    stage2Snapshot: null,
  };

  let stage1Loader = null;
  let stage2Loader = null;
  let packBar = null;

  disclaimerText.textContent = SAFETY_NOTICE;

  function setStatus(text, tone = "neutral") {
    if (state.hasInputError && tone !== "err") {
      statusEl.textContent = state.inputErrorMsg || "Invalid clinical input.";
      statusEl.classList.toggle("ok", false);
      statusEl.classList.toggle("err", true);
      return;
    }
    statusEl.textContent = text;
    statusEl.classList.toggle("ok", tone === "ok");
    statusEl.classList.toggle("err", tone === "err");
  }

  function syncControls() {
    const validSource = !state.hasInputError && !state.readingFile &&
      state.sourceText.trim().length > 0;
    const hasStage1 = Boolean(state.stage1Snapshot);
    const hasCleanText = Boolean(state.redaction?.stage2ContextText?.trim());
    const packSnap = packBar?.getSnapshot?.() || null;
    const packState = packSnap?.state || "idle";

    if (state.ready.stage1) {
      deidBtn.textContent = state.stage1Busy ? "Scanning…" : "Scan Note";
      deidBtn.disabled = state.stage1Busy || !validSource;
    } else if (packState === "busy" || state.packing) {
      const pct = packSnap?.progress?.percent;
      deidBtn.textContent = Number.isFinite(pct) ? `Downloading… ${pct}%` : "Loading models…";
      deidBtn.disabled = true;
    } else if (packState === "unsupported") {
      deidBtn.textContent = "Unsupported device";
      deidBtn.disabled = true;
    } else {
      const kind = packSnap?.primaryAction?.kind;
      if (kind === "load") deidBtn.textContent = "Load & Scan";
      else if (kind === "retry") deidBtn.textContent = "Retry & Scan";
      else deidBtn.textContent = `Download & Scan (~${Math.round(TOTAL_PACK_SIZE_MB)} MB)`;
      deidBtn.disabled = state.stage1Busy || !validSource;
    }

    resetOverridesBtn.disabled = state.spanOverrides.size === 0 || !hasStage1;
    qaAskBtn.disabled = !state.ready.stage2 || state.stage2Busy || !hasStage1 || !hasCleanText ||
      !qaInput.value.trim();

    for (const btn of quickQuestionsEl.querySelectorAll("button[data-question]")) {
      btn.disabled = !state.ready.stage2 || state.stage2Busy || !hasStage1 || !hasCleanText;
      btn.setAttribute("aria-pressed", String(btn.dataset.question === state.activeQuestion));
    }

    const canExport = validSource && hasStage1 && hasCleanText;
    copyCleanBtn.disabled = !canExport;
    downloadTxtBtn.disabled = !canExport;
    downloadMdBtn.disabled = !canExport;
    downloadJsonBtn.disabled = !canExport;
    downloadCsvBtn.disabled = !canExport;

    for (const btn of presetRow.querySelectorAll("button[data-preset-id]")) {
      btn.setAttribute("aria-pressed", String(btn.dataset.presetId === state.presetId));
    }
    for (const btn of modeGroup.querySelectorAll("button[data-mode]")) {
      btn.setAttribute("aria-pressed", String(btn.dataset.mode === state.redactionMode));
    }
    for (const btn of hipaaToggles.querySelectorAll("button[data-hipaa]")) {
      btn.setAttribute("aria-pressed", String(state.enabledCategories.has(btn.dataset.hipaa)));
    }
  }

  function renderTruncationBanner() {
    if (state.hasInputError || !state.stage1Snapshot) {
      truncationBanner.hidden = true;
      truncationBanner.textContent = "";
      return;
    }
    const truncMsgs = [];
    if (state.stage1Snapshot.truncated) {
      truncMsgs.push(
        `DeID-BERT processed the first 512 WordPiece tokens (${state.stage1Snapshot.totalWordPieces} total tokens in note); trailing tokens beyond 512 were not scanned.`,
      );
    }
    if (state.stage2Snapshot?.truncated) {
      truncMsgs.push(
        `MobileBERT SQuAD2 read the first 512 tokens (${state.stage2Snapshot.rawTokenCount} total tokens with question).`,
      );
    }
    truncationBanner.hidden = truncMsgs.length === 0;
    truncationBanner.textContent = truncMsgs.join(" ");
  }

  function renderWorkbench() {
    workbenchEl.dataset.redactionMode = state.redactionMode;
    if (workbenchTitleEl) {
      workbenchTitleEl.textContent = state.sourceTitle || "Clinical Note Redaction";
    }
    if (state.hasInputError) {
      workbenchEl.replaceChildren(
        el("p", {
          class: "cv-empty-msg bad",
          textContent: state.inputErrorMsg || "Could not load clinical input.",
        }),
      );
      renderTruncationBanner();
      return;
    }

    if (!state.stage1Snapshot) {
      workbenchEl.replaceChildren(
        el("p", { class: "cv-raw-preview", textContent: state.sourceText }),
      );
      renderTruncationBanner();
      return;
    }

    renderTruncationBanner();

    const nodes = [];
    for (const seg of state.redaction.segments) {
      if (seg.kind === "text") {
        nodes.push(document.createTextNode(seg.text));
        continue;
      }
      const btn = el(
        "button",
        {
          type: "button",
          class: `phi-chip ${seg.activeRedacted ? "is-redacted" : "is-kept"}`,
          "data-group": seg.group,
          "data-span-id": seg.spanId,
          "aria-pressed": String(seg.activeRedacted),
          title: `${seg.hipaaCategory} (${(seg.score * 100).toFixed(0)}%) — click to ${
            seg.activeRedacted ? "Keep" : "Redact"
          }`,
        },
        el("span", { class: "phi-chip-tag", textContent: seg.hipaaCategory }),
        el("span", { class: "phi-chip-val", textContent: seg.displayText }),
        el("span", {
          class: "phi-chip-state",
          textContent: seg.activeRedacted ? "Redacted" : "Kept",
        }),
      );
      btn.addEventListener("click", () => toggleSpanOverride(seg.spanId, seg.activeRedacted));
      nodes.push(btn);
    }
    workbenchEl.replaceChildren(...nodes);
  }

  function renderLedger() {
    const ledger = state.redaction?.ledger || [];
    const stats = state.redaction?.stats ||
      { totalSpans: 0, redactedSpans: 0, keptSpans: 0, coveragePct: 100 };

    if (!state.stage1Snapshot) {
      ledgerSummary.textContent = "Awaiting Stage 1 scan";
      ledgerBody.replaceChildren(
        el(
          "tr",
          {},
          el("td", {
            colspan: "6",
            class: "muted",
            textContent: "Download & run Stage 1 (DeID-BERT) to inspect detected PHI spans.",
          }),
        ),
      );
      return;
    }

    if (!ledger.length) {
      ledgerSummary.textContent = "0 PHI spans detected";
      ledgerBody.replaceChildren(
        el(
          "tr",
          {},
          el("td", {
            colspan: "6",
            class: "muted",
            textContent: "No HIPAA Safe Harbor spans above the 0.50 confidence threshold.",
          }),
        ),
      );
      return;
    }

    ledgerSummary.textContent =
      `${stats.redactedSpans}/${stats.totalSpans} redacted (${stats.coveragePct}%)`;
    const rows = ledger.map((row) => {
      const isRedacted = row.status === "redacted";
      const toggleBtn = el("button", {
        type: "button",
        class: `secondary ledger-toggle-btn ${isRedacted ? "is-redacted" : "is-kept"}`,
        "aria-pressed": String(isRedacted),
        textContent: isRedacted ? "Keep" : "Redact",
      });
      toggleBtn.addEventListener("click", () => toggleSpanOverride(row.spanId, isRedacted));

      return el(
        "tr",
        { class: isRedacted ? "is-redacted" : "is-kept" },
        el("td", { textContent: String(row.index) }),
        el(
          "td",
          {},
          el("span", {
            class: "cv-cat-pill",
            "data-group": row.group,
            textContent: row.hipaaCategory,
          }),
        ),
        el("td", { class: "cv-mono", textContent: row.original }),
        el("td", { class: "cv-mono", textContent: row.replacement }),
        el("td", { class: "cv-mono", textContent: `${(row.score * 100).toFixed(1)}%` }),
        el("td", {}, toggleBtn),
      );
    });
    ledgerBody.replaceChildren(...rows);
  }

  function renderStage2Qa() {
    renderTruncationBanner();
    const cleanText = state.redaction?.stage2ContextText || "";
    const zCheck = state.redaction?.zeroPhiCheck ||
      { clean: true, leakedCount: 0, checkedCount: 0 };

    if (!state.stage1Snapshot) {
      zeroPhiBadge.textContent = "Stage 1 De-ID required before Q&A";
      zeroPhiBadge.className = "cv-zero-pill";
      qaVerdictCard.dataset.verdict = "idle";
      qaAnswerText.textContent =
        "Click Download & Scan above so chart Q&A only ever reads de-identified clinical text.";
      qaMetricsMeta.textContent = "Zero-PHI barrier active";
      qaContextEl.replaceChildren(
        el("span", {
          class: "muted",
          textContent: "De-identified chart text appears here after scanning the note.",
        }),
      );
      return;
    }

    if (zCheck.clean) {
      zeroPhiBadge.textContent =
        `Zero-PHI Verified · ${zCheck.checkedCount} redacted values absent`;
      zeroPhiBadge.className = "cv-zero-pill good";
    } else {
      zeroPhiBadge.textContent =
        `Overlap notice: ${zCheck.leakedCount} term(s) match unredacted text`;
      zeroPhiBadge.className = "cv-zero-pill warn";
    }

    const snap2 = state.stage2Snapshot;
    if (!snap2) {
      qaVerdictCard.dataset.verdict = state.stage2Busy ? "busy" : "idle";
      qaAnswerText.textContent = state.stage2Busy
        ? `Querying de-identified chart: "${state.activeQuestion}"…`
        : state.ready.stage2
        ? "Select a clinical quick-question or ask your own question against the de-identified chart."
        : "Enable local models below (Engine & Local Models) to query the de-identified chart.";
      qaMetricsMeta.textContent = `Context: ${cleanText.length} chars (de-identified)`;
      qaContextEl.replaceChildren(document.createTextNode(cleanText));
      return;
    }

    if (snap2.abstained) {
      qaVerdictCard.dataset.verdict = "abstained";
      qaAnswerText.textContent = "Not documented in chart (unanswerable)";
    } else {
      qaVerdictCard.dataset.verdict = "answered";
      qaAnswerText.textContent = snap2.topAnswer || "–";
    }

    const scorePct = ((snap2.topScore ?? 0) * 100).toFixed(1);
    const nullPct = ((snap2.nullProb ?? 0) * 100).toFixed(1);
    const marginTxt = Number.isFinite(snap2.logitMargin) ? snap2.logitMargin.toFixed(2) : "–";
    qaMetricsMeta.textContent =
      `Confidence ${scorePct}% · Null P([CLS]) ${nullPct}% · Logit margin ${marginTxt} · ${snap2.ms} ms · ${snap2.nanCount} NaN`;

    if (!snap2.abstained && snap2.located && snap2.start >= 0 && snap2.end > snap2.start) {
      const segs = segmentContextBySpan(cleanText, snap2.start, snap2.end);
      qaContextEl.replaceChildren(
        ...segs.map((s) =>
          s.highlighted
            ? el("mark", { class: "cv-qa-mark", textContent: s.text })
            : document.createTextNode(s.text)
        ),
      );
    } else {
      qaContextEl.replaceChildren(document.createTextNode(cleanText));
    }
  }

  function renderDiagnostics() {
    const s1Ready = state.ready.stage1;
    const s2Ready = state.ready.stage2;
    const s1Dev = state.stage1Meta?.device || (s1Ready ? "wasm" : "idle");
    const s2Dev = state.stage2Meta?.device || (s2Ready ? "wasm" : "idle");
    diagRuntimes.textContent =
      `S1 ${s1Dev.toUpperCase()} · S2 ${s2Dev.toUpperCase()} (${STAGE1_DTYPE}/${STAGE2_DTYPE})`;
    diagSizes.textContent = `${STAGE1_SIZE_MB} + ${STAGE2_SIZE_MB} MB`;

    const latParts = [];
    if (state.stage1Meta?.ms != null) latParts.push(`S1 ${state.stage1Meta.ms} ms`);
    if (state.stage2Meta?.ms != null) latParts.push(`S2 ${state.stage2Meta.ms} ms`);
    diagLatencies.textContent = latParts.length ? latParts.join(" · ") : "–";

    const hasS1Nan = Number.isFinite(state.stage1Meta?.nanCount);
    const hasS2Nan = Number.isFinite(state.stage2Meta?.nanCount);
    if (!hasS1Nan && !hasS2Nan) {
      diagNanCount.textContent = "–";
      diagNanCount.className = "";
    } else {
      const totalNan = (hasS1Nan ? state.stage1Meta.nanCount : 0) +
        (hasS2Nan ? state.stage2Meta.nanCount : 0);
      diagNanCount.textContent = `${totalNan} NaN`;
      diagNanCount.className = totalNan === 0 ? "good" : "bad";
    }

    if (!state.stage1Snapshot) {
      diagPhiCoverage.textContent = "–";
    } else {
      const st = state.redaction.stats;
      diagPhiCoverage.textContent =
        `${st.redactedSpans}/${st.totalSpans} spans (${st.coveragePct}%)`;
    }
  }

  function recomputeRedaction({ invalidateStage2 = true } = {}) {
    const spans = state.stage1Snapshot?.spans || [];
    state.redaction = applyRedactionPolicy(state.sourceText, spans, {
      mode: state.redactionMode,
      enabledCategories: state.enabledCategories,
      spanOverrides: state.spanOverrides,
    });
    if (invalidateStage2) {
      state.stage2Seq += 1;
      state.stage2Busy = false;
      state.stage2Snapshot = null;
      state.stage2Meta = null;
    }
    renderWorkbench();
    renderLedger();
    renderStage2Qa();
    renderDiagnostics();
    syncControls();
  }

  function renderAll() {
    renderWorkbench();
    renderLedger();
    renderStage2Qa();
    renderDiagnostics();
    syncControls();
  }

  // ── Input Ingestion (Presets, Upload, Drag-Drop, Paste, Editor) ────────────

  function loadClinicalSource({ text, title, format, presetId = null }) {
    state.uploadSeq += 1;
    state.stage1Seq += 1;
    state.stage2Seq += 1;
    state.stage1Busy = false;
    state.stage2Busy = false;
    state.readingFile = false;
    state.hasInputError = false;
    state.inputErrorMsg = null;

    state.presetId = presetId;
    state.sourceTitle = title;
    state.sourceText = text;
    state.sourceFormat = format;
    state.spanOverrides.clear();
    state.stage1Snapshot = null;
    state.stage2Snapshot = null;
    state.stage1Meta = null;
    state.stage2Meta = null;
    state.redaction = applyRedactionPolicy(text, [], {
      mode: state.redactionMode,
      enabledCategories: state.enabledCategories,
      spanOverrides: state.spanOverrides,
    });

    noteEditor.value = text;
    sourceMetaPill.textContent =
      `${format.toUpperCase()} · ${text.length} chars · 0 bytes uploaded`;
    renderAll();

    if (state.ready.stage1 && !state.packing) {
      void runStage1Deid({ chainStage2: true });
    } else {
      setStatus(
        `${title} loaded locally. Click Download & Scan above to de-identify PHI and query the sanitized chart.`,
      );
    }
  }

  function handleInputError(err) {
    state.uploadSeq += 1;
    state.stage1Seq += 1;
    state.stage2Seq += 1;
    state.stage1Busy = false;
    state.stage2Busy = false;
    state.readingFile = false;
    state.hasInputError = true;
    state.inputErrorMsg = String(err?.message || err || "Unable to read clinical note.");
    state.stage1Snapshot = null;
    state.stage2Snapshot = null;
    state.stage1Meta = null;
    state.stage2Meta = null;
    sourceMetaPill.textContent = "Invalid input";
    renderAll();
    setStatus(state.inputErrorMsg, "err");
  }

  async function selectPreset(presetId) {
    const preset = getClinicalPresetById(presetId) || CLINICAL_PRESETS[0];
    loadClinicalSource({
      text: preset.text,
      title: preset.label,
      format: "preset",
      presetId: preset.id,
    });
    return { ok: true, presetId: preset.id };
  }

  async function handleIncomingFile(file) {
    if (!file) return;
    const myUploadSeq = ++state.uploadSeq;
    state.readingFile = true;
    syncControls();
    try {
      if (file.size > MAX_UPLOAD_BYTES) {
        throw new Error(`"${file.name}" exceeds the 2 MB local clinical note limit.`);
      }
      const lower = String(file.name || "").toLowerCase();
      if (
        /\.(png|jpe?g|webp|gif|avif|bmp|ico|pdf|zip|gz|tar|mp3|wav|ogg|mp4|webm|wasm|onnx|bin)$/i
          .test(lower)
      ) {
        throw new Error(
          `Unsupported binary file "${file.name}". Upload a .txt, .md, .json, or .csv clinical note.`,
        );
      }
      const raw = await file.text();
      if (myUploadSeq !== state.uploadSeq) return;
      const parsed = parseUploadedClinicalInput(raw, file.name || "");
      state.readingFile = false;
      loadClinicalSource({
        text: parsed.text,
        title: file.name || "Uploaded Clinical Note",
        format: parsed.format,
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

  // ── Stage 1 -> Stage 2 Off-Main-Thread Pipeline ────────────────────────────

  async function runStage1Deid({ chainStage2 = true } = {}) {
    if (
      state.readingFile || state.hasInputError || !state.sourceText.trim() || !state.ready.stage1
    ) {
      return null;
    }

    const myUploadSeq = state.uploadSeq;
    const myStage1Seq = ++state.stage1Seq;
    const myDispose1 = clients.stage1.disposeSeq;

    state.stage1Busy = true;
    state.stage2Seq += 1;
    state.stage2Busy = false;
    state.stage2Snapshot = null;
    state.stage2Meta = null;
    syncControls();
    setStatus("Stage 1: Scanning note for 11 HIPAA PHI classes with DeID-BERT i2b2 (WASM q8)…");

    let res;
    try {
      res = await clients.stage1.request("analyze", {
        text: state.sourceText,
        minScore: state.minPhiScore,
      });
    } catch (err) {
      if (isDisposedError(err) || myDispose1 !== clients.stage1.disposeSeq) {
        return null;
      }
      if (myStage1Seq === state.stage1Seq && myUploadSeq === state.uploadSeq) {
        state.stage1Busy = false;
        syncControls();
        setStatus(`Stage 1 DeID-BERT failed: ${String(err?.message || err)}`, "err");
      }
      return null;
    }

    if (
      myUploadSeq !== state.uploadSeq ||
      myStage1Seq !== state.stage1Seq ||
      myDispose1 !== clients.stage1.disposeSeq
    ) {
      if (myStage1Seq === state.stage1Seq) {
        state.stage1Busy = false;
        syncControls();
      }
      return null;
    }

    const spans = normalizeDetectedSpans(res.spans, state.sourceText);
    state.stage1Snapshot = {
      spans,
      nanCount: Number.isFinite(Number(res.nanCount)) ? Number(res.nanCount) : 0,
      ms: Number.isFinite(Number(res.ms)) ? Number(res.ms) : 0,
      device: res.device || "wasm",
      dtype: res.dtype || STAGE1_DTYPE,
      tokenCount: res.tokenCount ?? 0,
      totalWordPieces: res.totalWordPieces ?? 0,
      truncated: Boolean(res.truncated),
    };
    state.stage1Meta = {
      ms: state.stage1Snapshot.ms,
      nanCount: state.stage1Snapshot.nanCount,
      device: state.stage1Snapshot.device,
      dtype: state.stage1Snapshot.dtype,
      truncated: state.stage1Snapshot.truncated,
    };

    // Reset stage1Busy BEFORE chaining Stage 2!
    state.stage1Busy = false;
    recomputeRedaction({ invalidateStage2: true });

    if (chainStage2 && state.ready.stage2 && state.activeQuestion.trim()) {
      await runStage2Qa();
    } else {
      const st = state.redaction.stats;
      setStatus(
        `Stage 1 complete: ${st.redactedSpans} PHI span(s) masked in ${state.stage1Meta.ms} ms (${state.stage1Meta.nanCount} NaN).`,
        "ok",
      );
    }
    return state.stage1Snapshot;
  }

  async function runStage2Qa(questionOverride = null) {
    if (
      state.readingFile ||
      state.hasInputError ||
      !state.ready.stage2 ||
      !state.stage1Snapshot
    ) {
      return null;
    }

    const question = String(questionOverride ?? state.activeQuestion ?? qaInput.value ?? "").trim();
    if (!question) {
      setStatus("Enter a clinical question to ask the de-identified chart.", "err");
      return null;
    }
    state.activeQuestion = question;
    qaInput.value = question;

    // Strictly pass ONLY the de-identified Stage 2 context string (never raw PHI).
    const cleanContext = state.redaction.stage2ContextText;
    if (!cleanContext.trim()) {
      setStatus("De-identified chart text is empty.", "err");
      return null;
    }

    const myUploadSeq = state.uploadSeq;
    const myStage2Seq = ++state.stage2Seq;
    const myDispose2 = clients.stage2.disposeSeq;

    state.stage2Busy = true;
    renderStage2Qa();
    syncControls();
    setStatus(`Stage 2: Querying zero-PHI chart with MobileBERT SQuAD2 ("${question}")…`);

    let res;
    try {
      res = await clients.stage2.request("answer", {
        question,
        context: cleanContext,
        topk: DEFAULT_QA_TOPK,
        threshold: state.qaThreshold,
        includeInternals: false,
      });
    } catch (err) {
      if (isDisposedError(err) || myDispose2 !== clients.stage2.disposeSeq) {
        return null;
      }
      if (myStage2Seq === state.stage2Seq && myUploadSeq === state.uploadSeq) {
        state.stage2Busy = false;
        syncControls();
        setStatus(`Stage 2 MobileBERT Q&A failed: ${String(err?.message || err)}`, "err");
      }
      return null;
    }

    if (
      !state.stage1Snapshot ||
      myUploadSeq !== state.uploadSeq ||
      myStage2Seq !== state.stage2Seq ||
      myDispose2 !== clients.stage2.disposeSeq ||
      cleanContext !== state.redaction?.stage2ContextText
    ) {
      if (myStage2Seq === state.stage2Seq) {
        state.stage2Busy = false;
        syncControls();
      }
      return null;
    }

    const top = res.answers?.[0] || null;
    const logitMargin = Number.isFinite(res.bestSpanLogitSum) && Number.isFinite(res.nullLogitSum)
      ? res.bestSpanLogitSum - res.nullLogitSum
      : Number(res.topScore ?? 0) - Number(res.nullProb ?? 0);

    state.stage2Snapshot = {
      question,
      abstained: Boolean(res.abstained),
      verdict: res.verdict || "",
      topAnswer: top?.answer || "",
      topScore: Number(res.topScore ?? top?.score ?? 0),
      start: Number.isInteger(top?.start) ? top.start : -1,
      end: Number.isInteger(top?.end) ? top.end : -1,
      located: Boolean(top?.located),
      nullProb: Number(res.nullProb ?? 0),
      logitMargin,
      threshold: Number(res.threshold ?? state.qaThreshold),
      ms: Number.isFinite(Number(res.ms)) ? Number(res.ms) : 0,
      nanCount: Number.isFinite(Number(res.nanCount)) ? Number(res.nanCount) : 0,
      rawTokenCount: res.rawTokenCount ?? 0,
      truncated: Boolean(res.truncated),
    };
    state.stage2Meta = {
      ms: state.stage2Snapshot.ms,
      nanCount: state.stage2Snapshot.nanCount,
      device: res.device || "wasm",
      dtype: res.dtype || STAGE2_DTYPE,
      truncated: state.stage2Snapshot.truncated,
    };

    state.stage2Busy = false;
    renderStage2Qa();
    renderDiagnostics();
    syncControls();

    const s1Nan = state.stage1Meta?.nanCount ?? 0;
    const s2Nan = state.stage2Meta?.nanCount ?? 0;
    const verdictLabel = state.stage2Snapshot.abstained
      ? "Not documented in chart (unanswerable)"
      : `"${state.stage2Snapshot.topAnswer}"`;
    setStatus(
      `Zero-PHI Q&A ready (${state.stage2Meta.ms} ms, ${s1Nan + s2Nan} NaN): ${verdictLabel}.`,
      "ok",
    );
    return state.stage2Snapshot;
  }

  function toggleSpanOverride(spanId, currentlyRedacted) {
    if (!state.stage1Snapshot) return;
    state.spanOverrides.set(spanId, currentlyRedacted ? "keep" : "redact");
    recomputeRedaction({ invalidateStage2: true });
    if (state.ready.stage2 && state.activeQuestion.trim()) {
      void runStage2Qa();
    } else {
      setStatus(`Updated span ${spanId} (${currentlyRedacted ? "kept" : "redacted"}) locally.`);
    }
  }

  // ── Loader Lifecycle Handlers ──────────────────────────────────────────────

  function onStageReady(stageId) {
    state.ready[stageId] = true;
    syncControls();

    if (state.hasInputError || state.readingFile || state.packing) return;

    if (stageId === "stage1") {
      if (!state.autoRanCore && !state.stage1Busy && !state.stage1Snapshot) {
        state.autoRanCore = true;
        setTimeout(() => {
          if (
            !state.packing &&
            !state.stage1Busy &&
            !state.stage1Snapshot &&
            !state.readingFile &&
            state.ready.stage1 &&
            !state.hasInputError
          ) {
            void runStage1Deid({ chainStage2: true });
          }
        }, 40);
      } else if (!state.stage1Snapshot && !state.stage1Busy) {
        void runStage1Deid({ chainStage2: true });
      }
    } else if (stageId === "stage2") {
      if (
        state.stage1Snapshot &&
        !state.stage2Snapshot &&
        !state.stage1Busy &&
        !state.stage2Busy &&
        state.activeQuestion.trim()
      ) {
        void runStage2Qa();
      }
    }
  }

  function onStageDispose(stageId) {
    state.ready[stageId] = false;
    const hadInputError = state.hasInputError;
    state.hasInputError = false;
    state.inputErrorMsg = null;
    if (hadInputError && state.sourceText.trim()) {
      sourceMetaPill.textContent =
        `${state.sourceFormat.toUpperCase()} · ${state.sourceText.length} chars · 0 bytes uploaded`;
    }

    if (stageId === "stage1") {
      state.stage1Seq += 1;
      state.stage1Busy = false;
      state.stage1Snapshot = null;
      state.stage1Meta = null;
      state.stage2Seq += 1;
      state.stage2Busy = false;
      state.stage2Snapshot = null;
      state.stage2Meta = null;
      state.spanOverrides.clear();
      state.redaction = applyRedactionPolicy(state.sourceText, [], {
        mode: state.redactionMode,
        enabledCategories: state.enabledCategories,
      });
      renderAll();

      const s2Snap = stage2Loader?.getSnapshot?.();
      if (
        s2Snap &&
        !s2Snap.isReleased &&
        s2Snap.operation !== "releasing" &&
        s2Snap.operation !== "clearing" &&
        s2Snap.isReady
      ) {
        setStatus(
          "Stage 1 (DeID-BERT) released from memory. Stage 2 (MobileBERT SQuAD2) remains ready.",
        );
      } else {
        setStatus("All loaded models released from memory. Weights stay cached on your device.");
      }
    } else if (stageId === "stage2") {
      state.stage2Seq += 1;
      state.stage2Busy = false;
      state.stage2Snapshot = null;
      state.stage2Meta = null;
      if (hadInputError) renderWorkbench();
      renderStage2Qa();
      renderDiagnostics();
      syncControls();

      const s1Snap = stage1Loader?.getSnapshot?.();
      if (
        s1Snap &&
        !s1Snap.isReleased &&
        s1Snap.operation !== "releasing" &&
        s1Snap.operation !== "clearing" &&
        s1Snap.isReady
      ) {
        setStatus(
          "Stage 2 (MobileBERT SQuAD2) released from memory. Stage 1 (DeID-BERT) remains ready.",
        );
      } else {
        setStatus("All loaded models released from memory. Weights stay cached on your device.");
      }
    }
  }

  function onStageError(stageId, err) {
    state.ready[stageId] = false;
    if (stageId === "stage1") state.stage1Busy = false;
    if (stageId === "stage2") state.stage2Busy = false;
    syncControls();
    setStatus(`${STAGE_LABELS[stageId] || stageId} failed: ${String(err?.message || err)}`, "err");
  }

  stage1Loader = createModelLoader({
    mount: $("loader-stage1"),
    group: false,
    label: "Stage 1 · DeID-BERT i2b2 (108.5 MB)",
    model: {
      modelId: "onnx-community/deid_bert_i2b2-ONNX",
      runtime: "transformers.js",
      dtype: "q8",
      sizeMB: STAGE1_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => clients.stage1.load(onProgress),
    onReady: () => onStageReady("stage1"),
    onError: (err) => onStageError("stage1", err),
    dispose: () => clients.stage1.dispose("Stage 1 DeID-BERT released from memory"),
    onDispose: () => onStageDispose("stage1"),
  });

  stage2Loader = createModelLoader({
    mount: $("loader-stage2"),
    group: false,
    label: "Stage 2 · MobileBERT SQuAD2 (26.9 MB)",
    model: {
      modelId: "onnx-community/mobilebert-uncased-squad-v2-ONNX",
      runtime: "transformers.js",
      dtype: "q8",
      sizeMB: STAGE2_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => clients.stage2.load(onProgress),
    onReady: () => onStageReady("stage2"),
    onError: (err) => onStageError("stage2", err),
    dispose: () => clients.stage2.dispose("Stage 2 MobileBERT SQuAD2 released from memory"),
    onDispose: () => onStageDispose("stage2"),
  });

  for (const [id, ldr] of [["stage1", stage1Loader], ["stage2", stage2Loader]]) {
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
      loaders: [stage1Loader, stage2Loader],
      title: "Clinical Vault Local Models (~135.4 MB)",
      description:
        "Downloads and initialises on-device note redaction (108.5 MB) and chart Q&A (26.9 MB) off the main thread.",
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
        if (!anyTeardown && vaultProgressEl) {
          const pct = packSnap.progress?.percent;
          vaultProgressEl.hidden = false;
          if (packSnap.progress?.indeterminate || pct == null) {
            vaultProgressEl.removeAttribute("value");
          } else {
            vaultProgressEl.max = 100;
            vaultProgressEl.value = pct;
          }
          setStatus(packSnap.activeStageText || packSnap.statusText || "Loading local models…");
        }
      }
      state.packing = isBusy;
      syncControls();
      if (wasPacking && !state.packing) {
        if (vaultProgressEl) {
          vaultProgressEl.hidden = true;
          vaultProgressEl.value = 0;
        }
        const wasTeardown = packTeardownSeen;
        packTeardownSeen = false;
        if (wasTeardown) return;
        queueMicrotask(() => {
          if (state.packing || state.hasInputError || state.readingFile) return;
          if (state.ready.stage1 && !state.stage1Snapshot && !state.stage1Busy) {
            state.autoRanCore = true;
            void runStage1Deid({ chainStage2: true });
          } else if (
            state.stage1Snapshot &&
            state.ready.stage2 &&
            !state.stage2Snapshot &&
            !state.stage2Busy &&
            state.activeQuestion.trim()
          ) {
            void runStage2Qa();
          }
        });
      }
    });
  }

  // ── UI Bindings ────────────────────────────────────────────────────────────

  presetRow.replaceChildren(
    ...CLINICAL_PRESETS.map((p) => {
      const btn = el(
        "button",
        {
          type: "button",
          class: "cv-preset-btn",
          "data-preset-id": p.id,
          "aria-pressed": String(p.id === state.presetId),
          title: `${p.label} — ${p.summary}`,
        },
        el("span", { class: "cv-preset-title", textContent: p.label }),
        el("span", { class: "cv-preset-badge", textContent: p.badge }),
      );
      btn.addEventListener("click", () => {
        void selectPreset(p.id);
      });
      return btn;
    }),
  );

  modeGroup.replaceChildren(
    ...REDACTION_MODES.map((m) => {
      const btn = el("button", {
        type: "button",
        class: "secondary cv-mode-btn",
        "data-mode": m.id,
        "aria-pressed": String(m.id === state.redactionMode),
        title: m.hint,
        textContent: m.label,
      });
      btn.addEventListener("click", () => {
        if (state.redactionMode === m.id) return;
        state.redactionMode = m.id;
        recomputeRedaction({ invalidateStage2: true });
        if (state.ready.stage2 && state.stage1Snapshot && state.activeQuestion.trim()) {
          void runStage2Qa();
        }
      });
      return btn;
    }),
  );

  hipaaToggles.replaceChildren(
    ...HIPAA_CATEGORIES.map((cat) => {
      const btn = el(
        "button",
        {
          type: "button",
          class: "secondary hipaa-chip",
          "data-hipaa": cat.id,
          "data-group": cat.group,
          "aria-pressed": String(state.enabledCategories.has(cat.id)),
          title: cat.hipaaRef,
        },
        el("span", { class: "hipaa-chip-code", textContent: cat.shortLabel }),
        el("span", { class: "hipaa-chip-label", textContent: cat.label }),
      );
      btn.addEventListener("click", () => {
        if (state.enabledCategories.has(cat.id)) {
          state.enabledCategories.delete(cat.id);
        } else {
          state.enabledCategories.add(cat.id);
        }
        // Clear individual overrides within this category so the category toggle takes full effect.
        for (const sp of state.stage1Snapshot?.spans || []) {
          if (sp.hipaaCategory === cat.id) state.spanOverrides.delete(sp.spanId);
        }
        recomputeRedaction({ invalidateStage2: true });
        if (state.ready.stage2 && state.stage1Snapshot && state.activeQuestion.trim()) {
          void runStage2Qa();
        }
      });
      return btn;
    }),
  );

  quickQuestionsEl.replaceChildren(
    ...DEFAULT_QUICK_QUESTIONS.map((q) => {
      const btn = el("button", {
        type: "button",
        class: "secondary quick-q-btn",
        "data-question": q.question,
        "aria-pressed": String(q.question === state.activeQuestion),
        textContent: q.label,
      });
      btn.addEventListener("click", () => {
        state.activeQuestion = q.question;
        qaInput.value = q.question;
        syncControls();
        void runStage2Qa(q.question);
      });
      return btn;
    }),
  );

  qaInput.value = state.activeQuestion;
  qaInput.addEventListener("input", syncControls);

  qaThresholdSelect.value = String(state.qaThreshold);
  qaThresholdSelect.addEventListener("change", () => {
    const val = Number(qaThresholdSelect.value);
    state.qaThreshold = Number.isFinite(val) ? val : DEFAULT_QA_THRESHOLD;
    if (state.ready.stage2 && state.stage1Snapshot && state.activeQuestion.trim()) {
      void runStage2Qa();
    }
  });

  qaForm.addEventListener("submit", (e) => {
    e.preventDefault();
    void runStage2Qa(qaInput.value);
  });

  deidBtn.addEventListener("click", async () => {
    if (state.ready.stage1) {
      void runStage1Deid({ chainStage2: true });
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
      if (state.ready.stage1) {
        void runStage1Deid({ chainStage2: true });
        return;
      }
      setStatus("Starting local model download (~135 MB, cached for offline reuse)…");
      await packBar.triggerPrimaryAction();
    }
  });

  resetOverridesBtn.addEventListener("click", () => {
    state.spanOverrides.clear();
    recomputeRedaction({ invalidateStage2: true });
    if (state.ready.stage2 && state.stage1Snapshot && state.activeQuestion.trim()) {
      void runStage2Qa();
    }
  });

  applyNoteBtn.addEventListener("click", () => {
    if (state.readingFile) return;
    try {
      const parsed = parseUploadedClinicalInput(noteEditor.value, "");
      loadClinicalSource({
        text: parsed.text,
        title: "Custom Clinical Note",
        format: parsed.format,
        presetId: null,
      });
    } catch (err) {
      handleInputError(err);
    }
  });

  function buildExport(kind) {
    if (state.readingFile || state.hasInputError || !state.stage1Snapshot) return null;
    if (kind === "txt") {
      return {
        filename: "clinical-vault-clean-note.txt",
        mime: "text/plain;charset=utf-8",
        content: formatCleanNoteTxt(state.redaction),
      };
    }
    if (kind === "csv") {
      return {
        filename: "clinical-vault-phi-ledger.csv",
        mime: "text/csv;charset=utf-8",
        content: formatPhiLedgerCsv(state.redaction.ledger),
      };
    }
    if (kind === "md") {
      return {
        filename: "clinical-vault-audit-report.md",
        mime: "text/markdown;charset=utf-8",
        content: formatClinicalAuditMarkdown({
          presetTitle: state.sourceTitle,
          redactionResult: state.redaction,
          qaResult: state.stage2Snapshot,
          stage1Meta: state.stage1Meta,
          stage2Meta: state.stage2Meta,
        }),
      };
    }
    return {
      filename: "clinical-vault-audit-report.json",
      mime: "application/json;charset=utf-8",
      content: formatClinicalAuditJson({
        presetTitle: state.sourceTitle,
        redactionResult: state.redaction,
        qaResult: state.stage2Snapshot,
        stage1Meta: state.stage1Meta,
        stage2Meta: state.stage2Meta,
      }),
    };
  }

  copyCleanBtn.addEventListener("click", async () => {
    const clean = formatCleanNoteTxt(state.redaction);
    if (!clean) return;
    try {
      if (!navigator.clipboard?.writeText) {
        throw new Error("Clipboard API unavailable in this browser context.");
      }
      await navigator.clipboard.writeText(clean);
      setStatus("Copied de-identified clean note to clipboard.", "ok");
    } catch (err) {
      setStatus(`Clipboard copy failed: ${String(err?.message || err)}`, "err");
    }
  });

  downloadTxtBtn.addEventListener("click", () => {
    const exp = buildExport("txt");
    if (exp) triggerBlobDownload(exp.filename, exp.content, exp.mime);
  });
  downloadMdBtn.addEventListener("click", () => {
    const exp = buildExport("md");
    if (exp) triggerBlobDownload(exp.filename, exp.content, exp.mime);
  });
  downloadJsonBtn.addEventListener("click", () => {
    const exp = buildExport("json");
    if (exp) triggerBlobDownload(exp.filename, exp.content, exp.mime);
  });
  downloadCsvBtn.addEventListener("click", () => {
    const exp = buildExport("csv");
    if (exp) triggerBlobDownload(exp.filename, exp.content, exp.mime);
  });

  let dragDepth = 0;
  function clearDropHover() {
    dragDepth = 0;
    delete workspaceFrame.dataset.dropHover;
  }

  noteFileInput.addEventListener("change", () => {
    clearDropHover();
    const file = noteFileInput.files?.[0];
    noteFileInput.value = "";
    if (file) void handleIncomingFile(file);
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
    void handleIncomingFile(files[0]);
  });

  // Paste listener: check e.defaultPrevented and ignore editable targets for plain text.
  window.addEventListener("paste", (e) => {
    if (e.defaultPrevented) return;
    const files = e.clipboardData?.files;
    if (files && files.length > 0) {
      e.preventDefault();
      void handleIncomingFile(files[0]);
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
        const parsed = parseUploadedClinicalInput(text, "");
        loadClinicalSource({
          text: parsed.text,
          title: "Pasted Clinical Note",
          format: parsed.format,
          presetId: null,
        });
      } catch (err) {
        handleInputError(err);
      }
    }
  });

  if (typeof window !== "undefined" && window.launchQueue?.setConsumer) {
    window.launchQueue.setConsumer(async (launchParams) => {
      const handle = launchParams?.files?.[0];
      if (!handle || typeof handle.getFile !== "function") return;
      try {
        const file = await handle.getFile();
        await handleIncomingFile(file);
      } catch (err) {
        handleInputError(err);
      }
    });
  }

  const webMcp = registerClinicalWebMcpTools({
    getSnapshot: () => ({
      title: state.sourceTitle,
      presetId: state.presetId,
      mode: state.redactionMode,
      enabledCategories: [...state.enabledCategories],
      ready: { ...state.ready },
      cleanNote: state.redaction.stage2ContextText,
      zeroPhiCheck: state.redaction.zeroPhiCheck,
      stats: state.redaction.stats,
      qa: state.stage2Snapshot,
    }),
    selectPreset: (id) => selectPreset(id),
    askQuestion: (q) => runStage2Qa(q),
    buildExport: (kind) => buildExport(kind),
  });

  window.addEventListener("pagehide", () => {
    webMcp.cleanup();
    clients.stage1.dispose("Page unloading");
    clients.stage2.dispose("Page unloading");
    revokePendingDownloads();
  });

  void selectPreset(CLINICAL_PRESETS[0].id);

  return {
    state,
    clients,
    loaders: { stage1: stage1Loader, stage2: stage2Loader },
    packBar,
    selectPreset,
    handleIncomingFile,
    runStage1Deid,
    runStage2Qa,
    buildExport,
  };
}
