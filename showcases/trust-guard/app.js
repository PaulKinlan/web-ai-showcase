// Trust Guard Studio Controller (/showcases/trust-guard/, standalone PWA: guard.webai.show)
// Chains 3 audited on-device CPU WASM Web Workers off the main thread with zero duplicate runtimes:
//   1. Phishing Classifier & Occlusion Saliency (64 MB q8 WASM): ./stage1-phishing-worker.js
//   2. 201-Language & Mixed-Script Detector (28 MB q8 WASM):    ./stage2-lang-worker.js
//   3. MobileBERT-MNLI Social-Engineering Tactics (25 MB int8):   ./stage3-nli-worker.js
//
// Zero DOM access at module top level so Node unit tests can import StageWorkerClient,
// WORKER_URLS, isDisposedError, applyThreatHighlights, wirePasteText, and registerTrustGuardWebMcpTools.

import {
  ALERT_POSTURE_MODES,
  analyzeMessageForensics,
  buildThreatHighlightSpans,
  computeTrustRiskSummary,
  DEFAULT_ALERT_THRESHOLD,
  DISCLAIMER_TEXT,
  evaluateLocaleAudit,
  formatFloresLabel,
  formatIncidentJson,
  formatIncidentMarkdown,
  formatTriageCsv,
  getMessagePresetById,
  MAX_UPLOAD_BYTES,
  MESSAGE_PRESETS,
  parseMessageUpload,
  redactSensitiveTokens,
  segmentMessageClauses,
  segmentTextByHighlights,
  STAGE1_DTYPE,
  STAGE1_REPO,
  STAGE1_SIZE_MB,
  STAGE2_DTYPE,
  STAGE2_REPO,
  STAGE2_SIZE_MB,
  STAGE3_DTYPE,
  STAGE3_REPO,
  STAGE3_SIZE_MB,
  TACTIC_SPECS,
} from "./trust-core.mjs";

export const WORKER_URLS = Object.freeze({
  stage1: new URL("./stage1-phishing-worker.js", import.meta.url),
  stage2: new URL("./stage2-lang-worker.js", import.meta.url),
  stage3: new URL("./stage3-nli-worker.js", import.meta.url),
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
  "tg-url-risk",
  "tg-homoglyph",
  "tg-urgency",
  "tg-credential",
  "tg-redacted",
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

export function applyThreatHighlights(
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
      const key = `tg-${sp.kind}`;
      if (!byKind.has(key)) byKind.set(key, []);
      byKind.get(key).push(range);
      rangeCount += 1;
    }

    for (const [key, ranges] of byKind.entries()) {
      const hl = new HighlightCtor(...ranges);
      hl.priority = key === "tg-homoglyph" || key === "tg-redacted"
        ? 3
        : key === "tg-url-risk"
        ? 2
        : 1;
      cssObj.highlights.set(key, hl);
    }
    return { mode: "css-highlights", rangeCount };
  }

  // Accessible <mark> DOM fallback using pure TextNode + <mark> elements (zero innerHTML).
  const segments = segmentTextByHighlights(text, spans);
  const nodes = segments.map((seg) => {
    if (!seg.kind) return doc.createTextNode(seg.text);
    const mark = doc.createElement("mark");
    mark.className = `tg-mark tg-mark-${seg.kind}`;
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

// ── Paste & Drop Wiring Helpers ──────────────────────────────────────────────

export function wirePasteText(
  { target = globalThis.window, doc = globalThis.document, onFiles, onText } = {},
) {
  if (!target || typeof target.addEventListener !== "function") return () => {};
  const handler = (e) => {
    if (e.defaultPrevented) return;
    const files = e.clipboardData?.files;
    if (files && files.length > 0) {
      e.preventDefault();
      onFiles?.(files);
      return;
    }
    const active = doc?.activeElement;
    if (
      active &&
      (active.tagName === "TEXTAREA" || active.tagName === "INPUT" || active.isContentEditable)
    ) {
      return;
    }
    const text = e.clipboardData?.getData?.("text/plain");
    if (text && text.trim()) {
      e.preventDefault();
      onText?.(text);
    }
  };
  target.addEventListener("paste", handler);
  return () => target.removeEventListener?.("paste", handler);
}

// ── WebMCP Progressive Registration (2-Arg registerTool + AbortController) ───

export function registerTrustGuardWebMcpTools(
  api,
  { doc = globalThis.document, nav = globalThis.navigator, controller = null } = {},
) {
  const mc = nav?.modelContext || doc?.modelContext;
  if (!mc || typeof mc.registerTool !== "function") {
    return { registered: [], cleanup: () => {} };
  }
  const ac = controller || new AbortController();
  const signal = ac.signal;
  const toolDefs = [
    {
      name: "inspect_message_security",
      description:
        "Inspect the current message security posture (0-100 risk score, Stage 1 phishing verdict, Stage 2 201-language audit, Stage 3 MobileBERT social-engineering tactics, and deterministic header/URL/homoglyph indicators).",
      inputSchema: {
        type: "object",
        properties: {
          rawText: {
            type: "string",
            description: "Optional raw email/message text to load and scan.",
          },
        },
      },
      annotations: { readOnlyHint: false },
      execute: async ({ rawText } = {}) => api.inspectMessageSecurity(rawText),
    },
    {
      name: "extract_url_forensics",
      description:
        "Extract URLs, domains, IP literals, punycode xn-- labels, Reply-To vs From mismatches, and mixed-script homoglyph skeletons from the active or supplied message.",
      inputSchema: {
        type: "object",
        properties: {
          rawText: {
            type: "string",
            description: "Optional message text to inspect deterministically.",
          },
        },
      },
      annotations: { readOnlyHint: true },
      execute: async ({ rawText } = {}) => api.extractUrlForensics(rawText),
    },
    {
      name: "trust_guard_select_preset",
      description:
        "Load one of the 4 Trust Guard presets (bec-wire, bank-otp, mixed-script-punycode, legit-receipt).",
      inputSchema: {
        type: "object",
        properties: {
          presetId: {
            type: "string",
            enum: ["bec-wire", "bank-otp", "mixed-script-punycode", "legit-receipt"],
          },
        },
        required: ["presetId"],
      },
      execute: async ({ presetId } = {}) => api.selectPreset(presetId),
    },
    {
      name: "trust_guard_redact_message",
      description:
        "Return a redacted safe copy of the current message with emails, IPv4 addresses, OTP/PIN codes, account numbers, and phone numbers scrubbed.",
      inputSchema: { type: "object", properties: {} },
      annotations: { readOnlyHint: true },
      execute: async () => api.getRedactedCopy(),
    },
    {
      name: "trust_guard_export",
      description:
        "Build a local Security Triage Report export in Markdown (.md), OWASP formula-safe CSV (.csv), or JSON bundle (.json).",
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
      // Progressive enhancement: ignore unsupported signature or duplicate registration.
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

export function initTrustGuard({ createModelLoader, createModelPack, initStudioBar = null }) {
  const $ = (id) => document.getElementById(id);

  const shell = initStudioBar ? initStudioBar() : { isStandalone: false };
  if (shell?.isStandalone) {
    const back = $("studioBack");
    if (back) back.href = "https://webai.show/showcases/";
  }

  const presetRow = $("presetRow");
  const messageFileInput = $("messageFileInput");
  const workspaceFrame = $("workspaceFrame");
  const statusEl = $("guardStatus");
  const scanProgressEl = $("scanProgress");
  const sourceMetaPill = $("sourceMetaPill");

  const thresholdDial = $("thresholdDial");
  const thresholdValuePill = $("thresholdValuePill");
  const postureChips = $("postureChips");
  const scanBtn = $("scanBtn");
  const attrBtn = $("attrBtn");
  const redactToggleBtn = $("redactToggleBtn");
  const cancelBtn = $("cancelBtn");

  const diagVerdictEl = $("diagVerdict");
  const diagForensicsEl = $("diagForensics");
  const diagLocaleEl = $("diagLocale");
  const diagTacticEl = $("diagTactic");
  const diagTimingEl = $("diagTiming");

  const riskDialRing = $("riskDialRing");
  const riskDialScore = $("riskDialScore");
  const riskDialVerdict = $("riskDialVerdict");
  const riskDialSub = $("riskDialSub");
  const phishClassBars = $("phishClassBars");

  const clauseSelector = $("clauseSelector");
  const highlightModeToggle = $("highlightModeToggle");
  const highlightModePill = $("highlightModePill");
  const redactionBadge = $("redactionBadge");
  const clauseHeatmapSurface = $("clauseHeatmapSurface");
  const saliencyChipsEl = $("saliencyChips");
  const saliencyMetaEl = $("saliencyMeta");

  const rawMessageEditor = $("rawMessageEditor");
  const applyMessageBtn = $("applyMessageBtn");

  const headerAlignmentList = $("headerAlignmentList");
  const envelopeHeadersEl = $("envelopeHeaders");
  const mailSheetEl = $("mailSheet");
  const emailSubjectEl = $("radar-h");
  const inboxCountLabel = $("inboxCountLabel");
  const indicatorList = $("indicatorList");
  const urlForensicsBody = $("urlForensicsBody");
  const forensicsSummaryPill = $("forensicsSummaryPill");

  const localeSummaryPill = $("localeSummaryPill");
  const localeBarsEl = $("localeBars");
  const clauseLocaleRow = $("clauseLocaleRow");

  const tacticSummaryPill = $("tacticSummaryPill");
  const tacticBarsEl = $("tacticBars");

  const copyRedactedBtn = $("copyRedactedBtn");
  const copyTicketBtn = $("copyTicketBtn");
  const exportMdBtn = $("exportMdBtn");
  const exportCsvBtn = $("exportCsvBtn");
  const exportJsonBtn = $("exportJsonBtn");
  const disclaimerText = $("disclaimerText");

  const clients = {
    stage1: new StageWorkerClient({
      label: "Stage 1 · Phishing Classifier (DistilBERT)",
      workerUrl: WORKER_URLS.stage1,
      resultTypes: ["result", "attr"],
      supportsDispose: true,
    }),
    stage2: new StageWorkerClient({
      label: "Stage 2 · 201-Lang Detector (mBERT)",
      workerUrl: WORKER_URLS.stage2,
      resultTypes: ["result"],
      supportsDispose: true,
    }),
    stage3: new StageWorkerClient({
      label: "Stage 3 · Tactic NLI (MobileBERT-MNLI)",
      workerUrl: WORKER_URLS.stage3,
      resultTypes: ["result"],
      supportsDispose: true,
    }),
  };

  const STAGE_LABELS = {
    stage1: "Phishing DistilBERT",
    stage2: "mBERT 201-Lang",
    stage3: "MobileBERT-MNLI",
  };

  let s1ReleasedAt = -Infinity;
  let s2ReleasedAt = -Infinity;
  let s3ReleasedAt = -Infinity;

  const state = {
    presetId: MESSAGE_PRESETS[0].id,
    title: MESSAGE_PRESETS[0].label,
    fileName: MESSAGE_PRESETS[0].fileName,
    expectedLocale: MESSAGE_PRESETS[0].expectedLocale,
    rawText: MESSAGE_PRESETS[0].rawText,
    format: "eml",
    hasInputError: false,
    inputErrorMsg: null,
    readingFile: false,

    forensics: null,
    clauses: [],
    selectedClauseId: "all",
    redactedMode: false,
    redaction: null,
    threshold: DEFAULT_ALERT_THRESHOLD,
    preferCustomHighlights: supportsCustomHighlights(),

    phishResult: null,
    occlusionResult: null,
    langResult: null,
    langAudit: null,
    tacticResults: [],

    uploadSeq: 0,
    scanSeq: 0,
    attrSeq: 0,
    sourceVersion: 0,
    busy: { scan: false, attr: false },

    ready: { stage1: false, stage2: false, stage3: false },
    stageSnap: { stage1: null, stage2: null, stage3: null },
    timings: { stage1Ms: null, stage2Ms: null, stage3Ms: null },
    packing: false,
    autoRunTimer: null,
  };

  const loaders = {};
  let packBar = null;

  disclaimerText.textContent = DISCLAIMER_TEXT;
  thresholdDial.value = state.threshold.toFixed(2);
  highlightModeToggle.checked = state.preferCustomHighlights;
  highlightModeToggle.disabled = !supportsCustomHighlights();

  function anyBusy() {
    return state.busy.scan || state.busy.attr;
  }

  function setStatus(text, tone = "neutral") {
    if (state.hasInputError && tone !== "err") {
      statusEl.textContent = state.inputErrorMsg || "Invalid message input.";
      statusEl.classList.toggle("ok", false);
      statusEl.classList.toggle("err", true);
      return;
    }
    statusEl.textContent = text;
    statusEl.classList.toggle("ok", tone === "ok");
    statusEl.classList.toggle("err", tone === "err");
  }

  function clearInputError() {
    state.hasInputError = false;
    state.inputErrorMsg = null;
    if (statusEl.classList.contains("err")) {
      setStatus("Ready for local triage.", "neutral");
    }
    syncControls();
  }

  function setScanProgress(done, total) {
    if (!total || done >= total) {
      scanProgressEl.hidden = true;
      scanProgressEl.value = 0;
      scanProgressEl.max = 100;
      return;
    }
    scanProgressEl.hidden = false;
    scanProgressEl.max = total;
    scanProgressEl.value = done;
  }

  function currentSummary() {
    return computeTrustRiskSummary({
      forensics: state.forensics,
      phishResult: state.phishResult,
      langAudit: state.langAudit,
      tacticResults: state.tacticResults,
      threshold: state.threshold,
    });
  }

  function syncControls() {
    const validDoc = !state.hasInputError && !state.readingFile && Boolean(state.rawText.trim());
    const busyNow = anyBusy();
    const anyReady = state.ready.stage1 || state.ready.stage2 || state.ready.stage3;
    const packSnap = packBar?.getSnapshot?.() || null;
    const packState = packSnap?.state || "idle";

    if (anyReady) {
      scanBtn.textContent = busyNow ? "Scanning…" : "Scan Message";
      scanBtn.disabled = !validDoc || busyNow;
    } else if (packState === "busy" || state.packing) {
      const pct = packSnap?.progress?.percent;
      scanBtn.textContent = Number.isFinite(pct) ? `Downloading… ${pct}%` : "Loading models…";
      scanBtn.disabled = true;
    } else if (packState === "unsupported") {
      scanBtn.textContent = "Unsupported device";
      scanBtn.disabled = true;
    } else {
      const kind = packSnap?.primaryAction?.kind;
      if (kind === "load") scanBtn.textContent = "Load & Scan";
      else if (kind === "retry") scanBtn.textContent = "Retry & Scan";
      else {
        scanBtn.textContent = `Download & Scan (~${
          Math.round(STAGE1_SIZE_MB + STAGE2_SIZE_MB + STAGE3_SIZE_MB)
        } MB)`;
      }
      scanBtn.disabled = !validDoc || busyNow;
    }

    attrBtn.disabled = !validDoc || !state.ready.stage1 || busyNow;
    redactToggleBtn.disabled = !validDoc;
    redactToggleBtn.setAttribute("aria-pressed", String(state.redactedMode));
    redactToggleBtn.textContent = state.redactedMode
      ? "Show Original"
      : `Redact Sensitive (${state.redaction?.counts?.total ?? 0})`;
    cancelBtn.disabled = !busyNow;
    cancelBtn.hidden = !busyNow;

    copyRedactedBtn.disabled = !validDoc;
    copyTicketBtn.disabled = !validDoc;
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
  }

  function renderDialAndStage1() {
    const summary = currentSummary();
    diagVerdictEl.textContent = state.hasInputError
      ? "Invalid"
      : `${summary.score}/100 · ${summary.verdict.split(" · ")[0]}`;
    diagVerdictEl.className = summary.tier === "high"
      ? "bad"
      : summary.tier === "elevated"
      ? "warn"
      : "good";

    riskDialRing.style.setProperty("--dial-pct", String(summary.score));
    riskDialRing.dataset.tier = summary.tier;
    if (mailSheetEl) mailSheetEl.dataset.tier = summary.tier;
    riskDialScore.textContent = state.hasInputError ? "–" : String(summary.score);
    riskDialVerdict.textContent = state.hasInputError ? "INVALID" : summary.verdict;
    riskDialVerdict.className = `tg-dial-verdict ${
      summary.tier === "high" ? "bad" : summary.tier === "elevated" ? "warn" : "good"
    }`;
    riskDialSub.textContent =
      `${summary.modelsReadyCount}/3 models + deterministic forensics · τ = ${
        state.threshold.toFixed(2)
      }`;

    if (state.phishResult?.classes?.length) {
      phishClassBars.replaceChildren(
        ...state.phishResult.classes.map(([name, val]) => {
          const pct = Math.round(Number(val) * 100);
          const isThreat = name.startsWith("phish");
          return el(
            "div",
            { class: "tg-bar-row" },
            el("span", { class: `tg-bar-label ${isThreat ? "bad" : "good"}`, textContent: name }),
            el(
              "div",
              { class: "tg-bar-track", role: "presentation" },
              el("div", {
                class: `tg-bar-fill ${isThreat ? "is-bad" : "is-good"}`,
                style: `inline-size:${pct}%`,
              }),
            ),
            el("span", { class: "tg-bar-val", textContent: `${pct}%` }),
          );
        }),
      );
    } else {
      phishClassBars.replaceChildren(
        el("p", {
          class: "tg-empty-msg",
          textContent:
            "Click Download & Scan above to score phishing and malicious-link probabilities locally.",
        }),
      );
    }

    const indCount = state.forensics?.indicators?.length ?? 0;
    const hostCount = state.forensics?.urlsAndDomains?.length ?? 0;
    diagForensicsEl.textContent = state.forensics
      ? `${indCount} alert${indCount === 1 ? "" : "s"} · ${hostCount} host${
        hostCount === 1 ? "" : "s"
      }`
      : "–";

    diagLocaleEl.textContent = state.langAudit?.ready
      ? `${state.langAudit.topCode}${state.langAudit.scriptRisk ? " · MIXED SCRIPT" : ""}`
      : "–";

    const topTactic = state.tacticResults?.length
      ? [...state.tacticResults].sort((a, b) => b.score - a.score)[0]
      : null;
    diagTacticEl.textContent = topTactic
      ? `${topTactic.shortLabel} (${Math.round(topTactic.score * 100)}%)`
      : "–";

    const tParts = [];
    if (state.timings.stage1Ms != null) tParts.push(`S1 ${state.timings.stage1Ms} ms`);
    if (state.timings.stage2Ms != null) tParts.push(`S2 ${state.timings.stage2Ms} ms`);
    if (state.timings.stage3Ms != null) tParts.push(`S3 ${state.timings.stage3Ms} ms`);
    if (summary.modelsReadyCount > 0) tParts.push(`${summary.nanTotal} NaN`);
    diagTimingEl.textContent = tParts.length ? tParts.join(" · ") : "–";
  }

  function renderClauseHeatmap() {
    if (state.hasInputError || !state.clauses.length) {
      clauseSelector.replaceChildren();
      clauseHeatmapSurface.textContent = state.inputErrorMsg ||
        "Select a message preset or upload a file.";
      highlightModePill.textContent = "Highlight: idle";
      redactionBadge.textContent = "0 tokens redacted";
      return;
    }

    const chips = [
      el("button", {
        type: "button",
        class: "secondary tg-clause-chip",
        "data-clause-id": "all",
        "aria-pressed": String(state.selectedClauseId === "all"),
        textContent: `Full Body (${state.clauses.length} clauses)`,
      }),
      ...state.clauses.map((c) =>
        el("button", {
          type: "button",
          class: "secondary tg-clause-chip",
          "data-clause-id": c.id,
          "aria-pressed": String(state.selectedClauseId === c.id),
          textContent: `${c.clauseNumber} (${c.wordCount}w)`,
        })
      ),
    ];
    for (const btn of chips) {
      btn.addEventListener("click", () => {
        state.selectedClauseId = btn.dataset.clauseId;
        renderClauseHeatmap();
      });
    }
    clauseSelector.replaceChildren(...chips);

    const activeClause = state.selectedClauseId === "all"
      ? null
      : state.clauses.find((c) => c.id === state.selectedClauseId);
    const rawView = activeClause
      ? activeClause.text
      : state.clauses.map((c) => `[${c.clauseNumber}] ${c.text}`).join("\n\n");

    const viewText = state.redactedMode ? redactSensitiveTokens(rawView).redactedText : rawView;
    const spans = buildThreatHighlightSpans(viewText);
    const hlRes = applyThreatHighlights(clauseHeatmapSurface, viewText, spans, {
      preferCustomHighlights: state.preferCustomHighlights,
    });
    highlightModePill.textContent = hlRes.mode === "css-highlights"
      ? `CSS.highlights (${hlRes.rangeCount} ranges)`
      : `<mark> DOM (${hlRes.rangeCount} spans)`;

    const c = state.redaction?.counts || { total: 0 };
    redactionBadge.textContent = state.redactedMode
      ? `Redacted mode ON (${c.total} tokens scrubbed)`
      : `${c.total} sensitive token${c.total === 1 ? "" : "s"} detected`;
  }

  function renderOcclusionSaliency() {
    const attr = state.occlusionResult;
    if (!attr || !attr.words?.length) {
      saliencyMetaEl.textContent = state.ready.stage1
        ? "Click Explain Words to run N+1 occlusion"
        : "Awaiting Stage 1";
      saliencyChipsEl.replaceChildren(
        el("p", {
          class: "tg-empty-msg",
          textContent: state.ready.stage1
            ? 'Run "Explain Risk" to compute real log-odds threat pull per phrase.'
            : "Click Download & Scan above to inspect phrase-level risk explanations.",
        }),
      );
      return;
    }

    saliencyMetaEl.textContent =
      `${attr.words.length} words · ${attr.ms} ms · ${attr.nanCount} NaN${
        attr.truncated ? ` (first ${attr.words.length}/${attr.totalWords})` : ""
      }`;
    const maxAbs = Math.max(1e-4, ...attr.attributions.map((v) => Math.abs(v)));
    saliencyChipsEl.replaceChildren(
      ...attr.words.map((word, idx) => {
        const delta = Number(attr.attributions[idx] ?? 0);
        const weight = Math.min(1, Math.abs(delta) / maxAbs);
        const pct = Math.round(weight * 55);
        const tokenColor = delta >= 0 ? "var(--bad)" : "var(--good)";
        return el("span", {
          class: "tg-saliency-word",
          style:
            `background: color-mix(in srgb, ${tokenColor} ${pct}%, transparent); border-color: color-mix(in srgb, ${tokenColor} ${
              Math.max(18, pct)
            }%, var(--border));`,
          title: `${delta >= 0 ? "+" : ""}${delta.toFixed(3)} log-odds toward PHISHING`,
          textContent: word,
        });
      }),
    );
  }

  function renderForensicsPanel() {
    const f = state.forensics;
    if (!f || state.hasInputError) {
      forensicsSummaryPill.textContent = "No message";
      headerAlignmentList.replaceChildren();
      if (envelopeHeadersEl) envelopeHeadersEl.replaceChildren();
      if (emailSubjectEl) emailSubjectEl.textContent = "Email Message Reader";
      indicatorList.replaceChildren();
      urlForensicsBody.replaceChildren();
      return;
    }

    const detPct = Math.round(f.deterministicScore * 100);
    forensicsSummaryPill.textContent = `${f.indicators.length} alert${
      f.indicators.length === 1 ? "" : "s"
    } · ${detPct}/100 pre-scan`;

    if (emailSubjectEl) {
      emailSubjectEl.textContent = f.headers.subject || state.title || "Email Message";
    }
    const hasMismatch = f.indicators.some((ind) =>
      /reply-to|return-path|mismatch|spoof|auth/i.test(`${ind.title} ${ind.detail}`)
    );
    if (envelopeHeadersEl) {
      const envRows = [
        ["From", f.headers.from || "(no From header)", false],
        [
          "Reply-To",
          f.headers.replyTo || "(matches From)",
          Boolean(f.headers.replyTo && hasMismatch),
        ],
        [
          "Return-Path",
          f.headers.returnPath || "(not supplied)",
          Boolean(f.headers.returnPath && hasMismatch),
        ],
      ];
      if (f.headers.authResults) {
        envRows.push([
          "Auth",
          f.headers.authResults,
          /fail|softfail|none/i.test(f.headers.authResults),
        ]);
      }
      envelopeHeadersEl.replaceChildren(
        ...envRows.map(([k, v, warn]) =>
          el(
            "div",
            { class: `tg-env-row${warn ? " is-alert" : ""}` },
            el("dt", { textContent: k }),
            el("dd", { textContent: v }),
          )
        ),
      );
    }

    const headerRows = [
      ["From", f.headers.from || "(no From header)"],
      ["Reply-To", f.headers.replyTo || "(none)"],
      ["Return-Path", f.headers.returnPath || "(none)"],
      ["Subject", f.headers.subject || "(no Subject header)"],
      ["Auth-Results", f.headers.authResults || "(not supplied)"],
    ];
    headerAlignmentList.replaceChildren(
      ...headerRows.map(([k, v]) =>
        el(
          "div",
          { class: "tg-kv-row" },
          el("dt", { textContent: k }),
          el("dd", { textContent: v }),
        )
      ),
    );

    if (f.indicators.length) {
      indicatorList.replaceChildren(
        ...f.indicators.map((ind) =>
          el(
            "li",
            { class: `tg-ind-item is-${ind.severity}` },
            el("span", {
              class: `tg-sev-badge is-${ind.severity}`,
              textContent: ind.severity.toUpperCase(),
            }),
            el(
              "div",
              { class: "tg-ind-copy" },
              el("strong", { textContent: ind.title }),
              el("p", { textContent: ind.detail }),
            ),
          )
        ),
      );
    } else {
      indicatorList.replaceChildren(
        el("li", {
          class: "tg-ind-item is-clean",
          textContent:
            "Zero header spoofing, IP-literal URL, punycode, or mixed-script homoglyph flags.",
        }),
      );
    }

    if (f.urlsAndDomains.length) {
      urlForensicsBody.replaceChildren(
        ...f.urlsAndDomains.map((u) => {
          const hostText = u.confusable?.isSuspicious
            ? `${u.host} (looks like "${u.confusable.skeleton}")`
            : u.host || u.raw;
          return el(
            "tr",
            {},
            el("td", { class: "tg-mono-cell", textContent: u.kind.toUpperCase() }),
            el("td", { class: "tg-wrap-cell", textContent: hostText }),
            el("td", {
              class: "tg-wrap-cell",
              textContent: u.flags.length ? u.flags.join(", ") : "clean",
            }),
            el(
              "td",
              {},
              el("span", {
                class: `tg-sev-badge is-${u.riskLevel}`,
                textContent: u.riskLevel.toUpperCase(),
              }),
            ),
          );
        }),
      );
    } else {
      urlForensicsBody.replaceChildren(
        el(
          "tr",
          {},
          el("td", {
            colspan: "4",
            class: "tg-empty-msg",
            textContent: "No URLs or email domains extracted.",
          }),
        ),
      );
    }
  }

  function renderLocalePanel() {
    const audit = state.langAudit;
    const raw = state.langResult;
    if (!audit?.ready || !raw?.scores?.length) {
      localeSummaryPill.textContent = state.ready.stage2 ? "Ready to scan" : "Awaiting Stage 2";
      localeBarsEl.replaceChildren(
        el("p", {
          class: "tg-empty-msg",
          textContent:
            "Load Stage 2 (mBERT 201-Lang, 28 MB) to detect locale impersonation & mixed scripts.",
        }),
      );
      clauseLocaleRow.replaceChildren();
      return;
    }

    localeSummaryPill.textContent = `${audit.topCode} · ${(audit.topScore * 100).toFixed(1)}%${
      audit.mixedLanguages ? " · Multi-Lang" : ""
    }`;

    localeBarsEl.replaceChildren(
      ...raw.scores.slice(0, 4).map((s, idx) => {
        const pct = Math.round(s.score * 100);
        return el(
          "div",
          { class: "tg-bar-row" },
          el("span", {
            class: `tg-bar-label ${idx === 0 ? "good" : ""}`,
            textContent: formatFloresLabel(s.label),
          }),
          el(
            "div",
            { class: "tg-bar-track", role: "presentation" },
            el("div", {
              class: `tg-bar-fill ${idx === 0 ? "is-accent" : ""}`,
              style: `inline-size:${pct}%`,
            }),
          ),
          el("span", { class: "tg-bar-val", textContent: `${pct}%` }),
        );
      }),
    );

    if (raw.clauseLanguages?.length) {
      clauseLocaleRow.replaceChildren(
        ...raw.clauseLanguages.map((cl) =>
          el("span", {
            class: `tg-locale-pill ${cl.label !== audit.topCode ? "is-shift" : ""}`,
            textContent: `${cl.clauseNumber}: ${cl.label} ${(cl.score * 100).toFixed(0)}%`,
          })
        ),
      );
    } else {
      clauseLocaleRow.replaceChildren();
    }
  }

  function renderTacticPanel() {
    if (!state.tacticResults?.length) {
      tacticSummaryPill.textContent = state.ready.stage3 ? "Ready to score" : "Awaiting model";
      tacticBarsEl.replaceChildren(
        el("p", {
          class: "tg-empty-msg",
          textContent:
            "Click Download & Scan above to evaluate social-engineering persuasion tactics.",
        }),
      );
      return;
    }

    const sorted = [...state.tacticResults].sort((a, b) => b.score - a.score);
    const flaggedCount = sorted.filter((t) => t.score >= state.threshold).length;
    tacticSummaryPill.textContent = `${flaggedCount}/${sorted.length} tactics >= τ ${
      state.threshold.toFixed(2)
    }`;

    tacticBarsEl.replaceChildren(
      ...sorted.map((t) => {
        const pct = Math.round(t.score * 100);
        const flagged = t.score >= state.threshold;
        return el(
          "div",
          { class: `tg-tactic-card ${flagged ? "is-flagged" : ""}` },
          el(
            "div",
            { class: "tg-tactic-head" },
            el("strong", { textContent: t.label }),
            el("span", {
              class: `tg-sev-badge ${flagged ? "is-high" : "is-clean"}`,
              textContent: `${pct}%`,
            }),
          ),
          el(
            "div",
            { class: "tg-bar-track", role: "presentation" },
            el("div", {
              class: `tg-bar-fill ${flagged ? "is-bad" : "is-accent"}`,
              style: `inline-size:${pct}%`,
            }),
          ),
          el("p", {
            class: "tg-tactic-meta",
            textContent: `Entail ${(t.entailment * 100).toFixed(0)}% · Neutral ${
              (t.neutral * 100).toFixed(0)
            }% · Contra ${(t.contradiction * 100).toFixed(0)}% — ${t.mitigation}`,
          }),
        );
      }),
    );
  }

  function renderAll() {
    renderDialAndStage1();
    renderClauseHeatmap();
    renderOcclusionSaliency();
    renderForensicsPanel();
    renderLocalePanel();
    renderTacticPanel();
    syncControls();
  }

  // ── Input Loading & Validation ─────────────────────────────────────────────

  function loadMessageDocument(
    { rawText, fileName, title, presetId = null, expectedLocale = "eng_Latn" },
  ) {
    const parsed = parseMessageUpload(rawText, fileName);
    const clauses = segmentMessageClauses(parsed.text);
    const forensics = analyzeMessageForensics(parsed.text);
    const redaction = redactSensitiveTokens(parsed.text);

    state.uploadSeq += 1;
    state.scanSeq += 1;
    state.attrSeq += 1;
    state.sourceVersion += 1;
    state.readingFile = false;
    state.hasInputError = false;
    state.inputErrorMsg = null;
    state.busy.scan = false;
    state.busy.attr = false;

    state.presetId = presetId;
    state.title = title;
    state.fileName = fileName;
    state.expectedLocale = expectedLocale;
    state.rawText = parsed.text;
    state.format = parsed.format;
    state.clauses = clauses;
    state.selectedClauseId = "all";
    state.forensics = forensics;
    state.redaction = redaction;

    state.phishResult = null;
    state.occlusionResult = null;
    state.langResult = null;
    state.langAudit = null;
    state.tacticResults = [];
    state.timings = { stage1Ms: null, stage2Ms: null, stage3Ms: null };

    rawMessageEditor.value = parsed.text;
    sourceMetaPill.textContent =
      `${parsed.format.toUpperCase()} · ${clauses.length} clauses · ${forensics.urlsAndDomains.length} hosts · 0 bytes uploaded`;
    setScanProgress(0, 0);
    renderAll();

    if ((state.ready.stage1 || state.ready.stage2 || state.ready.stage3) && !state.packing) {
      void runSecurityPipeline();
    } else {
      setStatus(
        `${title} checked locally (${forensics.indicators.length} header & link alert${
          forensics.indicators.length === 1 ? "" : "s"
        }). Click Download & Scan above for full 3-model AI triage.`,
      );
    }
  }

  function handleInputError(err) {
    state.uploadSeq += 1;
    state.scanSeq += 1;
    state.attrSeq += 1;
    state.sourceVersion += 1;
    state.readingFile = false;
    state.busy.scan = false;
    state.busy.attr = false;
    state.hasInputError = true;
    state.inputErrorMsg = String(err?.message || err || "Unable to parse message.");
    state.clauses = [];
    state.forensics = null;
    state.redaction = null;
    sourceMetaPill.textContent = "Invalid input";
    setScanProgress(0, 0);
    renderAll();
    setStatus(state.inputErrorMsg, "err");
  }

  async function selectPreset(presetId) {
    const preset = getMessagePresetById(presetId) || MESSAGE_PRESETS[0];
    try {
      loadMessageDocument({
        rawText: preset.rawText,
        fileName: preset.fileName,
        title: preset.label,
        presetId: preset.id,
        expectedLocale: preset.expectedLocale,
      });
      return { ok: true, presetId: preset.id, clauses: state.clauses.length };
    } catch (err) {
      handleInputError(err);
      return { ok: false, error: state.inputErrorMsg };
    }
  }

  async function handleIncomingFiles(fileList) {
    const files = Array.from(fileList || []).filter(Boolean);
    if (!files.length) return;
    const myUploadSeq = ++state.uploadSeq;
    state.readingFile = true;
    syncControls();
    try {
      const parts = [];
      let totalSize = 0;
      for (const file of files) {
        totalSize += file.size || 0;
        if (totalSize > MAX_UPLOAD_BYTES) {
          throw new Error("Uploaded message exceeds the 2 MB local limit.");
        }
        const raw = await file.text();
        if (myUploadSeq !== state.uploadSeq) return;
        const parsed = parseMessageUpload(raw, file.name || "");
        parts.push(parsed.text);
      }
      const primaryName = files.length === 1 ? files[0].name : `${files.length} Messages`;
      loadMessageDocument({
        rawText: parts.join("\n\n---\n\n"),
        fileName: files[0].name || "",
        title: primaryName || "Uploaded Message",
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

  // ── 3-Model Off-Main-Thread Triage Pipeline ────────────────────────────────

  async function runSecurityPipeline({ includeOcclusion = false } = {}) {
    if (
      state.readingFile ||
      state.hasInputError ||
      !state.rawText.trim() ||
      (!state.ready.stage1 && !state.ready.stage2 && !state.ready.stage3)
    ) {
      return null;
    }

    const myScanSeq = ++state.scanSeq;
    const mySourceVer = state.sourceVersion;
    const d1 = clients.stage1.disposeSeq;
    const d2 = clients.stage2.disposeSeq;
    const d3 = clients.stage3.disposeSeq;

    state.busy.scan = true;
    syncControls();

    const isStale = () => myScanSeq !== state.scanSeq || mySourceVer !== state.sourceVersion;
    const bodyForModels = state.forensics?.bodyText || state.rawText;
    const fullText = state.rawText;
    const totalSteps = (state.ready.stage1 ? 1 : 0) + (state.ready.stage2 ? 1 : 0) +
      (state.ready.stage3 ? 1 : 0);
    let doneSteps = 0;

    try {
      if (state.ready.stage1 && d1 === clients.stage1.disposeSeq) {
        setScanProgress(doneSteps, totalSteps);
        setStatus("Stage 1: Running DistilBERT phishing & URL classifier locally…");
        try {
          const r1 = await clients.stage1.request("run", { text: fullText });
          if (isStale() || d1 !== clients.stage1.disposeSeq) return null;
          state.phishResult = {
            threat: Number(r1.threat ?? 0),
            safe: Number(r1.safe ?? 0),
            label: r1.label,
            classes: r1.classes || [],
            nanCount: Number(r1.nanCount ?? 0),
            ms: Number(r1.ms ?? 0),
          };
          state.timings.stage1Ms = Number(r1.ms ?? 0);
          doneSteps += 1;
          renderAll();
          await yieldToMain();
        } catch (err) {
          if (!isDisposedError(err) && d1 === clients.stage1.disposeSeq) throw err;
        }
      }

      if (isStale()) return null;

      if (state.ready.stage2 && d2 === clients.stage2.disposeSeq) {
        setScanProgress(doneSteps, totalSteps);
        setStatus("Stage 2: Running mBERT 201-language & mixed-script audit locally…");
        try {
          const r2 = await clients.stage2.request("run", {
            text: bodyForModels,
            clauses: state.clauses,
          });
          if (isStale() || d2 !== clients.stage2.disposeSeq) return null;
          state.langResult = r2;
          state.langAudit = evaluateLocaleAudit(r2, state.forensics, state.expectedLocale);
          state.timings.stage2Ms = Number(r2.ms ?? 0);
          doneSteps += 1;
          renderAll();
          await yieldToMain();
        } catch (err) {
          if (!isDisposedError(err) && d2 === clients.stage2.disposeSeq) throw err;
        }
      }

      if (isStale()) return null;

      if (state.ready.stage3 && d3 === clients.stage3.disposeSeq) {
        setScanProgress(doneSteps, totalSteps);
        setStatus("Stage 3: Scoring 5 social-engineering tactics via MobileBERT-MNLI…");
        try {
          const r3 = await clients.stage3.request("tactics", {
            premise: fullText,
            tactics: TACTIC_SPECS,
          });
          if (isStale() || d3 !== clients.stage3.disposeSeq) return null;
          state.tacticResults = Array.isArray(r3.tactics) ? r3.tactics : [];
          state.timings.stage3Ms = Number(r3.ms ?? 0);
          doneSteps += 1;
          renderAll();
          await yieldToMain();
        } catch (err) {
          if (!isDisposedError(err) && d3 === clients.stage3.disposeSeq) throw err;
        }
      }

      if (isStale()) return null;
      setScanProgress(totalSteps, totalSteps);
      const summary = currentSummary();
      setStatus(
        `Triage complete: ${summary.verdict} (${summary.score}/100, ${summary.modelsReadyCount}/3 models, ${summary.nanTotal} NaN).`,
        "ok",
      );

      if (includeOcclusion && state.ready.stage1 && !state.occlusionResult) {
        void runWordOcclusion();
      }
      return summary;
    } catch (err) {
      if (isStale() || isDisposedError(err)) return null;
      setStatus(`Security pipeline failed: ${String(err?.message || err)}`, "err");
      return null;
    } finally {
      if (myScanSeq === state.scanSeq) {
        state.busy.scan = false;
        setScanProgress(0, 0);
        syncControls();
      }
    }
  }

  async function runWordOcclusion() {
    if (state.readingFile || state.hasInputError || !state.rawText.trim() || !state.ready.stage1) {
      return null;
    }
    const myAttrSeq = ++state.attrSeq;
    const mySourceVer = state.sourceVersion;
    const d1 = clients.stage1.disposeSeq;
    state.busy.attr = true;
    syncControls();
    setStatus("Running Stage 1 word-occlusion saliency (N+1 batched passes)…");

    try {
      const target = state.forensics?.bodyText || state.rawText;
      const res = await clients.stage1.request("attribute", { text: target });
      if (
        myAttrSeq !== state.attrSeq ||
        mySourceVer !== state.sourceVersion ||
        d1 !== clients.stage1.disposeSeq
      ) {
        return null;
      }
      state.occlusionResult = res;
      renderAll();
      setStatus(
        `Occlusion attribution ready across ${
          res.words?.length ?? 0
        } words (${res.ms} ms, ${res.nanCount} NaN).`,
        "ok",
      );
      return res;
    } catch (err) {
      if (isDisposedError(err) || myAttrSeq !== state.attrSeq || d1 !== clients.stage1.disposeSeq) {
        return null;
      }
      setStatus(`Occlusion attribution failed: ${String(err?.message || err)}`, "err");
      return null;
    } finally {
      if (myAttrSeq === state.attrSeq) {
        state.busy.attr = false;
        syncControls();
      }
    }
  }

  function cancelActiveRun() {
    if (!anyBusy()) return;
    state.scanSeq += 1;
    state.attrSeq += 1;
    state.busy.scan = false;
    state.busy.attr = false;
    setScanProgress(0, 0);
    renderAll();
    setStatus("Scan cancelled cleanly. Partial model verdicts retained.");
  }

  // ── Loader & Model Pack Lifecycle ──────────────────────────────────────────

  function scheduleAutoScan() {
    if (state.autoRunTimer) clearTimeout(state.autoRunTimer);
    state.autoRunTimer = setTimeout(() => {
      state.autoRunTimer = null;
      if (
        state.packing || state.hasInputError || state.readingFile || anyBusy() ||
        !state.rawText.trim()
      ) {
        return;
      }
      const needsRun = (state.ready.stage1 && !state.phishResult) ||
        (state.ready.stage2 && !state.langAudit) ||
        (state.ready.stage3 && !state.tacticResults.length);
      if (needsRun) {
        void runSecurityPipeline();
      }
    }, 60);
  }

  function onStageReady(stageId) {
    state.ready[stageId] = true;
    syncControls();
    if (state.hasInputError || state.readingFile || state.packing) return;
    scheduleAutoScan();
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
        const siblingLoader = loaders[id];
        const snap = siblingLoader?.getSnapshot?.();
        if (snap) {
          return (
            !snap.isReleased &&
            snap.state !== "released" &&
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
      return "All loaded models released from memory. Weights remain cached locally.";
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
    if (anyBusy()) {
      state.scanSeq += 1;
      state.attrSeq += 1;
      state.busy.scan = false;
      state.busy.attr = false;
      setScanProgress(0, 0);
    }
    if (!state.hasInputError) {
      setStatus(formatSiblingReleaseMessage(stageId));
    }
    renderAll();
  }

  function onStageError(stageId, err) {
    state.ready[stageId] = false;
    if (anyBusy()) {
      state.scanSeq += 1;
      state.attrSeq += 1;
      state.busy.scan = false;
      state.busy.attr = false;
      setScanProgress(0, 0);
    }
    syncControls();
    setStatus(`${STAGE_LABELS[stageId] || stageId} failed: ${String(err?.message || err)}`, "err");
  }

  loaders.stage1 = createModelLoader({
    mount: $("loader-stage1"),
    group: false,
    label: "Stage 1 · Phishing Classifier",
    model: {
      modelId: "onnx-community/phishing-email-detection-distilbert_v2.4.1-ONNX",
      runtime: "transformers.js",
      dtype: STAGE1_DTYPE,
      sizeMB: STAGE1_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => clients.stage1.load(onProgress),
    onReady: () => onStageReady("stage1"),
    onError: (err) => onStageError("stage1", err),
    dispose: () => clients.stage1.dispose("Stage 1 Phishing Classifier released from memory"),
    onDispose: () => onStageDispose("stage1"),
  });

  loaders.stage2 = createModelLoader({
    mount: $("loader-stage2"),
    group: false,
    label: "Stage 2 · 201-Lang Detector",
    model: {
      modelId: "onnx-community/language_detection-ONNX",
      runtime: "transformers.js",
      dtype: STAGE2_DTYPE,
      sizeMB: STAGE2_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => clients.stage2.load(onProgress),
    onReady: () => onStageReady("stage2"),
    onError: (err) => onStageError("stage2", err),
    dispose: () => clients.stage2.dispose("Stage 2 201-Lang Detector released from memory"),
    onDispose: () => onStageDispose("stage2"),
  });

  loaders.stage3 = createModelLoader({
    mount: $("loader-stage3"),
    group: false,
    label: "Stage 3 · Social-Engineering NLI",
    model: {
      modelId: "Xenova/mobilebert-uncased-mnli",
      runtime: "transformers.js",
      dtype: STAGE3_DTYPE,
      sizeMB: STAGE3_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => clients.stage3.load(onProgress),
    onReady: () => onStageReady("stage3"),
    onError: (err) => onStageError("stage3", err),
    dispose: () => clients.stage3.dispose("Stage 3 Social-Engineering NLI released from memory"),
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
      title: "Trust Guard Local Models (~117 MB)",
      description:
        "Downloads and initialises phishing detection (64 MB), language & script check (28 MB), and social-engineering tactics (25 MB) off the main thread.",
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
          scanProgressEl.hidden = false;
          if (packSnap.progress?.indeterminate || pct == null) {
            scanProgressEl.removeAttribute("value");
          } else {
            scanProgressEl.max = 100;
            scanProgressEl.value = pct;
          }
          const stageTxt = packSnap.activeStageText || packSnap.statusText || "Loading models…";
          setStatus(stageTxt);
        }
      }
      state.packing = isBusy;
      syncControls();
      if (wasPacking && !state.packing) {
        if (!anyBusy()) setScanProgress(0, 0);
        const wasTeardown = packTeardownSeen;
        packTeardownSeen = false;
        if (wasTeardown) return;
        queueMicrotask(() => {
          if (state.packing || state.hasInputError || state.readingFile || anyBusy()) return;
          if (
            (state.ready.stage1 || state.ready.stage2 || state.ready.stage3) && state.rawText.trim()
          ) {
            void runSecurityPipeline();
          }
        });
      }
    });
  }

  // ── UI Event Bindings ──────────────────────────────────────────────────────

  if (inboxCountLabel) {
    inboxCountLabel.textContent = `Inbox (${MESSAGE_PRESETS.length})`;
  }

  presetRow.replaceChildren(
    ...MESSAGE_PRESETS.map((p) => {
      const btn = el(
        "button",
        {
          type: "button",
          class: "tg-preset-btn",
          "data-preset-id": p.id,
          "aria-pressed": String(p.id === state.presetId),
          title: `${p.label} — ${p.summary}`,
        },
        el("span", { class: "tg-preset-title", textContent: p.label }),
        el("span", { class: "tg-preset-badge", textContent: p.badge }),
      );
      btn.addEventListener("click", () => {
        clearInputError();
        void selectPreset(p.id);
      });
      return btn;
    }),
  );

  postureChips.replaceChildren(
    ...ALERT_POSTURE_MODES.map((m) => {
      const btn = el("button", {
        type: "button",
        class: "secondary tg-posture-btn",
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

  thresholdDial.addEventListener("input", () => {
    const val = Number(thresholdDial.value);
    if (Number.isFinite(val)) {
      state.threshold = Math.max(0.25, Math.min(0.85, val));
      renderAll();
    }
  });

  highlightModeToggle.addEventListener("change", () => {
    state.preferCustomHighlights = Boolean(highlightModeToggle.checked);
    renderClauseHeatmap();
  });

  redactToggleBtn.addEventListener("click", () => {
    state.redactedMode = !state.redactedMode;
    renderClauseHeatmap();
    syncControls();
  });

  scanBtn.addEventListener("click", async () => {
    const anyReady = state.ready.stage1 || state.ready.stage2 || state.ready.stage3;
    if (anyReady) {
      void runSecurityPipeline();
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
      if (state.ready.stage1 || state.ready.stage2 || state.ready.stage3) {
        void runSecurityPipeline();
        return;
      }
      setStatus("Starting local model download (~117 MB, cached for offline reuse)…");
      await packBar.triggerPrimaryAction();
    }
  });
  attrBtn.addEventListener("click", () => {
    void runWordOcclusion();
  });
  cancelBtn.addEventListener("click", cancelActiveRun);

  rawMessageEditor.addEventListener("input", clearInputError);
  applyMessageBtn.addEventListener("click", () => {
    if (state.readingFile) return;
    try {
      clearInputError();
      loadMessageDocument({
        rawText: rawMessageEditor.value,
        fileName: "custom-message.eml",
        title: "Custom Pasted / Edited Message",
        presetId: null,
      });
    } catch (err) {
      handleInputError(err);
    }
  });

  function buildExport(kind) {
    if (state.readingFile || state.hasInputError || !state.forensics) return null;
    const summary = currentSummary();
    if (kind === "csv") {
      return {
        filename: "trust-guard-forensics.csv",
        mime: "text/csv;charset=utf-8",
        content: formatTriageCsv({
          forensics: state.forensics,
          phishResult: state.phishResult,
          langAudit: state.langAudit,
          tacticResults: state.tacticResults,
        }),
      };
    }
    if (kind === "md") {
      return {
        filename: "trust-guard-incident-ticket.md",
        mime: "text/markdown;charset=utf-8",
        content: formatIncidentMarkdown({
          title: state.title,
          format: state.format,
          summary,
          forensics: state.forensics,
          phishResult: state.phishResult,
          langAudit: state.langAudit,
          tacticResults: state.tacticResults,
          redactedText: state.redaction?.redactedText || "",
          timings: state.timings,
        }),
      };
    }
    return {
      filename: "trust-guard-triage-bundle.json",
      mime: "application/json;charset=utf-8",
      content: formatIncidentJson({
        title: state.title,
        format: state.format,
        summary,
        forensics: state.forensics,
        phishResult: state.phishResult,
        langAudit: state.langAudit,
        tacticResults: state.tacticResults,
        redaction: state.redaction,
        timings: state.timings,
      }),
    };
  }

  async function copyText(text, successMsg) {
    try {
      if (!navigator.clipboard?.writeText) {
        throw new Error("Clipboard API unavailable in this browser context.");
      }
      await navigator.clipboard.writeText(text);
      setStatus(successMsg, "ok");
    } catch (err) {
      setStatus(`Clipboard copy failed: ${String(err?.message || err)}`, "err");
    }
  }

  copyRedactedBtn.addEventListener("click", () => {
    if (!state.redaction) return;
    void copyText(
      state.redaction.redactedText,
      `Copied redacted message (${state.redaction.counts.total} sensitive tokens scrubbed).`,
    );
  });

  copyTicketBtn.addEventListener("click", () => {
    const exp = buildExport("md");
    if (exp) void copyText(exp.content, "Copied Markdown Security Triage Ticket to clipboard.");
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

  messageFileInput.addEventListener("change", () => {
    clearDropHover();
    clearInputError();
    const files = Array.from(messageFileInput.files || []);
    messageFileInput.value = "";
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
    clearInputError();
    void handleIncomingFiles(files);
  });

  const cleanupPaste = wirePasteText({
    target: window,
    doc: document,
    onFiles: (files) => {
      clearInputError();
      void handleIncomingFiles(files);
    },
    onText: (text) => {
      try {
        clearInputError();
        loadMessageDocument({
          rawText: text,
          fileName: "pasted-message.eml",
          title: "Pasted Message",
          presetId: null,
        });
      } catch (err) {
        handleInputError(err);
      }
    },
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

  const webMcp = registerTrustGuardWebMcpTools({
    inspectMessageSecurity: async (rawText) => {
      if (typeof rawText === "string" && rawText.trim()) {
        loadMessageDocument({
          rawText,
          fileName: "webmcp-message.eml",
          title: "WebMCP Message",
          presetId: null,
        });
        if (state.ready.stage1 || state.ready.stage2 || state.ready.stage3) {
          await runSecurityPipeline();
        }
      }
      return {
        title: state.title,
        format: state.format,
        ready: { ...state.ready },
        summary: currentSummary(),
        forensics: state.forensics,
        phishResult: state.phishResult,
        langAudit: state.langAudit,
        tacticResults: state.tacticResults,
      };
    },
    extractUrlForensics: (rawText) => {
      const target = typeof rawText === "string" && rawText.trim() ? rawText : state.rawText;
      return analyzeMessageForensics(target);
    },
    selectPreset: (id) => selectPreset(id),
    getRedactedCopy: () => state.redaction || redactSensitiveTokens(state.rawText),
    buildExport: (kind) => buildExport(kind),
  });

  window.addEventListener("pagehide", () => {
    if (state.autoRunTimer) clearTimeout(state.autoRunTimer);
    cleanupPaste();
    webMcp.cleanup();
    clients.stage1.dispose("Page unloading");
    clients.stage2.dispose("Page unloading");
    clients.stage3.dispose("Page unloading");
    revokePendingDownloads();
  });

  // Boot initial preset cleanly
  void selectPreset(MESSAGE_PRESETS[0].id);

  return {
    state,
    clients,
    loaders,
    packBar,
    selectPreset,
    handleIncomingFiles,
    runSecurityPipeline,
    runWordOcclusion,
    cancelActiveRun,
    buildExport,
    clearInputError,
  };
}
