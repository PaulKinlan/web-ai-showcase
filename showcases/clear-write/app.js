// Clear Write Studio Controller (/showcases/clear-write/, standalone PWA: write.webai.show)
// Zero-egress 3-model Accessible Reading & Writing Studio:
//   1. Xenova/grammar-synthesis-small (~95 MB q8 CPU WASM):          ./stage1-grammar-worker.js
//   2. KittenML/kitten-tts-nano-0.8-int8 (27.65 MB int8 StyleTTS 2):   ../../models/kitten-tts-nano-0-8/worker.js
//   3. grazh/agentlans-flan-t5-small-simplifier-onnx-v2 (~98 MB q8):  ./stage3-simplifier-worker.js
//   + Progressive 0-MB Chrome Built-in AI (LanguageDetector / Summarizer / Translator) accelerator.
//
// Zero DOM access at module top level so Node unit tests can import StageWorkerClient,
// WORKER_URLS, isDisposedError, applyReaderHighlights, wirePasteText, probeBuiltInAi,
// and registerClearWriteWebMcpTools cleanly.

import {
  buildClauseDiffHunks,
  buildReaderHighlightSpans,
  buildSpokenClauseTimeline,
  composeAcceptedDocument,
  computeReadabilityMetrics,
  DISCLAIMER_TEXT,
  DOCUMENT_PRESETS,
  findActiveSpokenClause,
  formatWritingJson,
  formatWritingMarkdown,
  formatWritingReportCsv,
  getPresetById,
  KITTEN_VOICES,
  MAX_UPLOAD_BYTES,
  parseDocumentUpload,
  READER_LEADINGS,
  READER_MEASURES,
  READER_TINTS,
  READER_TRACKINGS,
  SAMPLE_RATE,
  segmentDocumentClauses,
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
} from "./write-core.mjs";

export const WORKER_URLS = Object.freeze({
  stage1: new URL("./stage1-grammar-worker.js", import.meta.url),
  stage2: new URL("../../models/kitten-tts-nano-0-8/worker.js", import.meta.url),
  stage3: new URL("./stage3-simplifier-worker.js", import.meta.url),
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
    this._streams = new Map();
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
    this._streams.clear();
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
      if (job.onStream) this._streams.set(job.id, job.onStream);
      try {
        job.worker.postMessage(job.payload);
        return;
      } catch (err) {
        this._pending.delete(job.id);
        this._streams.delete(job.id);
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
    if (msg.type === "stream") {
      if (msg.id != null) this._streams.get(msg.id)?.(msg.text, msg);
      return;
    }
    if (this._resultTypes.has(msg.type)) {
      if (msg.id == null) return;
      const job = this._pending.get(msg.id);
      if (!job) return;
      this._pending.delete(msg.id);
      this._streams.delete(msg.id);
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
        this._streams.delete(msg.id);
        if (this._inFlight === msg.id) this._inFlight = null;
        job.reject(err);
        this._pumpQueue();
      } else if (!this.ready || this._loadWaiters.length > 0) {
        this.disposeSeq += 1;
        this._teardown(worker, err, { sendDispose: false });
      } else if (this._inFlight != null && this._pending.has(this._inFlight)) {
        const job = this._pending.get(this._inFlight);
        this._pending.delete(this._inFlight);
        this._streams.delete(this._inFlight);
        this._inFlight = null;
        job.reject(err);
        this._pumpQueue();
      } else {
        const firstKey = this._pending.keys().next().value;
        if (firstKey != null) {
          const job = this._pending.get(firstKey);
          this._pending.delete(firstKey);
          this._streams.delete(firstKey);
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

  request(type, payload = {}, onStream = null) {
    if (!this.worker || !this.ready) {
      return Promise.reject(makeDisposedError(`${this.label} is not initialised yet.`));
    }
    const worker = this.worker;
    const id = ++this._id;
    const msg = { ...payload, type, id };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, worker, payload: msg, onStream, resolve, reject });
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

export const READER_HIGHLIGHT_NAMES = Object.freeze([
  "cw-grammar-pending",
  "cw-grammar-edit",
  "cw-simplify-pending",
  "cw-simplify-edit",
  "cw-spoken-active",
]);

const HIGHLIGHT_PRIORITIES = Object.freeze({
  "cw-spoken-active": 5,
  "cw-grammar-edit": 4,
  "cw-simplify-edit": 3,
  "cw-grammar-pending": 2,
  "cw-simplify-pending": 1,
});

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

export function applyReaderHighlights(
  surfaceEl,
  displayText,
  highlightSpans,
  {
    preferCustomHighlights = true,
    cssObj = globalThis.CSS,
    HighlightCtor = globalThis.Highlight,
    doc = globalThis.document,
  } = {},
) {
  if (!surfaceEl || !doc) return { mode: "none", rangeCount: 0 };
  const text = String(displayText ?? "");
  const spans = Array.isArray(highlightSpans) ? highlightSpans : [];

  if (cssObj?.highlights && typeof cssObj.highlights.delete === "function") {
    for (const key of READER_HIGHLIGHT_NAMES) {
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
      const key = `cw-${sp.kind}`;
      if (!byKind.has(key)) byKind.set(key, []);
      byKind.get(key).push(range);
      rangeCount += 1;
    }

    for (const [key, ranges] of byKind.entries()) {
      const hl = new HighlightCtor(...ranges);
      hl.priority = HIGHLIGHT_PRIORITIES[key] || 1;
      cssObj.highlights.set(key, hl);
    }
    return { mode: "css-highlights", rangeCount };
  }

  const segs = segmentTextByHighlights(text, spans);
  const children = segs.map((seg) => {
    if (!seg.kind) return doc.createTextNode(seg.text);
    const mark = doc.createElement("mark");
    mark.className = `cw-mark cw-mark-${seg.kind}`;
    mark.textContent = seg.text;
    return mark;
  });
  surfaceEl.replaceChildren(...children);
  return {
    mode: "mark-fallback",
    rangeCount: segs.filter((s) => Boolean(s.kind)).length,
  };
}

// ── Clipboard Paste Helper ───────────────────────────────────────────────────

export function wirePasteText(
  { target = globalThis.window, doc = globalThis.document, onText, onFiles },
) {
  if (!target || typeof target.addEventListener !== "function") return () => {};
  const handler = (e) => {
    if (e.defaultPrevented) return;
    const files = e.clipboardData?.files;
    if (files && files.length > 0) {
      e.preventDefault?.();
      onFiles?.(Array.from(files));
      return;
    }
    const active = doc?.activeElement;
    const tag = active?.tagName ? String(active.tagName).toUpperCase() : "";
    if (tag === "TEXTAREA" || tag === "INPUT" || tag === "SELECT" || active?.isContentEditable) {
      return;
    }
    const text = e.clipboardData?.getData?.("text/plain");
    if (text && text.trim()) {
      e.preventDefault?.();
      onText?.(text);
    }
  };
  target.addEventListener("paste", handler);
  return () => target.removeEventListener?.("paste", handler);
}

// ── Progressive 0-MB Chrome Built-in AI Accelerator ──────────────────────────

export async function probeBuiltInAi(selfObj = globalThis.self || globalThis) {
  const caps = {
    languageDetector: { supported: false, availability: "unavailable" },
    summarizer: { supported: false, availability: "unavailable" },
    translator: { supported: false, availability: "unavailable" },
    anyAvailable: false,
  };

  if (!selfObj) return caps;

  if (
    "LanguageDetector" in selfObj && typeof selfObj.LanguageDetector?.availability === "function"
  ) {
    caps.languageDetector.supported = true;
    try {
      caps.languageDetector.availability = await selfObj.LanguageDetector.availability();
    } catch {
      caps.languageDetector.availability = "unavailable";
    }
  }

  if ("Summarizer" in selfObj && typeof selfObj.Summarizer?.availability === "function") {
    caps.summarizer.supported = true;
    try {
      caps.summarizer.availability = await selfObj.Summarizer.availability({
        type: "tl;dr",
        format: "plain-text",
        length: "short",
      });
    } catch {
      caps.summarizer.availability = "unavailable";
    }
  }

  if ("Translator" in selfObj && typeof selfObj.Translator?.availability === "function") {
    caps.translator.supported = true;
    try {
      caps.translator.availability = await selfObj.Translator.availability({
        sourceLanguage: "en",
        targetLanguage: "es",
      });
    } catch {
      caps.translator.availability = "unavailable";
    }
  }

  caps.anyAvailable = [
    caps.languageDetector.availability,
    caps.summarizer.availability,
    caps.translator.availability,
  ].some((a) => a === "available" || a === "downloadable" || a === "downloading");

  return caps;
}

// ── WebMCP (2-arg registerTool(def, { signal })) ─────────────────────────────

export function registerClearWriteWebMcpTools(
  handlers,
  { doc = globalThis.document, nav = globalThis.navigator } = {},
) {
  const modelContext = nav?.modelContext || doc?.modelContext;
  const controller = new AbortController();
  const registered = [];

  if (!modelContext || typeof modelContext.registerTool !== "function") {
    return { supported: false, registered, controller, cleanup: () => controller.abort() };
  }

  const tools = [
    {
      name: "clear_write_proof_and_simplify",
      description:
        "Load text into Clear Write and run on-device grammar correction (Xenova/grammar-synthesis-small) and optional plain-language simplification (FLAN-T5).",
      inputSchema: {
        type: "object",
        properties: {
          text: { type: "string", description: "Optional English draft text to load and proof." },
          includeSimplify: {
            type: "boolean",
            description: "Whether to run Stage 3 plain-language simplification if loaded.",
          },
        },
      },
      execute: async (input = {}) => handlers.proofAndSimplify(input),
    },
    {
      name: "clear_write_readability_metrics",
      description:
        "Inspect current before/after Flesch Reading Ease, Flesch-Kincaid Grade Level, word counts, and accepted/pending hunk counts.",
      inputSchema: { type: "object", properties: {} },
      annotations: { readOnlyHint: true },
      execute: () => handlers.getReadabilityReport(),
    },
    {
      name: "clear_write_select_preset",
      description:
        "Switch Clear Write to one of the bundled presets (esl-email, legal-clause, medical-consent, academic-abstract).",
      inputSchema: {
        type: "object",
        properties: {
          presetId: { type: "string" },
        },
        required: ["presetId"],
      },
      execute: async (input = {}) => handlers.selectPreset(input.presetId),
    },
    {
      name: "clear_write_decide_hunk",
      description:
        "Accept or reject a specific rewrite hunk ID, or 'all' to accept/reset all pending grammar or simplification hunks.",
      inputSchema: {
        type: "object",
        properties: {
          hunkId: { type: "string", description: "Hunk ID or 'all'." },
          decision: { type: "string", enum: ["accepted", "rejected", "pending"] },
        },
        required: ["hunkId", "decision"],
      },
      execute: (input = {}) => handlers.decideHunk(input.hunkId, input.decision),
    },
    {
      name: "clear_write_export",
      description:
        "Generate a clean prose (.txt), Markdown (.md), OWASP-safe CSV (.csv), or JSON (.json) report bundle.",
      inputSchema: {
        type: "object",
        properties: {
          format: { type: "string", enum: ["txt", "md", "csv", "json"] },
        },
        required: ["format"],
      },
      annotations: { readOnlyHint: true },
      execute: (input = {}) => handlers.buildExport(input.format || "md"),
    },
  ];

  for (const def of tools) {
    modelContext.registerTool(def, { signal: controller.signal });
    registered.push(def.name);
  }

  return {
    supported: true,
    registered,
    controller,
    cleanup: () => {
      controller.abort();
      if (typeof modelContext.unregisterTool === "function") {
        for (const name of registered) {
          try {
            modelContext.unregisterTool(name);
          } catch {
            // Ignore unregister errors when AbortSignal already cleaned up.
          }
        }
      }
    },
  };
}

// ── DOM Utilities ────────────────────────────────────────────────────────────

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v == null || v === false) continue;
    if (k === "class") node.className = v;
    else if (k === "textContent") node.textContent = v;
    else if (k === "value") node.value = v;
    else node.setAttribute(k, v === true ? "" : String(v));
  }
  for (const child of children.flat()) {
    if (child == null) continue;
    node.append(typeof child === "string" ? document.createTextNode(child) : child);
  }
  return node;
}

function hasFileTransfer(e) {
  const types = e?.dataTransfer?.types;
  if (!types) return false;
  return Array.from(types).includes("Files");
}

// ── Main Studio Initialiser ──────────────────────────────────────────────────

export function initClearWrite({ createModelLoader, createModelPack, initStudioBar = null }) {
  const $ = (id) => document.getElementById(id);

  const shell = initStudioBar ? initStudioBar() : { isStandalone: false };
  if (shell?.isStandalone) {
    const back = $("studioBack");
    if (back) back.href = "https://webai.show/showcases/";
  }

  const presetRow = $("presetRow");
  const draftFileInput = $("draftFileInput");
  const workspaceFrame = $("workspaceFrame");
  const draftEditor = $("draftEditor");
  const applyDraftBtn = $("applyDraftBtn");
  const proofBtn = $("proofBtn");
  const simplifyBtn = $("simplifyBtn");
  const speakBtn = $("speakBtn");
  const cancelBtn = $("cancelBtn");
  const acceptAllBtn = $("acceptAllBtn");
  const resetDecisionsBtn = $("resetDecisionsBtn");

  const statusEl = $("studioStatus");
  const sourceMetaPill = $("sourceMetaPill");
  const runProgressEl = $("runProgress");
  const diagReadabilityEl = $("diagReadability");
  const diagHunksEl = $("diagHunks");
  const diagAudioEl = $("diagAudio");
  const diagTokensEl = $("diagTokens");
  const diagBuiltInEl = $("diagBuiltIn");

  const builtInStatusPill = $("builtInStatusPill");
  const builtInDetectBtn = $("builtInDetectBtn");
  const builtInSummarizeBtn = $("builtInSummarizeBtn");
  const builtInTranslateBtn = $("builtInTranslateBtn");
  const builtInTargetSelect = $("builtInTargetSelect");
  const builtInOutputEl = $("builtInOutput");

  const layerTabsEl = $("layerTabs");
  const measureSelect = $("measureSelect");
  const leadingSelect = $("leadingSelect");
  const trackingSelect = $("trackingSelect");
  const tintSelect = $("tintSelect");
  const highlightModeToggle = $("highlightModeToggle");
  const highlightModePill = $("highlightModePill");
  const readerFrame = $("readerFrame");
  const readerSurface = $("readerSurface");

  const readBeforeVal = $("readBeforeVal");
  const readBeforeMeta = $("readBeforeMeta");
  const readBeforeTrack = $("readBeforeTrack");
  const readAfterVal = $("readAfterVal");
  const readAfterMeta = $("readAfterMeta");
  const readAfterTrack = $("readAfterTrack");

  const hunkListEl = $("hunkList");
  const hunkSummaryPill = $("hunkSummaryPill");

  const voiceGridEl = $("voiceGrid");
  const speedDial = $("speedDial");
  const speedValuePill = $("speedValuePill");
  const audioPlayer = $("audioPlayer");
  const audioMetaPill = $("audioMetaPill");
  const spokenTimelineEl = $("spokenTimeline");

  const tokenChipsEl = $("tokenChips");
  const tokenMetaPill = $("tokenMetaPill");

  const exportWavBtn = $("exportWavBtn");
  const exportTxtBtn = $("exportTxtBtn");
  const exportMdBtn = $("exportMdBtn");
  const exportCsvBtn = $("exportCsvBtn");
  const exportJsonBtn = $("exportJsonBtn");
  const copyProseBtn = $("copyProseBtn");
  const disclaimerText = $("disclaimerText");

  const STAGE_LABELS = {
    stage1: "Stage 1 (Grammar Synthesis)",
    stage2: "Stage 2 (KittenTTS Read-Aloud)",
    stage3: "Stage 3 (FLAN-T5 Simplifier)",
  };

  let s1ReleasedAt = -Infinity;
  let s2ReleasedAt = -Infinity;
  let s3ReleasedAt = -Infinity;

  const clients = {
    stage1: new StageWorkerClient({
      label: "Stage 1 Grammar",
      workerUrl: WORKER_URLS.stage1,
      resultTypes: ["result"],
      supportsDispose: true,
    }),
    stage2: new StageWorkerClient({
      label: "Stage 2 KittenTTS",
      workerUrl: WORKER_URLS.stage2,
      resultTypes: ["result"],
      supportsDispose: true,
    }),
    stage3: new StageWorkerClient({
      label: "Stage 3 Simplifier",
      workerUrl: WORKER_URLS.stage3,
      resultTypes: ["result"],
      supportsDispose: true,
    }),
  };

  const state = {
    presetId: DOCUMENT_PRESETS[0].id,
    title: DOCUMENT_PRESETS[0].title,
    format: "txt",
    rawText: DOCUMENT_PRESETS[0].rawText,
    byteLength: 0,
    hasInputError: false,
    inputErrorMsg: null,
    readingFile: false,

    clauses: [],
    clauseStates: {},
    activeLayer: "grammar",
    preferCustomHighlights: supportsCustomHighlights(),

    readerPrefs: {
      measure: "medium",
      leading: "relaxed",
      tracking: "normal",
      tint: "paper",
    },

    selectedVoice: "Bella",
    speed: 1.0,
    audioUrl: null,
    wavBuffer: null,
    audioMeta: null,
    spokenTimeline: [],
    activeSpokenIndex: -1,

    tokenInspection: null,
    builtInCaps: null,
    builtInResult: null,

    uploadSeq: 0,
    runSeq: 0,
    ttsSeq: 0,
    sourceVersion: 0,
    busy: { proof: false, simplify: false, tts: false, builtIn: false },

    ready: { stage1: false, stage2: false, stage3: false },
    stageSnap: { stage1: null, stage2: null, stage3: null },
    timings: { stage1Ms: null, stage2Ms: null, stage3Ms: null },
    packing: false,
    packPercent: null,
    pendingAction: null,
    stage3Loading: false,
    autoRunTimer: null,
  };

  const loaders = {};
  let corePack = null;
  const pendingDownloads = new Set();

  disclaimerText.textContent = DISCLAIMER_TEXT;
  highlightModeToggle.checked = state.preferCustomHighlights;
  highlightModeToggle.disabled = !supportsCustomHighlights();

  function revokeAudioUrl() {
    if (state.audioUrl) {
      URL.revokeObjectURL(state.audioUrl);
      state.audioUrl = null;
    }
    state.wavBuffer = null;
    state.audioMeta = null;
    state.spokenTimeline = [];
    state.activeSpokenIndex = -1;
    audioPlayer.removeAttribute("src");
    audioPlayer.load?.();
  }

  function revokePendingDownloads() {
    for (const url of pendingDownloads) {
      URL.revokeObjectURL(url);
    }
    pendingDownloads.clear();
  }

  function triggerBlobDownload(filename, content, mime) {
    const blob = content instanceof Blob ? content : new Blob([content], { type: mime });
    const url = URL.createObjectURL(blob);
    pendingDownloads.add(url);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    a.click();
    setTimeout(() => {
      if (pendingDownloads.has(url)) {
        pendingDownloads.delete(url);
        URL.revokeObjectURL(url);
      }
    }, 30_000);
  }

  function anyBusy() {
    return state.busy.proof || state.busy.simplify || state.busy.tts;
  }

  function setStatus(text, tone = "neutral") {
    if (state.hasInputError && tone !== "err") {
      statusEl.textContent = state.inputErrorMsg || "Invalid document input.";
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
      setStatus(
        "Ready for local proofing, plain-language Focus Reader, and read-aloud.",
        "neutral",
      );
    }
    syncControls();
  }

  function setRunProgress(done, total) {
    if (!total || done >= total) {
      runProgressEl.hidden = true;
      runProgressEl.value = 0;
      runProgressEl.max = 100;
      return;
    }
    runProgressEl.hidden = false;
    runProgressEl.max = total;
    runProgressEl.value = done;
  }

  function getDisplayProse() {
    return composeAcceptedDocument(state.clauses, state.clauseStates, {
      activeLayer: state.activeLayer,
      acceptPending: false,
    });
  }

  function countHunkTotals() {
    let total = 0;
    let accepted = 0;
    let rejected = 0;
    let pending = 0;
    for (const c of state.clauses) {
      const cs = state.clauseStates[c.id];
      if (!cs) continue;
      for (const h of [...(cs.grammarHunks || []), ...(cs.simplifyHunks || [])]) {
        total += 1;
        if (h.status === "accepted") accepted += 1;
        else if (h.status === "rejected") rejected += 1;
        else pending += 1;
      }
    }
    return { total, accepted, rejected, pending };
  }

  function syncControls() {
    const validDoc = !state.hasInputError && !state.readingFile && Boolean(state.rawText.trim());
    const busyNow = anyBusy();
    const hunks = countHunkTotals();
    const canActivateCore = Boolean(corePack);
    const canActivateStage3 = Boolean(loaders.stage3);
    const pctSuffix = state.packing && state.packPercent != null ? ` (${state.packPercent}%)` : "";

    proofBtn.disabled = !validDoc || busyNow || state.packing ||
      (!state.ready.stage1 && !canActivateCore);
    if (state.packing) {
      proofBtn.textContent = `Loading Writer Models${pctSuffix}…`;
    } else if (!state.ready.stage1) {
      proofBtn.textContent = `Enable Writer Models & Proof (~${
        Math.round(STAGE1_SIZE_MB + STAGE2_SIZE_MB)
      } MB)`;
    } else {
      proofBtn.textContent = "Proof grammar";
    }

    speakBtn.disabled = !validDoc || busyNow || state.packing ||
      (!state.ready.stage2 && !canActivateCore);
    speakBtn.textContent = state.packing
      ? "Loading…"
      : !state.ready.stage2
      ? "Enable & Read aloud"
      : "Read aloud";

    simplifyBtn.disabled = !validDoc || busyNow || state.stage3Loading ||
      (!state.ready.stage3 && !canActivateStage3);
    simplifyBtn.textContent = state.stage3Loading
      ? "Loading Simplifier…"
      : !state.ready.stage3
      ? `Enable Simplifier (~${Math.round(STAGE3_SIZE_MB)} MB)`
      : "Simplify";

    cancelBtn.disabled = !busyNow;

    acceptAllBtn.disabled = !validDoc || hunks.pending === 0;
    resetDecisionsBtn.disabled = !validDoc || hunks.total === 0;

    exportWavBtn.disabled = !state.wavBuffer;
    exportTxtBtn.disabled = !validDoc;
    exportMdBtn.disabled = !validDoc;
    exportCsvBtn.disabled = !validDoc;
    exportJsonBtn.disabled = !validDoc;
    copyProseBtn.disabled = !validDoc;

    for (const btn of presetRow.querySelectorAll("button[data-preset-id]")) {
      btn.setAttribute("aria-pressed", String(btn.dataset.presetId === state.presetId));
    }
    for (const btn of layerTabsEl.querySelectorAll("button[data-layer]")) {
      btn.setAttribute("aria-pressed", String(btn.dataset.layer === state.activeLayer));
    }
    for (const btn of voiceGridEl.querySelectorAll("button[data-voice]")) {
      btn.setAttribute("aria-pressed", String(btn.dataset.voice === state.selectedVoice));
    }
    speedValuePill.textContent = `${state.speed.toFixed(2)}×`;

    const caps = state.builtInCaps;
    const ldAvail = caps?.languageDetector?.availability === "available" ||
      caps?.languageDetector?.availability === "downloadable";
    const sumAvail = caps?.summarizer?.availability === "available" ||
      caps?.summarizer?.availability === "downloadable";
    const trAvail = caps?.translator?.availability === "available" ||
      caps?.translator?.availability === "downloadable";
    builtInDetectBtn.disabled = !validDoc || !ldAvail || state.busy.builtIn;
    builtInSummarizeBtn.disabled = !validDoc || !sumAvail || state.busy.builtIn;
    builtInTranslateBtn.disabled = !validDoc || !trAvail || state.busy.builtIn;
  }

  function renderReadabilityAndDiagnostics() {
    const before = computeReadabilityMetrics(state.rawText);
    const afterText = getDisplayProse() || state.rawText;
    const after = computeReadabilityMetrics(afterText);
    const hunks = countHunkTotals();

    readBeforeVal.textContent = state.hasInputError
      ? "–"
      : `${before.fleschEase} · Grade ${before.fkGrade}`;
    readBeforeMeta.textContent =
      `${before.band} · ${before.words} words · ${before.complexWords} complex`;
    readBeforeTrack.style.inlineSize = `${Math.round(before.fleschEase)}%`;

    readAfterVal.textContent = state.hasInputError
      ? "–"
      : `${after.fleschEase} · Grade ${after.fkGrade}`;
    const deltaEase = Math.round((after.fleschEase - before.fleschEase) * 10) / 10;
    const deltaSign = deltaEase > 0 ? `+${deltaEase}` : String(deltaEase);
    readAfterMeta.textContent = `${after.band} · ${after.words} words · Ease Δ ${deltaSign}`;
    readAfterTrack.style.inlineSize = `${Math.round(after.fleschEase)}%`;

    diagReadabilityEl.textContent = state.hasInputError
      ? "Invalid"
      : `Ease ${before.fleschEase} → ${after.fleschEase} (G${after.fkGrade})`;
    diagReadabilityEl.className = after.fleschEase >= before.fleschEase ? "good" : "warn";

    diagHunksEl.textContent = hunks.total
      ? `${hunks.accepted} accepted · ${hunks.pending} pending`
      : "No rewrites yet";

    diagAudioEl.textContent = state.audioMeta
      ? `${state.audioMeta.voice} · ${state.audioMeta.durSec.toFixed(1)}s (${state.audioMeta.rtf}×)`
      : state.ready.stage2
      ? "KittenTTS ready"
      : "Awaiting TTS";

    if (state.tokenInspection) {
      const t = state.tokenInspection;
      diagTokensEl.textContent = `${t.inTokens}→${t.outTokens} tok · ${t.ms} ms`;
    } else {
      diagTokensEl.textContent = "–";
    }

    if (state.builtInCaps) {
      const availCount = [
        state.builtInCaps.languageDetector.availability,
        state.builtInCaps.summarizer.availability,
        state.builtInCaps.translator.availability,
      ].filter((v) => v === "available" || v === "downloadable").length;
      diagBuiltInEl.textContent = availCount > 0
        ? `${availCount}/3 Chrome AI ready`
        : "Local WASM fallback";
    } else {
      diagBuiltInEl.textContent = "Probing…";
    }
  }

  function renderFocusReader() {
    readerFrame.dataset.measure = state.readerPrefs.measure;
    readerFrame.dataset.leading = state.readerPrefs.leading;
    readerFrame.dataset.tracking = state.readerPrefs.tracking;
    readerFrame.dataset.tint = state.readerPrefs.tint;

    if (state.hasInputError || !state.clauses.length) {
      readerSurface.textContent = state.inputErrorMsg ||
        "Paste text, pick a preset, or upload a .txt/.md/.html draft.";
      highlightModePill.textContent = "Highlight: idle";
      return;
    }

    const displayText = getDisplayProse();
    const activeSpoken = state.activeSpokenIndex >= 0
      ? state.spokenTimeline[state.activeSpokenIndex]?.text || ""
      : "";
    const spans = buildReaderHighlightSpans(displayText, {
      clauses: state.clauses,
      clauseStates: state.clauseStates,
      activeSpokenText: activeSpoken,
    });
    const res = applyReaderHighlights(readerSurface, displayText, spans, {
      preferCustomHighlights: state.preferCustomHighlights,
    });
    highlightModePill.textContent = res.mode === "css-highlights"
      ? `${res.rangeCount} active`
      : `${res.rangeCount} marks`;
  }

  function setHunkStatus(clauseId, hunkId, decision) {
    const cs = state.clauseStates[clauseId];
    if (!cs) return;
    for (const list of [cs.grammarHunks, cs.simplifyHunks]) {
      for (const h of list || []) {
        if (h.id === hunkId) h.status = decision;
      }
    }
    if (cs.grammarText && cs.grammarHunks) {
      const baseClause = state.clauses.find((c) => c.id === clauseId);
      if (baseClause) {
        cs.grammarAcceptedText = composeAcceptedDocument([baseClause], { [clauseId]: cs }, {
          activeLayer: "grammar",
          acceptPending: false,
        });
      }
    }
    renderAll();
  }

  function decideAllHunks(decision) {
    for (const c of state.clauses) {
      const cs = state.clauseStates[c.id];
      if (!cs) continue;
      for (const h of cs.grammarHunks || []) h.status = decision;
      for (const h of cs.simplifyHunks || []) h.status = decision;
      if (cs.grammarText) {
        cs.grammarAcceptedText = composeAcceptedDocument([c], { [c.id]: cs }, {
          activeLayer: "grammar",
          acceptPending: false,
        });
      }
    }
    renderAll();
  }

  function renderHunkCards() {
    const totals = countHunkTotals();
    hunkSummaryPill.textContent = totals.total
      ? `${totals.accepted}/${totals.total} accepted · ${totals.pending} pending`
      : "No diffs yet";

    if (state.hasInputError || !state.clauses.length) {
      hunkListEl.replaceChildren(
        el("p", {
          class: "cw-empty-msg",
          textContent: "Load or paste a document to review clause diffs.",
        }),
      );
      return;
    }

    const cards = state.clauses.map((clause, idx) => {
      const cs = state.clauseStates[clause.id] || {};
      const activeSpoken = state.activeSpokenIndex >= 0 &&
        state.spokenTimeline[state.activeSpokenIndex]?.text === clause.text;
      const showSimplify = state.activeLayer === "simplify" && cs.simplifiedText;
      const diffOps = showSimplify ? cs.simplifyOps : cs.grammarOps;
      const hunks = showSimplify ? cs.simplifyHunks : cs.grammarHunks;

      const bodyChildren = [];
      if (cs.streamingText && !cs.grammarText && !cs.simplifiedText) {
        bodyChildren.push(
          el("p", { class: "cw-diff-line", textContent: `Streaming: ${cs.streamingText}` }),
        );
      } else if (diffOps?.length) {
        const diffEl = el("div", { class: "cw-diff-line" });
        for (const op of diffOps) {
          if (op.type === "del") {
            diffEl.append(el("span", { class: "cw-diff-del", textContent: op.text }), " ");
          } else if (op.type === "ins") {
            diffEl.append(el("span", { class: "cw-diff-ins", textContent: op.text }), " ");
          } else {
            diffEl.append(document.createTextNode(`${op.text} `));
          }
        }
        bodyChildren.push(diffEl);
      } else {
        bodyChildren.push(el("p", { class: "cw-diff-line", textContent: clause.text }));
      }

      if (hunks?.length) {
        const rows = hunks.map((h) => {
          const acceptBtn = el("button", {
            type: "button",
            class: "secondary cw-hunk-btn is-accept",
            "aria-pressed": String(h.status === "accepted"),
            textContent: "Accept",
          });
          acceptBtn.addEventListener("click", () => {
            setHunkStatus(clause.id, h.id, h.status === "accepted" ? "pending" : "accepted");
          });
          const rejectBtn = el("button", {
            type: "button",
            class: "secondary cw-hunk-btn is-reject",
            "aria-pressed": String(h.status === "rejected"),
            textContent: "Reject",
          });
          rejectBtn.addEventListener("click", () => {
            setHunkStatus(clause.id, h.id, h.status === "rejected" ? "pending" : "rejected");
          });
          const summaryLabel = h.kind === "replace"
            ? `${h.originalText} → ${h.proposedText}`
            : h.kind === "insert"
            ? `+ ${h.proposedText}`
            : `− ${h.originalText}`;
          return el(
            "div",
            { class: "cw-hunk-row" },
            el("span", { textContent: summaryLabel }),
            acceptBtn,
            rejectBtn,
          );
        });
        bodyChildren.push(el("div", { class: "cw-hunk-pills" }, ...rows));
      } else if (cs.grammarText || cs.simplifiedText) {
        bodyChildren.push(
          el("p", {
            class: "cw-empty-msg",
            textContent: "Model confirmed clause unchanged.",
          }),
        );
      }

      const stageBadge = cs.simplifiedText
        ? `Grammar + Simplified (${cs.simplifyMs ?? 0} ms)`
        : cs.grammarText
        ? `Proofed (${cs.grammarMs ?? 0} ms)`
        : `Clause ${idx + 1} · ${clause.wordCount}w`;

      return el(
        "article",
        { class: `cw-clause-card${activeSpoken ? " is-spoken" : ""}` },
        el(
          "div",
          { class: "cw-clause-head" },
          el("span", { class: "cw-clause-id", textContent: clause.clauseNumber }),
          el("span", { class: "cw-meta-pill", textContent: stageBadge }),
        ),
        ...bodyChildren,
      );
    });

    hunkListEl.replaceChildren(...cards);
  }

  function renderSpokenTimeline() {
    if (!state.spokenTimeline.length) {
      audioMetaPill.textContent = state.ready.stage2
        ? "Ready to read aloud"
        : "Voice model not loaded";
      spokenTimelineEl.replaceChildren(
        el("p", {
          class: "cw-empty-msg",
          textContent: "Synthesize read-aloud audio to scrub spoken clauses in sync with playback.",
        }),
      );
      return;
    }

    audioMetaPill.textContent = `${state.audioMeta.voice} · ${
      state.audioMeta.durSec.toFixed(2)
    }s · ${state.audioMeta.rtf}× RTF · 24 kHz`;

    spokenTimelineEl.replaceChildren(
      ...state.spokenTimeline.map((item) => {
        const btn = el(
          "button",
          {
            type: "button",
            class: `secondary cw-timeline-item${
              item.index === state.activeSpokenIndex ? " is-active" : ""
            }`,
          },
          el("span", { textContent: item.text }),
          el("span", {
            class: "cw-timeline-time",
            textContent: `${item.startSec.toFixed(1)}–${item.endSec.toFixed(1)}s`,
          }),
        );
        btn.addEventListener("click", () => {
          if (!state.audioUrl) return;
          audioPlayer.currentTime = item.startSec;
          state.activeSpokenIndex = item.index;
          renderFocusReader();
          renderSpokenTimeline();
          void audioPlayer.play?.().catch(() => {});
        });
        return btn;
      }),
    );
  }

  function renderTokenInspector() {
    const t = state.tokenInspection;
    if (!t) {
      tokenMetaPill.textContent = "Idle";
      tokenChipsEl.replaceChildren(
        el("p", {
          class: "cw-empty-msg",
          textContent:
            "Run grammar proofing or simplification to inspect SentencePiece tokens and decode cadence.",
        }),
      );
      return;
    }
    const avgMs = t.intervals?.length
      ? Math.round(t.intervals.reduce((a, b) => a + b, 0) / t.intervals.length)
      : 0;
    tokenMetaPill.textContent =
      `${t.stage} · ${t.inTokens} in → ${t.outTokens} out · ${t.ms} ms (avg ${avgMs} ms/tok)`;
    tokenChipsEl.replaceChildren(
      ...(t.inTokenStrings || []).slice(0, 64).map((tok) =>
        el("span", {
          class: "cw-tok-chip",
          textContent: String(tok).replace(/▁/g, "·"),
        })
      ),
    );
  }

  function renderAll() {
    renderReadabilityAndDiagnostics();
    renderFocusReader();
    renderHunkCards();
    renderSpokenTimeline();
    renderTokenInspector();
    syncControls();
  }

  // ── Document Ingestion ─────────────────────────────────────────────────────

  function loadDocument(
    { rawText, fileName = "draft.txt", title = "Clear Write Draft", presetId = null },
  ) {
    const parsed = parseDocumentUpload(rawText, fileName);
    state.runSeq += 1;
    state.ttsSeq += 1;
    state.sourceVersion += 1;
    state.presetId = presetId;
    state.title = presetId ? title : parsed.title;
    state.format = parsed.format;
    state.rawText = parsed.text;
    state.byteLength = parsed.byteLength;
    state.clauses = segmentDocumentClauses(parsed.text);
    state.clauseStates = {};
    state.tokenInspection = null;
    state.builtInResult = null;
    builtInOutputEl.hidden = true;
    builtInOutputEl.textContent = "";
    revokeAudioUrl();
    draftEditor.value = parsed.text;
    sourceMetaPill.textContent = `${parsed.format.toUpperCase()} · ${state.clauses.length} clauses`;
    renderAll();
  }

  function handleInputError(err) {
    state.hasInputError = true;
    state.inputErrorMsg = String(err?.message || err || "Invalid document input.");
    setStatus(state.inputErrorMsg, "err");
    renderAll();
  }

  async function selectPreset(presetId) {
    const preset = getPresetById(presetId);
    if (!preset) return;
    clearInputError();
    loadDocument({
      rawText: preset.rawText,
      fileName: `${preset.id}.txt`,
      title: preset.title,
      presetId: preset.id,
    });
    setStatus(
      state.ready.stage1
        ? `Loaded "${preset.label}" (${state.clauses.length} clauses).`
        : `Loaded "${preset.label}" (${state.clauses.length} clauses). Click Enable Writer Models & Proof above to proof grammar and read aloud locally.`,
    );
    if (state.ready.stage1 && !anyBusy() && !state.packing) {
      await runGrammarProofing();
    }
  }

  async function handleIncomingFiles(files) {
    const list = Array.from(files || []);
    if (!list.length) return;
    const file = list[0];
    if (file.size > MAX_UPLOAD_BYTES) {
      handleInputError(
        new Error(`"${file.name}" exceeds ${Math.round(MAX_UPLOAD_BYTES / 1e6)} MB limit.`),
      );
      return;
    }
    const myUpload = ++state.uploadSeq;
    state.readingFile = true;
    syncControls();
    setStatus(`Reading "${file.name}" locally…`);
    try {
      const text = await file.text();
      if (myUpload !== state.uploadSeq) return;
      clearInputError();
      loadDocument({ rawText: text, fileName: file.name, title: file.name, presetId: null });
      setStatus(`Loaded "${file.name}" (${state.clauses.length} clauses, 0 bytes uploaded).`, "ok");
      if (state.ready.stage1 && !anyBusy() && !state.packing) {
        await runGrammarProofing();
      }
    } catch (err) {
      if (myUpload === state.uploadSeq) handleInputError(err);
    } finally {
      if (myUpload === state.uploadSeq) {
        state.readingFile = false;
        syncControls();
      }
    }
  }

  // ── 3-Stage Inference Pipelines ────────────────────────────────────────────

  async function runGrammarProofing() {
    if (state.readingFile || state.hasInputError || !state.ready.stage1 || !state.clauses.length) {
      return null;
    }
    const myRunSeq = ++state.runSeq;
    const mySourceVer = state.sourceVersion;
    const d1 = clients.stage1.disposeSeq;
    const isStale = () =>
      myRunSeq !== state.runSeq ||
      mySourceVer !== state.sourceVersion ||
      d1 !== clients.stage1.disposeSeq;

    state.busy.proof = true;
    state.activeLayer = "grammar";
    syncControls();

    const total = state.clauses.length;
    let totalMs = 0;
    try {
      for (let i = 0; i < total; i++) {
        if (isStale()) return null;
        const clause = state.clauses[i];
        setRunProgress(i, total);
        setStatus(`Stage 1 Grammar: proofing ${clause.clauseNumber} of ${total}…`);
        const res = await clients.stage1.request(
          "run",
          { text: clause.text, opts: { clauseId: clause.id } },
          (partial) => {
            if (isStale()) return;
            state.clauseStates[clause.id] = {
              ...(state.clauseStates[clause.id] || {}),
              streamingText: partial,
            };
          },
        );
        if (isStale()) return null;
        totalMs += Number(res.ms || 0);
        const { ops, hunks } = buildClauseDiffHunks(clause.id, clause.text, res.output, "grammar");
        state.clauseStates[clause.id] = {
          ...(state.clauseStates[clause.id] || {}),
          streamingText: null,
          grammarText: res.output,
          grammarOps: ops,
          grammarHunks: hunks,
          grammarMs: Number(res.ms || 0),
          grammarAcceptedText: clause.text,
        };
        state.tokenInspection = {
          stage: "Stage 1 Grammar",
          inTokens: res.inTokens,
          outTokens: res.outTokens,
          inTokenStrings: res.inTokenStrings,
          intervals: res.intervals,
          ms: res.ms,
        };
        renderAll();
        await yieldToMain();
      }
      if (isStale()) return null;
      state.timings.stage1Ms = totalMs;
      setRunProgress(total, total);
      const totals = countHunkTotals();
      setStatus(
        `Grammar proofing complete across ${total} clauses in ${totalMs} ms (${totals.pending} rewrite hunk${
          totals.pending === 1 ? "" : "s"
        } ready to Accept/Reject).`,
        "ok",
      );
      return state.clauseStates;
    } catch (err) {
      if (isStale() || isDisposedError(err)) return null;
      setStatus(`Stage 1 Grammar failed: ${String(err?.message || err)}`, "err");
      return null;
    } finally {
      if (myRunSeq === state.runSeq) {
        state.busy.proof = false;
        setRunProgress(0, 0);
        syncControls();
      }
    }
  }

  async function runPlainSimplifier() {
    if (state.readingFile || state.hasInputError || !state.ready.stage3 || !state.clauses.length) {
      return null;
    }
    const myRunSeq = ++state.runSeq;
    const mySourceVer = state.sourceVersion;
    const d3 = clients.stage3.disposeSeq;
    const isStale = () =>
      myRunSeq !== state.runSeq ||
      mySourceVer !== state.sourceVersion ||
      d3 !== clients.stage3.disposeSeq;

    state.busy.simplify = true;
    state.activeLayer = "simplify";
    syncControls();

    const total = state.clauses.length;
    let totalMs = 0;
    try {
      for (let i = 0; i < total; i++) {
        if (isStale()) return null;
        const clause = state.clauses[i];
        const cs = state.clauseStates[clause.id] || {};
        const baseInput = cs.grammarAcceptedText || clause.text;
        setRunProgress(i, total);
        setStatus(`Stage 3 FLAN-T5: simplifying ${clause.clauseNumber} of ${total}…`);
        const res = await clients.stage3.request(
          "run",
          { text: baseInput, opts: { clauseId: clause.id } },
          (partial) => {
            if (isStale()) return;
            state.clauseStates[clause.id] = {
              ...(state.clauseStates[clause.id] || {}),
              streamingText: partial,
            };
          },
        );
        if (isStale()) return null;
        totalMs += Number(res.ms || 0);
        const { ops, hunks } = buildClauseDiffHunks(clause.id, baseInput, res.output, "simplify");
        state.clauseStates[clause.id] = {
          ...(state.clauseStates[clause.id] || {}),
          streamingText: null,
          simplifiedText: res.output,
          simplifyOps: ops,
          simplifyHunks: hunks,
          simplifyMs: Number(res.ms || 0),
        };
        state.tokenInspection = {
          stage: "Stage 3 Simplifier",
          inTokens: res.inTokens,
          outTokens: res.outTokens,
          inTokenStrings: res.inTokenStrings,
          intervals: res.intervals,
          ms: res.ms,
        };
        renderAll();
        await yieldToMain();
      }
      if (isStale()) return null;
      state.timings.stage3Ms = totalMs;
      setRunProgress(total, total);
      setStatus(
        `Plain-language simplification complete across ${total} clauses in ${totalMs} ms.`,
        "ok",
      );
      return state.clauseStates;
    } catch (err) {
      if (isStale() || isDisposedError(err)) return null;
      setStatus(`Stage 3 Simplifier failed: ${String(err?.message || err)}`, "err");
      return null;
    } finally {
      if (myRunSeq === state.runSeq) {
        state.busy.simplify = false;
        setRunProgress(0, 0);
        syncControls();
      }
    }
  }

  async function runReadAloud() {
    if (state.readingFile || state.hasInputError || !state.ready.stage2) return null;
    const textToSpeak = getDisplayProse().trim();
    if (!textToSpeak) return null;

    const myTtsSeq = ++state.ttsSeq;
    const mySourceVer = state.sourceVersion;
    const d2 = clients.stage2.disposeSeq;
    const isStale = () =>
      myTtsSeq !== state.ttsSeq ||
      mySourceVer !== state.sourceVersion ||
      d2 !== clients.stage2.disposeSeq;

    state.busy.tts = true;
    syncControls();
    setStatus(
      `Stage 2 KittenTTS: synthesizing 24 kHz read-aloud (${state.selectedVoice}, ${
        state.speed.toFixed(2)
      }×)…`,
    );

    try {
      const res = await clients.stage2.request("synthesize", {
        text: textToSpeak,
        opts: { voice: state.selectedVoice, speed: state.speed, normalize: true },
      });
      if (isStale()) return null;
      revokeAudioUrl();
      const wavBlob = new Blob([res.wav], { type: "audio/wav" });
      state.wavBuffer = res.wav;
      state.audioUrl = URL.createObjectURL(wavBlob);
      state.audioMeta = {
        voice: res.inspection?.voiceAlias || state.selectedVoice,
        durSec: Number(res.durSec || 0),
        ms: Number(res.ms || 0),
        rtf: Number(res.rtf || 0),
        totalTokens: Number(res.inspection?.totalTokens || 0),
      };
      state.timings.stage2Ms = Number(res.ms || 0);
      state.spokenTimeline = buildSpokenClauseTimeline(res.inspection?.chunks || [], SAMPLE_RATE);
      state.activeSpokenIndex = state.spokenTimeline.length ? 0 : -1;

      audioPlayer.muted = true;
      audioPlayer.src = state.audioUrl;
      renderAll();
      setStatus(
        `Read-aloud ready: ${
          state.audioMeta.durSec.toFixed(2)
        } s at 24 kHz in ${state.audioMeta.ms} ms (${state.audioMeta.rtf}× RTF · muted by default).`,
        "ok",
      );
      return state.audioMeta;
    } catch (err) {
      if (isStale() || isDisposedError(err)) return null;
      setStatus(`Stage 2 KittenTTS failed: ${String(err?.message || err)}`, "err");
      return null;
    } finally {
      if (myTtsSeq === state.ttsSeq) {
        state.busy.tts = false;
        syncControls();
      }
    }
  }

  function cancelActiveRun() {
    if (!anyBusy()) return;
    state.runSeq += 1;
    state.ttsSeq += 1;
    state.busy.proof = false;
    state.busy.simplify = false;
    state.busy.tts = false;
    setRunProgress(0, 0);
    renderAll();
    setStatus("Active pipeline run cancelled cleanly.");
  }

  // ── Loader & Core Pack Lifecycle ───────────────────────────────────────────

  function scheduleAutoRun() {
    if (state.autoRunTimer) clearTimeout(state.autoRunTimer);
    state.autoRunTimer = setTimeout(() => {
      state.autoRunTimer = null;
      if (
        state.packing || state.hasInputError || state.readingFile || anyBusy() ||
        !state.rawText.trim()
      ) {
        return;
      }
      if (state.ready.stage1 && Object.keys(state.clauseStates).length === 0) {
        void runGrammarProofing();
      }
    }, 60);
  }

  function onStageReady(stageId) {
    state.ready[stageId] = true;
    syncControls();
    if (state.hasInputError || state.readingFile || state.packing) return;
    scheduleAutoRun();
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
      state.runSeq += 1;
      state.ttsSeq += 1;
      state.busy.proof = false;
      state.busy.simplify = false;
      state.busy.tts = false;
      setRunProgress(0, 0);
    }
    if (!state.hasInputError) {
      setStatus(formatSiblingReleaseMessage(stageId));
    }
    renderAll();
  }

  function onStageError(stageId, err) {
    state.ready[stageId] = false;
    if (anyBusy()) {
      state.runSeq += 1;
      state.ttsSeq += 1;
      state.busy.proof = false;
      state.busy.simplify = false;
      state.busy.tts = false;
      setRunProgress(0, 0);
    }
    syncControls();
    setStatus(`${STAGE_LABELS[stageId] || stageId} failed: ${String(err?.message || err)}`, "err");
  }

  loaders.stage1 = createModelLoader({
    mount: $("loader-stage1"),
    group: false,
    label: "Grammar Proofing",
    model: {
      modelId: "Xenova/grammar-synthesis-small",
      runtime: "transformers.js",
      dtype: STAGE1_DTYPE,
      sizeMB: STAGE1_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => clients.stage1.load(onProgress),
    onReady: () => onStageReady("stage1"),
    onError: (err) => onStageError("stage1", err),
    dispose: () => clients.stage1.dispose("Stage 1 Grammar released from memory"),
    onDispose: () => onStageDispose("stage1"),
  });

  loaders.stage2 = createModelLoader({
    mount: $("loader-stage2"),
    group: false,
    label: "Read-Aloud Voice",
    model: {
      modelId: "KittenML/kitten-tts-nano-0.8-int8",
      runtime: "onnxruntime-web",
      dtype: STAGE2_DTYPE,
      sizeMB: STAGE2_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => clients.stage2.load(onProgress),
    onReady: () => onStageReady("stage2"),
    onError: (err) => onStageError("stage2", err),
    dispose: () => clients.stage2.dispose("Stage 2 KittenTTS released from memory"),
    onDispose: () => onStageDispose("stage2"),
  });

  loaders.stage3 = createModelLoader({
    mount: $("loader-stage3"),
    group: false,
    label: "Plain-Language Simplifier",
    model: {
      modelId: "grazh/agentlans-flan-t5-small-simplifier-onnx-v2",
      runtime: "transformers.js",
      dtype: STAGE3_DTYPE,
      sizeMB: STAGE3_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => clients.stage3.load(onProgress),
    onReady: () => onStageReady("stage3"),
    onError: (err) => onStageError("stage3", err),
    dispose: () => clients.stage3.dispose("Stage 3 Simplifier released from memory"),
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
    corePack = createModelPack({
      mount: packMount,
      loaders: [loaders.stage1, loaders.stage2],
      title: "Local Writing & Voice Pack (~122.6 MB)",
      description:
        "Downloads and initialises Grammar Proofing (95 MB) and Read-Aloud Voice (27.6 MB) locally in your browser. Plain-Language Simplifier (98 MB) remains optional below.",
      tuckIndividual: true,
    });
    let packTeardownSeen = false;
    corePack.subscribe((packSnap) => {
      const wasPacking = state.packing;
      const isBusy = packSnap.state === "busy";
      state.packPercent = isBusy && Number.isFinite(packSnap.progress?.percent)
        ? Math.round(packSnap.progress.percent)
        : null;
      if (isBusy) {
        const anyTeardown = Boolean(
          packSnap.loaders?.some((l) => l.operation === "releasing" || l.operation === "clearing"),
        );
        if (anyTeardown) packTeardownSeen = true;
        if (!anyTeardown && !anyBusy()) {
          if (state.packPercent != null) {
            setProgress(state.packPercent, 100);
          } else {
            runProgressEl.hidden = false;
            runProgressEl.removeAttribute("value");
          }
          setStatus(
            packSnap.activeStageText ||
              `Loading local writing & voice models (${packSnap.readyCount}/${packSnap.total} ready)…`,
          );
        }
      }
      state.packing = isBusy;
      syncControls();
      if (wasPacking && !state.packing) {
        setProgress(0, 0);
        const wasTeardown = packTeardownSeen;
        packTeardownSeen = false;
        if (wasTeardown) {
          state.pendingAction = null;
          return;
        }
        const pending = state.pendingAction;
        state.pendingAction = null;
        queueMicrotask(() => {
          if (state.packing || state.hasInputError || state.readingFile || anyBusy()) return;
          if (pending === "speak" && state.ready.stage2 && state.rawText.trim()) {
            void runReadAloud();
          } else if (state.ready.stage1 && state.rawText.trim()) {
            void runGrammarProofing();
          }
        });
      }
    });
  }

  async function triggerCoreOrRun(action) {
    if (action === "proof" && state.ready.stage1) {
      await runGrammarProofing();
      return;
    }
    if (action === "speak" && state.ready.stage2) {
      await runReadAloud();
      return;
    }
    if (!corePack) return;
    state.pendingAction = action;
    setStatus(
      `Downloading & initialising Writer Models (~${
        Math.round(STAGE1_SIZE_MB + STAGE2_SIZE_MB)
      } MB) locally…`,
    );
    syncControls();
    await corePack.triggerPrimaryAction();
  }

  async function triggerSimplifierOrRun() {
    if (state.ready.stage3) {
      await runPlainSimplifier();
      return;
    }
    if (!loaders.stage3) return;
    state.stage3Loading = true;
    setStatus(
      `Downloading & initialising Plain-Language Simplifier (~${
        Math.round(STAGE3_SIZE_MB)
      } MB) locally…`,
    );
    syncControls();
    try {
      await loaders.stage3.triggerPrimaryAction();
      if (state.ready.stage3 && !state.hasInputError && state.rawText.trim()) {
        await runPlainSimplifier();
      }
    } finally {
      state.stage3Loading = false;
      syncControls();
    }
  }

  // ── UI Event Bindings ──────────────────────────────────────────────────────

  presetRow.replaceChildren(
    ...DOCUMENT_PRESETS.map((p) => {
      const btn = el(
        "button",
        {
          type: "button",
          class: "cw-preset-btn",
          "data-preset-id": p.id,
          "aria-pressed": String(p.id === state.presetId),
        },
        el("strong", { textContent: p.label }),
      );
      btn.addEventListener("click", () => {
        clearInputError();
        void selectPreset(p.id);
      });
      return btn;
    }),
  );

  for (
    const [sel, opts, key] of [
      [measureSelect, READER_MEASURES, "measure"],
      [leadingSelect, READER_LEADINGS, "leading"],
      [trackingSelect, READER_TRACKINGS, "tracking"],
      [tintSelect, READER_TINTS, "tint"],
    ]
  ) {
    sel.replaceChildren(...opts.map((o) => el("option", { value: o.id, textContent: o.label })));
    sel.value = state.readerPrefs[key];
    sel.addEventListener("change", () => {
      state.readerPrefs[key] = sel.value;
      renderFocusReader();
    });
  }

  for (const btn of layerTabsEl.querySelectorAll("button[data-layer]")) {
    btn.addEventListener("click", () => {
      state.activeLayer = btn.dataset.layer || "grammar";
      renderAll();
    });
  }

  highlightModeToggle.addEventListener("change", () => {
    state.preferCustomHighlights = Boolean(highlightModeToggle.checked);
    renderFocusReader();
  });

  voiceGridEl.replaceChildren(
    ...KITTEN_VOICES.map((v) => {
      const btn = el(
        "button",
        {
          type: "button",
          class: "cw-voice-btn",
          "data-voice": v.alias,
          "aria-pressed": String(v.alias === state.selectedVoice),
        },
        el("strong", { textContent: v.alias }),
        el("span", { textContent: v.gender }),
      );
      btn.addEventListener("click", () => {
        state.selectedVoice = v.alias;
        syncControls();
      });
      return btn;
    }),
  );

  speedDial.addEventListener("input", () => {
    const v = Number(speedDial.value);
    if (Number.isFinite(v)) {
      state.speed = Math.max(0.7, Math.min(1.5, v));
      syncControls();
    }
  });

  audioPlayer.addEventListener("timeupdate", () => {
    const active = findActiveSpokenClause(state.spokenTimeline, audioPlayer.currentTime);
    const nextIdx = active ? active.index : -1;
    if (nextIdx !== state.activeSpokenIndex) {
      state.activeSpokenIndex = nextIdx;
      renderFocusReader();
      renderSpokenTimeline();
    }
  });
  audioPlayer.addEventListener("seeked", () => {
    const active = findActiveSpokenClause(state.spokenTimeline, audioPlayer.currentTime);
    state.activeSpokenIndex = active ? active.index : -1;
    renderFocusReader();
    renderSpokenTimeline();
  });
  audioPlayer.addEventListener("ended", () => {
    state.activeSpokenIndex = -1;
    renderFocusReader();
    renderSpokenTimeline();
  });

  proofBtn.addEventListener("click", () => void triggerCoreOrRun("proof"));
  simplifyBtn.addEventListener("click", () => void triggerSimplifierOrRun());
  speakBtn.addEventListener("click", () => void triggerCoreOrRun("speak"));
  cancelBtn.addEventListener("click", cancelActiveRun);
  acceptAllBtn.addEventListener("click", () => decideAllHunks("accepted"));
  resetDecisionsBtn.addEventListener("click", () => decideAllHunks("pending"));

  draftEditor.addEventListener("input", clearInputError);
  applyDraftBtn.addEventListener("click", () => {
    if (state.readingFile) return;
    try {
      clearInputError();
      loadDocument({
        rawText: draftEditor.value,
        fileName: "edited-draft.txt",
        title: "Edited Draft",
        presetId: null,
      });
      setStatus(`Updated draft (${state.clauses.length} clauses).`);
    } catch (err) {
      handleInputError(err);
    }
  });

  // ── Built-in AI 0-MB Accelerator Handlers ──────────────────────────────────

  async function initBuiltInAiProbe() {
    state.builtInCaps = await probeBuiltInAi(self);
    const caps = state.builtInCaps;
    const availLabels = [];
    if (caps.languageDetector.availability === "available") availLabels.push("LanguageDetector");
    if (caps.summarizer.availability === "available") availLabels.push("Summarizer");
    if (caps.translator.availability === "available") availLabels.push("Translator");

    if (availLabels.length) {
      builtInStatusPill.textContent = `0-MB Chrome AI ready: ${availLabels.join(" · ")}`;
      builtInStatusPill.classList.add("is-good");
    } else if (caps.anyAvailable) {
      builtInStatusPill.textContent = "Chrome AI downloadable (click button to activate)";
    } else {
      builtInStatusPill.textContent = "Unavailable in this browser — local WASM active";
    }
    renderReadabilityAndDiagnostics();
    syncControls();
  }

  builtInDetectBtn.addEventListener("click", async () => {
    if (!("LanguageDetector" in self)) return;
    state.busy.builtIn = true;
    syncControls();
    try {
      const detector = await self.LanguageDetector.create();
      const results = await detector.detect(getDisplayProse() || state.rawText);
      const top = results?.slice?.(0, 3) || [];
      builtInOutputEl.hidden = false;
      builtInOutputEl.textContent = top.length
        ? `Built-in LanguageDetector (0 MB): ${
          top.map((r) => `${r.detectedLanguage} ${(r.confidence * 100).toFixed(1)}%`).join(" · ")
        }`
        : "Built-in LanguageDetector returned no language candidates.";
    } catch (err) {
      setStatus(`Built-in LanguageDetector failed: ${String(err?.message || err)}`, "err");
    } finally {
      state.busy.builtIn = false;
      syncControls();
    }
  });

  builtInSummarizeBtn.addEventListener("click", async () => {
    if (!("Summarizer" in self)) return;
    state.busy.builtIn = true;
    syncControls();
    try {
      const summarizer = await self.Summarizer.create({
        type: "tl;dr",
        format: "plain-text",
        length: "short",
      });
      const summary = await summarizer.summarize(getDisplayProse() || state.rawText);
      builtInOutputEl.hidden = false;
      builtInOutputEl.textContent = `Built-in Summarizer (0 MB): ${summary}`;
    } catch (err) {
      setStatus(`Built-in Summarizer failed: ${String(err?.message || err)}`, "err");
    } finally {
      state.busy.builtIn = false;
      syncControls();
    }
  });

  builtInTranslateBtn.addEventListener("click", async () => {
    if (!("Translator" in self)) return;
    state.busy.builtIn = true;
    syncControls();
    try {
      const targetLanguage = builtInTargetSelect.value || "es";
      const translator = await self.Translator.create({
        sourceLanguage: "en",
        targetLanguage,
      });
      const translated = await translator.translate(getDisplayProse() || state.rawText);
      builtInOutputEl.hidden = false;
      builtInOutputEl.textContent =
        `Built-in Translator (0 MB, en→${targetLanguage}): ${translated}`;
    } catch (err) {
      setStatus(`Built-in Translator failed: ${String(err?.message || err)}`, "err");
    } finally {
      state.busy.builtIn = false;
      syncControls();
    }
  });

  // ── Exports (.wav, .txt, .md, .csv, .json) ─────────────────────────────────

  function buildExport(kind) {
    if (state.readingFile || state.hasInputError || !state.rawText.trim()) return null;
    const acceptedText = getDisplayProse() || state.rawText;
    const beforeMetrics = computeReadabilityMetrics(state.rawText);
    const afterMetrics = computeReadabilityMetrics(acceptedText);

    if (kind === "txt") {
      return {
        filename: "clear-write-prose.txt",
        mime: "text/plain;charset=utf-8",
        content: `${acceptedText}\n`,
      };
    }
    if (kind === "csv") {
      return {
        filename: "clear-write-clauses.csv",
        mime: "text/csv;charset=utf-8",
        content: formatWritingReportCsv({
          clauses: state.clauses,
          clauseStates: state.clauseStates,
        }),
      };
    }
    if (kind === "md") {
      return {
        filename: "clear-write-report.md",
        mime: "text/markdown;charset=utf-8",
        content: formatWritingMarkdown({
          title: state.title,
          format: state.format,
          acceptedText,
          beforeMetrics,
          afterMetrics,
          clauses: state.clauses,
          clauseStates: state.clauseStates,
          audioMeta: state.audioMeta,
          timings: state.timings,
        }),
      };
    }
    return {
      filename: "clear-write-bundle.json",
      mime: "application/json;charset=utf-8",
      content: formatWritingJson({
        title: state.title,
        format: state.format,
        originalText: state.rawText,
        acceptedText,
        beforeMetrics,
        afterMetrics,
        clauses: state.clauses,
        clauseStates: state.clauseStates,
        audioMeta: state.audioMeta,
        builtInAi: state.builtInCaps,
        timings: state.timings,
      }),
    };
  }

  exportWavBtn.addEventListener("click", () => {
    if (!state.wavBuffer) return;
    const voice = (state.audioMeta?.voice || state.selectedVoice || "bella").toLowerCase();
    triggerBlobDownload(`clear-write-${voice}-24k.wav`, state.wavBuffer, "audio/wav");
  });
  exportTxtBtn.addEventListener("click", () => {
    const exp = buildExport("txt");
    if (exp) triggerBlobDownload(exp.filename, exp.content, exp.mime);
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

  copyProseBtn.addEventListener("click", async () => {
    try {
      if (!navigator.clipboard?.writeText) {
        throw new Error("Clipboard API unavailable in this browser context.");
      }
      await navigator.clipboard.writeText(getDisplayProse() || state.rawText);
      setStatus("Copied current Focus Reader prose to clipboard.", "ok");
    } catch (err) {
      setStatus(`Clipboard copy failed: ${String(err?.message || err)}`, "err");
    }
  });

  // ── Upload, Drag-Drop & Paste Wiring ───────────────────────────────────────

  let dragDepth = 0;
  function clearDropHover() {
    dragDepth = 0;
    delete workspaceFrame.dataset.dropHover;
  }

  draftFileInput.addEventListener("change", () => {
    clearDropHover();
    clearInputError();
    const files = Array.from(draftFileInput.files || []);
    draftFileInput.value = "";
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
        loadDocument({
          rawText: text,
          fileName: "pasted-draft.txt",
          title: "Pasted Draft",
          presetId: null,
        });
        setStatus(`Pasted ${state.clauses.length} clauses locally (0 bytes uploaded).`);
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

  const webMcp = registerClearWriteWebMcpTools({
    proofAndSimplify: async ({ text, includeSimplify }) => {
      if (typeof text === "string" && text.trim()) {
        loadDocument({
          rawText: text,
          fileName: "webmcp-draft.txt",
          title: "WebMCP Draft",
          presetId: null,
        });
      }
      if (state.ready.stage1) await runGrammarProofing();
      if (includeSimplify && state.ready.stage3) await runPlainSimplifier();
      return {
        title: state.title,
        clauses: state.clauses.length,
        acceptedText: getDisplayProse(),
        ready: { ...state.ready },
      };
    },
    getReadabilityReport: () => ({
      before: computeReadabilityMetrics(state.rawText),
      after: computeReadabilityMetrics(getDisplayProse() || state.rawText),
      hunks: countHunkTotals(),
    }),
    selectPreset: (presetId) => selectPreset(presetId),
    decideHunk: (hunkId, decision) => {
      if (hunkId === "all") {
        decideAllHunks(decision);
      } else {
        for (const c of state.clauses) setHunkStatus(c.id, hunkId, decision);
      }
      return { hunks: countHunkTotals(), acceptedText: getDisplayProse() };
    },
    buildExport: (format) => buildExport(format),
  });

  window.addEventListener("pagehide", () => {
    if (state.autoRunTimer) clearTimeout(state.autoRunTimer);
    cleanupPaste();
    webMcp.cleanup();
    clients.stage1.dispose("Page unloading");
    clients.stage2.dispose("Page unloading");
    clients.stage3.dispose("Page unloading");
    revokeAudioUrl();
    revokePendingDownloads();
  });

  // Boot initial preset + Built-in AI capability probe cleanly
  void selectPreset(DOCUMENT_PRESETS[0].id);
  void initBuiltInAiProbe();

  return {
    state,
    clients,
    loaders,
    corePack,
    selectPreset,
    handleIncomingFiles,
    runGrammarProofing,
    runPlainSimplifier,
    runReadAloud,
    cancelActiveRun,
    setHunkStatus,
    decideAllHunks,
    buildExport,
    clearInputError,
  };
}
