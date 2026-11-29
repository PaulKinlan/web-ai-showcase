// Polyglot Localization & Subtitle Studio Controller (/showcases/polyglot-studio/)
// Chains THREE existing audited on-device Web Workers with zero duplicate runtimes:
//   1. Core Stage 1 (113.11 MB q8 WASM): ../../models/opus-mt-en-romance/worker.js (Xenova/opus-mt-en-ROMANCE)
//   2. Core Stage 2 (118 MB q8 WASM):    ../../models/opus-mt-en-romance/embed-worker.js (Xenova/paraphrase-multilingual-MiniLM-L12-v2)
//   3. Lazy Stage 3 (107.47 MB q8 WASM): ../../models/opus-mt-fr-en/worker.js (Xenova/opus-mt-fr-en)
//
// Zero DOM access at module top level so Node unit tests can import StageWorkerClient,
// registerPolyglotWebMcpTools, WORKER_URLS, and isDisposedError cleanly.

import {
  ALL_TARGET_CODES,
  checkPlaceholderIntegrity,
  classifyStudioFidelity,
  computeExpansionMetrics,
  computeLocaleStats,
  computeSubtitleMetrics,
  computeWordDiff,
  CURATED_PRESETS,
  detectAndParseSource,
  formatI18nBundle,
  formatLocalizedSrt,
  formatLocalizedVtt,
  formatMatrixCsv,
  formatQaAuditMarkdown,
  getLanguageMeta,
  getPresetById,
  normalizeTargetCodes,
  STAGE1_DTYPE,
  STAGE1_SIZE_MB,
  STAGE2_DTYPE,
  STAGE2_SIZE_MB,
  STAGE3_DTYPE,
  STAGE3_SIZE_MB,
  SUBTITLE_CPS_LIMIT,
  SUBTITLE_LINE_CHARS,
  TARGET_LANGUAGES,
  wrapSubtitleLines,
} from "./polyglot-studio-core.mjs";

export const WORKER_URLS = Object.freeze({
  stage1: new URL("../../models/opus-mt-en-romance/worker.js", import.meta.url),
  stage2: new URL("../../models/opus-mt-en-romance/embed-worker.js", import.meta.url),
  stage3: new URL("../../models/opus-mt-fr-en/worker.js", import.meta.url),
});

function makeDisposedError(message) {
  const err = new Error(message || "Model released from memory");
  err.code = "DISPOSED";
  err.isDisposed = true;
  return err;
}

export function isDisposedError(err) {
  return Boolean(err && (err.isDisposed === true || err.code === "DISPOSED"));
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
      } catch (err) {
        this._pending.delete(job.id);
        this._inFlight = null;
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
    if (msg.type === "step") {
      if (msg.id == null) return;
      const job = this._pending.get(msg.id);
      job?.onStep?.(msg);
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
      } else {
        const firstKey = this._pending.keys().next().value;
        if (firstKey != null) {
          const job = this._pending.get(firstKey);
          this._pending.delete(firstKey);
          if (this._inFlight === firstKey) this._inFlight = null;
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

  request(type, payload = {}, { onStep = null } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(makeDisposedError(`${this.label} is not initialised yet.`));
    }
    const worker = this.worker;
    const id = ++this._id;
    const msg = { ...payload, type, id };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, worker, payload: msg, resolve, reject, onStep });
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

export function registerPolyglotWebMcpTools(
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
      name: "polyglot_get_snapshot",
      description:
        "Return the current Polyglot Studio localization snapshot: source format, active Romance target languages, localized rows, MiniLM fidelity scores, and FR-to-EN back-translation results.",
      inputSchema: { type: "object", properties: {} },
      execute: async () => api.getSnapshot(),
    },
    {
      name: "polyglot_set_preset",
      description:
        "Switch Polyglot Studio to one of the curated presets (saas-ui, launch-srt, support-csv, release-notes) and localize when Stage 1 is ready.",
      inputSchema: {
        type: "object",
        properties: {
          presetId: {
            type: "string",
            enum: ["saas-ui", "launch-srt", "support-csv", "release-notes"],
          },
        },
        required: ["presetId"],
      },
      execute: async ({ presetId } = {}) => api.selectPreset(presetId),
    },
    {
      name: "polyglot_localize_text",
      description:
        "Load custom English JSON, SRT, VTT, CSV, or text into Polyglot Studio and run Stage 1 (EN->5 Romance) + Stage 2 (MiniLM Fidelity) locally.",
      inputSchema: {
        type: "object",
        properties: {
          rawText: { type: "string" },
          fileName: { type: "string" },
        },
        required: ["rawText"],
      },
      execute: async ({ rawText, fileName } = {}) => api.applyRawSource(rawText, fileName || ""),
    },
    {
      name: "polyglot_export_bundle",
      description:
        "Generate an export payload (json, srt, vtt, csv, or md) from the current localized rows including any inline human edits.",
      inputSchema: {
        type: "object",
        properties: {
          kind: { type: "string", enum: ["json", "srt", "vtt", "csv", "md"] },
          lang: { type: "string", enum: ["fr", "es", "it", "pt", "ro"] },
        },
        required: ["kind"],
      },
      execute: async ({ kind, lang } = {}) => api.buildExport(kind, lang || "fr"),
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

// ── DOM & Export Helpers (Zero innerHTML, Tracked Blob Cleanup) ──────────────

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

function readThemePalette() {
  const cs = getComputedStyle(document.documentElement);
  const pick = (name, fallback) => cs.getPropertyValue(name).trim() || fallback;
  return {
    color: pick("--color", "rgb(25 24 22)"),
    bg: pick("--background", "rgb(249 248 244)"),
    bgSecondary: pick("--bg-secondary", "rgb(242 239 232)"),
    bgRaised: pick("--bg-raised", "rgb(255 255 255)"),
    border: pick("--border", "rgb(226 221 211)"),
    borderStrong: pick("--border-strong", "rgb(133 126 116)"),
    muted: pick("--muted", "rgb(87 83 78)"),
    accent: pick("--accent", "rgb(63 53 232)"),
    good: pick("--good", "rgb(21 108 50)"),
    warn: pick("--warn", "rgb(154 82 0)"),
    bad: pick("--bad", "rgb(180 35 24)"),
    fontMono: pick("--font-mono", "ui-monospace, monospace"),
    fontBody: pick("--font-body", "system-ui, sans-serif"),
  };
}

function hasFileTransfer(ev) {
  const dt = ev.dataTransfer;
  if (!dt) return false;
  const types = dt.types;
  if (types && typeof types.includes === "function") return types.includes("Files");
  if (types && typeof types.contains === "function") return types.contains("Files");
  return Boolean(dt.files && dt.files.length > 0);
}

// ── Responsive Chart Canvas (Theme Tokens Only, Zero Overlapping Mobile Labels) ─

export function drawExpansionFidelityChart(canvas, localeStats) {
  if (!canvas || typeof canvas.getContext !== "function") return;
  const rect = canvas.getBoundingClientRect();
  const cssW = Math.max(280, Math.round(rect.width || 460));
  const compact = cssW < 420;
  const cssH = compact ? 250 : 220;
  const dpr = Math.min(2, globalThis.devicePixelRatio || 1);

  if (canvas.style) {
    canvas.style.blockSize = `${cssH}px`;
  }
  if (canvas.width !== cssW * dpr || canvas.height !== cssH * dpr) {
    canvas.width = cssW * dpr;
    canvas.height = cssH * dpr;
  }

  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const pal = readThemePalette();
  ctx.save();
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, cssW, cssH);
  ctx.fillStyle = pal.bgRaised;
  ctx.fillRect(0, 0, cssW, cssH);

  const items = Array.isArray(localeStats) && localeStats.length
    ? localeStats
    : TARGET_LANGUAGES.map((l) => ({
      code: l.code,
      name: l.name,
      translatedCount: 0,
      meanExpansionPct: 0,
      meanCosine: null,
      fidelityTier: "neutral",
    }));

  const padTop = compact ? 30 : 28;
  const padBottom = 14;
  const padLeft = compact ? 38 : 48;
  const padRight = compact ? 12 : 16;
  const plotW = Math.max(120, cssW - padLeft - padRight);
  const plotH = Math.max(90, cssH - padTop - padBottom);

  // Header legend (non-overlapping)
  ctx.font = `600 10.5px ${pal.fontMono}`;
  ctx.textBaseline = "middle";
  ctx.textAlign = "left";
  ctx.fillStyle = pal.accent;
  ctx.fillRect(padLeft, 9, 10, 10);
  ctx.fillStyle = pal.color;
  ctx.fillText(compact ? "Exp %" : "Mean Expansion %", padLeft + 15, 14);

  const leg2X = padLeft + (compact ? 82 : 148);
  ctx.fillStyle = pal.good;
  ctx.fillRect(leg2X, 9, 10, 10);
  ctx.fillStyle = pal.color;
  ctx.fillText(compact ? "MiniLM cos" : "MiniLM Fidelity (0–1)", leg2X + 15, 14);

  const rowH = plotH / items.length;
  const barH = Math.max(7, Math.min(11, Math.floor((rowH - 12) / 2)));
  const maxExpAbs = Math.max(40, ...items.map((s) => Math.abs(s.meanExpansionPct || 0)));

  for (let i = 0; i < items.length; i++) {
    const s = items[i];
    const y0 = padTop + i * rowH;
    const midY = y0 + rowH * 0.5;

    if (i > 0) {
      ctx.strokeStyle = pal.border;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(padLeft, y0);
      ctx.lineTo(cssW - padRight, y0);
      ctx.stroke();
    }

    // Locale code label on left
    ctx.font = `700 11px ${pal.fontMono}`;
    ctx.fillStyle = pal.color;
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.fillText(s.code.toUpperCase(), 8, midY);

    // Track 1: Expansion % bar
    const expTrackY = midY - barH - 2;
    const labelReserve = compact ? 52 : 60;
    const trackW = Math.max(60, plotW - labelReserve);
    ctx.fillStyle = pal.bgSecondary;
    ctx.fillRect(padLeft, expTrackY, trackW, barH);
    const expFrac = s.translatedCount > 0
      ? Math.min(1, Math.abs(s.meanExpansionPct) / maxExpAbs)
      : 0;
    ctx.fillStyle = s.meanExpansionPct > 28
      ? pal.bad
      : s.meanExpansionPct > 15
      ? pal.warn
      : pal.accent;
    if (expFrac > 0) ctx.fillRect(padLeft, expTrackY, Math.max(3, trackW * expFrac), barH);

    ctx.font = `500 10px ${pal.fontMono}`;
    ctx.fillStyle = pal.muted;
    ctx.textAlign = "right";
    const expTxt = s.translatedCount > 0
      ? `${s.meanExpansionPct >= 0 ? "+" : ""}${s.meanExpansionPct.toFixed(0)}%`
      : "–";
    ctx.fillText(expTxt, cssW - padRight, expTrackY + barH * 0.5);

    // Track 2: MiniLM Fidelity cosine bar
    const cosTrackY = midY + 2;
    ctx.fillStyle = pal.bgSecondary;
    ctx.fillRect(padLeft, cosTrackY, trackW, barH);
    const cosVal = Number.isFinite(s.meanCosine) ? Math.max(0, Math.min(1, s.meanCosine)) : 0;
    ctx.fillStyle = s.fidelityTier === "good"
      ? pal.good
      : s.fidelityTier === "warn"
      ? pal.warn
      : s.fidelityTier === "bad"
      ? pal.bad
      : pal.borderStrong;
    if (cosVal > 0) ctx.fillRect(padLeft, cosTrackY, Math.max(3, trackW * cosVal), barH);

    ctx.fillStyle = s.fidelityTier === "good"
      ? pal.good
      : s.fidelityTier === "warn"
      ? pal.warn
      : s.fidelityTier === "bad"
      ? pal.bad
      : pal.muted;
    ctx.fillText(
      Number.isFinite(s.meanCosine) ? s.meanCosine.toFixed(2) : "–",
      cssW - padRight,
      cosTrackY + barH * 0.5,
    );
  }

  ctx.restore();
}

// ── Main Studio Initialiser ──────────────────────────────────────────────────

export function initPolyglotStudio({ createModelLoader, createModelPack, initStudioBar = null }) {
  const $ = (id) => document.getElementById(id);

  const shell = initStudioBar ? initStudioBar() : { isStandalone: false };
  if (shell?.isStandalone) {
    const back = $("studioBack");
    if (back) back.href = "https://webai.show/showcases/";
  }

  const presetRow = $("presetRow");
  const sourceFileInput = $("sourceFileInput");
  const workspaceFrame = $("workspaceFrame");
  const langChipsEl = $("langChips");
  const beamSelect = $("beamSelect");
  const runBtn = $("runBtn");
  const scoreBtn = $("scoreBtn");
  const backTransBtn = $("backTransBtn");
  const statusEl = $("studioStatus");
  const progressEl = $("studioProgress");
  const sourceMetaPill = $("sourceMetaPill");
  const matrixWrap = $("matrixWrap");
  const sourceEditor = $("sourceEditor");
  const applySourceBtn = $("applySourceBtn");

  const mItems = $("mItems");
  const mMeanExp = $("mMeanExp");
  const mMeanCos = $("mMeanCos");
  const mAlerts = $("mAlerts");
  const mLatency = $("mLatency");

  const simUiWrap = $("simUiWrap");
  const simUiGrid = $("simUiGrid");
  const simSrtWrap = $("simSrtWrap");
  const srtStageTime = $("srtStageTime");
  const srtStageHud = $("srtStageHud");
  const srtStageText = $("srtStageText");
  const srtPrevBtn = $("srtPrevBtn");
  const srtNextBtn = $("srtNextBtn");
  const srtLangTabs = $("srtLangTabs");
  const srtTelemetry = $("srtTelemetry");
  const chartCanvas = $("chartCanvas");

  const backTransCard = $("backTransCard");
  const backTransMeta = $("backTransMeta");
  const backTransOrig = $("backTransOrig");
  const backTransFr = $("backTransFr");
  const backTransOut = $("backTransOut");
  const backTransDiff = $("backTransDiff");

  const exportJsonBtn = $("exportJsonBtn");
  const exportSrtBtn = $("exportSrtBtn");
  const exportVttBtn = $("exportVttBtn");
  const exportSrtLang = $("exportSrtLang");
  const exportCsvBtn = $("exportCsvBtn");
  const exportMdBtn = $("exportMdBtn");

  const clients = {
    stage1: new StageWorkerClient({
      label: "OPUS-MT EN→Romance",
      workerUrl: WORKER_URLS.stage1,
      resultTypes: ["fanoutResult"],
    }),
    stage2: new StageWorkerClient({
      label: "Multilingual MiniLM-L12-v2",
      workerUrl: WORKER_URLS.stage2,
      resultTypes: ["fidelityResult"],
    }),
    stage3: new StageWorkerClient({
      label: "OPUS-MT FR→EN Verifier",
      workerUrl: WORKER_URLS.stage3,
      resultTypes: ["result", "batchResult"],
    }),
  };

  const STAGE_LABELS = {
    stage1: "OPUS-MT EN→Romance",
    stage2: "Multilingual MiniLM-L12-v2",
    stage3: "OPUS-MT FR→EN Verifier",
  };

  const state = {
    presetId: CURATED_PRESETS[0].id,
    sourceTitle: CURATED_PRESETS[0].label,
    fileName: CURATED_PRESETS[0].fileName,
    format: "json",
    sentenceAlign: false,
    rawText: CURATED_PRESETS[0].rawText,
    sourceValid: true,
    sourceError: null,
    readingSource: false,
    rows: [],
    selectedRowIndex: 0,
    srtPreviewLang: "fr",
    selectedLangs: new Set(ALL_TARGET_CODES),
    stageSnap: { stage1: null, stage2: null, stage3: null },
    ready: { stage1: false, stage2: false, stage3: false },
    stageInfo: { stage1: null, stage2: null, stage3: null },
    packing: false,
    busy: { pipeline: false, backtrans: false },
    activeStageId: null,
    activePipeToken: 0,
    nextPipeToken: 0,
    stage1RunSeq: 0,
    scoreSeq: 0,
    backSeq: 0,
    uploadSeq: 0,
    renderSeq: 0,
    sourceVersion: 0,
    timings: { stage1Ms: null, stage2Ms: null, stage3Ms: null },
    nanTotal: 0,
    autoRanCore: false,
    rowRescoreTimers: new Map(),
  };

  const rowRefs = new Map();
  let loaders = {};
  let corePack = null;

  function activeLangs() {
    return normalizeTargetCodes(ALL_TARGET_CODES.filter((c) => state.selectedLangs.has(c)));
  }

  function setStatus(text, tone = "neutral") {
    if (state.sourceError && tone !== "err") {
      statusEl.textContent = state.sourceError;
      statusEl.classList.toggle("ok", false);
      statusEl.classList.toggle("err", true);
      return;
    }
    statusEl.textContent = text;
    statusEl.classList.toggle("ok", tone === "ok");
    statusEl.classList.toggle("err", tone === "err");
  }

  function clearPendingRescoreTimers() {
    for (const timer of state.rowRescoreTimers.values()) clearTimeout(timer);
    state.rowRescoreTimers.clear();
  }

  function setProgress(done, total) {
    if (!total || done >= total) {
      progressEl.hidden = true;
      progressEl.value = 0;
      progressEl.max = 100;
      return;
    }
    progressEl.hidden = false;
    progressEl.max = total;
    progressEl.value = done;
  }

  function anyTranslationsPresent() {
    const langs = activeLangs();
    return state.rows.some((r) => langs.some((c) => Boolean(r.translations?.[c]?.translation)));
  }

  function selectedRow() {
    if (!state.rows.length) return null;
    const idx = Math.max(0, Math.min(state.rows.length - 1, state.selectedRowIndex));
    return state.rows[idx] || null;
  }

  function syncControls() {
    const hasValidRows = state.sourceValid && !state.sourceError && !state.readingSource &&
      state.rows.length > 0;
    const hasLangs = state.selectedLangs.size > 0;
    const busyPipe = state.busy.pipeline;
    const hasTrans = hasValidRows && anyTranslationsPresent();
    const coreMb = Math.round(STAGE1_SIZE_MB + STAGE2_SIZE_MB);
    const stage2Mb = Math.round(STAGE2_SIZE_MB);
    const stage3Mb = Math.round(STAGE3_SIZE_MB);
    const loadingCore = state.packing ||
      state.stageSnap.stage1?.state === "downloading" ||
      state.stageSnap.stage1?.state === "initialising" ||
      state.stageSnap.stage2?.state === "downloading" ||
      state.stageSnap.stage2?.state === "initialising";
    const loadingStage3 = state.stageSnap.stage3?.state === "downloading" ||
      state.stageSnap.stage3?.state === "initialising";

    // Zero dead disabled primary CTAs on fresh visit: keep enabled with honest size/action labels
    runBtn.disabled = busyPipe || loadingCore || !hasValidRows || !hasLangs;
    runBtn.textContent = state.ready.stage1
      ? busyPipe ? "Translating…" : "Translate All"
      : loadingCore
      ? `Downloading (~${coreMb} MB)…`
      : `Download & Translate (~${coreMb} MB)`;

    scoreBtn.disabled = busyPipe || loadingCore || !hasValidRows || !hasLangs;
    scoreBtn.textContent = state.ready.stage2
      ? "Check Fidelity"
      : state.ready.stage1 && hasTrans
      ? `Check Fidelity (~${stage2Mb} MB)`
      : `Check Fidelity (~${coreMb} MB)`;

    backTransBtn.disabled = busyPipe || state.busy.backtrans || loadingCore || loadingStage3 ||
      !hasValidRows;
    backTransBtn.textContent = state.ready.stage3
      ? "Verify FR → EN"
      : loadingStage3
      ? `Downloading (+${stage3Mb} MB)…`
      : `Verify FR → EN (+${stage3Mb} MB)`;

    const canExport = hasValidRows && hasTrans;
    exportJsonBtn.disabled = !canExport;
    exportSrtBtn.disabled = !canExport;
    exportVttBtn.disabled = !canExport;
    exportCsvBtn.disabled = !canExport;
    exportMdBtn.disabled = !canExport;

    for (const btn of presetRow.querySelectorAll("[data-preset-id]")) {
      btn.setAttribute("aria-pressed", String(btn.dataset.presetId === state.presetId));
    }
    for (const btn of langChipsEl.querySelectorAll("[data-lang]")) {
      btn.setAttribute("aria-pressed", String(state.selectedLangs.has(btn.dataset.lang)));
    }
  }

  // ── Summary Metrics & Canvas Chart ─────────────────────────────────────────

  function updateMetricsAndChart() {
    const langs = activeLangs();
    if (!state.sourceValid || !state.rows.length) {
      mItems.textContent = "0";
      mMeanExp.textContent = "–";
      mMeanCos.textContent = "–";
      mMeanCos.className = "";
      mAlerts.textContent = "–";
      mAlerts.className = "";
      mLatency.textContent = "–";
      drawExpansionFidelityChart(chartCanvas, []);
      return;
    }

    const stats = computeLocaleStats(state.rows, langs, state.format);
    const activeStats = stats.filter((s) => s.translatedCount > 0);
    mItems.textContent = `${state.rows.length} · ${state.format.toUpperCase()}`;

    if (activeStats.length) {
      const meanExp = activeStats.reduce((a, b) => a + b.meanExpansionPct, 0) / activeStats.length;
      mMeanExp.textContent = `${meanExp >= 0 ? "+" : ""}${meanExp.toFixed(1)}%`;
    } else {
      mMeanExp.textContent = "–";
    }

    const cosStats = activeStats.filter((s) => Number.isFinite(s.meanCosine));
    if (cosStats.length) {
      const meanCos = cosStats.reduce((a, b) => a + b.meanCosine, 0) / cosStats.length;
      const cls = classifyStudioFidelity(meanCos);
      mMeanCos.textContent = `${meanCos.toFixed(3)} · ${cls.short}`;
      mMeanCos.className = cls.tier === "neutral" ? "" : cls.tier;
    } else {
      mMeanCos.textContent = "–";
      mMeanCos.className = "";
    }

    const totalAlerts = stats.reduce(
      (a, s) => a + s.overflowCount + s.placeholderIssues + s.cpsAlerts,
      0,
    );
    if (activeStats.length) {
      mAlerts.textContent = totalAlerts === 0
        ? "0 alerts ✓"
        : `${totalAlerts} alert${totalAlerts === 1 ? "" : "s"}`;
      mAlerts.className = totalAlerts === 0 ? "good" : "warn";
    } else {
      mAlerts.textContent = "–";
      mAlerts.className = "";
    }

    const parts = [];
    if (state.timings.stage1Ms != null) parts.push(`S1 ${state.timings.stage1Ms} ms`);
    if (state.timings.stage2Ms != null) parts.push(`S2 ${state.timings.stage2Ms} ms`);
    if (state.timings.stage3Ms != null) parts.push(`S3 ${state.timings.stage3Ms} ms`);
    mLatency.textContent = parts.length ? parts.join(" · ") : "–";

    drawExpansionFidelityChart(chartCanvas, stats);
  }

  // ── Live Simulator (UI Component Stress Preview OR 16:9 Subtitle Safe-Area) ─

  function updateSimulator() {
    const langs = activeLangs();
    const isSub = state.format === "srt" || state.format === "vtt";
    simUiWrap.hidden = isSub;
    simSrtWrap.hidden = !isSub;

    if (!state.sourceValid || !state.rows.length) {
      simUiGrid.replaceChildren(
        el("p", {
          class: "muted",
          textContent: "Load a valid source document to preview live UI & subtitle layouts.",
        }),
      );
      srtStageTime.textContent = "–";
      srtStageHud.textContent = "No cue loaded";
      srtStageText.textContent =
        "Load an .SRT or .VTT file to inspect reading speed and line wraps.";
      srtTelemetry.replaceChildren();
      return;
    }

    if (isSub) {
      const cue = selectedRow() || state.rows[0];
      const previewCodes = ["en", ...langs];
      if (!previewCodes.includes(state.srtPreviewLang)) {
        state.srtPreviewLang = langs[0] || "en";
      }

      srtLangTabs.replaceChildren(
        ...previewCodes.map((code) => {
          const btn = el("button", {
            type: "button",
            class: "ps-srt-lang-tab",
            "aria-pressed": String(state.srtPreviewLang === code),
            textContent: code.toUpperCase(),
          });
          btn.addEventListener("click", () => {
            state.srtPreviewLang = code;
            updateSimulator();
          });
          return btn;
        }),
      );

      const rawDisplayText = state.srtPreviewLang === "en"
        ? cue.source
        : cue.translations?.[state.srtPreviewLang]?.translation || cue.source;
      const metrics = computeSubtitleMetrics(rawDisplayText, cue.durationSec);
      const wrapped = wrapSubtitleLines(rawDisplayText, SUBTITLE_LINE_CHARS);

      srtStageTime.textContent = `Cue ${state.selectedRowIndex + 1}/${state.rows.length} · ${
        cue.timecodeSrt || cue.timecodeVtt || ""
      }`;
      srtStageHud.textContent = `${state.srtPreviewLang.toUpperCase()} · ${
        metrics.cps !== null ? `${metrics.cps} CPS` : "– CPS"
      } · ${metrics.lineCount}L`;
      srtStageText.textContent = wrapped.slice(0, 3).join("\n");

      const cpsBadge = el("span", {
        class: `ps-badge ${metrics.cpsOver ? "bad" : "good"}`,
        textContent: metrics.cps !== null
          ? `${metrics.cps} CPS (${
            metrics.cpsOver ? `> ${SUBTITLE_CPS_LIMIT} limit` : `<= ${SUBTITLE_CPS_LIMIT} OK`
          })`
          : "No timing",
      });
      const wrapBadge = el("span", {
        class: `ps-badge ${metrics.wrapOver ? "warn" : "good"}`,
        textContent:
          `${metrics.lineCount} lines · max ${metrics.longestWrappedLine}/${SUBTITLE_LINE_CHARS} chars`,
      });
      srtTelemetry.replaceChildren(cpsBadge, wrapBadge);
      srtPrevBtn.disabled = state.selectedRowIndex <= 0;
      srtNextBtn.disabled = state.selectedRowIndex >= state.rows.length - 1;
      return;
    }

    // UI Component Stress Preview (EN + active Romance locales)
    const navRow = state.rows.find((r) => /nav|button|heading/i.test(r.surface)) || state.rows[0];
    const ctaRow = state.rows.find((r) => /button|cta/i.test(r.key + " " + r.surface)) ||
      state.rows[Math.min(2, state.rows.length - 1)];
    const toastRow = state.rows.find((r) => /toast|banner|chat/i.test(r.key + " " + r.surface)) ||
      state.rows[Math.min(4, state.rows.length - 1)];
    const modalTitleRow =
      state.rows.find((r) => /modal-title|title/i.test(r.key + " " + r.surface)) ||
      state.rows[Math.min(1, state.rows.length - 1)];
    const modalBodyRow =
      state.rows.find((r) => /modal-body|empty|email|paragraph/i.test(r.key + " " + r.surface)) ||
      state.rows[state.rows.length - 1];

    const pickVal = (row, code) =>
      code === "en" ? row.source : row.translations?.[code]?.translation || row.source;

    const localeCards = ["en", ...langs].map((code) => {
      const meta = code === "en" ? { code: "en", name: "English (Source)" } : getLanguageMeta(code);
      const navTxt = pickVal(navRow, code);
      const ctaTxt = pickVal(ctaRow, code);
      const toastTxt = pickVal(toastRow, code);
      const mTitle = pickVal(modalTitleRow, code);
      const mBody = pickVal(modalBodyRow, code);

      const ctaExp = computeExpansionMetrics(ctaRow.source, ctaTxt, ctaRow.budgetChars || 28);
      const isOverflow = code !== "en" && (ctaExp.overBudget || ctaExp.risk === "overflow");
      const badgeTxt = code === "en"
        ? `${ctaTxt.length} ch`
        : `${ctaExp.expansionPct >= 0 ? "+" : ""}${ctaExp.expansionPct.toFixed(0)}%${
          isOverflow ? " · OVERFLOW" : ""
        }`;

      return el(
        "div",
        { class: `ps-ui-locale-card${isOverflow ? " is-overflow" : ""}` },
        el(
          "div",
          { class: "ps-ui-locale-head" },
          el("span", { textContent: `${code.toUpperCase()} · ${meta.name}` }),
          el("span", {
            class: `ps-badge ${
              code === "en" ? "" : isOverflow ? "bad" : ctaExp.risk === "warn" ? "warn" : "good"
            }`,
            textContent: badgeTxt,
          }),
        ),
        el(
          "div",
          { class: "ps-ui-mock-nav" },
          el("span", { class: "ps-ui-mock-pill", title: navTxt, textContent: navTxt }),
          el("span", { class: "muted", textContent: "Docs" }),
        ),
        el("div", {
          class: `ps-ui-mock-btn-box${isOverflow ? " is-overflow" : ""}`,
          textContent: ctaTxt,
        }),
        el("div", { class: "ps-ui-mock-toast", textContent: toastTxt }),
        el(
          "div",
          { class: "ps-ui-mock-modal" },
          el("strong", { textContent: mTitle }),
          el("span", { textContent: mBody }),
        ),
      );
    });

    simUiGrid.replaceChildren(...localeCards);
  }

  // ── Stage 3 Round-Trip Back-Translation Drawer ─────────────────────────────

  function updateBackTransDrawer() {
    const row = selectedRow();
    if (!row || !state.sourceValid) {
      backTransMeta.textContent =
        "Select a localized row to inspect FR → EN round-trip verification.";
      backTransOrig.textContent = "–";
      backTransFr.textContent = "–";
      backTransOut.textContent = "–";
      backTransDiff.replaceChildren();
      return;
    }

    const frText = row.translations?.fr?.translation || "";
    const bt = row.backTranslation;
    backTransOrig.textContent = row.source;
    backTransFr.textContent = frText || "(Run Stage 1 EN→FR first)";

    if (!bt?.translation) {
      backTransMeta.textContent = state.ready.stage3
        ? `Ready for ${row.key} — press Verify FR → EN Round-Trip.`
        : "Stage 3 (Xenova/opus-mt-fr-en, 107.47 MB) is lazy — download only when round-trip verification is needed.";
      backTransOut.textContent = "Not verified yet.";
      backTransDiff.replaceChildren();
      return;
    }

    const diff = computeWordDiff(row.source, bt.translation);
    const cosTxt = Number.isFinite(bt.cosine)
      ? ` · MiniLM EN↔BackEN cos ${bt.cosine.toFixed(3)}`
      : "";
    backTransMeta.textContent = `${row.key} · ${bt.ms} ms · Word overlap ${
      (diff.jaccard * 100).toFixed(0)
    }%${cosTxt}`;
    backTransOut.textContent = bt.translation;

    backTransDiff.replaceChildren(
      ...diff.tokens.map((tok) =>
        el("span", {
          class: `ps-diff-tok is-${tok.kind}`,
          textContent: tok.text,
        })
      ),
    );
  }

  // ── Focus-Preserving Localization Matrix DOM Management ────────────────────

  function updateCellMetricsDom(row, lang) {
    const ref = rowRefs.get(row.id)?.cells?.get(lang);
    if (!ref) return;
    const cell = row.translations?.[lang] || { translation: "", cosine: null, edited: false };
    const text = cell.translation || "";

    if (!text) {
      ref.expBadge.textContent = "–";
      ref.expBadge.className = "ps-badge";
      ref.cosBadge.textContent = "cos –";
      ref.cosBadge.className = "ps-badge";
      ref.footNote.textContent = "Awaiting Stage 1";
      ref.footNote.className = "muted";
      return;
    }

    const exp = computeExpansionMetrics(row.source, text, row.budgetChars);
    ref.expBadge.textContent = `${exp.expansionPct >= 0 ? "+" : ""}${exp.expansionPct.toFixed(0)}%${
      exp.overBudget ? " !" : ""
    }`;
    ref.expBadge.className = `ps-badge ${
      exp.overBudget || exp.risk === "overflow" ? "bad" : exp.risk === "warn" ? "warn" : "good"
    }`;

    const fid = classifyStudioFidelity(cell.cosine);
    ref.cosBadge.textContent = Number.isFinite(cell.cosine)
      ? `cos ${cell.cosine.toFixed(2)}`
      : "cos –";
    ref.cosBadge.className = `ps-badge ${fid.tier === "neutral" ? "" : fid.tier}`;

    const ph = checkPlaceholderIntegrity(row.source, text);
    if (state.format === "srt" || state.format === "vtt") {
      const sub = computeSubtitleMetrics(text, row.durationSec);
      const cpsStr = sub.cps !== null ? `${sub.cps} CPS` : `${text.length} ch`;
      const warn = sub.cpsOver || sub.wrapOver || ph.status === "missing";
      const phPart = ph.status === "missing" ? ` · missing ${ph.missing.join(" ")}` : "";
      ref.footNote.textContent =
        `${cpsStr} · ${sub.lineCount}L (${sub.longestWrappedLine} ch)${phPart}`;
      ref.footNote.className = warn ? "bad" : "good";
    } else if (ph.status === "missing") {
      ref.footNote.textContent = `Missing placeholder: ${ph.missing.join(", ")}`;
      ref.footNote.className = "bad";
    } else if (ph.status === "ok") {
      ref.footNote.textContent = `Placeholders preserved (${ph.preserved.length}) ✓${
        cell.edited ? " · edited" : ""
      }`;
      ref.footNote.className = "good";
    } else {
      ref.footNote.textContent = `${exp.tgtChars} chars${
        row.budgetChars ? ` / ${row.budgetChars}` : ""
      }${cell.edited ? " · edited" : ""}`;
      ref.footNote.className = exp.overBudget ? "bad" : "muted";
    }
  }

  function syncRowCellValuesDom(row) {
    const map = rowRefs.get(row.id)?.cells;
    if (!map) return;
    for (const [lang, ref] of map.entries()) {
      const val = row.translations?.[lang]?.translation || "";
      if (document.activeElement !== ref.textarea && ref.textarea.value !== val) {
        ref.textarea.value = val;
      }
      updateCellMetricsDom(row, lang);
    }
  }

  function selectRowIndex(idx) {
    state.selectedRowIndex = Math.max(0, Math.min(state.rows.length - 1, idx));
    for (const [rowId, ref] of rowRefs.entries()) {
      const isSel = state.rows[state.selectedRowIndex]?.id === rowId;
      ref.card.dataset.selected = String(isSel);
    }
    updateSimulator();
    updateBackTransDrawer();
  }

  function rebuildMatrixDom() {
    rowRefs.clear();
    const langs = activeLangs();

    if (!state.sourceValid || !state.rows.length) {
      matrixWrap.replaceChildren(
        el(
          "div",
          { class: "ps-row-card" },
          el("p", {
            class: "muted",
            textContent: state.sourceError ||
              "No localizable entries loaded. Select a preset or upload a file above.",
          }),
        ),
      );
      updateMetricsAndChart();
      updateSimulator();
      updateBackTransDrawer();
      syncControls();
      return;
    }

    const cards = state.rows.map((row, rowIdx) => {
      const cellMap = new Map();
      const focusBtn = el("button", {
        type: "button",
        class: "ps-row-focus-btn",
        textContent: row.key,
      });
      focusBtn.addEventListener("click", () => selectRowIndex(rowIdx));

      const surfaceLabel = row.timecodeSrt || row.timecodeVtt || row.surface || "text";
      const budgetTag = row.budgetChars ? ` · budget ${row.budgetChars} ch` : "";

      const localeCards = langs.map((code) => {
        const meta = getLanguageMeta(code);
        const expBadge = el("span", { class: "ps-badge", textContent: "–" });
        const cosBadge = el("span", { class: "ps-badge", textContent: "cos –" });
        const textarea = el("textarea", {
          class: "matrix-cell-input",
          rows: "2",
          lang: meta.bcp47,
          spellcheck: "false",
          "aria-label": `${row.key} ${meta.name} translation`,
          "data-row-id": row.id,
          "data-lang": code,
        });
        textarea.value = row.translations?.[code]?.translation || "";
        textarea.addEventListener("focus", () => {
          if (state.selectedRowIndex !== rowIdx) selectRowIndex(rowIdx);
        });
        textarea.addEventListener("input", () => {
          if (!row.translations) row.translations = {};
          const prev = row.translations[code] || {};
          row.translations[code] = {
            ...prev,
            code,
            translation: textarea.value,
            edited: true,
            cosine: null,
          };
          if (code === "fr") row.backTranslation = null;
          updateCellMetricsDom(row, code);
          updateMetricsAndChart();
          updateSimulator();
          if (code === "fr") updateBackTransDrawer();
          syncControls();
          scheduleRowFidelityRescore(row.id);
        });

        const footNote = el("span", { class: "muted", textContent: "Awaiting Stage 1" });
        const cellCard = el(
          "div",
          { class: "ps-cell-card" },
          el(
            "div",
            { class: "ps-cell-top" },
            el("span", {
              class: "ps-cell-lang",
              textContent: `${code.toUpperCase()} · ${meta.name}`,
            }),
            el("div", { class: "ps-cell-badges" }, expBadge, cosBadge),
          ),
          textarea,
          el("div", { class: "ps-cell-foot" }, footNote),
        );
        cellMap.set(code, { textarea, expBadge, cosBadge, footNote });
        return cellCard;
      });

      const card = el(
        "article",
        {
          class: "ps-row-card",
          "data-row-id": row.id,
          "data-selected": String(rowIdx === state.selectedRowIndex),
        },
        el(
          "div",
          { class: "ps-row-head" },
          el(
            "div",
            { class: "ps-row-id-group" },
            focusBtn,
            el("span", { class: "ps-row-surface", textContent: `${surfaceLabel}${budgetTag}` }),
          ),
        ),
        el(
          "div",
          { class: "ps-parallel-columns" },
          el(
            "div",
            { class: "ps-source-col" },
            el("span", { class: "ps-col-tag", textContent: "EN · Source" }),
            el("p", { class: "ps-row-source", lang: "en", textContent: row.source }),
          ),
          el("div", { class: "ps-locale-grid" }, ...localeCards),
        ),
      );

      rowRefs.set(row.id, { card, cells: cellMap });
      return card;
    });

    matrixWrap.replaceChildren(...cards);
    for (const row of state.rows) syncRowCellValuesDom(row);
    updateMetricsAndChart();
    updateSimulator();
    updateBackTransDrawer();
    syncControls();
  }

  // ── Source Loading (Presets, Upload, Drop, Paste, Editor) ──────────────────

  function applyParsedSource(
    { rawText, fileName, title, presetId = null, formatHint = "", sentenceAlign = false },
  ) {
    const parsed = detectAndParseSource(rawText, fileName, formatHint);
    clearPendingRescoreTimers();
    state.uploadSeq += 1;
    state.readingSource = false;
    state.stage1RunSeq += 1;
    state.scoreSeq += 1;
    state.backSeq += 1;
    state.renderSeq += 1;
    state.busy.pipeline = false;
    state.busy.backtrans = false;
    state.activeStageId = null;
    state.activePipeToken = 0;

    state.sourceVersion += 1;
    state.sourceError = null;
    state.sourceValid = true;
    state.presetId = presetId;
    state.sourceTitle = title;
    state.fileName = fileName;
    state.format = parsed.format;
    state.sentenceAlign = Boolean(sentenceAlign) || parsed.format === "text";
    state.rawText = rawText;
    state.rows = parsed.items.map((it) => ({
      ...it,
      translations: {},
      backTranslation: null,
    }));
    state.selectedRowIndex = 0;
    state.timings = { stage1Ms: null, stage2Ms: null, stage3Ms: null };
    state.nanTotal = 0;

    sourceEditor.value = rawText;
    sourceMetaPill.textContent =
      `${parsed.format.toUpperCase()} · ${state.rows.length} items · 0 uploads`;
    setProgress(0, 0);
    rebuildMatrixDom();

    if (state.ready.stage1 && !state.packing) {
      void runLocalizationPipeline();
    } else {
      const coreMb = Math.round(STAGE1_SIZE_MB + STAGE2_SIZE_MB);
      setStatus(
        `${title} loaded (${state.rows.length} ${parsed.format.toUpperCase()} items). Click Download & Translate (~${coreMb} MB) to localize locally.`,
      );
    }
  }

  function handleSourceFailure(err) {
    clearPendingRescoreTimers();
    state.uploadSeq += 1;
    state.readingSource = false;
    state.stage1RunSeq += 1;
    state.scoreSeq += 1;
    state.backSeq += 1;
    state.renderSeq += 1;
    state.busy.pipeline = false;
    state.busy.backtrans = false;
    state.activeStageId = null;
    state.activePipeToken = 0;
    state.sourceValid = false;
    state.rows = [];
    state.sourceError = String(err?.message || err || "Could not parse the uploaded source.");
    sourceMetaPill.textContent = "Invalid source";
    setProgress(0, 0);
    rebuildMatrixDom();
    setStatus(state.sourceError, "err");
  }

  async function selectPreset(presetId) {
    const preset = getPresetById(presetId) || CURATED_PRESETS[0];
    const seq = ++state.uploadSeq;
    try {
      if (seq !== state.uploadSeq) return { ok: false };
      applyParsedSource({
        rawText: preset.rawText,
        fileName: preset.fileName,
        title: preset.label,
        presetId: preset.id,
        formatHint: preset.formatHint,
        sentenceAlign: preset.sentenceAlign,
      });
      return { ok: true, presetId: preset.id, rows: state.rows.length };
    } catch (err) {
      if (seq !== state.uploadSeq) return { ok: false };
      handleSourceFailure(err);
      return { ok: false, error: state.sourceError };
    }
  }

  async function handleIncomingFile(file) {
    if (!file) return;
    const seq = ++state.uploadSeq;
    state.readingSource = true;
    syncControls();
    try {
      if (file.size > 2 * 1024 * 1024) {
        throw new Error(`"${file.name}" exceeds the 2 MB local text limit.`);
      }
      const lower = String(file.name || "").toLowerCase();
      if (
        /\.(png|jpe?g|webp|gif|avif|bmp|ico|pdf|zip|gz|tar|mp3|wav|ogg|mp4|webm|wasm|onnx|bin)$/i
          .test(lower)
      ) {
        throw new Error(
          `Unsupported binary file "${file.name}". Drop .json, .srt, .vtt, .csv, .txt, or .md.`,
        );
      }
      const text = await file.text();
      if (seq !== state.uploadSeq) return;
      state.readingSource = false;
      applyParsedSource({
        rawText: text,
        fileName: file.name || "",
        title: file.name || "Local file",
        presetId: null,
      });
    } catch (err) {
      if (seq !== state.uploadSeq) return;
      handleSourceFailure(err);
    } finally {
      if (seq === state.uploadSeq) {
        state.readingSource = false;
        syncControls();
      }
    }
  }

  // ── Core Inference Pipeline (Stage 1 EN→5 Romance → Stage 2 MiniLM Fidelity) ─

  async function scoreSingleRowFidelity(row, myScoreSeq, myDispose2, myRenderSeq) {
    if (
      !state.ready.stage2 ||
      !row ||
      myScoreSeq !== state.scoreSeq ||
      myDispose2 !== clients.stage2.disposeSeq ||
      myRenderSeq !== state.renderSeq
    ) {
      return 0;
    }
    const langs = activeLangs();
    const items = langs
      .map((code) => ({
        code,
        name: getLanguageMeta(code).name,
        translation: row.translations?.[code]?.translation || "",
      }))
      .filter((it) => it.translation.trim().length > 0);
    if (!items.length) return 0;

    const res = await clients.stage2.request("scoreFidelity", {
      sourceText: row.source,
      items,
    });
    if (
      myScoreSeq !== state.scoreSeq ||
      myDispose2 !== clients.stage2.disposeSeq ||
      myRenderSeq !== state.renderSeq
    ) {
      return 0;
    }

    for (const s of res.scores || []) {
      if (
        row.translations?.[s.code] &&
        row.translations[s.code].translation.trim() === s.translation.trim()
      ) {
        row.translations[s.code].cosine = Number.isFinite(s.cosine) ? s.cosine : null;
      }
    }
    syncRowCellValuesDom(row);
    return res.nanCount || 0;
  }

  function scheduleRowFidelityRescore(rowId) {
    if (!state.ready.stage2 || !state.sourceValid || state.readingSource) return;
    const prev = state.rowRescoreTimers.get(rowId);
    if (prev) clearTimeout(prev);
    const myScoreSeq = state.scoreSeq;
    const mySourceVer = state.sourceVersion;
    const myRenderSeq = state.renderSeq;
    const myDispose2 = clients.stage2.disposeSeq;
    const timer = setTimeout(async () => {
      state.rowRescoreTimers.delete(rowId);
      if (
        state.busy.pipeline ||
        state.readingSource ||
        !state.ready.stage2 ||
        !state.sourceValid ||
        myScoreSeq !== state.scoreSeq ||
        mySourceVer !== state.sourceVersion ||
        myRenderSeq !== state.renderSeq ||
        myDispose2 !== clients.stage2.disposeSeq
      ) {
        return;
      }
      const row = state.rows.find((r) => r.id === rowId);
      if (!row) return;
      try {
        await scoreSingleRowFidelity(row, myScoreSeq, myDispose2, myRenderSeq);
        if (
          myScoreSeq === state.scoreSeq &&
          myDispose2 === clients.stage2.disposeSeq &&
          myRenderSeq === state.renderSeq
        ) {
          updateMetricsAndChart();
        }
      } catch (err) {
        if (!isDisposedError(err) && myDispose2 === clients.stage2.disposeSeq) {
          setStatus(`MiniLM fidelity re-score failed: ${String(err?.message || err)}`, "err");
        }
      }
    }, 260);
    state.rowRescoreTimers.set(rowId, timer);
  }

  async function runStage2AuditOnly() {
    if (
      state.readingSource || !state.sourceValid || state.sourceError || !state.ready.stage2 ||
      !anyTranslationsPresent()
    ) return;
    clearPendingRescoreTimers();
    const myPipeToken = ++state.nextPipeToken;
    const myScoreSeq = ++state.scoreSeq;
    const myDispose2 = clients.stage2.disposeSeq;
    const mySourceVer = state.sourceVersion;
    const myRenderSeq = state.renderSeq;

    state.busy.pipeline = true;
    state.activeStageId = "stage2";
    state.activePipeToken = myPipeToken;
    syncControls();
    setStatus("Auditing cross-lingual meaning with Multilingual MiniLM-L12-v2…");

    const t0 = performance.now();
    let runNan = 0;
    try {
      for (let i = 0; i < state.rows.length; i++) {
        if (
          myPipeToken !== state.activePipeToken ||
          myScoreSeq !== state.scoreSeq ||
          myDispose2 !== clients.stage2.disposeSeq ||
          mySourceVer !== state.sourceVersion ||
          myRenderSeq !== state.renderSeq
        ) {
          return;
        }
        setProgress(i, state.rows.length);
        runNan += await scoreSingleRowFidelity(state.rows[i], myScoreSeq, myDispose2, myRenderSeq);
        await yieldToMain();
      }
      if (
        myPipeToken !== state.activePipeToken ||
        myScoreSeq !== state.scoreSeq ||
        myDispose2 !== clients.stage2.disposeSeq ||
        mySourceVer !== state.sourceVersion ||
        myRenderSeq !== state.renderSeq
      ) {
        return;
      }
      state.nanTotal = runNan;
      state.timings.stage2Ms = Math.max(1, Math.round(performance.now() - t0));
      setProgress(state.rows.length, state.rows.length);
      updateMetricsAndChart();
      updateBackTransDrawer();
      setStatus(
        `MiniLM fidelity audit complete (${state.rows.length} rows in ${state.timings.stage2Ms} ms, ${runNan} NaN).`,
        "ok",
      );
    } catch (err) {
      if (isDisposedError(err) || myDispose2 !== clients.stage2.disposeSeq) {
        setStatus(
          "Multilingual MiniLM-L12-v2 was released mid-audit. Stage 1 translations stay intact.",
        );
        return;
      }
      if (myPipeToken === state.activePipeToken) {
        setStatus(`MiniLM fidelity audit failed: ${String(err?.message || err)}`, "err");
      }
    } finally {
      if (state.activePipeToken === myPipeToken) {
        state.busy.pipeline = false;
        state.activeStageId = null;
        state.activePipeToken = 0;
        setProgress(0, 0);
        syncControls();
      }
    }
  }

  async function runLocalizationPipeline() {
    if (
      state.readingSource || !state.sourceValid || state.sourceError || !state.rows.length ||
      !state.ready.stage1
    ) return;
    const targets = activeLangs();
    if (!targets.length) return;

    clearPendingRescoreTimers();
    const myPipeToken = ++state.nextPipeToken;
    const myStage1RunSeq = ++state.stage1RunSeq;
    const myScoreSeq = ++state.scoreSeq;
    const myDispose1 = clients.stage1.disposeSeq;
    const myDispose2 = clients.stage2.disposeSeq;
    const mySourceVer = state.sourceVersion;
    const myRenderSeq = state.renderSeq;
    const numBeams = Number(beamSelect.value) || 1;

    let currentStage = "stage1";
    state.busy.pipeline = true;
    state.activeStageId = "stage1";
    state.activePipeToken = myPipeToken;
    state.timings.stage1Ms = null;
    state.timings.stage2Ms = null;
    state.nanTotal = 0;
    syncControls();

    const tStart1 = performance.now();
    let runNan = 0;
    try {
      for (let i = 0; i < state.rows.length; i++) {
        if (
          myPipeToken !== state.activePipeToken ||
          myStage1RunSeq !== state.stage1RunSeq ||
          myDispose1 !== clients.stage1.disposeSeq ||
          mySourceVer !== state.sourceVersion ||
          myRenderSeq !== state.renderSeq
        ) {
          return;
        }
        const row = state.rows[i];
        setStatus(
          `Stage 1: Translating ${row.key} (${i + 1}/${state.rows.length}) into ${
            targets.map((c) => c.toUpperCase()).join("/")
          }…`,
        );
        setProgress(i, state.rows.length);

        const res = await clients.stage1.request("translateFanout", {
          text: row.source,
          targetCodes: targets,
          numBeams,
          maxNewTokens: 256,
          sentenceAlign: state.sentenceAlign,
        });

        if (
          myPipeToken !== state.activePipeToken ||
          myStage1RunSeq !== state.stage1RunSeq ||
          myDispose1 !== clients.stage1.disposeSeq ||
          mySourceVer !== state.sourceVersion ||
          myRenderSeq !== state.renderSeq
        ) {
          return;
        }

        for (const r of res.results || []) {
          row.translations[r.code] = {
            code: r.code,
            translation: r.translation,
            ms: r.ms,
            edited: false,
            cosine: null,
          };
        }
        row.backTranslation = null;
        runNan += res.nanCount || 0;
        syncRowCellValuesDom(row);
        updateSimulator();
        updateMetricsAndChart();
        await yieldToMain();
      }

      if (
        myPipeToken !== state.activePipeToken ||
        myStage1RunSeq !== state.stage1RunSeq ||
        myDispose1 !== clients.stage1.disposeSeq ||
        mySourceVer !== state.sourceVersion ||
        myRenderSeq !== state.renderSeq
      ) {
        return;
      }
      state.timings.stage1Ms = Math.max(1, Math.round(performance.now() - tStart1));

      if (state.ready.stage2) {
        currentStage = "stage2";
        state.activeStageId = "stage2";
        const tStart2 = performance.now();
        for (let i = 0; i < state.rows.length; i++) {
          if (
            myPipeToken !== state.activePipeToken ||
            myScoreSeq !== state.scoreSeq ||
            myDispose2 !== clients.stage2.disposeSeq ||
            mySourceVer !== state.sourceVersion ||
            myRenderSeq !== state.renderSeq
          ) {
            return;
          }
          const row = state.rows[i];
          setStatus(
            `Stage 2: Scoring MiniLM semantic fidelity for ${row.key} (${
              i + 1
            }/${state.rows.length})…`,
          );
          setProgress(i, state.rows.length);
          runNan += await scoreSingleRowFidelity(row, myScoreSeq, myDispose2, myRenderSeq);
          if (myRenderSeq !== state.renderSeq) return;
          updateMetricsAndChart();
          await yieldToMain();
        }
        if (
          myPipeToken !== state.activePipeToken ||
          myScoreSeq !== state.scoreSeq ||
          myDispose2 !== clients.stage2.disposeSeq ||
          mySourceVer !== state.sourceVersion ||
          myRenderSeq !== state.renderSeq
        ) {
          return;
        }
        state.timings.stage2Ms = Math.max(1, Math.round(performance.now() - tStart2));
      }

      state.nanTotal = runNan;
      setProgress(state.rows.length, state.rows.length);
      updateMetricsAndChart();
      updateSimulator();
      updateBackTransDrawer();
      const s2Msg = state.timings.stage2Ms != null
        ? ` + Stage 2 MiniLM (${state.timings.stage2Ms} ms)`
        : "";
      setStatus(
        `Localized ${state.rows.length} items across ${targets.length} Romance locales (${state.timings.stage1Ms} ms${s2Msg}, ${runNan} NaN). Edit any cell inline to test live QA.`,
        "ok",
      );
    } catch (err) {
      const activeDisposed = currentStage === "stage1"
        ? myDispose1 !== clients.stage1.disposeSeq
        : myDispose2 !== clients.stage2.disposeSeq;
      if (isDisposedError(err) || activeDisposed) {
        const who = currentStage === "stage2" ? STAGE_LABELS.stage2 : STAGE_LABELS.stage1;
        setStatus(`${who} was released mid-run. Weights stay cached on your device.`);
        return;
      }
      if (myPipeToken === state.activePipeToken) {
        setStatus(`Localization pipeline failed: ${String(err?.message || err)}`, "err");
      }
    } finally {
      if (state.activePipeToken === myPipeToken) {
        state.busy.pipeline = false;
        state.activeStageId = null;
        state.activePipeToken = 0;
        setProgress(0, 0);
        syncControls();
      }
    }
  }

  // ── Lazy Stage 3 (FR → EN Neural Round-Trip Verifier) ───────────────────────

  async function runBackTranslation() {
    if (state.readingSource || !state.sourceValid || state.sourceError) return;
    const myBackSeq = ++state.backSeq;
    const mySourceVer = state.sourceVersion;
    const myRenderSeq = state.renderSeq;
    state.busy.backtrans = true;
    syncControls();

    try {
      if (!state.ready.stage3) {
        setStatus("Downloading lazy Stage 3 OPUS-MT FR→EN verifier (~107.47 MB)…");
        await loaders.stage3.triggerPrimaryAction();
        if (
          myBackSeq !== state.backSeq || mySourceVer !== state.sourceVersion ||
          myRenderSeq !== state.renderSeq
        ) {
          return;
        }
        if (!state.ready.stage3) return;
      }

      const row = selectedRow();
      if (!row || !row.translations?.fr?.translation) {
        setStatus(
          "Translate the selected row into French first before running FR→EN round-trip verification.",
        );
        return;
      }

      const myDispose3 = clients.stage3.disposeSeq;
      setStatus(`Stage 3: Back-translating ${row.key} (FR → EN) locally…`);

      const res = await clients.stage3.request("translate", {
        text: row.translations.fr.translation,
        numBeams: 2,
        maxNewTokens: 256,
        sentenceAlign: state.sentenceAlign,
      });
      if (
        myBackSeq !== state.backSeq ||
        myDispose3 !== clients.stage3.disposeSeq ||
        mySourceVer !== state.sourceVersion ||
        myRenderSeq !== state.renderSeq
      ) {
        return;
      }

      let cos = null;
      let totalNan = res.nanCount || 0;
      if (state.ready.stage2 && res.translation) {
        const myDispose2 = clients.stage2.disposeSeq;
        try {
          const fid = await clients.stage2.request("scoreFidelity", {
            sourceText: row.source,
            items: [{ code: "en_back", name: "Back-translated EN", translation: res.translation }],
          });
          if (
            myBackSeq === state.backSeq &&
            myDispose3 === clients.stage3.disposeSeq &&
            myDispose2 === clients.stage2.disposeSeq &&
            mySourceVer === state.sourceVersion &&
            myRenderSeq === state.renderSeq
          ) {
            cos = fid.scores?.[0]?.cosine ?? null;
            totalNan += fid.nanCount || 0;
          }
        } catch (fidErr) {
          if (!isDisposedError(fidErr) && myDispose2 === clients.stage2.disposeSeq) {
            setStatus(
              `FR → EN verified (${res.ms} ms), but MiniLM scoring failed: ${
                String(fidErr?.message || fidErr)
              }`,
              "err",
            );
          }
        }
      }

      if (
        myBackSeq !== state.backSeq ||
        myDispose3 !== clients.stage3.disposeSeq ||
        mySourceVer !== state.sourceVersion ||
        myRenderSeq !== state.renderSeq
      ) {
        return;
      }

      row.backTranslation = {
        translation: res.translation,
        ms: res.ms,
        cosine: cos,
        nanCount: totalNan,
      };
      state.timings.stage3Ms = res.ms;
      updateBackTransDrawer();
      updateMetricsAndChart();
      setStatus(
        `FR → EN round-trip verified for ${row.key} in ${res.ms} ms (${totalNan} NaN).`,
        "ok",
      );
    } catch (err) {
      if (isDisposedError(err) || myBackSeq !== state.backSeq) {
        setStatus("OPUS-MT FR→EN verifier was released from memory.");
        return;
      }
      setStatus(`FR → EN round-trip verification failed: ${String(err?.message || err)}`, "err");
    } finally {
      if (myBackSeq === state.backSeq) {
        state.busy.backtrans = false;
        syncControls();
      }
    }
  }

  // ── Loader Lifecycle Handlers (controller.subscribe + corePack) ────────────

  function onStageReady(stageId, info) {
    state.ready[stageId] = true;
    state.stageInfo[stageId] = info;
    syncControls();

    if (state.sourceError || state.readingSource) return; // Never overwrite persistent upload .status.err!

    if (state.packing) return;

    if (stageId === "stage1") {
      if (!state.autoRanCore && state.sourceValid && !state.busy.pipeline) {
        state.autoRanCore = true;
        setTimeout(() => {
          if (
            !state.packing && !state.busy.pipeline && !state.readingSource && state.ready.stage1 &&
            state.sourceValid && !state.sourceError
          ) {
            void runLocalizationPipeline();
          }
        }, 50);
      } else if (state.sourceValid && !state.busy.pipeline && !anyTranslationsPresent()) {
        void runLocalizationPipeline();
      }
    } else if (stageId === "stage2") {
      if (state.sourceValid && !state.busy.pipeline && anyTranslationsPresent()) {
        void runStage2AuditOnly();
      }
    } else if (stageId === "stage3") {
      updateBackTransDrawer();
      if (!state.busy.backtrans) {
        setStatus("Stage 3 (OPUS-MT FR→EN) ready for round-trip verification.", "ok");
      }
    }
  }

  function formatReleaseStatus(releasedId) {
    const remaining = Object.entries(STAGE_LABELS)
      .filter(([id]) => id !== releasedId && state.ready[id])
      .map(([, lbl]) => lbl);
    if (!remaining.length) {
      return "All loaded models released from memory. Weights stay cached on your device.";
    }
    return `${STAGE_LABELS[releasedId]} released from memory. ${
      remaining.join(" & ")
    } remain ready.`;
  }

  function onStageDispose(stageId) {
    state.ready[stageId] = false;
    state.stageInfo[stageId] = null;

    if (stageId === "stage1") {
      if (state.activeStageId === "stage1") {
        state.stage1RunSeq += 1;
        state.busy.pipeline = false;
        state.activeStageId = null;
        state.activePipeToken = 0;
        setProgress(0, 0);
      }
    } else if (stageId === "stage2") {
      clearPendingRescoreTimers();
      state.scoreSeq += 1;
      if (state.activeStageId === "stage2") {
        state.busy.pipeline = false;
        state.activeStageId = null;
        state.activePipeToken = 0;
        setProgress(0, 0);
      }
    } else if (stageId === "stage3") {
      state.backSeq += 1;
      state.busy.backtrans = false;
      updateBackTransDrawer();
    }
    if (!state.sourceError) {
      setStatus(formatReleaseStatus(stageId));
    }
    syncControls();
  }

  function onStageError(stageId, err) {
    state.ready[stageId] = false;
    if (state.activeStageId === stageId) {
      state.busy.pipeline = false;
      state.activeStageId = null;
      state.activePipeToken = 0;
      setProgress(0, 0);
    }
    if (stageId === "stage3") state.busy.backtrans = false;
    syncControls();
    setStatus(`${STAGE_LABELS[stageId] || stageId} failed: ${String(err?.message || err)}`, "err");
  }

  // Mount all 3 ungrouped loaders with explicit label: and literal modelId strings
  const stage1Loader = createModelLoader({
    mount: $("loader-stage1"),
    group: false,
    label: "OPUS-MT EN→Romance",
    model: {
      modelId: "Xenova/opus-mt-en-ROMANCE",
      runtime: "transformers.js",
      dtype: "q8",
      sizeMB: STAGE1_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => clients.stage1.load(onProgress),
    onReady: (info) => onStageReady("stage1", info),
    onError: (err) => onStageError("stage1", err),
    dispose: () => clients.stage1.dispose("OPUS-MT EN→Romance released from memory"),
    onDispose: () => onStageDispose("stage1"),
  });

  const stage2Loader = createModelLoader({
    mount: $("loader-stage2"),
    group: false,
    label: "Multilingual MiniLM-L12-v2",
    model: {
      modelId: "Xenova/paraphrase-multilingual-MiniLM-L12-v2",
      runtime: "transformers.js",
      dtype: "q8",
      sizeMB: STAGE2_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => clients.stage2.load(onProgress),
    onReady: (info) => onStageReady("stage2", info),
    onError: (err) => onStageError("stage2", err),
    dispose: () => clients.stage2.dispose("Multilingual MiniLM-L12-v2 released from memory"),
    onDispose: () => onStageDispose("stage2"),
  });

  const stage3Loader = createModelLoader({
    mount: $("loader-stage3"),
    group: false,
    label: "OPUS-MT FR→EN Verifier",
    model: {
      modelId: "Xenova/opus-mt-fr-en",
      runtime: "transformers.js",
      dtype: "q8",
      sizeMB: STAGE3_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => clients.stage3.load(onProgress),
    onReady: (info) => onStageReady("stage3", info),
    onError: (err) => onStageError("stage3", err),
    dispose: () => clients.stage3.dispose("OPUS-MT FR→EN released from memory"),
    onDispose: () => onStageDispose("stage3"),
  });

  loaders = { stage1: stage1Loader, stage2: stage2Loader, stage3: stage3Loader };

  // Subscribe cleanly via controller.subscribe((snap) => ...)
  for (const [id, ldr] of Object.entries(loaders)) {
    ldr.subscribe((snap) => {
      state.stageSnap[id] = snap;
      state.ready[id] = Boolean(snap?.isReady);
      syncControls();
    });
  }

  // Mount Core Pack bar in <div data-model-pack></div> for Stages 1 + 2 (leaving Stage 3 optional/lazy)
  const packMount = document.querySelector("[data-model-pack]");
  if (packMount && typeof createModelPack === "function") {
    corePack = createModelPack({
      mount: packMount,
      loaders: [stage1Loader, stage2Loader],
      title: "Polyglot Local Models (~231.1 MB)",
      description:
        "Downloads and initialises EN→5 Romance translation (113.1 MB) and multilingual meaning QA (118 MB) off the main thread.",
      tuckIndividual: true,
    });
    corePack.subscribe((packSnap) => {
      const wasPacking = state.packing;
      state.packing = packSnap.state === "busy";
      if (state.packing && !state.busy.pipeline) {
        const pct = Number.isFinite(packSnap?.progress?.percent) ? packSnap.progress.percent : null;
        if (pct != null) {
          setProgress(pct, 100);
          setStatus(`Downloading & initialising local translation models (${pct}%)…`);
        } else {
          studioProgress.hidden = false;
          studioProgress.removeAttribute("value");
        }
      } else if (!state.packing && !state.busy.pipeline) {
        setProgress(0, 0);
      }
      syncControls();
      if (wasPacking && !state.packing) {
        queueMicrotask(() => {
          if (
            !state.packing &&
            state.ready.stage1 &&
            state.sourceValid &&
            !state.sourceError &&
            !state.readingSource &&
            !state.busy.pipeline
          ) {
            void runLocalizationPipeline();
          }
        });
      }
    });
  }

  // ── UI Initialization & Event Bindings ─────────────────────────────────────

  presetRow.replaceChildren(
    ...CURATED_PRESETS.map((p) => {
      const btn = el(
        "button",
        {
          type: "button",
          class: "ps-preset-btn",
          "data-preset-id": p.id,
          "aria-pressed": String(p.id === state.presetId),
        },
        el(
          "span",
          { class: "ps-preset-head" },
          el("strong", { textContent: p.label }),
          el("span", { class: "ps-preset-badge", textContent: p.formatBadge }),
        ),
        el("span", { class: "ps-preset-sub", textContent: p.summary }),
      );
      btn.addEventListener("click", () => {
        void selectPreset(p.id);
      });
      return btn;
    }),
  );

  langChipsEl.replaceChildren(
    ...TARGET_LANGUAGES.map((l) => {
      const btn = el(
        "button",
        {
          type: "button",
          class: "ps-lang-chip",
          "data-lang": l.code,
          "aria-pressed": String(state.selectedLangs.has(l.code)),
        },
        el("span", { textContent: l.name }),
        el("span", { class: "ps-lang-code", textContent: l.code.toUpperCase() }),
      );
      btn.addEventListener("click", () => {
        // Guard against deselecting the last language BEFORE aborting active runs!
        if (state.selectedLangs.has(l.code)) {
          if (state.selectedLangs.size <= 1) {
            setStatus("Keep at least one Romance target language active.");
            return;
          }
          state.selectedLangs.delete(l.code);
        } else {
          state.selectedLangs.add(l.code);
        }
        clearPendingRescoreTimers();
        state.stage1RunSeq += 1;
        state.scoreSeq += 1;
        state.renderSeq += 1;
        state.activePipeToken = 0;
        state.busy.pipeline = false;
        state.activeStageId = null;
        setProgress(0, 0);
        rebuildMatrixDom();
        if (state.ready.stage1 && state.sourceValid && !state.sourceError && !state.readingSource) {
          void runLocalizationPipeline();
        }
      });
      return btn;
    }),
  );

  exportSrtLang.replaceChildren(
    ...TARGET_LANGUAGES.map((l) =>
      el("option", { value: l.code, textContent: `${l.code.toUpperCase()} (${l.name})` })
    ),
  );

  let dragDepth = 0;
  function clearDropHover() {
    dragDepth = 0;
    delete workspaceFrame.dataset.dropHover;
  }

  sourceFileInput.addEventListener("change", () => {
    clearDropHover();
    const file = sourceFileInput.files?.[0];
    sourceFileInput.value = "";
    if (file) void handleIncomingFile(file);
  });

  applySourceBtn.addEventListener("click", () => {
    if (state.readingSource) return;
    try {
      applyParsedSource({
        rawText: sourceEditor.value,
        fileName: "",
        title: "Custom Source",
        presetId: null,
      });
    } catch (err) {
      handleSourceFailure(err);
    }
  });

  async function waitForSettledController(ctrl, timeoutMs = 3000) {
    if (!ctrl?.getSnapshot || !ctrl?.subscribe) return;
    if (ctrl.getSnapshot()?.state !== "checking") return;
    await new Promise((resolve) => {
      let done = false;
      const finish = () => {
        if (done) return;
        done = true;
        clearTimeout(timer);
        unsub();
        resolve();
      };
      const timer = setTimeout(finish, timeoutMs);
      const unsub = ctrl.subscribe((snap) => {
        if (snap?.state !== "checking") finish();
      });
    });
  }

  async function triggerCorePackAndRun() {
    if (corePack?.triggerPrimaryAction) {
      await waitForSettledController(corePack);
      if (state.ready.stage1) {
        void runLocalizationPipeline();
        return;
      }
      const coreMb = Math.round(STAGE1_SIZE_MB + STAGE2_SIZE_MB);
      setStatus(`Starting local model download (~${coreMb} MB, cached for offline reuse)…`);
      studioProgress.hidden = false;
      studioProgress.removeAttribute("value");
      await corePack.triggerPrimaryAction();
      return;
    }
    await waitForSettledController(stage1Loader);
    await stage1Loader?.triggerPrimaryAction?.();
  }

  runBtn.addEventListener("click", async () => {
    if (state.ready.stage1) {
      void runLocalizationPipeline();
      return;
    }
    await triggerCorePackAndRun();
  });

  scoreBtn.addEventListener("click", async () => {
    if (state.ready.stage2 && anyTranslationsPresent()) {
      void runStage2AuditOnly();
      return;
    }
    if (state.ready.stage1 && anyTranslationsPresent()) {
      await waitForSettledController(stage2Loader);
      if (state.ready.stage2) {
        void runStage2AuditOnly();
        return;
      }
      setStatus(
        `Starting Multilingual MiniLM download (~${
          Math.round(STAGE2_SIZE_MB)
        } MB, cached for offline reuse)…`,
      );
      studioProgress.hidden = false;
      studioProgress.removeAttribute("value");
      await stage2Loader?.triggerPrimaryAction?.();
      return;
    }
    await triggerCorePackAndRun();
  });

  backTransBtn.addEventListener("click", async () => {
    const row = selectedRow();
    const hasFr = Boolean(row?.translations?.fr?.translation);
    if (!hasFr) {
      if (!state.selectedLangs.has("fr")) {
        state.selectedLangs.add("fr");
        rebuildMatrixDom();
      }
      if (!state.ready.stage1) {
        await triggerCorePackAndRun();
        return;
      }
      await runLocalizationPipeline();
      const updated = selectedRow();
      if (!updated?.translations?.fr?.translation) return;
    }
    await waitForSettledController(stage3Loader);
    void runBackTranslation();
  });

  srtPrevBtn.addEventListener("click", () => selectRowIndex(state.selectedRowIndex - 1));
  srtNextBtn.addEventListener("click", () => selectRowIndex(state.selectedRowIndex + 1));

  function buildExport(kind, lang = exportSrtLang.value || "fr") {
    if (state.readingSource || !state.sourceValid || state.sourceError || !state.rows.length) {
      return null;
    }
    const langs = activeLangs();
    if (kind === "json") {
      return {
        filename: "polyglot-i18n-bundle.json",
        mime: "application/json;charset=utf-8",
        content: formatI18nBundle(state.rows, langs),
      };
    }
    if (kind === "srt") {
      return {
        filename: `polyglot-subtitles-${lang}.srt`,
        mime: "application/x-subrip;charset=utf-8",
        content: formatLocalizedSrt(state.rows, lang),
      };
    }
    if (kind === "vtt") {
      return {
        filename: `polyglot-subtitles-${lang}.vtt`,
        mime: "text/vtt;charset=utf-8",
        content: formatLocalizedVtt(state.rows, lang),
      };
    }
    if (kind === "csv") {
      return {
        filename: "polyglot-localization-matrix.csv",
        mime: "text/csv;charset=utf-8",
        content: formatMatrixCsv(state.rows, langs),
      };
    }
    return {
      filename: "polyglot-qa-audit.md",
      mime: "text/markdown;charset=utf-8",
      content: formatQaAuditMarkdown({
        sourceTitle: state.sourceTitle,
        format: state.format,
        rows: state.rows,
        langCodes: langs,
        stageInfo: {
          stage1: state.stageInfo.stage1,
          stage2: state.stageInfo.stage2,
          stage3: { ready: state.ready.stage3, device: state.stageInfo.stage3?.device },
        },
      }),
    };
  }

  exportJsonBtn.addEventListener("click", () => {
    const exp = buildExport("json");
    if (exp) triggerBlobDownload(exp.filename, exp.content, exp.mime);
  });
  exportSrtBtn.addEventListener("click", () => {
    const exp = buildExport("srt", exportSrtLang.value || "fr");
    if (exp) triggerBlobDownload(exp.filename, exp.content, exp.mime);
  });
  exportVttBtn.addEventListener("click", () => {
    const exp = buildExport("vtt", exportSrtLang.value || "fr");
    if (exp) triggerBlobDownload(exp.filename, exp.content, exp.mime);
  });
  exportCsvBtn.addEventListener("click", () => {
    const exp = buildExport("csv");
    if (exp) triggerBlobDownload(exp.filename, exp.content, exp.mime);
  });
  exportMdBtn.addEventListener("click", () => {
    const exp = buildExport("md");
    if (exp) triggerBlobDownload(exp.filename, exp.content, exp.mime);
  });

  // Full-window drag-and-drop (capture-phase hover cleanup + bubble preventDefault WITHOUT stopPropagation)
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

  // Ctrl/Cmd+V paste on window (if (e.defaultPrevented) return; ignore when editing inside inputs/textareas without files)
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
        applyParsedSource({
          rawText: text,
          fileName: "",
          title: "Pasted Localization Copy",
          presetId: null,
        });
      } catch (err) {
        handleSourceFailure(err);
      }
    }
  });

  // Standalone PWA file_handlers launchQueue support
  if (typeof window !== "undefined" && window.launchQueue?.setConsumer) {
    window.launchQueue.setConsumer(async (launchParams) => {
      const handle = launchParams?.files?.[0];
      if (!handle || typeof handle.getFile !== "function") return;
      try {
        const file = await handle.getFile();
        await handleIncomingFile(file);
      } catch (err) {
        handleSourceFailure(err);
      }
    });
  }

  // Responsive canvas redraw + ResizeObserver + dark-mode sync
  let resizeRaf = 0;
  let chartObserver = null;
  const scheduleChartRedraw = () => {
    if (resizeRaf) return;
    const myRenderSeq = state.renderSeq;
    resizeRaf = requestAnimationFrame(() => {
      resizeRaf = 0;
      if (myRenderSeq !== state.renderSeq) return;
      const stats = state.sourceValid
        ? computeLocaleStats(state.rows, activeLangs(), state.format)
        : [];
      drawExpansionFidelityChart(chartCanvas, stats);
    });
  };
  window.addEventListener("resize", scheduleChartRedraw);
  if (typeof ResizeObserver === "function" && chartCanvas?.parentElement) {
    chartObserver = new ResizeObserver(scheduleChartRedraw);
    chartObserver.observe(chartCanvas.parentElement);
  }
  const darkMq = typeof matchMedia === "function"
    ? matchMedia("(prefers-color-scheme: dark)")
    : null;
  darkMq?.addEventListener?.("change", scheduleChartRedraw);

  // WebMCP registration + pagehide teardown
  const webMcp = registerPolyglotWebMcpTools({
    getSnapshot: () => ({
      title: state.sourceTitle,
      format: state.format,
      sourceValid: state.sourceValid,
      sourceError: state.sourceError,
      languages: activeLangs(),
      ready: { ...state.ready },
      rows: state.rows.map((r) => ({
        id: r.id,
        key: r.key,
        source: r.source,
        translations: r.translations,
        backTranslation: r.backTranslation,
      })),
    }),
    selectPreset: (id) => selectPreset(id),
    applyRawSource: (rawText, fileName) => {
      try {
        const cleanName = typeof fileName === "string" ? fileName.trim() : "";
        applyParsedSource({
          rawText,
          fileName: cleanName,
          title: cleanName || "WebMCP Source",
          presetId: null,
        });
        return { ok: true, format: state.format, rows: state.rows.length };
      } catch (err) {
        handleSourceFailure(err);
        return { ok: false, error: state.sourceError };
      }
    },
    buildExport: (kind, lang) => buildExport(kind, lang),
  });

  window.addEventListener("pagehide", () => {
    clearPendingRescoreTimers();
    if (resizeRaf) cancelAnimationFrame(resizeRaf);
    chartObserver?.disconnect();
    webMcp.cleanup();
    clients.stage1.dispose("Page unloading");
    clients.stage2.dispose("Page unloading");
    clients.stage3.dispose("Page unloading");
    revokePendingDownloads();
  });

  // Boot initial preset
  void selectPreset(CURATED_PRESETS[0].id);

  return {
    state,
    clients,
    loaders,
    corePack,
    selectPreset,
    handleIncomingFile,
    runLocalizationPipeline,
    runStage2AuditOnly,
    runBackTranslation,
    buildExport,
  };
}
