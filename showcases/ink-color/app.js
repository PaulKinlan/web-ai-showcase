// Colorize & Manga Ink Studio Controller (/showcases/ink-color/, standalone PWA: ink.webai.show)
// Chains 3 audited Tier 1 CPU WASM workers (~155 MB full pack) + dedicated off-thread compositor:
//   Stage 1: ../../models/ddcolor-image-colorization/worker.js (edgetools/ddcolor, 130 MB fp16, Apache-2.0)
//   Stage 2: ../../models/informative-drawings-lineart/worker.js (rocca/informative-drawings-line-art-onnx, 17 MB fp32, MIT)
//   Stage 3: ../../models/animegan-cartoonization/worker.js (vumichien/AnimeGANv2_Hayao, 8 MB fp32, Apache-2.0)
//   Stage 4: ./compositor-worker.js (real-time CIE-Lab grading + 45° screentone halftone + cel-ink composite)
//
// Zero DOM access at module top level so Node 22 unit tests can import WORKER_URLS,
// StageWorkerClient, isDisposedError, yieldToMain, and registerInkColorWebMcpTools cleanly.

import {
  ANIMEGAN_DTYPE,
  ANIMEGAN_RUNTIME,
  ANIMEGAN_SIZE_MB,
  buildLayeredPresetJson,
  clamp,
  DDCOLOR_DTYPE,
  DDCOLOR_RUNTIME,
  DDCOLOR_SIZE_MB,
  DEFAULT_PARAMS,
  FULL_PACK_SIZE_MB,
  getMangaFinish,
  getPlatePreset,
  getVintagePreset,
  LINEART_DTYPE,
  LINEART_RUNTIME,
  LINEART_SIZE_MB,
  MANGA_FINISHES,
  MANGA_PACK_SIZE_MB,
  MAX_UPLOAD_BYTES,
  PLATE_PRESETS,
  VINTAGE_PRESETS,
} from "./ink-color-core.mjs";

export const WORKER_URLS = Object.freeze({
  ddcolor: new URL("../../models/ddcolor-image-colorization/worker.js", import.meta.url),
  lineart: new URL("../../models/informative-drawings-lineart/worker.js", import.meta.url),
  animegan: new URL("../../models/animegan-cartoonization/worker.js", import.meta.url),
  compositor: new URL("./compositor-worker.js", import.meta.url),
});

function makeDisposedError(message) {
  const err = new Error(message || "Model released from memory");
  err.code = "DISPOSED";
  err.isDisposed = true;
  return err;
}

export function isDisposedError(err) {
  return Boolean(
    err &&
      (err.isDisposed === true ||
        err.code === "DISPOSED" ||
        err.isCancelled === true ||
        err.code === "CANCELLED" ||
        err.cancelledByEpoch === true),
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
    loadPayload = { type: "load" },
    resultTypes = ["result"],
    supportsDispose = false,
  }) {
    this.label = label;
    this.workerUrl = workerUrl;
    this._workerFactory = workerFactory;
    this._loadPayload = loadPayload;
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
      onFatal(new Error(e?.message || `${this.label} worker failed to start`));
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
          // Ignore closing errors.
        }
      }
      try {
        worker.terminate();
      } catch {
        // Ignore terminate errors.
      }
    }
    this._rejectAll(err);
  }

  _rejectAll(err) {
    for (const w of this._loadWaiters.splice(0)) w.reject(err);
    for (const q of this._queue.splice(0)) q.reject(err);
    const pending = [...this._pending.values()];
    this._pending.clear();
    this._inFlight = null;
    for (const p of pending) p.reject(err);
  }

  _onMessage(msg, worker) {
    if (!msg || typeof msg !== "object" || this.worker !== worker) return;

    if (msg.type === "progress") {
      if (typeof this.onProgress === "function") this.onProgress(msg.p || msg);
      return;
    }

    if (msg.type === "ready") {
      this.ready = true;
      this.readyInfo = msg;
      this._loading = false;
      for (const w of this._loadWaiters.splice(0)) w.resolve(msg);
      return;
    }

    if (msg.type === "disposed") return;

    if (msg.type === "error") {
      const err = new Error(msg.message || `${this.label} inference failed`);
      if (msg.id != null && this._pending.has(msg.id)) {
        const entry = this._pending.get(msg.id);
        this._pending.delete(msg.id);
        if (this._inFlight === entry) this._inFlight = null;
        entry.reject(err);
        this._drainQueue();
        return;
      }
      if (this._loading || this._loadWaiters.length > 0) {
        this._loading = false;
        for (const w of this._loadWaiters.splice(0)) w.reject(err);
        return;
      }
      if (this._inFlight) {
        const cur = this._inFlight;
        this._pending.delete(cur.id);
        this._inFlight = null;
        cur.reject(err);
        this._drainQueue();
      }
      return;
    }

    if (this._resultTypes.has(msg.type)) {
      let entry = null;
      if (msg.id != null && this._pending.has(msg.id)) {
        entry = this._pending.get(msg.id);
        this._pending.delete(msg.id);
      } else if (this._inFlight) {
        entry = this._inFlight;
        this._pending.delete(entry.id);
      }
      if (entry) {
        if (this._inFlight === entry) this._inFlight = null;
        entry.resolve(msg);
        this._drainQueue();
      }
    }
  }

  _drainQueue() {
    if (this._inFlight || this._queue.length === 0 || !this.worker) return;
    const next = this._queue.shift();
    if (next.disposeSeq !== this.disposeSeq) {
      next.reject(makeDisposedError(`${this.label} released from memory`));
      this._drainQueue();
      return;
    }
    this._inFlight = next;
    this._pending.set(next.id, next);
    try {
      this.worker.postMessage(next.message, next.transfer);
    } catch (err) {
      this._pending.delete(next.id);
      this._inFlight = null;
      next.reject(err);
      this._drainQueue();
    }
  }

  load(onProgress) {
    if (typeof onProgress === "function") this.onProgress = onProgress;
    if (this.ready && this.worker) return Promise.resolve(this.readyInfo);

    const worker = this._ensureWorker();
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (!this._loading) {
        this._loading = true;
        try {
          worker.postMessage(this._loadPayload);
        } catch (err) {
          this._loading = false;
          for (const w of this._loadWaiters.splice(0)) w.reject(err);
        }
      }
    });
  }

  request(payload, transfer = []) {
    const worker = this._ensureWorker();
    if (!worker) return Promise.reject(new Error(`${this.label} worker unavailable`));
    const id = ++this._id;
    const seq = this.disposeSeq;
    return new Promise((resolve, reject) => {
      this._queue.push({
        id,
        disposeSeq: seq,
        message: { ...payload, id },
        transfer,
        resolve,
        reject,
      });
      this._drainQueue();
    });
  }

  dispose(reason = `${this.label} released from memory`) {
    this.disposeSeq += 1;
    const worker = this.worker;
    this._teardown(worker, makeDisposedError(reason), { sendDispose: this._supportsDispose });
    return Promise.resolve();
  }

  terminate() {
    this.disposeSeq += 1;
    const worker = this.worker;
    this._teardown(worker, makeDisposedError(`${this.label} terminated`), { sendDispose: false });
  }
}

// ── WebMCP Tool Registration (2-arg registerTool + AbortController) ──────────

export function registerInkColorWebMcpTools(
  handlers,
  modelContext = globalThis.document?.modelContext || globalThis.navigator?.modelContext,
) {
  const registered = [];
  if (!modelContext || typeof modelContext.registerTool !== "function") {
    return { registered, cleanup: () => {} };
  }
  const ac = new AbortController();
  const defs = [
    {
      name: "inspect_ink_color_state",
      description:
        "Inspect active Colorize & Manga Ink Studio mode, starter plate, Lab grading sliders, manga halftone parameters, model readiness, and live diagnostics.",
      inputSchema: { type: "object", properties: {} },
      annotations: { readOnlyHint: true },
      execute: () => handlers.getSnapshot(),
    },
    {
      name: "set_ink_color_controls",
      description:
        "Update studio mode (vintage or manga), split wipe percent, DDColor Lab grading (saturation, warmth, bwBlend), or Manga Ink & Cel-Paint settings (mangaFinish, inkThreshold, halftoneDensity, halftoneScale, celBlend).",
      inputSchema: {
        type: "object",
        properties: {
          mode: { type: "string", enum: ["vintage", "manga"] },
          splitPct: { type: "number", minimum: 0, maximum: 100 },
          saturation: { type: "number", minimum: 0, maximum: 2 },
          warmth: { type: "number", minimum: -100, maximum: 100 },
          bwBlend: { type: "number", minimum: 0, maximum: 1 },
          mangaFinish: { type: "string", enum: MANGA_FINISHES.map((f) => f.id) },
          inkThreshold: { type: "number", minimum: 0.2, maximum: 0.9 },
          halftoneDensity: { type: "number", minimum: 0, maximum: 1 },
          halftoneScale: { type: "number", minimum: 4, maximum: 14 },
          celBlend: { type: "number", minimum: 0, maximum: 1 },
        },
      },
      execute: (args) => handlers.applyControls(args || {}),
    },
    {
      name: "export_ink_color_preset",
      description:
        "Return the OWASP-safe layered JSON preset (schema webai.ink-color-preset.v1) for the current darkroom and manga studio configuration.",
      inputSchema: { type: "object", properties: {} },
      annotations: { readOnlyHint: true },
      execute: () => handlers.exportPresetJson(),
    },
  ];

  for (const def of defs) {
    try {
      modelContext.registerTool(def, { signal: ac.signal });
      registered.push(def.name);
    } catch {
      // Ignore experimental registration errors.
    }
  }

  return {
    registered,
    cleanup() {
      try {
        ac.abort();
      } catch {
        // Ignore abort errors.
      }
    },
  };
}

// ── Image & Blob Helpers ─────────────────────────────────────────────────────

async function loadImageBitmapFromUrl(src, fallbackSrc = null) {
  const tryFetch = async (url) => {
    const res = await fetch(url);
    if (!res.ok) throw new Error(`HTTP ${res.status} for ${url}`);
    return await createImageBitmap(await res.blob());
  };
  try {
    return await tryFetch(src);
  } catch (err) {
    if (fallbackSrc) return await tryFetch(fallbackSrc);
    throw err;
  }
}

function triggerBlobDownload(blob, filename) {
  const doc = globalThis.document;
  const url = URL.createObjectURL(blob);
  const a = doc.createElement("a");
  a.href = url;
  a.download = filename;
  doc.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1500);
}

function canvasToBlob(canvas, type = "image/png", quality = undefined) {
  return new Promise((resolve, reject) => {
    canvas.toBlob(
      (blob) => {
        if (blob) resolve(blob);
        else reject(new Error(`Canvas export returned null for ${type}`));
      },
      type,
      quality,
    );
  });
}

function fitDimensions(iw, ih, maxSide = 768) {
  const scale = Math.min(maxSide / Math.max(iw, ih), 1);
  return {
    w: Math.max(32, Math.round(iw * scale)),
    h: Math.max(32, Math.round(ih * scale)),
  };
}

// ── Main Studio Controller ───────────────────────────────────────────────────

export function initInkColorStudio({
  createModelLoader,
  createModelPack,
  initStudioBar,
  hydrateShowCode,
} = {}) {
  const dom = globalThis.document;
  const $ = (id) => dom.getElementById(id);

  const shell = initStudioBar?.() || { isStandalone: false, destroy: () => {} };
  hydrateShowCode?.();

  // DOM References
  const workspaceFrame = $("workspaceFrame");
  const modeGroup = $("modeGroup");
  const platePresetRow = $("platePresetRow");
  const photoFileInput = $("photoFileInput");
  const processBtn = $("processBtn");

  const vintageViewGroup = $("vintageViewGroup");
  const mangaViewGroup = $("mangaViewGroup");
  const openExportToolbarBtn = $("openExportToolbarBtn");

  const stageMetaLeft = $("stageMetaLeft");
  const stageMetaRight = $("stageMetaRight");
  const canvasBox = $("canvasBox");
  const stageCanvas = $("stageCanvas");
  const canvasFallbackDesc = $("canvasFallbackDesc");
  const wipeLine = $("wipeLine");
  const cornerBefore = $("cornerBefore");
  const cornerAfter = $("cornerAfter");
  const splitWipeBar = $("splitWipeBar");
  const splitWipeInput = $("splitWipeInput");
  const splitWipeOut = $("splitWipeOut");

  const studioStatus = $("studioStatus");
  const runProgress = $("runProgress");
  const creditLine = $("creditLine");

  const exportMeta = $("exportMeta");
  const exportPngBtn = $("exportPngBtn");
  const exportWebpBtn = $("exportWebpBtn");
  const openExportDockBtn = $("openExportDockBtn");

  // Vintage inspector controls
  const vintageControlsCard = $("vintageControlsCard");
  const vintagePresetGrid = $("vintagePresetGrid");
  const satInput = $("satInput");
  const satOut = $("satOut");
  const warmthInput = $("warmthInput");
  const warmthOut = $("warmthOut");
  const bwBlendInput = $("bwBlendInput");
  const bwBlendOut = $("bwBlendOut");
  const resetVintageBtn = $("resetVintageBtn");
  const vintageChromaReadout = $("vintageChromaReadout");

  // Manga inspector controls
  const mangaControlsCard = $("mangaControlsCard");
  const mangaFinishGroup = $("mangaFinishGroup");
  const inkThreshInput = $("inkThreshInput");
  const inkThreshOut = $("inkThreshOut");
  const halftoneDensityInput = $("halftoneDensityInput");
  const halftoneDensityOut = $("halftoneDensityOut");
  const halftoneScaleInput = $("halftoneScaleInput");
  const halftoneScaleOut = $("halftoneScaleOut");
  const celBlendInput = $("celBlendInput");
  const celBlendOut = $("celBlendOut");
  const resetMangaBtn = $("resetMangaBtn");
  const quickColoringSheetBtn = $("quickColoringSheetBtn");
  const mangaInkReadout = $("mangaInkReadout");

  // Layer summary badges
  const layerDDColorBadge = $("layerDDColorBadge");
  const layerLineartBadge = $("layerLineartBadge");
  const layerAnimeganBadge = $("layerAnimeganBadge");

  // Diagnostics cells
  const diagDDColor = $("diagDDColor");
  const diagLineart = $("diagLineart");
  const diagAnimegan = $("diagAnimegan");
  const diagComposite = $("diagComposite");
  const diagIntegrity = $("diagIntegrity");

  // Declarative Export Dialog
  const exportDialog = $("exportDialog");
  const exportDialogSub = $("exportDialogSub");
  const exportPreviewCanvas = $("exportPreviewCanvas");
  const exportPresetCode = $("exportPresetCode");
  const dialogPngBtn = $("dialogPngBtn");
  const dialogWebpBtn = $("dialogWebpBtn");
  const dialogJsonBtn = $("dialogJsonBtn");
  const dialogCopyJsonBtn = $("dialogCopyJsonBtn");
  const exportDialogCloseBtn = $("exportDialogCloseBtn");
  const exportDialogDoneBtn = $("exportDialogDoneBtn");

  // Worker clients
  const ddcolorClient = new StageWorkerClient({
    label: "DDColor",
    workerUrl: WORKER_URLS.ddcolor,
    loadPayload: { type: "load" },
    resultTypes: ["result"],
    supportsDispose: false,
  });
  const lineartClient = new StageWorkerClient({
    label: "Informative Drawings",
    workerUrl: WORKER_URLS.lineart,
    loadPayload: { type: "load" },
    resultTypes: ["result"],
    supportsDispose: false,
  });
  const animeganClient = new StageWorkerClient({
    label: "AnimeGANv2 Hayao",
    workerUrl: WORKER_URLS.animegan,
    loadPayload: { type: "load", style: "hayao" },
    resultTypes: ["result"],
    supportsDispose: false,
  });
  const compositorClient = new StageWorkerClient({
    label: "Compositor",
    workerUrl: WORKER_URLS.compositor,
    resultTypes: ["sourceReady", "ddReady", "mangaReady", "result"],
    supportsDispose: true,
  });

  let ddcolorLoader = null;
  let lineartLoader = null;
  let animeganLoader = null;
  let studioPack = null;

  // Application state
  const state = {
    mode: DEFAULT_PARAMS.mode, // "vintage" | "manga"
    vintageView: DEFAULT_PARAMS.vintageView,
    mangaView: DEFAULT_PARAMS.mangaView,
    splitPct: DEFAULT_PARAMS.splitPct,

    vintagePresetId: "natural",
    saturation: DEFAULT_PARAMS.saturation,
    warmth: DEFAULT_PARAMS.warmth,
    bwBlend: DEFAULT_PARAMS.bwBlend,

    mangaFinish: DEFAULT_PARAMS.mangaFinish,
    inkThreshold: DEFAULT_PARAMS.inkThreshold,
    halftoneDensity: DEFAULT_PARAMS.halftoneDensity,
    halftoneScale: DEFAULT_PARAMS.halftoneScale,
    celBlend: DEFAULT_PARAMS.celBlend,

    plateId: PLATE_PRESETS[0].id,
    plateLabel: PLATE_PRESETS[0].label,
    plateAttribution: PLATE_PRESETS[0].attribution,
    sourceBmp: null,
    sourceGrayBmp: null,
    sourceW: 0,
    sourceH: 0,

    // Cached live AI outputs for active plate
    ddGrayBmp: null,
    ddChromaBmp: null,
    ddGradedBmp: null,
    hasVintageResult: false,

    lineOnlyBmp: null,
    celOnlyBmp: null,
    mangaCompositeBmp: null,
    hasMangaResult: false,

    busy: false,
    plateEpoch: 0,
    compositeEpoch: 0,

    ready: {
      ddcolor: false,
      lineart: false,
      animegan: false,
    },

    diagnostics: {
      ddcolorMs: null,
      lineartMs: null,
      animeganMs: null,
      compositeMs: null,
      aStd: null,
      bStd: null,
      meanChroma: null,
      inkCoverage: null,
      halftoneCoverage: null,
      styleDelta: null,
      nanCount: 0,
    },
  };

  let rafPaint = 0;
  let compositeDebounce = 0;

  function setStatus(text, tone = "neutral") {
    studioStatus.textContent = text;
    studioStatus.classList.remove("is-good", "is-bad");
    if (tone === "good") studioStatus.classList.add("is-good");
    else if (tone === "bad") studioStatus.classList.add("is-bad");
  }

  function setProgress(pct, visible = true) {
    runProgress.hidden = !visible;
    if (visible) runProgress.value = clamp(pct, 0, 100);
  }

  function closeBitmapSafely(bmp) {
    try {
      bmp?.close?.();
    } catch {
      // Ignore already-closed ImageBitmap.
    }
  }

  function clearPlateResults() {
    closeBitmapSafely(state.ddGrayBmp);
    closeBitmapSafely(state.ddChromaBmp);
    closeBitmapSafely(state.ddGradedBmp);
    closeBitmapSafely(state.lineOnlyBmp);
    closeBitmapSafely(state.celOnlyBmp);
    closeBitmapSafely(state.mangaCompositeBmp);
    state.ddGrayBmp = null;
    state.ddChromaBmp = null;
    state.ddGradedBmp = null;
    state.hasVintageResult = false;
    state.lineOnlyBmp = null;
    state.celOnlyBmp = null;
    state.mangaCompositeBmp = null;
    state.hasMangaResult = false;
    state.diagnostics.meanChroma = null;
    state.diagnostics.inkCoverage = null;
    state.diagnostics.halftoneCoverage = null;
  }

  function hasActiveOutput() {
    return state.mode === "vintage" ? state.hasVintageResult : state.hasMangaResult;
  }

  function isSplitViewActive() {
    if (state.mode === "vintage") {
      return state.hasVintageResult && state.vintageView === "split";
    }
    return state.hasMangaResult && state.mangaView === "split";
  }

  function formatWarmth(w) {
    if (w === 0) return "Neutral";
    return w > 0 ? `+${w} Warm` : `${w} Cool`;
  }

  function updateDiagnosticsUi() {
    diagDDColor.textContent = state.diagnostics.ddcolorMs != null
      ? `${state.diagnostics.ddcolorMs} ms`
      : state.ready.ddcolor
        ? "Ready"
        : "Not loaded";
    diagLineart.textContent = state.diagnostics.lineartMs != null
      ? `${state.diagnostics.lineartMs} ms`
      : state.ready.lineart
        ? "Ready"
        : "Not loaded";
    diagAnimegan.textContent = state.diagnostics.animeganMs != null
      ? `${state.diagnostics.animeganMs} ms`
      : state.ready.animegan
        ? "Ready"
        : "Not loaded";
    diagComposite.textContent = state.diagnostics.compositeMs != null
      ? `${state.diagnostics.compositeMs} ms off-thread`
      : "Standby";
    diagIntegrity.textContent = `${state.diagnostics.nanCount} NaN · WASM`;

    layerDDColorBadge.textContent = state.hasVintageResult
      ? `Active · ${state.diagnostics.ddcolorMs ?? 0} ms`
      : state.ready.ddcolor
        ? "Ready in RAM"
        : `${DDCOLOR_SIZE_MB} MB`;
    layerDDColorBadge.classList.toggle("is-ready", state.ready.ddcolor || state.hasVintageResult);

    layerLineartBadge.textContent = state.hasMangaResult
      ? `Active · ${state.diagnostics.lineartMs ?? 0} ms`
      : state.ready.lineart
        ? "Ready in RAM"
        : `${LINEART_SIZE_MB} MB`;
    layerLineartBadge.classList.toggle("is-ready", state.ready.lineart || state.hasMangaResult);

    layerAnimeganBadge.textContent = state.hasMangaResult
      ? `Active · ${state.diagnostics.animeganMs ?? 0} ms`
      : state.ready.animegan
        ? "Ready in RAM"
        : `${ANIMEGAN_SIZE_MB} MB`;
    layerAnimeganBadge.classList.toggle("is-ready", state.ready.animegan || state.hasMangaResult);

    // Vintage chroma readout (safe DOM updates)
    vintageChromaReadout.textContent = "";
    const vSpan1 = dom.createElement("span");
    vSpan1.textContent = "Chroma σ: ";
    const vStrong1 = dom.createElement("strong");
    vStrong1.textContent = state.diagnostics.aStd != null
      ? `a ${state.diagnostics.aStd.toFixed(1)} · b ${state.diagnostics.bStd.toFixed(1)}`
      : "awaiting DDColor";
    vSpan1.append(vStrong1);

    const vSpan2 = dom.createElement("span");
    vSpan2.textContent = "Luminance: ";
    const vStrong2 = dom.createElement("strong");
    vStrong2.textContent = state.diagnostics.meanChroma != null
      ? `100% original L · C̄ ${state.diagnostics.meanChroma}`
      : "100% original L";
    vSpan2.append(vStrong2);
    vintageChromaReadout.append(vSpan1, vSpan2);

    // Manga ink & halftone readout
    mangaInkReadout.textContent = "";
    const mSpan1 = dom.createElement("span");
    mSpan1.textContent = "Ink lines: ";
    const mStrong1 = dom.createElement("strong");
    mStrong1.textContent = state.diagnostics.inkCoverage != null
      ? `${(state.diagnostics.inkCoverage * 100).toFixed(1)}%`
      : "awaiting Ink";
    mSpan1.append(mStrong1);

    const mSpan2 = dom.createElement("span");
    mSpan2.textContent = "Screentone: ";
    const mStrong2 = dom.createElement("strong");
    mStrong2.textContent = state.diagnostics.halftoneCoverage != null
      ? `${(state.diagnostics.halftoneCoverage * 100).toFixed(1)}%`
      : "0.0%";
    mSpan2.append(mStrong2);

    const mSpan3 = dom.createElement("span");
    mSpan3.textContent = "Cel Δ: ";
    const mStrong3 = dom.createElement("strong");
    mStrong3.textContent = state.diagnostics.styleDelta != null
      ? state.diagnostics.styleDelta.toFixed(3)
      : "—";
    mSpan3.append(mStrong3);
    mangaInkReadout.append(mSpan1, mSpan2, mSpan3);
  }

  function syncControls() {
    for (const btn of modeGroup.querySelectorAll("[data-mode]")) {
      btn.setAttribute("aria-pressed", btn.dataset.mode === state.mode ? "true" : "false");
    }

    vintageViewGroup.hidden = state.mode !== "vintage";
    mangaViewGroup.hidden = state.mode !== "manga";
    vintageControlsCard.hidden = state.mode !== "vintage";
    mangaControlsCard.hidden = state.mode !== "manga";

    for (const btn of vintageViewGroup.querySelectorAll("[data-view]")) {
      btn.setAttribute("aria-pressed", btn.dataset.view === state.vintageView ? "true" : "false");
      btn.disabled = !state.hasVintageResult && btn.dataset.view !== "bw";
    }
    for (const btn of mangaViewGroup.querySelectorAll("[data-view]")) {
      btn.setAttribute("aria-pressed", btn.dataset.view === state.mangaView ? "true" : "false");
      btn.disabled = !state.hasMangaResult;
    }

    for (const btn of vintagePresetGrid.querySelectorAll("[data-vpreset]")) {
      btn.setAttribute("aria-pressed", btn.dataset.vpreset === state.vintagePresetId ? "true" : "false");
    }
    for (const btn of mangaFinishGroup.querySelectorAll("[data-finish]")) {
      btn.setAttribute("aria-pressed", btn.dataset.finish === state.mangaFinish ? "true" : "false");
    }
    for (const btn of platePresetRow.querySelectorAll("[data-plate]")) {
      btn.setAttribute("aria-pressed", btn.dataset.plate === state.plateId ? "true" : "false");
    }

    satInput.value = String(Math.round(state.saturation * 100));
    satOut.textContent = `${Math.round(state.saturation * 100)}%`;
    warmthInput.value = String(Math.round(state.warmth));
    warmthOut.textContent = formatWarmth(Math.round(state.warmth));
    bwBlendInput.value = String(Math.round(state.bwBlend * 100));
    bwBlendOut.textContent = `${Math.round(state.bwBlend * 100)}%`;

    inkThreshInput.value = String(Math.round(state.inkThreshold * 100));
    inkThreshOut.textContent = state.inkThreshold.toFixed(2);
    halftoneDensityInput.value = String(Math.round(state.halftoneDensity * 100));
    halftoneDensityOut.textContent = `${Math.round(state.halftoneDensity * 100)}%`;
    halftoneScaleInput.value = String(Math.round(state.halftoneScale));
    halftoneScaleOut.textContent = `${Math.round(state.halftoneScale)} px`;
    celBlendInput.value = String(Math.round(state.celBlend * 100));
    celBlendOut.textContent = `${Math.round(state.celBlend * 100)}%`;

    // Coloring-book sheet locks screentone & cel sliders to crisp clean lines
    const isColoringSheet = state.mangaFinish === "coloring-sheet";
    halftoneDensityInput.disabled = isColoringSheet;
    halftoneScaleInput.disabled = isColoringSheet;
    celBlendInput.disabled = isColoringSheet;

    splitWipeInput.value = String(Math.round(state.splitPct));
    splitWipeOut.textContent = `${Math.round(state.splitPct)}%`;

    const splitActive = isSplitViewActive();
    wipeLine.hidden = !splitActive;
    cornerBefore.hidden = !splitActive;
    cornerAfter.hidden = !splitActive;
    splitWipeBar.hidden = !splitActive;
    stageCanvas.dataset.splitActive = splitActive ? "true" : "false";
    if (splitActive) {
      wipeLine.style.insetInlineStart = `${state.splitPct}%`;
      if (state.mode === "vintage") {
        cornerBefore.textContent = "Original B&W";
        cornerAfter.textContent = "AI Colorized";
      } else {
        cornerBefore.textContent = "Source Photo";
        cornerAfter.textContent = getMangaFinish(state.mangaFinish).label;
      }
    }

    // Honest primary CTA label
    processBtn.disabled = state.busy || !state.sourceBmp;
    if (state.busy) {
      processBtn.textContent = state.mode === "vintage" ? "Colorizing…" : "Inking & Cel-Painting…";
    } else if (state.mode === "vintage") {
      processBtn.textContent = state.ready.ddcolor
        ? "Colorize Vintage Plate"
        : `Download & Colorize (~${DDCOLOR_SIZE_MB} MB)`;
    } else {
      const mangaReady = state.ready.lineart && state.ready.animegan;
      processBtn.textContent = mangaReady
        ? "Ink & Cel-Paint Plate"
        : `Download & Ink Manga (~${MANGA_PACK_SIZE_MB} MB)`;
    }

    // Export buttons remain honestly disabled until live inference output exists
    const canExport = hasActiveOutput() && !state.busy;
    exportPngBtn.disabled = !canExport;
    exportWebpBtn.disabled = !canExport;
    openExportDockBtn.disabled = !canExport;
    openExportToolbarBtn.disabled = !canExport;

    const activeModeName = state.mode === "vintage"
      ? "Vintage Colorize"
      : getMangaFinish(state.mangaFinish).label;
    exportMeta.textContent = canExport
      ? `${state.sourceW}×${state.sourceH} · ${activeModeName} ready`
      : `Run ${state.mode === "vintage" ? "DDColor" : "Manga Ink + Hayao"} to enable exports`;

    creditLine.textContent = state.plateAttribution;
    updateDiagnosticsUi();
  }

  function resolveStageBitmaps() {
    if (state.mode === "vintage") {
      const before = state.ddGrayBmp || state.sourceGrayBmp || state.sourceBmp;
      if (!state.hasVintageResult) {
        return { before, after: null, label: "Desaturated Vintage B&W Plate (awaiting DDColor)" };
      }
      if (state.vintageView === "bw") {
        return { before, after: null, label: "Original L-Channel B&W Plate" };
      }
      if (state.vintageView === "chroma" && state.ddChromaBmp) {
        return { before: state.ddChromaBmp, after: null, label: "Predicted CIE-Lab Chroma Field (a/b)" };
      }
      if (state.vintageView === "color") {
        return { before: state.ddGradedBmp || before, after: null, label: "DDColor AI Colorized" };
      }
      return {
        before,
        after: state.ddGradedBmp || before,
        label: `Split Wipe (${Math.round(state.splitPct)}% B&W | AI Colorized)`,
      };
    }

    // Manga Ink & Cel-Paint mode
    const src = state.sourceBmp;
    if (!state.hasMangaResult) {
      return { before: src, after: null, label: "Source Plate (awaiting Informative Drawings + AnimeGAN)" };
    }
    if (state.mangaView === "line-only" && state.lineOnlyBmp) {
      return { before: state.lineOnlyBmp, after: null, label: "Informative Drawings Raw Ink Map" };
    }
    if (state.mangaView === "cel-only" && state.celOnlyBmp) {
      return { before: state.celOnlyBmp, after: null, label: "AnimeGANv2 Hayao Cel Fill" };
    }
    if (state.mangaView === "split") {
      return {
        before: src,
        after: state.mangaCompositeBmp || src,
        label: `Split Wipe (${Math.round(state.splitPct)}% Photo | ${getMangaFinish(state.mangaFinish).label})`,
      };
    }
    return {
      before: state.mangaCompositeBmp || src,
      after: null,
      label: getMangaFinish(state.mangaFinish).label,
    };
  }

  function paintStageNow() {
    rafPaint = 0;
    const { before, after, label } = resolveStageBitmaps();
    if (!before) return;

    const w = after ? after.width : before.width;
    const h = after ? after.height : before.height;
    if (stageCanvas.width !== w || stageCanvas.height !== h) {
      stageCanvas.width = w;
      stageCanvas.height = h;
    }
    canvasBox.style.setProperty("--stage-ar", (w / Math.max(1, h)).toFixed(4));

    const ctx = stageCanvas.getContext("2d");
    ctx.clearRect(0, 0, w, h);

    if (after && isSplitViewActive()) {
      const splitX = Math.round((w * clamp(state.splitPct, 0, 100)) / 100);
      ctx.drawImage(after, 0, 0, w, h);
      if (splitX > 0) {
        ctx.save();
        ctx.beginPath();
        ctx.rect(0, 0, splitX, h);
        ctx.clip();
        ctx.drawImage(before, 0, 0, w, h);
        ctx.restore();
      }
    } else {
      ctx.drawImage(before, 0, 0, w, h);
    }

    stageMetaLeft.textContent = `${state.plateLabel} · ${w}×${h}`;
    stageMetaRight.textContent = label;
    canvasFallbackDesc.textContent = `${state.plateLabel} (${w}×${h}) in ${label}.`;
  }

  function schedulePaint() {
    if (rafPaint) return;
    rafPaint = globalThis.requestAnimationFrame(paintStageNow);
  }

  async function regradeVintageNow() {
    if (!state.hasVintageResult) return;
    const epoch = ++state.compositeEpoch;
    try {
      const res = await compositorClient.request({
        type: "gradeVintage",
        opts: {
          saturation: state.saturation,
          warmth: state.warmth,
          bwBlend: state.bwBlend,
        },
      });
      if (epoch !== state.compositeEpoch) {
        closeBitmapSafely(res.resultBmp);
        return;
      }
      closeBitmapSafely(state.ddGradedBmp);
      state.ddGradedBmp = res.resultBmp;
      state.diagnostics.compositeMs = res.ms;
      state.diagnostics.meanChroma = res.meanChroma;
      state.diagnostics.nanCount = Math.max(state.diagnostics.nanCount, res.nanCount || 0);
      schedulePaint();
      syncControls();
    } catch (err) {
      if (!isDisposedError(err)) {
        setStatus(`Vintage Lab grading failed: ${String(err?.message || err)}`, "bad");
      }
    }
  }

  async function recompositeMangaNow() {
    if (!state.hasMangaResult) return;
    const epoch = ++state.compositeEpoch;
    try {
      const res = await compositorClient.request({
        type: "renderManga",
        opts: {
          finish: state.mangaFinish,
          inkThreshold: state.inkThreshold,
          halftoneDensity: state.halftoneDensity,
          halftoneScale: state.halftoneScale,
          celBlend: state.celBlend,
        },
      });
      if (epoch !== state.compositeEpoch) {
        closeBitmapSafely(res.resultBmp);
        return;
      }
      closeBitmapSafely(state.mangaCompositeBmp);
      state.mangaCompositeBmp = res.resultBmp;
      state.diagnostics.compositeMs = res.ms;
      state.diagnostics.inkCoverage = res.inkCoverage;
      state.diagnostics.halftoneCoverage = res.halftoneCoverage;
      state.diagnostics.nanCount = Math.max(state.diagnostics.nanCount, res.nanCount || 0);
      schedulePaint();
      syncControls();
    } catch (err) {
      if (!isDisposedError(err)) {
        setStatus(`Manga ink composite failed: ${String(err?.message || err)}`, "bad");
      }
    }
  }

  function scheduleRecomposite() {
    if (compositeDebounce) clearTimeout(compositeDebounce);
    compositeDebounce = setTimeout(() => {
      compositeDebounce = 0;
      if (state.mode === "vintage") void regradeVintageNow();
      else void recompositeMangaNow();
    }, 24);
  }

  // ── Source Plate Loading ───────────────────────────────────────────────────

  async function setActiveSourceBitmap(bitmap, { id, label, attribution }) {
    const epoch = ++state.plateEpoch;
    clearPlateResults();
    closeBitmapSafely(state.sourceBmp);
    closeBitmapSafely(state.sourceGrayBmp);

    const { w, h } = fitDimensions(bitmap.width, bitmap.height, 768);
    state.sourceBmp = bitmap;
    state.sourceW = w;
    state.sourceH = h;
    state.plateId = id;
    state.plateLabel = label;
    state.plateAttribution = attribution;

    const cloneForWorker = await createImageBitmap(bitmap);
    try {
      const res = await compositorClient.request(
        { type: "setSource", bitmap: cloneForWorker, w, h },
        [cloneForWorker],
      );
      if (epoch !== state.plateEpoch) {
        closeBitmapSafely(res.grayBmp);
        return;
      }
      state.sourceGrayBmp = res.grayBmp;
      schedulePaint();
      syncControls();
    } catch (err) {
      if (!isDisposedError(err)) {
        setStatus(`Could not prepare grayscale vintage plate: ${String(err?.message || err)}`, "bad");
      }
    }
  }

  async function loadStarterPlate(preset) {
    setStatus(`Loading starter plate "${preset.label}"…`);
    try {
      const bmp = await loadImageBitmapFromUrl(preset.src, preset.fallbackSrc);
      await setActiveSourceBitmap(bmp, {
        id: preset.id,
        label: preset.label,
        attribution: `Starter plate: ${preset.attribution}`,
      });
      setStatus(
        state.mode === "vintage"
          ? `Vintage grayscale plate ready (${state.sourceW}×${state.sourceH}). Click ${processBtn.textContent} to restore Lab color locally.`
          : `Source plate ready (${state.sourceW}×${state.sourceH}). Click ${processBtn.textContent} to extract ink lines & Hayao cel paint locally.`,
      );
    } catch (err) {
      setStatus(`Unable to load starter plate: ${String(err?.message || err)}`, "bad");
    }
  }

  async function loadUploadedFile(file) {
    if (!file) return;
    if (!file.type.startsWith("image/")) {
      setStatus("Please choose an image file (PNG, JPEG, WebP, or AVIF).", "bad");
      return;
    }
    if (file.size > MAX_UPLOAD_BYTES) {
      setStatus(`Image exceeds ${Math.round(MAX_UPLOAD_BYTES / (1024 * 1024))} MB limit.`, "bad");
      return;
    }
    try {
      const bmp = await createImageBitmap(file);
      await setActiveSourceBitmap(bmp, {
        id: "upload",
        label: file.name.replace(/\.[^.]+$/, "").slice(0, 32) || "Local Photo",
        attribution: `Local file: ${file.name} (${bmp.width}×${bmp.height}) — processed 100% on-device, zero uploads.`,
      });
      setStatus(`Loaded "${file.name}" (${state.sourceW}×${state.sourceH}) locally. Ready to process.`, "good");
    } catch (err) {
      setStatus(`Could not decode image: ${String(err?.message || err)}`, "bad");
    }
  }

  // ── Live AI Pipeline Execution ─────────────────────────────────────────────

  async function ensureLoaderReady(loader, label, isReadyFlag) {
    if (isReadyFlag()) return;
    if (!loader) throw new Error(`${label} loader unavailable`);
    setStatus(`Downloading & initializing ${label} locally in CPU WASM…`);
    await loader.triggerPrimaryAction();
    if (!isReadyFlag()) {
      throw new Error(`${label} did not reach ready state`);
    }
  }

  async function runVintageColorize() {
    if (!state.sourceBmp || state.busy) return;
    const epoch = state.plateEpoch;
    state.busy = true;
    syncControls();
    setProgress(5, true);

    try {
      await ensureLoaderReady(ddcolorLoader, "DDColor (~130 MB)", () => state.ready.ddcolor);
      if (epoch !== state.plateEpoch) return;

      setStatus("Running DDColor ConvNeXt Lab-space colorization off-thread (512×512 chroma)…");
      setProgress(55, true);

      const inputBmp = await createImageBitmap(state.sourceBmp);
      const res = await ddcolorClient.request(
        { type: "run", bitmap: inputBmp, opts: { saturation: 1.0, maxSide: 768 } },
        [inputBmp],
      );
      if (epoch !== state.plateEpoch) {
        closeBitmapSafely(res.colorBmp);
        closeBitmapSafely(res.grayBmp);
        closeBitmapSafely(res.chromaBmp);
        return;
      }

      state.diagnostics.ddcolorMs = res.ms;
      state.diagnostics.aStd = res.aStd;
      state.diagnostics.bStd = res.bStd;

      // Keep UI copy of gray + chroma bitmaps, transfer gray + color into compositor for real-time grading
      closeBitmapSafely(state.ddGrayBmp);
      closeBitmapSafely(state.ddChromaBmp);
      state.ddGrayBmp = await createImageBitmap(res.grayBmp);
      state.ddChromaBmp = res.chromaBmp;

      await compositorClient.request(
        { type: "setDDColor", grayBmp: res.grayBmp, colorBmp: res.colorBmp },
        [res.grayBmp, res.colorBmp],
      );

      state.hasVintageResult = true;
      state.vintageView = "split";
      setProgress(88, true);
      await regradeVintageNow();

      setProgress(100, false);
      setStatus(
        `DDColor finished in ${res.ms} ms (chroma σ a=${res.aStd.toFixed(1)}, b=${res.bStd.toFixed(1)}, 0 NaN). Drag the Split Wipe or adjust Lab grading sliders.`,
        "good",
      );
    } catch (err) {
      setProgress(0, false);
      if (!isDisposedError(err)) {
        setStatus(`Vintage Colorize failed: ${String(err?.message || err)}`, "bad");
      }
    } finally {
      state.busy = false;
      syncControls();
      schedulePaint();
    }
  }

  async function runMangaInkCel() {
    if (!state.sourceBmp || state.busy) return;
    const epoch = state.plateEpoch;
    state.busy = true;
    syncControls();
    setProgress(5, true);

    try {
      // Stage 2: Informative Drawings Line-Art (17 MB)
      await ensureLoaderReady(lineartLoader, "Informative Drawings (~17 MB)", () => state.ready.lineart);
      if (epoch !== state.plateEpoch) return;

      setStatus("Stage 1/2: Extracting vector-grade ink contours (Informative Drawings)…");
      setProgress(28, true);

      const lineInputBmp = await createImageBitmap(state.sourceBmp);
      const lineRes = await lineartClient.request(
        { type: "run", bitmap: lineInputBmp, opts: { maxSide: 512, inkThreshold: state.inkThreshold } },
        [lineInputBmp],
      );
      closeBitmapSafely(lineRes.overlayBmp);
      if (epoch !== state.plateEpoch) {
        closeBitmapSafely(lineRes.lineBmp);
        return;
      }
      state.diagnostics.lineartMs = lineRes.ms;

      // Stage 3: AnimeGANv2 Hayao Cel-Shading (8 MB)
      await ensureLoaderReady(animeganLoader, "AnimeGANv2 Hayao (~8 MB)", () => state.ready.animegan);
      if (epoch !== state.plateEpoch) {
        closeBitmapSafely(lineRes.lineBmp);
        return;
      }

      setStatus("Stage 2/2: Synthesizing painterly Hayao cel-paint fills (AnimeGANv2)…");
      setProgress(64, true);

      const celInputBmp = await createImageBitmap(state.sourceBmp);
      const celRes = await animeganClient.request(
        { type: "run", bitmap: celInputBmp, opts: { style: "hayao", maxSide: 512 } },
        [celInputBmp],
      );
      if (epoch !== state.plateEpoch) {
        closeBitmapSafely(lineRes.lineBmp);
        closeBitmapSafely(celRes.styledBmp);
        return;
      }
      state.diagnostics.animeganMs = celRes.ms;
      state.diagnostics.styleDelta = celRes.styleDelta;

      // Preserve inspection copies + transfer layers to compositor worker
      closeBitmapSafely(state.lineOnlyBmp);
      closeBitmapSafely(state.celOnlyBmp);
      state.lineOnlyBmp = await createImageBitmap(lineRes.lineBmp);
      state.celOnlyBmp = await createImageBitmap(celRes.styledBmp);
      const srcClone = await createImageBitmap(state.sourceBmp);

      await compositorClient.request(
        {
          type: "setMangaLayers",
          lineBmp: lineRes.lineBmp,
          celBmp: celRes.styledBmp,
          srcBmp: srcClone,
        },
        [lineRes.lineBmp, celRes.styledBmp, srcClone],
      );

      state.hasMangaResult = true;
      state.mangaView = "result";
      setProgress(88, true);
      await recompositeMangaNow();

      setProgress(100, false);
      setStatus(
        `Manga Ink + Hayao Cel finished (${lineRes.ms} ms ink + ${celRes.ms} ms cel, 0 NaN). Tune Ink Threshold, Screentone Density, Halftone Scale, and Cel Blend live.`,
        "good",
      );
    } catch (err) {
      setProgress(0, false);
      if (!isDisposedError(err)) {
        setStatus(`Manga Ink & Cel-Paint failed: ${String(err?.message || err)}`, "bad");
      }
    } finally {
      state.busy = false;
      syncControls();
      schedulePaint();
    }
  }

  function runActiveModePipeline() {
    if (state.mode === "vintage") return runVintageColorize();
    return runMangaInkCel();
  }

  // ── Export Studio (.PNG, .WebP, Layered JSON Preset) ───────────────────────

  function getActiveExportBitmap() {
    if (state.mode === "vintage") {
      if (state.vintageView === "chroma" && state.ddChromaBmp) return state.ddChromaBmp;
      if (state.vintageView === "bw" && state.ddGrayBmp) return state.ddGrayBmp;
      return state.ddGradedBmp;
    }
    if (state.mangaView === "line-only" && state.lineOnlyBmp) return state.lineOnlyBmp;
    if (state.mangaView === "cel-only" && state.celOnlyBmp) return state.celOnlyBmp;
    return state.mangaCompositeBmp;
  }

  function getCurrentPresetJson() {
    const bmp = getActiveExportBitmap();
    return buildLayeredPresetJson({
      mode: state.mode,
      plateId: state.plateId,
      plateLabel: state.plateLabel,
      width: bmp?.width || state.sourceW,
      height: bmp?.height || state.sourceH,
      splitPct: state.splitPct,
      vintage: {
        view: state.vintageView,
        saturation: state.saturation,
        warmth: state.warmth,
        bwBlend: state.bwBlend,
      },
      manga: {
        finish: state.mangaFinish,
        view: state.mangaView,
        inkThreshold: state.inkThreshold,
        halftoneDensity: state.halftoneDensity,
        halftoneScale: state.halftoneScale,
        celBlend: state.celBlend,
      },
      diagnostics: state.diagnostics,
    });
  }

  function refreshExportDialog() {
    const bmp = getActiveExportBitmap();
    const ctx = exportPreviewCanvas.getContext("2d");
    if (bmp) {
      exportPreviewCanvas.width = bmp.width;
      exportPreviewCanvas.height = bmp.height;
      ctx.clearRect(0, 0, bmp.width, bmp.height);
      ctx.drawImage(bmp, 0, 0);
      const modeDesc = state.mode === "vintage"
        ? `DDColor Vintage Colorize (${Math.round(state.saturation * 100)}% sat, ${formatWarmth(state.warmth)})`
        : `${getMangaFinish(state.mangaFinish).label} (ink ${state.inkThreshold.toFixed(2)}, dots ${Math.round(state.halftoneDensity * 100)}%)`;
      exportDialogSub.textContent = `${bmp.width}×${bmp.height} · ${modeDesc}`;
    } else {
      exportDialogSub.textContent = "Run local AI inference first to export full-resolution artwork.";
    }
    exportPresetCode.textContent = getCurrentPresetJson();
    dialogPngBtn.disabled = !bmp;
    dialogWebpBtn.disabled = !bmp;
  }

  async function exportImage(mime, ext) {
    const bmp = getActiveExportBitmap();
    if (!bmp) return;
    await yieldToMain();
    const out = dom.createElement("canvas");
    out.width = bmp.width;
    out.height = bmp.height;
    out.getContext("2d").drawImage(bmp, 0, 0);
    const blob = await canvasToBlob(out, mime, mime === "image/webp" ? 0.92 : undefined);
    const suffix = state.mode === "vintage" ? "vintage-colorize" : state.mangaFinish;
    const fname = `ink-color-${state.plateId}-${suffix}.${ext}`;
    triggerBlobDownload(blob, fname);
    setStatus(`Exported ${fname} (${bmp.width}×${bmp.height}, ${(blob.size / 1024).toFixed(1)} KB).`, "good");
  }

  function exportPresetFile() {
    const text = getCurrentPresetJson();
    const blob = new Blob([text], { type: "application/json;charset=utf-8" });
    const fname = `ink-color-${state.plateId}-preset.json`;
    triggerBlobDownload(blob, fname);
    setStatus(`Exported layered JSON preset ${fname}.`, "good");
  }

  // ── Render Static Button Rails via Safe DOM APIs ───────────────────────────

  function renderPlateRail() {
    platePresetRow.textContent = "";
    for (const preset of PLATE_PRESETS) {
      const btn = dom.createElement("button");
      btn.type = "button";
      btn.className = "ic-plate-btn";
      btn.dataset.plate = preset.id;
      btn.setAttribute("aria-pressed", preset.id === state.plateId ? "true" : "false");

      const img = dom.createElement("img");
      img.className = "ic-plate-thumb";
      img.src = preset.src;
      img.alt = "";
      img.width = 44;
      img.height = 36;
      img.decoding = "async";
      img.loading = "eager";

      const meta = dom.createElement("span");
      meta.className = "ic-plate-meta";

      const nameEl = dom.createElement("span");
      nameEl.className = "ic-plate-name";
      nameEl.textContent = preset.label;

      const tagEl = dom.createElement("span");
      tagEl.className = "ic-plate-tag";
      tagEl.textContent = preset.tag;

      meta.append(nameEl, tagEl);
      btn.append(img, meta);
      btn.addEventListener("click", () => void loadStarterPlate(preset));
      platePresetRow.append(btn);
    }
  }

  function renderVintagePresets() {
    vintagePresetGrid.textContent = "";
    for (const p of VINTAGE_PRESETS) {
      const btn = dom.createElement("button");
      btn.type = "button";
      btn.className = "ic-preset-btn";
      btn.dataset.vpreset = p.id;
      btn.textContent = p.label;
      btn.setAttribute("aria-pressed", p.id === state.vintagePresetId ? "true" : "false");
      btn.addEventListener("click", () => {
        state.vintagePresetId = p.id;
        state.saturation = p.saturation;
        state.warmth = p.warmth;
        state.bwBlend = p.bwBlend;
        syncControls();
        scheduleRecomposite();
      });
      vintagePresetGrid.append(btn);
    }
  }

  function renderMangaFinishes() {
    mangaFinishGroup.textContent = "";
    for (const f of MANGA_FINISHES) {
      const btn = dom.createElement("button");
      btn.type = "button";
      btn.className = "ic-preset-btn";
      btn.dataset.finish = f.id;
      btn.textContent = f.label;
      btn.setAttribute("aria-pressed", f.id === state.mangaFinish ? "true" : "false");
      btn.addEventListener("click", () => {
        state.mangaFinish = f.id;
        state.inkThreshold = f.inkThreshold;
        state.halftoneDensity = f.halftoneDensity;
        state.halftoneScale = f.halftoneScale;
        state.celBlend = f.celBlend;
        syncControls();
        scheduleRecomposite();
      });
      mangaFinishGroup.append(btn);
    }
  }

  // ── Split Wipe Direct Pointer & Keyboard Interaction ───────────────────────

  let draggingWipe = false;

  function updateSplitFromPointer(clientX) {
    const rect = canvasBox.getBoundingClientRect();
    if (rect.width <= 0) return;
    const pct = clamp(((clientX - rect.left) / rect.width) * 100, 0, 100);
    state.splitPct = Math.round(pct);
    syncControls();
    schedulePaint();
  }

  stageCanvas.addEventListener("pointerdown", (e) => {
    if (!isSplitViewActive()) return;
    draggingWipe = true;
    stageCanvas.setPointerCapture?.(e.pointerId);
    updateSplitFromPointer(e.clientX);
  });
  stageCanvas.addEventListener("pointermove", (e) => {
    if (!draggingWipe) return;
    updateSplitFromPointer(e.clientX);
  });
  const endDrag = () => {
    draggingWipe = false;
  };
  stageCanvas.addEventListener("pointerup", endDrag);
  stageCanvas.addEventListener("pointercancel", endDrag);

  stageCanvas.addEventListener("keydown", (e) => {
    if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
      if (!isSplitViewActive()) return;
      e.preventDefault();
      const step = e.shiftKey ? 10 : 2;
      state.splitPct = clamp(state.splitPct + (e.key === "ArrowRight" ? step : -step), 0, 100);
      syncControls();
      schedulePaint();
    } else if (e.key === "v" || e.key === "V") {
      state.mode = "vintage";
      syncControls();
      schedulePaint();
    } else if (e.key === "m" || e.key === "M") {
      state.mode = "manga";
      syncControls();
      schedulePaint();
    }
  });

  // ── UI Control Event Wiring ────────────────────────────────────────────────

  for (const btn of modeGroup.querySelectorAll("[data-mode]")) {
    btn.addEventListener("click", () => {
      state.mode = btn.dataset.mode === "manga" ? "manga" : "vintage";
      syncControls();
      schedulePaint();
    });
  }

  for (const btn of vintageViewGroup.querySelectorAll("[data-view]")) {
    btn.addEventListener("click", () => {
      state.vintageView = btn.dataset.view;
      syncControls();
      schedulePaint();
    });
  }

  for (const btn of mangaViewGroup.querySelectorAll("[data-view]")) {
    btn.addEventListener("click", () => {
      state.mangaView = btn.dataset.view;
      syncControls();
      schedulePaint();
    });
  }

  processBtn.addEventListener("click", () => void runActiveModePipeline());

  splitWipeInput.addEventListener("input", () => {
    state.splitPct = clamp(Number(splitWipeInput.value), 0, 100);
    syncControls();
    schedulePaint();
  });

  satInput.addEventListener("input", () => {
    state.vintagePresetId = "custom";
    state.saturation = clamp(Number(satInput.value) / 100, 0, 2);
    syncControls();
    scheduleRecomposite();
  });
  warmthInput.addEventListener("input", () => {
    state.vintagePresetId = "custom";
    state.warmth = clamp(Number(warmthInput.value), -100, 100);
    syncControls();
    scheduleRecomposite();
  });
  bwBlendInput.addEventListener("input", () => {
    state.vintagePresetId = "custom";
    state.bwBlend = clamp(Number(bwBlendInput.value) / 100, 0, 1);
    syncControls();
    scheduleRecomposite();
  });
  resetVintageBtn.addEventListener("click", () => {
    const p = getVintagePreset("natural");
    state.vintagePresetId = p.id;
    state.saturation = p.saturation;
    state.warmth = p.warmth;
    state.bwBlend = p.bwBlend;
    state.splitPct = 50;
    syncControls();
    scheduleRecomposite();
    schedulePaint();
  });

  inkThreshInput.addEventListener("input", () => {
    state.inkThreshold = clamp(Number(inkThreshInput.value) / 100, 0.2, 0.9);
    syncControls();
    scheduleRecomposite();
  });
  halftoneDensityInput.addEventListener("input", () => {
    state.halftoneDensity = clamp(Number(halftoneDensityInput.value) / 100, 0, 1);
    syncControls();
    scheduleRecomposite();
  });
  halftoneScaleInput.addEventListener("input", () => {
    state.halftoneScale = clamp(Number(halftoneScaleInput.value), 4, 14);
    syncControls();
    scheduleRecomposite();
  });
  celBlendInput.addEventListener("input", () => {
    state.celBlend = clamp(Number(celBlendInput.value) / 100, 0, 1);
    syncControls();
    scheduleRecomposite();
  });

  resetMangaBtn.addEventListener("click", () => {
    const f = getMangaFinish("cel-ink");
    state.mangaFinish = f.id;
    state.inkThreshold = f.inkThreshold;
    state.halftoneDensity = f.halftoneDensity;
    state.halftoneScale = f.halftoneScale;
    state.celBlend = f.celBlend;
    syncControls();
    scheduleRecomposite();
  });

  quickColoringSheetBtn.addEventListener("click", () => {
    const f = getMangaFinish("coloring-sheet");
    state.mangaFinish = f.id;
    state.inkThreshold = f.inkThreshold;
    state.halftoneDensity = f.halftoneDensity;
    state.halftoneScale = f.halftoneScale;
    state.celBlend = f.celBlend;
    state.mangaView = "result";
    syncControls();
    if (state.hasMangaResult) scheduleRecomposite();
    else void runMangaInkCel();
  });

  // Exports & declarative <dialog closedby="any">
  exportPngBtn.addEventListener("click", () => void exportImage("image/png", "png"));
  exportWebpBtn.addEventListener("click", () => void exportImage("image/webp", "webp"));
  dialogPngBtn.addEventListener("click", () => void exportImage("image/png", "png"));
  dialogWebpBtn.addEventListener("click", () => void exportImage("image/webp", "webp"));
  dialogJsonBtn.addEventListener("click", exportPresetFile);

  const openExportModal = () => {
    refreshExportDialog();
    if (!exportDialog.open && typeof exportDialog.showModal === "function") exportDialog.showModal();
  };
  openExportToolbarBtn.addEventListener("click", openExportModal);
  openExportDockBtn.addEventListener("click", openExportModal);
  exportDialogCloseBtn.addEventListener("click", () => {
    if (exportDialog.open) exportDialog.close();
  });
  exportDialogDoneBtn.addEventListener("click", () => {
    if (exportDialog.open) exportDialog.close();
  });
  exportDialog.addEventListener("click", (e) => {
    if (e.target === exportDialog && exportDialog.open) exportDialog.close();
  });

  dialogCopyJsonBtn.addEventListener("click", async () => {
    const text = getCurrentPresetJson();
    if (!navigator.clipboard?.writeText) {
      setStatus("Clipboard write unavailable — use Download Preset .json instead.", "bad");
      return;
    }
    try {
      await navigator.clipboard.writeText(text);
      setStatus("Copied layered JSON preset to clipboard.", "good");
    } catch (err) {
      setStatus(`Clipboard copy failed (${String(err?.message || err)}) — use Download Preset .json.`, "bad");
    }
  });

  // File upload, drag-drop, paste & PWA file_handlers
  let dragDepth = 0;
  const clearDropHover = () => {
    dragDepth = 0;
    delete workspaceFrame.dataset.dropHover;
  };
  photoFileInput.addEventListener("change", () => {
    clearDropHover();
    const f = photoFileInput.files?.[0];
    if (f) void loadUploadedFile(f);
    photoFileInput.value = "";
  });
  workspaceFrame.addEventListener("dragenter", (e) => {
    if (e.dataTransfer?.types?.includes("Files")) {
      e.preventDefault();
      dragDepth += 1;
      workspaceFrame.dataset.dropHover = "true";
    }
  });
  workspaceFrame.addEventListener("dragover", (e) => {
    if (e.dataTransfer?.types?.includes("Files")) e.preventDefault();
  });
  workspaceFrame.addEventListener("dragleave", () => {
    dragDepth = Math.max(0, dragDepth - 1);
    if (dragDepth === 0) clearDropHover();
  });
  workspaceFrame.addEventListener("drop", (e) => {
    e.preventDefault();
    clearDropHover();
    const f = e.dataTransfer?.files?.[0];
    if (f) void loadUploadedFile(f);
  });
  globalThis.addEventListener("paste", (e) => {
    const item = Array.from(e.clipboardData?.items || []).find(
      (it) => it.kind === "file" && it.type.startsWith("image/"),
    );
    const f = item?.getAsFile?.();
    if (f) {
      e.preventDefault();
      void loadUploadedFile(f);
    }
  });
  if (globalThis.launchQueue?.setConsumer) {
    globalThis.launchQueue.setConsumer(async (launchParams) => {
      const handle = launchParams?.files?.[0];
      if (!handle) return;
      try {
        const file = await handle.getFile();
        await loadUploadedFile(file);
      } catch (err) {
        setStatus(`Could not open launched image: ${String(err?.message || err)}`, "bad");
      }
    });
  }

  // ── Shared createModelLoader + createModelPack({ tuckIndividual: true }) ───

  ddcolorLoader = createModelLoader({
    mount: $("loader-ddcolor"),
    group: false,
    label: "Stage 1 · DDColor Lab Colorizer",
    model: {
      modelId: "edgetools/ddcolor",
      runtime: DDCOLOR_RUNTIME,
      dtype: DDCOLOR_DTYPE,
      sizeMB: DDCOLOR_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => ddcolorClient.load(onProgress),
    onReady: () => {
      state.ready.ddcolor = true;
      if (!state.busy && state.mode === "vintage" && !state.hasVintageResult) {
        setStatus("DDColor ready locally from cache (CPU WASM). Click Colorize Vintage Plate to restore color.", "good");
      }
      syncControls();
    },
    onError: (err) => {
      state.ready.ddcolor = false;
      setStatus(`DDColor load error: ${String(err?.message || err)}`, "bad");
      syncControls();
    },
    dispose: () => ddcolorClient.dispose("DDColor released from memory"),
    onDispose: () => {
      state.ready.ddcolor = false;
      syncControls();
    },
  });

  lineartLoader = createModelLoader({
    mount: $("loader-lineart"),
    group: false,
    label: "Stage 2 · Informative Drawings Ink",
    model: {
      modelId: "rocca/informative-drawings-line-art-onnx",
      runtime: LINEART_RUNTIME,
      dtype: LINEART_DTYPE,
      sizeMB: LINEART_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => lineartClient.load(onProgress),
    onReady: () => {
      state.ready.lineart = true;
      syncControls();
    },
    onError: (err) => {
      state.ready.lineart = false;
      setStatus(`Informative Drawings load error: ${String(err?.message || err)}`, "bad");
      syncControls();
    },
    dispose: () => lineartClient.dispose("Informative Drawings released from memory"),
    onDispose: () => {
      state.ready.lineart = false;
      syncControls();
    },
  });

  animeganLoader = createModelLoader({
    mount: $("loader-animegan"),
    group: false,
    label: "Stage 3 · AnimeGANv2 Hayao Cel",
    model: {
      modelId: "vumichien/AnimeGANv2_Hayao",
      runtime: ANIMEGAN_RUNTIME,
      dtype: ANIMEGAN_DTYPE,
      sizeMB: ANIMEGAN_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => animeganClient.load(onProgress),
    onReady: () => {
      state.ready.animegan = true;
      syncControls();
    },
    onError: (err) => {
      state.ready.animegan = false;
      setStatus(`AnimeGANv2 Hayao load error: ${String(err?.message || err)}`, "bad");
      syncControls();
    },
    dispose: () => animeganClient.dispose("AnimeGANv2 Hayao released from memory"),
    onDispose: () => {
      state.ready.animegan = false;
      syncControls();
    },
  });

  const packMount = dom.querySelector("[data-model-pack]");
  if (packMount && typeof createModelPack === "function") {
    studioPack = createModelPack({
      mount: packMount,
      loaders: [ddcolorLoader, lineartLoader, animeganLoader],
      title: `Colorize & Manga Ink Engine (~${FULL_PACK_SIZE_MB} MB CPU WASM · 3 Models)`,
      description:
        "Cached privately in browser storage for DDColor Lab photo colorization (130 MB), Informative Drawings line-art extraction (17 MB), and AnimeGANv2 Hayao cel-paint synthesis (8 MB).",
      tuckIndividual: true,
    });
  }

  // Register WebMCP tools
  const webMcp = registerInkColorWebMcpTools({
    getSnapshot: () => ({
      mode: state.mode,
      plateId: state.plateId,
      plateLabel: state.plateLabel,
      splitPct: state.splitPct,
      vintage: {
        view: state.vintageView,
        saturation: state.saturation,
        warmth: state.warmth,
        bwBlend: state.bwBlend,
      },
      manga: {
        finish: state.mangaFinish,
        view: state.mangaView,
        inkThreshold: state.inkThreshold,
        halftoneDensity: state.halftoneDensity,
        halftoneScale: state.halftoneScale,
        celBlend: state.celBlend,
      },
      ready: { ...state.ready },
      hasVintageResult: state.hasVintageResult,
      hasMangaResult: state.hasMangaResult,
      diagnostics: { ...state.diagnostics },
    }),
    applyControls: (args) => {
      if (args.mode === "vintage" || args.mode === "manga") state.mode = args.mode;
      if (args.splitPct != null) state.splitPct = clamp(args.splitPct, 0, 100);
      if (args.saturation != null) state.saturation = clamp(args.saturation, 0, 2);
      if (args.warmth != null) state.warmth = clamp(args.warmth, -100, 100);
      if (args.bwBlend != null) state.bwBlend = clamp(args.bwBlend, 0, 1);
      if (args.mangaFinish && MANGA_FINISHES.some((f) => f.id === args.mangaFinish)) {
        state.mangaFinish = args.mangaFinish;
      }
      if (args.inkThreshold != null) state.inkThreshold = clamp(args.inkThreshold, 0.2, 0.9);
      if (args.halftoneDensity != null) state.halftoneDensity = clamp(args.halftoneDensity, 0, 1);
      if (args.halftoneScale != null) state.halftoneScale = clamp(args.halftoneScale, 4, 14);
      if (args.celBlend != null) state.celBlend = clamp(args.celBlend, 0, 1);
      syncControls();
      schedulePaint();
      scheduleRecomposite();
      return { ok: true, mode: state.mode, splitPct: state.splitPct, mangaFinish: state.mangaFinish };
    },
    exportPresetJson: () => ({
      presetJson: getCurrentPresetJson(),
    }),
  });

  globalThis.addEventListener("pagehide", () => {
    if (rafPaint) globalThis.cancelAnimationFrame(rafPaint);
    if (compositeDebounce) clearTimeout(compositeDebounce);
    webMcp.cleanup();
    shell.destroy?.();
    clearPlateResults();
    closeBitmapSafely(state.sourceBmp);
    closeBitmapSafely(state.sourceGrayBmp);
    ddcolorClient.terminate();
    lineartClient.terminate();
    animeganClient.terminate();
    compositorClient.terminate();
  });

  // Initial UI render + starter plate boot
  renderPlateRail();
  renderVintagePresets();
  renderMangaFinishes();
  syncControls();
  void loadStarterPlate(PLATE_PRESETS[0]);

  return {
    state,
    studioPack,
    runVintageColorize,
    runMangaInkCel,
  };
}
