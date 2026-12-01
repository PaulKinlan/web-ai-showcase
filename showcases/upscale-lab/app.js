// 4× Upscale, Deblur & Rescue Darkroom Controller (/showcases/upscale-lab/, upscale.webai.show)
//
// Chains 1 primary new Transformers.js 3.7.5 worker + 3 audited built ONNX Runtime Web companion workers:
//   Stage SR-A (Primary): ./apisr-worker.js
//              (Xenova/4x_APISR_GRL_GAN_generator-onnx, 6.5 MB fp32, GPL-3.0, Transformers.js 3.7.5)
//   Stage SR-B (Photo):   ../../models/real-esrgan-super-resolution/worker.js
//              (SceneWorks/real-esrgan-onnx, 67 MB fp32, BSD-3-Clause, onnxruntime-web 1.21.0)
//   Pre-Stage 1 (Deblur): ../../models/nafnet-image-deblurring/worker.js
//              (opencv/deblurring_nafnet, 92 MB fp32, MIT, onnxruntime-web 1.21.0)
//   Pre-Stage 2 (Denoise): ../../models/scunet-image-denoising/worker.js
//              (Heliosoph/scunet-onnx, 75 MB fp32, Apache-2.0, onnxruntime-web 1.21.0)
//
// Zero DOM access at module top level so Node 22 unit tests can import WORKER_URLS,
// StageWorkerClient, isDisposedError, yieldToMain, and registerUpscaleLabWebMcpTools directly.

import {
  APISR_DTYPE,
  APISR_LICENSE,
  APISR_REVISION,
  APISR_RUNTIME,
  APISR_SIZE_MB,
  buildBenchmarkReportJson,
  buildDegradedInputRgba,
  clamp,
  clampSplitPct,
  computeDetailGainRgba,
  computeLoupeGeometry,
  computePendingDownloadMB,
  computeRequiredModels,
  computeRestorationMetrics,
  computeWorkingInputDims,
  DEFAULT_TILE_OVERLAP,
  DEFAULT_TILE_SIZE,
  DEGRADATION_PRESETS,
  ESRGAN_DTYPE,
  ESRGAN_RUNTIME,
  ESRGAN_SIZE_MB,
  FULL_PACK_SIZE_MB,
  getDegradationPreset,
  getPreStage,
  getSamplePlate,
  getUpscalerMode,
  LOUPE_MAGNIFICATIONS,
  MAX_UPLOAD_BYTES,
  NAFNET_DTYPE,
  NAFNET_RUNTIME,
  NAFNET_SIZE_MB,
  planTiles,
  PRE_STAGES,
  SAMPLE_PLATES,
  SCALE_FACTOR,
  SCUNET_DTYPE,
  SCUNET_RUNTIME,
  SCUNET_SIZE_MB,
  SPLIT_MAX_PCT,
  SPLIT_MIN_PCT,
  UPSCALER_MODES,
} from "./upscale-core.mjs";

export const WORKER_URLS = Object.freeze({
  apisr: new URL("./apisr-worker.js", import.meta.url),
  esrgan: new URL("../../models/real-esrgan-super-resolution/worker.js", import.meta.url),
  nafnet: new URL("../../models/nafnet-image-deblurring/worker.js", import.meta.url),
  scunet: new URL("../../models/scunet-image-denoising/worker.js", import.meta.url),
});

const RESULT_BITMAP_KEYS = Object.freeze([
  "outBmp",
  "esrBmp",
  "bicBmp",
  "deltaBmp",
  "restoredBmp",
  "denoisedBmp",
  "noiseBmp",
]);

function closeBitmapSafe(bmp) {
  if (bmp && typeof bmp.close === "function") {
    try {
      bmp.close();
    } catch {
      // Ignore already-closed bitmap.
    }
  }
}

function closeResultBitmaps(msg) {
  if (!msg || typeof msg !== "object") return;
  for (const key of RESULT_BITMAP_KEYS) {
    if (msg[key]) closeBitmapSafe(msg[key]);
  }
}

function makeDisposedError(message) {
  const err = new Error(message || "Model released from memory");
  err.code = "DISPOSED";
  err.isDisposed = true;
  return err;
}

function makeCancelledError(message) {
  const err = new Error(message || "Rescue run cancelled");
  err.code = "CANCELLED";
  err.isCancelled = true;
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

// ── Lifecycle-Safe FIFO Stage Worker Client (with Tiled Progress & Cancellation) ──

export class StageWorkerClient {
  constructor({
    label,
    workerUrl,
    workerFactory = null,
    resultTypes = ["result"],
    streamTypes = ["tileProgress"],
    supportsDispose = true,
  }) {
    this.label = label;
    this.workerUrl = workerUrl;
    this._workerFactory = workerFactory;
    this._resultTypes = new Set(resultTypes);
    this._streamTypes = new Set(streamTypes);
    this._supportsDispose = Boolean(supportsDispose);

    this.worker = null;
    this.ready = false;
    this.readyInfo = null;
    this.disposeSeq = 0;
    this.onProgress = null;
    this.onStream = null;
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
      if (this.worker !== worker) {
        closeResultBitmaps(e.data);
        return;
      }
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
    const loadWaiters = this._loadWaiters.splice(0);
    for (const w of loadWaiters) w.reject(err);

    const queued = this._queue.splice(0);
    for (const q of queued) q.reject(err);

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

    if (this._streamTypes.has(msg.type)) {
      if (typeof this.onStream === "function") this.onStream(msg);
      return;
    }

    if (msg.type === "ready") {
      this.ready = true;
      this.readyInfo = msg;
      this._loading = false;
      const waiters = this._loadWaiters.splice(0);
      for (const w of waiters) w.resolve(msg);
      return;
    }

    if (msg.type === "disposed") return;

    if (msg.type === "cancelled") {
      const err = makeCancelledError(`${this.label} run cancelled`);
      if (msg.id != null && this._pending.has(msg.id)) {
        const entry = this._pending.get(msg.id);
        this._pending.delete(msg.id);
        if (this._inFlight === entry) this._inFlight = null;
        entry.reject(err);
        this._drainQueue();
      }
      return;
    }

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
        const waiters = this._loadWaiters.splice(0);
        for (const w of waiters) w.reject(err);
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
      } else {
        closeResultBitmaps(msg);
      }
    }
  }

  load(onProgress) {
    if (typeof onProgress === "function") this.onProgress = onProgress;
    if (this.ready && this.worker) {
      return Promise.resolve(this.readyInfo || { device: "wasm" });
    }
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (!this._loading) {
        this._loading = true;
        try {
          const worker = this._ensureWorker();
          worker.postMessage({ type: "load" });
        } catch (err) {
          this._loading = false;
          const waiters = this._loadWaiters.splice(0);
          for (const w of waiters) w.reject(err);
        }
      }
    });
  }

  request(payload, transfer = []) {
    return new Promise((resolve, reject) => {
      const id = ++this._id;
      const item = { id, payload: { ...payload, id }, transfer, resolve, reject };
      this._queue.push(item);
      this._drainQueue();
    });
  }

  _drainQueue() {
    if (this._inFlight || this._queue.length === 0) return;
    const next = this._queue.shift();
    this._inFlight = next;
    this._pending.set(next.id, next);
    try {
      const worker = this._ensureWorker();
      worker.postMessage(next.payload, next.transfer);
    } catch (err) {
      this._pending.delete(next.id);
      this._inFlight = null;
      next.reject(err);
      this._drainQueue();
    }
  }

  cancel() {
    const queued = this._queue.splice(0);
    const err = makeCancelledError(`${this.label} run cancelled`);
    for (const q of queued) q.reject(err);
    if (this.worker && this._inFlight) {
      if (this._supportsDispose) {
        try {
          this.worker.postMessage({ type: "cancel", id: this._inFlight.id });
        } catch {
          // Ignore cancel posting error.
        }
      } else {
        // Companion raw-ORT workers do not implement mid-inference cancel; reject & reset cleanly.
        const active = this._inFlight;
        this._pending.delete(active.id);
        this._inFlight = null;
        active.reject(err);
      }
    }
  }

  async dispose(reason = "Model released from memory") {
    this.disposeSeq += 1;
    const worker = this.worker;
    this._teardown(worker, makeDisposedError(reason), { sendDispose: true });
  }
}

// ── WebMCP Registration Helper (AbortController Cleanup) ────────────────────

export function registerUpscaleLabWebMcpTools(handlers, modelContext = null) {
  const ctx =
    modelContext ||
    globalThis.navigator?.modelContext ||
    globalThis.document?.modelContext ||
    null;
  if (!ctx || typeof ctx.registerTool !== "function") {
    return { registered: [], cleanup: () => {} };
  }

  const ac = new AbortController();
  const registered = [];

  const defs = [
    {
      name: "inspect_upscale_darkroom_state",
      description:
        "Inspect the active 4x Upscale, Deblur & Rescue Darkroom plate, degradation settings, pipeline stages, split-wipe position, and measured sharpness/PSNR/SSIM metrics.",
      inputSchema: { type: "object", properties: {} },
      execute: async () => handlers.getSnapshot(),
    },
    {
      name: "configure_rescue_pipeline",
      description:
        "Configure degradation simulator preset, pre-stage restoration (none, nafnet, scunet), 4x upscaler engine (apisr, esrgan, compare), or split-wipe percentage (25-75).",
      inputSchema: {
        type: "object",
        properties: {
          plateId: { type: "string" },
          degradeMode: { type: "string", enum: DEGRADATION_PRESETS.map((p) => p.id) },
          preStage: { type: "string", enum: PRE_STAGES.map((p) => p.id) },
          upscaler: { type: "string", enum: UPSCALER_MODES.map((m) => m.id) },
          splitPct: { type: "number", minimum: SPLIT_MIN_PCT, maximum: SPLIT_MAX_PCT },
        },
      },
      execute: async (params) => handlers.applySettings(params || {}),
    },
    {
      name: "export_restoration_benchmark_json",
      description:
        "Generate the structured JSON benchmark report containing GPL-3.0 / companion licenses, exact dimensions, timings, and measured sharpness/PSNR/SSIM metrics.",
      inputSchema: { type: "object", properties: {} },
      execute: async () => handlers.exportBenchmark(),
    },
  ];

  for (const def of defs) {
    try {
      ctx.registerTool(def, { signal: ac.signal });
      registered.push(def.name);
    } catch {
      // Ignore if tool already registered or unsupported context shape.
    }
  }

  return {
    registered,
    cleanup() {
      ac.abort();
    },
  };
}

// ── Canvas Utilities (RGBA <-> Offscreen/HTMLCanvas + Blobs) ────────────────

function createRgbaCanvas(rgba, width, height) {
  const c = globalThis.document.createElement("canvas");
  c.width = width;
  c.height = height;
  const ctx = c.getContext("2d", { willReadFrequently: true });
  ctx.putImageData(new ImageData(new Uint8ClampedArray(rgba), width, height), 0, 0);
  return c;
}

function bitmapToRgba(bitmap, targetW = bitmap.width, targetH = bitmap.height) {
  const c = globalThis.document.createElement("canvas");
  c.width = targetW;
  c.height = targetH;
  const ctx = c.getContext("2d", { willReadFrequently: true });
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(bitmap, 0, 0, bitmap.width, bitmap.height, 0, 0, targetW, targetH);
  return new Uint8ClampedArray(ctx.getImageData(0, 0, targetW, targetH).data);
}

function canvasToBlob(canvas, mime, quality) {
  return new Promise((resolve, reject) => {
    canvas.toBlob(
      (blob) => {
        if (blob) resolve(blob);
        else reject(new Error(`Failed to encode ${mime}`));
      },
      mime,
      quality,
    );
  });
}

function triggerDownloadBlob(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = globalThis.document.createElement("a");
  a.href = url;
  a.download = filename;
  globalThis.document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 4000);
}

// ── Main 4× Upscale, Deblur & Rescue Darkroom Controller ────────────────────

export function initUpscaleLab({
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
  const platePresetStrip = $("platePresetStrip");
  const imageFileInput = $("imageFileInput");
  const runRescueBtn = $("runRescueBtn");
  const cancelRunBtn = $("cancelRunBtn");
  const openExportBtn = $("openExportBtn");

  const viewModeGroup = $("viewModeGroup");
  const loupeToggleBtn = $("loupeToggleBtn");
  const tileGridToggleBtn = $("tileGridToggleBtn");
  const stageMetaLeft = $("stageMetaLeft");
  const stageMetaRight = $("stageMetaRight");
  const stageCanvas = $("stageCanvas");
  const canvasFallbackDesc = $("canvasFallbackDesc");
  const splitRange = $("splitRange");
  const splitOut = $("splitOut");
  const comparePairSelect = $("comparePairSelect");

  const metricDims = $("metricDims");
  const metricDimsSub = $("metricDimsSub");
  const metricSharp = $("metricSharp");
  const metricSharpSub = $("metricSharpSub");
  const metricPsnr = $("metricPsnr");
  const metricPsnrSub = $("metricPsnrSub");
  const metricSsim = $("metricSsim");
  const metricSsimSub = $("metricSsimSub");

  const studioStatus = $("studioStatus");
  const tileProgress = $("tileProgress");
  const creditLine = $("creditLine");

  const degradePresetGroup = $("degradePresetGroup");
  const degradeDesc = $("degradeDesc");
  const degradeStrengthRange = $("degradeStrengthRange");
  const degradeStrengthOut = $("degradeStrengthOut");
  const inputSideSelect = $("inputSideSelect");
  const tileSizeSelect = $("tileSizeSelect");
  const tilePlanMeta = $("tilePlanMeta");

  const preStageGroup = $("preStageGroup");
  const upscalerGroup = $("upscalerGroup");
  const pipelineNote = $("pipelineNote");
  const loupeZoomGroup = $("loupeZoomGroup");
  const centerLoupeBtn = $("centerLoupeBtn");

  const diagPreStage = $("diagPreStage");
  const diagUpscaler = $("diagUpscaler");
  const diagTiles = $("diagTiles");
  const diagIntegrity = $("diagIntegrity");

  const exportDialog = $("exportDialog");
  const exportPreviewCanvas = $("exportPreviewCanvas");
  const exportSummary = $("exportSummary");
  const webpQualitySelect = $("webpQualitySelect");
  const downloadPngBtn = $("downloadPngBtn");
  const downloadWebpBtn = $("downloadWebpBtn");
  const downloadJsonBtn = $("downloadJsonBtn");
  const copyJsonBtn = $("copyJsonBtn");
  const exportStatus = $("exportStatus");

  // Stage Worker Clients
  const apisrClient = new StageWorkerClient({
    label: "4× APISR",
    workerUrl: WORKER_URLS.apisr,
    streamTypes: ["tileProgress"],
    supportsDispose: true,
  });
  const esrganClient = new StageWorkerClient({
    label: "Real-ESRGAN",
    workerUrl: WORKER_URLS.esrgan,
    streamTypes: [],
    supportsDispose: false,
  });
  const nafnetClient = new StageWorkerClient({
    label: "NAFNet Deblur",
    workerUrl: WORKER_URLS.nafnet,
    streamTypes: [],
    supportsDispose: false,
  });
  const scunetClient = new StageWorkerClient({
    label: "SCUNet Denoise",
    workerUrl: WORKER_URLS.scunet,
    streamTypes: [],
    supportsDispose: false,
  });

  const clients = {
    apisr: apisrClient,
    esrgan: esrganClient,
    nafnet: nafnetClient,
    scunet: scunetClient,
  };

  let loaders = {};
  let modelPack = null;

  // Application State
  const state = {
    plateId: SAMPLE_PLATES[0].id,
    isCustomUpload: false,
    sourceLabel: SAMPLE_PLATES[0].label,
    sourceAttribution: SAMPLE_PLATES[0].attribution,
    sourceImage: null, // HTMLImageElement or ImageBitmap of active source

    degradeMode: "jpeg-blocky",
    degradeStrength: 0.65,
    inputSide: 128,
    tileSize: DEFAULT_TILE_SIZE,

    preStage: "none",
    upscaler: "apisr",
    viewMode: "split", // split | delta | side-by-side
    comparePair: "bicubic-vs-neural", // bicubic-vs-neural | apisr-vs-esrgan
    splitPct: 50,
    loupeEnabled: true,
    loupeMag: 4,
    loupeX: 0.52,
    loupeY: 0.48,
    loupeLocked: false,
    showTileGrid: false,

    // Working buffers (all synced to active input/output dims)
    inW: 128,
    inH: 96,
    outW: 512,
    outH: 384,
    refRgba: null, // Clean 4x reference RGBA (null for raw custom uploads!)
    degradedInputRgba: null, // inW x inH degraded or raw crop input
    bicubic4xCanvas: null, // outW x outH naive 4x bicubic baseline
    bicubic4xRgba: null,

    // Live Neural Results (NEVER faked — null until model actually runs)
    apisrCanvas: null,
    apisrRgba: null,
    apisrDeltaCanvas: null,
    apisrMetrics: null,

    esrganCanvas: null,
    esrganRgba: null,
    esrganDeltaCanvas: null,
    esrganMetrics: null,

    activeUpscalerResult: null, // "apisr" | "esrgan"
    busy: false,
    runEpoch: 0,
    draggingSplit: false,
    draggingLoupe: false,

    ready: {
      apisr: false,
      esrgan: false,
      nafnet: false,
      scunet: false,
    },
    timings: {
      preStageMs: null,
      apisrMs: null,
      esrganMs: null,
      totalMs: null,
      tilesCompleted: null,
    },
  };

  function setStatus(text, tone = "") {
    if (!studioStatus) return;
    studioStatus.textContent = text;
    studioStatus.classList.toggle("ok", tone === "ok");
    studioStatus.classList.toggle("err", tone === "err");
  }

  function setExportStatus(text, tone = "") {
    if (!exportStatus) return;
    exportStatus.textContent = text;
    exportStatus.classList.toggle("ok", tone === "ok");
    exportStatus.classList.toggle("err", tone === "err");
  }

  function setTileProgress(visible, value = 0, max = 100) {
    if (!tileProgress) return;
    tileProgress.hidden = !visible;
    if (visible) {
      tileProgress.max = Math.max(1, max);
      tileProgress.value = clamp(value, 0, Math.max(1, max), 0);
    }
  }

  function clearNeuralResults() {
    state.apisrCanvas = null;
    state.apisrRgba = null;
    state.apisrDeltaCanvas = null;
    state.apisrMetrics = null;
    state.esrganCanvas = null;
    state.esrganRgba = null;
    state.esrganDeltaCanvas = null;
    state.esrganMetrics = null;
    state.activeUpscalerResult = null;
    state.timings = {
      preStageMs: null,
      apisrMs: null,
      esrganMs: null,
      totalMs: null,
      tilesCompleted: null,
    };
  }

  function getActiveNeuralResult() {
    if (state.activeUpscalerResult === "esrgan" && state.esrganCanvas) {
      return {
        key: "esrgan",
        label: "Real-ESRGAN 4×",
        canvas: state.esrganCanvas,
        rgba: state.esrganRgba,
        deltaCanvas: state.esrganDeltaCanvas,
        metrics: state.esrganMetrics,
      };
    }
    if (state.apisrCanvas) {
      return {
        key: "apisr",
        label: "4× APISR",
        canvas: state.apisrCanvas,
        rgba: state.apisrRgba,
        deltaCanvas: state.apisrDeltaCanvas,
        metrics: state.apisrMetrics,
      };
    }
    if (state.esrganCanvas) {
      return {
        key: "esrgan",
        label: "Real-ESRGAN 4×",
        canvas: state.esrganCanvas,
        rgba: state.esrganRgba,
        deltaCanvas: state.esrganDeltaCanvas,
        metrics: state.esrganMetrics,
      };
    }
    return null;
  }

  function updateCreditLine() {
    if (!creditLine) return;
    const plateCredit = state.isCustomUpload
      ? `Active input: local file (${state.sourceLabel}) — stays strictly in this browser tab.`
      : `Plate: ${state.sourceAttribution}.`;
    creditLine.textContent =
      `Primary weights: Xenova/4x_APISR_GRL_GAN_generator-onnx (${APISR_LICENSE}, Kiteretsu77/APISR) · Companions: Real-ESRGAN (BSD-3-Clause), NAFNet (MIT), SCUNet (Apache-2.0). ${plateCredit}`;
  }

  // ── Source Preparation & Deterministic Degradation Simulator ───────────────

  function rebuildWorkingBuffers() {
    if (!state.sourceImage) return;
    const img = state.sourceImage;
    const natW = img.naturalWidth || img.width || 640;
    const natH = img.naturalHeight || img.height || 480;

    let sx = 0;
    let sy = 0;
    let sw = natW;
    let sh = natH;
    if (!state.isCustomUpload) {
      const plate = getSamplePlate(state.plateId);
      sx = Math.round(plate.crop.x * natW);
      sy = Math.round(plate.crop.y * natH);
      sw = Math.max(64, Math.round(plate.crop.w * natW));
      sh = Math.max(64, Math.round(plate.crop.h * natH));
    }

    const dims = computeWorkingInputDims(sw, sh, state.inputSide);
    state.inW = dims.inW;
    state.inH = dims.inH;
    state.outW = dims.outW;
    state.outH = dims.outH;

    // Render clean 4x reference crop at outW x outH
    const refCanvas = dom.createElement("canvas");
    refCanvas.width = state.outW;
    refCanvas.height = state.outH;
    const rctx = refCanvas.getContext("2d", { willReadFrequently: true });
    rctx.imageSmoothingEnabled = true;
    rctx.imageSmoothingQuality = "high";
    rctx.drawImage(img, sx, sy, sw, sh, 0, 0, state.outW, state.outH);
    const refRgba = new Uint8ClampedArray(rctx.getImageData(0, 0, state.outW, state.outH).data);

    // Keep clean reference for honest PSNR/SSIM whenever we degraded a sample or high-res photo
    const hasSyntheticDegrade = state.degradeMode !== "raw-crop";
    state.refRgba = !state.isCustomUpload || hasSyntheticDegrade ? refRgba : null;

    // Build degraded (or raw crop) working input at inW x inH
    state.degradedInputRgba = buildDegradedInputRgba(
      refRgba,
      state.outW,
      state.outH,
      state.inW,
      state.inH,
      {
        mode: state.degradeMode,
        strength: state.degradeStrength,
        seed: 1337,
      },
    );

    // Build honest naive 4× bicubic baseline canvas at outW x outH
    const smallCanvas = createRgbaCanvas(state.degradedInputRgba, state.inW, state.inH);
    const bicCanvas = dom.createElement("canvas");
    bicCanvas.width = state.outW;
    bicCanvas.height = state.outH;
    const bctx = bicCanvas.getContext("2d", { willReadFrequently: true });
    bctx.imageSmoothingEnabled = true;
    bctx.imageSmoothingQuality = "high";
    bctx.drawImage(smallCanvas, 0, 0, state.inW, state.inH, 0, 0, state.outW, state.outH);
    state.bicubic4xCanvas = bicCanvas;
    state.bicubic4xRgba = new Uint8ClampedArray(
      bctx.getImageData(0, 0, state.outW, state.outH).data,
    );

    clearNeuralResults();
    syncControls();
    renderStage();
  }

  async function loadSamplePlate(plateId) {
    const plate = getSamplePlate(plateId);
    state.plateId = plate.id;
    state.isCustomUpload = false;
    state.sourceLabel = plate.label;
    state.sourceAttribution = plate.attribution;
    if (plate.defaultLoupe) {
      state.loupeX = plate.defaultLoupe.x;
      state.loupeY = plate.defaultLoupe.y;
      state.loupeLocked = false;
    }
    if (Number.isFinite(plate.defaultSplitPct)) {
      state.splitPct = clampSplitPct(plate.defaultSplitPct);
    }

    const loadImg = (src) =>
      new Promise((resolve, reject) => {
        const img = new Image();
        img.decoding = "async";
        img.onload = () => resolve(img);
        img.onerror = () => reject(new Error(`Could not load sample plate ${src}`));
        img.src = src;
      });

    try {
      state.sourceImage = await loadImg(plate.src);
    } catch {
      state.sourceImage = await loadImg(plate.fallbackSrc);
    }

    updateCreditLine();
    rebuildWorkingBuffers();
    setStatus(
      `Loaded ${plate.label} (${state.inW}×${state.inH} → ${state.outW}×${state.outH} 4× target). Ready to run CPU WASM rescue pipeline.`,
    );
  }

  async function loadUploadedFile(file) {
    if (!file) return;
    if (file.size > MAX_UPLOAD_BYTES) {
      setStatus(`Image exceeds 24 MB limit (${(file.size / 1e6).toFixed(1)} MB).`, "err");
      return;
    }
    try {
      const bmp = await createImageBitmap(file);
      closeBitmapSafe(state.isCustomUpload ? state.sourceImage : null);
      state.sourceImage = bmp;
      state.isCustomUpload = true;
      state.sourceLabel = file.name || "Pasted image";
      state.sourceAttribution = "User local image";
      state.degradeMode = "raw-crop";
      updateCreditLine();
      rebuildWorkingBuffers();
      setStatus(
        `Loaded local image "${state.sourceLabel}" (${bmp.width}×${bmp.height}) in Raw Crop mode (${state.inW}×${state.inH} → ${state.outW}×${state.outH} 4×). Stays 100% on device.`,
        "ok",
      );
    } catch (err) {
      setStatus(`Could not decode image: ${String(err?.message || err)}`, "err");
    }
  }

  // ── Optical Stage Rendering (Split Wipe + 4× Magnifying Split-Wipe Loupe) ──

  function getBeforeAfterLayers() {
    const active = getActiveNeuralResult();
    if (
      state.comparePair === "apisr-vs-esrgan" &&
      state.apisrCanvas &&
      state.esrganCanvas
    ) {
      return {
        leftCanvas: state.apisrCanvas,
        rightCanvas: state.esrganCanvas,
        leftLabel: "4× APISR (6.5 MB)",
        rightLabel: "Real-ESRGAN (67 MB)",
      };
    }
    return {
      leftCanvas: state.bicubic4xCanvas,
      rightCanvas: active ? active.canvas : state.bicubic4xCanvas,
      leftLabel:
        state.degradeMode === "raw-crop"
          ? "Bicubic 4×"
          : `${getDegradationPreset(state.degradeMode).shortLabel} · Bicubic`,
      rightLabel: active ? active.label : "Run Rescue to Preview",
    };
  }

  function drawBadge(ctx, text, x, y, align = "left") {
    ctx.save();
    ctx.font = '600 12px "SF Mono", ui-monospace, Menlo, monospace';
    const metrics = ctx.measureText(text);
    const padX = 8;
    const h = 22;
    const w = Math.ceil(metrics.width + padX * 2);
    const drawX = align === "right" ? x - w : x;
    ctx.fillStyle = "rgb(20 19 17 / 0.84)";
    ctx.beginPath();
    ctx.roundRect(drawX, y, w, h, 5);
    ctx.fill();
    ctx.strokeStyle = "rgb(249 248 244 / 0.25)";
    ctx.lineWidth = 1;
    ctx.stroke();
    ctx.fillStyle = "rgb(249 248 244)";
    ctx.textBaseline = "middle";
    ctx.fillText(text, drawX + padX, y + h / 2 + 0.5);
    ctx.restore();
  }

  function renderStage() {
    if (!stageCanvas) return;
    const ctx = stageCanvas.getContext("2d");
    const cw = stageCanvas.width;
    const ch = stageCanvas.height;
    ctx.clearRect(0, 0, cw, ch);

    // Subtle darkroom matte background
    ctx.fillStyle = "rgb(24 23 20)";
    ctx.fillRect(0, 0, cw, ch);

    if (!state.bicubic4xCanvas) return;

    const { leftCanvas, rightCanvas, leftLabel, rightLabel } = getBeforeAfterLayers();
    const active = getActiveNeuralResult();
    const imgW = state.outW;
    const imgH = state.outH;

    // Fit image aspect cleanly inside stageCanvas
    const scale = Math.min(cw / imgW, ch / imgH);
    const drawW = Math.round(imgW * scale);
    const drawH = Math.round(imgH * scale);
    const ox = Math.floor((cw - drawW) / 2);
    const oy = Math.floor((ch - drawH) / 2);

    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = "high";

    if (state.viewMode === "delta" && active?.deltaCanvas) {
      ctx.drawImage(active.deltaCanvas, 0, 0, imgW, imgH, ox, oy, drawW, drawH);
      drawBadge(ctx, `Detail Gain |${active.label} − Bicubic| ×4`, ox + 10, oy + 10, "left");
    } else if (state.viewMode === "side-by-side") {
      const gap = 6;
      const halfW = Math.floor((drawW - gap) / 2);
      const sideH = Math.round((halfW * imgH) / imgW);
      const sideY = Math.floor((ch - sideH) / 2);
      ctx.drawImage(leftCanvas, 0, 0, imgW, imgH, ox, sideY, halfW, sideH);
      ctx.drawImage(rightCanvas, 0, 0, imgW, imgH, ox + halfW + gap, sideY, halfW, sideH);
      drawBadge(ctx, leftLabel, ox + 8, sideY + 8, "left");
      drawBadge(ctx, rightLabel, ox + drawW - 8, sideY + 8, "right");
    } else {
      // Interactive Split-Wipe Curtain
      const splitRatio = clampSplitPct(state.splitPct) / 100;
      const splitPx = Math.round(ox + drawW * splitRatio);

      // Left (Before / Bicubic / APISR)
      ctx.save();
      ctx.beginPath();
      ctx.rect(ox, oy, splitPx - ox, drawH);
      ctx.clip();
      ctx.drawImage(leftCanvas, 0, 0, imgW, imgH, ox, oy, drawW, drawH);
      ctx.restore();

      // Right (After / Neural 4x / Real-ESRGAN)
      ctx.save();
      ctx.beginPath();
      ctx.rect(splitPx, oy, ox + drawW - splitPx, drawH);
      ctx.clip();
      ctx.drawImage(rightCanvas, 0, 0, imgW, imgH, ox, oy, drawW, drawH);
      ctx.restore();

      // Crisp split hairline + drag handle pill
      ctx.save();
      ctx.strokeStyle = "rgb(249 248 244)";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(splitPx, oy);
      ctx.lineTo(splitPx, oy + drawH);
      ctx.stroke();

      const handleY = oy + drawH / 2;
      ctx.fillStyle = "rgb(63 53 232)";
      ctx.beginPath();
      ctx.arc(splitPx, handleY, 13, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = "rgb(249 248 244)";
      ctx.lineWidth = 2;
      ctx.stroke();

      ctx.fillStyle = "rgb(249 248 244)";
      ctx.font = '700 11px "SF Mono", ui-monospace, monospace';
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText("↔", splitPx, handleY + 0.5);
      ctx.restore();

      drawBadge(ctx, leftLabel, ox + 10, oy + 10, "left");
      drawBadge(ctx, rightLabel, ox + drawW - 10, oy + 10, "right");

      // Optional Tile Grid Overlay (shows exact APISR overlapping tile structure)
      if (state.showTileGrid) {
        const plan = planTiles(state.inW, state.inH, state.tileSize, DEFAULT_TILE_OVERLAP);
        ctx.save();
        ctx.strokeStyle = "rgb(140 180 255 / 0.85)";
        ctx.lineWidth = 1.5;
        for (const t of plan.tiles) {
          const rx = ox + (t.dstX / imgW) * drawW;
          const ry = oy + (t.dstY / imgH) * drawH;
          const rw = (t.validW / imgW) * drawW;
          const rh = (t.validH / imgH) * drawH;
          ctx.strokeRect(rx + 0.5, ry + 0.5, rw - 1, rh - 1);
        }
        ctx.restore();
      }

      // Interactive 4× Magnifying Split-Wipe Loupe
      if (state.loupeEnabled) {
        const g = computeLoupeGeometry({
          normX: state.loupeX,
          normY: state.loupeY,
          imgW,
          imgH,
          stageW: drawW,
          stageH: drawH,
          magnification: state.loupeMag,
          loupeDiameter: Math.min(168, Math.round(Math.min(drawW, drawH) * 0.42)),
        });
        const lcx = ox + g.cx;
        const lcy = oy + g.cy;
        const lr = g.radius;
        const loupeSplitX = lcx - lr + g.diameter * splitRatio;

        ctx.save();
        ctx.shadowColor = "rgb(0 0 0 / 0.45)";
        ctx.shadowBlur = 14;
        ctx.beginPath();
        ctx.arc(lcx, lcy, lr, 0, Math.PI * 2);
        ctx.fillStyle = "rgb(20 19 17)";
        ctx.fill();
        ctx.restore();

        // Loupe Left Half
        ctx.save();
        ctx.beginPath();
        ctx.arc(lcx, lcy, lr - 1, 0, Math.PI * 2);
        ctx.clip();
        ctx.beginPath();
        ctx.rect(lcx - lr, lcy - lr, loupeSplitX - (lcx - lr), g.diameter);
        ctx.clip();
        ctx.imageSmoothingEnabled = false;
        ctx.drawImage(
          leftCanvas,
          g.sx,
          g.sy,
          g.sw,
          g.sh,
          lcx - lr,
          lcy - lr,
          g.diameter,
          g.diameter,
        );
        ctx.restore();

        // Loupe Right Half
        ctx.save();
        ctx.beginPath();
        ctx.arc(lcx, lcy, lr - 1, 0, Math.PI * 2);
        ctx.clip();
        ctx.beginPath();
        ctx.rect(loupeSplitX, lcy - lr, lcx + lr - loupeSplitX, g.diameter);
        ctx.clip();
        ctx.imageSmoothingEnabled = false;
        ctx.drawImage(
          rightCanvas,
          g.sx,
          g.sy,
          g.sw,
          g.sh,
          lcx - lr,
          lcy - lr,
          g.diameter,
          g.diameter,
        );
        ctx.restore();

        // Loupe internal split hairline & outer optical bezel
        ctx.save();
        ctx.beginPath();
        ctx.arc(lcx, lcy, lr - 1, 0, Math.PI * 2);
        ctx.clip();
        ctx.strokeStyle = "rgb(249 248 244 / 0.9)";
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.moveTo(loupeSplitX, lcy - lr);
        ctx.lineTo(loupeSplitX, lcy + lr);
        ctx.stroke();
        ctx.restore();

        ctx.save();
        ctx.beginPath();
        ctx.arc(lcx, lcy, lr, 0, Math.PI * 2);
        ctx.strokeStyle = "rgb(249 248 244)";
        ctx.lineWidth = 3;
        ctx.stroke();
        ctx.beginPath();
        ctx.arc(lcx, lcy, lr + 1.5, 0, Math.PI * 2);
        ctx.strokeStyle = "rgb(63 53 232)";
        ctx.lineWidth = 2;
        ctx.stroke();

        // Compact magnification pill at bottom of loupe rim
        const tag = `${state.loupeMag}× LOUPE`;
        ctx.font = '700 10px "SF Mono", ui-monospace, monospace';
        const tw = ctx.measureText(tag).width + 12;
        const tx = lcx - tw / 2;
        const ty = Math.min(oy + drawH - 22, lcy + lr - 12);
        ctx.fillStyle = "rgb(63 53 232)";
        ctx.beginPath();
        ctx.roundRect(tx, ty, tw, 18, 4);
        ctx.fill();
        ctx.fillStyle = "rgb(249 248 244)";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(tag, lcx, ty + 9.5);
        ctx.restore();
      }
    }

    // Sync accessible canvas fallback description & stage meta bar
    if (stageMetaLeft) {
      stageMetaLeft.textContent = `${state.inW}×${state.inH} → ${state.outW}×${state.outH} (4× exact) · Split ${state.splitPct}%`;
    }
    if (stageMetaRight) {
      const m = active?.metrics;
      stageMetaRight.textContent = m
        ? `${active.label} · Sharpness ${m.sharpnessRatio}× · 0 NaN`
        : `${getDegradationPreset(state.degradeMode).label} preview · Standby`;
    }
    if (canvasFallbackDesc) {
      const m = active?.metrics;
      canvasFallbackDesc.textContent = m
        ? `${state.sourceLabel} upscaled 4x from ${state.inW} by ${state.inH} to ${state.outW} by ${state.outH} using ${active.label}. Split-wipe at ${state.splitPct} percent, ${state.loupeMag}x loupe ${state.loupeEnabled ? "active" : "hidden"}. Sharpness ratio ${m.sharpnessRatio}x${m.hasReference ? `, PSNR ${m.psnrNeural} dB, SSIM ${m.ssimNeural}` : ""}.`
        : `${state.sourceLabel} darkroom preview (${state.inW} by ${state.inH} working input targeting ${state.outW} by ${state.outH} 4x output). Ready to run rescue pipeline.`;
    }
  }

  // ── UI State Synchronization ───────────────────────────────────────────────

  function syncControls() {
    // Starter plate active state
    for (const btn of platePresetStrip?.querySelectorAll("[data-plate]") || []) {
      btn.setAttribute(
        "aria-pressed",
        !state.isCustomUpload && btn.dataset.plate === state.plateId ? "true" : "false",
      );
    }

    // View mode, degradation preset, pre-stage, upscaler, loupe zoom
    for (const btn of viewModeGroup?.querySelectorAll("[data-view]") || []) {
      const isDelta = btn.dataset.view === "delta";
      btn.disabled = isDelta && !getActiveNeuralResult();
      btn.setAttribute("aria-pressed", btn.dataset.view === state.viewMode ? "true" : "false");
    }
    for (const btn of degradePresetGroup?.querySelectorAll("[data-degrade]") || []) {
      btn.setAttribute("aria-pressed", btn.dataset.degrade === state.degradeMode ? "true" : "false");
    }
    for (const btn of preStageGroup?.querySelectorAll("[data-prestage]") || []) {
      btn.setAttribute("aria-pressed", btn.dataset.prestage === state.preStage ? "true" : "false");
    }
    for (const btn of upscalerGroup?.querySelectorAll("[data-upscaler]") || []) {
      btn.setAttribute("aria-pressed", btn.dataset.upscaler === state.upscaler ? "true" : "false");
    }
    for (const btn of loupeZoomGroup?.querySelectorAll("[data-mag]") || []) {
      btn.setAttribute("aria-pressed", Number(btn.dataset.mag) === state.loupeMag ? "true" : "false");
    }

    if (loupeToggleBtn) loupeToggleBtn.setAttribute("aria-pressed", state.loupeEnabled ? "true" : "false");
    if (tileGridToggleBtn) tileGridToggleBtn.setAttribute("aria-pressed", state.showTileGrid ? "true" : "false");

    if (splitRange) splitRange.value = String(state.splitPct);
    if (splitOut) splitOut.textContent = `${state.splitPct}%`;

    const isRaw = state.degradeMode === "raw-crop";
    if (degradeStrengthRange) {
      degradeStrengthRange.disabled = isRaw;
      degradeStrengthRange.value = String(Math.round(state.degradeStrength * 100));
    }
    if (degradeStrengthOut) {
      degradeStrengthOut.textContent = isRaw ? "Off" : `${Math.round(state.degradeStrength * 100)}%`;
    }
    if (degradeDesc) {
      degradeDesc.textContent = getDegradationPreset(state.degradeMode).description;
    }

    if (inputSideSelect) inputSideSelect.value = String(state.inputSide);
    if (tileSizeSelect) tileSizeSelect.value = String(state.tileSize);

    const plan = planTiles(state.inW, state.inH, state.tileSize, DEFAULT_TILE_OVERLAP);
    if (tilePlanMeta) {
      tilePlanMeta.textContent = `${plan.cols}×${plan.rows} = ${plan.tiles.length} tile${plan.tiles.length === 1 ? "" : "s"} · ${plan.overlap} px overlap`;
    }

    // Compare pair selector
    const hasBoth = Boolean(state.apisrCanvas && state.esrganCanvas);
    if (comparePairSelect) {
      const abOpt = comparePairSelect.querySelector('option[value="apisr-vs-esrgan"]');
      if (abOpt) abOpt.disabled = !hasBoth;
      if (!hasBoth && state.comparePair === "apisr-vs-esrgan") {
        state.comparePair = "bicubic-vs-neural";
      }
      comparePairSelect.value = state.comparePair;
    }

    // Pipeline note & dynamic CTA label
    const pendingMB = computePendingDownloadMB(
      { preStage: state.preStage, upscaler: state.upscaler },
      state.ready,
    );
    const upMeta = getUpscalerMode(state.upscaler);
    const preMeta = getPreStage(state.preStage);
    if (pipelineNote) {
      pipelineNote.textContent =
        state.preStage === "none"
          ? `${upMeta.label}: ${upMeta.description}`
          : `${preMeta.label} → ${upMeta.label}. ${upMeta.description}`;
    }

    if (runRescueBtn) {
      runRescueBtn.disabled = state.busy || !state.sourceImage;
      if (state.busy) {
        runRescueBtn.textContent = "Rescuing 4×…";
      } else if (pendingMB > 0) {
        const label = state.preStage === "none" ? upMeta.label : `${preMeta.label} + ${upMeta.label}`;
        runRescueBtn.textContent = `Download & Run ${label} (~${pendingMB} MB)`;
      } else {
        const label = state.preStage === "none" ? upMeta.label : `${preMeta.label} + ${upMeta.label}`;
        runRescueBtn.textContent = `Run ${label}`;
      }
    }
    if (cancelRunBtn) cancelRunBtn.hidden = !state.busy;

    const active = getActiveNeuralResult();
    if (openExportBtn) openExportBtn.disabled = state.busy || !active;

    // Live Metrics Strip
    if (metricDims) metricDims.textContent = `${state.inW}×${state.inH} → ${state.outW}×${state.outH}`;
    if (metricDimsSub) {
      metricDimsSub.textContent = active
        ? `Exact ${SCALE_FACTOR}× · ${active.label}`
        : `Target ${SCALE_FACTOR}× output`;
    }

    const m = active?.metrics;
    if (metricSharp && metricSharpSub) {
      if (m) {
        metricSharp.textContent = `${m.sharpNeural.toFixed(1)} (${m.sharpnessRatio}×)`;
        metricSharp.dataset.tone = m.sharpnessRatio >= 1.2 ? "good" : "accent";
        metricSharpSub.textContent = `Bicubic baseline: ${m.sharpBicubic.toFixed(1)}`;
      } else {
        const baseSharp = state.bicubic4xRgba
          ? computeRestorationMetrics({
              bicubicRgba: state.bicubic4xRgba,
              neuralRgba: state.bicubic4xRgba,
              refRgba: state.refRgba,
              width: state.outW,
              height: state.outH,
            })
          : null;
        metricSharp.textContent = baseSharp ? `${baseSharp.sharpBicubic.toFixed(1)} (1.0×)` : "—";
        delete metricSharp.dataset.tone;
        metricSharpSub.textContent = "Bicubic baseline · Run neural 4×";
      }
    }

    if (metricPsnr && metricPsnrSub) {
      if (m && m.hasReference) {
        metricPsnr.textContent = `${m.psnrNeural.toFixed(2)} dB`;
        metricPsnr.dataset.tone = m.psnrNeural >= m.psnrBicubic ? "good" : "accent";
        metricPsnrSub.textContent = `Bicubic: ${m.psnrBicubic.toFixed(2)} dB`;
      } else if (m && !m.hasReference) {
        metricPsnr.textContent = "No ref";
        delete metricPsnr.dataset.tone;
        metricPsnrSub.textContent = "Raw upload (no ground truth)";
      } else {
        metricPsnr.textContent = state.refRgba ? "Pending" : "No ref";
        delete metricPsnr.dataset.tone;
        metricPsnrSub.textContent = state.refRgba ? "vs clean 4× reference" : "Raw upload mode";
      }
    }

    if (metricSsim && metricSsimSub) {
      if (m && m.hasReference) {
        metricSsim.textContent = m.ssimNeural.toFixed(4);
        metricSsim.dataset.tone = m.ssimNeural >= m.ssimBicubic ? "good" : "accent";
        metricSsimSub.textContent = `Bicubic: ${m.ssimBicubic.toFixed(4)}`;
      } else if (m && !m.hasReference) {
        metricSsim.textContent = "No ref";
        delete metricSsim.dataset.tone;
        metricSsimSub.textContent = "Raw upload (no ground truth)";
      } else {
        metricSsim.textContent = state.refRgba ? "Pending" : "No ref";
        delete metricSsim.dataset.tone;
        metricSsimSub.textContent = state.refRgba ? "8×8 structural index" : "Raw upload mode";
      }
    }

    // Pipeline Telemetry Card
    if (diagPreStage) {
      diagPreStage.textContent =
        state.timings.preStageMs != null
          ? `${getPreStage(state.preStage).label} · ${state.timings.preStageMs} ms`
          : state.preStage === "none"
            ? "Bypassed"
            : state.ready[state.preStage]
              ? "Ready"
              : "Standby";
    }
    if (diagUpscaler) {
      const parts = [];
      if (state.timings.apisrMs != null) parts.push(`APISR ${state.timings.apisrMs} ms`);
      if (state.timings.esrganMs != null) parts.push(`ESRGAN ${state.timings.esrganMs} ms`);
      diagUpscaler.textContent = parts.length
        ? parts.join(" · ")
        : state.ready.apisr
          ? "APISR ready"
          : "Not run";
    }
    if (diagTiles) {
      diagTiles.textContent =
        state.timings.tilesCompleted != null
          ? `${state.timings.tilesCompleted} tile${state.timings.tilesCompleted === 1 ? "" : "s"} (${state.tileSize} px)`
          : `${plan.tiles.length} planned (${state.tileSize} px)`;
    }
    if (diagIntegrity) {
      const nanCount = m ? m.nanCount : 0;
      diagIntegrity.textContent = active
        ? `${nanCount} NaN · Exact 4× WASM`
        : "0 NaN · CPU WASM";
    }
  }

  // ── End-to-End Rescue Pipeline Execution (Off-Main-Thread + Tiled Streaming) ─

  function waitUntilLoaderSettled(loader, timeoutMs = 15000) {
    const snap = loader?.getSnapshot?.();
    if (!snap || snap.state !== "checking") return Promise.resolve(snap);
    return new Promise((resolve) => {
      let done = false;
      let unsub = () => {};
      const finish = (s) => {
        if (done) return;
        done = true;
        clearTimeout(timer);
        unsub();
        resolve(s);
      };
      const timer = setTimeout(() => finish(loader?.getSnapshot?.()), timeoutMs);
      unsub =
        loader.subscribe?.((next) => {
          if (next && next.state !== "checking") finish(next);
        }) || (() => {});
    });
  }

  async function ensureModelLoaded(key) {
    if (state.ready[key]) return;
    const loader = loaders[key];
    if (!loader) throw new Error(`Missing model loader for ${key}`);
    setStatus(`Checking local cache & preparing ${key.toUpperCase()}…`);
    await waitUntilLoaderSettled(loader);
    if (state.ready[key]) return;
    setStatus(`Downloading & initializing ${key.toUpperCase()} locally into browser cache…`);
    const unsub =
      loader.subscribe?.((snap) => {
        if (!snap || snap.state === "ready" || snap.state === "error") return;
        const pct = Number.isFinite(snap.progress) ? Math.round(snap.progress) : null;
        if (pct != null && pct > 0 && pct < 100) {
          setTileProgress(true, pct, 100);
          setStatus(`Downloading ${key.toUpperCase()} locally into browser cache… ${pct}%`);
        }
      }) || (() => {});
    try {
      await loader.triggerPrimaryAction();
    } finally {
      unsub();
    }
    if (!state.ready[key]) {
      const snap = loader.getSnapshot?.();
      const detail = snap?.error || snap?.state || "unknown";
      throw new Error(`${key.toUpperCase()} did not finish loading (${detail}).`);
    }
  }

  async function runRescuePipeline() {
    if (state.busy || !state.degradedInputRgba) return;
    const myEpoch = ++state.runEpoch;
    state.busy = true;
    syncControls();

    try {
      const required = computeRequiredModels({
        preStage: state.preStage,
        upscaler: state.upscaler,
      });
      for (const key of required) {
        if (myEpoch !== state.runEpoch) return;
        await ensureModelLoaded(key);
        await yieldToMain();
      }
      if (myEpoch !== state.runEpoch) return;

      // Measure pure on-device neural inference runtime (excluding cold network download)
      const tTotal0 = performance.now();

      // Step 1: Prepare input ImageBitmap (inW x inH)
      let stageRgba = state.degradedInputRgba;
      let stageW = state.inW;
      let stageH = state.inH;

      // Step 2: Optional Pre-Stage Restoration (NAFNet Deblur OR SCUNet Denoise)
      state.timings.preStageMs = null;
      if (state.preStage === "nafnet") {
        setStatus("Stage 1/2 · Running NAFNet motion deblurring (512×512 CPU WASM)…");
        setTileProgress(true, 10, 100);
        const bmp = await createImageBitmap(
          new ImageData(new Uint8ClampedArray(stageRgba), stageW, stageH),
        );
        const res = await nafnetClient.request(
          { type: "run", bitmap: bmp, opts: { maxSide: Math.max(stageW, stageH) } },
          [bmp],
        );
        if (myEpoch !== state.runEpoch) {
          closeResultBitmaps(res);
          return;
        }
        stageRgba = bitmapToRgba(res.restoredBmp, stageW, stageH);
        state.timings.preStageMs = res.ms;
        closeResultBitmaps(res);
        await yieldToMain();
      } else if (state.preStage === "scunet") {
        setStatus("Stage 1/2 · Running SCUNet blind sensor denoising (CPU WASM)…");
        setTileProgress(true, 10, 100);
        const bmp = await createImageBitmap(
          new ImageData(new Uint8ClampedArray(stageRgba), stageW, stageH),
        );
        const res = await scunetClient.request(
          { type: "run", bitmap: bmp, opts: { maxSide: Math.max(192, Math.max(stageW, stageH)) } },
          [bmp],
        );
        if (myEpoch !== state.runEpoch) {
          closeResultBitmaps(res);
          return;
        }
        stageRgba = bitmapToRgba(res.denoisedBmp, stageW, stageH);
        state.timings.preStageMs = res.ms;
        closeResultBitmaps(res);
        await yieldToMain();
      }

      // Step 3: 4× Super-Resolution (APISR and/or Real-ESRGAN)
      const wantApisr = state.upscaler === "apisr" || state.upscaler === "compare";
      const wantEsrgan = state.upscaler === "esrgan" || state.upscaler === "compare";

      if (wantApisr) {
        const plan = planTiles(stageW, stageH, state.tileSize, DEFAULT_TILE_OVERLAP);
        setStatus(
          `Running 4× APISR GRL-GAN (${plan.tiles.length} tile${plan.tiles.length === 1 ? "" : "s"}, ${stageW}×${stageH} → ${state.outW}×${state.outH})…`,
        );
        setTileProgress(true, 0, plan.tiles.length);
        apisrClient.onStream = (ev) => {
          if (myEpoch !== state.runEpoch) return;
          setTileProgress(true, ev.done, ev.total);
          setStatus(
            `4× APISR tile ${ev.done}/${ev.total} stitched (${ev.tileMs} ms) — ${stageW}×${stageH} → ${state.outW}×${state.outH}…`,
          );
        };

        const inBmp = await createImageBitmap(
          new ImageData(new Uint8ClampedArray(stageRgba), stageW, stageH),
        );
        const transfers = [inBmp];
        let refBmp = null;
        if (state.refRgba) {
          refBmp = await createImageBitmap(
            new ImageData(new Uint8ClampedArray(state.refRgba), state.outW, state.outH),
          );
          transfers.push(refBmp);
        }

        const res = await apisrClient.request(
          {
            type: "run",
            bitmap: inBmp,
            refBitmap: refBmp,
            opts: { tileSize: state.tileSize, overlap: DEFAULT_TILE_OVERLAP },
          },
          transfers,
        );
        if (myEpoch !== state.runEpoch) {
          closeResultBitmaps(res);
          return;
        }

        const apisrRgba = bitmapToRgba(res.outBmp, state.outW, state.outH);
        const deltaRgba = bitmapToRgba(res.deltaBmp, state.outW, state.outH);
        closeResultBitmaps(res);

        state.apisrRgba = apisrRgba;
        state.apisrCanvas = createRgbaCanvas(apisrRgba, state.outW, state.outH);
        state.apisrDeltaCanvas = createRgbaCanvas(deltaRgba, state.outW, state.outH);
        state.apisrMetrics = res.metrics;
        state.timings.apisrMs = res.ms;
        state.timings.tilesCompleted = res.tilesCompleted;
        state.activeUpscalerResult = "apisr";
        await yieldToMain();
      }

      if (wantEsrgan) {
        setStatus(
          `Running Real-ESRGAN x4plus (${stageW}×${stageH} → ${state.outW}×${state.outH} CPU WASM)…`,
        );
        setTileProgress(true, 55, 100);
        const inBmp = await createImageBitmap(
          new ImageData(new Uint8ClampedArray(stageRgba), stageW, stageH),
        );
        const res = await esrganClient.request(
          { type: "run", bitmap: inBmp, opts: { maxIn: Math.max(stageW, stageH) } },
          [inBmp],
        );
        if (myEpoch !== state.runEpoch) {
          closeResultBitmaps(res);
          return;
        }

        const esrRgba = bitmapToRgba(res.esrBmp, state.outW, state.outH);
        closeResultBitmaps(res);

        const detail = computeDetailGainRgba(state.bicubic4xRgba, esrRgba, state.outW, state.outH);
        const metrics = computeRestorationMetrics({
          bicubicRgba: state.bicubic4xRgba,
          neuralRgba: esrRgba,
          refRgba: state.refRgba,
          width: state.outW,
          height: state.outH,
        });

        state.esrganRgba = esrRgba;
        state.esrganCanvas = createRgbaCanvas(esrRgba, state.outW, state.outH);
        state.esrganDeltaCanvas = createRgbaCanvas(detail.rgba, state.outW, state.outH);
        state.esrganMetrics = metrics;
        state.timings.esrganMs = res.ms;
        state.activeUpscalerResult = wantApisr ? "apisr" : "esrgan";
        if (wantApisr) {
          state.comparePair = "apisr-vs-esrgan";
        }
        await yieldToMain();
      }

      state.timings.totalMs = Math.round(performance.now() - tTotal0);
      setTileProgress(false);

      const active = getActiveNeuralResult();
      if (active?.metrics) {
        const m = active.metrics;
        const extra =
          wantApisr && wantEsrgan
            ? " A/B mode active: scrub split-wipe between 4× APISR and Real-ESRGAN."
            : "";
        setStatus(
          `Rescued ${state.inW}×${state.inH} → ${state.outW}×${state.outH} (4× exact) in ${state.timings.totalMs} ms · Sharpness ${m.sharpnessRatio}× · ${m.nanCount} NaN.${extra}`,
          "ok",
        );
      }
    } catch (err) {
      setTileProgress(false);
      if (isDisposedError(err)) {
        setStatus("Rescue run cancelled.", "");
      } else {
        setStatus(`Rescue failed: ${String(err?.message || err)}`, "err");
      }
    } finally {
      state.busy = false;
      syncControls();
      renderStage();
    }
  }

  // ── Export Dialog (<dialog id="exportDialog" closedby="any">) ──────────────

  function getExportPayload() {
    const active = getActiveNeuralResult();
    return {
      active,
      reportJson: buildBenchmarkReportJson({
        sourceLabel: state.sourceLabel,
        degradation: { mode: state.degradeMode, strength: state.degradeStrength },
        pipeline: {
          preStage: state.preStage,
          upscaler: state.upscaler,
          inputSide: state.inputSide,
          tileSize: state.tileSize,
        },
        dimensions: {
          inW: state.inW,
          inH: state.inH,
          outW: state.outW,
          outH: state.outH,
          scale: SCALE_FACTOR,
        },
        metrics: active?.metrics || null,
        compareMetrics: state.esrganMetrics && state.apisrMetrics ? state.esrganMetrics : null,
        timings: state.timings,
      }),
    };
  }

  function hydrateExportDialog() {
    const { active } = getExportPayload();
    if (!active || !exportPreviewCanvas) return;
    exportPreviewCanvas.width = state.outW;
    exportPreviewCanvas.height = state.outH;
    const ctx = exportPreviewCanvas.getContext("2d");
    ctx.clearRect(0, 0, state.outW, state.outH);
    ctx.drawImage(active.canvas, 0, 0);

    const m = active.metrics;
    const lines = [
      `Output: ${state.outW}×${state.outH} px (exact ${SCALE_FACTOR}× from ${state.inW}×${state.inH})`,
      `Pipeline: ${getPreStage(state.preStage).label} → ${active.label}`,
      `Sharpness: ${m.sharpNeural.toFixed(1)} vs ${m.sharpBicubic.toFixed(1)} bicubic (${m.sharpnessRatio}×)`,
      m.hasReference
        ? `PSNR: ${m.psnrNeural.toFixed(2)} dB (bicubic ${m.psnrBicubic.toFixed(2)} dB) · SSIM: ${m.ssimNeural.toFixed(4)} (bicubic ${m.ssimBicubic.toFixed(4)})`
        : "PSNR / SSIM: No ground-truth reference (raw upload)",
      `Integrity: ${m.nanCount} NaN · Total runtime: ${state.timings.totalMs ?? 0} ms`,
    ];
    if (exportSummary) exportSummary.textContent = lines.join(" | ");
    setExportStatus("Ready to save lossless PNG, WebP, or JSON restoration benchmark locally.");
  }

  // ── Build Starter Plate Chips & Bind Interactive Controls ──────────────────

  function renderPlateChips() {
    if (!platePresetStrip) return;
    platePresetStrip.replaceChildren();
    for (const plate of SAMPLE_PLATES) {
      const btn = dom.createElement("button");
      btn.type = "button";
      btn.className = "ul-plate-btn";
      btn.dataset.plate = plate.id;
      btn.setAttribute("aria-pressed", plate.id === state.plateId ? "true" : "false");
      const strong = dom.createElement("strong");
      strong.textContent = plate.label;
      const sub = dom.createElement("span");
      sub.textContent = plate.subtitle;
      btn.append(strong, sub);
      btn.addEventListener("click", () => {
        void loadSamplePlate(plate.id);
      });
      platePresetStrip.append(btn);
    }
  }

  function updateStagePointer(ev, isDown = false) {
    const rect = stageCanvas.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const nx = clamp((ev.clientX - rect.left) / rect.width, 0, 1, 0.5);
    const ny = clamp((ev.clientY - rect.top) / rect.height, 0, 1, 0.5);

    if (isDown) {
      const splitNorm = state.splitPct / 100;
      if (Math.abs(nx - splitNorm) < 0.08 && state.viewMode === "split") {
        state.draggingSplit = true;
      } else {
        state.draggingLoupe = true;
      }
    }

    if (state.draggingSplit) {
      state.splitPct = clampSplitPct(Math.round(nx * 100));
      if (splitRange) splitRange.value = String(state.splitPct);
      if (splitOut) splitOut.textContent = `${state.splitPct}%`;
      renderStage();
    } else if (state.draggingLoupe || (!state.loupeLocked && state.loupeEnabled)) {
      state.loupeX = clamp(nx, 0.04, 0.96, 0.5);
      state.loupeY = clamp(ny, 0.04, 0.96, 0.5);
      renderStage();
    }
  }

  stageCanvas?.addEventListener("pointerdown", (ev) => {
    stageCanvas.setPointerCapture?.(ev.pointerId);
    updateStagePointer(ev, true);
  });
  stageCanvas?.addEventListener("pointermove", (ev) => {
    if (state.draggingSplit || state.draggingLoupe || ev.pointerType === "mouse") {
      updateStagePointer(ev, false);
    }
  });
  stageCanvas?.addEventListener("pointerup", () => {
    if (state.draggingLoupe) state.loupeLocked = true;
    state.draggingSplit = false;
    state.draggingLoupe = false;
  });
  stageCanvas?.addEventListener("pointercancel", () => {
    state.draggingSplit = false;
    state.draggingLoupe = false;
  });
  stageCanvas?.addEventListener("keydown", (ev) => {
    const step = ev.shiftKey ? 5 : 2;
    if (ev.key === "ArrowLeft") {
      ev.preventDefault();
      state.splitPct = clampSplitPct(state.splitPct - step);
    } else if (ev.key === "ArrowRight") {
      ev.preventDefault();
      state.splitPct = clampSplitPct(state.splitPct + step);
    } else if (ev.key === "ArrowUp") {
      ev.preventDefault();
      state.loupeY = clamp(state.loupeY - 0.05, 0.04, 0.96, 0.5);
    } else if (ev.key === "ArrowDown") {
      ev.preventDefault();
      state.loupeY = clamp(state.loupeY + 0.05, 0.04, 0.96, 0.5);
    } else if (ev.key === "Home") {
      ev.preventDefault();
      state.splitPct = SPLIT_MIN_PCT;
    } else if (ev.key === "End") {
      ev.preventDefault();
      state.splitPct = SPLIT_MAX_PCT;
    } else if (ev.key.toLowerCase() === "l") {
      ev.preventDefault();
      state.loupeEnabled = !state.loupeEnabled;
    } else if (ev.key.toLowerCase() === "g") {
      ev.preventDefault();
      state.showTileGrid = !state.showTileGrid;
    } else {
      return;
    }
    syncControls();
    renderStage();
  });

  splitRange?.addEventListener("input", () => {
    state.splitPct = clampSplitPct(Number(splitRange.value));
    if (splitOut) splitOut.textContent = `${state.splitPct}%`;
    renderStage();
  });

  comparePairSelect?.addEventListener("change", () => {
    state.comparePair = comparePairSelect.value;
    renderStage();
  });

  viewModeGroup?.addEventListener("click", (ev) => {
    const btn = ev.target.closest("button[data-view]");
    if (!btn || btn.disabled) return;
    state.viewMode = btn.dataset.view;
    syncControls();
    renderStage();
  });

  loupeToggleBtn?.addEventListener("click", () => {
    state.loupeEnabled = !state.loupeEnabled;
    syncControls();
    renderStage();
  });

  tileGridToggleBtn?.addEventListener("click", () => {
    state.showTileGrid = !state.showTileGrid;
    syncControls();
    renderStage();
  });

  degradePresetGroup?.addEventListener("click", (ev) => {
    const btn = ev.target.closest("button[data-degrade]");
    if (!btn) return;
    state.degradeMode = btn.dataset.degrade;
    rebuildWorkingBuffers();
  });

  degradeStrengthRange?.addEventListener("input", () => {
    state.degradeStrength = clamp(Number(degradeStrengthRange.value) / 100, 0.2, 1, 0.65);
    rebuildWorkingBuffers();
  });

  inputSideSelect?.addEventListener("change", () => {
    state.inputSide = clamp(Number(inputSideSelect.value), 64, 256, 128);
    rebuildWorkingBuffers();
  });

  tileSizeSelect?.addEventListener("change", () => {
    state.tileSize = clamp(Number(tileSizeSelect.value), 64, 128, DEFAULT_TILE_SIZE);
    syncControls();
    renderStage();
  });

  preStageGroup?.addEventListener("click", (ev) => {
    const btn = ev.target.closest("button[data-prestage]");
    if (!btn) return;
    state.preStage = btn.dataset.prestage;
    syncControls();
  });

  upscalerGroup?.addEventListener("click", (ev) => {
    const btn = ev.target.closest("button[data-upscaler]");
    if (!btn) return;
    state.upscaler = btn.dataset.upscaler;
    if (state.upscaler === "apisr" && state.apisrCanvas) {
      state.activeUpscalerResult = "apisr";
      state.comparePair = "bicubic-vs-neural";
    } else if (state.upscaler === "esrgan" && state.esrganCanvas) {
      state.activeUpscalerResult = "esrgan";
      state.comparePair = "bicubic-vs-neural";
    }
    syncControls();
    renderStage();
  });

  loupeZoomGroup?.addEventListener("click", (ev) => {
    const btn = ev.target.closest("button[data-mag]");
    if (!btn) return;
    const mag = Number(btn.dataset.mag);
    if (LOUPE_MAGNIFICATIONS.includes(mag)) {
      state.loupeMag = mag;
      state.loupeEnabled = true;
      syncControls();
      renderStage();
    }
  });

  centerLoupeBtn?.addEventListener("click", () => {
    const plate = !state.isCustomUpload ? getSamplePlate(state.plateId) : null;
    state.loupeX = plate?.defaultLoupe?.x ?? 0.5;
    state.loupeY = plate?.defaultLoupe?.y ?? 0.5;
    state.loupeLocked = false;
    state.loupeEnabled = true;
    syncControls();
    renderStage();
  });

  runRescueBtn?.addEventListener("click", () => {
    void runRescuePipeline();
  });

  cancelRunBtn?.addEventListener("click", () => {
    state.runEpoch += 1;
    for (const c of Object.values(clients)) c.cancel();
    setTileProgress(false);
    state.busy = false;
    setStatus("Rescue run cancelled.", "");
    syncControls();
  });

  // Export Dialog Progressive Wiring + Real Exports (with yieldToMain)
  openExportBtn?.addEventListener("click", () => {
    hydrateExportDialog();
    if (exportDialog && !exportDialog.open && typeof exportDialog.showModal === "function") {
      exportDialog.showModal();
    }
  });
  exportDialog?.addEventListener("toggle", () => {
    if (exportDialog.open) hydrateExportDialog();
  });
  exportDialog?.addEventListener("click", (ev) => {
    if (ev.target === exportDialog && typeof exportDialog.close === "function") {
      exportDialog.close();
    }
  });

  downloadPngBtn?.addEventListener("click", async () => {
    const { active } = getExportPayload();
    if (!active) return;
    try {
      setExportStatus("Encoding lossless 4× PNG…");
      await yieldToMain();
      const blob = await canvasToBlob(active.canvas, "image/png");
      triggerDownloadBlob(blob, `upscale-lab-${active.key}-${state.outW}x${state.outH}.png`);
      setExportStatus(`Saved lossless PNG (${(blob.size / 1024).toFixed(1)} KB).`, "ok");
    } catch (err) {
      setExportStatus(`PNG export failed: ${String(err?.message || err)}`, "err");
    }
  });

  downloadWebpBtn?.addEventListener("click", async () => {
    const { active } = getExportPayload();
    if (!active) return;
    try {
      const q = clamp(Number(webpQualitySelect?.value ?? 1), 0.7, 1, 1);
      setExportStatus(`Encoding WebP (q=${Math.round(q * 100)}%)…`);
      await yieldToMain();
      const blob = await canvasToBlob(active.canvas, "image/webp", q);
      triggerDownloadBlob(blob, `upscale-lab-${active.key}-${state.outW}x${state.outH}.webp`);
      setExportStatus(`Saved WebP (${(blob.size / 1024).toFixed(1)} KB).`, "ok");
    } catch (err) {
      setExportStatus(`WebP export failed: ${String(err?.message || err)}`, "err");
    }
  });

  downloadJsonBtn?.addEventListener("click", async () => {
    const { active, reportJson } = getExportPayload();
    if (!active) return;
    await yieldToMain();
    const blob = new Blob([reportJson], { type: "application/json" });
    triggerDownloadBlob(blob, `upscale-lab-benchmark-${state.outW}x${state.outH}.json`);
    setExportStatus("Saved restoration benchmark .json report.", "ok");
  });

  copyJsonBtn?.addEventListener("click", async () => {
    const { reportJson } = getExportPayload();
    if (!navigator.clipboard?.writeText) {
      setExportStatus("Clipboard API unavailable in this browser — use Download Benchmark .JSON.", "err");
      return;
    }
    try {
      await navigator.clipboard.writeText(reportJson);
      setExportStatus("Copied restoration benchmark JSON to clipboard.", "ok");
    } catch (err) {
      setExportStatus(`Clipboard copy blocked: ${String(err?.message || err)}`, "err");
    }
  });

  // Upload, Drag-Drop, Paste, and PWA file_handlers
  imageFileInput?.addEventListener("change", () => {
    const file = imageFileInput.files?.[0];
    imageFileInput.value = "";
    if (file) void loadUploadedFile(file);
  });

  workspaceFrame?.addEventListener("dragover", (ev) => {
    ev.preventDefault();
    workspaceFrame.dataset.dropHover = "true";
  });
  workspaceFrame?.addEventListener("dragleave", (ev) => {
    if (!workspaceFrame.contains(ev.relatedTarget)) {
      delete workspaceFrame.dataset.dropHover;
    }
  });
  workspaceFrame?.addEventListener("drop", (ev) => {
    ev.preventDefault();
    delete workspaceFrame.dataset.dropHover;
    const file = ev.dataTransfer?.files?.[0];
    if (file && file.type.startsWith("image/")) {
      void loadUploadedFile(file);
    }
  });

  globalThis.addEventListener("paste", (ev) => {
    const item = Array.from(ev.clipboardData?.items || []).find(
      (it) => it.kind === "file" && it.type.startsWith("image/"),
    );
    const file = item?.getAsFile?.();
    if (file) {
      ev.preventDefault();
      void loadUploadedFile(file);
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
        setStatus(`Could not open launched image: ${String(err?.message || err)}`, "err");
      }
    });
  }

  // ── Shared createModelLoader (Literal Quoted modelIds) + createModelPack ──

  const apisrLoader = createModelLoader({
    mount: $("loader-apisr"),
    group: false,
    label: "Primary · 4× APISR GRL-GAN",
    model: {
      modelId: "Xenova/4x_APISR_GRL_GAN_generator-onnx",
      revision: APISR_REVISION,
      runtime: APISR_RUNTIME,
      dtype: APISR_DTYPE,
      sizeMB: APISR_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => apisrClient.load(onProgress),
    onReady: () => {
      state.ready.apisr = true;
      if (!state.busy && !getActiveNeuralResult()) {
        setStatus("4× APISR GRL-GAN (6.5 MB fp32, GPL-3.0) ready locally on CPU WASM. Click Run 4× APISR.", "ok");
      }
      syncControls();
    },
    onError: (err) => {
      state.ready.apisr = false;
      setStatus(`4× APISR load error: ${String(err?.message || err)}`, "err");
      syncControls();
    },
    dispose: () => apisrClient.dispose("4× APISR released from memory"),
    onDispose: () => {
      state.ready.apisr = false;
      syncControls();
    },
  });

  const esrganLoader = createModelLoader({
    mount: $("loader-esrgan"),
    group: false,
    label: "Companion · Real-ESRGAN x4plus",
    model: {
      modelId: "SceneWorks/real-esrgan-onnx",
      runtime: ESRGAN_RUNTIME,
      dtype: ESRGAN_DTYPE,
      sizeMB: ESRGAN_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => esrganClient.load(onProgress),
    onReady: () => {
      state.ready.esrgan = true;
      syncControls();
    },
    onError: (err) => {
      state.ready.esrgan = false;
      setStatus(`Real-ESRGAN load error: ${String(err?.message || err)}`, "err");
      syncControls();
    },
    dispose: () => esrganClient.dispose("Real-ESRGAN released from memory"),
    onDispose: () => {
      state.ready.esrgan = false;
      syncControls();
    },
  });

  const nafnetLoader = createModelLoader({
    mount: $("loader-nafnet"),
    group: false,
    label: "Pre-Stage · NAFNet Deblur",
    model: {
      modelId: "opencv/deblurring_nafnet",
      runtime: NAFNET_RUNTIME,
      dtype: NAFNET_DTYPE,
      sizeMB: NAFNET_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => nafnetClient.load(onProgress),
    onReady: () => {
      state.ready.nafnet = true;
      syncControls();
    },
    onError: (err) => {
      state.ready.nafnet = false;
      setStatus(`NAFNet load error: ${String(err?.message || err)}`, "err");
      syncControls();
    },
    dispose: () => nafnetClient.dispose("NAFNet released from memory"),
    onDispose: () => {
      state.ready.nafnet = false;
      syncControls();
    },
  });

  const scunetLoader = createModelLoader({
    mount: $("loader-scunet"),
    group: false,
    label: "Pre-Stage · SCUNet Denoise",
    model: {
      modelId: "Heliosoph/scunet-onnx",
      runtime: SCUNET_RUNTIME,
      dtype: SCUNET_DTYPE,
      sizeMB: SCUNET_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => scunetClient.load(onProgress),
    onReady: () => {
      state.ready.scunet = true;
      syncControls();
    },
    onError: (err) => {
      state.ready.scunet = false;
      setStatus(`SCUNet load error: ${String(err?.message || err)}`, "err");
      syncControls();
    },
    dispose: () => scunetClient.dispose("SCUNet released from memory"),
    onDispose: () => {
      state.ready.scunet = false;
      syncControls();
    },
  });

  loaders = {
    apisr: apisrLoader,
    esrgan: esrganLoader,
    nafnet: nafnetLoader,
    scunet: scunetLoader,
  };

  const packMount = dom.querySelector("[data-model-pack]");
  if (packMount && typeof createModelPack === "function") {
    modelPack = createModelPack({
      mount: packMount,
      loaders: [apisrLoader, esrganLoader, nafnetLoader, scunetLoader],
      title: `4× Upscale & Rescue Darkroom Pack (~${FULL_PACK_SIZE_MB} MB Full · 6.5 MB Primary APISR)`,
      description:
        "Download only 4× APISR (6.5 MB, GPL-3.0) from the primary CTA above, or download all 4 CPU WASM restoration models here into shared browser Cache Storage.",
      tuckIndividual: true,
    });
  }

  // Register WebMCP tools
  const webMcp = registerUpscaleLabWebMcpTools({
    getSnapshot: () => ({
      plateId: state.plateId,
      sourceLabel: state.sourceLabel,
      degradeMode: state.degradeMode,
      degradeStrength: state.degradeStrength,
      preStage: state.preStage,
      upscaler: state.upscaler,
      splitPct: state.splitPct,
      dimensions: { inW: state.inW, inH: state.inH, outW: state.outW, outH: state.outH },
      ready: { ...state.ready },
      metrics: getActiveNeuralResult()?.metrics || null,
      timings: { ...state.timings },
    }),
    applySettings: ({ plateId, degradeMode, preStage, upscaler, splitPct }) => {
      if (plateId && SAMPLE_PLATES.some((p) => p.id === plateId)) {
        void loadSamplePlate(plateId);
      }
      if (degradeMode && DEGRADATION_PRESETS.some((d) => d.id === degradeMode)) {
        state.degradeMode = degradeMode;
        rebuildWorkingBuffers();
      }
      if (preStage && PRE_STAGES.some((p) => p.id === preStage)) {
        state.preStage = preStage;
      }
      if (upscaler && UPSCALER_MODES.some((u) => u.id === upscaler)) {
        state.upscaler = upscaler;
      }
      if (Number.isFinite(Number(splitPct))) {
        state.splitPct = clampSplitPct(Number(splitPct));
      }
      syncControls();
      renderStage();
      return { ok: true, preStage: state.preStage, upscaler: state.upscaler, splitPct: state.splitPct };
    },
    exportBenchmark: () => {
      const { reportJson } = getExportPayload();
      return { reportJson };
    },
  });

  globalThis.addEventListener("pagehide", () => {
    webMcp.cleanup();
    shell.destroy?.();
    for (const c of Object.values(clients)) void c.dispose("Page unloaded");
  });

  renderPlateChips();
  updateCreditLine();
  syncControls();
  void loadSamplePlate(SAMPLE_PLATES[0].id);

  return { state, loaders, modelPack, runRescuePipeline };
}
