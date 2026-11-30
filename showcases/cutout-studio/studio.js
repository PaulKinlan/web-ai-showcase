// Interactive dual-worker controller & 4-layer HiDPI Canvas 2D parallax studio for
// /showcases/cutout-studio/ ("3D Parallax & Depth-Sandwiched Cutout Studio").
//
// Chains TWO existing local model workers with ZERO duplicate weights (shared Cache Storage):
//   Stage 1: ../../models/ormbg-background-removal/worker.js
//            (onnx-community/ormbg-ONNX, Apache-2.0, 44.3 MB WASM q8)
//   Stage 2: ../../models/depth-anything/worker.js
//            (onnx-community/depth-anything-v2-small, Apache-2.0, ~27 MB WASM q8 / ~50 MB WebGPU fp16)
//
// Zero DOM access at module top-level so Node unit tests can directly import and test
// OrmbgStageClient, DepthStageClient, loadUploadedImage, and export snapshot helpers cleanly.

import {
  analyzeCutoutAndDepth,
  BACKDROP_PRESETS,
  buildBokehMipLevels,
  clampNumber,
  composeDepthBokeh,
  computeEditorialTextLayout,
  computeParallaxOffsets,
  computeStageDimensions,
  DEPTH_MODEL_ID,
  DEPTH_WASM_SIZE_MB,
  DEPTH_WEBGPU_SIZE_MB,
  dilateAlphaEuclidean,
  formatLayerTelemetryJson,
  getPresetById,
  HEADLINE_PALETTES,
  MAX_STAGE_SIDE,
  ORMBG_DTYPE,
  ORMBG_MODEL_ID,
  ORMBG_SIZE_MB,
  resampleSingleChannel,
  sampleDepthColormap,
  STUDIO_PRESETS,
  validateImageDimensions,
  VIEW_MODES,
} from "./studio-core.mjs";

const ORMBG_WORKER_URL = new URL(
  "../../models/ormbg-background-removal/worker.js",
  import.meta.url,
);
const DEPTH_WORKER_URL = new URL("../../models/depth-anything/worker.js", import.meta.url);

export function closeBitmapSafe(bmp) {
  if (bmp && typeof bmp.close === "function") {
    try {
      bmp.close();
    } catch { /* ignore */ }
  }
}

function createDisposedError(message) {
  const err = new Error(message);
  err.code = "DISPOSED";
  return err;
}

export function isDisposedError(err) {
  return Boolean(err && err.code === "DISPOSED");
}

// ── Lifecycle-Safe FIFO-Serialized Local Worker Clients ─────────────────────────────────────────

export class OrmbgStageClient {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = "wasm";
    this.dtype = ORMBG_DTYPE;
    this.inputSize = 1024;
    this.onProgress = null;
    this.disposeSeq = 0;
    this._loading = false;
    this._loadWaiters = [];
    this._pending = new Map();
    this._running = false;
    this._runQueue = [];
    this._id = 0;
  }

  _ensureWorker() {
    if (this.worker) return this.worker;
    const worker = this._workerFactory
      ? this._workerFactory(ORMBG_WORKER_URL)
      : new Worker(ORMBG_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._terminateWorker(worker);
      this._rejectAll(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data, worker);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "ORMBG worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("ORMBG worker sent an unreadable message"));
    });

    this.worker = worker;
    return worker;
  }

  _terminateWorker(worker, { sendDispose = false } = {}) {
    if (this.worker === worker) {
      this.worker = null;
    }
    this.ready = false;
    this._loading = false;
    if (!worker) return;
    if (sendDispose) {
      try {
        worker.postMessage({ type: "dispose" });
      } catch { /* ignore */ }
    }
    try {
      worker.terminate();
    } catch { /* ignore */ }
  }

  _rejectAll(err) {
    this._running = false;

    const waiters = this._loadWaiters;
    this._loadWaiters = [];
    for (const w of waiters) w.reject(err);

    const pending = [...this._pending.values()];
    this._pending.clear();
    for (const p of pending) p.reject(err);

    const queued = this._runQueue;
    this._runQueue = [];
    for (const q of queued) q.reject(err);
  }

  _drainRunQueue() {
    while (!this._running && this._runQueue.length > 0) {
      const next = this._runQueue.shift();
      if (this.worker !== next.worker || !this.ready) {
        next.reject(createDisposedError("ORMBG was released before this matting pass started."));
        continue;
      }
      this._running = true;
      const id = ++this._id;
      this._pending.set(id, { resolve: next.resolve, reject: next.reject });
      try {
        next.worker.postMessage({ type: "segment", id, image: next.image });
      } catch (err) {
        this._pending.delete(id);
        this._running = false;
        next.reject(err instanceof Error ? err : new Error(String(err)));
      }
    }
  }

  _onMessage(msg, worker) {
    if (!msg) return;
    if (msg.type === "progress") {
      this.onProgress?.(msg.p);
    } else if (msg.type === "ready") {
      this.ready = true;
      this._loading = false;
      this.device = msg.device || "wasm";
      this.dtype = msg.dtype || ORMBG_DTYPE;
      this.inputSize = Number(msg.inputSize) || 1024;
      const info = {
        device: this.device,
        dtype: this.dtype,
        inputSize: this.inputSize,
        modelId: ORMBG_MODEL_ID,
      };
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      for (const w of waiters) w.resolve(info);
      this._drainRunQueue();
    } else if (msg.type === "result") {
      const p = msg.id != null ? this._pending.get(msg.id) : null;
      if (!p) {
        closeBitmapSafe(msg.cutout);
        return;
      }
      this._pending.delete(msg.id);
      this._running = false;
      const width = Number(msg.width) || 0;
      const height = Number(msg.height) || 0;
      const alpha = msg.alpha instanceof Uint8Array ? msg.alpha : new Uint8Array(msg.alpha || 0);
      const rgba = msg.rgba instanceof Uint8ClampedArray
        ? msg.rgba
        : msg.rgba
        ? new Uint8ClampedArray(msg.rgba)
        : null;
      p.resolve({
        width,
        height,
        rgba,
        alpha,
        cutout: msg.cutout || null,
        metrics: msg.metrics || null,
        ms: Number(msg.ms) || 0,
        device: msg.device || this.device,
        dtype: msg.dtype || this.dtype,
      });
      this._drainRunQueue();
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "ORMBG matting failed");
      if (msg.id != null && this._pending.has(msg.id)) {
        const p = this._pending.get(msg.id);
        this._pending.delete(msg.id);
        this._running = false;
        p.reject(err);
        this._drainRunQueue();
      } else {
        // Load-phase or unattributed error: terminate so createModelLoader Retry spawns clean
        this._terminateWorker(worker);
        this._rejectAll(err);
      }
    }
  }

  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) {
      return Promise.resolve({
        device: this.device,
        dtype: this.dtype,
        inputSize: this.inputSize,
        modelId: ORMBG_MODEL_ID,
      });
    }
    const worker = this._ensureWorker();
    const shouldPost = !this._loading;
    this._loading = true;
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (shouldPost) {
        try {
          worker.postMessage({ type: "load" });
        } catch (err) {
          this._terminateWorker(worker);
          this._rejectAll(err instanceof Error ? err : new Error(String(err)));
        }
      }
    });
  }

  segment(image) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("ORMBG is not initialised yet."));
    }
    const worker = this.worker;
    return new Promise((resolve, reject) => {
      this._runQueue.push({ worker, image, resolve, reject });
      this._drainRunQueue();
    });
  }

  async dispose(reason = "ORMBG released from memory") {
    this.disposeSeq++;
    const w = this.worker;
    this._terminateWorker(w, { sendDispose: true });
    this._rejectAll(createDisposedError(reason));
  }
}

export class DepthStageClient {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = "wasm";
    this.dtype = "q8";
    this.onProgress = null;
    this.disposeSeq = 0;
    this._loading = false;
    this._loadWaiters = [];
    this._pending = new Map();
    this._running = false;
    this._runQueue = [];
    this._id = 0;
  }

  _ensureWorker() {
    if (this.worker) return this.worker;
    const worker = this._workerFactory
      ? this._workerFactory(DEPTH_WORKER_URL)
      : new Worker(DEPTH_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._terminateWorker(worker);
      this._rejectAll(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data, worker);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "Depth Anything v2 worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("Depth Anything v2 worker sent an unreadable message"));
    });

    this.worker = worker;
    return worker;
  }

  _terminateWorker(worker) {
    if (this.worker === worker) {
      this.worker = null;
    }
    this.ready = false;
    this._loading = false;
    if (!worker) return;
    try {
      worker.terminate();
    } catch { /* ignore */ }
  }

  _rejectAll(err) {
    this._running = false;

    const waiters = this._loadWaiters;
    this._loadWaiters = [];
    for (const w of waiters) w.reject(err);

    const pending = [...this._pending.values()];
    this._pending.clear();
    for (const p of pending) p.reject(err);

    const queued = this._runQueue;
    this._runQueue = [];
    for (const q of queued) q.reject(err);
  }

  _drainRunQueue() {
    while (!this._running && this._runQueue.length > 0) {
      const next = this._runQueue.shift();
      if (this.worker !== next.worker || !this.ready) {
        next.reject(
          createDisposedError("Depth Anything v2 was released before this pass started."),
        );
        continue;
      }
      this._running = true;
      const id = ++this._id;
      this._pending.set(id, { resolve: next.resolve, reject: next.reject });
      try {
        next.worker.postMessage({ type: "run", id, image: next.image, map: next.map });
      } catch (err) {
        this._pending.delete(id);
        this._running = false;
        next.reject(err instanceof Error ? err : new Error(String(err)));
      }
    }
  }

  _onMessage(msg, worker) {
    if (!msg) return;
    if (msg.type === "progress") {
      this.onProgress?.(msg.p);
    } else if (msg.type === "ready") {
      this.ready = true;
      this._loading = false;
      this.device = msg.device || "wasm";
      this.dtype = msg.dtype || (this.device === "webgpu" ? "fp16" : "q8");
      const info = {
        device: this.device,
        dtype: this.dtype,
        modelId: DEPTH_MODEL_ID,
      };
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      for (const w of waiters) w.resolve(info);
      this._drainRunQueue();
    } else if (msg.type === "result") {
      const p = msg.id != null ? this._pending.get(msg.id) : null;
      if (!p) {
        closeBitmapSafe(msg.bitmap);
        return;
      }
      this._pending.delete(msg.id);
      this._running = false;
      const depth = msg.depth instanceof Uint8Array ? msg.depth : new Uint8Array(msg.depth || 0);
      p.resolve({
        width: Number(msg.width) || 0,
        height: Number(msg.height) || 0,
        depth,
        bitmap: msg.bitmap || null,
        hist: Array.isArray(msg.hist) ? msg.hist : null,
        rawMin: msg.rawMin ?? null,
        rawMax: msg.rawMax ?? null,
        rawMean: msg.rawMean ?? null,
        rawDims: Array.isArray(msg.rawDims) ? msg.rawDims : null,
        ms: Number(msg.ms) || 0,
        device: msg.device || this.device,
        dtype: msg.dtype || this.dtype,
      });
      this._drainRunQueue();
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "Depth Anything v2 inference failed");
      if (msg.id != null && this._pending.has(msg.id)) {
        const p = this._pending.get(msg.id);
        this._pending.delete(msg.id);
        this._running = false;
        p.reject(err);
        this._drainRunQueue();
      } else {
        // Load-phase or unattributed error: terminate so createModelLoader Retry spawns clean
        this._terminateWorker(worker);
        this._rejectAll(err);
      }
    }
  }

  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) {
      return Promise.resolve({
        device: this.device,
        dtype: this.dtype,
        modelId: DEPTH_MODEL_ID,
      });
    }
    const worker = this._ensureWorker();
    const shouldPost = !this._loading;
    this._loading = true;
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (shouldPost) {
        try {
          worker.postMessage({ type: "load" });
        } catch (err) {
          this._terminateWorker(worker);
          this._rejectAll(err instanceof Error ? err : new Error(String(err)));
        }
      }
    });
  }

  estimate(image, map = null) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Depth Anything v2 is not initialised yet."));
    }
    const worker = this.worker;
    return new Promise((resolve, reject) => {
      this._runQueue.push({ worker, image, map, resolve, reject });
      this._drainRunQueue();
    });
  }

  async dispose(reason = "Depth Anything v2 released from memory") {
    this.disposeSeq++;
    const w = this.worker;
    this._terminateWorker(w);
    this._rejectAll(createDisposedError(reason));
  }
}

// ── Upload Decoding, White-Flattening & Snapshot-Safe Export Helpers ────────────────────────────

export function loadImageElement(src, { ImageCtor = Image } = {}) {
  return new Promise((resolve, reject) => {
    const img = new ImageCtor();
    img.decoding = "async";
    img.crossOrigin = "anonymous";
    img.onload = () => {
      try {
        validateImageDimensions(img.naturalWidth, img.naturalHeight);
        resolve(img);
      } catch (err) {
        reject(err);
      }
    };
    img.onerror = () => reject(new Error(`Could not decode image: ${String(src).slice(0, 80)}`));
    img.src = src;
  });
}

export function fileToDataUrl(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result));
    reader.onerror = () => reject(new Error("Could not read selected file"));
    reader.readAsDataURL(file);
  });
}

/**
 * Decode a local uploaded image file and flatten transparent PNG/WebP/SVG pixels onto opaque
 * white (rgb 255,255,255) before passing to ORMBG and Depth Anything v2. Rejects 0x0 images.
 */
export async function loadUploadedImage(
  file,
  {
    readDataUrl = fileToDataUrl,
    decodeImage = loadImageElement,
    createCanvas = () => document.createElement("canvas"),
  } = {},
) {
  const rawUrl = await readDataUrl(file);
  const rawImg = await decodeImage(rawUrl);
  const { width, height } = validateImageDimensions(rawImg.naturalWidth, rawImg.naturalHeight);

  const offscreen = createCanvas();
  offscreen.width = width;
  offscreen.height = height;
  const ctx = offscreen.getContext("2d");
  ctx.fillStyle = "rgb(255 255 255)";
  ctx.fillRect(0, 0, width, height);
  ctx.drawImage(rawImg, 0, 0, width, height);
  const dataUrl = offscreen.toDataURL("image/png");
  const img = await decodeImage(dataUrl);
  return { dataUrl, img, width, height };
}

/**
 * Capture immutable export metadata BEFORE awaiting asynchronous PNG blob encoding so switching
 * presets or releasing a model mid-encode never crashes or stamps the wrong filename/dimensions.
 */
export function captureExportSnapshot({ id, label, mode, width, height, suffix }) {
  const safeId = String(id || "photo").replace(/[^a-z0-9_-]+/gi, "-").replace(/^-|-$/g, "") ||
    "photo";
  const safeSuffix = String(suffix || mode || "poster").replace(/[^a-z0-9_-]+/gi, "-");
  return Object.freeze({
    id: safeId,
    label: String(label || safeId),
    mode: String(mode || "poster"),
    width: Math.max(1, Math.round(Number(width) || 1)),
    height: Math.max(1, Math.round(Number(height) || 1)),
    filename: `cutout-studio-${safeId}-${safeSuffix}.png`,
  });
}

export function canvasToPngBlob(canvas) {
  return new Promise((resolve, reject) => {
    if (!canvas || typeof canvas.toBlob !== "function") {
      reject(new Error("Canvas PNG encoding is unavailable in this browser."));
      return;
    }
    canvas.toBlob((blob) => {
      if (!blob) {
        reject(new Error("Canvas PNG encoding returned an empty blob."));
        return;
      }
      resolve(blob);
    }, "image/png");
  });
}

/**
 * Encode an already-rendered canvas to PNG using a pre-captured immutable snapshot so mid-encode
 * state changes in the parent studio never mutate export filename, dimensions, or download handoff.
 */
export async function exportCanvasPngWithSnapshot(
  canvas,
  snapshotInput,
  { encodePng = canvasToPngBlob, deliver = triggerBlobDownload } = {},
) {
  const snap = captureExportSnapshot(snapshotInput);
  const blob = await encodePng(canvas);
  deliver(blob, snap.filename);
  return snap;
}

const activeDownloadUrls = new Map();

function triggerBlobDownload(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.append(a);
  a.click();
  a.remove();
  const timerId = setTimeout(() => {
    activeDownloadUrls.delete(url);
    URL.revokeObjectURL(url);
  }, 4000);
  activeDownloadUrls.set(url, timerId);
}

function downloadTextFile(filename, text, mime) {
  triggerBlobDownload(new Blob([text], { type: mime }), filename);
}

function revokeAllDownloadUrls() {
  for (const [url, timerId] of activeDownloadUrls) {
    clearTimeout(timerId);
    URL.revokeObjectURL(url);
  }
  activeDownloadUrls.clear();
}

async function detectDepthRuntimeSpec() {
  if (typeof navigator !== "undefined" && "gpu" in navigator) {
    try {
      const adapter = await navigator.gpu.requestAdapter();
      if (adapter) {
        return { device: "webgpu", dtype: "fp16", sizeMB: DEPTH_WEBGPU_SIZE_MB };
      }
    } catch { /* fall back cleanly to WASM q8 */ }
  }
  return { device: "wasm", dtype: "q8", sizeMB: DEPTH_WASM_SIZE_MB };
}

function resolveDesignTokens() {
  const cs = getComputedStyle(document.documentElement);
  const get = (name, fallback) => cs.getPropertyValue(name).trim() || fallback;
  return {
    color: get("--color", "rgb(25 24 22)"),
    background: get("--background", "rgb(249 248 244)"),
    bgSecondary: get("--bg-secondary", "rgb(242 239 232)"),
    bgRaised: get("--bg-raised", "rgb(255 255 255)"),
    border: get("--border", "rgb(226 221 211)"),
    borderStrong: get("--border-strong", "rgb(133 126 116)"),
    muted: get("--muted", "rgb(87 83 78)"),
    accent: get("--accent", "rgb(63 53 232)"),
    accentHover: get("--accent-hover", "rgb(49 40 204)"),
    accentInk: get("--accent-ink", "rgb(255 255 255)"),
    good: get("--good", "rgb(21 108 50)"),
    warn: get("--warn", "rgb(138 90 0)"),
    bad: get("--bad", "rgb(180 35 24)"),
    fontDisplay: get("--font-display", "Georgia, serif"),
    fontBody: get("--font-body", "system-ui, sans-serif"),
    fontMono: get("--font-mono", "ui-monospace, monospace"),
  };
}

function resolveTokenValue(tokens, tokenName, { isDark = false, paletteId = null } = {}) {
  // Keep "Alabaster Paper" bright paper ink and "Editorial Ink" deep ink on photos across both
  // light & dark system color schemes strictly by swapping between public/styles.css tokens.
  if (
    isDark && paletteId === "paper" && (tokenName === "--bg-raised" || tokenName === "--background")
  ) {
    return tokens.color;
  }
  if (isDark && paletteId === "ink" && tokenName === "--color") {
    return tokens.background;
  }
  const map = {
    "--color": tokens.color,
    "--background": tokens.background,
    "--bg-secondary": tokens.bgSecondary,
    "--bg-raised": tokens.bgRaised,
    "--border": tokens.border,
    "--border-strong": tokens.borderStrong,
    "--muted": tokens.muted,
    "--accent": tokens.accent,
    "--accent-hover": tokens.accentHover,
    "--accent-ink": tokens.accentInk,
    "--good": tokens.good,
    "--warn": tokens.warn,
    "--bad": tokens.bad,
  };
  return map[tokenName] || tokens.bgRaised;
}

function parseCssColorToRgb(cssColor) {
  const s = String(cssColor || "").trim();
  const hex3 = s.match(/^#([0-9a-f]{3})$/i);
  if (hex3) {
    const h = hex3[1];
    return [parseInt(h[0] + h[0], 16), parseInt(h[1] + h[1], 16), parseInt(h[2] + h[2], 16)];
  }
  const hex6 = s.match(/^#([0-9a-f]{6})$/i);
  if (hex6) {
    const h = hex6[1];
    return [parseInt(h.slice(0, 2), 16), parseInt(h.slice(2, 4), 16), parseInt(h.slice(4, 6), 16)];
  }
  const rgb = s.match(/rgba?\(\s*([\d.]+)[\s,]+([\d.]+)[\s,]+([\d.]+)/i);
  if (rgb) {
    return [Math.round(Number(rgb[1])), Math.round(Number(rgb[2])), Math.round(Number(rgb[3]))];
  }
  return [255, 255, 255];
}

function paintCheckerboard(ctx, w, h, tokens, cell = 16) {
  ctx.fillStyle = tokens.bgRaised;
  ctx.fillRect(0, 0, w, h);
  ctx.fillStyle = tokens.bgSecondary;
  for (let y = 0; y < h; y += cell) {
    const shift = ((y / cell) & 1) ? cell : 0;
    for (let x = shift; x < w; x += cell * 2) {
      ctx.fillRect(x, y, cell, cell);
    }
  }
}

// ── Main Interactive Studio Controller ──────────────────────────────────────────────────────────

export async function initCutoutStudio({ createModelLoader, createModelPack = null }) {
  const $ = (id) => document.getElementById(id);

  const stageFrame = $("stageFrame");
  const stageCanvas = $("stageCanvas");
  const stageCtx = stageCanvas.getContext("2d", { willReadFrequently: true });
  const presetStrip = $("presetStrip");
  const modeBar = $("modeBar");
  const backdropBar = $("backdropBar");
  const paletteBar = $("paletteBar");

  const runBothBtn = $("runBothBtn");
  const runOrmbgBtn = $("runOrmbgBtn");
  const runDepthBtn = $("runDepthBtn");
  const uploadBtn = $("uploadBtn");
  const fileInput = $("fileInput");
  const freezeTiltBtn = $("freezeTiltBtn");
  const resetTiltBtn = $("resetTiltBtn");

  const headlineInput = $("headlineInput");
  const kickerInput = $("kickerInput");
  const parallaxInput = $("parallaxInput");
  const parallaxOut = $("parallaxOut");
  const bokehInput = $("bokehInput");
  const bokehOut = $("bokehOut");
  const focusInput = $("focusInput");
  const focusOut = $("focusOut");
  const autoFocusBtn = $("autoFocusBtn");
  const borderInput = $("borderInput");
  const borderOut = $("borderOut");
  const inspectorSplitRow = $("inspectorSplitRow");
  const inspectorSplitInput = $("inspectorSplitInput");
  const inspectorSplitOut = $("inspectorSplitOut");

  const dlPosterBtn = $("dlPosterBtn");
  const dlCutoutBtn = $("dlCutoutBtn");
  const dlJsonBtn = $("dlJsonBtn");

  const stageStatus = $("stageStatus");
  const studioProgress = $("studioProgress");
  const sourceCaption = $("sourceCaption");
  const stageHint = $("stageHint");
  const tiltReadout = $("tiltReadout");
  const planeBgEl = $("planeBgState");
  const planeMidEl = $("planeMidState");
  const planeFgEl = $("planeFgState");
  const alphaHistoEl = $("alphaHisto");
  const depthHistoEl = $("depthHisto");

  const mStages = $("mStages");
  const mFgSolid = $("mFgSolid");
  const mSoftEdge = $("mSoftEdge");
  const mDepthSep = $("mDepthSep");
  const mFgBgDepth = $("mFgBgDepth");
  const mLatency = $("mLatency");
  const depthSlotTitle = $("depthSlotTitle");

  const ormbgClient = new OrmbgStageClient();
  const depthClient = new DepthStageClient();

  const prefersReducedMotion = () =>
    typeof window !== "undefined" &&
    Boolean(window.matchMedia?.("(prefers-reduced-motion: reduce)").matches);

  // Lifecycle & pipeline state
  let ormbgReady = false;
  let depthReady = false;
  let ormbgBusy = false;
  let depthBusy = false;
  let ormbgLoading = false;
  let depthLoading = false;
  let packBusy = false;
  let sampleSeq = 0;
  let runSeq = 0;
  let pendingReadyRerun = false;
  let depthSpec = { device: "wasm", dtype: "q8", sizeMB: DEPTH_WASM_SIZE_MB };
  let ormbgLoader = null;
  let depthLoader = null;
  let packBar = null;

  // Active photo + cached neural outputs at stage dimensions (stageW x stageH)
  let currentSource = null; // { id, label, imageArg, img, naturalWidth, naturalHeight, stageW, stageH, isUpload, caption, defaultTextY }
  let sourceCanvas = document.createElement("canvas");
  let sourceRgba = null; // Uint8ClampedArray (stageW * stageH * 4)

  let stage1Result = null; // { alpha, cutoutCanvas, naturalWidth, naturalHeight, naturalCutout, naturalRgba, ms, device, dtype }
  let stage2Result = null; // { depth, rawMeta, ms, device, dtype }
  let diagnostics = null;

  // Cached optical layers (recomputed lazily on slider/stage change -> 60fps 0ms tilt!)
  let bokehMipCache = null; // { key, levels }
  let bokehCanvas = document.createElement("canvas");
  let bokehDirty = true;

  let stickerCanvas = document.createElement("canvas");
  let stickerCacheKey = "";

  let matteVizCanvas = document.createElement("canvas");
  let depthVizCanvas = document.createElement("canvas");

  // Creative studio controls
  let viewMode = "poster";
  let backdrop = "original-bokeh";
  let headlinePaletteId = STUDIO_PRESETS[0].defaultPalette;
  let headlineText = STUDIO_PRESETS[0].defaultHeadline;
  let kickerText = STUDIO_PRESETS[0].defaultKicker;
  let textVerticalBias = STUDIO_PRESETS[0].defaultTextY;
  let parallaxStrength = 0.7;
  let bokehRadius = 14;
  let focusDepth = 195;
  let stickerBorderPx = 0;
  let autoStickerBorderApplied = false;
  let inspectorSplitPct = 50;
  let focusReticle = null; // { nx, ny, depth }

  // Tilt physics (honors prefers-reduced-motion cleanly)
  let tiltFrozen = prefersReducedMotion();
  let tiltX = 0;
  let tiltY = 0;
  let targetTiltX = 0;
  let targetTiltY = 0;
  let tiltRaf = null;
  let pulseRaf = null;
  let pulseStartAt = 0;
  let activeRunBanner = "";

  const anyBusy = () => ormbgBusy || depthBusy;
  const anyTransferring = () => packBusy || ormbgLoading || depthLoading;
  const totalPackMB = () => Math.round(ORMBG_SIZE_MB + depthSpec.sizeMB);

  function setStudioProgress(ratio, indeterminate = false) {
    if (!studioProgress) return;
    if (ratio == null && !indeterminate) {
      studioProgress.hidden = true;
      studioProgress.value = 0;
      return;
    }
    studioProgress.hidden = false;
    if (indeterminate) {
      studioProgress.removeAttribute("value");
    } else {
      studioProgress.max = 100;
      studioProgress.value = Math.max(1, Math.min(100, Math.round(ratio * 100)));
    }
  }

  async function waitUntilSettled(target) {
    if (!target || target.getSnapshot?.().state !== "checking") return;
    await new Promise((resolve) => {
      const timer = setTimeout(() => {
        unsub?.();
        resolve();
      }, 3000);
      const unsub = target.subscribe?.((s) => {
        if (s.state !== "checking") {
          clearTimeout(timer);
          unsub?.();
          resolve();
        }
      });
    });
  }

  function setStatus(text, cls = "") {
    stageStatus.textContent = text;
    stageStatus.className = cls ? `status ${cls}` : "status";
  }

  // Seed 16-bar alpha & depth histograms once via safe DOM APIs (zero innerHTML)
  const alphaBars = [];
  const depthBars = [];
  for (let i = 0; i < 16; i++) {
    const ab = document.createElement("span");
    ab.className = "cs-histo-bar " + (i <= 1 ? "is-bg" : i >= 14 ? "is-fg" : "is-edge");
    alphaHistoEl.append(ab);
    alphaBars.push(ab);

    const db = document.createElement("span");
    db.className = "cs-histo-bar is-depth";
    depthHistoEl.append(db);
    depthBars.push(db);
  }

  function clearStage1Result() {
    if (stage1Result?.naturalCutout) closeBitmapSafe(stage1Result.naturalCutout);
    stage1Result = null;
    stickerCacheKey = "";
    bokehMipCache = null;
    bokehDirty = true;
  }

  function clearStage2Result() {
    stage2Result = null;
    focusReticle = null;
    bokehDirty = true;
  }

  function syncTiltControls() {
    freezeTiltBtn.setAttribute("aria-checked", String(tiltFrozen));
    freezeTiltBtn.classList.toggle("active", tiltFrozen);
    freezeTiltBtn.textContent = tiltFrozen ? "Tilt Frozen (Enable)" : "Freeze Tilt";
    stageCanvas.dataset.frozen = String(tiltFrozen);
    if (tiltReadout) {
      tiltReadout.textContent = tiltFrozen
        ? "Tilt frozen"
        : `Parallax ${Math.round(tiltX * 100)}%, ${Math.round(tiltY * 100)}%`;
    }
  }

  function syncControls() {
    const busy = anyBusy();
    const transferring = anyTransferring();
    const oUp = ormbgReady && ormbgClient.ready;
    const dUp = depthReady && depthClient.ready;
    const hasSrc = Boolean(currentSource);

    if (transferring) {
      runBothBtn.disabled = true;
      runBothBtn.textContent = "Downloading models…";
      runOrmbgBtn.disabled = true;
      runOrmbgBtn.textContent = "Downloading…";
      runDepthBtn.disabled = true;
      runDepthBtn.textContent = "Downloading…";
    } else {
      runBothBtn.disabled = busy || !hasSrc;
      runBothBtn.textContent = oUp && dUp
        ? "Cutout + Depth"
        : `Download & Build (~${totalPackMB()} MB)`;

      runOrmbgBtn.disabled = busy || !hasSrc;
      runOrmbgBtn.textContent = oUp ? "Cutout Only" : `Download Cutout (~${ORMBG_SIZE_MB} MB)`;

      runDepthBtn.disabled = busy || !hasSrc;
      runDepthBtn.textContent = dUp ? "Depth Only" : `Download Depth (~${depthSpec.sizeMB} MB)`;
    }

    // Disable file input & upload trigger while inference is active to prevent upload races
    fileInput.disabled = busy;
    if (uploadBtn) {
      uploadBtn.setAttribute("aria-disabled", String(busy));
      if ("disabled" in uploadBtn) uploadBtn.disabled = busy;
    }

    const hasAnyResult = Boolean(stage1Result || stage2Result);
    dlPosterBtn.disabled = !hasSrc || busy;
    dlCutoutBtn.disabled = !stage1Result || busy;
    dlJsonBtn.disabled = !hasSrc || !hasAnyResult || busy;
    autoFocusBtn.disabled = !stage2Result;
    inspectorSplitRow.hidden = viewMode !== "inspector";

    parallaxOut.textContent = `${Math.round(parallaxStrength * 100)}%`;
    bokehOut.textContent = `${bokehRadius} px`;
    focusOut.textContent = `${focusDepth} / 255`;
    borderOut.textContent = `${stickerBorderPx} px`;
    inspectorSplitOut.textContent = `${inspectorSplitPct}%`;

    syncTiltControls();
  }

  // ── Cached Optical Layer Builders ─────────────────────────────────────────────────────────────

  function rebuildMatteVizCanvas() {
    if (!currentSource || !stage1Result?.alpha) return;
    const { stageW: w, stageH: h } = currentSource;
    matteVizCanvas.width = w;
    matteVizCanvas.height = h;
    const ctx = matteVizCanvas.getContext("2d");
    const imgData = ctx.createImageData(w, h);
    const px = imgData.data;
    const alpha = stage1Result.alpha;
    for (let i = 0; i < w * h; i++) {
      const a = alpha[i];
      const o = i * 4;
      if (a > 25 && a < 230) {
        // Highlight fine soft-edge transition pixels (hair/whiskers) in vivid indigo-blue
        px[o] = 74;
        px[o + 1] = 104;
        px[o + 2] = 248;
        px[o + 3] = 255;
      } else if (a >= 230) {
        px[o] = 246;
        px[o + 1] = 244;
        px[o + 2] = 238;
        px[o + 3] = 255;
      } else {
        px[o] = 24;
        px[o + 1] = 23;
        px[o + 2] = 21;
        px[o + 3] = 255;
      }
    }
    ctx.putImageData(imgData, 0, 0);
  }

  function rebuildDepthVizCanvas() {
    if (!currentSource || !stage2Result?.depth) return;
    const { stageW: w, stageH: h } = currentSource;
    depthVizCanvas.width = w;
    depthVizCanvas.height = h;
    const ctx = depthVizCanvas.getContext("2d");
    const imgData = ctx.createImageData(w, h);
    const px = imgData.data;
    const depth = stage2Result.depth;
    for (let i = 0; i < w * h; i++) {
      const [r, g, b] = sampleDepthColormap(depth[i] / 255, "turbo");
      const o = i * 4;
      px[o] = r;
      px[o + 1] = g;
      px[o + 2] = b;
      px[o + 3] = 255;
    }
    ctx.putImageData(imgData, 0, 0);
  }

  function ensureBokehCanvas() {
    if (!currentSource || !sourceRgba) return;
    if (!bokehDirty) return;
    bokehDirty = false;

    const { stageW: w, stageH: h } = currentSource;
    bokehCanvas.width = w;
    bokehCanvas.height = h;
    const ctx = bokehCanvas.getContext("2d");

    if (!stage2Result?.depth || bokehRadius <= 0) {
      ctx.drawImage(sourceCanvas, 0, 0, w, h);
      return;
    }

    const alpha = stage1Result?.alpha || null;
    const mipKey = `${currentSource.id}:${w}x${h}:r${bokehRadius}:m${alpha ? 1 : 0}`;
    if (!bokehMipCache || bokehMipCache.key !== mipKey) {
      const built = buildBokehMipLevels(sourceRgba, w, h, bokehRadius, { alpha });
      bokehMipCache = { key: mipKey, levels: built.levels };
    }

    const composited = composeDepthBokeh(sourceRgba, stage2Result.depth, w, h, {
      focusDepth,
      blurRadius: bokehRadius,
      focusBand: 24,
      falloff: 92,
      alpha,
      mipLevels: bokehMipCache.levels,
    });
    ctx.putImageData(new ImageData(composited, w, h), 0, 0);
  }

  function ensureStickerCanvas(tokens) {
    if (!currentSource || !stage1Result?.alpha || !stage1Result?.cutoutCanvas) return null;
    const effectiveBorder = viewMode === "sticker" ? Math.max(8, stickerBorderPx) : stickerBorderPx;
    if (effectiveBorder <= 0) return stage1Result.cutoutCanvas;

    const isDark = Boolean(window.matchMedia?.("(prefers-color-scheme: dark)").matches);
    const borderCss = isDark ? tokens.color : tokens.bgRaised;
    const cacheKey = `${currentSource.id}:${effectiveBorder}:${borderCss}`;
    if (stickerCacheKey === cacheKey) return stickerCanvas;

    const { stageW: w, stageH: h } = currentSource;
    const pad = Math.ceil(effectiveBorder + 4);
    const dilated = dilateAlphaEuclidean(stage1Result.alpha, w, h, effectiveBorder);
    const [br, bg, bb] = parseCssColorToRgb(borderCss);

    stickerCanvas.width = w;
    stickerCanvas.height = h;
    const ctx = stickerCanvas.getContext("2d");
    const imgData = ctx.createImageData(w, h);
    const px = imgData.data;
    for (let i = 0; i < w * h; i++) {
      const a = dilated[i];
      if (a > 0) {
        const o = i * 4;
        px[o] = br;
        px[o + 1] = bg;
        px[o + 2] = bb;
        px[o + 3] = a;
      }
    }
    ctx.putImageData(imgData, 0, 0);
    // Composite crisp antialiased cutout directly over Euclidean vinyl border
    ctx.drawImage(stage1Result.cutoutCanvas, 0, 0, w, h);
    void pad;
    stickerCacheKey = cacheKey;
    return stickerCanvas;
  }

  // ── 4-Layer Optical Stage Renderer ────────────────────────────────────────────────────────────

  function paintBackdropPlane(ctx, w, h, bgOffset, tokens, { forExport = false } = {}) {
    ctx.save();
    if (backdrop === "transparent") {
      if (!forExport) {
        paintCheckerboard(ctx, w, h, tokens, 16);
      }
      ctx.restore();
      return;
    }

    if (backdrop === "warm-paper") {
      const grad = ctx.createLinearGradient(0, 0, w, h);
      grad.addColorStop(0, tokens.background);
      grad.addColorStop(1, tokens.bgSecondary);
      ctx.fillStyle = grad;
      ctx.fillRect(0, 0, w, h);
      // Subtle editorial halftone grid reacting to background parallax
      ctx.translate(w / 2 + bgOffset.dx, h / 2 + bgOffset.dy);
      ctx.scale(bgOffset.scale, bgOffset.scale);
      ctx.translate(-w / 2, -h / 2);
      ctx.fillStyle = tokens.border;
      ctx.globalAlpha = 0.5;
      const step = 28;
      for (let y = step / 2; y < h; y += step) {
        for (let x = step / 2; x < w; x += step) {
          ctx.beginPath();
          ctx.arc(x, y, 1.3, 0, Math.PI * 2);
          ctx.fill();
        }
      }
      ctx.restore();
      return;
    }

    if (backdrop === "studio-indigo") {
      const grad = ctx.createRadialGradient(
        w * 0.5 + bgOffset.dx * 1.4,
        h * 0.42 + bgOffset.dy * 1.4,
        Math.min(w, h) * 0.08,
        w * 0.5,
        h * 0.5,
        Math.max(w, h) * 0.85,
      );
      grad.addColorStop(0, tokens.accent);
      grad.addColorStop(1, tokens.accentHover);
      ctx.fillStyle = grad;
      ctx.fillRect(0, 0, w, h);
      ctx.restore();
      return;
    }

    if (backdrop === "nocturne-dark") {
      const grad = ctx.createRadialGradient(
        w * 0.5 + bgOffset.dx * 1.5,
        h * 0.38 + bgOffset.dy * 1.5,
        Math.min(w, h) * 0.05,
        w * 0.5,
        h * 0.5,
        Math.max(w, h) * 0.85,
      );
      grad.addColorStop(0, "rgb(46 43 58)");
      grad.addColorStop(1, "rgb(17 16 20)");
      ctx.fillStyle = grad;
      ctx.fillRect(0, 0, w, h);
      ctx.restore();
      return;
    }

    // Default: "original-bokeh" (real depth-guided synthetic bokeh when Depth v2 is ready)
    ensureBokehCanvas();
    ctx.translate(w / 2 + bgOffset.dx, h / 2 + bgOffset.dy);
    ctx.scale(bgOffset.scale, bgOffset.scale);
    ctx.translate(-w / 2, -h / 2);
    ctx.drawImage(bokehCanvas, 0, 0, w, h);

    // Subtle editorial top vignette in Poster mode so light headlines stay high-contrast
    if (viewMode === "poster") {
      const vig = ctx.createLinearGradient(0, 0, 0, h * 0.52);
      vig.addColorStop(0, "rgba(15, 14, 18, 0.34)");
      vig.addColorStop(1, "rgba(15, 14, 18, 0)");
      ctx.fillStyle = vig;
      ctx.fillRect(0, 0, w, h * 0.52);
    }
    ctx.restore();
  }

  function paintSandwichedTypography(ctx, w, h, midOffset, tokens) {
    const palette = HEADLINE_PALETTES.find((p) => p.id === headlinePaletteId) ||
      HEADLINE_PALETTES[0];
    const isDark = Boolean(window.matchMedia?.("(prefers-color-scheme: dark)").matches);
    const fillCol = resolveTokenValue(tokens, palette.fillToken, { isDark, paletteId: palette.id });
    const frameCol = resolveTokenValue(tokens, palette.frameToken, {
      isDark,
      paletteId: palette.id,
    });
    const kickerCol = resolveTokenValue(tokens, palette.kickerToken, {
      isDark,
      paletteId: palette.id,
    });

    const layout = computeEditorialTextLayout(headlineText, kickerText, w, h, {
      verticalBias: textVerticalBias,
      bbox: diagnostics?.bbox || null,
    });

    ctx.save();
    ctx.translate(w / 2 + midOffset.dx, h / 2 + midOffset.dy);
    ctx.scale(midOffset.scale, midOffset.scale);
    ctx.translate(-w / 2, -h / 2);

    // Subtle geometric editorial framing border & corner registration marks
    const inset = layout.frameInset;
    ctx.strokeStyle = frameCol;
    ctx.globalAlpha = 0.42;
    ctx.lineWidth = Math.max(1.2, Math.min(w, h) * 0.0022);
    ctx.strokeRect(inset, inset, w - inset * 2, h - inset * 2);

    // Editorial kicker banner
    if (layout.kicker) {
      ctx.globalAlpha = 0.92;
      ctx.fillStyle = kickerCol;
      ctx.font = `600 ${layout.kickerSize}px ${tokens.fontMono}`;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.shadowColor = "rgba(12, 12, 16, 0.42)";
      ctx.shadowBlur = 10;
      ctx.shadowOffsetY = 2;
      ctx.fillText(layout.kicker, layout.centerX, layout.kickerY, w - inset * 3);
    }

    // Hero depth-sandwiched masthead headline (tucked BEHIND ORMBG subject!)
    if (layout.headline) {
      ctx.globalAlpha = 0.96;
      ctx.fillStyle = fillCol;
      ctx.font = `700 ${layout.fontSize}px ${tokens.fontDisplay}`;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.shadowColor = "rgba(10, 10, 16, 0.38)";
      ctx.shadowBlur = Math.round(layout.fontSize * 0.16);
      ctx.shadowOffsetY = Math.round(layout.fontSize * 0.04);
      ctx.fillText(layout.headline, layout.centerX, layout.headlineY, w - inset * 2.2);
    }

    ctx.restore();
  }

  function paintForegroundCutout(ctx, w, h, fgOffset, tokens) {
    if (!stage1Result?.cutoutCanvas) return;
    const fgDrawable = ensureStickerCanvas(tokens) || stage1Result.cutoutCanvas;
    const isSticker = viewMode === "sticker";

    ctx.save();
    ctx.translate(w / 2 + fgOffset.dx, h / 2 + fgOffset.dy);
    ctx.scale(fgOffset.scale, fgOffset.scale);
    ctx.translate(-w / 2, -h / 2);

    // Soft tilt-tracked optical drop shadow so subject visibly floats in front of Layer 2
    ctx.shadowColor = isSticker ? "rgba(14, 13, 18, 0.42)" : "rgba(10, 10, 16, 0.34)";
    ctx.shadowBlur = isSticker ? 26 : 20;
    ctx.shadowOffsetX = fgOffset.shadowDx;
    ctx.shadowOffsetY = fgOffset.shadowDy;
    ctx.drawImage(fgDrawable, 0, 0, w, h);

    // Clear shadow for subtle tactile specular sheen in Die-Cut Sticker mode
    ctx.shadowColor = "transparent";
    ctx.shadowBlur = 0;
    if (isSticker) {
      ctx.save();
      ctx.globalCompositeOperation = "source-atop";
      const gx = w * (0.5 + tiltX * 0.38);
      const gy = h * (0.45 + tiltY * 0.38);
      const sheen = ctx.createLinearGradient(
        gx - w * 0.35,
        gy - h * 0.35,
        gx + w * 0.35,
        gy + h * 0.35,
      );
      sheen.addColorStop(0, "rgba(255, 255, 255, 0)");
      sheen.addColorStop(0.46, "rgba(255, 255, 255, 0.14)");
      sheen.addColorStop(0.54, "rgba(255, 255, 255, 0.04)");
      sheen.addColorStop(1, "rgba(255, 255, 255, 0)");
      ctx.fillStyle = sheen;
      ctx.fillRect(0, 0, w, h);
      ctx.restore();
    }

    ctx.restore();
  }

  function paintCompositeScene(ctx, w, h, tokens, { forExport = false, forceMode = null } = {}) {
    const activeMode = forceMode || viewMode;
    const offsets = computeParallaxOffsets({
      tiltX,
      tiltY,
      strength: parallaxStrength,
      width: w,
      height: h,
      depthSeparation: diagnostics?.depthSeparation ?? null,
      frozen: tiltFrozen,
    });

    // Layer 1: Background plane (depth-guided synthetic bokeh or studio backdrop)
    paintBackdropPlane(ctx, w, h, offsets.bg, tokens, { forExport });

    // Layer 2: Depth-sandwiched editorial typography (Poster mode — tucked BEHIND cutout!)
    if (activeMode === "poster") {
      paintSandwichedTypography(ctx, w, h, offsets.mid, tokens);
    }

    // Layer 3: Crisp ORMBG foreground cutout (+ optional Euclidean vinyl sticker outline)
    if (
      stage1Result &&
      (activeMode === "poster" || activeMode === "sticker" || activeMode === "bokeh")
    ) {
      paintForegroundCutout(ctx, w, h, offsets.fg, tokens);
    }
  }

  function paintPill(ctx, x, y, text, tokens, { accent = false, maxWidth = 300 } = {}) {
    const fontSize = Math.max(11, Math.min(13, Math.round(stageCanvas.width * 0.0155)));
    ctx.save();
    ctx.font = `600 ${fontSize}px ${tokens.fontMono}`;
    const padX = 10;
    const h = Math.max(24, fontSize + 12);
    const measured = ctx.measureText(text).width;
    const pillW = Math.min(maxWidth, measured + padX * 2);
    ctx.fillStyle = accent ? tokens.accent : "rgba(18, 17, 22, 0.82)";
    ctx.beginPath();
    ctx.roundRect(x, y, pillW, h, 7);
    ctx.fill();
    ctx.strokeStyle = accent ? tokens.accentInk : "rgba(255, 255, 255, 0.18)";
    ctx.globalAlpha = accent ? 0.25 : 1;
    ctx.lineWidth = 1;
    ctx.stroke();
    ctx.globalAlpha = 1;
    ctx.fillStyle = accent ? tokens.accentInk : "rgb(249 248 244)";
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.fillText(text, x + padX, y + h / 2, pillW - padX * 2);
    ctx.restore();
    return { width: pillW, height: h };
  }

  function drawStage(now = 0) {
    if (!currentSource) return;
    const w = currentSource.stageW;
    const h = currentSource.stageH;
    if (stageCanvas.width !== w || stageCanvas.height !== h) {
      stageCanvas.width = w;
      stageCanvas.height = h;
    }

    const tokens = resolveDesignTokens();
    stageCtx.clearRect(0, 0, w, h);

    if (viewMode === "inspector") {
      // 3-way visual X-ray split: Matte | Depth | Final 3D Composite
      const splitRatio = clampNumber(inspectorSplitPct / 100, 0.15, 0.85, 0.5);
      const cut1 = Math.round(w * (splitRatio * 0.65));
      const cut2 = Math.round(w * (splitRatio + (1 - splitRatio) * 0.35));

      // Right region: Final 3D Depth-Sandwiched Composite
      stageCtx.save();
      paintCompositeScene(stageCtx, w, h, tokens, { forExport: false, forceMode: "poster" });
      stageCtx.restore();

      // Middle region: Depth Anything v2 Turbo Map
      stageCtx.save();
      stageCtx.beginPath();
      stageCtx.rect(cut1, 0, Math.max(0, cut2 - cut1), h);
      stageCtx.clip();
      if (stage2Result?.depth) {
        stageCtx.drawImage(depthVizCanvas, 0, 0, w, h);
      } else {
        stageCtx.drawImage(sourceCanvas, 0, 0, w, h);
        stageCtx.fillStyle = "rgba(18, 17, 22, 0.56)";
        stageCtx.fillRect(cut1, 0, Math.max(0, cut2 - cut1), h);
      }
      stageCtx.restore();

      // Left region: ORMBG Alpha / Soft-Edge Matte
      stageCtx.save();
      stageCtx.beginPath();
      stageCtx.rect(0, 0, cut1, h);
      stageCtx.clip();
      if (stage1Result?.alpha) {
        stageCtx.drawImage(matteVizCanvas, 0, 0, w, h);
      } else {
        stageCtx.drawImage(sourceCanvas, 0, 0, w, h);
        stageCtx.fillStyle = "rgba(18, 17, 22, 0.56)";
        stageCtx.fillRect(0, 0, cut1, h);
      }
      stageCtx.restore();

      // Crisp split divider hairlines
      stageCtx.save();
      stageCtx.strokeStyle = "rgba(255, 255, 255, 0.85)";
      stageCtx.lineWidth = 2;
      for (const cx of [cut1, cut2]) {
        stageCtx.beginPath();
        stageCtx.moveTo(cx, 0);
        stageCtx.lineTo(cx, h);
        stageCtx.stroke();
      }
      stageCtx.restore();

      // Collision-free column pills sized cleanly inside each band
      const band1W = Math.max(0, cut1 - 16);
      const band2W = Math.max(0, cut2 - cut1 - 16);
      const band3W = Math.max(0, w - cut2 - 16);
      if (band1W >= 54) {
        paintPill(stageCtx, 8, 10, stage1Result ? "MATTE" : "NO MATTE", tokens, {
          maxWidth: band1W,
        });
      }
      if (band2W >= 54) {
        paintPill(stageCtx, cut1 + 8, 10, stage2Result ? "DEPTH" : "NO DEPTH", tokens, {
          maxWidth: band2W,
        });
      }
      if (band3W >= 54) {
        paintPill(stageCtx, cut2 + 8, 10, "3D POSTER", tokens, { accent: true, maxWidth: band3W });
      }
    } else {
      paintCompositeScene(stageCtx, w, h, tokens, { forExport: false });

      // Autofocus reticle in Synthetic Bokeh mode
      if (viewMode === "bokeh" && focusReticle && stage2Result) {
        const fx = Math.round(focusReticle.nx * w);
        const fy = Math.round(focusReticle.ny * h);
        stageCtx.save();
        stageCtx.strokeStyle = tokens.bgRaised;
        stageCtx.lineWidth = 2;
        stageCtx.beginPath();
        stageCtx.arc(fx, fy, 18, 0, Math.PI * 2);
        stageCtx.stroke();
        stageCtx.strokeStyle = tokens.accent;
        stageCtx.lineWidth = 1.6;
        stageCtx.beginPath();
        stageCtx.arc(fx, fy, 12, 0, Math.PI * 2);
        stageCtx.stroke();
        const tagText = `AF · ${focusReticle.depth}/255`;
        const tagX = clampNumber(fx + 22, 10, w - 122, 10);
        const tagY = clampNumber(fy - 12, 10, h - 36, 10);
        paintPill(stageCtx, tagX, tagY, tagText, tokens, { accent: true, maxWidth: 118 });
        stageCtx.restore();
      }

      // Layer 4: Minimal collision-free corner optical HUD badges
      const stageBadge = stage1Result && stage2Result
        ? "ORMBG + DEPTH v2"
        : stage1Result
        ? "ORMBG MATTE ONLY"
        : stage2Result
        ? "DEPTH v2 ONLY"
        : "PREVIEW · LOAD MODELS";
      const leftPill = paintPill(stageCtx, 12, 12, stageBadge, tokens, {
        accent: Boolean(stage1Result && stage2Result),
        maxWidth: Math.round(w * 0.56),
      });

      const rightText = diagnostics?.depthSeparation != null
        ? `SEP ${diagnostics.depthSeparation >= 0 ? "+" : ""}${
          Math.round(diagnostics.depthSeparation)
        } · F${focusDepth}`
        : stage1Result && diagnostics?.solidFgPct != null
        ? `FG ${diagnostics.solidFgPct.toFixed(0)}%`
        : stage2Result
        ? `FOCUS ${focusDepth}/255`
        : `${currentSource.naturalWidth}×${currentSource.naturalHeight}`;

      // Place secondary metric pill right-aligned in bottom-right so it can NEVER collide with top-left pill even at 360px
      const fontSize = Math.max(11, Math.min(13, Math.round(w * 0.0155)));
      stageCtx.save();
      stageCtx.font = `600 ${fontSize}px ${tokens.fontMono}`;
      const maxRightW = Math.max(80, Math.round(w * 0.56));
      const exactRightW = Math.min(
        maxRightW,
        Math.ceil(stageCtx.measureText(rightText).width) + 20,
      );
      stageCtx.restore();
      if (w - exactRightW - 12 > 8 && h > leftPill.height + 48) {
        paintPill(stageCtx, w - exactRightW - 12, h - 38, rightText, tokens, {
          maxWidth: exactRightW,
        });
      }
    }

    // Active inference progress sweep banner
    if (anyBusy()) {
      stageCtx.save();
      if (!prefersReducedMotion() && now > 0) {
        const phase = ((now - pulseStartAt) % 1800) / 1800;
        const sweepX = phase * w;
        const grad = stageCtx.createLinearGradient(Math.max(0, sweepX - 72), 0, sweepX, 0);
        grad.addColorStop(0, "rgba(63, 53, 232, 0)");
        grad.addColorStop(1, "rgba(63, 53, 232, 0.24)");
        stageCtx.fillStyle = grad;
        stageCtx.fillRect(Math.max(0, sweepX - 72), 0, Math.min(72, sweepX), h);
      }
      if (activeRunBanner) {
        paintPill(stageCtx, 12, h - 38, activeRunBanner, tokens, {
          accent: true,
          maxWidth: Math.max(120, w - 24),
        });
      }
      stageCtx.restore();
    }
  }

  function startPulseAnimation(label) {
    activeRunBanner = label;
    if (prefersReducedMotion()) {
      drawStage();
      return;
    }
    if (pulseRaf !== null) return;
    pulseStartAt = performance.now();
    const tick = () => {
      if (!anyBusy()) {
        pulseRaf = null;
        drawStage();
        return;
      }
      drawStage(performance.now());
      pulseRaf = requestAnimationFrame(tick);
    };
    pulseRaf = requestAnimationFrame(tick);
  }

  function stopPulseAnimation() {
    if (pulseRaf !== null) {
      cancelAnimationFrame(pulseRaf);
      pulseRaf = null;
    }
    activeRunBanner = "";
  }

  function scheduleTiltFrame() {
    if (tiltRaf !== null) return;
    const step = () => {
      const dx = targetTiltX - tiltX;
      const dy = targetTiltY - tiltY;
      if (Math.abs(dx) < 0.002 && Math.abs(dy) < 0.002) {
        tiltX = targetTiltX;
        tiltY = targetTiltY;
        tiltRaf = null;
        syncTiltControls();
        drawStage();
        return;
      }
      tiltX += dx * 0.2;
      tiltY += dy * 0.2;
      syncTiltControls();
      drawStage();
      tiltRaf = requestAnimationFrame(step);
    };
    tiltRaf = requestAnimationFrame(step);
  }

  // ── Diagnostics Telemetry Strip & Histograms ──────────────────────────────────────────────────

  function updateTelemetryUi() {
    diagnostics = currentSource
      ? analyzeCutoutAndDepth({
        alpha: stage1Result?.alpha || null,
        depth: stage2Result?.depth || null,
        width: currentSource.stageW,
        height: currentSource.stageH,
        rawDepthMeta: stage2Result?.rawMeta || null,
      })
      : null;

    const stagesLabel = stage1Result && stage2Result
      ? "ORMBG + Depth v2"
      : stage1Result
      ? "ORMBG only"
      : stage2Result
      ? "Depth v2 only"
      : "Waiting";
    mStages.textContent = stagesLabel;

    mFgSolid.textContent = diagnostics?.solidFgPct != null
      ? `${diagnostics.solidFgPct.toFixed(1)}%`
      : "—";
    mSoftEdge.textContent = diagnostics?.softEdgePct != null
      ? `${diagnostics.softEdgePct.toFixed(1)}%`
      : "—";
    mDepthSep.textContent = diagnostics?.depthSeparation != null
      ? `${diagnostics.depthSeparation >= 0 ? "+" : ""}${
        diagnostics.depthSeparation.toFixed(1)
      } (${diagnostics.depthConsistency})`
      : "—";
    mFgBgDepth.textContent = diagnostics?.fgMeanDepth != null && diagnostics?.bgMeanDepth != null
      ? `${diagnostics.fgMeanDepth.toFixed(0)} vs ${diagnostics.bgMeanDepth.toFixed(0)}`
      : diagnostics?.depthMean != null
      ? `mean ${diagnostics.depthMean.toFixed(0)}`
      : "—";

    const lParts = [];
    if (stage1Result) lParts.push(`M ${stage1Result.ms}ms`);
    if (stage2Result) lParts.push(`D ${stage2Result.ms}ms`);
    mLatency.textContent = lParts.length ? lParts.join(" · ") : "—";

    // Update 16-bin log-scaled Alpha & Depth histograms
    const aHist = diagnostics?.alphaHist || [];
    const maxA = Math.max(1, ...aHist);
    for (let i = 0; i < 16; i++) {
      const c = aHist[i] || 0;
      const pct = diagnostics?.hasMatte && c > 0
        ? Math.max(8, Math.round((Math.log1p(c) / Math.log1p(maxA)) * 100))
        : 4;
      alphaBars[i].style.blockSize = `${pct}%`;
      alphaBars[i].title = `Alpha ${i * 16}–${i * 16 + 15}: ${c.toLocaleString()} px`;
    }

    const dHist = diagnostics?.depthHist || [];
    const maxD = Math.max(1, ...dHist);
    for (let i = 0; i < 16; i++) {
      const c = dHist[i] || 0;
      const pct = diagnostics?.hasDepth && c > 0
        ? Math.max(8, Math.round((Math.log1p(c) / Math.log1p(maxD)) * 100))
        : 4;
      depthBars[i].style.blockSize = `${pct}%`;
      depthBars[i].title = `Depth ${i * 16}–${i * 16 + 15}: ${c.toLocaleString()} px`;
    }

    // Update live 3-plane optical layer indicators
    if (planeBgEl) {
      planeBgEl.textContent = stage2Result
        ? `Depth Live (${stage2Result.ms} ms)`
        : backdrop === "original-bokeh"
        ? "Photo Plate"
        : BACKDROP_PRESETS.find((b) => b.id === backdrop)?.label || "Backdrop";
      planeBgEl.dataset.active = String(Boolean(stage2Result));
    }
    if (planeMidEl) {
      planeMidEl.textContent = stage1Result ? "Sandwiched Behind Subject" : "Editorial Type";
      planeMidEl.dataset.active = String(Boolean(stage1Result));
    }
    if (planeFgEl) {
      planeFgEl.textContent = stage1Result ? `Alpha Live (${stage1Result.ms} ms)` : "Standby";
      planeFgEl.dataset.active = String(Boolean(stage1Result));
    }

    // Contextual stage interaction hint
    if (!stage1Result && !stage2Result) {
      stageHint.textContent =
        `Click Download & Build (~${totalPackMB()} MB) above to extract the foreground alpha matte and depth map, or preview backdrops and typography right away.`;
    } else if (viewMode === "bokeh") {
      stageHint.textContent =
        "Click any point on the photo to pull synthetic focus onto that depth plane (0–255), or drag the Focus & Bokeh sliders.";
    } else if (viewMode === "inspector") {
      stageHint.textContent =
        "Comparing ORMBG Alpha/Soft-Edge Matte | Depth Anything v2 Turbo Map | Final 3D Depth-Sandwiched Composite.";
    } else if (tiltFrozen) {
      stageHint.textContent =
        "Parallax tilt is frozen (honors reduced motion). Click 'Tilt Frozen (Enable)' to interact via pointer or Arrow keys.";
    } else {
      stageHint.textContent =
        "Move pointer across the canvas — or focus the stage and press Arrow keys (0/Esc to center) — to shift all 3 optical layers in 3D.";
    }
  }

  // ── Source Photo Loading & Preset Switcher ────────────────────────────────────────────────────

  function applyActiveSource(srcObj, { autoRun = false } = {}) {
    runSeq++;
    ormbgBusy = false;
    depthBusy = false;
    stopPulseAnimation();
    clearStage1Result();
    clearStage2Result();

    currentSource = srcObj;
    sourceCanvas.width = srcObj.stageW;
    sourceCanvas.height = srcObj.stageH;
    const sctx = sourceCanvas.getContext("2d", { willReadFrequently: true });
    sctx.drawImage(srcObj.img, 0, 0, srcObj.stageW, srcObj.stageH);
    sourceRgba = sctx.getImageData(0, 0, srcObj.stageW, srcObj.stageH).data;
    bokehDirty = true;

    sourceCaption.textContent = srcObj.caption;
    updateTelemetryUi();
    syncControls();
    drawStage();

    if (autoRun && ((ormbgReady && ormbgClient.ready) || (depthReady && depthClient.ready))) {
      void runPipeline({ mode: "auto" });
    }
  }

  async function selectPreset(presetId, { autoRun = false } = {}) {
    const seq = ++sampleSeq;
    const preset = getPresetById(presetId);

    for (const btn of presetStrip.querySelectorAll("[data-preset]")) {
      const active = btn.dataset.preset === preset.id;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-pressed", String(active));
    }

    headlineText = preset.defaultHeadline;
    kickerText = preset.defaultKicker;
    headlinePaletteId = preset.defaultPalette;
    textVerticalBias = preset.defaultTextY;
    headlineInput.value = headlineText;
    kickerInput.value = kickerText;
    syncPaletteButtons();

    try {
      const absUrl = new URL(`../../${preset.path}`, location.href).href;
      const img = await loadImageElement(absUrl);
      if (seq !== sampleSeq) return;
      const { width: stageW, height: stageH } = computeStageDimensions(
        img.naturalWidth,
        img.naturalHeight,
        MAX_STAGE_SIDE,
      );
      applyActiveSource(
        {
          id: preset.id,
          label: preset.label,
          imageArg: absUrl,
          img,
          naturalWidth: img.naturalWidth,
          naturalHeight: img.naturalHeight,
          stageW,
          stageH,
          isUpload: false,
          caption:
            `Active photo: ${preset.label} (${img.naturalWidth}×${img.naturalHeight} · ${preset.creator} · ${preset.license})`,
        },
        { autoRun },
      );
    } catch (err) {
      if (seq !== sampleSeq) return;
      setStatus(`Could not load preset photo: ${err?.message || err}`, "err");
    }
  }

  async function handleUploadFile(file) {
    if (!file || anyBusy()) return;
    const seq = ++sampleSeq;
    try {
      const { dataUrl, img, width, height } = await loadUploadedImage(file);
      if (seq !== sampleSeq) return;
      for (const btn of presetStrip.querySelectorAll("[data-preset]")) {
        btn.classList.remove("active");
        btn.setAttribute("aria-pressed", "false");
      }
      const { width: stageW, height: stageH } = computeStageDimensions(
        width,
        height,
        MAX_STAGE_SIDE,
      );
      textVerticalBias = 0.28;
      applyActiveSource(
        {
          id: `upload-${Date.now()}`,
          label: file.name,
          imageArg: dataUrl,
          img,
          naturalWidth: width,
          naturalHeight: height,
          stageW,
          stageH,
          isUpload: true,
          caption:
            `Local upload: ${file.name} (${width}×${height} · transparent pixels flattened to white · 0 bytes uploaded)`,
        },
        { autoRun: ormbgReady || depthReady },
      );
      if (!ormbgReady && !depthReady) {
        setStatus(
          `Loaded ${file.name} (${width}×${height}). Load the local models below to cut out & compute depth.`,
        );
      }
    } catch (err) {
      if (seq !== sampleSeq) return;
      setStatus(`Could not decode uploaded image: ${err?.message || err}`, "err");
    }
  }

  // ── Parallel Chained Inference Pipeline (Promise.allSettled + Decoupled disposeSeq) ───────────

  async function runPipeline({ mode = "auto" } = {}) {
    if (!currentSource) {
      setStatus("Select a sample photo or upload a local image first.", "err");
      return;
    }

    const oUp = ormbgReady && ormbgClient.ready;
    const dUp = depthReady && depthClient.ready;
    const wantOrmbg = mode === "ormbg-only" ? oUp : mode === "depth-only" ? false : oUp;
    const wantDepth = mode === "depth-only" ? dUp : mode === "ormbg-only" ? false : dUp;

    if (!wantOrmbg && !wantDepth) {
      setStatus("Load at least one model in Engine & Local Models below before running.", "err");
      return;
    }

    const seq = ++runSeq;
    const snapshotSource = currentSource;
    const startOrmbgDisposeSeq = ormbgClient.disposeSeq;
    const startDepthDisposeSeq = depthClient.disposeSeq;

    ormbgBusy = wantOrmbg;
    depthBusy = wantDepth;
    syncControls();

    const banner = wantOrmbg && wantDepth
      ? "RUNNING ORMBG + DEPTH v2…"
      : wantOrmbg
      ? "RUNNING ORMBG MATTE…"
      : "RUNNING DEPTH v2…";
    startPulseAnimation(banner);
    setStatus(
      wantOrmbg && wantDepth
        ? `Running Stage 1 (ORMBG 1024×1024 WASM q8) + Stage 2 (Depth Anything v2 ${depthClient.device.toUpperCase()} ${depthClient.dtype}) on ${snapshotSource.label}…`
        : wantOrmbg
        ? `Running Stage 1 (ORMBG 1024×1024 WASM q8) on ${snapshotSource.label}…`
        : `Running Stage 2 (Depth Anything v2 ${depthClient.device.toUpperCase()} ${depthClient.dtype}) on ${snapshotSource.label}…`,
    );

    const runStage1 = async () => {
      if (!wantOrmbg) return null;
      return ormbgClient.segment(snapshotSource.imageArg);
    };

    const runStage2 = async () => {
      if (!wantDepth) return null;
      return depthClient.estimate(snapshotSource.imageArg, null);
    };

    const [ormbgSettled, depthSettled] = await Promise.allSettled([runStage1(), runStage2()]);

    // Bail cleanly if user switched photo or started a newer run
    if (seq !== runSeq || currentSource?.id !== snapshotSource.id) {
      if (ormbgSettled.status === "fulfilled" && ormbgSettled.value?.cutout) {
        closeBitmapSafe(ormbgSettled.value.cutout);
      }
      if (depthSettled.status === "fulfilled" && depthSettled.value?.bitmap) {
        closeBitmapSafe(depthSettled.value.bitmap);
      }
      return;
    }

    ormbgBusy = false;
    depthBusy = false;
    stopPulseAnimation();
    ormbgReady = ormbgReady && ormbgClient.ready;
    depthReady = depthReady && depthClient.ready;

    const ormbgDisposedDuringRun = ormbgClient.disposeSeq !== startOrmbgDisposeSeq;
    const depthDisposedDuringRun = depthClient.disposeSeq !== startDepthDisposeSeq;

    let ormbgErr = null;
    let depthErr = null;

    if (wantOrmbg) {
      if (ormbgSettled.status === "fulfilled" && ormbgSettled.value && !ormbgDisposedDuringRun) {
        const r = ormbgSettled.value;
        const { stageW: sw, stageH: sh } = snapshotSource;
        const stageAlpha = resampleSingleChannel(r.alpha, r.width, r.height, sw, sh);

        // Paint crisp scaled cutout canvas once at stage resolution for 60fps tilt compositing
        const cutCanvas = document.createElement("canvas");
        cutCanvas.width = sw;
        cutCanvas.height = sh;
        const cctx = cutCanvas.getContext("2d");
        if (r.cutout) {
          cctx.drawImage(r.cutout, 0, 0, sw, sh);
        } else if (r.rgba) {
          const tmp = document.createElement("canvas");
          tmp.width = r.width;
          tmp.height = r.height;
          tmp.getContext("2d").putImageData(new ImageData(r.rgba, r.width, r.height), 0, 0);
          cctx.drawImage(tmp, 0, 0, sw, sh);
        } else {
          cctx.drawImage(sourceCanvas, 0, 0, sw, sh);
          const id = cctx.getImageData(0, 0, sw, sh);
          for (let i = 0; i < sw * sh; i++) id.data[i * 4 + 3] = stageAlpha[i];
          cctx.putImageData(id, 0, 0);
        }

        if (stage1Result?.naturalCutout) closeBitmapSafe(stage1Result.naturalCutout);
        stage1Result = {
          alpha: stageAlpha,
          cutoutCanvas: cutCanvas,
          naturalWidth: r.width,
          naturalHeight: r.height,
          naturalCutout: r.cutout || null,
          naturalRgba: r.rgba || null,
          ms: r.ms,
          device: r.device,
          dtype: r.dtype,
        };
        stickerCacheKey = "";
        bokehMipCache = null;
        bokehDirty = true;
        rebuildMatteVizCanvas();
      } else if (
        ormbgSettled.status === "rejected" &&
        !isDisposedError(ormbgSettled.reason) &&
        !ormbgDisposedDuringRun
      ) {
        ormbgErr = ormbgSettled.reason;
      } else if (ormbgSettled.status === "fulfilled" && ormbgSettled.value?.cutout) {
        closeBitmapSafe(ormbgSettled.value.cutout);
      }
    }

    if (wantDepth) {
      if (depthSettled.status === "fulfilled" && depthSettled.value && !depthDisposedDuringRun) {
        const d = depthSettled.value;
        closeBitmapSafe(d.bitmap);
        const { stageW: sw, stageH: sh } = snapshotSource;
        const stageDepth = resampleSingleChannel(d.depth, d.width, d.height, sw, sh);
        stage2Result = {
          depth: stageDepth,
          rawMeta: {
            rawMin: d.rawMin,
            rawMax: d.rawMax,
            rawMean: d.rawMean,
            rawDims: d.rawDims,
          },
          ms: d.ms,
          device: d.device,
          dtype: d.dtype,
        };
        bokehDirty = true;
        rebuildDepthVizCanvas();
      } else if (
        depthSettled.status === "rejected" &&
        !isDisposedError(depthSettled.reason) &&
        !depthDisposedDuringRun
      ) {
        depthErr = depthSettled.reason;
      } else if (depthSettled.status === "fulfilled" && depthSettled.value?.bitmap) {
        closeBitmapSafe(depthSettled.value.bitmap);
      }
    }

    updateTelemetryUi();

    // Auto-snap focus plane onto the detected foreground subject depth whenever Stage 2 (or
    // Stage 1 joining an existing Stage 2 depth map) computes an updated foreground mean depth.
    if (stage2Result && diagnostics?.autoFocusDepth != null && !focusReticle) {
      focusDepth = diagnostics.autoFocusDepth;
      focusInput.value = String(focusDepth);
      bokehDirty = true;
    }

    syncControls();
    drawStage();

    // Honest status message — NEVER flash .status.err on intentional Release from memory!
    if (ormbgErr || depthErr) {
      const errs = [
        ormbgErr ? `Stage 1 ORMBG failed: ${ormbgErr.message || ormbgErr}` : null,
        depthErr ? `Stage 2 Depth failed: ${depthErr.message || depthErr}` : null,
      ].filter(Boolean);
      setStatus(
        `${errs.join(" · ")}. Reload the affected model in Engine & Local Models below to retry.`,
        "err",
      );
      return;
    }

    const doneBits = [];
    if (wantOrmbg && stage1Result && !ormbgDisposedDuringRun) {
      doneBits.push(
        `ORMBG matte ${stage1Result.ms} ms (${stage1Result.device.toUpperCase()} ${stage1Result.dtype})`,
      );
    }
    if (wantDepth && stage2Result && !depthDisposedDuringRun) {
      doneBits.push(
        `Depth v2 ${stage2Result.ms} ms (${stage2Result.device.toUpperCase()} ${stage2Result.dtype})`,
      );
    }

    const releasedBits = [];
    if (wantOrmbg && ormbgDisposedDuringRun) releasedBits.push("Stage 1 ORMBG released mid-run");
    if (wantDepth && depthDisposedDuringRun) releasedBits.push("Stage 2 Depth v2 released mid-run");

    if (releasedBits.length > 0) {
      const prefix = doneBits.length ? `Preserved ${doneBits.join(" · ")}; ` : "";
      setStatus(`${prefix}${releasedBits.join(" and ")}.`, "");
      return;
    }

    const sepNote = diagnostics?.depthSeparation != null
      ? ` · FG/BG depth separation ${diagnostics.depthSeparation >= 0 ? "+" : ""}${
        diagnostics.depthSeparation.toFixed(1)
      }`
      : "";
    setStatus(`Studio layers ready (${doneBits.join(" + ")}${sepNote} · 0 bytes uploaded).`, "ok");

    // If the companion stage became ready while this run was in-flight (e.g. staggered download or
    // Cache Storage auto-init), immediately run the missing stage so both stages complete.
    if (pendingReadyRerun) {
      pendingReadyRerun = false;
      const needO = ormbgReady && ormbgClient.ready && !stage1Result;
      const needD = depthReady && depthClient.ready && !stage2Result;
      if (needO && needD) {
        void runPipeline({ mode: "auto" });
      } else if (needO) {
        void runPipeline({ mode: "ormbg-only" });
      } else if (needD) {
        void runPipeline({ mode: "depth-only" });
      }
    }
  }

  // ── Build Curated Preset Strip, Mode Switcher, Backdrop & Palette Controls (zero innerHTML) ───

  for (const preset of STUDIO_PRESETS) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "secondary preset-btn";
    btn.dataset.preset = preset.id;
    btn.setAttribute("aria-pressed", String(preset.id === STUDIO_PRESETS[0].id));

    const thumb = document.createElement("img");
    thumb.src = `../../${preset.path}`;
    thumb.alt = preset.alt;
    thumb.loading = preset.id === STUDIO_PRESETS[0].id ? "eager" : "lazy";
    if (preset.id === STUDIO_PRESETS[0].id) thumb.fetchPriority = "high";

    const info = document.createElement("span");
    info.className = "preset-info";
    const strong = document.createElement("strong");
    strong.textContent = preset.label;
    const sub = document.createElement("span");
    sub.textContent = preset.category;
    info.append(strong, sub);

    btn.append(thumb, info);
    btn.addEventListener("click", () => {
      void selectPreset(preset.id, { autoRun: ormbgReady || depthReady });
    });
    presetStrip.append(btn);
  }

  function syncModeButtons() {
    for (const btn of modeBar.querySelectorAll("[data-mode]")) {
      const active = btn.dataset.mode === viewMode;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-pressed", String(active));
    }
  }

  for (const m of VIEW_MODES) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "secondary mode-btn";
    btn.dataset.mode = m.id;
    btn.setAttribute("aria-pressed", String(m.id === viewMode));
    btn.title = m.description;
    btn.textContent = m.label;
    btn.addEventListener("click", () => {
      viewMode = m.id;
      if (viewMode === "sticker" && stickerBorderPx === 0) {
        stickerBorderPx = 14;
        borderInput.value = "14";
        autoStickerBorderApplied = true;
      } else if (viewMode !== "sticker" && autoStickerBorderApplied) {
        stickerBorderPx = 0;
        borderInput.value = "0";
        autoStickerBorderApplied = false;
      }
      syncModeButtons();
      updateTelemetryUi();
      syncControls();
      drawStage();
    });
    modeBar.append(btn);
  }
  syncModeButtons();

  function syncBackdropButtons() {
    for (const btn of backdropBar.querySelectorAll("[data-backdrop]")) {
      const active = btn.dataset.backdrop === backdrop;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-pressed", String(active));
    }
  }

  for (const b of BACKDROP_PRESETS) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "secondary backdrop-swatch-btn";
    btn.dataset.backdrop = b.id;
    btn.setAttribute("aria-pressed", String(b.id === backdrop));

    const swatch = document.createElement("span");
    swatch.className = `cs-backdrop-swatch is-${b.id}`;
    swatch.setAttribute("aria-hidden", "true");

    const label = document.createElement("span");
    label.className = "cs-backdrop-label";
    label.textContent = b.label;

    btn.append(swatch, label);
    btn.addEventListener("click", () => {
      backdrop = b.id;
      syncBackdropButtons();
      updateTelemetryUi();
      drawStage();
    });
    backdropBar.append(btn);
  }
  syncBackdropButtons();

  function syncPaletteButtons() {
    for (const btn of paletteBar.querySelectorAll("[data-palette]")) {
      const active = btn.dataset.palette === headlinePaletteId;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-pressed", String(active));
    }
  }

  for (const p of HEADLINE_PALETTES) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "secondary swatch-btn";
    btn.dataset.palette = p.id;
    btn.setAttribute("aria-pressed", String(p.id === headlinePaletteId));
    const dot = document.createElement("span");
    dot.className = `swatch-dot swatch-${p.id}`;
    dot.setAttribute("aria-hidden", "true");
    const lbl = document.createElement("span");
    lbl.textContent = p.label;
    btn.append(dot, lbl);
    btn.addEventListener("click", () => {
      headlinePaletteId = p.id;
      syncPaletteButtons();
      drawStage();
    });
    paletteBar.append(btn);
  }
  syncPaletteButtons();

  // ── Live 0 ms Creative Sliders, Pointer/Keyboard Tilt & Exports ───────────────────────────────

  headlineInput.addEventListener("input", () => {
    headlineText = headlineInput.value;
    drawStage();
  });
  kickerInput.addEventListener("input", () => {
    kickerText = kickerInput.value;
    drawStage();
  });

  parallaxInput.addEventListener("input", () => {
    parallaxStrength = clampNumber(Number(parallaxInput.value) / 100, 0, 1, 0.7);
    syncControls();
    drawStage();
  });

  bokehInput.addEventListener("input", () => {
    bokehRadius = Math.max(0, Math.min(32, Math.round(Number(bokehInput.value) || 0)));
    bokehDirty = true;
    syncControls();
    drawStage();
  });

  focusInput.addEventListener("input", () => {
    focusDepth = Math.max(0, Math.min(255, Math.round(Number(focusInput.value) || 0)));
    focusReticle = null;
    bokehDirty = true;
    syncControls();
    drawStage();
  });

  autoFocusBtn.addEventListener("click", () => {
    if (!diagnostics || diagnostics.autoFocusDepth == null) return;
    focusDepth = diagnostics.autoFocusDepth;
    focusInput.value = String(focusDepth);
    focusReticle = null;
    bokehDirty = true;
    syncControls();
    drawStage();
    setStatus(`Snapped focus plane to foreground mean depth (${focusDepth}/255).`, "ok");
  });

  borderInput.addEventListener("input", () => {
    autoStickerBorderApplied = false;
    stickerBorderPx = Math.max(0, Math.min(36, Math.round(Number(borderInput.value) || 0)));
    syncControls();
    drawStage();
  });

  inspectorSplitInput.addEventListener("input", () => {
    inspectorSplitPct = Math.max(
      15,
      Math.min(85, Math.round(Number(inspectorSplitInput.value) || 50)),
    );
    syncControls();
    drawStage();
  });

  freezeTiltBtn.addEventListener("click", () => {
    tiltFrozen = !tiltFrozen;
    if (tiltFrozen) {
      targetTiltX = 0;
      targetTiltY = 0;
      tiltX = 0;
      tiltY = 0;
    }
    updateTelemetryUi();
    syncControls();
    drawStage();
  });

  resetTiltBtn.addEventListener("click", () => {
    targetTiltX = 0;
    targetTiltY = 0;
    tiltX = 0;
    tiltY = 0;
    syncTiltControls();
    drawStage();
  });

  // Pointer 3D tilt + Bokeh click-to-focus
  stageCanvas.addEventListener("pointermove", (e) => {
    if (tiltFrozen || viewMode === "inspector") return;
    const rect = stageCanvas.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    targetTiltX = clampNumber(((e.clientX - rect.left) / rect.width) * 2 - 1, -1, 1, 0);
    targetTiltY = clampNumber(((e.clientY - rect.top) / rect.height) * 2 - 1, -1, 1, 0);
    scheduleTiltFrame();
  });

  stageCanvas.addEventListener("pointerleave", () => {
    if (tiltFrozen) return;
    targetTiltX = 0;
    targetTiltY = 0;
    scheduleTiltFrame();
  });

  stageCanvas.addEventListener("click", (e) => {
    if (viewMode !== "bokeh" || !stage2Result?.depth || !currentSource) return;
    const rect = stageCanvas.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    const nx = clampNumber((e.clientX - rect.left) / rect.width, 0, 1, 0.5);
    const ny = clampNumber((e.clientY - rect.top) / rect.height, 0, 1, 0.5);
    const px = Math.min(currentSource.stageW - 1, Math.floor(nx * currentSource.stageW));
    const py = Math.min(currentSource.stageH - 1, Math.floor(ny * currentSource.stageH));
    const sampled = stage2Result.depth[py * currentSource.stageW + px];
    focusDepth = sampled;
    focusInput.value = String(sampled);
    focusReticle = { nx, ny, depth: sampled };
    bokehDirty = true;
    syncControls();
    drawStage();
    setStatus(`Refocused synthetic aperture onto depth ${sampled}/255 at (${px}, ${py}).`, "ok");
  });

  // Accessible keyboard Arrow-key 3D tilt
  stageCanvas.addEventListener("keydown", (e) => {
    if (e.key === " " || e.key === "Enter") {
      e.preventDefault();
      freezeTiltBtn.click();
      return;
    }
    if (e.key === "0" || e.key === "Home" || e.key === "Escape") {
      e.preventDefault();
      resetTiltBtn.click();
      return;
    }
    if (tiltFrozen) return;
    const step = 0.22;
    let moved = false;
    if (e.key === "ArrowLeft") {
      targetTiltX = clampNumber(targetTiltX - step, -1, 1, 0);
      moved = true;
    } else if (e.key === "ArrowRight") {
      targetTiltX = clampNumber(targetTiltX + step, -1, 1, 0);
      moved = true;
    } else if (e.key === "ArrowUp") {
      targetTiltY = clampNumber(targetTiltY - step, -1, 1, 0);
      moved = true;
    } else if (e.key === "ArrowDown") {
      targetTiltY = clampNumber(targetTiltY + step, -1, 1, 0);
      moved = true;
    }
    if (moved) {
      e.preventDefault();
      tiltX = targetTiltX;
      tiltY = targetTiltY;
      syncTiltControls();
      drawStage();
    }
  });

  // Run & upload actions (fresh-visit primary CTAs trigger real local model download on explicit click)
  runBothBtn.addEventListener("click", async () => {
    if (ormbgReady && ormbgClient.ready && depthReady && depthClient.ready) {
      void runPipeline({ mode: "auto" });
      return;
    }
    if (packBar?.triggerPrimaryAction) {
      await waitUntilSettled(packBar);
      if (ormbgReady && ormbgClient.ready && depthReady && depthClient.ready) {
        void runPipeline({ mode: "auto" });
        return;
      }
      setStatus(
        `Downloading ORMBG + Depth Anything v2 (~${totalPackMB()} MB, cached for offline reuse)…`,
      );
      setStudioProgress(0, true);
      await packBar.triggerPrimaryAction();
      return;
    }
    setStudioProgress(0, true);
    await Promise.all([
      ormbgLoader?.triggerPrimaryAction?.(),
      depthLoader?.triggerPrimaryAction?.(),
    ]);
  });

  runOrmbgBtn.addEventListener("click", async () => {
    if (ormbgReady && ormbgClient.ready) {
      void runPipeline({ mode: "ormbg-only" });
      return;
    }
    if (ormbgLoader?.triggerPrimaryAction) {
      await waitUntilSettled(ormbgLoader);
      if (ormbgReady && ormbgClient.ready) {
        void runPipeline({ mode: "ormbg-only" });
        return;
      }
      setStatus(
        `Downloading ORMBG Cutout Matte (~${ORMBG_SIZE_MB} MB WASM q8, cached for offline reuse)…`,
      );
      setStudioProgress(0, true);
      await ormbgLoader.triggerPrimaryAction();
    }
  });

  runDepthBtn.addEventListener("click", async () => {
    if (depthReady && depthClient.ready) {
      void runPipeline({ mode: "depth-only" });
      return;
    }
    if (depthLoader?.triggerPrimaryAction) {
      await waitUntilSettled(depthLoader);
      if (depthReady && depthClient.ready) {
        void runPipeline({ mode: "depth-only" });
        return;
      }
      setStatus(
        `Downloading Depth Anything v2 (~${depthSpec.sizeMB} MB ${depthSpec.device.toUpperCase()} ${depthSpec.dtype})…`,
      );
      setStudioProgress(0, true);
      await depthLoader.triggerPrimaryAction();
    }
  });

  if (uploadBtn && uploadBtn.tagName === "BUTTON") {
    uploadBtn.addEventListener("click", () => {
      if (!anyBusy()) fileInput.click();
    });
  }
  fileInput.addEventListener("change", async () => {
    const file = fileInput.files?.[0];
    fileInput.value = "";
    if (file) await handleUploadFile(file);
  });

  stageFrame.addEventListener("dragover", (e) => {
    e.preventDefault();
    if (!anyBusy()) stageFrame.dataset.dropHover = "true";
  });
  stageFrame.addEventListener("dragleave", () => {
    delete stageFrame.dataset.dropHover;
  });
  stageFrame.addEventListener("drop", async (e) => {
    e.preventDefault();
    delete stageFrame.dataset.dropHover;
    if (anyBusy()) return;
    const file = e.dataTransfer?.files?.[0];
    if (file) await handleUploadFile(file);
  });

  // Clean Snapshot-Stamped Exports
  dlPosterBtn.addEventListener("click", async () => {
    if (!currentSource) return;
    // Capture snapshot locals BEFORE awaiting async PNG encoding
    const snapInput = {
      id: currentSource.id,
      label: currentSource.label,
      mode: viewMode,
      width: currentSource.stageW,
      height: currentSource.stageH,
      suffix: viewMode === "inspector" ? "poster" : viewMode,
    };
    const outCanvas = document.createElement("canvas");
    outCanvas.width = snapInput.width;
    outCanvas.height = snapInput.height;
    const octx = outCanvas.getContext("2d");
    const tokens = resolveDesignTokens();
    paintCompositeScene(octx, snapInput.width, snapInput.height, tokens, {
      forExport: true,
      forceMode: viewMode === "inspector" ? "poster" : viewMode,
    });
    try {
      const snap = await exportCanvasPngWithSnapshot(outCanvas, snapInput);
      setStatus(
        `Exported ${snap.filename} (${snap.width}×${snap.height} PNG · 0 bytes uploaded).`,
        "ok",
      );
    } catch (err) {
      setStatus(`Poster PNG export failed: ${err?.message || err}`, "err");
    }
  });

  dlCutoutBtn.addEventListener("click", async () => {
    if (!currentSource || !stage1Result) return;
    // Capture snapshot locals BEFORE awaiting async PNG encoding
    const useSticker = stickerBorderPx > 0 || viewMode === "sticker";
    const tokens = resolveDesignTokens();
    const drawable = useSticker ? ensureStickerCanvas(tokens) : null;
    const outWidth = useSticker ? currentSource.stageW : stage1Result.naturalWidth;
    const outHeight = useSticker ? currentSource.stageH : stage1Result.naturalHeight;
    const snapInput = {
      id: currentSource.id,
      label: currentSource.label,
      mode: useSticker ? "sticker-cutout" : "cutout",
      width: outWidth,
      height: outHeight,
      suffix: useSticker ? "sticker-rgba" : "cutout-rgba",
    };

    const outCanvas = document.createElement("canvas");
    outCanvas.width = snapInput.width;
    outCanvas.height = snapInput.height;
    const octx = outCanvas.getContext("2d");

    if (useSticker && drawable) {
      octx.drawImage(drawable, 0, 0, snapInput.width, snapInput.height);
    } else if (stage1Result.naturalCutout) {
      octx.drawImage(stage1Result.naturalCutout, 0, 0, snapInput.width, snapInput.height);
    } else if (stage1Result.naturalRgba) {
      octx.putImageData(
        new ImageData(stage1Result.naturalRgba, snapInput.width, snapInput.height),
        0,
        0,
      );
    } else {
      octx.drawImage(stage1Result.cutoutCanvas, 0, 0, snapInput.width, snapInput.height);
    }

    try {
      const snap = await exportCanvasPngWithSnapshot(outCanvas, snapInput);
      setStatus(
        `Exported transparent RGBA PNG ${snap.filename} (${snap.width}×${snap.height}).`,
        "ok",
      );
    } catch (err) {
      setStatus(`Transparent cutout PNG export failed: ${err?.message || err}`, "err");
    }
  });

  dlJsonBtn.addEventListener("click", () => {
    if (!currentSource || (!stage1Result && !stage2Result)) return;
    const snap = {
      exportedAt: new Date().toISOString(),
      sourceId: currentSource.id,
      sourceLabel: currentSource.label,
      naturalWidth: currentSource.naturalWidth,
      naturalHeight: currentSource.naturalHeight,
      stageWidth: currentSource.stageW,
      stageHeight: currentSource.stageH,
      isUpload: currentSource.isUpload,
      ormbgDevice: stage1Result?.device || ormbgClient.device,
      ormbgDtype: stage1Result?.dtype || ormbgClient.dtype,
      depthDevice: stage2Result?.device || depthClient.device,
      depthDtype: stage2Result?.dtype || depthClient.dtype,
      stagesAvailable: {
        ormbg: Boolean(stage1Result),
        depth: Boolean(stage2Result),
      },
      timingsMs: {
        ormbg: stage1Result?.ms ?? null,
        depth: stage2Result?.ms ?? null,
      },
      controls: {
        viewMode,
        backdrop,
        headline: headlineText,
        headlinePalette: headlinePaletteId,
        parallaxStrength,
        bokehRadius,
        focusDepth,
        stickerBorderPx,
        tiltFrozen,
      },
      diagnostics,
    };
    const json = formatLayerTelemetryJson(snap);
    const filename = `cutout-studio-${currentSource.id}-telemetry.json`;
    downloadTextFile(filename, json, "application/json;charset=utf-8");
    setStatus(`Exported layer telemetry ${filename}.`, "ok");
  });

  // Light/dark theme change redraw
  const darkMq = window.matchMedia?.("(prefers-color-scheme: dark)");
  darkMq?.addEventListener?.("change", () => {
    stickerCacheKey = "";
    drawStage();
  });

  // ── Dual Shared Model Loaders (Exact Cache Keys Matching Standalone Model Routes) ─────────────

  depthSpec = await detectDepthRuntimeSpec();
  if (depthSlotTitle) {
    depthSlotTitle.textContent = depthSpec.device === "webgpu"
      ? `Stage 2 · Depth Anything v2 Small (~50 MB WebGPU fp16 · ~27 MB WASM q8 fallback)`
      : `Stage 2 · Depth Anything v2 Small (~27 MB WASM q8 · ~50 MB WebGPU fp16)`;
  }

  ormbgLoader = createModelLoader({
    mount: $("loader-ormbg"),
    group: false,
    label: "Cutout Matte · ORMBG",
    model: {
      modelId: ORMBG_MODEL_ID,
      runtime: "transformers.js",
      dtype: ORMBG_DTYPE,
      sizeMB: ORMBG_SIZE_MB,
      requiresWebGPU: false,
    },
    load: async (onProgress) => {
      await ormbgClient.load(onProgress);
      return ormbgClient;
    },
    dispose: async () => {
      await ormbgClient.dispose("ORMBG released from memory");
    },
    onReady: () => {
      ormbgReady = true;
      ormbgLoading = false;
      if (!anyTransferring()) setStudioProgress(null);
      syncControls();
      if (packBusy) return;
      if (anyBusy()) {
        pendingReadyRerun = true;
      } else if (currentSource && !stage1Result) {
        void runPipeline({
          mode: depthReady && depthClient.ready && !stage2Result ? "auto" : "ormbg-only",
        });
      }
    },
    onDispose: () => {
      ormbgReady = false;
      ormbgLoading = false;
      const wasBusy = ormbgBusy;
      ormbgBusy = false;
      if (!anyTransferring()) setStudioProgress(null);
      syncControls();
      // Preserve Stage 2 depth bokeh gracefully and NEVER flash .status.err!
      if (!wasBusy && !depthBusy) {
        setStatus(
          stage2Result
            ? "Cutout model released from memory. Depth bokeh & focus plane remain active; reload below anytime."
            : "Cutout model released from memory. Cached files stay on disk — reload below anytime.",
        );
      }
      drawStage();
    },
    onError: (err) => {
      ormbgReady = false;
      ormbgLoading = false;
      if (!anyTransferring()) setStudioProgress(null);
      syncControls();
      setStatus(`Cutout model failed to load: ${err?.message || err}`, "err");
    },
  });

  depthLoader = createModelLoader({
    mount: $("loader-depth"),
    group: false,
    label: "Depth Map · Depth Anything v2",
    model: {
      modelId: DEPTH_MODEL_ID,
      runtime: "transformers.js",
      dtype: depthSpec.dtype,
      sizeMB: depthSpec.sizeMB,
      requiresWebGPU: false,
    },
    load: async (onProgress) => {
      await depthClient.load(onProgress);
      return depthClient;
    },
    dispose: async () => {
      await depthClient.dispose("Depth Anything v2 released from memory");
    },
    onReady: () => {
      depthReady = true;
      depthLoading = false;
      if (!anyTransferring()) setStudioProgress(null);
      syncControls();
      if (packBusy) return;
      if (anyBusy()) {
        pendingReadyRerun = true;
      } else if (currentSource && !stage2Result) {
        void runPipeline({
          mode: ormbgReady && ormbgClient.ready && !stage1Result ? "auto" : "depth-only",
        });
      }
    },
    onDispose: () => {
      depthReady = false;
      depthLoading = false;
      const wasBusy = depthBusy;
      depthBusy = false;
      if (!anyTransferring()) setStudioProgress(null);
      syncControls();
      // Preserve Stage 1 ORMBG cutout + text-behind-subject gracefully and NEVER flash .status.err!
      if (!wasBusy && !ormbgBusy) {
        setStatus(
          stage1Result
            ? "Depth model released from memory. Cutout & behind-subject typography remain active."
            : "Depth model released from memory. Cached files stay on disk — reload below anytime.",
        );
      }
      drawStage();
    },
    onError: (err) => {
      depthReady = false;
      depthLoading = false;
      if (!anyTransferring()) setStudioProgress(null);
      syncControls();
      setStatus(`Depth model failed to load: ${err?.message || err}`, "err");
    },
  });

  ormbgLoader?.subscribe?.((snap) => {
    ormbgLoading = snap?.state === "downloading" || snap?.state === "initialising";
    if (ormbgLoading && !packBusy) {
      const pct = Number.isFinite(snap?.progress?.percent) ? snap.progress.percent : null;
      setStudioProgress(pct != null ? pct / 100 : 0, pct == null);
      setStatus(
        pct != null
          ? `Downloading ORMBG Cutout Matte (~${ORMBG_SIZE_MB} MB · ${pct}%)…`
          : `Initialising ORMBG Cutout Matte (~${ORMBG_SIZE_MB} MB)…`,
      );
    } else if (!anyTransferring()) {
      setStudioProgress(null);
    }
    syncControls();
  });

  depthLoader?.subscribe?.((snap) => {
    depthLoading = snap?.state === "downloading" || snap?.state === "initialising";
    if (depthLoading && !packBusy) {
      const pct = Number.isFinite(snap?.progress?.percent) ? snap.progress.percent : null;
      setStudioProgress(pct != null ? pct / 100 : 0, pct == null);
      setStatus(
        pct != null
          ? `Downloading Depth Anything v2 (~${depthSpec.sizeMB} MB · ${pct}%)…`
          : `Initialising Depth Anything v2 (~${depthSpec.sizeMB} MB)…`,
      );
    } else if (!anyTransferring()) {
      setStudioProgress(null);
    }
    syncControls();
  });

  const packMount = document.querySelector("[data-model-pack]");
  if (packMount && typeof createModelPack === "function") {
    packBar = createModelPack({
      mount: packMount,
      loaders: [ormbgLoader, depthLoader],
      title: `Cutout & Depth Studio Models (~${totalPackMB()} MB)`,
      description:
        `Downloads and initialises ORMBG Cutout Matte (${ORMBG_SIZE_MB} MB WASM q8) and Depth Anything v2 Small (~${depthSpec.sizeMB} MB ${depthSpec.device.toUpperCase()} ${depthSpec.dtype}) locally in shared browser storage.`,
      tuckIndividual: true,
    });
    let packTeardownSeen = false;
    packBar.subscribe((snap) => {
      const wasBusy = packBusy;
      packBusy = snap?.state === "busy";
      if (packBusy) {
        const anyTeardown = Boolean(
          snap?.loaders?.some((l) => l.operation === "releasing" || l.operation === "clearing"),
        );
        if (anyTeardown) packTeardownSeen = true;
        if (!anyTeardown) {
          const pct = Number.isFinite(snap?.progress?.percent) ? snap.progress.percent : null;
          setStudioProgress(
            pct != null ? pct / 100 : 0,
            Boolean(snap?.progress?.indeterminate) || pct == null,
          );
          if (pct != null) {
            setStatus(`Downloading & initialising Cutout + Depth models (${pct}%)…`);
          }
        }
      } else if (!anyTransferring()) {
        setStudioProgress(null);
      }
      syncControls();
      if (wasBusy && !packBusy) {
        const wasTeardown = packTeardownSeen;
        packTeardownSeen = false;
        if (wasTeardown) return;
        queueMicrotask(() => {
          if (packBusy || anyBusy() || !currentSource) return;
          const oUp = ormbgReady && ormbgClient.ready;
          const dUp = depthReady && depthClient.ready;
          if (oUp && dUp && (!stage1Result || !stage2Result)) {
            void runPipeline({ mode: "auto" });
          } else if (oUp && !stage1Result) {
            void runPipeline({ mode: "ormbg-only" });
          } else if (dUp && !stage2Result) {
            void runPipeline({ mode: "depth-only" });
          }
        });
      }
    });
  }

  // Clean worker, ImageBitmap, and ObjectURL release on pagehide
  window.addEventListener("pagehide", () => {
    runSeq++;
    ormbgBusy = false;
    depthBusy = false;
    stopPulseAnimation();
    if (tiltRaf !== null) {
      cancelAnimationFrame(tiltRaf);
      tiltRaf = null;
    }
    clearStage1Result();
    clearStage2Result();
    revokeAllDownloadUrls();
    void ormbgClient.dispose("Page unloading");
    void depthClient.dispose("Page unloading");
  });

  // Boot default preset immediately; autoRun:true handles the fast Cache Storage auto-init race cleanly
  syncControls();
  await selectPreset(STUDIO_PRESETS[0].id, { autoRun: true });
}
