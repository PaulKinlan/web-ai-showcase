// Front-end lifecycle-safe Web Worker clients, canvas cutout/split-wipe/loupe/histogram/curve
// renderers, deterministic edge-torture perturbations, drag-and-drop/paste wiring, and tracked
// PNG/CSV/JSON downloads for BiRefNet-lite 512 (studioludens/birefnet-lite-512).
//
// Zero DOM access at module top level so Node 22 unit tests can import BiRefNetEngine and
// DepthStageClient directly. DOM-only node construction, zero raw hex paint literals.

import {
  clampNumber,
  composeDepthLayeredBokeh,
  computeBoundedDimensions,
  DEPTH_SIZE_MB,
  DEVICE,
  DTYPE,
  FP16_SIZE_MB,
  getBackgroundPreset,
  INPUT_SIZE,
  resampleUint8Map,
  validateImageDimensions,
} from "./birefnet-core.mjs";

const BIREFNET_WORKER_URL = new URL("./worker.js", import.meta.url);
const DEPTH_WORKER_URL = new URL("./depth-worker.js", import.meta.url);

export function closeBitmapSafe(bmp) {
  if (bmp && typeof bmp.close === "function") {
    try {
      bmp.close();
    } catch { /* ignore */ }
  }
}

function makeDisposeError(reason) {
  const err = new Error(reason);
  err.isDisposed = true;
  return err;
}

export async function yieldToMain() {
  if (typeof globalThis !== "undefined" && globalThis.scheduler?.yield) {
    try {
      await globalThis.scheduler.yield();
      return;
    } catch { /* fallback below */ }
  }
  await new Promise((resolve) => setTimeout(resolve, 0));
}

// ── Shared FIFO Worker Client Base ───────────────────────────────────────────

class FifoWorkerClient {
  constructor({ workerFactory = null, url, name }) {
    this._workerFactory = workerFactory;
    this._url = url;
    this._name = name;
    this.worker = null;
    this.ready = false;
    this.onProgress = null;
    this._loadId = 0;
    this._activeLoadId = null;
    this._loadWaiters = [];
    this._pending = new Map();
    this._queue = [];
    this._inFlight = null;
    this._id = 0;
  }

  _ensureWorker() {
    if (this.worker) return this.worker;
    const worker = this._workerFactory
      ? this._workerFactory(this._url)
      : new Worker(this._url, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      e?.preventDefault?.();
      onFatal(new Error(e?.message || `${this._name} worker crashed or failed to start`));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error(`${this._name} worker sent an unreadable message`));
    });

    this.worker = worker;
    return worker;
  }

  _teardownWorker(err, { sendDispose = false } = {}) {
    this.ready = false;
    this._activeLoadId = null;
    const w = this.worker;
    this.worker = null;
    if (w) {
      if (sendDispose) {
        try {
          w.postMessage({ type: "dispose" });
        } catch { /* ignore */ }
      }
      try {
        w.terminate();
      } catch { /* ignore */ }
    }

    const loadWaiters = this._loadWaiters;
    this._loadWaiters = [];
    for (const lw of loadWaiters) lw.reject(err);

    const pending = [...this._pending.values()];
    this._pending.clear();
    this._inFlight = null;
    for (const p of pending) p.reject(err);

    const queued = this._queue;
    this._queue = [];
    for (const q of queued) q.reject(err);
  }

  _pumpQueue() {
    while (this._inFlight == null && this._queue.length && this.worker && this.ready) {
      const job = this._queue.shift();
      this._inFlight = job.id;
      this._pending.set(job.id, job);
      try {
        if (job.transfer && job.transfer.length) {
          this.worker.postMessage(job.payload, job.transfer);
        } else {
          this.worker.postMessage(job.payload);
        }
        return;
      } catch (err) {
        this._pending.delete(job.id);
        if (this._inFlight === job.id) this._inFlight = null;
        job.reject(err instanceof Error ? err : new Error(String(err)));
      }
    }
  }

  _settle(id, fn) {
    const job = this._pending.get(id);
    if (!job) return;
    this._pending.delete(id);
    if (this._inFlight === id) this._inFlight = null;
    fn(job);
    this._pumpQueue();
  }

  _resolveReady(info) {
    this.ready = true;
    this._activeLoadId = null;
    const waiters = this._loadWaiters;
    this._loadWaiters = [];
    for (const w of waiters) w.resolve(info);
    this._pumpQueue();
  }

  _handleError(msg) {
    if (
      msg.id == null &&
      msg.loadId != null &&
      this._activeLoadId != null &&
      msg.loadId !== this._activeLoadId
    ) {
      return;
    }
    const err = new Error(msg.message || `${this._name} worker error`);
    if (msg.id != null) {
      this._settle(msg.id, (job) => job.reject(err));
    } else if (!this.ready || this._loadWaiters.length > 0) {
      this._teardownWorker(err);
    } else {
      const firstKey = this._pending.keys().next().value;
      if (firstKey != null) this._settle(firstKey, (job) => job.reject(err));
    }
  }

  load(onProgress, extra = {}) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) return Promise.resolve(this._info());
    const worker = this._ensureWorker();
    if (this._loadWaiters.length > 0) {
      return new Promise((resolve, reject) => {
        this._loadWaiters.push({ resolve, reject });
      });
    }
    const loadId = ++this._loadId;
    this._activeLoadId = loadId;
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      worker.postMessage({ type: "load", loadId, ...extra });
    });
  }

  _enqueue(payload, transfer = []) {
    return new Promise((resolve, reject) => {
      this._queue.push({ id: payload.id, payload, transfer, resolve, reject });
      this._pumpQueue();
    });
  }

  dispose(reason = `${this._name} disposed`) {
    this._teardownWorker(makeDisposeError(reason), { sendDispose: true });
  }
}

// ── BiRefNetEngine (./worker.js) ─────────────────────────────────────────────

export class BiRefNetEngine extends FifoWorkerClient {
  constructor({ workerFactory = null } = {}) {
    super({ workerFactory, url: BIREFNET_WORKER_URL, name: "BiRefNet-lite 512" });
    this.device = DEVICE;
    this.dtype = DTYPE;
    this.dtypeLabel = "fp16 (CPU WASM)";
    this.inputSize = INPUT_SIZE;
    this.sizeMB = FP16_SIZE_MB;
  }

  _info() {
    return {
      device: this.device,
      dtype: this.dtype,
      dtypeLabel: this.dtypeLabel,
      inputSize: this.inputSize,
      sizeMB: this.sizeMB,
    };
  }

  _onMessage(msg) {
    if (!msg) return;
    switch (msg.type) {
      case "progress":
        this.onProgress?.(msg.p);
        break;
      case "ready":
        if (msg.loadId != null && this._activeLoadId != null && msg.loadId !== this._activeLoadId) {
          break;
        }
        this.device = msg.device || DEVICE;
        this.dtype = msg.dtype || DTYPE;
        this.dtypeLabel = msg.dtypeLabel || "fp16 (CPU WASM)";
        this.inputSize = msg.inputSize || INPUT_SIZE;
        this.sizeMB = msg.sizeMB ?? FP16_SIZE_MB;
        this._resolveReady(this._info());
        break;
      case "matte":
        if (msg.id == null) return;
        this._settle(msg.id, (job) => {
          job.resolve({
            dims: msg.dims || [1, 1, INPUT_SIZE, INPUT_SIZE],
            width: msg.width || INPUT_SIZE,
            height: msg.height || INPUT_SIZE,
            logits: msg.logits instanceof Float32Array ? msg.logits : new Float32Array(msg.logits || 0),
            alpha: msg.alpha instanceof Uint8Array ? msg.alpha : new Uint8Array(msg.alpha || 0),
            heatmapBitmap: msg.heatmapBitmap || null,
            minLogit: Number(msg.minLogit) || 0,
            maxLogit: Number(msg.maxLogit) || 0,
            meanLogit: Number(msg.meanLogit) || 0,
            stdLogit: Number(msg.stdLogit) || 0,
            fgRatio: Number(msg.fgRatio) || 0,
            softEdgeRatio: Number(msg.softEdgeRatio) || 0,
            histogram: Array.isArray(msg.histogram) ? msg.histogram : [],
            histMin: Number(msg.histMin) || -16,
            histMax: Number(msg.histMax) || 16,
            nanCount: Number(msg.nanCount) || 0,
            ms: Number(msg.ms) || 0,
            device: msg.device || this.device,
            dtype: msg.dtype || this.dtype,
            dtypeLabel: msg.dtypeLabel || this.dtypeLabel,
            sizeMB: msg.sizeMB ?? this.sizeMB,
          });
        });
        break;
      case "error":
        this._handleError(msg);
        break;
      default:
        break;
    }
  }

  segment({ rgba, width, height, channels = 4, includeHeatmap = true }) {
    const check = validateImageDimensions(width, height);
    if (!check.ok) return Promise.reject(new Error(check.error));
    if (!rgba) return Promise.reject(new Error("segment() requires an RGBA pixel buffer."));
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("BiRefNet-lite 512 is not initialised yet."));
    }
    const copy = new Uint8ClampedArray(rgba);
    const id = ++this._id;
    return this._enqueue(
      {
        type: "segment",
        id,
        rgba: copy,
        width: check.width,
        height: check.height,
        channels,
        includeHeatmap,
      },
      [copy.buffer],
    );
  }
}

// ── DepthStageClient (./depth-worker.js) ─────────────────────────────────────

export class DepthStageClient extends FifoWorkerClient {
  constructor({ workerFactory = null } = {}) {
    super({ workerFactory, url: DEPTH_WORKER_URL, name: "Depth Anything v2 Small" });
    this.device = "wasm";
    this.dtype = "q8";
    this.sizeMB = DEPTH_SIZE_MB;
  }

  _info() {
    return { device: this.device, dtype: this.dtype, sizeMB: this.sizeMB };
  }

  _onMessage(msg) {
    if (!msg) return;
    switch (msg.type) {
      case "progress":
        this.onProgress?.(msg.p);
        break;
      case "ready":
        if (msg.loadId != null && this._activeLoadId != null && msg.loadId !== this._activeLoadId) {
          break;
        }
        this.device = msg.device || "wasm";
        this.dtype = msg.dtype || "q8";
        this.sizeMB = msg.sizeMB ?? DEPTH_SIZE_MB;
        this._resolveReady(this._info());
        break;
      case "depth":
        if (msg.id == null) return;
        this._settle(msg.id, (job) => {
          job.resolve({
            width: Number(msg.width) || 0,
            height: Number(msg.height) || 0,
            depth: msg.depth instanceof Uint8Array ? msg.depth : new Uint8Array(msg.depth || 0),
            bitmap: msg.bitmap || null,
            rawDims: Array.isArray(msg.rawDims) ? msg.rawDims : [],
            rawMin: Number(msg.rawMin) || 0,
            rawMax: Number(msg.rawMax) || 0,
            nanCount: Number(msg.nanCount) || 0,
            ms: Number(msg.ms) || 0,
            device: msg.device || this.device,
            dtype: msg.dtype || this.dtype,
            sizeMB: msg.sizeMB ?? this.sizeMB,
          });
        });
        break;
      case "bokeh":
        if (msg.id == null) return;
        this._settle(msg.id, (job) => {
          job.resolve({
            width: Number(msg.width) || 0,
            height: Number(msg.height) || 0,
            bitmap: msg.bitmap || null,
            rgba: msg.rgba || null,
            fgMeanDepth: Number(msg.fgMeanDepth) || 0,
            bgMeanDepth: Number(msg.bgMeanDepth) || 0,
            depthSeparation: Number(msg.depthSeparation) || 0,
            fgRatio: Number(msg.fgRatio) || 0,
            ms: Number(msg.ms) || 0,
          });
        });
        break;
      case "error":
        this._handleError(msg);
        break;
      default:
        break;
    }
  }

  estimate({ rgb, width, height }) {
    const check = validateImageDimensions(width, height);
    if (!check.ok) return Promise.reject(new Error(check.error));
    if (!rgb) return Promise.reject(new Error("estimate() requires an RGB pixel buffer."));
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Depth Anything v2 Small is not initialised yet."));
    }
    const copy = new Uint8ClampedArray(rgb);
    const id = ++this._id;
    return this._enqueue(
      {
        type: "estimate",
        id,
        rgb: copy,
        width: check.width,
        height: check.height,
      },
      [copy.buffer],
    );
  }

  composeBokeh({ rgba, alpha, alphaW, alphaH, depth, depthW, depthH, width, height, options }) {
    if (!this.worker || !this.ready) {
      const a = alphaW === width && alphaH === height
        ? alpha
        : resampleUint8Map(alpha, alphaW, alphaH, width, height);
      const d = depthW === width && depthH === height
        ? depth
        : resampleUint8Map(depth, depthW, depthH, width, height);
      const t0 = performance.now();
      const res = composeDepthLayeredBokeh(rgba, a, d, width, height, options);
      return Promise.resolve({
        width,
        height,
        bitmap: null,
        rgba: res.rgba,
        fgMeanDepth: res.fgMeanDepth,
        bgMeanDepth: res.bgMeanDepth,
        depthSeparation: res.depthSeparation,
        fgRatio: res.fgRatio,
        ms: Math.round(performance.now() - t0),
      });
    }
    const rgbaCopy = new Uint8ClampedArray(rgba);
    const alphaCopy = new Uint8Array(alpha);
    const depthCopy = new Uint8Array(depth);
    const id = ++this._id;
    return this._enqueue(
      {
        type: "composeBokeh",
        id,
        rgba: rgbaCopy,
        alpha: alphaCopy,
        alphaW,
        alphaH,
        depth: depthCopy,
        depthW,
        depthH,
        width,
        height,
        options,
      },
      [rgbaCopy.buffer, alphaCopy.buffer, depthCopy.buffer],
    );
  }
}

// ── Image Loading, Extraction & Perturbation Helpers ─────────────────────────

export function loadSampleImage(url) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.decoding = "async";
    img.crossOrigin = "anonymous";
    img.onload = () => {
      const check = validateImageDimensions(img.naturalWidth, img.naturalHeight);
      if (!check.ok) {
        reject(new Error(check.error));
        return;
      }
      resolve({ img, width: check.width, height: check.height });
    };
    img.onerror = () => reject(new Error(`Failed to load sample asset (${url}).`));
    img.src = url;
  });
}

const ALLOWED_IMAGE_MIME = /^image\/(png|jpeg|jpg|webp|gif|avif|bmp)$/i;
const MAX_UPLOAD_BYTES = 24 * 1024 * 1024;

export function loadUploadedImageFile(file) {
  return new Promise((resolve, reject) => {
    if (!file) {
      reject(new Error("No file selected."));
      return;
    }
    const name = String(file.name || "uploaded-image");
    if (file.type && !ALLOWED_IMAGE_MIME.test(file.type)) {
      reject(new Error(`Unsupported file type "${file.type}" (${name}). Use PNG, JPEG, or WebP.`));
      return;
    }
    if (!file.type && !/\.(png|jpe?g|webp|gif|avif|bmp)$/i.test(name)) {
      reject(new Error(`Unsupported file "${name}". Drop or upload a PNG, JPEG, or WebP image.`));
      return;
    }
    if (file.size === 0) {
      reject(new Error(`"${name}" is empty (0 bytes).`));
      return;
    }
    if (file.size > MAX_UPLOAD_BYTES) {
      reject(new Error(`"${name}" exceeds the 24 MB browser safety limit.`));
      return;
    }

    const objectUrl = URL.createObjectURL(file);
    const img = new Image();
    img.decoding = "async";
    img.onload = () => {
      const check = validateImageDimensions(img.naturalWidth, img.naturalHeight);
      if (!check.ok) {
        try { URL.revokeObjectURL(objectUrl); } catch { /* ignore */ }
        reject(new Error(check.error));
        return;
      }
      resolve({ img, objectUrl, name, width: check.width, height: check.height });
    };
    img.onerror = () => {
      try { URL.revokeObjectURL(objectUrl); } catch { /* ignore */ }
      reject(new Error(`Could not decode "${name}" as a valid image.`));
    };
    img.src = objectUrl;
  });
}

export function prepareRgbaFromSource(source, { maxEdge = 640 } = {}) {
  const natW = source.naturalWidth || source.width || 0;
  const natH = source.naturalHeight || source.height || 0;
  const { width, height } = computeBoundedDimensions(natW, natH, maxEdge);
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.fillStyle = "rgb(255, 255, 255)";
  ctx.fillRect(0, 0, width, height);
  ctx.drawImage(source, 0, 0, width, height);
  const imgData = ctx.getImageData(0, 0, width, height);
  const rgba = new Uint8ClampedArray(imgData.data);
  const rgb = new Uint8ClampedArray(width * height * 3);
  for (let i = 0, o = 0; i < rgba.length; i += 4, o += 3) {
    rgb[o] = rgba[i];
    rgb[o + 1] = rgba[i + 1];
    rgb[o + 2] = rgba[i + 2];
  }
  return { canvas, rgba, rgb, width, height };
}

/**
 * Deterministic image perturbation builder for Wild Edge Torture Stress-Test.
 */
export function buildPerturbedCanvas(source, kind, params = {}) {
  const { canvas, rgba, width, height } = prepareRgbaFromSource(source, { maxEdge: 512 });
  const ctx = canvas.getContext("2d", { willReadFrequently: true });

  if (kind === "downsample") {
    const factor = clampNumber(params.downsampleFactor ?? 4, 2, 8, 4);
    const sw = Math.max(16, Math.round(width / factor));
    const sh = Math.max(16, Math.round(height / factor));
    const small = document.createElement("canvas");
    small.width = sw;
    small.height = sh;
    const sctx = small.getContext("2d");
    sctx.imageSmoothingEnabled = true;
    sctx.imageSmoothingQuality = "medium";
    sctx.drawImage(canvas, 0, 0, sw, sh);
    ctx.clearRect(0, 0, width, height);
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(small, 0, 0, width, height);
    return canvas;
  }

  const out = new Uint8ClampedArray(rgba);
  const total = width * height;

  if (kind === "noise") {
    const sigma = clampNumber(params.noiseSigma ?? 28, 4, 72, 28);
    let seed = 133791;
    const nextRand = () => {
      seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
      return seed / 4294967296;
    };
    for (let i = 0; i < total; i++) {
      // Triangular zero-mean approximation (~unit variance scaled by sigma)
      const n = (nextRand() + nextRand() - 1) * sigma * 1.732;
      const o = i * 4;
      out[o] = clampNumber(Math.round(out[o] + n), 0, 255, out[o]);
      out[o + 1] = clampNumber(Math.round(out[o + 1] + n), 0, 255, out[o + 1]);
      out[o + 2] = clampNumber(Math.round(out[o + 2] + n), 0, 255, out[o + 2]);
      out[o + 3] = 255;
    }
  } else if (kind === "haze") {
    const amt = clampNumber(params.hazeAmount ?? 0.55, 0.1, 0.85, 0.55);
    const keep = 1 - amt;
    const veil = 188 * amt;
    for (let i = 0; i < total; i++) {
      const o = i * 4;
      out[o] = clampNumber(Math.round(out[o] * keep + veil), 0, 255, out[o]);
      out[o + 1] = clampNumber(Math.round(out[o + 1] * keep + veil), 0, 255, out[o + 1]);
      out[o + 2] = clampNumber(Math.round(out[o + 2] * keep + veil), 0, 255, out[o + 2]);
      out[o + 3] = 255;
    }
  } else if (kind === "backlight") {
    const strength = clampNumber(params.backlightStrength ?? 0.55, 0.15, 0.85, 0.55);
    const gamma = 1 + strength * 1.45;
    const bloomX = width * 0.52;
    const bloomY = height * 0.16;
    const maxR = Math.hypot(width, height) * 0.55;
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const idx = y * width + x;
        const o = idx * 4;
        const d = Math.hypot(x - bloomX, y - bloomY) / maxR;
        const flare = Math.max(0, 1 - d) ** 2.2 * 135 * strength;
        for (let c = 0; c < 3; c++) {
          const v = Math.pow(out[o + c] / 255, gamma) * 255 + flare;
          out[o + c] = clampNumber(Math.round(v), 0, 255, out[o + c]);
        }
        out[o + 3] = 255;
      }
    }
  }

  ctx.putImageData(new ImageData(out, width, height), 0, 0);
  return canvas;
}

// ── Theme-Aware Canvas Renderers (Zero Raw Hex Literals) ─────────────────────

function readToken(name, fallback) {
  if (typeof document === "undefined" || typeof getComputedStyle !== "function") return fallback;
  const val = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  return val || fallback;
}

export function drawCheckerboard(ctx, width, height, cellSize = 14) {
  const light = readToken("--bg-raised", "rgb(255, 255, 255)");
  const dark = readToken("--border", "rgb(220, 215, 206)");
  ctx.fillStyle = light;
  ctx.fillRect(0, 0, width, height);
  ctx.fillStyle = dark;
  for (let y = 0; y < height; y += cellSize) {
    const oddRow = ((y / cellSize) | 0) & 1;
    for (let x = oddRow ? cellSize : 0; x < width; x += cellSize * 2) {
      ctx.fillRect(x, y, cellSize, cellSize);
    }
  }
}

export function drawBackgroundPreset(ctx, width, height, presetId, customBgSource = null) {
  if (customBgSource) {
    const sw = customBgSource.naturalWidth || customBgSource.width || width;
    const sh = customBgSource.naturalHeight || customBgSource.height || height;
    const scale = Math.max(width / sw, height / sh);
    const dw = sw * scale;
    const dh = sh * scale;
    ctx.drawImage(customBgSource, (width - dw) / 2, (height - dh) / 2, dw, dh);
    return;
  }
  const preset = getBackgroundPreset(presetId);
  if (preset.kind === "checker") {
    drawCheckerboard(ctx, width, height, 14);
    return;
  }
  if (preset.kind === "gradient" && preset.rgb && preset.rgb2) {
    const grad = ctx.createLinearGradient(0, 0, width, height);
    grad.addColorStop(0, `rgb(${preset.rgb[0]}, ${preset.rgb[1]}, ${preset.rgb[2]})`);
    grad.addColorStop(1, `rgb(${preset.rgb2[0]}, ${preset.rgb2[1]}, ${preset.rgb2[2]})`);
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, width, height);
    return;
  }
  const [r, g, b] = preset.rgb || [255, 255, 255];
  ctx.fillStyle = `rgb(${r}, ${g}, ${b})`;
  ctx.fillRect(0, 0, width, height);
}

/**
 * Build an offscreen transparent RGBA cutout canvas from source + 0..255 alpha matte.
 */
export function buildTransparentCutoutCanvas(source, alphaU8, alphaW, alphaH, { maxEdge = 640 } = {}) {
  const { width, height } = computeBoundedDimensions(
    source.naturalWidth || source.width,
    source.naturalHeight || source.height,
    maxEdge,
  );
  const fgCanvas = document.createElement("canvas");
  fgCanvas.width = width;
  fgCanvas.height = height;
  const fctx = fgCanvas.getContext("2d", { willReadFrequently: true });
  fctx.drawImage(source, 0, 0, width, height);
  if (alphaU8 && alphaU8.length) {
    const imgData = fctx.getImageData(0, 0, width, height);
    const resampled = resampleUint8Map(alphaU8, alphaW, alphaH, width, height);
    const px = imgData.data;
    for (let i = 0; i < resampled.length; i++) {
      px[i * 4 + 3] = resampled[i];
    }
    fctx.putImageData(imgData, 0, 0);
  }
  return fgCanvas;
}

/**
 * Render the primary interactive BiRefNet viewport:
 * modes: "split" | "cutout" | "logits" | "alpha"
 */
export function renderMatteStageCanvas(
  canvas,
  source,
  {
    alphaU8 = null,
    alphaW = INPUT_SIZE,
    alphaH = INPUT_SIZE,
    mode = "split",
    splitPct = 50,
    bgPreset = "checker",
    customBgSource = null,
    heatmapBitmap = null,
    dropShadow = false,
    squarePad = false,
    loupePos = null,
    showLoupeBox = false,
    maxEdge = 640,
  } = {},
) {
  if (!canvas || !source) return null;
  const natW = source.naturalWidth || source.width || 512;
  const natH = source.naturalHeight || source.height || 512;
  let width;
  let height;
  if (squarePad) {
    width = Math.min(maxEdge, 560);
    height = width;
  } else {
    const bounded = computeBoundedDimensions(natW, natH, maxEdge);
    width = bounded.width;
    height = bounded.height;
  }

  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, width, height);

  // Compute source draw rect (centered with 8% margin when square-padded for e-commerce)
  let dx = 0;
  let dy = 0;
  let dw = width;
  let dh = height;
  if (squarePad) {
    const pad = Math.round(width * 0.08);
    const avail = width - pad * 2;
    const scale = Math.min(avail / natW, avail / natH);
    dw = Math.round(natW * scale);
    dh = Math.round(natH * scale);
    dx = Math.round((width - dw) / 2);
    dy = Math.round((height - dh) / 2);
  }

  if (!alphaU8) {
    drawBackgroundPreset(ctx, width, height, bgPreset, customBgSource);
    ctx.drawImage(source, dx, dy, dw, dh);
    return { width, height };
  }

  if (mode === "logits" && heatmapBitmap) {
    ctx.drawImage(heatmapBitmap, dx, dy, dw, dh);
  } else if (mode === "alpha") {
    const alphaCanvas = document.createElement("canvas");
    alphaCanvas.width = alphaW;
    alphaCanvas.height = alphaH;
    const actx = alphaCanvas.getContext("2d");
    const img = actx.createImageData(alphaW, alphaH);
    const px = img.data;
    for (let i = 0; i < alphaU8.length; i++) {
      const a = alphaU8[i];
      const o = i * 4;
      px[o] = a;
      px[o + 1] = a;
      px[o + 2] = a;
      px[o + 3] = 255;
    }
    actx.putImageData(img, 0, 0);
    ctx.fillStyle = "rgb(0, 0, 0)";
    ctx.fillRect(0, 0, width, height);
    ctx.drawImage(alphaCanvas, dx, dy, dw, dh);
  } else {
    const cutCanvas = buildTransparentCutoutCanvas(source, alphaU8, alphaW, alphaH, { maxEdge });
    drawBackgroundPreset(ctx, width, height, bgPreset, customBgSource);
    if (dropShadow) {
      ctx.save();
      ctx.shadowColor = "rgba(18, 16, 14, 0.34)";
      ctx.shadowBlur = Math.max(10, Math.round(width * 0.03));
      ctx.shadowOffsetX = 0;
      ctx.shadowOffsetY = Math.max(6, Math.round(height * 0.018));
      ctx.drawImage(cutCanvas, dx, dy, dw, dh);
      ctx.restore();
    } else {
      ctx.drawImage(cutCanvas, dx, dy, dw, dh);
    }

    if (mode === "split") {
      const splitX = Math.round((clampNumber(splitPct, 0, 100, 50) / 100) * width);
      ctx.save();
      ctx.beginPath();
      ctx.rect(0, 0, splitX, height);
      ctx.clip();
      ctx.drawImage(source, dx, dy, dw, dh);
      ctx.restore();

      const accent = readToken("--accent", "rgb(63, 53, 232)");
      ctx.save();
      ctx.strokeStyle = accent;
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      ctx.moveTo(splitX, 0);
      ctx.lineTo(splitX, height);
      ctx.stroke();

      // Draw crisp grab handle pill in the middle
      const hy = Math.round(height * 0.5);
      ctx.fillStyle = accent;
      ctx.beginPath();
      ctx.arc(splitX, hy, 14, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = readToken("--accent-ink", "rgb(255, 255, 255)");
      ctx.font = "700 12px system-ui, sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText("↔", splitX, hy);
      ctx.restore();
    }
  }

  if (showLoupeBox && loupePos) {
    const lx = clampNumber(loupePos.x, 0, 1, 0.5) * width;
    const ly = clampNumber(loupePos.y, 0, 1, 0.5) * height;
    const box = Math.round(Math.min(width, height) * 0.16);
    const half = Math.round(box / 2);
    const accent = readToken("--accent", "rgb(63, 53, 232)");
    ctx.save();
    ctx.strokeStyle = "rgba(255, 255, 255, 0.92)";
    ctx.lineWidth = 3.5;
    ctx.strokeRect(lx - half, ly - half, box, box);
    ctx.strokeStyle = accent;
    ctx.lineWidth = 1.8;
    ctx.strokeRect(lx - half, ly - half, box, box);
    ctx.restore();
  }

  return { width, height };
}

/**
 * Render 3 synchronized zoomed edge-detail loupes (Original | Alpha Matte | Checkerboard Cutout).
 */
export function renderLoupeTriptych(
  origCanvas,
  matteCanvas,
  cutCanvas,
  source,
  alphaU8,
  alphaW,
  alphaH,
  { normX = 0.5, normY = 0.5, zoom = 5 } = {},
) {
  if (!origCanvas || !matteCanvas || !cutCanvas || !source) return;
  const tile = 160;
  for (const c of [origCanvas, matteCanvas, cutCanvas]) {
    if (c.width !== tile || c.height !== tile) {
      c.width = tile;
      c.height = tile;
    }
  }
  const natW = source.naturalWidth || source.width || 512;
  const natH = source.naturalHeight || source.height || 512;
  const z = clampNumber(zoom, 2, 10, 5);
  const cropW = natW / z;
  const cropH = natH / z;
  const sx = clampNumber(normX * natW - cropW / 2, 0, Math.max(0, natW - cropW), 0);
  const sy = clampNumber(normY * natH - cropH / 2, 0, Math.max(0, natH - cropH), 0);

  const octx = origCanvas.getContext("2d");
  octx.imageSmoothingEnabled = false;
  octx.clearRect(0, 0, tile, tile);
  octx.drawImage(source, sx, sy, cropW, cropH, 0, 0, tile, tile);

  const mctx = matteCanvas.getContext("2d");
  const cctx = cutCanvas.getContext("2d");
  mctx.clearRect(0, 0, tile, tile);
  drawCheckerboard(cctx, tile, tile, 10);

  if (!alphaU8 || !alphaU8.length) {
    cctx.drawImage(source, sx, sy, cropW, cropH, 0, 0, tile, tile);
    return;
  }

  const aCanvas = document.createElement("canvas");
  aCanvas.width = alphaW;
  aCanvas.height = alphaH;
  const actx = aCanvas.getContext("2d");
  const aImg = actx.createImageData(alphaW, alphaH);
  const apx = aImg.data;
  for (let i = 0; i < alphaU8.length; i++) {
    const a = alphaU8[i];
    const o = i * 4;
    apx[o] = a;
    apx[o + 1] = a;
    apx[o + 2] = a;
    apx[o + 3] = 255;
  }
  actx.putImageData(aImg, 0, 0);

  const asx = (sx / natW) * alphaW;
  const asy = (sy / natH) * alphaH;
  const acw = (cropW / natW) * alphaW;
  const ach = (cropH / natH) * alphaH;
  mctx.imageSmoothingEnabled = false;
  mctx.drawImage(aCanvas, asx, asy, acw, ach, 0, 0, tile, tile);

  // Compose zoomed cutout
  const tmpCut = document.createElement("canvas");
  tmpCut.width = tile;
  tmpCut.height = tile;
  const tctx = tmpCut.getContext("2d", { willReadFrequently: true });
  tctx.drawImage(source, sx, sy, cropW, cropH, 0, 0, tile, tile);
  const cutData = tctx.getImageData(0, 0, tile, tile);
  const maskData = mctx.getImageData(0, 0, tile, tile);
  for (let i = 0; i < tile * tile; i++) {
    cutData.data[i * 4 + 3] = maskData.data[i * 4];
  }
  tctx.putImageData(cutData, 0, 0);
  cctx.drawImage(tmpCut, 0, 0);

  // Subtle center crosshair on all 3 loupes
  const accent = readToken("--accent", "rgb(63, 53, 232)");
  for (const ctx of [octx, mctx, cctx]) {
    ctx.save();
    ctx.strokeStyle = accent;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(tile / 2 - 8, tile / 2);
    ctx.lineTo(tile / 2 + 8, tile / 2);
    ctx.moveTo(tile / 2, tile / 2 - 8);
    ctx.lineTo(tile / 2, tile / 2 + 8);
    ctx.stroke();
    ctx.restore();
  }
}

/**
 * Render the 32-bin Saliency Logit Histogram with a live vertical threshold marker.
 */
export function renderLogitHistogram(canvas, histogram, histMin, histMax, thresholdLogit = 0) {
  if (!canvas) return;
  const w = 440;
  const h = 148;
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  const ctx = canvas.getContext("2d");
  const bg = readToken("--bg-secondary", "rgb(242, 239, 232)");
  const border = readToken("--border", "rgb(220, 215, 206)");
  const muted = readToken("--muted", "rgb(87, 83, 78)");
  const accent = readToken("--accent", "rgb(63, 53, 232)");
  const good = readToken("--good", "rgb(21, 108, 50)");
  const warn = readToken("--warn", "rgb(138, 90, 0)");

  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, w, h);

  const padL = 12;
  const padR = 12;
  const padT = 14;
  const padB = 26;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;

  ctx.strokeStyle = border;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(padL, padT + plotH);
  ctx.lineTo(padL + plotW, padT + plotH);
  ctx.stroke();

  if (!histogram || !histogram.length) {
    ctx.fillStyle = muted;
    ctx.font = "12px ui-monospace, monospace";
    ctx.textAlign = "center";
    ctx.fillText("Run inference to inspect 262,144 saliency logits", w / 2, h / 2);
    return;
  }

  const maxBin = Math.max(1, ...histogram);
  const bw = plotW / histogram.length;
  const span = histMax - histMin || 1;

  for (let i = 0; i < histogram.length; i++) {
    const val = histogram[i];
    const normH = Math.log1p(val) / Math.log1p(maxBin);
    const barH = Math.max(val > 0 ? 2 : 0, Math.round(normH * plotH));
    const binCenter = histMin + ((i + 0.5) / histogram.length) * span;
    ctx.fillStyle = binCenter >= thresholdLogit ? good : accent;
    ctx.globalAlpha = binCenter >= thresholdLogit ? 0.82 : 0.58;
    ctx.fillRect(
      Math.round(padL + i * bw) + 1,
      padT + plotH - barH,
      Math.max(2, Math.floor(bw) - 2),
      barH,
    );
  }
  ctx.globalAlpha = 1;

  // Threshold vertical line
  const tx = padL + clampNumber((thresholdLogit - histMin) / span, 0, 1, 0.5) * plotW;
  ctx.strokeStyle = warn;
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(tx, padT);
  ctx.lineTo(tx, padT + plotH);
  ctx.stroke();

  ctx.fillStyle = muted;
  ctx.font = "11px ui-monospace, monospace";
  ctx.textAlign = "left";
  ctx.fillText(`min ${histMin.toFixed(1)}`, padL, h - 8);
  ctx.textAlign = "center";
  ctx.fillStyle = warn;
  ctx.fillText(`th=${thresholdLogit.toFixed(1)}`, clampNumber(tx, 54, w - 54, w / 2), h - 8);
  ctx.textAlign = "right";
  ctx.fillStyle = muted;
  ctx.fillText(`max ${histMax >= 0 ? "+" : ""}${histMax.toFixed(1)}`, w - padR, h - 8);
}

/**
 * Render the Threshold Sweep Curve (FG Area % and Soft-Edge % across [-10, +10] logits).
 */
export function renderSweepCurve(canvas, curve, currentThreshold = 0) {
  if (!canvas) return;
  const w = 440;
  const h = 148;
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  const ctx = canvas.getContext("2d");
  const bg = readToken("--bg-secondary", "rgb(242, 239, 232)");
  const border = readToken("--border", "rgb(220, 215, 206)");
  const muted = readToken("--muted", "rgb(87, 83, 78)");
  const accent = readToken("--accent", "rgb(63, 53, 232)");
  const good = readToken("--good", "rgb(21, 108, 50)");
  const warn = readToken("--warn", "rgb(138, 90, 0)");

  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, w, h);

  const padL = 34;
  const padR = 14;
  const padT = 24;
  const padB = 26;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;

  ctx.strokeStyle = border;
  ctx.lineWidth = 1;
  ctx.strokeRect(padL, padT, plotW, plotH);

  if (!curve || !curve.length) {
    ctx.fillStyle = muted;
    ctx.font = "12px ui-monospace, monospace";
    ctx.textAlign = "center";
    ctx.fillText("Threshold sweep curve appears after inference", w / 2, h / 2);
    return;
  }

  const minT = curve[0].threshold;
  const maxT = curve[curve.length - 1].threshold;
  const spanT = maxT - minT || 1;
  const toX = (t) => padL + ((t - minT) / spanT) * plotW;
  const toY = (r) => padT + (1 - clampNumber(r, 0, 1, 0)) * plotH;

  // FG area curve
  ctx.strokeStyle = accent;
  ctx.lineWidth = 2.4;
  ctx.beginPath();
  curve.forEach((pt, idx) => {
    const x = toX(pt.threshold);
    const y = toY(pt.fgRatio);
    if (idx === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();

  // Soft-edge band curve (scaled 4x so subtle edge fractions are readable)
  ctx.strokeStyle = good;
  ctx.lineWidth = 1.8;
  ctx.beginPath();
  curve.forEach((pt, idx) => {
    const x = toX(pt.threshold);
    const y = toY(Math.min(1, pt.edgeRatio * 4));
    if (idx === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();

  // Active threshold hairline
  const curX = toX(clampNumber(currentThreshold, minT, maxT, 0));
  ctx.strokeStyle = warn;
  ctx.lineWidth = 1.8;
  ctx.beginPath();
  ctx.moveTo(curX, padT);
  ctx.lineTo(curX, padT + plotH);
  ctx.stroke();

  ctx.fillStyle = muted;
  ctx.font = "10px ui-monospace, monospace";
  ctx.textAlign = "right";
  ctx.fillText("100%", padL - 4, padT + 8);
  ctx.fillText("0%", padL - 4, padT + plotH);
  ctx.textAlign = "left";
  ctx.fillStyle = accent;
  ctx.fillText("■ FG Area %", padL, 14);
  ctx.fillStyle = good;
  ctx.fillText("■ Edge Band ×4", padL + 84, 14);
  ctx.fillStyle = muted;
  ctx.fillText(`${minT}`, padL, h - 8);
  ctx.textAlign = "center";
  ctx.fillText("0", toX(0), h - 8);
  ctx.textAlign = "right";
  ctx.fillText(`+${maxT}`, padL + plotW, h - 8);
}

/**
 * Render pixel-level difference map between baseline alpha and perturbed alpha for Wild Stress-Test.
 * Neutral dark/light = agreement; Warm amber = false-positive leak; Crimson = false-negative erosion.
 */
export function renderAlphaDiffCanvas(canvas, baseAlpha, testAlpha, w, h) {
  if (!canvas || !baseAlpha || !testAlpha) return;
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  const ctx = canvas.getContext("2d");
  const img = ctx.createImageData(w, h);
  const px = img.data;
  const total = w * h;
  for (let i = 0; i < total; i++) {
    const b = baseAlpha[i];
    const t = testAlpha[i];
    const diff = t - b;
    const absD = Math.abs(diff);
    const o = i * 4;
    if (absD < 18) {
      // Quiet agreement backdrop scaled by baseline silhouette
      const v = b >= 128 ? 64 : 26;
      px[o] = v;
      px[o + 1] = v;
      px[o + 2] = v + 6;
    } else if (diff > 0) {
      // False-positive leak (warm amber)
      const k = Math.min(1, absD / 180);
      px[o] = Math.round(90 + 160 * k);
      px[o + 1] = Math.round(62 + 122 * k);
      px[o + 2] = Math.round(24 + 20 * k);
    } else {
      // False-negative erosion (crimson)
      const k = Math.min(1, absD / 180);
      px[o] = Math.round(95 + 150 * k);
      px[o + 1] = Math.round(28 + 26 * k);
      px[o + 2] = Math.round(44 + 42 * k);
    }
    px[o + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
}

/**
 * Render perturbation preservation curves (Mask IoU & Edge Preservation % across 4 stress tests).
 */
export function renderPreservationChart(canvas, items) {
  if (!canvas) return;
  const w = 520;
  const h = 206;
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  const ctx = canvas.getContext("2d");
  const bg = readToken("--bg-secondary", "rgb(242, 239, 232)");
  const border = readToken("--border", "rgb(220, 215, 206)");
  const muted = readToken("--muted", "rgb(87, 83, 78)");
  const accent = readToken("--accent", "rgb(63, 53, 232)");
  const good = readToken("--good", "rgb(21, 108, 50)");

  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, w, h);

  const padL = 40;
  const padR = 16;
  const padT = 38;
  const padB = 34;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;

  ctx.strokeStyle = border;
  ctx.lineWidth = 1;
  ctx.strokeRect(padL, padT, plotW, plotH);

  if (!items || !items.length) {
    ctx.fillStyle = muted;
    ctx.font = "12px ui-monospace, monospace";
    ctx.textAlign = "center";
    ctx.fillText("Run the 4-perturbation stress test to plot IoU & edge preservation", w / 2, h / 2);
    return;
  }

  const groupW = plotW / items.length;
  const barW = Math.min(28, Math.floor(groupW * 0.28));

  for (let i = 0; i < items.length; i++) {
    const it = items[i];
    const cx = padL + (i + 0.5) * groupW;
    const iouH = Math.round(clampNumber(it.iou, 0, 1, 0) * plotH);
    const edgeH = Math.round(clampNumber(it.edgePreservation, 0, 1, 0) * plotH);

    ctx.fillStyle = accent;
    ctx.fillRect(Math.round(cx - barW - 3), padT + plotH - iouH, barW, iouH);
    ctx.fillStyle = good;
    ctx.fillRect(Math.round(cx + 3), padT + plotH - edgeH, barW, edgeH);

    ctx.fillStyle = muted;
    ctx.font = "11px ui-monospace, monospace";
    ctx.textAlign = "center";
    ctx.fillText(it.shortLabel, cx, h - 12);
    ctx.fillText(`${(it.iou * 100).toFixed(0)}%`, cx - barW / 2 - 3, padT + plotH - iouH - 5);
    ctx.fillText(`${(it.edgePreservation * 100).toFixed(0)}%`, cx + barW / 2 + 3, padT + plotH - edgeH - 5);
  }

  ctx.fillStyle = accent;
  ctx.font = "11px ui-monospace, monospace";
  ctx.textAlign = "left";
  ctx.fillText("■ Mask IoU", padL, 16);
  ctx.fillStyle = good;
  ctx.fillText("■ Edge Preservation", padL + 84, 16);
  ctx.fillStyle = muted;
  ctx.textAlign = "right";
  ctx.fillText("100%", padL - 5, padT + 8);
  ctx.fillText("0%", padL - 5, padT + plotH);
}

// ── Drag-Drop, Paste & Tracked Blob Download Helpers ─────────────────────────

export function wireDropZone({ dropZone, fileInput, onFiles, onReject, isLocked = () => false, multiple = false }) {
  if (!dropZone) return;
  const stop = (e) => {
    e.preventDefault();
    e.stopPropagation();
  };
  dropZone.addEventListener("dragenter", (e) => {
    stop(e);
    if (!isLocked()) dropZone.classList.add("is-dragover");
  });
  dropZone.addEventListener("dragover", (e) => {
    stop(e);
    if (!isLocked()) dropZone.classList.add("is-dragover");
  });
  dropZone.addEventListener("dragleave", (e) => {
    stop(e);
    dropZone.classList.remove("is-dragover");
  });
  dropZone.addEventListener("drop", (e) => {
    stop(e);
    dropZone.classList.remove("is-dragover");
    if (isLocked()) {
      onReject?.("Wait for the active pass to finish before dropping a new image.", { locked: true });
      return;
    }
    const list = Array.from(e.dataTransfer?.files || []);
    if (!list.length) {
      onReject?.("Dropped item contains no image file.", { locked: false });
      return;
    }
    onFiles(multiple ? list : [list[0]]);
  });
  if (fileInput) {
    fileInput.addEventListener("change", () => {
      const list = Array.from(fileInput.files || []);
      fileInput.value = "";
      if (!list.length) return;
      if (isLocked()) {
        onReject?.("Wait for the active pass to finish before loading another image.", { locked: true });
        return;
      }
      onFiles(multiple ? list : [list[0]]);
    });
  }
}

export function wirePasteImage({ onFiles, onReject, isLocked = () => false, multiple = false }) {
  if (typeof window === "undefined") return;
  window.addEventListener("paste", (e) => {
    const items = Array.from(e.clipboardData?.items || []);
    const files = [];
    for (const item of items) {
      if (item.kind === "file") {
        const f = item.getAsFile();
        if (f) files.push(f);
      }
    }
    if (!files.length) return;
    e.preventDefault();
    if (isLocked()) {
      onReject?.("Wait for the active pass to finish before pasting an image.", { locked: true });
      return;
    }
    onFiles(multiple ? files : [files[0]]);
  });
}

const activeBlobUrls = new Set();

export function triggerBlobDownload(blob, filename) {
  const url = URL.createObjectURL(blob);
  activeBlobUrls.add(url);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => {
    if (activeBlobUrls.has(url)) {
      activeBlobUrls.delete(url);
      try { URL.revokeObjectURL(url); } catch { /* ignore */ }
    }
  }, 4000);
}

export function revokePendingDownloads() {
  for (const url of activeBlobUrls) {
    try { URL.revokeObjectURL(url); } catch { /* ignore */ }
  }
  activeBlobUrls.clear();
}

export function exportCanvasPng(canvas, filename) {
  return new Promise((resolve) => {
    canvas.toBlob((blob) => {
      if (blob) triggerBlobDownload(blob, filename);
      resolve(Boolean(blob));
    }, "image/png");
  });
}

export async function exportMattePng(
  source,
  alphaU8,
  alphaW,
  alphaH,
  { bgPreset = "checker", customBgSource = null, dropShadow = false, squarePad = false, filename = "birefnet-cutout.png" } = {},
) {
  const natW = source.naturalWidth || source.width || 512;
  const natH = source.naturalHeight || source.height || 512;
  const maxEdge = 1024;
  const outCanvas = document.createElement("canvas");
  if (bgPreset === "checker" && !customBgSource && !squarePad && !dropShadow) {
    const cut = buildTransparentCutoutCanvas(source, alphaU8, alphaW, alphaH, { maxEdge });
    return exportCanvasPng(cut, filename);
  }
  const bounded = computeBoundedDimensions(natW, natH, maxEdge);
  const w = squarePad ? Math.max(bounded.width, bounded.height) : bounded.width;
  const h = squarePad ? w : bounded.height;
  outCanvas.width = w;
  outCanvas.height = h;
  const ctx = outCanvas.getContext("2d");
  if (bgPreset !== "checker" || customBgSource) {
    drawBackgroundPreset(ctx, w, h, bgPreset, customBgSource);
  }
  const cut = buildTransparentCutoutCanvas(source, alphaU8, alphaW, alphaH, { maxEdge });
  let dx = 0;
  let dy = 0;
  let dw = w;
  let dh = h;
  if (squarePad) {
    const pad = Math.round(w * 0.08);
    const avail = w - pad * 2;
    const scale = Math.min(avail / cut.width, avail / cut.height);
    dw = Math.round(cut.width * scale);
    dh = Math.round(cut.height * scale);
    dx = Math.round((w - dw) / 2);
    dy = Math.round((h - dh) / 2);
  }
  if (dropShadow) {
    ctx.save();
    ctx.shadowColor = "rgba(18, 16, 14, 0.34)";
    ctx.shadowBlur = Math.max(12, Math.round(w * 0.03));
    ctx.shadowOffsetY = Math.max(6, Math.round(h * 0.018));
    ctx.drawImage(cut, dx, dy, dw, dh);
    ctx.restore();
  } else {
    ctx.drawImage(cut, dx, dy, dw, dh);
  }
  return exportCanvasPng(outCanvas, filename);
}
