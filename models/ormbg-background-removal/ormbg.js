// Front-end controller for ORMBG Background Removal (/models/ormbg-background-removal/):
// - OrmbgEngine & ModnetStageClient with FIFO outbound serialization, coalesced load(),
//   worker-identity guards, error/messageerror + load-error teardown, and immediate-reject dispose().
// - Interactive before/after wipe compositor, alpha/soft-edge anatomy inspector, studio auto-crop
//   normalizer, Euclidean die-cut sticker & procedural backdrop renderer, dual-model matte diff
//   compositor, transparent-PNG white-flattening upload helper, and leak-free Blob downloads.
// Zero innerHTML assignments and zero raw hex colors in injected styles.

import {
  analyzeAlphaMatte,
  clampNumber,
  computeStudioCropLayout,
  DEVICE,
  dilateAlphaMask,
  DTYPE,
  INPUT_SIZE,
  validateImageDimensions,
} from "./ormbg-core.mjs";

const ORMBG_WORKER_URL = new URL("./worker.js", import.meta.url);
const MODNET_WORKER_URL = new URL("../modnet-portrait-matting/worker.js", import.meta.url);

export function closeBitmapSafe(bmp) {
  if (bmp && typeof bmp.close === "function") {
    try {
      bmp.close();
    } catch { /* ignore */ }
  }
}

export class OrmbgEngine {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this._loading = false;
    this._loadWaiters = [];
    this._pending = new Map();
    this._queue = [];
    this._inFlight = null;
    this._id = 0;
    this.onProgress = null;
    this.device = DEVICE;
    this.dtype = DTYPE;
    this.inputSize = INPUT_SIZE;
  }

  _ensureWorker() {
    if (this.worker) return this.worker;
    const worker = this._workerFactory
      ? this._workerFactory(ORMBG_WORKER_URL)
      : new Worker(ORMBG_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "ORMBG worker failed to start or crashed"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("ORMBG worker message deserialization failed"));
    });

    this.worker = worker;
    return worker;
  }

  _teardownWorker(err, { sendDispose = false } = {}) {
    this.ready = false;
    this._loading = false;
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
    this._rejectAll(err);
  }

  _rejectAll(err) {
    const waiters = this._loadWaiters;
    this._loadWaiters = [];
    for (const w of waiters) w.reject(err);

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
        this.worker.postMessage(job.payload);
        return;
      } catch (err) {
        this._pending.delete(job.id);
        if (this._inFlight === job.id) this._inFlight = null;
        job.reject(err instanceof Error ? err : new Error(String(err)));
      }
    }
  }

  _onMessage(msg) {
    if (!msg) return;
    if (msg.type === "progress") {
      this.onProgress?.(msg.p);
    } else if (msg.type === "ready") {
      this.ready = true;
      this._loading = false;
      this.device = msg.device || DEVICE;
      this.dtype = msg.dtype || DTYPE;
      this.inputSize = Number(msg.inputSize) || INPUT_SIZE;
      const info = { device: this.device, dtype: this.dtype, inputSize: this.inputSize };
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      for (const w of waiters) w.resolve(info);
      this._pumpQueue();
    } else if (msg.type === "result") {
      if (msg.id != null) {
        const p = this._pending.get(msg.id);
        if (!p) {
          closeBitmapSafe(msg.cutout);
          return;
        }
        this._pending.delete(msg.id);
        if (this._inFlight === msg.id) this._inFlight = null;
        const width = Number(msg.width) || 0;
        const height = Number(msg.height) || 0;
        const alpha = msg.alpha instanceof Uint8Array
          ? msg.alpha
          : new Uint8Array(msg.alpha || 0);
        const rgba = msg.rgba instanceof Uint8ClampedArray
          ? msg.rgba
          : msg.rgba
          ? new Uint8ClampedArray(msg.rgba)
          : null;
        const metrics = msg.metrics || analyzeAlphaMatte(alpha, width, height);
        p.resolve({
          width,
          height,
          rgba,
          alpha,
          cutout: msg.cutout || null,
          metrics,
          ms: Number(msg.ms) || 0,
          device: msg.device || this.device,
          dtype: msg.dtype || this.dtype,
          inputSize: Number(msg.inputSize) || this.inputSize,
        });
        this._pumpQueue();
      } else {
        closeBitmapSafe(msg.cutout);
      }
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "ORMBG worker error");
      if (msg.id != null) {
        const p = this._pending.get(msg.id);
        if (!p) return;
        this._pending.delete(msg.id);
        if (this._inFlight === msg.id) this._inFlight = null;
        p.reject(err);
        this._pumpQueue();
      } else if (!this.ready || this._loadWaiters.length > 0) {
        // Load-phase error: terminate & null worker so Retry always spawns a fresh worker.
        this._teardownWorker(err);
      } else {
        const firstKey = this._pending.keys().next().value;
        if (firstKey != null) {
          const p = this._pending.get(firstKey);
          this._pending.delete(firstKey);
          if (this._inFlight === firstKey) this._inFlight = null;
          p.reject(err);
          this._pumpQueue();
        }
      }
    }
  }

  /** Coalesced worker load; safe to call concurrently and after dispose/crash retries. */
  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) {
      return Promise.resolve({
        device: this.device,
        dtype: this.dtype,
        inputSize: this.inputSize,
      });
    }
    const worker = this._ensureWorker();
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (this._loadWaiters.length === 1 && !this._loading) {
        this._loading = true;
        worker.postMessage({ type: "load" });
      }
    });
  }

  /** Run ORMBG background removal (strictly FIFO-serialized per worker). */
  segment(image) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("ORMBG is not initialised yet."));
    }
    const id = ++this._id;
    const payload = { type: "segment", id, image };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, resolve, reject });
      this._pumpQueue();
    });
  }

  /** Terminate the worker and immediately reject every queued and in-flight promise cleanly. */
  dispose(reason = "ORMBG engine disposed") {
    this._teardownWorker(new Error(reason), { sendDispose: true });
  }
}

/**
 * Lifecycle-safe Stage 2 client reusing models/modnet-portrait-matting/worker.js
 * (Xenova/modnet, Apache-2.0, ~7 MB WASM q8 / ~25 MB WebGPU fp32 — zero weight duplication).
 * Enforces strict outbound FIFO serialization (<= 1 in-flight request to the legacy unserialized
 * MODNet worker), coalesced load() without redundant ready waits, worker-identity guards,
 * error/messageerror + load-error teardown, and immediate-reject dispose().
 */
export class ModnetStageClient {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this._loading = false;
    this._loadWaiters = [];
    this._pending = new Map();
    this._queue = [];
    this._inFlight = null;
    this._id = 0;
    this.onProgress = null;
    this.device = "wasm";
    this.dtype = "q8";
  }

  _ensureWorker() {
    if (this.worker) return this.worker;
    const worker = this._workerFactory
      ? this._workerFactory(MODNET_WORKER_URL)
      : new Worker(MODNET_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "MODNet worker failed to start or crashed"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("MODNet worker message deserialization failed"));
    });

    this.worker = worker;
    return worker;
  }

  _teardownWorker(err) {
    this.ready = false;
    this._loading = false;
    const w = this.worker;
    this.worker = null;
    if (w) {
      try {
        w.terminate();
      } catch { /* ignore */ }
    }
    this._rejectAll(err);
  }

  _rejectAll(err) {
    const waiters = this._loadWaiters;
    this._loadWaiters = [];
    for (const w of waiters) w.reject(err);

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
        this.worker.postMessage(job.payload);
        return;
      } catch (err) {
        this._pending.delete(job.id);
        if (this._inFlight === job.id) this._inFlight = null;
        job.reject(err instanceof Error ? err : new Error(String(err)));
      }
    }
  }

  _onMessage(msg) {
    if (!msg) return;
    if (msg.type === "progress") {
      this.onProgress?.(msg.p);
    } else if (msg.type === "ready") {
      this.ready = true;
      this._loading = false;
      this.device = msg.device || "wasm";
      this.dtype = msg.dtype || "q8";
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      for (const w of waiters) w.resolve({ device: this.device, dtype: this.dtype });
      this._pumpQueue();
    } else if (msg.type === "result") {
      if (msg.id != null) {
        const p = this._pending.get(msg.id);
        if (!p) {
          closeBitmapSafe(msg.cutout);
          return;
        }
        this._pending.delete(msg.id);
        if (this._inFlight === msg.id) this._inFlight = null;
        const width = Number(msg.width) || 0;
        const height = Number(msg.height) || 0;
        const alpha = msg.alpha instanceof Uint8Array
          ? msg.alpha
          : new Uint8Array(msg.alpha || 0);
        const metrics = analyzeAlphaMatte(alpha, width, height);
        p.resolve({
          width,
          height,
          alpha,
          cutout: msg.cutout || null,
          metrics,
          ms: Number(msg.ms) || 0,
          device: msg.device || this.device,
          dtype: msg.dtype || this.dtype,
        });
        this._pumpQueue();
      } else {
        closeBitmapSafe(msg.cutout);
      }
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "MODNet worker error");
      if (msg.id != null) {
        const p = this._pending.get(msg.id);
        if (!p) return;
        this._pending.delete(msg.id);
        if (this._inFlight === msg.id) this._inFlight = null;
        p.reject(err);
        this._pumpQueue();
      } else if (!this.ready || this._loadWaiters.length > 0) {
        this._teardownWorker(err);
      } else {
        const firstKey = this._pending.keys().next().value;
        if (firstKey != null) {
          const p = this._pending.get(firstKey);
          this._pending.delete(firstKey);
          if (this._inFlight === firstKey) this._inFlight = null;
          p.reject(err);
          this._pumpQueue();
        }
      }
    }
  }

  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) {
      return Promise.resolve({ device: this.device, dtype: this.dtype });
    }
    const worker = this._ensureWorker();
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (this._loadWaiters.length === 1 && !this._loading) {
        this._loading = true;
        worker.postMessage({ type: "load" });
      }
    });
  }

  /** Run MODNet portrait matting via modnet-portrait-matting/worker.js ({ type: "run", id, image }). */
  segment(image) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("MODNet is not initialised yet."));
    }
    const id = ++this._id;
    const payload = { type: "run", id, image };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, resolve, reject });
      this._pumpQueue();
    });
  }

  dispose(reason = "MODNet stage disposed") {
    this._teardownWorker(new Error(reason));
  }
}

// ── Image Loading & Upload Flattening Helpers ────────────────────────────────────────────────

/** Decode a URL or Data URL into an HTMLImageElement with verified non-zero natural dimensions. */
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

/** Read a local File/Blob into a Data URL string (safe to pass across Web Workers). */
export function fileToDataUrl(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result));
    reader.onerror = () => reject(new Error("Could not read selected file"));
    reader.readAsDataURL(file);
  });
}

/**
 * Decode a local uploaded image file and flatten alpha transparency onto an opaque white
 * canvas so transparent PNG/WebP/SVG uploads feed clean RGB pixels into ORMBG / MODNet
 * preprocessing. Rejects 0x0 images cleanly.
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

/** Resolve a relative asset URL to an absolute http(s) URL safe for Web Worker fetch. */
export function toAbsoluteAssetUrl(relativePath) {
  return new URL(relativePath, location.href).href;
}

/** Map a pointer event's (clientX, clientY) onto natural canvas pixel coordinates. */
export function canvasPointerToImageCoords(canvas, clientX, clientY) {
  const rect = canvas.getBoundingClientRect();
  if (!rect.width || !rect.height) return { x: 0, y: 0 };
  const x = Math.max(0, Math.min(canvas.width - 1, Math.floor(((clientX - rect.left) / rect.width) * canvas.width)));
  const y = Math.max(0, Math.min(canvas.height - 1, Math.floor(((clientY - rect.top) / rect.height) * canvas.height)));
  return { x, y };
}

// ── Canvas 2D Renderers ──────────────────────────────────────────────────────────────────────

/** Paint a light/dark-aware transparency checkerboard into ctx. */
export function paintCheckerboard(ctx, w, h, cell = 16) {
  const dark = typeof matchMedia === "function" && matchMedia("(prefers-color-scheme: dark)").matches;
  const a = dark ? "rgb(44 40 36)" : "rgb(230 226 218)";
  const b = dark ? "rgb(31 28 25)" : "rgb(248 246 240)";
  ctx.fillStyle = b;
  ctx.fillRect(0, 0, w, h);
  ctx.fillStyle = a;
  for (let y = 0; y < h; y += cell) {
    const rowShift = ((y / cell) & 1) ? cell : 0;
    for (let x = rowShift; x < w; x += cell * 2) {
      ctx.fillRect(x, y, cell, cell);
    }
  }
}

/** Build an offscreen canvas stamped with source photo + alpha channel when no ImageBitmap exists. */
function buildCutoutOffscreen(img, rgba, alpha, w, h) {
  const off = document.createElement("canvas");
  off.width = w;
  off.height = h;
  const octx = off.getContext("2d");
  if (rgba && rgba.length >= w * h * 4) {
    octx.putImageData(new ImageData(rgba, w, h), 0, 0);
    return off;
  }
  octx.drawImage(img, 0, 0, w, h);
  if (alpha && alpha.length >= w * h) {
    const id = octx.getImageData(0, 0, w, h);
    for (let i = 0; i < w * h; i++) id.data[i * 4 + 3] = alpha[i];
    octx.putImageData(id, 0, 0);
  }
  return off;
}

/** Draw alpha grayscale or soft-edge highlight band into ctx at (0, 0, w, h). */
function paintAlphaVisualization(ctx, alpha, w, h, mode) {
  const id = ctx.createImageData(w, h);
  const px = id.data;
  const total = w * h;
  if (mode === "edge") {
    for (let i = 0; i < total; i++) {
      const a = alpha[i];
      const o = i * 4;
      if (a > 25 && a < 230) {
        // Soft transition band highlighted in vivid indigo-sky
        px[o] = 74;
        px[o + 1] = 114;
        px[o + 2] = 248;
        px[o + 3] = 255;
      } else if (a >= 230) {
        px[o] = 232;
        px[o + 1] = 229;
        px[o + 2] = 222;
        px[o + 3] = 255;
      } else {
        px[o] = 26;
        px[o + 1] = 25;
        px[o + 2] = 23;
        px[o + 3] = 255;
      }
    }
  } else {
    for (let i = 0; i < total; i++) {
      const a = alpha[i];
      const o = i * 4;
      px[o] = a;
      px[o + 1] = a;
      px[o + 2] = a;
      px[o + 3] = 255;
    }
  }
  ctx.putImageData(id, 0, 0);
}

/**
 * Overview Before/After Wipe Comparison Renderer:
 * Left side [0 .. splitX] = Original input image
 * Right side [splitX .. W] = Live cutout over selected backdrop ("checker" | "white" | "slate" | "alpha" | "edge")
 * When splitRatio === 0, full cutout is shown; when splitRatio === 1, full original is shown.
 */
export function drawMatteComparisonCanvas(
  canvas,
  img,
  result,
  { viewMode = "checker", splitRatio = 0.0 } = {},
) {
  if (!canvas || !img) return;
  const W = result?.width || img.naturalWidth || img.width || 1;
  const H = result?.height || img.naturalHeight || img.height || 1;
  if (canvas.width !== W || canvas.height !== H) {
    canvas.width = W;
    canvas.height = H;
  }
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, W, H);

  if (!result) {
    ctx.drawImage(img, 0, 0, W, H);
    return;
  }

  // Draw full processed cutout/matte first
  if (viewMode === "alpha" || viewMode === "edge") {
    paintAlphaVisualization(ctx, result.alpha, W, H, viewMode);
  } else {
    if (viewMode === "white") {
      ctx.fillStyle = "rgb(255 255 255)";
      ctx.fillRect(0, 0, W, H);
    } else if (viewMode === "slate") {
      ctx.fillStyle = "rgb(28 31 40)";
      ctx.fillRect(0, 0, W, H);
    } else {
      paintCheckerboard(ctx, W, H, Math.max(12, Math.round(Math.min(W, H) / 48)));
    }
    if (result.cutout) {
      ctx.drawImage(result.cutout, 0, 0, W, H);
    } else {
      const off = buildCutoutOffscreen(img, result.rgba, result.alpha, W, H);
      ctx.drawImage(off, 0, 0, W, H);
    }
  }

  // Overlay original on left [0 .. splitX] when wipe > 0
  const split = clampNumber(splitRatio, 0, 1, 0);
  if (split > 0.005) {
    const splitX = Math.round(W * split);
    ctx.save();
    ctx.beginPath();
    ctx.rect(0, 0, splitX, H);
    ctx.clip();
    ctx.drawImage(img, 0, 0, W, H);
    ctx.restore();

    if (split < 0.995) {
      const scale = Math.max(1, Math.min(W, H) / 480);
      const lineW = Math.max(2, Math.round(scale * 2.5));
      ctx.save();
      ctx.strokeStyle = "rgba(255, 255, 255, 0.95)";
      ctx.lineWidth = lineW + 2;
      ctx.beginPath();
      ctx.moveTo(splitX, 0);
      ctx.lineTo(splitX, H);
      ctx.stroke();

      ctx.strokeStyle = "hsl(243 82% 52%)";
      ctx.lineWidth = lineW;
      ctx.beginPath();
      ctx.moveTo(splitX, 0);
      ctx.lineTo(splitX, H);
      ctx.stroke();

      // Pill labels on either side of the wipe
      const fontSize = Math.max(12, Math.round(scale * 13));
      ctx.font = `700 ${fontSize}px "Avenir Next", "Segoe UI", system-ui, sans-serif`;
      const padX = Math.round(fontSize * 0.55);
      const padY = Math.round(fontSize * 0.3);
      const drawBadge = (text, bx, alignRight) => {
        const tw = ctx.measureText(text).width + padX * 2;
        const th = fontSize + padY * 2;
        const x = alignRight ? Math.max(8, bx - tw - 10) : Math.min(W - tw - 8, bx + 10);
        const y = Math.round(12 * scale);
        ctx.fillStyle = "rgba(25, 24, 22, 0.78)";
        ctx.fillRect(x, y, tw, th);
        ctx.fillStyle = "rgb(255 255 255)";
        ctx.textBaseline = "top";
        ctx.fillText(text, x + padX, y + padY);
      };
      if (splitX > 90 * scale) drawBadge("Original", splitX, true);
      if (W - splitX > 90 * scale) drawBadge("ORMBG Cutout", splitX, false);
      ctx.restore();
    }
  }
}

/**
 * Basics Route Renderer:
 * Visualizes refined alpha as "matte" (grayscale), "edge" (soft-edge band), "checker" (cutout),
 * or "rubylith" (crimson mask over photo), plus optional pixel probe crosshair.
 */
export function drawRefinedAlphaCanvas(
  canvas,
  img,
  rgba,
  refinedAlpha,
  w,
  h,
  { viewMode = "matte", probePoint = null } = {},
) {
  if (!canvas || !img) return;
  const W = w || img.naturalWidth || 1;
  const H = h || img.naturalHeight || 1;
  if (canvas.width !== W || canvas.height !== H) {
    canvas.width = W;
    canvas.height = H;
  }
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, W, H);

  if (!refinedAlpha || refinedAlpha.length < W * H) {
    ctx.drawImage(img, 0, 0, W, H);
    return;
  }

  if (viewMode === "matte" || viewMode === "edge") {
    paintAlphaVisualization(ctx, refinedAlpha, W, H, viewMode);
  } else if (viewMode === "rubylith") {
    ctx.drawImage(img, 0, 0, W, H);
    const id = ctx.getImageData(0, 0, W, H);
    const px = id.data;
    const total = W * H;
    for (let i = 0; i < total; i++) {
      const bgFactor = (255 - refinedAlpha[i]) / 255;
      if (bgFactor <= 0.01) continue;
      const o = i * 4;
      const blend = bgFactor * 0.68;
      px[o] = Math.round(px[o] * (1 - blend) + 196 * blend);
      px[o + 1] = Math.round(px[o + 1] * (1 - blend) + 36 * blend);
      px[o + 2] = Math.round(px[o + 2] * (1 - blend) + 52 * blend);
    }
    ctx.putImageData(id, 0, 0);
  } else {
    // Checkerboard cutout with refined alpha
    paintCheckerboard(ctx, W, H, Math.max(12, Math.round(Math.min(W, H) / 48)));
    const off = document.createElement("canvas");
    off.width = W;
    off.height = H;
    const octx = off.getContext("2d");
    if (rgba && rgba.length >= W * H * 4) {
      const copy = new Uint8ClampedArray(rgba);
      for (let i = 0; i < W * H; i++) copy[i * 4 + 3] = refinedAlpha[i];
      octx.putImageData(new ImageData(copy, W, H), 0, 0);
    } else {
      octx.drawImage(img, 0, 0, W, H);
      const id = octx.getImageData(0, 0, W, H);
      for (let i = 0; i < W * H; i++) id.data[i * 4 + 3] = refinedAlpha[i];
      octx.putImageData(id, 0, 0);
    }
    ctx.drawImage(off, 0, 0, W, H);
  }

  if (probePoint && Number.isFinite(probePoint.x) && Number.isFinite(probePoint.y)) {
    const px = clampNumber(probePoint.x, 0, W - 1, 0);
    const py = clampNumber(probePoint.y, 0, H - 1, 0);
    const r = Math.max(8, Math.round(Math.min(W, H) * 0.02));
    ctx.save();
    ctx.strokeStyle = "rgba(255, 255, 255, 0.95)";
    ctx.lineWidth = Math.max(3, Math.round(r * 0.28));
    ctx.beginPath();
    ctx.arc(px, py, r, 0, Math.PI * 2);
    ctx.stroke();

    ctx.strokeStyle = "hsl(243 82% 52%)";
    ctx.lineWidth = Math.max(1.8, Math.round(r * 0.14));
    ctx.beginPath();
    ctx.arc(px, py, r, 0, Math.PI * 2);
    ctx.moveTo(px - r * 1.6, py);
    ctx.lineTo(px + r * 1.6, py);
    ctx.moveTo(px, py - r * 1.6);
    ctx.lineTo(px, py + r * 1.6);
    ctx.stroke();
    ctx.restore();
  }
}

/**
 * Practical Route Studio Asset Normalizer:
 * Auto-crops tightly to the subject bounding box, centers inside uniform padding & target aspect
 * ratio ("tight" | "1:1" | "4:5" | "16:9"), applies optional backdrop & soft drop shadow,
 * and returns { canvas, layout } ready for display or PNG export.
 */
export function renderStudioExportCanvas(
  img,
  rgba,
  alpha,
  w,
  h,
  {
    bbox,
    paddingPct = 12,
    aspect = "tight",
    backdrop = "transparent",
    shadow = true,
    cutout = null,
    forDisplay = false,
  } = {},
) {
  const layout = computeStudioCropLayout(bbox, w, h, { paddingPct, aspect });
  const out = document.createElement("canvas");
  out.width = layout.canvasWidth;
  out.height = layout.canvasHeight;
  const ctx = out.getContext("2d");

  if (backdrop === "white") {
    ctx.fillStyle = "rgb(255 255 255)";
    ctx.fillRect(0, 0, layout.canvasWidth, layout.canvasHeight);
  } else if (backdrop === "alabaster") {
    ctx.fillStyle = "rgb(249 248 244)";
    ctx.fillRect(0, 0, layout.canvasWidth, layout.canvasHeight);
  } else if (backdrop === "dark") {
    ctx.fillStyle = "rgb(28 30 38)";
    ctx.fillRect(0, 0, layout.canvasWidth, layout.canvasHeight);
  } else if (forDisplay) {
    paintCheckerboard(
      ctx,
      layout.canvasWidth,
      layout.canvasHeight,
      Math.max(12, Math.round(Math.min(layout.canvasWidth, layout.canvasHeight) / 40)),
    );
  }

  const subjectSource = cutout || buildCutoutOffscreen(img, rgba, alpha, w, h);
  ctx.save();
  if (shadow && backdrop !== "transparent") {
    const blur = Math.max(8, Math.round(Math.max(layout.canvasWidth, layout.canvasHeight) * 0.022));
    ctx.shadowColor = backdrop === "dark" ? "rgba(0, 0, 0, 0.55)" : "rgba(25, 24, 22, 0.22)";
    ctx.shadowBlur = blur;
    ctx.shadowOffsetX = 0;
    ctx.shadowOffsetY = Math.round(blur * 0.45);
  }
  ctx.drawImage(
    subjectSource,
    layout.srcX,
    layout.srcY,
    layout.srcW,
    layout.srcH,
    layout.dstX,
    layout.dstY,
    layout.dstW,
    layout.dstH,
  );
  ctx.restore();

  return { canvas: out, layout };
}

/** Named sticker outline RGB palettes (zero raw hex). */
export const STICKER_COLORS = Object.freeze({
  white: { label: "Vinyl White", rgb: [255, 255, 255] },
  cream: { label: "Warm Cream", rgb: [248, 244, 232] },
  indigo: { label: "Accent Indigo", rgb: [63, 53, 232] },
  gold: { label: "Sticker Gold", rgb: [245, 194, 66] },
  mint: { label: "Mint", rgb: [68, 204, 152] },
  noir: { label: "Charcoal", rgb: [28, 27, 26] },
});

function buildSolidMaskCanvas(dilatedAlpha, w, h, rgb) {
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  const ctx = c.getContext("2d");
  const id = ctx.createImageData(w, h);
  const px = id.data;
  const [r, g, b] = rgb;
  for (let i = 0; i < w * h; i++) {
    const a = dilatedAlpha[i];
    if (a === 0) continue;
    const o = i * 4;
    px[o] = r;
    px[o + 1] = g;
    px[o + 2] = b;
    px[o + 3] = a;
  }
  ctx.putImageData(id, 0, 0);
  return c;
}

function paintProceduralBackdrop(ctx, w, h, mode) {
  if (mode === "transparent") {
    paintCheckerboard(ctx, w, h, Math.max(14, Math.round(Math.min(w, h) / 42)));
    return;
  }
  if (mode === "editorial") {
    const grad = ctx.createLinearGradient(0, 0, 0, h);
    grad.addColorStop(0, "rgb(249 246 238)");
    grad.addColorStop(1, "rgb(232 225 210)");
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, w, h);
    return;
  }
  if (mode === "blueprint") {
    ctx.fillStyle = "rgb(24 34 74)";
    ctx.fillRect(0, 0, w, h);
    const step = Math.max(24, Math.round(Math.min(w, h) / 20));
    ctx.strokeStyle = "rgba(140, 180, 255, 0.22)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let x = step; x < w; x += step) {
      ctx.moveTo(x, 0);
      ctx.lineTo(x, h);
    }
    for (let y = step; y < h; y += step) {
      ctx.moveTo(0, y);
      ctx.lineTo(w, y);
    }
    ctx.stroke();
    return;
  }
  if (mode === "sunset") {
    const grad = ctx.createLinearGradient(0, 0, w, h);
    grad.addColorStop(0, "rgb(63 53 232)");
    grad.addColorStop(0.52, "rgb(196 76 124)");
    grad.addColorStop(1, "rgb(245 178 88)");
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, w, h);
    return;
  }
  // "spotlight" dark studio radial gradient
  const rad = ctx.createRadialGradient(w * 0.5, h * 0.45, Math.min(w, h) * 0.08, w * 0.5, h * 0.5, Math.max(w, h) * 0.72);
  rad.addColorStop(0, "rgb(58 62 78)");
  rad.addColorStop(1, "rgb(18 19 24)");
  ctx.fillStyle = rad;
  ctx.fillRect(0, 0, w, h);
}

/**
 * Wild Route Die-Cut Sticker & Depth-Backdrop Studio Renderer:
 * Uses our O(W*H) Euclidean distance transform to paint smooth double-layer die-cut borders,
 * cast drop shadows, procedural studio/editorial backdrops, and interactive subject scale/offset.
 */
export function renderStickerCanvas(
  canvas,
  img,
  rgba,
  alpha,
  w,
  h,
  {
    cutout = null,
    outlinePx = 16,
    outlineColorKey = "white",
    outerTrimPx = 4,
    outerTrimColorKey = "indigo",
    shadowBlur = 18,
    backdropMode = "editorial",
    scale = 0.88,
    offsetX = 0,
    offsetY = 0,
    transparentExport = false,
  } = {},
) {
  if (!canvas || !img) return;
  const W = w || img.naturalWidth || 1;
  const H = h || img.naturalHeight || 1;
  if (canvas.width !== W || canvas.height !== H) {
    canvas.width = W;
    canvas.height = H;
  }
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, W, H);

  if (!transparentExport) {
    paintProceduralBackdrop(ctx, W, H, backdropMode);
  }

  if (!alpha || alpha.length < W * H) {
    ctx.drawImage(img, 0, 0, W, H);
    return;
  }

  // Scale outline radius proportionally to natural image resolution so 16px looks consistent across sizes.
  const resScale = Math.max(0.6, Math.min(2.2, Math.max(W, H) / 1000));
  const innerR = Math.round(clampNumber(outlinePx, 0, 40, 16) * resScale);
  const trimR = Math.round(clampNumber(outerTrimPx, 0, 18, 0) * resScale);

  // Build sticker composite on an offscreen canvas so shadow applies uniformly to the whole sticker!
  const sticker = document.createElement("canvas");
  sticker.width = W;
  sticker.height = H;
  const sctx = sticker.getContext("2d");

  if (innerR > 0 && trimR > 0) {
    const outerDil = dilateAlphaMask(alpha, W, H, innerR + trimR, { threshold: 128 });
    const trimColor = (STICKER_COLORS[outerTrimColorKey] || STICKER_COLORS.indigo).rgb;
    sctx.drawImage(buildSolidMaskCanvas(outerDil, W, H, trimColor), 0, 0);
  }

  if (innerR > 0) {
    const innerDil = dilateAlphaMask(alpha, W, H, innerR, { threshold: 128 });
    const innerColor = (STICKER_COLORS[outlineColorKey] || STICKER_COLORS.white).rgb;
    sctx.drawImage(buildSolidMaskCanvas(innerDil, W, H, innerColor), 0, 0);
  }

  const subjectSource = cutout || buildCutoutOffscreen(img, rgba, alpha, W, H);
  sctx.drawImage(subjectSource, 0, 0, W, H);

  // Composite positioned + scaled sticker with drop shadow onto main canvas
  const sc = clampNumber(scale, 0.45, 1.3, 0.88);
  const dx = Math.round((W * (1 - sc)) / 2 + W * clampNumber(offsetX, -0.35, 0.35, 0));
  const dy = Math.round((H * (1 - sc)) / 2 + H * clampNumber(offsetY, -0.35, 0.35, 0));
  const dw = Math.round(W * sc);
  const dh = Math.round(H * sc);

  ctx.save();
  const sBlur = Math.round(clampNumber(shadowBlur, 0, 40, 18) * resScale);
  if (sBlur > 0) {
    ctx.shadowColor = "rgba(18, 18, 22, 0.36)";
    ctx.shadowBlur = sBlur;
    ctx.shadowOffsetX = 0;
    ctx.shadowOffsetY = Math.round(sBlur * 0.4);
  }
  ctx.drawImage(sticker, 0, 0, W, H, dx, dy, dw, dh);
  ctx.restore();
}

/**
 * Multi-Model Head-to-Head Comparison Renderer (ORMBG IS-Net vs MODNet Portrait Matting):
 *   - "diff":   Consensus foreground (emerald tint), ORMBG-only (indigo), MODNet-only (warm amber)
 *   - "split":  Interactive wipe — ORMBG cutout on left, MODNet cutout on right over checkerboard
 *   - "ormbg":  ORMBG cutout over checkerboard
 *   - "modnet": MODNet cutout over checkerboard
 */
export function drawDiffComparisonCanvas(
  canvas,
  img,
  ormbgRes,
  modnetRes,
  { viewMode = "diff", splitRatio = 0.5 } = {},
) {
  if (!canvas || !img) return;
  const W = ormbgRes?.width || modnetRes?.width || img.naturalWidth || 1;
  const H = ormbgRes?.height || modnetRes?.height || img.naturalHeight || 1;
  if (canvas.width !== W || canvas.height !== H) {
    canvas.width = W;
    canvas.height = H;
  }
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, W, H);

  if (!ormbgRes && !modnetRes) {
    ctx.drawImage(img, 0, 0, W, H);
    return;
  }

  const drawSingle = (res) => {
    paintCheckerboard(ctx, W, H, Math.max(12, Math.round(Math.min(W, H) / 48)));
    if (!res) {
      ctx.drawImage(img, 0, 0, W, H);
      return;
    }
    if (res.cutout) {
      ctx.drawImage(res.cutout, 0, 0, W, H);
    } else {
      ctx.drawImage(buildCutoutOffscreen(img, res.rgba, res.alpha, W, H), 0, 0, W, H);
    }
  };

  if (viewMode === "ormbg") {
    drawSingle(ormbgRes);
    return;
  }
  if (viewMode === "modnet") {
    drawSingle(modnetRes);
    return;
  }

  if (viewMode === "split" && ormbgRes && modnetRes) {
    paintCheckerboard(ctx, W, H, Math.max(12, Math.round(Math.min(W, H) / 48)));
    const splitX = Math.round(W * clampNumber(splitRatio, 0, 1, 0.5));
    const ormbgSrc = ormbgRes.cutout || buildCutoutOffscreen(img, ormbgRes.rgba, ormbgRes.alpha, W, H);
    const modnetSrc = modnetRes.cutout || buildCutoutOffscreen(img, null, modnetRes.alpha, W, H);

    ctx.save();
    ctx.beginPath();
    ctx.rect(0, 0, splitX, H);
    ctx.clip();
    ctx.drawImage(ormbgSrc, 0, 0, W, H);
    ctx.restore();

    ctx.save();
    ctx.beginPath();
    ctx.rect(splitX, 0, W - splitX, H);
    ctx.clip();
    ctx.drawImage(modnetSrc, 0, 0, W, H);
    ctx.restore();

    const scale = Math.max(1, Math.min(W, H) / 480);
    ctx.save();
    ctx.strokeStyle = "rgba(255, 255, 255, 0.95)";
    ctx.lineWidth = Math.max(3, Math.round(scale * 3.5));
    ctx.beginPath();
    ctx.moveTo(splitX, 0);
    ctx.lineTo(splitX, H);
    ctx.stroke();

    ctx.strokeStyle = "hsl(243 82% 52%)";
    ctx.lineWidth = Math.max(2, Math.round(scale * 2));
    ctx.beginPath();
    ctx.moveTo(splitX, 0);
    ctx.lineTo(splitX, H);
    ctx.stroke();

    const fontSize = Math.max(12, Math.round(scale * 13));
    ctx.font = `700 ${fontSize}px "Avenir Next", "Segoe UI", system-ui, sans-serif`;
    const padX = Math.round(fontSize * 0.55);
    const padY = Math.round(fontSize * 0.28);
    const drawTag = (text, bg, xLeft) => {
      const tw = ctx.measureText(text).width + padX * 2;
      const th = fontSize + padY * 2;
      const x = xLeft ? Math.max(8, splitX - tw - 10) : Math.min(W - tw - 8, splitX + 10);
      const y = Math.round(12 * scale);
      ctx.fillStyle = bg;
      ctx.fillRect(x, y, tw, th);
      ctx.fillStyle = "rgb(255 255 255)";
      ctx.textBaseline = "top";
      ctx.fillText(text, x + padX, y + padY);
    };
    if (splitX > 90 * scale) drawTag("ORMBG (IS-Net)", "hsl(243 82% 52%)", true);
    if (W - splitX > 90 * scale) drawTag("MODNet (Portrait)", "hsl(28 90% 42%)", false);
    ctx.restore();
    return;
  }

  // Disagreement heatmap (requires both aligned mattes; falls back to whichever single stage ran)
  if (!ormbgRes || !modnetRes || ormbgRes.alpha.length !== modnetRes.alpha.length) {
    drawSingle(ormbgRes || modnetRes);
    return;
  }

  ctx.drawImage(img, 0, 0, W, H);
  const id = ctx.getImageData(0, 0, W, H);
  const px = id.data;
  const a1 = ormbgRes.alpha;
  const a2 = modnetRes.alpha;
  const total = W * H;

  for (let i = 0; i < total; i++) {
    const o = i * 4;
    const f1 = a1[i] >= 128;
    const f2 = a2[i] >= 128;
    if (f1 && f2) {
      // Consensus foreground: preserve photo with subtle emerald clarity
      px[o] = Math.round(px[o] * 0.84 + 24 * 0.16);
      px[o + 1] = Math.round(px[o + 1] * 0.84 + 168 * 0.16);
      px[o + 2] = Math.round(px[o + 2] * 0.84 + 96 * 0.16);
    } else if (f1 && !f2) {
      // ORMBG-only foreground: vivid indigo highlight
      px[o] = Math.round(px[o] * 0.35 + 63 * 0.65);
      px[o + 1] = Math.round(px[o + 1] * 0.35 + 53 * 0.65);
      px[o + 2] = Math.round(px[o + 2] * 0.35 + 232 * 0.65);
    } else if (!f1 && f2) {
      // MODNet-only foreground: warm amber highlight
      px[o] = Math.round(px[o] * 0.35 + 217 * 0.65);
      px[o + 1] = Math.round(px[o + 1] * 0.35 + 119 * 0.65);
      px[o + 2] = Math.round(px[o + 2] * 0.35 + 6 * 0.65);
    } else {
      // Consensus background: desaturated dark neutral
      const lum = Math.round((px[o] * 0.299 + px[o + 1] * 0.587 + px[o + 2] * 0.114) * 0.35);
      px[o] = lum;
      px[o + 1] = lum;
      px[o + 2] = lum;
    }
  }
  ctx.putImageData(id, 0, 0);
}

// ── Leak-Free Blob Download Manager ──────────────────────────────────────────────────────────

const pendingDownloads = new Set();

export function triggerBlobDownload(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.append(a);
  a.click();
  a.remove();
  const entry = { url, timer: null };
  entry.timer = setTimeout(() => {
    pendingDownloads.delete(entry);
    try {
      URL.revokeObjectURL(url);
    } catch { /* ignore */ }
  }, 4000);
  pendingDownloads.add(entry);
  return url;
}

export function revokePendingDownloads() {
  for (const entry of pendingDownloads) {
    clearTimeout(entry.timer);
    try {
      URL.revokeObjectURL(entry.url);
    } catch { /* ignore */ }
  }
  pendingDownloads.clear();
}

export function canvasToPngBlob(canvas) {
  return new Promise((resolve, reject) => {
    canvas.toBlob((blob) => {
      if (blob) resolve(blob);
      else reject(new Error("Could not encode PNG blob from canvas."));
    }, "image/png");
  });
}

// ── Shared Token-Only Component Styles (zero raw hex, zero hardcoded canvas aspect-ratio) ────

export const ORMBG_CSS = `
  button,
  .button,
  .model-loader button,
  .model-loader summary,
  select,
  input[type="range"],
  input[type="text"],
  summary {
    min-block-size: 44px;
  }
  .model-loader summary {
    display: inline-flex;
    align-items: center;
  }
  .om-toolbar {
    display: flex;
    flex-wrap: wrap;
    gap: 0.55rem 0.75rem;
    align-items: center;
    margin: 0.75rem 0;
  }
  .sample-strip {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(min(100%, 7.4rem), 1fr));
    gap: 0.55rem;
    margin: 0.75rem 0 0.35rem;
  }
  .sample-btn {
    display: flex;
    flex-direction: column;
    align-items: stretch;
    gap: 0.3rem;
    padding: 0.35rem;
    min-block-size: 44px;
    border: 2px solid var(--border);
    border-radius: var(--radius-sm);
    background: var(--bg-raised);
    color: var(--color);
    text-align: start;
    cursor: pointer;
    box-shadow: var(--shadow-sm);
  }
  .sample-btn:hover {
    border-color: color-mix(in srgb, var(--accent) 60%, var(--border));
    background: var(--bg-raised);
    color: var(--color);
  }
  .sample-btn[aria-pressed="true"] {
    border-color: var(--accent);
    background: color-mix(in srgb, var(--accent) 10%, var(--bg-raised));
    color: var(--color);
  }
  .sample-btn img {
    display: block;
    inline-size: 100%;
    block-size: 4.8rem;
    object-fit: cover;
    border-radius: calc(var(--radius-sm) - 3px);
    background: var(--bg-secondary);
  }
  .sample-btn .sample-lbl {
    font-size: 0.78rem;
    font-weight: 500;
    line-height: 1.25;
  }
  .om-dropzone {
    border: 2px dashed var(--border-strong);
    border-radius: var(--radius-sm);
    background: var(--bg-raised);
    padding: 0.75rem 1rem;
    margin: 0.65rem 0;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.65rem;
    transition: border-color 0.15s ease, background-color 0.15s ease;
  }
  .om-dropzone.is-drag {
    border-color: var(--accent);
    background: color-mix(in srgb, var(--accent) 8%, var(--bg-raised));
  }
  .om-stage {
    border: 1px solid var(--border);
    border-radius: var(--radius-sm);
    background: var(--bg-raised);
    padding: 0.65rem;
    min-inline-size: 0;
  }
  .om-canvas {
    display: block;
    max-inline-size: 100%;
    max-block-size: 62vh;
    inline-size: auto;
    block-size: auto;
    margin-inline: auto;
    border-radius: calc(var(--radius-sm) - 2px);
    background: var(--bg-secondary);
  }
  .om-chip {
    min-inline-size: 44px;
    min-block-size: 44px;
    padding: 0.4rem 0.85rem;
    border-radius: 999px;
    border: 1px solid var(--border);
    background: var(--bg-raised);
    color: var(--color);
    font: inherit;
    font-size: 0.84rem;
    font-weight: 500;
    cursor: pointer;
    box-shadow: var(--shadow-sm);
  }
  .om-chip:hover {
    border-color: var(--accent);
    color: var(--accent);
    background: var(--bg-raised);
  }
  .om-chip[aria-pressed="true"] {
    background: var(--accent);
    border-color: var(--accent);
    color: var(--accent-ink);
  }
  .om-metrics {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(min(100%, 7.8rem), 1fr));
    gap: 0.5rem;
    margin-top: 0.85rem;
  }
  .om-metric {
    padding: 0.5rem 0.65rem;
    border-radius: var(--radius-sm);
    border: 1px solid var(--border);
    background: var(--bg-raised);
    min-inline-size: 0;
  }
  .om-metric span {
    display: block;
    font-family: var(--font-mono);
    font-size: 0.69rem;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--muted);
  }
  .om-metric strong {
    display: block;
    font-family: var(--font-mono);
    font-size: 0.88rem;
    color: var(--color);
    margin-top: 0.15rem;
  }
  .om-slider-row {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.45rem 0.75rem;
    margin: 0.6rem 0;
  }
  .om-slider-row label {
    font-size: 0.88rem;
    font-weight: 500;
  }
  .om-slider-row input[type="range"] {
    flex: 1 1 10.5rem;
  }
  .om-slider-row output {
    font-family: var(--font-mono);
    font-size: 0.86rem;
    font-weight: 700;
    min-inline-size: 3.4rem;
    text-align: end;
  }
  .om-check {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    min-block-size: 44px;
    padding-inline-end: 0.35rem;
    font-size: 0.88rem;
    cursor: pointer;
  }
  .om-check input[type="checkbox"] {
    appearance: none;
    inline-size: 44px;
    block-size: 44px;
    min-inline-size: 44px;
    min-block-size: 44px;
    margin: 0;
    padding: 0;
    display: inline-grid;
    place-items: center;
    cursor: pointer;
    background: transparent;
    border: 0;
    flex: none;
  }
  .om-check input[type="checkbox"]::before {
    content: "";
    inline-size: 20px;
    block-size: 20px;
    border-radius: 5px;
    border: 2px solid var(--border-strong);
    background: var(--bg-raised);
  }
  .om-check input[type="checkbox"]:checked::before {
    border-color: var(--accent);
    background: var(--accent);
    box-shadow: inset 0 0 0 3px var(--bg-raised);
  }
  .om-histo {
    display: grid;
    grid-template-columns: repeat(16, minmax(0, 1fr));
    align-items: end;
    gap: 0.22rem;
    block-size: 5.4rem;
    padding: 0.45rem 0.45rem 0.25rem;
    border: 1px solid var(--border);
    border-radius: var(--radius-sm);
    background: var(--bg-secondary);
    margin-top: 0.55rem;
  }
  .om-histo-bar {
    block-size: 4%;
    min-block-size: 2px;
    border-radius: 3px 3px 0 0;
    background: var(--accent);
    transition: block-size 0.16s ease;
  }
  .om-histo-bar.is-bg {
    background: var(--border-strong);
  }
  .om-histo-bar.is-edge {
    background: var(--warn);
  }
  .om-histo-bar.is-fg {
    background: var(--good);
  }
  .om-histo-axis {
    display: flex;
    justify-content: space-between;
    font-family: var(--font-mono);
    font-size: 0.72rem;
    color: var(--muted);
    margin-top: 0.25rem;
  }
  .om-table-wrap {
    overflow-x: auto;
    max-inline-size: 100%;
  }
  .om-table {
    inline-size: 100%;
  }
  .om-table caption {
    text-align: start;
    font-family: var(--font-mono);
    font-size: 0.76rem;
    color: var(--muted);
    margin-bottom: 0.45rem;
  }
  .om-mono {
    font-family: var(--font-mono);
    font-size: 0.8rem;
  }
  .om-note {
    border-inline-start: 3px solid var(--good);
    background: color-mix(in srgb, var(--good) 8%, var(--bg-raised));
    padding: 0.7rem 0.9rem;
    border-radius: 0 var(--radius-sm) var(--radius-sm) 0;
    font-size: 0.88rem;
    margin: 0.8rem 0;
  }
  .om-warn-note {
    border-inline-start: 3px solid var(--warn);
    background: color-mix(in srgb, var(--warn) 8%, var(--bg-raised));
    padding: 0.7rem 0.9rem;
    border-radius: 0 var(--radius-sm) var(--radius-sm) 0;
    font-size: 0.88rem;
    margin: 0.8rem 0;
  }
`;
