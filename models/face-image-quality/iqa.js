// Face image-quality engine + front-end helpers for the 5-route Face IQA ladder.
// Owns lifecycle-safe Web Worker clients (IqaEngine for eDifFIQA-T raw ORT + FaceDetectorClient
// reusing models/face-detector/worker.js with strict outbound FIFO serialization, coalesced load,
// worker-identity guards, error/messageerror + load-error teardown for clean Retry, and
// immediate-reject dispose), alpha white-flattening + 0x0 upload decoding, deterministic crop &
// degradation rendering, CSS-token-only Canvas 2D charts/overlays (zero raw hex), XSS-safe DOM
// helpers (zero innerHTML), and leak-free Blob downloads.

import {
  applyDegradationPipeline,
  clampCropRect,
  DETECTOR_MODEL_ID,
  gradeQualityScore,
  INPUT_SIZE,
  SCORE_DISPLAY_SCALE,
  validateImageDimensions,
} from "./iqa-core.mjs";

export const IN = INPUT_SIZE; // the model's fixed 112x112 square input

const IQA_WORKER_URL = new URL("./worker.js", import.meta.url);
const FACE_DETECTOR_WORKER_URL = new URL("../face-detector/worker.js", import.meta.url);
const PROTOCOL_VERSION = 1;

/**
 * Cooperative main-thread yield following modern-web-guidance (break-up-long-tasks):
 * uses scheduler.yield() where supported, falling back to setTimeout(0).
 */
export function yieldToMain() {
  if (typeof globalThis.scheduler?.yield === "function") {
    return globalThis.scheduler.yield();
  }
  return new Promise((resolve) => setTimeout(resolve, 0));
}

/**
 * Lifecycle-safe client for models/face-image-quality/worker.js (eDifFIQA-T on ORT Web WASM).
 * Backwards-compatible with the overview contract while enforcing strict outbound FIFO serialization,
 * coalesced load(), worker-identity guards, fatal error/messageerror + load-error teardown so
 * createModelLoader Retry always spawns a clean worker, and immediate-reject dispose().
 */
export class IqaEngine {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this._loading = false;
    this.device = "wasm";
    this.onProgress = null;
    this._loadWaiters = [];
    this._pending = new Map();
    this._queue = [];
    this._inFlight = null;
    this.seq = 0;
  }

  _ensureWorker() {
    if (this.worker) return this.worker;
    const worker = this._workerFactory
      ? this._workerFactory(IQA_WORKER_URL)
      : new Worker(IQA_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "Face image-quality worker failed to start or crashed"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("Face image-quality worker message deserialization failed"));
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
        this.worker.postMessage(job.payload, job.transfer);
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
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      for (const w of waiters) w.resolve(this.device);
      this._pumpQueue();
    } else if (msg.type === "quality") {
      if (msg.id != null) {
        const p = this._pending.get(msg.id);
        if (!p) return; // Unmatched/stale response id — ignore cleanly
        this._pending.delete(msg.id);
        if (this._inFlight === msg.id) this._inFlight = null;
        p.resolve(msg);
        this._pumpQueue();
      }
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "Face image-quality worker error");
      if (msg.id != null) {
        const p = this._pending.get(msg.id);
        if (!p) return; // Unmatched/stale error id — ignore cleanly
        this._pending.delete(msg.id);
        if (this._inFlight === msg.id) this._inFlight = null;
        p.reject(err);
        this._pumpQueue();
      } else if (!this.ready || this._loadWaiters.length > 0) {
        // Load-phase worker error: terminate & null worker so Retry spawns a clean worker.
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
    if (this.ready && this.worker) return Promise.resolve(this.device);
    const worker = this._ensureWorker();
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (this._loadWaiters.length === 1 && !this._loading) {
        this._loading = true;
        worker.postMessage({ type: "load" });
      }
    });
  }

  /** Score a face crop (RGBA ImageData or { data } at INxIN) -> { score, ms, device }. */
  assess(crop) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Face image-quality engine is not initialised yet."));
    }
    const raw = crop?.data;
    if (!raw || raw.length !== IN * IN * 4) {
      return Promise.reject(
        new Error(`Expected ${IN}×${IN} RGBA crop (${IN * IN * 4} bytes), got ${raw?.length ?? 0}.`),
      );
    }
    const id = ++this.seq;
    const copy = new Uint8ClampedArray(raw);
    const payload = { type: "assess", id, crop: copy };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, transfer: [copy.buffer], resolve, reject });
      this._pumpQueue();
    });
  }

  /** Terminate the worker and immediately reject every load/in-flight/queued promise cleanly. */
  dispose(reason = "Face image-quality engine disposed") {
    this._teardownWorker(new Error(reason), { sendDispose: true });
  }
}

/**
 * Lifecycle-safe Stage 1 Face Detector client reusing models/face-detector/worker.js
 * (MediaPipe BlazeFace short-range, 0.23 MB, Apache-2.0 — zero weight duplication).
 * Speaks the existing worker-protocol.js (p: 1) envelope while enforcing strict outbound FIFO
 * serialization, coalesced load(), worker-identity guards, fatal error/messageerror + load-error
 * teardown, synchronous postMessage throw recovery (closing transferred bitmaps), and immediate
 * reject dispose().
 */
export class FaceDetectorClient {
  constructor({ workerFactory = null, createBitmap = null } = {}) {
    this._workerFactory = workerFactory;
    this._createBitmap = createBitmap;
    this.worker = null;
    this.ready = false;
    this._loading = false;
    this.delegate = "CPU";
    this.onProgress = null;
    this._loadWaiters = [];
    this._pending = new Map();
    this._queue = [];
    this._inFlight = null;
    this._id = 0;
  }

  _ensureWorker() {
    if (this.worker) return this.worker;
    // Classic worker required by models/face-detector/worker.js because MediaPipe FilesetResolver uses importScripts().
    const worker = this._workerFactory
      ? this._workerFactory(FACE_DETECTOR_WORKER_URL, { type: "classic" })
      : new Worker(FACE_DETECTOR_WORKER_URL, { type: "classic", name: "face-detector-iqa" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "MediaPipe FaceDetector worker failed to start or crashed"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("MediaPipe FaceDetector worker message deserialization failed"));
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
          w.postMessage({ p: PROTOCOL_VERSION, kind: "dispose" });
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
    for (const q of queued) {
      try {
        q.bitmap?.close?.();
      } catch { /* ignore */ }
      q.reject(err);
    }
  }

  _pumpQueue() {
    while (this._inFlight == null && this._queue.length && this.worker && this.ready) {
      const job = this._queue.shift();
      this._inFlight = job.id;
      this._pending.set(job.id, job);
      try {
        this.worker.postMessage(job.envelope, job.transfer);
        return;
      } catch (err) {
        this._pending.delete(job.id);
        if (this._inFlight === job.id) this._inFlight = null;
        try {
          job.bitmap?.close?.();
        } catch { /* ignore */ }
        job.reject(err instanceof Error ? err : new Error(String(err)));
      }
    }
  }

  _onMessage(msg) {
    if (!msg) return;
    if (msg.kind === "ready") {
      this.ready = true;
      this._loading = false;
      this.onProgress?.({ status: "ready" });
      const resolveWaiters = () => {
        const waiters = this._loadWaiters;
        this._loadWaiters = [];
        for (const w of waiters) w.resolve({ delegate: this.delegate });
        this._pumpQueue();
      };
      // Query worker "info" so delegate ("GPU"/"CPU") is populated before onReady fires.
      if (this.worker && this._loadWaiters.length > 0) {
        this._queryInfo().finally(resolveWaiters);
      } else {
        resolveWaiters();
      }
    } else if (msg.kind === "response") {
      if (msg.id != null) {
        const p = this._pending.get(msg.id);
        if (!p) return; // Unmatched/stale response id — ignore cleanly
        this._pending.delete(msg.id);
        if (this._inFlight === msg.id) this._inFlight = null;
        if (msg.result?.delegate) this.delegate = msg.result.delegate;
        p.resolve(msg.result);
        this._pumpQueue();
      }
    } else if (msg.kind === "error") {
      const errText =
        typeof msg.error === "string"
          ? msg.error
          : msg.error?.message || msg.message || "FaceDetector worker error";
      const err = new Error(errText);
      if (msg.id != null) {
        const p = this._pending.get(msg.id);
        if (!p) return; // Unmatched/stale error id — ignore cleanly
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

  _queryInfo() {
    if (!this.worker || !this.ready) return Promise.resolve({ delegate: this.delegate });
    const id = `fd-info-${++this._id}`;
    const envelope = { p: PROTOCOL_VERSION, kind: "request", id, method: "info", payload: {} };
    return new Promise((resolve, reject) => {
      this._queue.unshift({ id, envelope, transfer: [], bitmap: null, resolve, reject });
      this._pumpQueue();
    }).catch(() => ({ delegate: this.delegate }));
  }

  /** Coalesced worker startup (models/face-detector/worker.js auto-initialises on spawn). */
  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) return Promise.resolve({ delegate: this.delegate });
    this._ensureWorker();
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (this._loadWaiters.length === 1 && !this._loading) {
        this._loading = true;
        this.onProgress?.({ status: "initiate", file: DETECTOR_MODEL_ID });
      }
    });
  }

  /** Detect faces on an image/canvas/bitmap source (FIFO-serialized, transfers ImageBitmap). */
  async detectImage(source) {
    if (!this.worker || !this.ready) {
      throw new Error("MediaPipe FaceDetector is not initialised yet.");
    }
    const bitmapFn = this._createBitmap || ((src) => createImageBitmap(src));
    const bitmap = await bitmapFn(source);
    if (!this.worker || !this.ready) {
      try {
        bitmap?.close?.();
      } catch { /* ignore */ }
      throw new Error("MediaPipe FaceDetector was released before detection started.");
    }
    const id = `fd-${++this._id}`;
    const envelope = {
      p: PROTOCOL_VERSION,
      kind: "request",
      id,
      method: "detect",
      payload: { bitmap, mode: "IMAGE", tsMs: 0 },
    };
    const transfer = bitmap ? [bitmap] : [];
    const result = await new Promise((resolve, reject) => {
      this._queue.push({ id, envelope, transfer, bitmap, resolve, reject });
      this._pumpQueue();
    });
    return {
      detections: Array.isArray(result?.detections) ? result.detections : [],
      delegate: result?.delegate || this.delegate,
      ms: Number(result?.ms) || 0,
    };
  }

  /** Terminate the worker and immediately reject every load/in-flight/queued promise cleanly. */
  dispose(reason = "FaceDetector disposed") {
    this._teardownWorker(new Error(reason), { sendDispose: true });
  }
}

function create2dCanvas(w, h) {
  if (typeof OffscreenCanvas !== "undefined") {
    return new OffscreenCanvas(w, h);
  }
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  return c;
}

function sourceDimensions(src) {
  const width = src?.naturalWidth || src?.videoWidth || src?.width || 0;
  const height = src?.naturalHeight || src?.videoHeight || src?.height || 0;
  return validateImageDimensions(width, height);
}

/**
 * Center-crop (or explicitly rect-crop) a face source to IN×IN RGBA ImageData, white-flattening
 * transparent pixels and applying the pure deterministic degradation pipeline (blur, motionBlur,
 * dark/exposure, contrast, noise). Backwards-compatible with the original overview faceCrop().
 */
export function faceCrop(bitmap, opts = {}) {
  const { width, height } = sourceDimensions(bitmap);
  const c = create2dCanvas(IN, IN);
  const ctx = c.getContext("2d", { willReadFrequently: true });
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  // White-flatten transparent sources before drawing so PNG alpha never darkens to black.
  ctx.fillStyle = "rgb(255 255 255)";
  ctx.fillRect(0, 0, IN, IN);

  if (opts?.cropRect) {
    const r = clampCropRect(opts.cropRect, width, height, { minSize: 8, square: false });
    ctx.drawImage(bitmap, r.x, r.y, r.w, r.h, 0, 0, IN, IN);
  } else {
    const s = Math.min(width, height);
    const sx = (width - s) / 2;
    const sy = (height - s) / 2;
    ctx.drawImage(bitmap, sx, sy, s, s, 0, 0, IN, IN);
  }

  const img = ctx.getImageData(0, 0, IN, IN);
  const hasDegradation =
    Number(opts?.blur) > 0 ||
    Number(opts?.motionBlur) > 0 ||
    Number(opts?.dark) > 0 ||
    Math.abs(Number(opts?.exposure) || 0) > 1e-4 ||
    Math.abs((Number.isFinite(Number(opts?.contrast)) ? Number(opts.contrast) : 1) - 1) > 1e-4 ||
    Number(opts?.noise) > 0;

  if (hasDegradation) {
    const processed = applyDegradationPipeline(img.data, IN, IN, opts);
    img.data.set(processed);
  }
  return img;
}

/**
 * Crop an arbitrary region from an image/bitmap/canvas into an IN×IN RGBA ImageData with white-flattening.
 */
export function cropRegionToImageData(source, cropRect, opts = {}) {
  return faceCrop(source, { ...opts, cropRect });
}

/**
 * Render an ImageData onto a visible <canvas>.
 */
export function putImageData(canvas, imageData) {
  canvas.width = imageData.width;
  canvas.height = imageData.height;
  canvas.getContext("2d").putImageData(imageData, 0, 0);
}

/**
 * Convert an ImageData (e.g. a 112x112 face crop) into a PNG data URL for thumbnail cards.
 */
export function imageDataToDataUrl(imageData) {
  const c = document.createElement("canvas");
  c.width = imageData.width;
  c.height = imageData.height;
  c.getContext("2d").putImageData(imageData, 0, 0);
  return c.toDataURL("image/png");
}

/**
 * Fetch an image URL into an ImageBitmap with HTTP status and non-zero dimension validation.
 */
export async function urlToBitmap(src) {
  const res = await fetch(src);
  if (!res.ok) throw new Error(`Could not load image (${res.status}): ${src}`);
  const bmp = await createImageBitmap(await res.blob());
  validateImageDimensions(bmp.width, bmp.height);
  return bmp;
}

/**
 * Load an HTMLImageElement and fail closed on decode failure or 0x0 intrinsic dimensions.
 */
export function loadImageElement(src, { ImageCtor = typeof Image !== "undefined" ? Image : null } = {}) {
  return new Promise((resolve, reject) => {
    if (!ImageCtor) {
      reject(new Error("Image constructor unavailable"));
      return;
    }
    const img = new ImageCtor();
    img.decoding = "async";
    img.onload = () => {
      try {
        validateImageDimensions(img.naturalWidth, img.naturalHeight);
        resolve(img);
      } catch (err) {
        reject(err);
      }
    };
    img.onerror = () => reject(new Error(`Failed to decode image: ${src}`));
    img.src = src;
  });
}

function readFileAsDataUrl(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result || ""));
    reader.onerror = () => reject(new Error(`Could not read file "${file?.name || "upload"}"`));
    reader.readAsDataURL(file);
  });
}

/**
 * Decode an uploaded image File, reject 0x0 rasters, and composite onto opaque white (rgb(255 255 255))
 * so transparent PNG/WebP uploads never distort quality scoring with premultiplied black.
 */
export async function loadUploadedImage(
  file,
  {
    readDataUrl = readFileAsDataUrl,
    decodeImage = (url) => loadImageElement(url),
    createCanvas = () => document.createElement("canvas"),
  } = {},
) {
  if (!file) throw new Error("No image file selected.");
  const rawUrl = await readDataUrl(file);
  const decoded = await decodeImage(rawUrl);
  const { width, height } = validateImageDimensions(decoded.naturalWidth, decoded.naturalHeight);

  const canvas = createCanvas();
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = "rgb(255 255 255)";
  ctx.fillRect(0, 0, width, height);
  ctx.drawImage(decoded, 0, 0, width, height);
  const dataUrl = canvas.toDataURL("image/png");
  const flatImg = await decodeImage(dataUrl);

  return {
    name: file.name || "uploaded-photo.png",
    width,
    height,
    img: flatImg,
    dataUrl,
  };
}

export function toAbsoluteAssetUrl(relPath) {
  return new URL(relPath, window.location.href).href;
}

/**
 * Compose two licensed portraits side-by-side at runtime into a 1024x512 multi-face test scene
 * (zero extra raster files) so Stage 1 BlazeFace short-range detects both faces cleanly.
 */
export async function composeTwoFaceScene(imgA, imgB) {
  const W = 1024;
  const H = 512;
  const half = W / 2;
  const c = document.createElement("canvas");
  c.width = W;
  c.height = H;
  const ctx = c.getContext("2d");
  ctx.fillStyle = "rgb(255 255 255)";
  ctx.fillRect(0, 0, W, H);

  const drawCover = (im, dx) => {
    const s = Math.min(im.naturalWidth, im.naturalHeight);
    const sx = (im.naturalWidth - s) / 2;
    const sy = (im.naturalHeight - s) / 2;
    ctx.drawImage(im, sx, sy, s, s, dx, 0, half, H);
  };
  drawCover(imgA, 0);
  drawCover(imgB, half);

  const dataUrl = c.toDataURL("image/png");
  const img = await loadImageElement(dataUrl);
  return { img, dataUrl, width: W, height: H };
}

// Track temporary Blob download URLs so pagehide revokes them cleanly (zero memory leak).
const pendingDownloadUrls = new Set();

export function triggerBlobDownload(blob, filename) {
  const url = URL.createObjectURL(blob);
  pendingDownloadUrls.add(url);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.style.display = "none";
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => {
    if (pendingDownloadUrls.has(url)) {
      URL.revokeObjectURL(url);
      pendingDownloadUrls.delete(url);
    }
  }, 15_000);
}

export function revokePendingDownloads() {
  for (const url of pendingDownloadUrls) {
    try {
      URL.revokeObjectURL(url);
    } catch { /* ignore */ }
  }
  pendingDownloadUrls.clear();
}

function readDesignTokens() {
  const cs = getComputedStyle(document.documentElement);
  const pick = (name, fallback) => cs.getPropertyValue(name).trim() || fallback;
  return {
    color: pick("--color", "CanvasText"),
    muted: pick("--muted", "GrayText"),
    bgRaised: pick("--bg-raised", "Canvas"),
    bgSecondary: pick("--bg-secondary", "Canvas"),
    border: pick("--border", "GrayText"),
    accent: pick("--accent", "Highlight"),
    accentInk: pick("--accent-ink", "HighlightText"),
    good: pick("--good", "Highlight"),
    warn: pick("--warn", "Highlight"),
    bad: pick("--bad", "Highlight"),
    mono: pick("--font-mono", "monospace"),
    body: pick("--font-body", "sans-serif"),
  };
}

/**
 * Draw a crisp, accessible degradation-curve line chart onto a canvas using design-system tokens only.
 */
export function drawDegradationCurveChart(canvas, points, { gateThreshold = 0.3, xLabel = "Degradation" } = {}) {
  const t = readDesignTokens();
  const W = 640;
  const H = 260;
  canvas.width = W;
  canvas.height = H;
  const ctx = canvas.getContext("2d");

  ctx.fillStyle = t.bgRaised;
  ctx.fillRect(0, 0, W, H);

  const padL = 54;
  const padR = 20;
  const padT = 22;
  const padB = 46;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;
  const yMax = SCORE_DISPLAY_SCALE;

  const yOf = (score) => padT + plotH * (1 - Math.max(0, Math.min(yMax, score)) / yMax);

  // Subtle horizontal grid + Y-axis labels
  ctx.font = `12px ${t.mono}`;
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (const tick of [0, 0.1, 0.2, 0.3, 0.4, 0.5]) {
    const y = yOf(tick);
    ctx.strokeStyle = t.border;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(W - padR, y);
    ctx.stroke();

    ctx.fillStyle = t.muted;
    ctx.fillText(tick.toFixed(1), padL - 8, y);
  }

  // Biometric gate threshold dashed line
  const gateY = yOf(gateThreshold);
  ctx.save();
  ctx.strokeStyle = t.warn;
  ctx.lineWidth = 1.5;
  ctx.setLineDash([6, 4]);
  ctx.beginPath();
  ctx.moveTo(padL, gateY);
  ctx.lineTo(W - padR, gateY);
  ctx.stroke();
  ctx.restore();

  ctx.fillStyle = t.warn;
  ctx.textAlign = "right";
  ctx.textBaseline = "bottom";
  ctx.fillText(`Gate ${gateThreshold.toFixed(2)}`, W - padR - 4, gateY - 4);

  if (!points || points.length === 0) {
    ctx.fillStyle = t.muted;
    ctx.font = `14px ${t.body}`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText("Run a degradation sweep to plot live eDifFIQA scores.", W / 2, H / 2);
    return;
  }

  const xOf = (idx) =>
    points.length === 1 ? padL + plotW / 2 : padL + (idx / (points.length - 1)) * plotW;

  // Curve line
  ctx.strokeStyle = t.accent;
  ctx.lineWidth = 3;
  ctx.lineJoin = "round";
  ctx.beginPath();
  points.forEach((pt, idx) => {
    const x = xOf(idx);
    const y = yOf(pt.score);
    if (idx === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();

  // Points + score annotations + X labels
  points.forEach((pt, idx) => {
    const x = xOf(idx);
    const y = yOf(pt.score);
    const grade = gradeQualityScore(pt.score, { gateThreshold });
    const ptColor = grade.tone === "good" ? t.good : grade.tone === "warn" ? t.warn : t.bad;

    ctx.fillStyle = ptColor;
    ctx.beginPath();
    ctx.arc(x, y, 5.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = t.bgRaised;
    ctx.lineWidth = 2;
    ctx.stroke();

    ctx.fillStyle = t.color;
    ctx.font = `600 11px ${t.mono}`;
    ctx.textAlign = "center";
    ctx.textBaseline = y < padT + 22 ? "top" : "bottom";
    ctx.fillText(pt.score.toFixed(3), x, y < padT + 22 ? y + 10 : y - 9);

    ctx.fillStyle = t.muted;
    ctx.font = `11px ${t.mono}`;
    ctx.textBaseline = "top";
    ctx.fillText(pt.label, x, padT + plotH + 8);
  });

  // X axis caption
  ctx.fillStyle = t.muted;
  ctx.font = `11px ${t.body}`;
  ctx.textAlign = "center";
  ctx.textBaseline = "bottom";
  ctx.fillText(xLabel, padL + plotW / 2, H - 4);
}

/**
 * Draw the interactive framing overlay onto the wild/ viewport canvas using CSS tokens only.
 */
export function drawFramingOverlay(canvas, source, cropRect, { score = null, gateThreshold = 0.3 } = {}) {
  const t = readDesignTokens();
  const { width: W, height: H } = sourceDimensions(source);
  canvas.width = W;
  canvas.height = H;
  const ctx = canvas.getContext("2d");

  ctx.fillStyle = "rgb(255 255 255)";
  ctx.fillRect(0, 0, W, H);
  ctx.drawImage(source, 0, 0, W, H);

  const r = clampCropRect(cropRect, W, H, { minSize: 24, square: true });

  // Dim outside the active face-crop window
  ctx.save();
  ctx.fillStyle = "rgb(0 0 0 / 0.42)";
  ctx.beginPath();
  ctx.rect(0, 0, W, H);
  ctx.rect(r.x, r.y, r.w, r.h);
  ctx.fill("evenodd");
  ctx.restore();

  const grade = Number.isFinite(score) ? gradeQualityScore(score, { gateThreshold }) : null;
  const stroke = !grade ? t.accent : grade.tone === "good" ? t.good : grade.tone === "warn" ? t.warn : t.bad;
  const lw = Math.max(3, Math.round(W / 240));

  ctx.strokeStyle = stroke;
  ctx.lineWidth = lw;
  ctx.strokeRect(r.x, r.y, r.w, r.h);

  // Subtle thirds guide inside the 112x112 framing window
  ctx.save();
  ctx.strokeStyle = "rgb(255 255 255 / 0.45)";
  ctx.lineWidth = Math.max(1, lw / 2);
  ctx.setLineDash([6, 6]);
  ctx.beginPath();
  ctx.moveTo(r.x + r.w / 3, r.y);
  ctx.lineTo(r.x + r.w / 3, r.y + r.h);
  ctx.moveTo(r.x + (2 * r.w) / 3, r.y);
  ctx.lineTo(r.x + (2 * r.w) / 3, r.y + r.h);
  ctx.moveTo(r.x, r.y + r.h / 3);
  ctx.lineTo(r.x + r.w, r.y + r.h / 3);
  ctx.moveTo(r.x, r.y + (2 * r.h) / 3);
  ctx.lineTo(r.x + r.w, r.y + (2 * r.h) / 3);
  ctx.stroke();
  ctx.restore();

  // Score pill anchored above/inside crop box
  const pillText = grade ? `112×112 Crop · ${score.toFixed(3)} · ${grade.label}` : `112×112 Crop (${r.w}×${r.h})`;
  const fontSize = Math.max(14, Math.round(W / 44));
  ctx.font = `600 ${fontSize}px ${t.mono}`;
  const tw = ctx.measureText(pillText).width + 16;
  const th = fontSize + 12;
  const px = Math.max(4, Math.min(W - tw - 4, r.x));
  const py = r.y > th + 6 ? r.y - th - 4 : r.y + 6;
  ctx.fillStyle = stroke;
  ctx.fillRect(px, py, tw, th);
  ctx.fillStyle = t.accentInk;
  ctx.textBaseline = "middle";
  ctx.textAlign = "left";
  ctx.fillText(pillText, px + 8, py + th / 2);
}

/**
 * Draw the Two-Stage Biometric Gatekeeper overlay (Stage 1 MediaPipe boxes + keypoints, annotated
 * with Stage 2 eDifFIQA quality scores) using CSS tokens only (zero raw hex).
 */
export function drawFacePipelineCanvas(canvas, source, detections, faceCrops = [], { gateThreshold = 0.3 } = {}) {
  const t = readDesignTokens();
  const { width: W, height: H } = sourceDimensions(source);
  canvas.width = W;
  canvas.height = H;
  const ctx = canvas.getContext("2d");

  ctx.fillStyle = "rgb(255 255 255)";
  ctx.fillRect(0, 0, W, H);
  ctx.drawImage(source, 0, 0, W, H);

  const byId = new Map((faceCrops || []).map((f) => [f.id, f]));
  const lw = Math.max(2.5, Math.round(W / 280));
  const kpR = Math.max(3, Math.round(W / 240));
  const fontSize = Math.max(13, Math.round(W / 52));
  ctx.font = `600 ${fontSize}px ${t.mono}`;

  for (const det of detections || []) {
    const scored = byId.get(det.id);
    const hasScore = scored && Number.isFinite(scored.score);
    const grade = hasScore ? gradeQualityScore(scored.score, { gateThreshold }) : null;
    const stroke = !grade ? t.accent : grade.passesGate ? t.good : grade.tone === "warn" ? t.warn : t.bad;

    // Draw padded Stage 2 crop box if available (dashed)
    if (scored?.cropRect) {
      ctx.save();
      ctx.strokeStyle = stroke;
      ctx.lineWidth = Math.max(1.5, lw * 0.7);
      ctx.setLineDash([6, 4]);
      ctx.strokeRect(scored.cropRect.x, scored.cropRect.y, scored.cropRect.w, scored.cropRect.h);
      ctx.restore();
    }

    // Draw Stage 1 MediaPipe detection box (solid)
    const b = det.boundingBox;
    ctx.strokeStyle = stroke;
    ctx.lineWidth = lw;
    ctx.strokeRect(b.originX, b.originY, b.width, b.height);

    // Draw 6 BlazeFace keypoints
    for (const kp of det.keypoints || []) {
      ctx.beginPath();
      ctx.arc(kp.x * W, kp.y * H, kpR, 0, Math.PI * 2);
      ctx.fillStyle = t.bgRaised;
      ctx.fill();
      ctx.lineWidth = Math.max(1.5, lw * 0.6);
      ctx.strokeStyle = stroke;
      ctx.stroke();
    }

    // Label chip
    const tag = hasScore
      ? `#${det.index + 1} · ${scored.score.toFixed(3)} ${grade.passesGate ? "PASS" : "REJECT"}`
      : `#${det.index + 1} · Face ${(det.score * 100).toFixed(0)}%`;
    const tw = ctx.measureText(tag).width + 12;
    const th = fontSize + 10;
    const lx = Math.max(2, Math.min(W - tw - 2, b.originX));
    const ly = b.originY > th + 4 ? b.originY - th - 2 : b.originY + 2;
    ctx.fillStyle = stroke;
    ctx.fillRect(lx, ly, tw, th);
    ctx.fillStyle = t.accentInk;
    ctx.textBaseline = "middle";
    ctx.textAlign = "left";
    ctx.fillText(tag, lx + 6, ly + th / 2);
  }
}

export const IQA_CSS = `
  .model-loader button {
    min-block-size: 44px;
    padding: 0.5rem 0.95rem;
  }
  .iqa-gallery {
    display: flex;
    flex-wrap: wrap;
    gap: 0.75rem;
    margin: 0.85rem 0;
  }
  .iqa-face {
    text-align: center;
    margin: 0;
    padding: 0.5rem;
    border: 1px solid var(--border);
    border-radius: var(--radius-sm);
    background: var(--bg-raised);
  }
  .iqa-face canvas {
    width: 96px;
    height: 96px;
    object-fit: cover;
    border-radius: 8px;
    background: var(--bg-secondary);
    display: block;
    margin: 0 auto;
  }
  .iqa-face figcaption {
    font-size: 0.76rem;
    margin-top: 0.3rem;
    color: var(--color);
  }
  .iqa-face .q {
    font-family: var(--font-mono);
    font-weight: 600;
  }
  .iqa-bar {
    height: 8px;
    border-radius: 4px;
    background: color-mix(in srgb, var(--border) 65%, transparent);
    overflow: hidden;
    width: 96px;
    margin: 0.25rem auto 0;
  }
  .iqa-bar > i {
    display: block;
    height: 100%;
    background: linear-gradient(90deg, var(--bad), var(--warn), var(--good));
  }
  .iqa-degrade {
    display: flex;
    flex-wrap: wrap;
    gap: 0.8rem 1.4rem;
    align-items: center;
    margin: 0.65rem 0;
    font-size: 0.9rem;
  }
  .iqa-degrade label {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    min-block-size: 44px;
  }
  .iqa-degrade select,
  .iqa-degrade input[type="range"] {
    min-block-size: 44px;
  }
  .iqa-preview-box {
    width: 140px;
    height: 140px;
    border-radius: var(--radius-sm);
    background: var(--bg-raised);
    border: 1px solid var(--border);
    display: block;
  }
  .iqa-result {
    font-family: var(--font-mono);
    font-size: 0.9rem;
    margin: 0.5rem 0;
  }
  .iqa-mono {
    font-family: var(--font-mono);
  }
  .iqa-toolbar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.55rem;
    margin: 0.85rem 0;
  }
  .iqa-btn {
    min-block-size: 44px;
    padding: 0.55rem 1rem;
  }
  .iqa-chip {
    min-block-size: 44px;
    padding: 0.45rem 0.85rem;
    border-radius: 999px;
    border: 1px solid var(--border);
    background: var(--bg-raised);
    color: var(--color);
    font-size: 0.84rem;
    box-shadow: var(--shadow-sm);
  }
  .iqa-chip[aria-pressed="true"] {
    background: var(--accent);
    color: var(--accent-ink);
    border-color: var(--accent);
  }
  .sample-strip {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(min(100%, 7.5rem), 1fr));
    gap: 0.6rem;
    margin: 0.8rem 0;
  }
  .sample-btn {
    min-block-size: 44px;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: flex-start;
    gap: 0.35rem;
    padding: 0.45rem;
    border: 2px solid var(--border);
    border-radius: var(--radius-sm);
    background: var(--bg-raised);
    color: var(--color);
    text-align: center;
    box-shadow: var(--shadow-sm);
  }
  .sample-btn[aria-pressed="true"] {
    border-color: var(--accent);
    background: color-mix(in srgb, var(--accent) 10%, var(--bg-raised));
  }
  .sample-btn img {
    display: block;
    inline-size: 100%;
    max-block-size: 5.5rem;
    block-size: auto;
    object-fit: cover;
    border-radius: calc(var(--radius-sm) - 3px);
    background: var(--bg-secondary);
  }
  .sample-lbl {
    font-size: 0.76rem;
    line-height: 1.25;
    font-weight: 500;
  }
  .iqa-slider-row {
    display: grid;
    grid-template-columns: minmax(0, 1fr) minmax(0, 1.2fr) auto;
    align-items: center;
    gap: 0.5rem 0.75rem;
    margin: 0.45rem 0;
    min-block-size: 44px;
  }
  .iqa-slider-row input[type="range"] {
    min-block-size: 44px;
    inline-size: 100%;
  }
  .iqa-slider-row output {
    font-family: var(--font-mono);
    font-size: 0.84rem;
    min-inline-size: 3.4rem;
    text-align: end;
  }
  @media (max-width: 520px) {
    .iqa-slider-row {
      grid-template-columns: minmax(0, 1fr) auto;
    }
    .iqa-slider-row input[type="range"] {
      grid-column: 1 / -1;
    }
  }
  .iqa-metrics {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(min(100%, 8.2rem), 1fr));
    gap: 0.55rem;
    margin: 0.8rem 0;
  }
  .iqa-metric {
    border: 1px solid var(--border);
    border-radius: var(--radius-sm);
    background: var(--bg-raised);
    padding: 0.55rem 0.7rem;
    min-inline-size: 0;
  }
  .iqa-metric span {
    display: block;
    font-family: var(--font-mono);
    font-size: 0.7rem;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--muted);
  }
  .iqa-metric strong {
    display: block;
    font-family: var(--font-mono);
    font-size: 0.96rem;
    margin-top: 0.15rem;
    color: var(--color);
  }
  .iqa-badge {
    display: inline-flex;
    align-items: center;
    padding: 0.16rem 0.55rem;
    border-radius: 999px;
    font-family: var(--font-mono);
    font-size: 0.72rem;
    font-weight: 600;
    border: 1px solid var(--border);
    background: var(--bg-secondary);
    color: var(--color);
    white-space: nowrap;
  }
  .iqa-badge.is-good {
    color: var(--good);
    border-color: color-mix(in srgb, var(--good) 40%, var(--border));
    background: color-mix(in srgb, var(--good) 10%, var(--bg-raised));
  }
  .iqa-badge.is-warn {
    color: var(--warn);
    border-color: color-mix(in srgb, var(--warn) 45%, var(--border));
    background: color-mix(in srgb, var(--warn) 12%, var(--bg-raised));
  }
  .iqa-badge.is-bad {
    color: var(--bad);
    border-color: color-mix(in srgb, var(--bad) 40%, var(--border));
    background: color-mix(in srgb, var(--bad) 10%, var(--bg-raised));
  }
  .iqa-badge.is-accent {
    color: var(--accent);
    border-color: color-mix(in srgb, var(--accent) 40%, var(--border));
    background: color-mix(in srgb, var(--accent) 10%, var(--bg-raised));
  }
  .iqa-canvas {
    display: block;
    max-inline-size: 100%;
    inline-size: 100%;
    block-size: auto;
    border-radius: var(--radius-sm);
    border: 1px solid var(--border);
    background: var(--bg-raised);
  }
  .iqa-table-wrap {
    overflow-x: auto;
    margin-top: 0.85rem;
    border: 1px solid var(--border);
    border-radius: var(--radius-sm);
    background: var(--bg-raised);
  }
  .iqa-table-wrap table {
    inline-size: 100%;
  }
  .iqa-tier-meter {
    height: 12px;
    border-radius: 999px;
    background: color-mix(in srgb, var(--border) 60%, transparent);
    overflow: hidden;
    margin: 0.5rem 0;
  }
  .iqa-tier-meter > i {
    display: block;
    height: 100%;
    border-radius: 999px;
    background: var(--accent);
    transition: width 0.2s ease;
  }
  .iqa-tier-meter > i.is-good { background: var(--good); }
  .iqa-tier-meter > i.is-warn { background: var(--warn); }
  .iqa-tier-meter > i.is-bad { background: var(--bad); }
`;
