// Front-end helpers for the Bird Species Classification 5-route family.
// Owns lifecycle-safe Web Worker clients (BirdEngine + RfDetrBirdClient with strict FIFO outbound
// serialization, coalesced load, worker-identity guards, error/messageerror + load-error teardown
// for clean Retry recovery, and immediate-reject dispose), alpha-flattening + zero-dimension upload
// decoding, clamped Canvas 2D crop & wildlife-pipeline renderers, XSS-safe DOM bars (zero innerHTML),
// design-system-tokenized CSS (zero raw hex), and leak-free Blob downloads.

import {
  bboxToCropRect,
  clampCropRect,
  DETECTOR_DEVICE,
  DETECTOR_DTYPE,
  DETECTOR_FLOOR,
  DEVICE,
  prettySpeciesName,
} from "./birds-core.mjs";

const WORKER_URL = new URL("./worker.js", import.meta.url);
const RFDETR_WORKER_URL = new URL("../rf-detr-nano/worker.js", import.meta.url);

/**
 * Lifecycle-safe client for models/bird-species-classification/worker.js (EfficientNet-B2 525 species).
 * Backwards-compatible with the overview contract while enforcing strict outbound FIFO serialization,
 * coalesced load(), worker-identity guards, fatal error/messageerror + load-error worker teardown so
 * createModelLoader Retry always spawns a fresh worker, and immediate-reject dispose().
 */
export class BirdEngine {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this._loading = false;
    this.device = DEVICE;
    this.onProgress = null;
    this._loadWaiters = [];
    this._pending = new Map();
    this._queue = [];
    this._inFlight = null;
    this._id = 0;
  }

  _ensureWorker() {
    if (this.worker) return this.worker;
    const worker = this._workerFactory
      ? this._workerFactory(WORKER_URL)
      : new Worker(WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "Bird species worker failed to start or crashed"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("Bird species worker message deserialization failed"));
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
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      for (const w of waiters) w.resolve(this.device);
      this._pumpQueue();
    } else if (msg.type === "result") {
      if (msg.id != null) {
        const p = this._pending.get(msg.id);
        if (!p) return; // Unmatched/stale response id — ignore cleanly
        this._pending.delete(msg.id);
        if (this._inFlight === msg.id) this._inFlight = null;
        p.resolve(msg);
        this._pumpQueue();
      }
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "Bird species worker error");
      if (msg.id != null) {
        const p = this._pending.get(msg.id);
        if (!p) return; // Unmatched/stale error id — ignore cleanly
        this._pending.delete(msg.id);
        if (this._inFlight === msg.id) this._inFlight = null;
        p.reject(err);
        this._pumpQueue();
      } else if (!this.ready || this._loadWaiters.length > 0) {
        // Load-phase worker error: terminate & null worker so Retry always spawns a clean worker.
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

  /** Classify one image URL / Data URL (FIFO-serialized per worker). */
  classify(imageURL, topK = 5) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Bird species classifier is not initialised yet."));
    }
    const id = ++this._id;
    const payload = { type: "classify", id, imageURL, topK };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, resolve, reject });
      this._pumpQueue();
    });
  }

  /** Terminate the worker and immediately reject every load/in-flight/queued promise cleanly. */
  dispose(reason = "Bird species engine disposed") {
    this._teardownWorker(new Error(reason), { sendDispose: true });
  }
}

/**
 * Lifecycle-safe Stage 1 detector client reusing models/rf-detr-nano/worker.js
 * (Roboflow RF-DETR Nano, 28.8 MB WASM q8, Apache-2.0 — zero weight duplication).
 * Enforces strict outbound FIFO serialization, coalesced load(), worker-identity guards,
 * fatal error/messageerror + load-error teardown, unmatched id isolation, synchronous postMessage
 * throw recovery, and immediate-reject dispose().
 */
export class RfDetrBirdClient {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this._loading = false;
    this.device = DETECTOR_DEVICE;
    this.dtype = DETECTOR_DTYPE;
    this.onProgress = null;
    this._loadWaiters = [];
    this._pending = new Map();
    this._queue = [];
    this._inFlight = null;
    this._id = 0;
  }

  _ensureWorker() {
    if (this.worker) return this.worker;
    const worker = this._workerFactory
      ? this._workerFactory(RFDETR_WORKER_URL)
      : new Worker(RFDETR_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "RF-DETR Nano detector worker failed to start or crashed"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("RF-DETR Nano detector worker message deserialization failed"));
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
      this.device = msg.device || DETECTOR_DEVICE;
      this.dtype = msg.dtype || DETECTOR_DTYPE;
      const info = { device: this.device, dtype: this.dtype };
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      for (const w of waiters) w.resolve(info);
      this._pumpQueue();
    } else if (msg.type === "result") {
      if (msg.id != null) {
        const p = this._pending.get(msg.id);
        if (!p) return;
        this._pending.delete(msg.id);
        if (this._inFlight === msg.id) this._inFlight = null;
        p.resolve({
          detections: Array.isArray(msg.detections) ? msg.detections : [],
          ms: Number(msg.ms) || 0,
          device: msg.device || this.device,
          dtype: msg.dtype || this.dtype,
          floor: msg.floor ?? DETECTOR_FLOOR,
        });
        this._pumpQueue();
      }
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "RF-DETR Nano detector worker error");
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

  detect(image, { threshold = DETECTOR_FLOOR } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("RF-DETR Nano detector is not initialised yet."));
    }
    const id = ++this._id;
    const payload = { type: "detect", id, image, threshold };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, resolve, reject });
      this._pumpQueue();
    });
  }

  dispose(reason = "RF-DETR Nano detector disposed") {
    this._teardownWorker(new Error(reason), { sendDispose: true });
  }
}

// ── Image Loading, Alpha Flattening & Crop Extraction ───────────────────────────────────────────

export function fileToDataURL(file) {
  return new Promise((resolve, reject) => {
    const fr = new FileReader();
    fr.onload = () => resolve(String(fr.result));
    fr.onerror = () => reject(new Error("Could not read selected image file."));
    fr.readAsDataURL(file);
  });
}

/** Decode a URL or Data URL into an HTMLImageElement, rejecting 0x0 intrinsic dimensions. */
export function loadImageElement(src, { ImageCtor = Image } = {}) {
  return new Promise((resolve, reject) => {
    const img = new ImageCtor();
    img.decoding = "async";
    img.crossOrigin = "anonymous";
    img.onload = () => {
      if (!img.naturalWidth || !img.naturalHeight) {
        reject(new Error("Image has zero intrinsic dimensions and cannot be processed."));
        return;
      }
      resolve(img);
    };
    img.onerror = () => reject(new Error(`Could not decode image: ${String(src).slice(0, 80)}`));
    img.src = src;
  });
}

/**
 * Decode an uploaded image file and flatten alpha transparency onto an opaque white canvas
 * so transparent PNG/WebP/SVG uploads yield clean RGB pixels for EfficientNet-B2 and RF-DETR Nano.
 * Rejects 0x0 intrinsic dimension images cleanly.
 */
export async function loadUploadedImage(
  file,
  {
    readDataUrl = fileToDataURL,
    decodeImage = loadImageElement,
    createCanvas = () => document.createElement("canvas"),
  } = {},
) {
  const rawUrl = await readDataUrl(file);
  const rawImg = await decodeImage(rawUrl);
  const width = rawImg.naturalWidth;
  const height = rawImg.naturalHeight;
  if (!width || !height) {
    throw new Error("Image has zero intrinsic dimensions and cannot be processed.");
  }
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

/** Resolve a relative asset path to an absolute http(s) URL safe for Web Worker fetch. */
export function toAbsoluteAssetUrl(relativePath) {
  return new URL(relativePath, location.href).href;
}

/** Extract a clamped, opaque white-backed PNG crop data URL from an image and pixel rect { x, y, w, h }. */
export function extractCropDataUrl(
  img,
  rect,
  { minSize = 16, createCanvas = () => document.createElement("canvas") } = {},
) {
  const W = img.naturalWidth || img.width || 0;
  const H = img.naturalHeight || img.height || 0;
  if (!W || !H) {
    throw new Error("Cannot crop an image with zero dimensions.");
  }
  const clamped = clampCropRect(rect, W, H, { minSize });
  const c = createCanvas();
  c.width = Math.max(1, clamped.w);
  c.height = Math.max(1, clamped.h);
  const ctx = c.getContext("2d");
  ctx.fillStyle = "rgb(255 255 255)";
  ctx.fillRect(0, 0, c.width, c.height);
  ctx.drawImage(img, clamped.x, clamped.y, clamped.w, clamped.h, 0, 0, c.width, c.height);
  return {
    dataUrl: c.toDataURL("image/png"),
    width: c.width,
    height: c.height,
    rect: clamped,
  };
}

/**
 * Compose two already-bundled, rights-cleared bird photographs side-by-side at runtime onto an
 * offscreen canvas (zero new rasters on disk!) to demonstrate multi-bird localization in Stage 1
 * and per-bird species identification in Stage 2.
 */
export async function composeTwoBirdScene(
  imgA,
  imgB,
  {
    decodeImage = loadImageElement,
    createCanvas = () => document.createElement("canvas"),
  } = {},
) {
  const wA = imgA.naturalWidth || imgA.width;
  const hA = imgA.naturalHeight || imgA.height;
  const wB = imgB.naturalWidth || imgB.width;
  const hB = imgB.naturalHeight || imgB.height;
  if (!wA || !hA || !wB || !hB) {
    throw new Error("Composite source images must have non-zero dimensions.");
  }
  const panelH = 440;
  const gap = 24;
  const pad = 20;
  const drawWA = Math.round((wA / hA) * panelH);
  const drawWB = Math.round((wB / hB) * panelH);
  const totalW = pad * 2 + drawWA + gap + drawWB;
  const totalH = pad * 2 + panelH;

  const canvas = createCanvas();
  canvas.width = totalW;
  canvas.height = totalH;
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = "rgb(242 239 232)";
  ctx.fillRect(0, 0, totalW, totalH);
  ctx.drawImage(imgA, pad, pad, drawWA, panelH);
  ctx.drawImage(imgB, pad + drawWA + gap, pad, drawWB, panelH);

  const dataUrl = canvas.toDataURL("image/jpeg", 0.92);
  const img = await decodeImage(dataUrl);
  return { dataUrl, img, width: totalW, height: totalH };
}

/** Map a pointer event's (clientX, clientY) onto natural canvas pixel coordinates. */
export function canvasPointerToImageCoords(canvas, clientX, clientY) {
  const rect = canvas.getBoundingClientRect();
  if (!rect.width || !rect.height) return { x: 0, y: 0 };
  return {
    x: ((clientX - rect.left) / rect.width) * canvas.width,
    y: ((clientY - rect.top) / rect.height) * canvas.height,
  };
}

// ── Canvas 2D Renderers (Tokenized, Zero Raw Hex) ───────────────────────────────────────────────

function readCssToken(tokenName, fallback) {
  if (typeof document === "undefined" || typeof getComputedStyle !== "function") return fallback;
  const val = getComputedStyle(document.documentElement).getPropertyValue(tokenName).trim();
  return val || fallback;
}

/**
 * Render the Wild Interactive Zoom-Crop & Occlusion Lab canvas at the image's natural aspect ratio.
 * Dims everything outside cropRect and draws a crisp high-contrast crop box + rule-of-thirds grid.
 */
export function drawCropLabCanvas(canvas, img, cropRect, { showGrid = true } = {}) {
  if (!canvas || !img) return;
  const W = img.naturalWidth || img.width || 1;
  const H = img.naturalHeight || img.height || 1;
  if (canvas.width !== W || canvas.height !== H) {
    canvas.width = W;
    canvas.height = H;
  }
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, W, H);
  ctx.drawImage(img, 0, 0, W, H);

  const c = clampCropRect(cropRect, W, H, { minSize: 16 });
  const accent = readCssToken("--accent", "hsl(243 79% 56%)");
  const scale = Math.max(1, Math.min(W, H) / 480);
  const lineW = Math.max(2.5, Math.round(scale * 2.8));

  // Dim regions outside the active crop rectangle
  ctx.save();
  ctx.fillStyle = "rgba(18, 17, 15, 0.56)";
  ctx.fillRect(0, 0, W, c.y);
  ctx.fillRect(0, c.y + c.h, W, Math.max(0, H - (c.y + c.h)));
  ctx.fillRect(0, c.y, c.x, c.h);
  ctx.fillRect(c.x + c.w, c.y, Math.max(0, W - (c.x + c.w)), c.h);

  // Subtle rule-of-thirds lines inside crop
  if (showGrid && c.w > 40 && c.h > 40) {
    ctx.strokeStyle = "rgba(255, 255, 255, 0.42)";
    ctx.lineWidth = Math.max(1, Math.round(scale));
    ctx.beginPath();
    ctx.moveTo(c.x + c.w / 3, c.y);
    ctx.lineTo(c.x + c.w / 3, c.y + c.h);
    ctx.moveTo(c.x + (2 * c.w) / 3, c.y);
    ctx.lineTo(c.x + (2 * c.w) / 3, c.y + c.h);
    ctx.moveTo(c.x, c.y + c.h / 3);
    ctx.lineTo(c.x + c.w, c.y + c.h / 3);
    ctx.moveTo(c.x, c.y + (2 * c.h) / 3);
    ctx.lineTo(c.x + c.w, c.y + (2 * c.h) / 3);
    ctx.stroke();
  }

  // White outer halo + accent border for contrast on both bright sky & dark foliage
  ctx.strokeStyle = "rgba(255, 255, 255, 0.92)";
  ctx.lineWidth = lineW + 2;
  ctx.strokeRect(c.x, c.y, c.w, c.h);

  ctx.strokeStyle = accent;
  ctx.lineWidth = lineW;
  ctx.strokeRect(c.x, c.y, c.w, c.h);

  // Corner handle brackets
  const arm = Math.max(10, Math.min(24, Math.round(Math.min(c.w, c.h) * 0.18)));
  ctx.strokeStyle = "rgb(255 255 255)";
  ctx.lineWidth = lineW + 1;
  const corners = [
    [c.x, c.y, 1, 1],
    [c.x + c.w, c.y, -1, 1],
    [c.x, c.y + c.h, 1, -1],
    [c.x + c.w, c.y + c.h, -1, -1],
  ];
  for (const [cx, cy, dx, dy] of corners) {
    ctx.beginPath();
    ctx.moveTo(cx, cy + dy * arm);
    ctx.lineTo(cx, cy);
    ctx.lineTo(cx + dx * arm, cy);
    ctx.stroke();
  }

  // Coordinate pill inside/above crop
  const fontSize = Math.max(12, Math.round(scale * 13));
  const label = `Crop ${c.w}×${c.h} px (${c.areaPct.toFixed(0)}% frame)`;
  ctx.font = `700 ${fontSize}px ui-monospace, Menlo, monospace`;
  const padX = Math.round(fontSize * 0.5);
  const padY = Math.round(fontSize * 0.28);
  const pillW = Math.min(W, ctx.measureText(label).width + padX * 2);
  const pillH = fontSize + padY * 2;
  const pillX = Math.max(0, Math.min(W - pillW, c.x));
  const pillY = c.y - pillH >= 0 ? c.y - pillH : Math.min(H - pillH, c.y + 4);
  ctx.fillStyle = accent;
  ctx.fillRect(pillX, pillY, pillW, pillH);
  ctx.fillStyle = "rgb(255 255 255)";
  ctx.textBaseline = "top";
  ctx.fillText(label, pillX + padX, pillY + padY, Math.max(20, pillW - padX * 2));
  ctx.restore();
}

/**
 * Render the Multi-model Two-Stage Wildlife Pipeline canvas at the image's natural aspect ratio.
 * Bird boxes are drawn with solid accent/good borders and Stage 2 species pills; non-bird COCO
 * detections (e.g. "dog") are shown with subtle dashed borders so gating stays visually transparent.
 */
export function drawWildlifePipelineCanvas(
  canvas,
  img,
  allDetections = [],
  { birdCrops = [], paddingRatio = 0.08, selectedId = null } = {},
) {
  if (!canvas || !img) return;
  const W = img.naturalWidth || img.width || 1;
  const H = img.naturalHeight || img.height || 1;
  if (canvas.width !== W || canvas.height !== H) {
    canvas.width = W;
    canvas.height = H;
  }
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, W, H);
  ctx.drawImage(img, 0, 0, W, H);

  const scale = Math.max(1, Math.min(W, H) / 480);
  const lineW = Math.max(2.5, Math.round(scale * 2.6));
  const fontSize = Math.max(12, Math.round(scale * 13));
  const padX = Math.round(fontSize * 0.48);
  const padY = Math.round(fontSize * 0.26);

  const accent = readCssToken("--accent", "hsl(243 79% 56%)");
  const good = readCssToken("--good", "hsl(140 67% 25%)");
  const warn = readCssToken("--warn", "hsl(39 100% 27%)");

  // 1) Draw non-bird COCO boxes softly dashed for context
  for (const d of allDetections) {
    if (!d?.box || String(d.label || "").toLowerCase() === "bird") continue;
    const c = bboxToCropRect(d.box, W, H, { paddingRatio: 0, minSize: 8 });
    if (c.w <= 0 || c.h <= 0) continue;
    ctx.save();
    ctx.strokeStyle = warn;
    ctx.lineWidth = Math.max(2, Math.round(lineW * 0.85));
    ctx.setLineDash([Math.round(scale * 7), Math.round(scale * 5)]);
    ctx.strokeRect(c.x, c.y, c.w, c.h);
    ctx.setLineDash([]);

    const text = `${d.label} ${Math.round((Number(d.score) || 0) * 100)}% (non-bird)`;
    ctx.font = `600 ${Math.max(11, Math.round(fontSize * 0.9))}px "Avenir Next", system-ui, sans-serif`;
    const pillW = Math.min(W, ctx.measureText(text).width + padX * 2);
    const pillH = Math.round(fontSize * 0.9) + padY * 2;
    const pillX = Math.max(0, Math.min(W - pillW, c.x));
    const pillY = c.y - pillH >= 0 ? c.y - pillH : Math.min(H - pillH, c.y + 2);
    ctx.fillStyle = warn;
    ctx.fillRect(pillX, pillY, pillW, pillH);
    ctx.fillStyle = "rgb(255 255 255)";
    ctx.textBaseline = "top";
    ctx.fillText(text, pillX + padX, pillY + padY, Math.max(20, pillW - padX * 2));
    ctx.restore();
  }

  // 2) Draw localized bird boxes (plus Stage 2 species annotation when classified)
  for (const item of birdCrops) {
    const c = item.cropRect || bboxToCropRect(item.box, W, H, { paddingRatio, minSize: 16 });
    if (!c || c.w <= 0 || c.h <= 0) continue;
    const isSel = selectedId && item.id === selectedId;
    const hasSpecies = Array.isArray(item.labels) && item.labels.length > 0;
    const color = hasSpecies ? good : accent;

    ctx.save();
    if (isSel) {
      ctx.strokeStyle = "rgba(255, 255, 255, 0.94)";
      ctx.lineWidth = lineW * 2.6;
      ctx.strokeRect(c.x, c.y, c.w, c.h);
    }
    ctx.strokeStyle = color;
    ctx.lineWidth = isSel ? lineW * 1.5 : lineW;
    ctx.strokeRect(c.x, c.y, c.w, c.h);

    const top = hasSpecies ? item.labels[0] : null;
    const detPct = Math.round((Number(item.detectorScore) || 0) * 100);
    const text = top
      ? `#${item.index + 1} ${prettySpeciesName(top.label)} ${Math.round(top.score * 100)}%`
      : `#${item.index + 1} bird ${detPct}%`;
    ctx.font = `700 ${fontSize}px "Avenir Next", system-ui, sans-serif`;
    const pillW = Math.min(W, ctx.measureText(text).width + padX * 2);
    const pillH = fontSize + padY * 2;
    const pillX = Math.max(0, Math.min(W - pillW, c.x));
    const pillY = c.y - pillH >= 0 ? c.y - pillH : Math.min(H - pillH, c.y + 4);
    ctx.fillStyle = color;
    ctx.fillRect(pillX, pillY, pillW, pillH);
    ctx.fillStyle = "rgb(255 255 255)";
    ctx.textBaseline = "top";
    ctx.fillText(text, pillX + padX, pillY + padY, Math.max(20, pillW - padX * 2));
    ctx.restore();
  }
}

// ── XSS-Safe DOM Renderers (Zero innerHTML) ─────────────────────────────────────────────────────

export function escapeHTML(s) {
  return String(s).replace(/[&<>"']/g, (c) => (
    { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]
  ));
}

/** The labels are ALL-CAPS species names ("AMERICAN FLAMINGO"); title-case them for display. */
export function prettyLabel(label) {
  return prettySpeciesName(label);
}

/** Render top-k species as labelled probability bars, top first (XSS-safe DOM nodes only). */
export function renderBars(container, labels, { minConfidence = 0, showResidual = false, residualMass = 0 } = {}) {
  const doc = container.ownerDocument || document;
  const list = Array.isArray(labels) ? labels : [];
  const floor = Number.isFinite(Number(minConfidence)) ? Number(minConfidence) : 0;

  const nodes = list.map(({ label, score }, i) => {
    const numScore = Number(score) || 0;
    const pct = (numScore * 100).toFixed(1);
    const belowFloor = floor > 0 && numScore < floor;

    const row = doc.createElement("div");
    row.className = "bird-bar" + (i === 0 ? " top" : "") + (belowFloor ? " below-floor" : "");

    const name = doc.createElement("span");
    name.className = "bird-name";
    name.textContent = prettyLabel(label);

    const track = doc.createElement("span");
    track.className = "bird-track";
    track.setAttribute("aria-hidden", "true");
    const fill = doc.createElement("i");
    fill.style.inlineSize = `${Math.max(1.5, Math.min(100, numScore * 100))}%`;
    track.append(fill);

    const val = doc.createElement("span");
    val.className = "bird-pct";
    val.textContent = `${pct}%`;

    row.append(name, track, val);
    return row;
  });

  if (showResidual && residualMass > 0.0005) {
    const tailRow = doc.createElement("div");
    tailRow.className = "bird-bar is-residual";

    const name = doc.createElement("span");
    name.className = "bird-name";
    name.textContent = "Other 515+ species (residual tail)";

    const track = doc.createElement("span");
    track.className = "bird-track";
    track.setAttribute("aria-hidden", "true");
    const fill = doc.createElement("i");
    fill.style.inlineSize = `${Math.max(1.5, Math.min(100, residualMass * 100))}%`;
    track.append(fill);

    const val = doc.createElement("span");
    val.className = "bird-pct";
    val.textContent = `${(residualMass * 100).toFixed(1)}%`;

    tailRow.append(name, track, val);
    nodes.push(tailRow);
  }

  container.replaceChildren(...nodes);
}

// ── Leak-Free Blob Download Manager ─────────────────────────────────────────────────────────────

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

// ── Shared Tokenized Stylesheet (Design-System Tokens Only — Zero Raw Hex) ──────────────────────

export const BIRD_CSS = `
.model-loader button { min-block-size: 44px; }
.model-loader summary { display: inline-flex; align-items: center; min-block-size: 44px; }
.bird-drop { border: 2px dashed var(--border); border-radius: var(--radius); padding: 1.1rem; text-align: center;
  background: var(--bg-raised); transition: border-color .15s, background .15s; }
.bird-drop.drag { border-color: var(--accent); background: color-mix(in srgb, var(--accent) 10%, var(--bg-raised)); }
.bird-tools { display: flex; flex-wrap: wrap; gap: .55rem; align-items: center; justify-content: center; margin: .35rem 0; }
.bird-btn { font: inherit; font-size: .88rem; min-block-size: 44px; padding: .45rem .9rem; border-radius: var(--radius-sm);
  border: 1px solid var(--border); background: var(--bg-raised); color: var(--color); cursor: pointer; box-shadow: var(--shadow-sm); }
.bird-btn:hover:not([disabled]), .bird-btn:focus-visible { border-color: var(--accent); color: var(--accent); background: var(--bg-raised); }
.bird-btn[disabled] { opacity: .5; cursor: not-allowed; }
.bird-hint { font-size: .84rem; color: var(--muted); margin: .3rem 0; }
.bird-samples { display: flex; flex-wrap: wrap; gap: .55rem; justify-content: center; margin-top: .55rem; }
.bird-sample { border: 2px solid var(--border); border-radius: var(--radius-sm); overflow: hidden; padding: 0;
  min-inline-size: 64px; min-block-size: 64px; cursor: pointer; background: var(--bg-raised); line-height: 0; box-shadow: var(--shadow-sm); }
.bird-sample img { display: block; block-size: 64px; inline-size: 64px; object-fit: cover; }
.bird-sample:hover:not(:disabled), .bird-sample:focus-visible { border-color: var(--accent); }
.bird-sample[aria-pressed="true"] { border-color: var(--accent); box-shadow: 0 0 0 2px color-mix(in srgb, var(--accent) 25%, transparent); }
.bird-wrap { display: flex; flex-wrap: wrap; gap: 1.2rem; align-items: flex-start; margin-top: .85rem; }
.bird-wrap[hidden] { display: none; }
.bird-preview { flex: none; max-inline-size: 100%; }
.bird-preview img { max-inline-size: min(100%, 280px); max-block-size: 320px; block-size: auto; inline-size: auto;
  border-radius: var(--radius-sm); border: 1px solid var(--border); display: block; }
.bird-preview img[hidden] { display: none; }
.bird-results { flex: 1 1 15rem; min-inline-size: 0; }
.bird-guess { font-size: 1.25rem; font-weight: 700; margin: 0 0 .5rem; min-block-size: 1.6rem; }
.bird-bars { display: flex; flex-direction: column; gap: .38rem; max-inline-size: 30rem; }
.bird-bar { display: grid; grid-template-columns: minmax(0, 1fr) minmax(4.5rem, 7rem) 3.4rem; align-items: center; gap: .5rem; font-size: .86rem; }
.bird-bar.top .bird-name { font-weight: 700; }
.bird-bar.below-floor { opacity: .52; }
.bird-bar.is-residual .bird-name { font-style: italic; color: var(--muted); }
.bird-name { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.bird-track { block-size: 9px; border-radius: 999px; background: color-mix(in srgb, var(--color) 12%, transparent); overflow: hidden; }
.bird-track > i { display: block; block-size: 100%; border-radius: 999px;
  background: color-mix(in srgb, var(--accent) 76%, var(--good)); }
.bird-bar.top .bird-track > i { background: var(--good); }
.bird-bar.below-floor .bird-track > i { background: var(--border-strong); }
.bird-bar.is-residual .bird-track > i { background: var(--muted); }
.bird-pct { font-family: var(--font-mono); text-align: end; font-size: .8rem; color: var(--muted); }
.bird-bar.top .bird-pct { color: var(--color); font-weight: 600; }
.readout { display: flex; flex-wrap: wrap; gap: .75rem 1.1rem; font-family: var(--font-mono);
  font-size: .8rem; color: var(--muted); margin-top: .7rem; }
.readout b { color: var(--color); font-weight: 600; }

/* Shared ladder rung UI primitives (zero raw hex, >=44px tap targets, portrait-safe canvases) */
.sample-strip { display: flex; flex-wrap: wrap; gap: .55rem; margin: .65rem 0; }
.sample-btn { display: inline-flex; flex-direction: column; align-items: center; gap: .3rem; padding: .35rem;
  min-inline-size: 5.5rem; min-block-size: 44px; border: 2px solid var(--border); border-radius: var(--radius-sm);
  background: var(--bg-raised); color: var(--color); cursor: pointer; box-shadow: var(--shadow-sm); text-align: center; }
.sample-btn img { display: block; inline-size: 5rem; block-size: 3.6rem; object-fit: cover; border-radius: calc(var(--radius-sm) - 3px); }
.sample-btn .sample-lbl { font-size: .76rem; font-weight: 500; line-height: 1.25; color: var(--color); }
.sample-btn:hover:not(:disabled) { border-color: var(--accent); background: var(--bg-raised); color: var(--accent); }
.sample-btn[aria-pressed="true"] { border-color: var(--accent); background: color-mix(in srgb, var(--accent) 10%, var(--bg-raised)); }
.sample-btn[aria-pressed="true"] .sample-lbl { color: var(--accent); font-weight: 700; }
.bird-toolbar { display: flex; flex-wrap: wrap; align-items: center; gap: .55rem .75rem; margin: .65rem 0; }
.bird-toolbar button { min-block-size: 44px; }
.bird-chip { font: inherit; font-size: .84rem; min-block-size: 44px; padding: .42rem .85rem; border-radius: 999px;
  border: 1px solid var(--border); background: var(--bg-raised); color: var(--color); cursor: pointer; box-shadow: var(--shadow-sm); }
.bird-chip:hover:not(:disabled) { border-color: var(--accent); color: var(--accent); background: var(--bg-raised); }
.bird-chip[aria-pressed="true"] { border-color: var(--accent); background: color-mix(in srgb, var(--accent) 12%, var(--bg-raised));
  color: var(--accent); font-weight: 600; }
.bird-metrics { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 8.75rem), 1fr)); gap: .55rem; margin: .8rem 0; }
.bird-metric { padding: .62rem .75rem; border: 1px solid var(--border); border-radius: var(--radius-sm); background: var(--bg-raised); min-inline-size: 0; }
.bird-metric span { display: block; font-family: var(--font-mono); font-size: .7rem; text-transform: uppercase; letter-spacing: .04em; color: var(--muted); }
.bird-metric strong { display: block; margin-top: .16rem; font-family: var(--font-mono); font-size: .94rem; color: var(--color); }
.bird-badge { display: inline-flex; align-items: center; padding: .16rem .58rem; border-radius: 999px; font-family: var(--font-mono);
  font-size: .74rem; font-weight: 700; border: 1px solid var(--border); background: var(--bg-secondary); color: var(--color); }
.bird-badge.is-good { color: var(--good); border-color: color-mix(in srgb, var(--good) 45%, var(--border)); background: color-mix(in srgb, var(--good) 10%, var(--bg-raised)); }
.bird-badge.is-warn { color: var(--warn); border-color: color-mix(in srgb, var(--warn) 45%, var(--border)); background: color-mix(in srgb, var(--warn) 10%, var(--bg-raised)); }
.bird-badge.is-bad { color: var(--bad); border-color: color-mix(in srgb, var(--bad) 45%, var(--border)); background: color-mix(in srgb, var(--bad) 10%, var(--bg-raised)); }
.bird-badge.is-accent { color: var(--accent); border-color: color-mix(in srgb, var(--accent) 45%, var(--border)); background: color-mix(in srgb, var(--accent) 10%, var(--bg-raised)); }
.bird-canvas { display: block; inline-size: 100%; max-inline-size: 100%; block-size: auto;
  border-radius: var(--radius-sm); border: 1px solid var(--border); background: var(--bg-raised); }
.bird-slider-row { display: flex; flex-wrap: wrap; align-items: center; gap: .4rem .75rem; margin: .45rem 0; }
.bird-slider-row label { font-size: .86rem; font-weight: 500; min-inline-size: 9rem; }
.bird-slider-row input[type="range"] { flex: 1 1 9rem; min-block-size: 44px; }
.bird-slider-row output { font-family: var(--font-mono); font-size: .84rem; font-weight: 700; color: var(--accent); min-inline-size: 3.6rem; text-align: end; }
.bird-check { display: inline-flex; align-items: center; gap: .45rem; min-block-size: 44px; padding: .2rem .4rem; font-size: .86rem; cursor: pointer; }
.bird-check input[type="checkbox"] { inline-size: 1.15rem; block-size: 1.15rem; }
.bird-table-wrap { overflow-x: auto; border: 1px solid var(--border); border-radius: var(--radius-sm); background: var(--bg-raised); margin-top: .75rem; }
.bird-table-wrap table { inline-size: 100%; }
.bird-mono { font-family: var(--font-mono); font-size: .82rem; }
.bird-tag-row { display: flex; flex-wrap: wrap; gap: .38rem; margin-top: .45rem; }
`;
