// Browser client utilities for Xenova/geoclip-large-patch14 (208.1 MB q4+int8 ONNX on
// onnxruntime-web@1.21.0 CPU WASM) and paired YOLOS-Small (57.0 MB q8 WASM) multi-model stage.
//
// Strict invariants:
//   - FIFO outbound serialization (<= 1 in-flight op per worker)
//   - Worker-identity guards + fatal error/messageerror teardown for clean Retry
//   - Immediate-reject dispose() with cancelledByEpoch semantics (zero spurious error flashes)
//   - Zero HTML string injection (DOM node builders only), zero raw hex colors
//   - Cooperative yieldToMain() (scheduler.yield with setTimeout(0) fallback)
//   - Tracked ObjectURL export downloads with reliable pagehide cleanup

import {
  applyDegradationToRgba,
  clamp,
  CLIP_IMAGE_SIZE,
  computeClipCropRect,
  DEVICE,
  DTYPE,
  EMBED_DIM,
  formatCoordinates,
  GEO_GALLERY,
  GEOCLIP_LOGIT_SCALE,
  MAP_HEIGHT,
  MAP_WIDTH,
  MAX_UPLOAD_BYTES,
  MODEL_SIZE_MB,
  projectLatLon,
  rgbaToClipFloat32CHW,
  ringToSvgPath,
  STRESS_DEGRADATIONS,
  unprojectXY,
  validateImageDimensions,
  WORLD_LANDMASSES,
  YOLOS_SIZE_MB,
} from "./geoclip-core.mjs";

const GEOCLIP_WORKER_URL = new URL("./worker.js", import.meta.url);
const YOLOS_WORKER_URL = new URL("../yolos-small/worker.js", import.meta.url);
const SVG_NS = "http://www.w3.org/2000/svg";

// ── Cooperative main-thread yield (modern-web-guidance: break-up-long-tasks) ──

export async function yieldToMain() {
  if (typeof globalThis.scheduler?.yield === "function") {
    await globalThis.scheduler.yield();
    return;
  }
  await new Promise((resolve) => setTimeout(resolve, 0));
}

// ── Theme palette reader (public/styles.css CSS variables; zero raw hex) ──────

export function readThemeColors() {
  if (typeof document === "undefined" || typeof getComputedStyle !== "function") {
    return {
      bg: "rgb(250 248 245)",
      bgRaised: "rgb(255 255 255)",
      bgSecondary: "rgb(243 240 234)",
      ink: "rgb(24 24 27)",
      muted: "rgb(82 82 91)",
      border: "rgb(224 220 212)",
      borderStrong: "rgb(188 182 172)",
      accent: "rgb(63 53 232)",
      good: "rgb(22 128 60)",
      warn: "rgb(180 83 9)",
      bad: "rgb(185 28 28)",
    };
  }
  const s = getComputedStyle(document.documentElement);
  const pick = (name, fb) => (s.getPropertyValue(name) || "").trim() || fb;
  return {
    bg: pick("--bg", "rgb(250 248 245)"),
    bgRaised: pick("--bg-raised", "rgb(255 255 255)"),
    bgSecondary: pick("--bg-secondary", "rgb(243 240 234)"),
    ink: pick("--color", "rgb(24 24 27)"),
    muted: pick("--muted", "rgb(82 82 91)"),
    border: pick("--border", "rgb(224 220 212)"),
    borderStrong: pick("--border-strong", "rgb(188 182 172)"),
    accent: pick("--accent", "rgb(63 53 232)"),
    good: pick("--good", "rgb(22 128 60)"),
    warn: pick("--warn", "rgb(180 83 9)"),
    bad: pick("--bad", "rgb(185 28 28)"),
  };
}

export function resolveMediaUrl(repoRelativePath, depthFromRoot = 2) {
  const prefix = "../".repeat(Math.max(0, depthFromRoot));
  return `${prefix}${String(repoRelativePath || "").replace(/^\/+/, "")}`;
}

// ── GeoClipEngine (lifecycle-safe FIFO Web Worker client) ─────────────────────

export class GeoClipEngine {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = DEVICE;
    this.dtype = DTYPE;
    this.sizeMB = MODEL_SIZE_MB;
    this.galleryCount = GEO_GALLERY.length;
    this.locMs = 0;
    this.embedDim = EMBED_DIM;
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
      ? this._workerFactory(GEOCLIP_WORKER_URL)
      : new Worker(GEOCLIP_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "GeoCLIP worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("GeoCLIP worker sent an unreadable message"));
    });

    this.worker = worker;
    return worker;
  }

  _teardownWorker(err, { sendDispose = false } = {}) {
    this.ready = false;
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
    const loadWaiters = this._loadWaiters;
    this._loadWaiters = [];
    for (const w of loadWaiters) w.reject(err);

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

  _onMessage(msg) {
    if (!msg) return;
    switch (msg.type) {
      case "progress":
        this.onProgress?.(msg.p);
        break;
      case "ready": {
        this.ready = true;
        this.device = msg.device || DEVICE;
        this.dtype = msg.dtype || DTYPE;
        this.sizeMB = msg.sizeMB ?? MODEL_SIZE_MB;
        this.galleryCount = msg.galleryCount ?? GEO_GALLERY.length;
        this.locMs = msg.locationMs ?? 0;
        this.embedDim = msg.embedDim ?? EMBED_DIM;
        const info = {
          device: this.device,
          dtype: this.dtype,
          sizeMB: this.sizeMB,
          galleryCount: this.galleryCount,
          locMs: this.locMs,
          locationMs: this.locMs,
          locationInitMs: msg.locationInitMs ?? 0,
          visionInitMs: msg.visionInitMs ?? 0,
          embedDim: this.embedDim,
        };
        const waiters = this._loadWaiters;
        this._loadWaiters = [];
        for (const w of waiters) w.resolve(info);
        this._pumpQueue();
        break;
      }
      case "result":
      case "probeResult": {
        if (msg.id == null) return;
        const job = this._pending.get(msg.id);
        if (!job) return;
        this._pending.delete(msg.id);
        if (this._inFlight === msg.id) this._inFlight = null;
        job.resolve(msg);
        this._pumpQueue();
        break;
      }
      case "error": {
        const err = new Error(msg.message || "GeoCLIP worker error");
        if (msg.id != null) {
          const job = this._pending.get(msg.id);
          if (!job) return;
          this._pending.delete(msg.id);
          if (this._inFlight === msg.id) this._inFlight = null;
          job.reject(err);
          this._pumpQueue();
        } else if (!this.ready || this._loadWaiters.length > 0) {
          this._teardownWorker(err);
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
        break;
      }
    }
  }

  /** Coalesced load() returning { device, dtype, sizeMB, galleryCount, locMs, embedDim }. */
  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) {
      return Promise.resolve({
        device: this.device,
        dtype: this.dtype,
        sizeMB: this.sizeMB,
        galleryCount: this.galleryCount,
        locMs: this.locMs,
        locationMs: this.locMs,
        embedDim: this.embedDim,
      });
    }
    const needKick = this._loadWaiters.length === 0;
    const w = this._ensureWorker();
    const p = new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
    });
    if (needKick) {
      try {
        w.postMessage({ type: "load" });
      } catch (err) {
        this._teardownWorker(err instanceof Error ? err : new Error(String(err)));
      }
    }
    return p;
  }

  /** Run GeoCLIP vision encoder on a prepared Float32 CHW tensor [1, 3, 224, 224]. */
  geolocateTensor(chw, { topK = 15, logitScale = GEOCLIP_LOGIT_SCALE } = {}) {
    if (!this.ready || !this.worker) {
      return Promise.reject(new Error("GeoCLIP model is not initialised yet."));
    }
    const id = ++this._id;
    const copy = chw instanceof Float32Array ? new Float32Array(chw) : new Float32Array(chw);
    return new Promise((resolve, reject) => {
      this._queue.push({
        id,
        payload: { type: "geolocate", id, chwBuffer: copy.buffer, topK, logitScale },
        transfer: [copy.buffer],
        resolve,
        reject,
      });
      this._pumpQueue();
    });
  }

  /** End-to-end helper: rasterize a DOM image/canvas (with optional degradation mode) and geolocate. */
  async geolocateSource(source, { mode = "clean", topK = 15, logitScale = GEOCLIP_LOGIT_SCALE } = {}) {
    const { chw, previewCanvas } = rasterizeClipInput(source, mode);
    const res = await this.geolocateTensor(chw, { topK, logitScale });
    return { ...res, mode, previewCanvas };
  }

  /** Run live location_model_int8.onnx on any custom [lat, lon] coordinate against the active photo. */
  probeCoord(lat, lon) {
    if (!this.ready || !this.worker) {
      return Promise.reject(new Error("GeoCLIP model is not initialised yet."));
    }
    const id = ++this._id;
    return new Promise((resolve, reject) => {
      this._queue.push({
        id,
        payload: { type: "probeCoord", id, lat: Number(lat), lon: Number(lon) },
        transfer: [],
        resolve,
        reject,
      });
      this._pumpQueue();
    });
  }

  /** Immediately release worker and reject pending operations with cancelledByEpoch = true. */
  dispose() {
    const err = new Error("GeoCLIP worker disposed");
    err.cancelledByEpoch = true;
    err.isDisposed = true;
    this._teardownWorker(err, { sendDispose: true });
  }
}

// ── YolosStageClient (reuses built models/yolos-small/worker.js for multi-model/) ──

export class YolosStageClient {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = "wasm";
    this.dtype = "q8";
    this.sizeMB = YOLOS_SIZE_MB;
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
      ? this._workerFactory(YOLOS_WORKER_URL)
      : new Worker(YOLOS_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "YOLOS-Small worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("YOLOS-Small worker sent an unreadable message"));
    });

    this.worker = worker;
    return worker;
  }

  _teardownWorker(err, { sendDispose = false } = {}) {
    this.ready = false;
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

  _onMessage(msg) {
    if (!msg) return;
    switch (msg.type) {
      case "progress":
        this.onProgress?.(msg.p);
        break;
      case "ready": {
        this.ready = true;
        this.device = msg.device || "wasm";
        this.dtype = msg.dtype || "q8";
        const info = { device: this.device, dtype: this.dtype, sizeMB: this.sizeMB };
        const waiters = this._loadWaiters;
        this._loadWaiters = [];
        for (const w of waiters) w.resolve(info);
        this._pumpQueue();
        break;
      }
      case "result": {
        if (msg.id == null) return;
        const job = this._pending.get(msg.id);
        if (!job) return;
        this._pending.delete(msg.id);
        if (this._inFlight === msg.id) this._inFlight = null;
        job.resolve(msg);
        this._pumpQueue();
        break;
      }
      case "error": {
        const err = new Error(msg.message || "YOLOS-Small worker error");
        if (msg.id != null) {
          const job = this._pending.get(msg.id);
          if (!job) return;
          this._pending.delete(msg.id);
          if (this._inFlight === msg.id) this._inFlight = null;
          job.reject(err);
          this._pumpQueue();
        } else if (!this.ready || this._loadWaiters.length > 0) {
          this._teardownWorker(err);
        }
        break;
      }
    }
  }

  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) {
      return Promise.resolve({ device: this.device, dtype: this.dtype, sizeMB: this.sizeMB });
    }
    const needKick = this._loadWaiters.length === 0;
    const w = this._ensureWorker();
    const p = new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
    });
    if (needKick) {
      try {
        w.postMessage({ type: "load", loadId: ++this._id });
      } catch (err) {
        this._teardownWorker(err instanceof Error ? err : new Error(String(err)));
      }
    }
    return p;
  }

  detectRgb({ rgb, width, height, threshold = 0.35, shortEdge = 320 }) {
    if (!this.ready || !this.worker) {
      return Promise.reject(new Error("YOLOS-Small stage is not initialised yet."));
    }
    const id = ++this._id;
    const copy = rgb instanceof Uint8ClampedArray ? new Uint8ClampedArray(rgb) : new Uint8ClampedArray(rgb);
    return new Promise((resolve, reject) => {
      this._queue.push({
        id,
        payload: { type: "detect", id, rgb: copy, width, height, threshold, shortEdge },
        transfer: [copy.buffer],
        resolve,
        reject,
      });
      this._pumpQueue();
    });
  }

  dispose() {
    const err = new Error("YOLOS-Small worker disposed");
    err.cancelledByEpoch = true;
    err.isDisposed = true;
    this._teardownWorker(err, { sendDispose: true });
  }
}

// ── Image Loading, Validation, Rasterization & Object Masking ─────────────────

export function loadImageElement(src) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.decoding = "async";
    img.onload = () => {
      if (!img.naturalWidth || !img.naturalHeight) {
        reject(new Error("Decoded image has empty dimensions."));
        return;
      }
      resolve(img);
    };
    img.onerror = () => reject(new Error(`Could not decode image: ${src}`));
    img.src = src;
  });
}

/** Validate and decode a local File upload; throws a clean message on invalid MIME/corrupt file. */
export async function loadUploadedImageFile(file) {
  if (!file) throw new Error("No file selected.");
  const name = String(file.name || "uploaded-image");
  const mime = String(file.type || "").toLowerCase();
  const hasImageExt = /\.(png|jpe?g|webp|avif|gif|bmp)$/i.test(name);
  if ((!mime || !mime.startsWith("image/")) && !hasImageExt) {
    throw new Error(`Unsupported file "${name}" (${mime || "unknown type"}). Please upload a JPEG, PNG, WebP, or AVIF photograph.`);
  }
  if (file.size > MAX_UPLOAD_BYTES) {
    throw new Error(`File "${name}" is ${(file.size / 1e6).toFixed(1)} MB — maximum supported size is 25 MB.`);
  }
  const url = URL.createObjectURL(file);
  try {
    const img = await loadImageElement(url);
    return { img, name, bytes: file.size, mime: mime || "image/*" };
  } catch {
    throw new Error(`Could not decode "${name}" as a valid photograph. Please choose a real JPEG, PNG, or WebP image.`);
  } finally {
    URL.revokeObjectURL(url);
  }
}

/** Draw an image onto a working 2D canvas bounded by maxEdge while keeping aspect ratio. */
export function prepareWorkingCanvas(img, maxEdge = 800) {
  const origW = img.naturalWidth || img.width;
  const origH = img.naturalHeight || img.height;
  validateImageDimensions(origW, origH);
  const scale = Math.min(1, maxEdge / Math.max(origW, origH));
  const width = Math.max(1, Math.round(origW * scale));
  const height = Math.max(1, Math.round(origH * scale));
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(img, 0, 0, width, height);
  return { canvas, width, height, origWidth: origW, origHeight: origH };
}

/**
 * Center-crop & resize a canvas/image into a 224x224 CLIP input tensor [1, 3, 224, 224],
 * applying any of the 5 Wild geolocation stress degradations cleanly.
 */
export function rasterizeClipInput(source, mode = "clean") {
  const srcW = source.naturalWidth || source.width;
  const srcH = source.naturalHeight || source.height;
  validateImageDimensions(srcW, srcH);

  const degSpec = STRESS_DEGRADATIONS.find((d) => d.id === mode);
  const cropRatio = degSpec ? degSpec.cropRatio : 1.0;
  const rect = computeClipCropRect(srcW, srcH, cropRatio);

  const previewCanvas = document.createElement("canvas");
  previewCanvas.width = CLIP_IMAGE_SIZE;
  previewCanvas.height = CLIP_IMAGE_SIZE;
  const ctx = previewCanvas.getContext("2d", { willReadFrequently: true });
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(source, rect.sx, rect.sy, rect.sw, rect.sh, 0, 0, CLIP_IMAGE_SIZE, CLIP_IMAGE_SIZE);

  const imgData = ctx.getImageData(0, 0, CLIP_IMAGE_SIZE, CLIP_IMAGE_SIZE);
  const processed = applyDegradationToRgba(imgData.data, CLIP_IMAGE_SIZE, CLIP_IMAGE_SIZE, mode);
  if (mode !== "clean" && mode !== "center-crop") {
    imgData.data.set(processed);
    ctx.putImageData(imgData, 0, 0);
  }
  const chw = rgbaToClipFloat32CHW(processed, CLIP_IMAGE_SIZE, CLIP_IMAGE_SIZE);
  return { chw, rgba: processed, previewCanvas, cropRect: rect };
}

/** Convert a canvas into a tightly packed RGB Uint8ClampedArray for Stage 2 YOLOS-Small. */
export function canvasToRgbBuffer(sourceCanvas, maxEdge = 512) {
  const srcW = sourceCanvas.width;
  const srcH = sourceCanvas.height;
  const scale = Math.min(1, maxEdge / Math.max(srcW, srcH));
  const width = Math.max(1, Math.round(srcW * scale));
  const height = Math.max(1, Math.round(srcH * scale));
  const tmp = document.createElement("canvas");
  tmp.width = width;
  tmp.height = height;
  const ctx = tmp.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(sourceCanvas, 0, 0, width, height);
  const rgba = ctx.getImageData(0, 0, width, height).data;
  const rgb = new Uint8ClampedArray(width * height * 3);
  for (let i = 0, j = 0; i < rgba.length; i += 4, j += 3) {
    rgb[j] = rgba[i];
    rgb[j + 1] = rgba[i + 1];
    rgb[j + 2] = rgba[i + 2];
  }
  return { rgb, width, height, scaleX: width / srcW, scaleY: height / srcH };
}

/** Paint over detected YOLOS-Small bounding boxes with CLIP-neutral gray to test background-only GeoCLIP signal. */
export function buildObjectMaskedCanvas(sourceCanvas, detections, detWidth, detHeight) {
  const out = document.createElement("canvas");
  out.width = sourceCanvas.width;
  out.height = sourceCanvas.height;
  const ctx = out.getContext("2d");
  ctx.drawImage(sourceCanvas, 0, 0);
  if (!Array.isArray(detections) || !detections.length) return out;
  const sx = out.width / Math.max(1, detWidth);
  const sy = out.height / Math.max(1, detHeight);
  ctx.fillStyle = "rgb(123 117 104)";
  for (const d of detections) {
    const x = Math.max(0, Math.floor(d.box.xmin * sx));
    const y = Math.max(0, Math.floor(d.box.ymin * sy));
    const w = Math.max(2, Math.ceil((d.box.xmax - d.box.xmin) * sx));
    const h = Math.max(2, Math.ceil((d.box.ymax - d.box.ymin) * sy));
    ctx.fillRect(x, y, w, h);
  }
  return out;
}

/** Draw YOLOS-Small detection boxes & labels cleanly over a scene canvas (using theme CSS tokens). */
export function renderDetectionsCanvas(targetCanvas, sourceCanvas, detections, detWidth, detHeight) {
  const colors = readThemeColors();
  targetCanvas.width = sourceCanvas.width;
  targetCanvas.height = sourceCanvas.height;
  const ctx = targetCanvas.getContext("2d");
  ctx.drawImage(sourceCanvas, 0, 0);
  if (!Array.isArray(detections) || !detections.length) return;
  const sx = targetCanvas.width / Math.max(1, detWidth);
  const sy = targetCanvas.height / Math.max(1, detHeight);
  ctx.lineWidth = Math.max(2, Math.round(targetCanvas.width / 260));
  ctx.font = `600 ${Math.max(12, Math.round(targetCanvas.width / 42))}px ui-monospace, monospace`;

  for (let i = 0; i < detections.length; i++) {
    const d = detections[i];
    const x = d.box.xmin * sx;
    const y = d.box.ymin * sy;
    const w = (d.box.xmax - d.box.xmin) * sx;
    const h = (d.box.ymax - d.box.ymin) * sy;
    const stroke = i === 0 ? colors.accent : colors.warn;
    ctx.strokeStyle = stroke;
    ctx.strokeRect(x, y, w, h);
    const tag = `${d.label} ${Math.round(d.score * 100)}%`;
    const tw = ctx.measureText(tag).width + 10;
    const th = Math.max(18, Math.round(targetCanvas.width / 32));
    const ty = Math.max(0, y - th);
    ctx.fillStyle = stroke;
    ctx.fillRect(x, ty, tw, th);
    ctx.fillStyle = "rgb(255 255 255)";
    ctx.fillText(tag, x + 5, ty + th - 5);
  }
}

// ── Interactive Zero-Network Vector World Radar + Heatmap SVG (DOM-only) ──────

function svgEl(tag, attrs = {}) {
  const el = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v != null) el.setAttribute(k, String(v));
  }
  return el;
}

/**
 * Render the zero-network vector world radar & cosine heatmap directly into an <svg> element.
 * Strictly DOM-based (zero HTML string injection) and styled with public/styles.css CSS custom properties.
 */
export function renderWorldRadarSvg(
  svgNode,
  {
    ranked = [],
    allCosines = null,
    probeCoord = null,
    compareCoord = null,
    truthCoord = null,
    selectedAnchorId = null,
    interactiveMapClick = false,
    onSelectAnchor = null,
    onMapClick = null,
  } = {},
) {
  if (!svgNode) return;
  svgNode.setAttribute("viewBox", `0 0 ${MAP_WIDTH} ${MAP_HEIGHT}`);

  const frag = document.createDocumentFragment();

  // Ocean background
  frag.append(
    svgEl("rect", {
      x: 0,
      y: 0,
      width: MAP_WIDTH,
      height: MAP_HEIGHT,
      class: "geo-map-ocean",
    }),
  );

  // Subtle equirectangular graticule (every 30 deg lat, 60 deg lon)
  const gridGroup = svgEl("g", { class: "geo-map-grid", "aria-hidden": "true" });
  for (let lat = -60; lat <= 60; lat += 30) {
    const { y } = projectLatLon(lat, 0, MAP_WIDTH, MAP_HEIGHT);
    gridGroup.append(svgEl("line", { x1: 0, y1: y.toFixed(1), x2: MAP_WIDTH, y2: y.toFixed(1) }));
  }
  for (let lon = -120; lon <= 120; lon += 60) {
    const { x } = projectLatLon(0, lon, MAP_WIDTH, MAP_HEIGHT);
    gridGroup.append(svgEl("line", { x1: x.toFixed(1), y1: 0, x2: x.toFixed(1), y2: MAP_HEIGHT }));
  }
  frag.append(gridGroup);

  // Vector landmasses
  const landGroup = svgEl("g", { class: "geo-map-land", "aria-hidden": "true" });
  for (const mass of WORLD_LANDMASSES) {
    landGroup.append(svgEl("path", { d: ringToSvgPath(mass.ring, MAP_WIDTH, MAP_HEIGHT) }));
  }
  frag.append(landGroup);

  // Cosine similarity heatmap field across all 180 anchors (soft glowing discs for top cosine quantile)
  if (Array.isArray(allCosines) && allCosines.length === GEO_GALLERY.length) {
    let minC = Infinity;
    let maxC = -Infinity;
    for (let i = 0; i < allCosines.length; i++) {
      const c = allCosines[i];
      if (c < minC) minC = c;
      if (c > maxC) maxC = c;
    }
    const span = Math.max(0.01, maxC - minC);
    const heatGroup = svgEl("g", { class: "geo-map-heat", "aria-hidden": "true" });
    for (let i = 0; i < GEO_GALLERY.length; i++) {
      const norm = clamp((allCosines[i] - minC) / span, 0, 1);
      if (norm < 0.58) continue;
      const intensity = (norm - 0.58) / 0.42;
      const { x, y } = projectLatLon(GEO_GALLERY[i].lat, GEO_GALLERY[i].lon, MAP_WIDTH, MAP_HEIGHT);
      heatGroup.append(
        svgEl("circle", {
          cx: x.toFixed(1),
          cy: y.toFixed(1),
          r: (10 + intensity * 26).toFixed(1),
          opacity: (0.08 + intensity * 0.28).toFixed(3),
          class: intensity > 0.72 ? "geo-heat-hot" : "geo-heat-warm",
        }),
      );
    }
    frag.append(heatGroup);
  }

  // Optional geodesic connector from Top-1 to Truth or Compare/Probe coordinate
  if (ranked.length && (truthCoord || compareCoord || probeCoord)) {
    const top1 = ranked[0];
    const p1 = projectLatLon(top1.lat, top1.lon, MAP_WIDTH, MAP_HEIGHT);
    const target = probeCoord || compareCoord || truthCoord;
    if (target && Number.isFinite(target.lat) && Number.isFinite(target.lon)) {
      const p2 = projectLatLon(target.lat, target.lon, MAP_WIDTH, MAP_HEIGHT);
      frag.append(
        svgEl("line", {
          x1: p1.x.toFixed(1),
          y1: p1.y.toFixed(1),
          x2: p2.x.toFixed(1),
          y2: p2.y.toFixed(1),
          class: "geo-map-arc",
        }),
      );
    }
  }

  // Optional truth reference marker (outline diamond)
  if (truthCoord && Number.isFinite(truthCoord.lat) && Number.isFinite(truthCoord.lon)) {
    const pt = projectLatLon(truthCoord.lat, truthCoord.lon, MAP_WIDTH, MAP_HEIGHT);
    const d = 7;
    const poly = svgEl("polygon", {
      points: `${pt.x.toFixed(1)},${(pt.y - d).toFixed(1)} ${(pt.x + d).toFixed(1)},${pt.y.toFixed(1)} ${pt.x.toFixed(1)},${(pt.y + d).toFixed(1)} ${(pt.x - d).toFixed(1)},${pt.y.toFixed(1)}`,
      class: "geo-pin-truth",
    });
    const t = svgEl("title");
    t.textContent = `Reference origin: ${truthCoord.name || formatCoordinates(truthCoord.lat, truthCoord.lon)}`;
    poly.append(t);
    frag.append(poly);
  }

  // Ranked anchor pins (Top 12) + radar rings around #1
  const pinGroup = svgEl("g", { class: "geo-map-pins" });
  const visible = (ranked || []).slice(0, 12);
  for (let i = visible.length - 1; i >= 0; i--) {
    const r = visible[i];
    const { x, y } = projectLatLon(r.lat, r.lon, MAP_WIDTH, MAP_HEIGHT);
    const isTop1 = i === 0;
    const isSelected = r.id === selectedAnchorId;

    if (isTop1) {
      pinGroup.append(svgEl("circle", { cx: x.toFixed(1), cy: y.toFixed(1), r: "44", class: "geo-radar-ring-outer" }));
      pinGroup.append(svgEl("circle", { cx: x.toFixed(1), cy: y.toFixed(1), r: "22", class: "geo-radar-ring-inner" }));
    }

    const g = svgEl("g", {
      class: `geo-pin ${isTop1 ? "is-top1" : ""} ${isSelected ? "is-selected" : ""}`.trim(),
      tabindex: "0",
      role: "button",
      "aria-label": `#${r.rank} ${r.name}, ${r.country} — ${r.probPct}% probability, cosine ${r.cosine}`,
    });
    const dot = svgEl("circle", {
      cx: x.toFixed(1),
      cy: y.toFixed(1),
      r: isTop1 ? "8.5" : isSelected ? "7" : Math.max(4, 6.2 - i * 0.25).toFixed(1),
    });
    const title = svgEl("title");
    title.textContent = `#${r.rank} ${r.name}, ${r.country} · ${r.probPct}% · cos ${r.cosine}`;
    g.append(dot, title);

    if (onSelectAnchor) {
      const activate = (ev) => {
        ev.stopPropagation();
        onSelectAnchor(r);
      };
      g.addEventListener("click", activate);
      g.addEventListener("keydown", (ev) => {
        if (ev.key === "Enter" || ev.key === " ") {
          ev.preventDefault();
          activate(ev);
        }
      });
    }
    pinGroup.append(g);
  }
  frag.append(pinGroup);

  // Optional custom coordinate probe crosshair
  if (probeCoord && Number.isFinite(probeCoord.lat) && Number.isFinite(probeCoord.lon)) {
    const pp = projectLatLon(probeCoord.lat, probeCoord.lon, MAP_WIDTH, MAP_HEIGHT);
    const pg = svgEl("g", { class: "geo-pin-probe" });
    pg.append(
      svgEl("line", { x1: (pp.x - 11).toFixed(1), y1: pp.y.toFixed(1), x2: (pp.x + 11).toFixed(1), y2: pp.y.toFixed(1) }),
      svgEl("line", { x1: pp.x.toFixed(1), y1: (pp.y - 11).toFixed(1), x2: pp.x.toFixed(1), y2: (pp.y + 11).toFixed(1) }),
      svgEl("circle", { cx: pp.x.toFixed(1), cy: pp.y.toFixed(1), r: "6.5" }),
    );
    const t = svgEl("title");
    t.textContent = `Custom probe: ${formatCoordinates(probeCoord.lat, probeCoord.lon)}${
      Number.isFinite(probeCoord.cosine) ? ` · cos ${probeCoord.cosine}` : ""
    }`;
    pg.append(t);
    frag.append(pg);
  }

  // Optional comparison anchor ring
  if (compareCoord && Number.isFinite(compareCoord.lat) && Number.isFinite(compareCoord.lon)) {
    const cp = projectLatLon(compareCoord.lat, compareCoord.lon, MAP_WIDTH, MAP_HEIGHT);
    const cg = svgEl("circle", {
      cx: cp.x.toFixed(1),
      cy: cp.y.toFixed(1),
      r: "9",
      class: "geo-pin-compare",
    });
    const t = svgEl("title");
    t.textContent = `Comparison anchor: ${compareCoord.name || formatCoordinates(compareCoord.lat, compareCoord.lon)}`;
    cg.append(t);
    frag.append(cg);
  }

  svgNode.replaceChildren(frag);

  if (interactiveMapClick && onMapClick && !svgNode.dataset.clickBound) {
    svgNode.dataset.clickBound = "1";
    svgNode.addEventListener("click", (ev) => {
      const rect = svgNode.getBoundingClientRect();
      if (!rect.width || !rect.height) return;
      const sx = ((ev.clientX - rect.left) / rect.width) * MAP_WIDTH;
      const sy = ((ev.clientY - rect.top) / rect.height) * MAP_HEIGHT;
      const coord = unprojectXY(sx, sy, MAP_WIDTH, MAP_HEIGHT);
      onMapClick(coord);
    });
  }
}

/** Render a compact 64-dimension barcode strip of the 512-dim GeoCLIP L2-normalized embedding. */
export function renderEmbeddingStripCanvas(canvas, embedSample) {
  if (!canvas) return;
  const colors = readThemeColors();
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  ctx.fillStyle = colors.bg;
  ctx.fillRect(0, 0, w, h);

  const mid = Math.floor(h / 2);
  ctx.strokeStyle = colors.border;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(0, mid + 0.5);
  ctx.lineTo(w, mid + 0.5);
  ctx.stroke();

  if (!Array.isArray(embedSample) || !embedSample.length) return;
  let maxAbs = 0.05;
  for (const v of embedSample) maxAbs = Math.max(maxAbs, Math.abs(v));
  const barW = Math.max(2, (w - 16) / embedSample.length);
  for (let i = 0; i < embedSample.length; i++) {
    const v = embedSample[i] / maxAbs;
    const bh = Math.max(2, Math.abs(v) * (mid - 8));
    const x = 8 + i * barW;
    ctx.fillStyle = v >= 0 ? colors.accent : colors.warn;
    ctx.fillRect(x, v >= 0 ? mid - bh : mid, Math.max(1.5, barW - 1.5), bh);
  }
}

// ── Drag-Drop, Paste, & Tracked Exports ───────────────────────────────────────

export function wireImageDropAndPaste({ dropZone, fileInput, multiple = false, onFiles }) {
  if (fileInput) {
    fileInput.addEventListener("change", async () => {
      const files = [...(fileInput.files || [])];
      fileInput.value = "";
      if (files.length) await onFiles(multiple ? files : [files[0]]);
    });
  }
  if (dropZone) {
    const setOver = (flag) => dropZone.classList.toggle("is-dragover", flag);
    dropZone.addEventListener("dragover", (e) => {
      e.preventDefault();
      setOver(true);
    });
    dropZone.addEventListener("dragleave", () => setOver(false));
    dropZone.addEventListener("drop", async (e) => {
      e.preventDefault();
      setOver(false);
      const files = [...(e.dataTransfer?.files || [])];
      if (files.length) await onFiles(multiple ? files : [files[0]]);
    });
  }
  const onPaste = async (e) => {
    const items = [...(e.clipboardData?.items || [])];
    const files = items
      .filter((it) => it.kind === "file")
      .map((it) => it.getAsFile())
      .filter(Boolean);
    if (files.length) await onFiles(multiple ? files : [files[0]]);
  };
  window.addEventListener("paste", onPaste);
  return () => window.removeEventListener("paste", onPaste);
}

const activeBlobUrls = new Set();

export function revokePendingDownloads() {
  for (const url of activeBlobUrls) {
    try {
      URL.revokeObjectURL(url);
    } catch { /* ignore */ }
  }
  activeBlobUrls.clear();
}

export function exportTextFile(content, filename, mimeType = "text/plain;charset=utf-8") {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  activeBlobUrls.add(url);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => {
    URL.revokeObjectURL(url);
    activeBlobUrls.delete(url);
  }, 60_000);
  return blob.size;
}
