// Front-end lifecycle-safe Web Worker clients, white-flattened 0x0-guarded image prep,
// OffscreenCanvas/Canvas 2D mask & instance compositors, snapshot-safe PNG export, and
// XSS-safe DOM helpers for Meta EdgeTAM (worker.js) paired with Roboflow RF-DETR Nano
// (../rf-detr-nano/worker.js).
//
// Enforces FIFO outbound queues (<= 1 in-flight op per worker), worker-identity guards,
// fatal error/messageerror/load-error teardown for clean Retry recovery, coalesced load(),
// immediate-reject dispose(), and tracked Blob URL cleanup on pagehide.
// DOM-only node construction (zero HTML string injection) and zero raw hex colors.

import {
  computeBoundedDimensions,
  DEFAULT_MASK_RGB,
  flattenRgbaToWhiteRgb,
  INSTANCE_PALETTE,
  pixelBoxToNormalized,
  RFDETR_SIZE_MB,
  RFDETR_WASM_DTYPE,
  validateImageDimensions,
  WASM_DTYPE,
  WASM_DTYPE_LABEL,
  WASM_SIZE_MB,
} from "./edgetam-core.mjs";

const EDGETAM_WORKER_URL = new URL("./worker.js", import.meta.url);
const RFDETR_WORKER_URL = new URL("../rf-detr-nano/worker.js", import.meta.url);

// ── EdgeTamEngine ────────────────────────────────────────────────────────────

export class EdgeTamEngine {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = "wasm";
    this.dtype = { ...WASM_DTYPE };
    this.dtypeLabel = WASM_DTYPE_LABEL;
    this.sizeMB = WASM_SIZE_MB;
    this.reason = null;
    this.gpu = null;
    this.requestedBackend = null;
    this._loadingBackend = null;
    this._loadId = 0;
    this._activeLoadId = null;
    this.onProgress = null;
    this._loadWaiters = [];
    this._probeWaiters = [];
    this._pending = new Map();
    this._queue = [];
    this._inFlight = null;
    this._id = 0;
  }

  _ensureWorker() {
    if (this.worker) return this.worker;
    const worker = this._workerFactory
      ? this._workerFactory(EDGETAM_WORKER_URL)
      : new Worker(EDGETAM_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "Meta EdgeTAM worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("Meta EdgeTAM worker sent an unreadable message"));
    });

    this.worker = worker;
    return worker;
  }

  _teardownWorker(err, { sendDispose = false } = {}) {
    this.ready = false;
    this.requestedBackend = null;
    this._loadingBackend = null;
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
    this._rejectAll(err);
  }

  _rejectAll(err) {
    const loadWaiters = this._loadWaiters;
    this._loadWaiters = [];
    for (const w of loadWaiters) w.reject(err);

    const probeWaiters = this._probeWaiters;
    this._probeWaiters = [];
    for (const w of probeWaiters) w.reject(err);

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
      case "probe-result": {
        this.gpu = msg.gpu || null;
        const waiters = this._probeWaiters;
        this._probeWaiters = [];
        for (const w of waiters) w.resolve(msg);
        break;
      }
      case "ready": {
        // Ignore stale ready replies from a superseded earlier backend load.
        if (msg.loadId != null && this._activeLoadId != null && msg.loadId !== this._activeLoadId) {
          break;
        }
        this.ready = true;
        this.device = msg.device || "wasm";
        this.dtype = msg.dtype || this.dtype;
        this.dtypeLabel = msg.dtypeLabel || this.dtypeLabel;
        this.sizeMB = msg.sizeMB ?? this.sizeMB;
        this.reason = msg.reason || null;
        this.gpu = msg.gpu || this.gpu;
        this.requestedBackend = this._loadingBackend || this.requestedBackend || "auto";
        this._loadingBackend = null;
        this._activeLoadId = null;
        const info = {
          device: this.device,
          dtype: this.dtype,
          dtypeLabel: this.dtypeLabel,
          sizeMB: this.sizeMB,
          reason: this.reason,
          gpu: this.gpu,
        };
        const waiters = this._loadWaiters;
        this._loadWaiters = [];
        for (const w of waiters) w.resolve(info);
        this._pumpQueue();
        break;
      }
      case "embedded": {
        if (msg.id == null) return;
        const job = this._pending.get(msg.id);
        if (!job) return;
        this._pending.delete(msg.id);
        if (this._inFlight === msg.id) this._inFlight = null;
        job.resolve({
          imageKey: msg.imageKey || null,
          cached: Boolean(msg.cached),
          originalSize: msg.originalSize || [0, 0],
          reshapedSize: msg.reshapedSize || [1024, 1024],
          embeddingLevels: msg.embeddingLevels ?? 3,
          ms: msg.ms ?? 0,
          device: msg.device || this.device,
          dtype: msg.dtype || this.dtype,
          dtypeLabel: msg.dtypeLabel || this.dtypeLabel,
          sizeMB: msg.sizeMB ?? this.sizeMB,
        });
        this._pumpQueue();
        break;
      }
      case "result": {
        if (msg.id == null) return;
        const job = this._pending.get(msg.id);
        if (!job) return;
        this._pending.delete(msg.id);
        if (this._inFlight === msg.id) this._inFlight = null;
        job.resolve({
          imageKey: msg.imageKey || null,
          width: msg.width ?? 0,
          height: msg.height ?? 0,
          masks: msg.masks || [],
          overlays: msg.overlays || [],
          areas: msg.areas || [],
          scores: msg.scores || [],
          objScore: msg.objScore ?? null,
          bestIndex: msg.bestIndex ?? 0,
          numMasks: msg.numMasks ?? (msg.masks?.length || 0),
          points: msg.points || [],
          box: msg.box || null,
          ms: msg.ms ?? 0,
          device: msg.device || this.device,
          dtype: msg.dtype || this.dtype,
          dtypeLabel: msg.dtypeLabel || this.dtypeLabel,
          sizeMB: msg.sizeMB ?? this.sizeMB,
        });
        this._pumpQueue();
        break;
      }
      case "error": {
        // Ignore stale load-phase errors from a superseded earlier backend load.
        if (
          msg.id == null &&
          msg.loadId != null &&
          this._activeLoadId != null &&
          msg.loadId !== this._activeLoadId
        ) {
          break;
        }
        const err = new Error(msg.message || "Meta EdgeTAM worker error");
        if (msg.id != null) {
          const job = this._pending.get(msg.id);
          if (!job) return;
          this._pending.delete(msg.id);
          if (this._inFlight === msg.id) this._inFlight = null;
          job.reject(err);
          this._pumpQueue();
        } else if (!this.ready || this._loadWaiters.length > 0) {
          // Load-phase worker failure: tear down worker so Retry spawns a clean fresh worker.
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

  probe() {
    const worker = this._ensureWorker();
    return new Promise((resolve, reject) => {
      this._probeWaiters.push({ resolve, reject });
      worker.postMessage({ type: "probe" });
    });
  }

  /** Coalesced load() supporting backend switching ("auto" | "wasm" | "webgpu"). */
  load(onProgress, { backend = "auto" } = {}) {
    if (onProgress) this.onProgress = onProgress;
    const reqBackend = String(backend || "auto").toLowerCase();
    if (
      this.ready &&
      this.worker &&
      (this.requestedBackend === reqBackend ||
        (reqBackend === "wasm" && this.device === "wasm") ||
        (reqBackend === "webgpu" && this.device === "webgpu"))
    ) {
      return Promise.resolve({
        device: this.device,
        dtype: this.dtype,
        dtypeLabel: this.dtypeLabel,
        sizeMB: this.sizeMB,
        reason: this.reason,
        gpu: this.gpu,
      });
    }

    const worker = this._ensureWorker();
    const isSameInFlight = this._loadWaiters.length > 0 && this._loadingBackend === reqBackend;
    // Mark not-ready synchronously so no embed/segment op slips into an outgoing backend.
    this.ready = false;

    if (isSameInFlight) {
      return new Promise((resolve, reject) => {
        this._loadWaiters.push({ resolve, reject, loadId: this._activeLoadId });
      });
    }

    // Supersede any in-flight waiters targeting a different backend cleanly.
    if (this._loadWaiters.length > 0) {
      const staleWaiters = this._loadWaiters;
      this._loadWaiters = [];
      const supErr = new Error(`Load for "${this._loadingBackend}" superseded by "${reqBackend}"`);
      for (const w of staleWaiters) w.reject(supErr);
    }

    const loadId = ++this._loadId;
    this._activeLoadId = loadId;
    this._loadingBackend = reqBackend;
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject, loadId });
      worker.postMessage({ type: "load", backend: reqBackend, loadId });
    });
  }

  /**
   * Compute & cache EdgeTAM vision-encoder embeddings for one image (strictly FIFO-serialized).
   * Clones any provided RGB buffer before transferring so caller buffers remain intact.
   */
  embed({ imageKey = null, rgb = null, width = 0, height = 0, imageUrl = null } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Meta EdgeTAM is not initialised yet."));
    }
    const id = ++this._id;
    let payload;
    let transfer = [];

    if (rgb && width > 0 && height > 0) {
      const copy = new Uint8ClampedArray(rgb);
      payload = {
        type: "embed",
        id,
        imageKey: imageKey ? String(imageKey) : null,
        rgb: copy,
        width,
        height,
      };
      transfer = [copy.buffer];
    } else if (imageUrl) {
      payload = {
        type: "embed",
        id,
        imageKey: imageKey ? String(imageKey) : null,
        imageUrl: String(imageUrl),
      };
    } else {
      return Promise.reject(new Error("No valid image pixel buffer or URL provided."));
    }

    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, transfer, resolve, reject });
      this._pumpQueue();
    });
  }

  /**
   * Decode 3 ambiguity masks from cached image embeddings given point and/or box prompts.
   */
  segment({
    points = [],
    box = null,
    colorRgb = DEFAULT_MASK_RGB,
    includeOverlays = true,
  } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Meta EdgeTAM is not initialised yet."));
    }
    const id = ++this._id;
    const payload = {
      type: "segment",
      id,
      points: Array.isArray(points) ? points : [],
      box: box || null,
      colorRgb: Array.isArray(colorRgb) ? [...colorRgb] : [...DEFAULT_MASK_RGB],
      includeOverlays: Boolean(includeOverlays),
    };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, transfer: [], resolve, reject });
      this._pumpQueue();
    });
  }

  /** Terminate the worker and immediately reject every queued/in-flight/load promise. */
  dispose(reason = "Meta EdgeTAM disposed") {
    this._teardownWorker(new Error(reason), { sendDispose: true });
  }
}

// ── RfDetrStageClient (reuses ../rf-detr-nano/worker.js with strict FIFO) ────

export class RfDetrStageClient {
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
    this.dtype = RFDETR_WASM_DTYPE;
    this.sizeMB = RFDETR_SIZE_MB;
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
      onFatal(new Error(e?.message || "RF-DETR Nano worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("RF-DETR Nano worker sent an unreadable message"));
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
      this.device = msg.device || "wasm";
      this.dtype = msg.dtype || RFDETR_WASM_DTYPE;
      const info = { device: this.device, dtype: this.dtype, sizeMB: this.sizeMB };
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      for (const w of waiters) w.resolve(info);
      this._pumpQueue();
    } else if (msg.type === "result") {
      if (msg.id == null) return;
      const job = this._pending.get(msg.id);
      if (!job) return;
      this._pending.delete(msg.id);
      if (this._inFlight === msg.id) this._inFlight = null;

      const raw = Array.isArray(msg.detections) ? msg.detections : [];
      const detections = raw
        .map((d) => {
          const score = Number(d?.score) || 0;
          const b = d?.box || {};
          const normBox = pixelBoxToNormalized(b, job.width, job.height, { minSpan: 0.01 });
          if (!normBox) return null;
          return {
            label: String(d?.label ?? "object"),
            score,
            box: {
              xmin: Math.round(normBox[0] * job.width),
              ymin: Math.round(normBox[1] * job.height),
              xmax: Math.round(normBox[2] * job.width),
              ymax: Math.round(normBox[3] * job.height),
            },
            normBox,
          };
        })
        .filter(Boolean)
        .sort((a, b) => b.score - a.score);

      job.resolve({
        detections,
        ms: Number(msg.ms) || 0,
        device: msg.device || this.device,
        dtype: msg.dtype || this.dtype,
      });
      this._pumpQueue();
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "RF-DETR Nano worker error");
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
    }
  }

  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) {
      return Promise.resolve({ device: this.device, dtype: this.dtype, sizeMB: this.sizeMB });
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

  detect(imageDataUrl, { threshold = 0.2, width = 0, height = 0 } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("RF-DETR Nano is not initialised yet."));
    }
    if (!imageDataUrl) {
      return Promise.reject(new Error("No valid image provided for RF-DETR Nano detection."));
    }
    const check = validateImageDimensions(width, height);
    if (!check.ok) {
      return Promise.reject(new Error(check.error));
    }
    const id = ++this._id;
    const payload = {
      type: "detect",
      id,
      image: imageDataUrl,
      threshold: Math.max(0.05, Math.min(0.95, Number(threshold) || 0.2)),
    };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, width: check.width, height: check.height, resolve, reject });
      this._pumpQueue();
    });
  }

  dispose(reason = "RF-DETR Nano disposed") {
    this._teardownWorker(new Error(reason), { sendDispose: true });
  }
}

// ── Media Path Resolution, Image Loading & White-Flatten Prep ────────────────

const REPO_ROOT_MARKERS = ["/models/", "/media/", "/public/"];

export function resolveMediaUrl(repoPath) {
  const clean = String(repoPath || "").replace(/^\/+/, "");
  if (typeof location === "undefined") return `/${clean}`;
  const p = location.pathname;
  for (const marker of REPO_ROOT_MARKERS) {
    const idx = p.indexOf(marker);
    if (idx >= 0) return `${p.slice(0, idx + 1)}${clean}`;
  }
  return `/${clean}`;
}

/** Load an image URL into an HTMLImageElement with strict 0x0 guard. */
export function loadImageElement(url) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.decoding = "async";
    img.onload = () => {
      const check = validateImageDimensions(img.naturalWidth, img.naturalHeight);
      if (!check.ok) {
        reject(new Error(check.error));
        return;
      }
      resolve(img);
    };
    img.onerror = () => {
      reject(new Error("Could not decode image file. Upload a valid PNG, JPEG, or WebP photo."));
    };
    img.src = url;
  });
}

/** Decode a user-uploaded File safely into an HTMLImageElement + tracked ObjectURL. */
export async function loadUploadedImageFile(file) {
  if (!file) throw new Error("No file selected.");
  if (file.type && !file.type.startsWith("image/")) {
    throw new Error(`Unsupported file type "${file.type}". Please choose an image file.`);
  }
  const objectUrl = URL.createObjectURL(file);
  try {
    const img = await loadImageElement(objectUrl);
    return { img, objectUrl, name: file.name || "Uploaded image" };
  } catch (err) {
    try {
      URL.revokeObjectURL(objectUrl);
    } catch { /* ignore */ }
    throw err;
  }
}

/**
 * Draw an HTMLImageElement (with optional normalized cropRect) onto an opaque white-flattened
 * offscreen canvas and return a clean RGB Uint8ClampedArray (plus optional dataUrl for RF-DETR).
 */
export function prepareRgbBufferFromImage(
  img,
  { maxEdge = 1024, cropRect = null, includeDataUrl = false } = {},
) {
  const natW = img?.naturalWidth ?? img?.width ?? 0;
  const natH = img?.naturalHeight ?? img?.height ?? 0;
  const check = validateImageDimensions(natW, natH);
  if (!check.ok) throw new Error(check.error);

  const sx = cropRect ? Math.max(0, Math.round(cropRect.x * check.width)) : 0;
  const sy = cropRect ? Math.max(0, Math.round(cropRect.y * check.height)) : 0;
  const sw = cropRect
    ? Math.max(1, Math.min(check.width - sx, Math.round(cropRect.w * check.width)))
    : check.width;
  const sh = cropRect
    ? Math.max(1, Math.min(check.height - sy, Math.round(cropRect.h * check.height)))
    : check.height;

  const { width, height } = computeBoundedDimensions(sw, sh, maxEdge);
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) throw new Error("2D canvas context unavailable.");

  ctx.fillStyle = "rgb(255, 255, 255)";
  ctx.fillRect(0, 0, width, height);
  ctx.drawImage(img, sx, sy, sw, sh, 0, 0, width, height);

  const imgData = ctx.getImageData(0, 0, width, height);
  const rgb = flattenRgbaToWhiteRgb(imgData.data, width, height);
  const dataUrl = includeDataUrl ? canvas.toDataURL("image/jpeg", 0.92) : null;
  return {
    rgb,
    width,
    height,
    sourceWidth: check.width,
    sourceHeight: check.height,
    dataUrl,
  };
}

// ── Canvas Rendering & Mask Compositing (Zero Raw Hex) ───────────────────────

export function closeOverlayBitmaps(overlays) {
  if (!Array.isArray(overlays)) return;
  for (const bmp of overlays) {
    try {
      bmp?.close?.();
    } catch { /* ignore */ }
  }
}

export function eventToNorm(canvas, evt) {
  const rect = canvas.getBoundingClientRect();
  if (!rect.width || !rect.height) return { x: 0.5, y: 0.5 };
  let contentLeft = rect.left;
  let contentTop = rect.top;
  let contentW = rect.width;
  let contentH = rect.height;

  const cw = Number(canvas.width) || 0;
  const ch = Number(canvas.height) || 0;
  if (cw > 0 && ch > 0) {
    const contentAspect = cw / ch;
    const boxAspect = rect.width / rect.height;
    if (Math.abs(contentAspect - boxAspect) > 1e-3) {
      if (contentAspect < boxAspect) {
        contentW = rect.height * contentAspect;
        contentLeft = rect.left + (rect.width - contentW) / 2;
      } else {
        contentH = rect.width / contentAspect;
        contentTop = rect.top + (rect.height - contentH) / 2;
      }
    }
  }

  const x = (evt.clientX - contentLeft) / Math.max(1e-6, contentW);
  const y = (evt.clientY - contentTop) / Math.max(1e-6, contentH);
  return {
    x: Math.min(1, Math.max(0, x)),
    y: Math.min(1, Math.max(0, y)),
  };
}

/**
 * Render source photo at natural aspect ratio (never locked to 3:2) with pre-composited
 * ImageBitmap mask overlay (or raw plane fallback), prompt points, prompt/draft box,
 * and optional keyboard cursor crosshair.
 */
export function drawMaskCanvas(
  canvas,
  img,
  {
    overlay = null,
    maskPlane = null,
    maskW = 0,
    maskH = 0,
    colorRgb = DEFAULT_MASK_RGB,
    opacity = 1,
    points = [],
    box = null,
    draftBox = null,
    cursorPoint = null,
    maxWidth = 960,
    maxHeight = 760,
    cropRect = null,
  } = {},
) {
  if (!canvas || !img) return null;
  const natW = img.naturalWidth || img.width || 0;
  const natH = img.naturalHeight || img.height || 0;
  const check = validateImageDimensions(natW, natH);
  if (!check.ok) return null;

  const sx = cropRect ? Math.max(0, Math.round(cropRect.x * check.width)) : 0;
  const sy = cropRect ? Math.max(0, Math.round(cropRect.y * check.height)) : 0;
  const sw = cropRect
    ? Math.max(1, Math.min(check.width - sx, Math.round(cropRect.w * check.width)))
    : check.width;
  const sh = cropRect
    ? Math.max(1, Math.min(check.height - sy, Math.round(cropRect.h * check.height)))
    : check.height;

  const scale = Math.min(1, maxWidth / sw, maxHeight / sh);
  const w = Math.max(1, Math.round(sw * scale));
  const h = Math.max(1, Math.round(sh * scale));

  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }

  const ctx = canvas.getContext("2d");
  if (!ctx) return null;

  ctx.fillStyle = "rgb(255, 255, 255)";
  ctx.fillRect(0, 0, w, h);
  ctx.drawImage(img, sx, sy, sw, sh, 0, 0, w, h);

  if (overlay) {
    ctx.save();
    ctx.globalAlpha = Math.max(0, Math.min(1, Number(opacity) ?? 1));
    ctx.drawImage(overlay, 0, 0, w, h);
    ctx.restore();
  } else if (maskPlane && maskW > 0 && maskH > 0) {
    const tmp = document.createElement("canvas");
    tmp.width = maskW;
    tmp.height = maskH;
    const tctx = tmp.getContext("2d");
    const idata = tctx.createImageData(maskW, maskH);
    const d = idata.data;
    const [r, g, b] = colorRgb || DEFAULT_MASK_RGB;
    const fa = Math.round(0.48 * Math.max(0, Math.min(1, Number(opacity) ?? 1)) * 255);
    for (let i = 0; i < maskW * maskH; i++) {
      if (maskPlane[i]) {
        const j = i * 4;
        d[j] = r;
        d[j + 1] = g;
        d[j + 2] = b;
        d[j + 3] = fa;
      }
    }
    tctx.putImageData(idata, 0, 0);
    ctx.drawImage(tmp, 0, 0, w, h);
  }

  const drawBox = (b, strokeColor, dashed = true) => {
    if (!b || b.length !== 4) return;
    const x1 = b[0] * w;
    const y1 = b[1] * h;
    const x2 = b[2] * w;
    const y2 = b[3] * h;
    ctx.save();
    ctx.lineWidth = Math.max(2, Math.round(w / 240));
    ctx.strokeStyle = strokeColor;
    if (dashed) {
      ctx.setLineDash([Math.max(6, w / 90), Math.max(4, w / 130)]);
    }
    ctx.strokeRect(Math.min(x1, x2), Math.min(y1, y2), Math.abs(x2 - x1), Math.abs(y2 - y1));
    ctx.restore();
  };

  if (box) drawBox(box, "rgb(245, 196, 20)", true);
  if (draftBox) drawBox(draftBox, "rgb(255, 255, 255)", true);

  for (const p of points || []) {
    const px = p.x * w;
    const py = p.y * h;
    const rad = Math.max(6, Math.round(w / 72));
    ctx.save();
    ctx.beginPath();
    ctx.arc(px, py, rad, 0, Math.PI * 2);
    ctx.fillStyle = p.label === 0 ? "rgb(198, 46, 46)" : "rgb(255, 255, 255)";
    ctx.fill();
    ctx.lineWidth = Math.max(2, Math.round(w / 220));
    ctx.strokeStyle = p.label === 0 ? "rgb(255, 255, 255)" : "rgb(63, 46, 232)";
    ctx.stroke();

    // Inner + or - glyph for colorblind clarity
    const arm = Math.max(3, rad * 0.48);
    ctx.beginPath();
    ctx.lineWidth = Math.max(1.8, rad * 0.24);
    ctx.strokeStyle = p.label === 0 ? "rgb(255, 255, 255)" : "rgb(63, 46, 232)";
    ctx.moveTo(px - arm, py);
    ctx.lineTo(px + arm, py);
    if (p.label !== 0) {
      ctx.moveTo(px, py - arm);
      ctx.lineTo(px, py + arm);
    }
    ctx.stroke();
    ctx.restore();
  }

  if (cursorPoint) {
    const cx = cursorPoint.x * w;
    const cy = cursorPoint.y * h;
    const arm = Math.max(10, Math.round(w / 42));
    ctx.save();
    ctx.strokeStyle = "rgb(255, 255, 255)";
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.moveTo(cx - arm, cy);
    ctx.lineTo(cx + arm, cy);
    ctx.moveTo(cx, cy - arm);
    ctx.lineTo(cx, cy + arm);
    ctx.stroke();
    ctx.strokeStyle = "rgb(63, 46, 232)";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(cx - arm, cy);
    ctx.lineTo(cx + arm, cy);
    ctx.moveTo(cx, cy - arm);
    ctx.lineTo(cx, cy + arm);
    ctx.stroke();
    ctx.restore();
  }

  return { width: w, height: h };
}

/**
 * Build a production export composition on `canvas`:
 * - "cutout": Transparent PNG cutout (alpha=0 outside mask)
 * - "blur": Selective background Gaussian blur with sharp masked subject
 * - "spotlight": Desaturated dimmed background with crisp full-color subject
 * - "binary": High-contrast white foreground on black background alpha matte
 */
export function renderCompositionCanvas(
  canvas,
  img,
  maskPlane,
  maskW,
  maskH,
  {
    mode = "cutout",
    blurPx = 12,
    tightCrop = false,
    bboxPx = null,
    maxEdge = 1280,
  } = {},
) {
  if (!canvas || !img || !maskPlane || maskW <= 0 || maskH <= 0) return null;

  // Build full-resolution source canvas at maskW x maskH
  const srcCanvas = document.createElement("canvas");
  srcCanvas.width = maskW;
  srcCanvas.height = maskH;
  const sctx = srcCanvas.getContext("2d", { willReadFrequently: true });
  sctx.fillStyle = "rgb(255, 255, 255)";
  sctx.fillRect(0, 0, maskW, maskH);
  sctx.drawImage(img, 0, 0, maskW, maskH);

  // Build cutout subject canvas (alpha=0 outside mask)
  const fgCanvas = document.createElement("canvas");
  fgCanvas.width = maskW;
  fgCanvas.height = maskH;
  const fctx = fgCanvas.getContext("2d", { willReadFrequently: true });
  const srcData = sctx.getImageData(0, 0, maskW, maskH);
  const fgData = new ImageData(new Uint8ClampedArray(srcData.data), maskW, maskH);
  const fd = fgData.data;
  const stride = maskW * maskH;
  for (let i = 0; i < stride; i++) {
    if (!maskPlane[i]) fd[i * 4 + 3] = 0;
  }
  fctx.putImageData(fgData, 0, 0);

  // Build full composite before optional tight crop
  const comp = document.createElement("canvas");
  comp.width = maskW;
  comp.height = maskH;
  const cctx = comp.getContext("2d");

  if (mode === "cutout") {
    cctx.clearRect(0, 0, maskW, maskH);
    cctx.drawImage(fgCanvas, 0, 0);
  } else if (mode === "blur") {
    const px = Math.max(2, Math.min(32, Number(blurPx) || 12));
    cctx.save();
    cctx.filter = `blur(${px}px)`;
    // Slight overscan prevents edge bleed on blur borders
    cctx.drawImage(srcCanvas, -px, -px, maskW + px * 2, maskH + px * 2);
    cctx.restore();
    cctx.drawImage(fgCanvas, 0, 0);
  } else if (mode === "spotlight") {
    cctx.save();
    cctx.filter = "grayscale(90%) brightness(42%)";
    cctx.drawImage(srcCanvas, 0, 0);
    cctx.restore();
    cctx.drawImage(fgCanvas, 0, 0);
  } else if (mode === "binary") {
    const binData = cctx.createImageData(maskW, maskH);
    const bd = binData.data;
    for (let i = 0; i < stride; i++) {
      const v = maskPlane[i] ? 255 : 0;
      const j = i * 4;
      bd[j] = v;
      bd[j + 1] = v;
      bd[j + 2] = v;
      bd[j + 3] = 255;
    }
    cctx.putImageData(binData, 0, 0);
  } else {
    cctx.drawImage(srcCanvas, 0, 0);
  }

  let sx = 0;
  let sy = 0;
  let sw = maskW;
  let sh = maskH;
  if (tightCrop && bboxPx && bboxPx.w > 0 && bboxPx.h > 0) {
    const pad = Math.round(Math.max(maskW, maskH) * 0.02);
    sx = Math.max(0, bboxPx.x1 - pad);
    sy = Math.max(0, bboxPx.y1 - pad);
    sw = Math.min(maskW - sx, bboxPx.w + pad * 2);
    sh = Math.min(maskH - sy, bboxPx.h + pad * 2);
  }

  const bounded = computeBoundedDimensions(sw, sh, maxEdge);
  canvas.width = bounded.width;
  canvas.height = bounded.height;
  const outCtx = canvas.getContext("2d");
  outCtx.clearRect(0, 0, bounded.width, bounded.height);
  outCtx.drawImage(comp, sx, sy, sw, sh, 0, 0, bounded.width, bounded.height);
  return { width: bounded.width, height: bounded.height, mode };
}

/**
 * Render multi-instance RF-DETR + EdgeTAM colored segmentation masks and optional boxes/labels.
 */
export function drawInstancesCanvas(
  canvas,
  img,
  instances = [],
  {
    showBoxes = true,
    showLabels = true,
    selectedIndex = -1,
    maxWidth = 960,
    maxHeight = 720,
  } = {},
) {
  if (!canvas || !img) return null;
  const natW = img.naturalWidth || img.width || 0;
  const natH = img.naturalHeight || img.height || 0;
  const check = validateImageDimensions(natW, natH);
  if (!check.ok) return null;

  const scale = Math.min(1, maxWidth / check.width, maxHeight / check.height);
  const w = Math.max(1, Math.round(check.width * scale));
  const h = Math.max(1, Math.round(check.height * scale));
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }

  const ctx = canvas.getContext("2d");
  if (!ctx) return null;
  ctx.fillStyle = "rgb(255, 255, 255)";
  ctx.fillRect(0, 0, w, h);
  ctx.drawImage(img, 0, 0, w, h);

  // Draw mask overlays first
  for (let i = 0; i < instances.length; i++) {
    const inst = instances[i];
    if (!inst?.overlay) continue;
    const isDimmed = selectedIndex >= 0 && selectedIndex !== i;
    ctx.save();
    ctx.globalAlpha = isDimmed ? 0.25 : 0.92;
    ctx.drawImage(inst.overlay, 0, 0, w, h);
    ctx.restore();
  }

  // Draw boxes + badges on top
  for (let i = 0; i < instances.length; i++) {
    const inst = instances[i];
    const [r, g, b] = inst.colorRgb || INSTANCE_PALETTE[i % INSTANCE_PALETTE.length];
    const norm = inst.normBox;
    if (!norm) continue;
    const x1 = norm[0] * w;
    const y1 = norm[1] * h;
    const bw = (norm[2] - norm[0]) * w;
    const bh = (norm[3] - norm[1]) * h;
    const isSelected = selectedIndex === i;

    if (showBoxes) {
      ctx.save();
      ctx.strokeStyle = `rgb(${r}, ${g}, ${b})`;
      ctx.lineWidth = isSelected ? 3.5 : 2;
      if (!isSelected) ctx.setLineDash([6, 4]);
      ctx.strokeRect(x1, y1, bw, bh);
      ctx.restore();
    }

    if (showLabels) {
      const tag = `#${i + 1} ${inst.label} ${Math.round((inst.detScore || 0) * 100)}%`;
      ctx.save();
      const fontPx = Math.max(12, Math.round(w / 52));
      ctx.font = `600 ${fontPx}px ui-monospace, SFMono-Regular, Menlo, monospace`;
      const tw = ctx.measureText(tag).width;
      const padX = 6;
      const padY = 4;
      const boxH = fontPx + padY * 2;
      const lx = Math.max(2, Math.min(w - tw - padX * 2 - 2, x1));
      const ly = Math.max(2, y1 - boxH - 2);
      ctx.fillStyle = `rgb(${r}, ${g}, ${b})`;
      ctx.fillRect(lx, ly, tw + padX * 2, boxH);
      ctx.fillStyle = "rgb(255, 255, 255)";
      ctx.textBaseline = "middle";
      ctx.fillText(tag, lx + padX, ly + boxH / 2);
      ctx.restore();
    }
  }

  return { width: w, height: h };
}

/**
 * Plot frame-to-frame predicted IoU and foreground coverage % across a tracked video sequence.
 */
export function drawTrackingChart(canvas, trackedFrames = [], activeFrameIndex = -1) {
  if (!canvas) return;
  const w = 640;
  const h = 210;
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = "rgba(128, 128, 148, 0.08)";
  ctx.fillRect(0, 0, w, h);

  const padL = 46;
  const padR = 18;
  const padT = 22;
  const padB = 34;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;

  // Gridlines 0%, 50%, 100%
  ctx.strokeStyle = "rgba(128, 128, 148, 0.28)";
  ctx.lineWidth = 1;
  ctx.font = "11px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.fillStyle = "rgba(110, 112, 130, 0.95)";
  for (const frac of [0, 0.5, 1]) {
    const y = padT + plotH * (1 - frac);
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(w - padR, y);
    ctx.stroke();
    ctx.fillText(`${Math.round(frac * 100)}%`, 6, y + 4);
  }

  if (!trackedFrames.length) {
    ctx.fillText("Run multi-frame tracking to plot live IoU & mask coverage.", padL + 12, padT + plotH / 2);
    return;
  }

  const n = trackedFrames.length;
  const xAt = (i) => (n === 1 ? padL + plotW / 2 : padL + (plotW * i) / (n - 1));

  // Plot Predicted IoU (indigo)
  ctx.strokeStyle = "rgb(75, 58, 255)";
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  trackedFrames.forEach((f, i) => {
    const x = xAt(i);
    const y = padT + plotH * (1 - Math.max(0, Math.min(1, f.iou || 0)));
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();

  // Plot Foreground Coverage % (teal)
  ctx.strokeStyle = "rgb(16, 152, 118)";
  ctx.lineWidth = 2;
  ctx.setLineDash([5, 4]);
  ctx.beginPath();
  trackedFrames.forEach((f, i) => {
    const x = xAt(i);
    const y = padT + plotH * (1 - Math.max(0, Math.min(1, (f.coveragePct || 0) / 100)));
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();
  ctx.setLineDash([]);

  // Points + x labels
  trackedFrames.forEach((f, i) => {
    const x = xAt(i);
    const yIou = padT + plotH * (1 - Math.max(0, Math.min(1, f.iou || 0)));
    const yCov = padT + plotH * (1 - Math.max(0, Math.min(1, (f.coveragePct || 0) / 100)));

    if (i === activeFrameIndex) {
      ctx.strokeStyle = "rgba(75, 58, 255, 0.35)";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(x, padT);
      ctx.lineTo(x, padT + plotH);
      ctx.stroke();
    }

    ctx.fillStyle = "rgb(75, 58, 255)";
    ctx.beginPath();
    ctx.arc(x, yIou, i === activeFrameIndex ? 5.5 : 4, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = "rgb(16, 152, 118)";
    ctx.beginPath();
    ctx.arc(x, yCov, i === activeFrameIndex ? 5 : 3.5, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = "rgba(110, 112, 130, 0.95)";
    ctx.fillText(`F${i + 1}`, x - 7, h - 12);
  });

  // Legend
  ctx.fillStyle = "rgb(75, 58, 255)";
  ctx.fillRect(padL, 6, 12, 4);
  ctx.fillStyle = "rgba(110, 112, 130, 0.95)";
  ctx.fillText("Predicted IoU", padL + 16, 12);

  ctx.fillStyle = "rgb(16, 152, 118)";
  ctx.fillRect(padL + 122, 6, 12, 4);
  ctx.fillStyle = "rgba(110, 112, 130, 0.95)";
  ctx.fillText("Mask Coverage %", padL + 138, 12);
}

// ── Snapshot-Safe PNG Export, Blob Lifecycle & Main-Thread Yield ─────────────

const pendingDownloadUrls = new Map();

export function canvasToPngBlob(canvas) {
  return new Promise((resolve, reject) => {
    if (!canvas || typeof canvas.toBlob !== "function") {
      reject(new Error("Canvas PNG export is unavailable in this browser."));
      return;
    }
    canvas.toBlob((blob) => {
      if (blob) resolve(blob);
      else reject(new Error("Canvas PNG encoding returned an empty blob."));
    }, "image/png");
  });
}

export function triggerBlobDownload(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.rel = "noopener";
  document.body.append(a);
  a.click();
  a.remove();
  const timer = setTimeout(() => {
    pendingDownloadUrls.delete(url);
    try {
      URL.revokeObjectURL(url);
    } catch { /* ignore */ }
  }, 4000);
  pendingDownloadUrls.set(url, timer);
}

export function revokePendingDownloads() {
  for (const [url, timer] of pendingDownloadUrls.entries()) {
    clearTimeout(timer);
    try {
      URL.revokeObjectURL(url);
    } catch { /* ignore */ }
  }
  pendingDownloadUrls.clear();
}

/**
 * Cooperative main-thread yield following modern-web-guidance (break-up-long-tasks):
 * uses scheduler.yield() where supported, falling back cleanly to setTimeout(0).
 */
export async function yieldToMain() {
  if (typeof globalThis.scheduler === "object" && typeof globalThis.scheduler?.yield === "function") {
    await globalThis.scheduler.yield();
    return;
  }
  await new Promise((resolve) => setTimeout(resolve, 0));
}
