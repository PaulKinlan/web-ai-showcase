// Front-end controller, ORMBG Stage Client, image preparation, and pure Canvas 2D
// interactive 3D orbitable point-cloud & camera-frustum renderer for Depth Anything V3 Small.
//
// Invariants:
// - Strictly FIFO outbound queues, coalesced load(), worker-identity guards, error/messageerror
//   + load-phase error teardown for Retry, and immediate-reject dispose(isDisposed = true).
// - OrmbgStageClient reuses ../ormbg-background-removal/worker.js (onnx-community/ormbg-ONNX).
// - Alpha white-flattening + 0x0 image dimension guard on every decode/upload.
// - Zero external 3D libraries, pure DOM builders only (no innerHTML), zero raw hex literals.

import {
  buildCameraFrustumSegments,
  clampNumber,
  DEFAULT_RES,
  getColormapLut,
  validateImageDimensions,
} from "./da3-core.mjs";

const DA3_WORKER_URL = new URL("./worker.js", import.meta.url);
const ORMBG_WORKER_URL = new URL("../ormbg-background-removal/worker.js", import.meta.url);

function makeDisposedError(reason) {
  const err = new Error(reason);
  err.isDisposed = true;
  return err;
}

export function closeBitmapSafe(bmp) {
  if (bmp && typeof bmp.close === "function") {
    try {
      bmp.close();
    } catch { /* ignore */ }
  }
}

/**
 * Lifecycle-safe client for Depth Anything V3 Small worker.js (onnxruntime-web@1.21.0 CPU WASM).
 */
export class Da3Engine {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = "wasm";
    this.dtype = "fp32";
    this.meta = null;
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
      ? this._workerFactory(DA3_WORKER_URL)
      : new Worker(DA3_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "Depth Anything V3 worker failed to start or crashed"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("Depth Anything V3 worker message deserialization failed"));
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
        this.worker.postMessage(job.payload, job.transfer || []);
        return;
      } catch (err) {
        this._pending.delete(job.id);
        if (this._inFlight === job.id) this._inFlight = null;
        job.reject(err instanceof Error ? err : new Error(String(err)));
      }
    }
  }

  _onMessage(msg) {
    if (!msg || typeof msg !== "object") return;
    if (msg.type === "progress") {
      this.onProgress?.(msg.p);
    } else if (msg.type === "ready") {
      this.ready = true;
      this._loading = false;
      this.device = msg.device || "wasm";
      this.dtype = msg.dtype || "fp32";
      this.meta = {
        inputNames: msg.inputNames || ["pixel_values"],
        outputNames: msg.outputNames || ["predicted_depth", "confidence", "intrinsics", "extrinsics"],
      };
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      for (const w of waiters) w.resolve(this);
      this._pumpQueue();
    } else if (msg.type === "result") {
      if (msg.id != null) {
        const job = this._pending.get(msg.id);
        if (!job) return; // Ignore stale response IDs.
        this._pending.delete(msg.id);
        if (this._inFlight === msg.id) this._inFlight = null;
        job.resolve(msg);
        this._pumpQueue();
      }
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "Depth Anything V3 worker error");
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

  /** Coalesced load(): concurrent callers share one { type: "load" } message. */
  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) return Promise.resolve(this);
    const worker = this._ensureWorker();
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (this._loadWaiters.length === 1 && !this._loading) {
        this._loading = true;
        worker.postMessage({ type: "load" });
      }
    });
  }

  /**
   * Run 1-view or multi-view Depth Anything V3 Small inference (FIFO-serialized).
   * Copies each view's RGBA buffer before transfer so callers retain their pixels.
   */
  inferViews(views, { width = DEFAULT_RES, height = DEFAULT_RES, palette = "turbo" } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Depth Anything V3 Small is not initialised yet."));
    }
    if (!Array.isArray(views) || views.length === 0) {
      return Promise.reject(new Error("At least one view is required for inference."));
    }
    const id = ++this._id;
    const transfer = [];
    const clonedViews = views.map((v) => {
      const copy = new Uint8ClampedArray(v.rgba);
      transfer.push(copy.buffer);
      return { rgba: copy, width: v.width || width, height: v.height || height };
    });
    const payload = { type: "infer", id, views: clonedViews, width, height, palette };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, transfer, resolve, reject });
      this._pumpQueue();
    });
  }

  /** Terminate the worker and immediately reject every queued/in-flight promise cleanly. */
  dispose(reason = "Depth Anything V3 Small released from memory") {
    this._teardownWorker(makeDisposedError(reason), { sendDispose: true });
  }
}

/**
 * Lifecycle-safe Stage 1 client reusing models/ormbg-background-removal/worker.js
 * ("onnx-community/ormbg-ONNX", Apache-2.0, 44.3 MB WASM q8) with zero weight duplication.
 */
export class OrmbgStageClient {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = "wasm";
    this.dtype = "q8";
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
    if (!msg || typeof msg !== "object") return;
    if (msg.type === "progress") {
      this.onProgress?.(msg.p);
    } else if (msg.type === "ready") {
      this.ready = true;
      this._loading = false;
      this.device = msg.device || "wasm";
      this.dtype = msg.dtype || "q8";
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      for (const w of waiters) w.resolve(this);
      this._pumpQueue();
    } else if (msg.type === "result") {
      if (msg.id != null) {
        const job = this._pending.get(msg.id);
        if (!job) {
          closeBitmapSafe(msg.cutout);
          return;
        }
        this._pending.delete(msg.id);
        if (this._inFlight === msg.id) this._inFlight = null;
        job.resolve(msg);
        this._pumpQueue();
      }
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "ORMBG worker error");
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
    if (this.ready && this.worker) return Promise.resolve(this);
    const worker = this._ensureWorker();
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (this._loadWaiters.length === 1 && !this._loading) {
        this._loading = true;
        worker.postMessage({ type: "load" });
      }
    });
  }

  segment(image) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("ORMBG background removal model is not initialised yet."));
    }
    const id = ++this._id;
    const payload = { type: "segment", id, image };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, resolve, reject });
      this._pumpQueue();
    });
  }

  dispose(reason = "ORMBG engine released from memory") {
    this._teardownWorker(makeDisposedError(reason), { sendDispose: true });
  }
}

// ── Image Loading, White-Flatten & Exact Pixel Coordinate Mapping ────────────────

export function loadImageFromUrl(url) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.decoding = "async";
    img.onload = () => {
      try {
        validateImageDimensions(img.naturalWidth, img.naturalHeight);
        resolve(img);
      } catch (err) {
        reject(err);
      }
    };
    img.onerror = () => reject(new Error(`Failed to decode image from ${url}`));
    img.src = url;
  });
}

export async function loadImageFromFile(file) {
  if (!file) throw new Error("No image file selected.");
  const objUrl = URL.createObjectURL(file);
  try {
    const img = await loadImageFromUrl(objUrl);
    return img;
  } finally {
    URL.revokeObjectURL(objUrl);
  }
}

/**
 * Draw an image (or optional normalized cropRect {sx, sy, sw, sh}) onto an opaque white
 * canvas of exact targetW x targetH (flattening transparent PNG alpha) and return its RGBA pixels.
 */
export function prepareViewRgba(source, targetW, targetH, cropRect = null) {
  const srcW = source.naturalWidth || source.videoWidth || source.width || 0;
  const srcH = source.naturalHeight || source.videoHeight || source.height || 0;
  validateImageDimensions(srcW, srcH);
  const { width: w, height: h } = validateImageDimensions(targetW, targetH);

  const sx = cropRect ? clampNumber(cropRect.sx, 0, 0.99) * srcW : 0;
  const sy = cropRect ? clampNumber(cropRect.sy, 0, 0.99) * srcH : 0;
  const sw = cropRect ? Math.max(1, clampNumber(cropRect.sw, 0.01, 1) * srcW) : srcW;
  const sh = cropRect ? Math.max(1, clampNumber(cropRect.sh, 0.01, 1) * srcH) : srcH;

  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  // Flatten transparent PNGs onto opaque white before model ingestion.
  ctx.fillStyle = "rgb(255 255 255)";
  ctx.fillRect(0, 0, w, h);
  ctx.drawImage(source, sx, sy, sw, sh, 0, 0, w, h);
  const rgba = ctx.getImageData(0, 0, w, h).data;
  return { rgba: new Uint8ClampedArray(rgba), width: w, height: h, srcWidth: srcW, srcHeight: srcH };
}

/** Flatten any image onto opaque white and encode as a JPEG data URL for ORMBG ingestion. */
export function renderFlattenedDataUrl(source, maxDim = 1024) {
  const srcW = source.naturalWidth || source.videoWidth || source.width || 0;
  const srcH = source.naturalHeight || source.videoHeight || source.height || 0;
  validateImageDimensions(srcW, srcH);
  const scale = Math.min(1, maxDim / Math.max(srcW, srcH));
  const w = Math.max(1, Math.round(srcW * scale));
  const h = Math.max(1, Math.round(srcH * scale));
  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = "rgb(255 255 255)";
  ctx.fillRect(0, 0, w, h);
  ctx.drawImage(source, 0, 0, w, h);
  return { dataUrl: canvas.toDataURL("image/jpeg", 0.94), width: w, height: h };
}

/** Render an exact width x height RGBA buffer onto a canvas with optional crosshair marker. */
export function renderRgbaToCanvas(canvas, rgba, width, height, marker = null) {
  if (!canvas || !rgba) return;
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
  const ctx = canvas.getContext("2d");
  const imgData = new ImageData(new Uint8ClampedArray(rgba), width, height);
  ctx.putImageData(imgData, 0, 0);

  if (marker && Number.isFinite(marker.x) && Number.isFinite(marker.y)) {
    const px = clampNumber(marker.x, 0, width - 1) + 0.5;
    const py = clampNumber(marker.y, 0, height - 1) + 0.5;
    const arm = Math.max(8, Math.round(Math.min(width, height) * 0.045));
    ctx.save();
    ctx.lineWidth = 3;
    ctx.strokeStyle = "rgb(0 0 0 / 0.8)";
    ctx.beginPath();
    ctx.moveTo(px - arm, py);
    ctx.lineTo(px + arm, py);
    ctx.moveTo(px, py - arm);
    ctx.lineTo(px, py + arm);
    ctx.stroke();

    ctx.lineWidth = 1.5;
    ctx.strokeStyle = "rgb(255 255 255)";
    ctx.beginPath();
    ctx.moveTo(px - arm, py);
    ctx.lineTo(px + arm, py);
    ctx.moveTo(px, py - arm);
    ctx.lineTo(px, py + arm);
    ctx.stroke();

    ctx.beginPath();
    ctx.arc(px, py, 4.5, 0, Math.PI * 2);
    ctx.stroke();
    ctx.restore();
  }
}

/**
 * Map a pointer/click event to exact canvas buffer coordinates [0..width-1, 0..height-1].
 * Assumes canvas is styled with native aspect ratio (no object-fit: contain letterboxing).
 */
export function mapPointerToCanvasPixel(event, canvas) {
  const rect = canvas.getBoundingClientRect();
  const contentW = canvas.clientWidth || rect.width;
  const contentH = canvas.clientHeight || rect.height;
  if (contentW <= 0 || contentH <= 0) return { x: 0, y: 0 };
  const borderL = canvas.clientLeft || 0;
  const borderT = canvas.clientTop || 0;
  const relX = clampNumber((event.clientX - rect.left - borderL) / contentW, 0, 1);
  const relY = clampNumber((event.clientY - rect.top - borderT) / contentH, 0, 1);
  return {
    x: Math.min(canvas.width - 1, Math.floor(relX * canvas.width)),
    y: Math.min(canvas.height - 1, Math.floor(relY * canvas.height)),
  };
}

// ── Theme-Aware Canvas 2D Helpers (Design System Tokens Only — ZERO raw hex) ──

function readThemeColors() {
  const cs = getComputedStyle(document.documentElement);
  const get = (prop, fallback) => cs.getPropertyValue(prop).trim() || fallback;
  return {
    bg: get("--bg-secondary", "rgb(242 239 232)"),
    raised: get("--bg-raised", "rgb(255 255 255)"),
    color: get("--color", "rgb(25 24 22)"),
    muted: get("--muted", "rgb(87 83 78)"),
    border: get("--border", "rgb(226 221 211)"),
    accent: get("--accent", "rgb(63 53 232)"),
    good: get("--good", "rgb(21 108 50)"),
    warn: get("--warn", "rgb(138 90 0)"),
    bad: get("--bad", "rgb(180 35 24)"),
    fontMono: get("--font-mono", "ui-monospace, monospace"),
    fontBody: get("--font-body", "system-ui, sans-serif"),
  };
}

/** Draw a crisp HiDPI Camera Intrinsics Field-of-View cone diagram. */
export function drawFovGaugeCanvas(canvas, intrinsicsInfo) {
  if (!canvas) return;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const cssW = Math.max(220, canvas.clientWidth || 300);
  const cssH = Math.max(150, canvas.clientHeight || 175);
  if (canvas.width !== Math.round(cssW * dpr) || canvas.height !== Math.round(cssH * dpr)) {
    canvas.width = Math.round(cssW * dpr);
    canvas.height = Math.round(cssH * dpr);
  }
  const ctx = canvas.getContext("2d");
  const t = readThemeColors();

  ctx.save();
  ctx.scale(dpr, dpr);
  ctx.fillStyle = t.bg;
  ctx.fillRect(0, 0, cssW, cssH);

  const originX = cssW * 0.5;
  const originY = cssH - 28;
  const radius = Math.min(cssW * 0.42, cssH - 52);

  // Subtle reference semicircle
  ctx.strokeStyle = t.border;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.arc(originX, originY, radius, Math.PI, 0, false);
  ctx.stroke();

  if (!intrinsicsInfo) {
    ctx.fillStyle = t.muted;
    ctx.font = `12px ${t.fontMono}`;
    ctx.textAlign = "center";
    ctx.fillText("Run inference to inspect camera FoV", originX, cssH * 0.52);
    ctx.restore();
    return;
  }

  const hfovRad = clampNumber(intrinsicsInfo.hfovDeg, 5, 150) * (Math.PI / 180);
  const vfovRad = clampNumber(intrinsicsInfo.vfovDeg, 5, 150) * (Math.PI / 180);
  const mid = -Math.PI * 0.5;

  // Horizontal FoV wedge
  ctx.save();
  ctx.globalAlpha = 0.2;
  ctx.fillStyle = t.accent;
  ctx.beginPath();
  ctx.moveTo(originX, originY);
  ctx.arc(originX, originY, radius, mid - hfovRad * 0.5, mid + hfovRad * 0.5, false);
  ctx.closePath();
  ctx.fill();
  ctx.restore();

  ctx.strokeStyle = t.accent;
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(originX, originY);
  ctx.lineTo(originX + Math.cos(mid - hfovRad * 0.5) * radius, originY + Math.sin(mid - hfovRad * 0.5) * radius);
  ctx.moveTo(originX, originY);
  ctx.lineTo(originX + Math.cos(mid + hfovRad * 0.5) * radius, originY + Math.sin(mid + hfovRad * 0.5) * radius);
  ctx.stroke();

  ctx.beginPath();
  ctx.arc(originX, originY, radius, mid - hfovRad * 0.5, mid + hfovRad * 0.5, false);
  ctx.stroke();

  // Vertical FoV inner arc
  ctx.strokeStyle = t.good;
  ctx.lineWidth = 1.75;
  ctx.setLineDash([4, 3]);
  ctx.beginPath();
  ctx.arc(originX, originY, radius * 0.68, mid - vfovRad * 0.5, mid + vfovRad * 0.5, false);
  ctx.stroke();
  ctx.setLineDash([]);

  // Camera pinhole dot
  ctx.fillStyle = t.color;
  ctx.beginPath();
  ctx.arc(originX, originY, 4, 0, Math.PI * 2);
  ctx.fill();

  // Labels
  ctx.font = `600 11.5px ${t.fontMono}`;
  ctx.textAlign = "center";
  ctx.fillStyle = t.accent;
  ctx.fillText(`H-FoV ${intrinsicsInfo.hfovDeg.toFixed(1)}°`, originX, 18);
  ctx.fillStyle = t.good;
  ctx.fillText(`V-FoV ${intrinsicsInfo.vfovDeg.toFixed(1)}°`, originX, 34);

  ctx.font = `11px ${t.fontMono}`;
  ctx.fillStyle = t.muted;
  ctx.fillText(
    `~${intrinsicsInfo.focal35mmEq.toFixed(0)}mm eq · fx ${intrinsicsInfo.fx.toFixed(1)} · fy ${intrinsicsInfo.fy.toFixed(1)}`,
    originX,
    cssH - 8,
  );
  ctx.restore();
}

/**
 * Pure Canvas 2D Interactive 3D Orbitable Point-Cloud & Camera-Frustum Renderer.
 * Zero external 3D libraries; supports pointer drag orbit, mouse wheel zoom,
 * keyboard arrow rotation + zoom + reset, multiple camera frustums, and 4 color modes.
 */
export class PointCloudViewport {
  constructor(canvas, { onCameraChange = null } = {}) {
    this.canvas = canvas;
    this.onCameraChange = onCameraChange;
    this.cloud = null;
    this.frustums = [];
    this.colorMode = "rgb"; // "rgb" | "depth" | "confidence" | "view"
    this.pointSize = 2.4;
    this.showFrustums = true;
    this.showGrid = true;
    this.viewFilter = "all"; // "all" | "0" | "1"

    // Orbit camera state (radians + distance multiplier relative to cloud radius)
    this.yaw = 0.28;
    this.pitch = -0.16;
    this.zoom = 2.35;
    this._dragging = false;
    this._lastX = 0;
    this._lastY = 0;
    this._pointerId = null;
    this._sortIdx = new Int32Array(0);
    this._projX = new Float32Array(0);
    this._projY = new Float32Array(0);
    this._projZ = new Float32Array(0);
    this._raf = 0;
    this._skipped = false;

    this._bindEvents();
  }

  _bindEvents() {
    const c = this.canvas;
    if (!c) return;

    c.addEventListener("pointerdown", (e) => {
      if (e.button !== 0 && e.pointerType === "mouse") return;
      this._dragging = true;
      this._pointerId = e.pointerId;
      this._lastX = e.clientX;
      this._lastY = e.clientY;
      try {
        c.setPointerCapture(e.pointerId);
      } catch { /* ignore */ }
      c.focus?.();
    });

    c.addEventListener("pointermove", (e) => {
      if (!this._dragging) return;
      const dx = e.clientX - this._lastX;
      const dy = e.clientY - this._lastY;
      this._lastX = e.clientX;
      this._lastY = e.clientY;
      this.yaw += dx * 0.0085;
      this.pitch = clampNumber(this.pitch + dy * 0.0085, -1.35, 1.35);
      this.requestRender();
      this.onCameraChange?.(this.getCameraState());
    });

    const stopDrag = (e) => {
      if (!this._dragging) return;
      this._dragging = false;
      if (this._pointerId != null) {
        try {
          c.releasePointerCapture(this._pointerId);
        } catch { /* ignore */ }
        this._pointerId = null;
      }
      if (e) this.onCameraChange?.(this.getCameraState());
    };
    c.addEventListener("pointerup", stopDrag);
    c.addEventListener("pointercancel", stopDrag);

    c.addEventListener(
      "wheel",
      (e) => {
        e.preventDefault();
        const factor = e.deltaY > 0 ? 1.1 : 0.91;
        this.zoom = clampNumber(this.zoom * factor, 0.75, 7.0);
        this.requestRender();
        this.onCameraChange?.(this.getCameraState());
      },
      { passive: false },
    );

    c.addEventListener("keydown", (e) => {
      let handled = true;
      if (e.key === "ArrowLeft") this.yaw -= 0.14;
      else if (e.key === "ArrowRight") this.yaw += 0.14;
      else if (e.key === "ArrowUp") this.pitch = clampNumber(this.pitch - 0.12, -1.35, 1.35);
      else if (e.key === "ArrowDown") this.pitch = clampNumber(this.pitch + 0.12, -1.35, 1.35);
      else if (e.key === "+" || e.key === "=") this.zoom = clampNumber(this.zoom * 0.88, 0.75, 7.0);
      else if (e.key === "-" || e.key === "_") this.zoom = clampNumber(this.zoom * 1.12, 0.75, 7.0);
      else if (e.key === "r" || e.key === "R" || e.key === "0") this.resetCamera();
      else handled = false;
      if (handled) {
        e.preventDefault();
        this.requestRender();
        this.onCameraChange?.(this.getCameraState());
      }
    });

    c.addEventListener("contentvisibilityautostatechange", (e) => {
      this._skipped = Boolean(e.skipped);
      if (!this._skipped) this.requestRender();
    });
  }

  getCameraState() {
    return {
      yawDeg: Math.round((this.yaw * 180) / Math.PI),
      pitchDeg: Math.round((this.pitch * 180) / Math.PI),
      zoom: Number(this.zoom.toFixed(2)),
    };
  }

  resetCamera({ yaw = 0.28, pitch = -0.16, zoom = 2.35 } = {}) {
    this.yaw = yaw;
    this.pitch = pitch;
    this.zoom = zoom;
    this.requestRender();
    this.onCameraChange?.(this.getCameraState());
  }

  nudgeOrbit(dYaw, dPitch, zoomFactor = 1) {
    this.yaw += dYaw;
    this.pitch = clampNumber(this.pitch + dPitch, -1.35, 1.35);
    this.zoom = clampNumber(this.zoom * zoomFactor, 0.75, 7.0);
    this.requestRender();
    this.onCameraChange?.(this.getCameraState());
  }

  setScene({ cloud, frustums = [] }) {
    this.cloud = cloud || null;
    this.frustums = frustums || [];
    this.requestRender();
  }

  setOptions({ colorMode, pointSize, showFrustums, showGrid, viewFilter } = {}) {
    if (colorMode !== undefined) this.colorMode = colorMode;
    if (pointSize !== undefined) this.pointSize = clampNumber(Number(pointSize), 1, 8);
    if (showFrustums !== undefined) this.showFrustums = Boolean(showFrustums);
    if (showGrid !== undefined) this.showGrid = Boolean(showGrid);
    if (viewFilter !== undefined) this.viewFilter = viewFilter;
    this.requestRender();
  }

  requestRender() {
    if (this._skipped || this._raf) return;
    this._raf = requestAnimationFrame(() => {
      this._raf = 0;
      this.render();
    });
  }

  render() {
    const c = this.canvas;
    if (!c) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const cssW = Math.max(240, c.clientWidth || 560);
    const cssH = Math.max(220, c.clientHeight || 360);
    if (c.width !== Math.round(cssW * dpr) || c.height !== Math.round(cssH * dpr)) {
      c.width = Math.round(cssW * dpr);
      c.height = Math.round(cssH * dpr);
    }

    const ctx = c.getContext("2d");
    const theme = readThemeColors();
    ctx.save();
    ctx.scale(dpr, dpr);

    // Viewport background from design system surface token
    ctx.fillStyle = theme.bg;
    ctx.fillRect(0, 0, cssW, cssH);

    if (!this.cloud || this.cloud.count === 0) {
      ctx.fillStyle = theme.muted;
      ctx.font = `12.5px ${theme.fontMono}`;
      ctx.textAlign = "center";
      ctx.fillText("Run Depth Anything V3 Small to reconstruct a live 3D point cloud", cssW * 0.5, cssH * 0.5);
      ctx.restore();
      return;
    }

    const { positions, colors, depths, confidences, viewIndices, count, bounds } = this.cloud;
    const cx = bounds.center[0];
    const cy = bounds.center[1];
    const cz = bounds.center[2];
    const radius = Math.max(0.2, bounds.radius);
    const camDist = radius * this.zoom;
    const focalPx = Math.min(cssW, cssH) * 0.92;
    const halfW = cssW * 0.5;
    const halfH = cssH * 0.5;

    const cosY = Math.cos(this.yaw);
    const sinY = Math.sin(this.yaw);
    const cosP = Math.cos(this.pitch);
    const sinP = Math.sin(this.pitch);

    // Project a world-space point (OpenCV X-right, Y-down, Z-forward) into camera viewport.
    const projectPoint = (wx, wy, wz) => {
      // Shift to cloud center; flip Y so screen Y is upright
      const x0 = wx - cx;
      const y0 = wy - cy;
      const z0 = wz - cz;
      // Rotate around Y (yaw)
      const rx = cosY * x0 + sinY * z0;
      const rz1 = -sinY * x0 + cosY * z0;
      // Rotate around X (pitch)
      const ry = cosP * y0 - sinP * rz1;
      const rz = sinP * y0 + cosP * rz1 + camDist;
      if (rz <= 0.05) return null;
      const invZ = focalPx / rz;
      return [halfW + rx * invZ, halfH + ry * invZ, rz];
    };

    // Subtle 3D ground reference grid below the point cloud
    if (this.showGrid) {
      const gridY = bounds.max[1] + radius * 0.08;
      const gHalf = radius * 1.15;
      const steps = 6;
      ctx.strokeStyle = theme.border;
      ctx.lineWidth = 1;
      ctx.beginPath();
      for (let i = 0; i <= steps; i++) {
        const f = -gHalf + (2 * gHalf * i) / steps;
        const p1 = projectPoint(cx + f, gridY, cz - gHalf);
        const p2 = projectPoint(cx + f, gridY, cz + gHalf);
        if (p1 && p2) {
          ctx.moveTo(p1[0], p1[1]);
          ctx.lineTo(p2[0], p2[1]);
        }
        const p3 = projectPoint(cx - gHalf, gridY, cz + f);
        const p4 = projectPoint(cx + gHalf, gridY, cz + f);
        if (p3 && p4) {
          ctx.moveTo(p3[0], p3[1]);
          ctx.lineTo(p4[0], p4[1]);
        }
      }
      ctx.stroke();
    }

    // Ensure scratch buffers fit point count
    if (this._projX.length < count) {
      this._projX = new Float32Array(count);
      this._projY = new Float32Array(count);
      this._projZ = new Float32Array(count);
      this._sortIdx = new Int32Array(count);
    }

    let visibleCount = 0;
    let dMin = Infinity;
    let dMax = -Infinity;
    let cMin = Infinity;
    let cMax = -Infinity;

    const filterView = this.viewFilter === "0" ? 0 : this.viewFilter === "1" ? 1 : -1;

    for (let i = 0; i < count; i++) {
      if (filterView >= 0 && viewIndices && viewIndices[i] !== filterView) continue;
      const o = i * 3;
      const x0 = positions[o] - cx;
      const y0 = positions[o + 1] - cy;
      const z0 = positions[o + 2] - cz;
      const rx = cosY * x0 + sinY * z0;
      const rz1 = -sinY * x0 + cosY * z0;
      const ry = cosP * y0 - sinP * rz1;
      const rz = sinP * y0 + cosP * rz1 + camDist;
      if (rz <= 0.05) continue;
      const invZ = focalPx / rz;
      const sx = halfW + rx * invZ;
      const sy = halfH + ry * invZ;
      if (sx < -10 || sx > cssW + 10 || sy < -10 || sy > cssH + 10) continue;

      this._projX[i] = sx;
      this._projY[i] = sy;
      this._projZ[i] = rz;
      this._sortIdx[visibleCount++] = i;

      if (this.colorMode === "depth" && depths) {
        const d = depths[i];
        if (d < dMin) dMin = d;
        if (d > dMax) dMax = d;
      } else if (this.colorMode === "confidence" && confidences) {
        const cf = confidences[i];
        if (cf < cMin) cMin = cf;
        if (cf > cMax) cMax = cf;
      }
    }

    // Back-to-front painter's sort (farther points drawn first)
    const active = this._sortIdx.subarray(0, visibleCount);
    const pz = this._projZ;
    active.sort((a, b) => pz[b] - pz[a]);

    const turboLut = this.colorMode === "depth" ? getColormapLut("turbo") : null;
    const confLut = this.colorMode === "confidence" ? getColormapLut("confidence") : null;
    const dSpan = dMax - dMin > 1e-6 ? dMax - dMin : 1;
    const cSpan = cMax - cMin > 1e-6 ? cMax - cMin : 1;
    const baseSize = this.pointSize;

    for (let k = 0; k < visibleCount; k++) {
      const i = active[k];
      const sx = this._projX[i];
      const sy = this._projY[i];
      const rz = pz[i];
      const sz = clampNumber((baseSize * camDist) / Math.max(rz, 0.25), 1.2, 6.5);

      if (this.colorMode === "rgb") {
        const o = i * 3;
        ctx.fillStyle = `rgb(${colors[o]} ${colors[o + 1]} ${colors[o + 2]})`;
      } else if (this.colorMode === "depth" && turboLut && depths) {
        const t = 1 - clampNumber((depths[i] - dMin) / dSpan, 0, 1);
        const li = Math.round(t * 255) * 3;
        ctx.fillStyle = `rgb(${turboLut[li]} ${turboLut[li + 1]} ${turboLut[li + 2]})`;
      } else if (this.colorMode === "confidence" && confLut && confidences) {
        const t = clampNumber((confidences[i] - cMin) / cSpan, 0, 1);
        const li = Math.round(t * 255) * 3;
        ctx.fillStyle = `rgb(${confLut[li]} ${confLut[li + 1]} ${confLut[li + 2]})`;
      } else {
        const vIdx = viewIndices ? viewIndices[i] : 0;
        ctx.fillStyle = vIdx === 0 ? theme.accent : theme.good;
      }
      ctx.fillRect(sx - sz * 0.5, sy - sz * 0.5, sz, sz);
    }

    // Draw 3D camera frustum wireframe(s)
    if (this.showFrustums && this.frustums.length > 0) {
      const frustumColors = [theme.accent, theme.good, theme.warn];
      for (let fIdx = 0; fIdx < this.frustums.length; fIdx++) {
        const f = this.frustums[fIdx];
        const segs = f.edges
          ? f
          : buildCameraFrustumSegments(f.intrinsics, f.extrinsics, f.width, f.height, radius * 0.26);
        const stroke = frustumColors[fIdx % frustumColors.length];
        ctx.strokeStyle = stroke;
        ctx.lineWidth = 2;
        ctx.beginPath();
        for (const [a, b] of segs.edges) {
          const pa = projectPoint(a[0], a[1], a[2]);
          const pb = projectPoint(b[0], b[1], b[2]);
          if (pa && pb) {
            ctx.moveTo(pa[0], pa[1]);
            ctx.lineTo(pb[0], pb[1]);
          }
        }
        ctx.stroke();

        const pOrig = projectPoint(segs.origin[0], segs.origin[1], segs.origin[2]);
        if (pOrig) {
          ctx.fillStyle = stroke;
          ctx.beginPath();
          ctx.arc(pOrig[0], pOrig[1], 4.5, 0, Math.PI * 2);
          ctx.fill();
          ctx.font = `600 11px ${theme.fontMono}`;
          ctx.textAlign = "left";
          ctx.fillText(f.label || `Cam ${fIdx}`, pOrig[0] + 7, pOrig[1] + 4);
        }
      }
    }

    // Corner HUD readout
    const state = this.getCameraState();
    const hud = `${visibleCount.toLocaleString()} pts · yaw ${state.yawDeg}° · pitch ${state.pitchDeg}° · drag or arrows`;
    ctx.font = `11px ${theme.fontMono}`;
    const textW = ctx.measureText(hud).width;
    ctx.fillStyle = theme.raised;
    ctx.globalAlpha = 0.88;
    ctx.fillRect(8, 8, Math.min(cssW - 16, textW + 14), 22);
    ctx.globalAlpha = 1;
    ctx.strokeStyle = theme.border;
    ctx.lineWidth = 1;
    ctx.strokeRect(8, 8, Math.min(cssW - 16, textW + 14), 22);
    ctx.fillStyle = theme.color;
    ctx.textAlign = "left";
    ctx.fillText(hud, 15, 22.5, cssW - 28);

    ctx.restore();
  }

  destroy() {
    if (this._raf) {
      cancelAnimationFrame(this._raf);
      this._raf = 0;
    }
  }
}

// ── Tracked Blob Download Lifecycle & Safe DOM Utilities ───────────────────────

const pendingDownloadUrls = new Set();

export function triggerTrackedDownload(content, filename, mimeType = "text/plain;charset=utf-8") {
  const blob = content instanceof Blob ? content : new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  pendingDownloadUrls.add(url);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.style.display = "none";
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => {
    URL.revokeObjectURL(url);
    pendingDownloadUrls.delete(url);
  }, 4000);
}

export function revokePendingDownloads() {
  for (const url of pendingDownloadUrls) {
    URL.revokeObjectURL(url);
  }
  pendingDownloadUrls.clear();
}

/** Populate a 3x4 or 3x3 numeric matrix table using pure DOM nodes. */
export function renderMatrixTable(tbody, matrix, rowLabels = []) {
  if (!tbody) return;
  tbody.replaceChildren();
  for (let r = 0; r < matrix.length; r++) {
    const tr = document.createElement("tr");
    if (rowLabels[r]) {
      const th = document.createElement("th");
      th.scope = "row";
      th.className = "mono";
      th.textContent = rowLabels[r];
      tr.appendChild(th);
    }
    for (let c = 0; c < matrix[r].length; c++) {
      const td = document.createElement("td");
      td.className = "mono";
      const val = Number(matrix[r][c]);
      td.textContent = Number.isFinite(val) ? val.toFixed(4) : "—";
      tr.appendChild(td);
    }
    tbody.appendChild(tr);
  }
}

/** Attach drag-and-drop image handling cleanly to a dropzone container. */
export function wireImageDropzone(zoneEl, onFile) {
  if (!zoneEl) return;
  const setOver = (on) => zoneEl.classList.toggle("is-dragover", on);
  zoneEl.addEventListener("dragover", (e) => {
    e.preventDefault();
    setOver(true);
  });
  zoneEl.addEventListener("dragleave", () => setOver(false));
  zoneEl.addEventListener("drop", (e) => {
    e.preventDefault();
    setOver(false);
    const file = e.dataTransfer?.files?.[0];
    if (file && file.type.startsWith("image/")) {
      onFile(file);
    }
  });
}
