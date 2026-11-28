// Front-end controller for Roboflow RF-DETR Nano (/models/rf-detr-nano/):
// - RfDetrEngine & DetrStageClient with FIFO outbound serialization, coalesced load(),
//   worker-identity guards, error/messageerror + load-error teardown, and immediate-reject dispose().
// - Clamped Canvas 2D detection overlays, dual-model benchmark overlay, Spotlight/Bokeh/Pixelate/
//   Isolate compositor, individual PNG crop extraction, and leak-free Blob downloads.
// Zero innerHTML assignments and zero raw hex colors in injected styles.

import {
  clampBox,
  DETECTION_FLOOR,
  DEVICE,
  DTYPE,
  normalizeDetections,
} from "./rfdetr-core.mjs";

const RFDETR_WORKER_URL = new URL("./worker.js", import.meta.url);
const DETR_WORKER_URL = new URL("../detr-object-detection/worker.js", import.meta.url);

export class RfDetrEngine {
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
      onFatal(new Error(e?.message || "RF-DETR Nano worker failed to start or crashed"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("RF-DETR Nano worker message deserialization failed"));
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
      const info = { device: this.device, dtype: this.dtype };
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      for (const w of waiters) w.resolve(info);
      this._pumpQueue();
    } else if (msg.type === "result") {
      if (msg.id != null) {
        const p = this._pending.get(msg.id);
        if (!p) return; // Unmatched/stale response id — ignore cleanly
        this._pending.delete(msg.id);
        if (this._inFlight === msg.id) this._inFlight = null;
        const detections = normalizeDetections(msg.detections, p.width, p.height);
        p.resolve({
          detections,
          ms: Number(msg.ms) || 0,
          device: msg.device || this.device,
          dtype: msg.dtype || this.dtype,
          floor: msg.floor ?? DETECTION_FLOOR,
        });
        this._pumpQueue();
      }
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "RF-DETR Nano worker error");
      if (msg.id != null) {
        const p = this._pending.get(msg.id);
        if (!p) return; // Unmatched/stale error id — ignore cleanly
        this._pending.delete(msg.id);
        if (this._inFlight === msg.id) this._inFlight = null;
        p.reject(err);
        this._pumpQueue();
      } else if (!this.ready || this._loadWaiters.length > 0) {
        // Load-phase worker error: terminate & null worker so Retry spawns a clean fresh worker.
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

  /**
   * Run RF-DETR Nano detection (strictly FIFO-serialized per worker).
   * Clamps bounding boxes to [0, width] x [0, height] whenever dimensions are provided.
   */
  detect(image, { threshold = DETECTION_FLOOR, width = null, height = null } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("RF-DETR Nano is not initialised yet."));
    }
    const id = ++this._id;
    const payload = { type: "detect", id, image, threshold };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, width, height, resolve, reject });
      this._pumpQueue();
    });
  }

  /** Terminate the worker and immediately reject every queued and in-flight promise cleanly. */
  dispose(reason = "RF-DETR Nano engine disposed") {
    this._teardownWorker(new Error(reason), { sendDispose: true });
  }
}

/**
 * Lifecycle-safe Stage 2 client reusing models/detr-object-detection/worker.js
 * (Xenova/detr-resnet-50, 43.1 MB WASM q8 — zero weight duplication).
 * Enforces FIFO outbound serialization (<= 1 in-flight request per worker), coalesced load(),
 * worker-identity guards, error/messageerror + load-error teardown, and immediate-reject dispose().
 */
export class DetrStageClient {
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
  }

  _ensureWorker() {
    if (this.worker) return this.worker;
    const worker = this._workerFactory
      ? this._workerFactory(DETR_WORKER_URL)
      : new Worker(DETR_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "DETR-ResNet-50 worker failed to start or crashed"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("DETR-ResNet-50 worker message deserialization failed"));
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
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      for (const w of waiters) w.resolve({ device: this.device, dtype: "q8" });
      this._pumpQueue();
    } else if (msg.type === "result") {
      if (msg.id != null) {
        const p = this._pending.get(msg.id);
        if (!p) return; // Unmatched/stale response id — ignore cleanly
        this._pending.delete(msg.id);
        if (this._inFlight === msg.id) this._inFlight = null;
        const detections = normalizeDetections(msg.detections, p.width, p.height);
        p.resolve({
          detections,
          ms: Number(msg.ms) || 0,
          device: msg.device || this.device,
          dtype: "q8",
        });
        this._pumpQueue();
      }
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "DETR-ResNet-50 worker error");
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

  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) {
      return Promise.resolve({ device: this.device, dtype: "q8" });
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

  /** Run DETR-ResNet-50 detection via detr-object-detection/worker.js ({ type: "run", id, image }). */
  detect(image, { width = null, height = null } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("DETR-ResNet-50 is not initialised yet."));
    }
    const id = ++this._id;
    const payload = { type: "run", id, image };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, width, height, resolve, reject });
      this._pumpQueue();
    });
  }

  dispose(reason = "DETR-ResNet-50 stage disposed") {
    this._teardownWorker(new Error(reason));
  }
}

// ── Image Loading & Coordinate Helpers ────────────────────────────────────────────────────────

/** Decode a URL or Data URL into an HTMLImageElement with verified non-zero natural dimensions. */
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
 * canvas so transparent PNG/WebP/SVG uploads produce clean RGB pixels for both preview and
 * RF-DETR / DETR preprocessing. Rejects zero-dimension images cleanly.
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

/** Resolve a relative asset URL to an absolute http(s) URL safe for Web Worker fetch. */
export function toAbsoluteAssetUrl(relativePath) {
  return new URL(relativePath, location.href).href;
}

/** Map a pointer event's (clientX, clientY) onto natural canvas pixel coordinates. */
export function canvasPointerToImageCoords(canvas, clientX, clientY) {
  const rect = canvas.getBoundingClientRect();
  if (!rect.width || !rect.height) return { x: 0, y: 0 };
  const x = ((clientX - rect.left) / rect.width) * canvas.width;
  const y = ((clientY - rect.top) / rect.height) * canvas.height;
  return { x, y };
}

/** Deterministic high-contrast HSL palette keyed by COCO class label. */
export function colorForLabel(label) {
  let h = 215;
  const s = String(label ?? "");
  for (let i = 0; i < s.length; i++) {
    h = (h * 37 + s.charCodeAt(i) * 19) % 360;
  }
  return `hsl(${h} 78% 42%)`;
}

// ── Canvas 2D Detection & Compositing Renderers ───────────────────────────────────────────────

/**
 * Draw an image and clamped bounding boxes on a Canvas 2D element at the image's natural
 * aspect ratio. Label pills are clamped inside the frame so top-edge boxes never clip text.
 */
export function drawDetectionsCanvas(
  canvas,
  img,
  detections = [],
  {
    selectedId = null,
    selectedIds = null,
    rejectedIds = null,
    dashed = false,
    tagPrefix = "",
  } = {},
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
  const baseLine = Math.max(2.5, Math.round(scale * 2.5));
  const fontSize = Math.max(13, Math.round(scale * 13));
  const padX = Math.round(fontSize * 0.48);
  const padY = Math.round(fontSize * 0.28);

  // Draw unselected boxes first, then selected boxes on top so highlight halos remain crisp.
  const isSel = (d) =>
    (selectedId != null && d.id === selectedId) ||
    (selectedIds instanceof Set && selectedIds.has(d.id));

  const ordered = [...detections].sort((a, b) => Number(isSel(a)) - Number(isSel(b)));

  for (const d of ordered) {
    if (!d?.box) continue;
    const b = clampBox(d.box, W, H);
    if (b.width <= 0 || b.height <= 0) continue;

    const rejected = rejectedIds instanceof Set && rejectedIds.has(d.id);
    const selected = isSel(d);
    const color = colorForLabel(d.label);

    ctx.save();
    ctx.globalAlpha = rejected ? 0.35 : 1;
    ctx.strokeStyle = color;
    ctx.lineWidth = selected ? baseLine * 1.9 : baseLine;
    if (dashed || rejected) {
      ctx.setLineDash([Math.round(scale * 7), Math.round(scale * 5)]);
    }

    if (selected) {
      ctx.fillStyle = color;
      ctx.globalAlpha = 0.16;
      ctx.fillRect(b.xmin, b.ymin, b.width, b.height);
      ctx.globalAlpha = 1;
      // Outer high-contrast white halo for visibility on dark photos
      ctx.save();
      ctx.strokeStyle = "rgba(255, 255, 255, 0.92)";
      ctx.lineWidth = baseLine * 3.1;
      ctx.setLineDash([]);
      ctx.strokeRect(b.xmin, b.ymin, b.width, b.height);
      ctx.restore();
    }

    ctx.strokeRect(b.xmin, b.ymin, b.width, b.height);
    ctx.setLineDash([]);

    // Label pill
    const pct = Math.round((Number(d.score) || 0) * 100);
    const text = `${tagPrefix}${d.label} ${pct}%${rejected ? " (dropped)" : ""}`;
    ctx.font = `700 ${fontSize}px "Avenir Next", "Segoe UI", system-ui, sans-serif`;
    const textW = ctx.measureText(text).width;
    const pillW = Math.min(W, textW + padX * 2);
    const pillH = fontSize + padY * 2;
    const pillX = Math.max(0, Math.min(W - pillW, b.xmin));
    const pillY = b.ymin - pillH >= 0 ? b.ymin - pillH : Math.min(H - pillH, b.ymin + 2);

    ctx.fillStyle = color;
    ctx.fillRect(pillX, pillY, pillW, pillH);
    ctx.fillStyle = "rgb(255 255 255)";
    ctx.textBaseline = "top";
    ctx.fillText(text, pillX + padX, pillY + padY, Math.max(20, pillW - padX * 2));
    ctx.restore();
  }
}

/**
 * Dual-model overlay for Multi-Model Architecture Benchmark:
 *   RF-DETR Nano (DINOv2): solid indigo-violet boxes
 *   DETR-ResNet-50 (CNN):  dashed warm amber-orange boxes
 * Matched pairs optionally render a crisp IoU badge in their overlap corner.
 */
export function drawDualBenchmarkCanvas(
  canvas,
  img,
  rfDets = [],
  detrDets = [],
  matchResult = null,
  { showRf = true, showDetr = true, showIouBadges = true } = {},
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
  const fontSize = Math.max(12, Math.round(scale * 12.5));
  const padX = Math.round(fontSize * 0.45);
  const padY = Math.round(fontSize * 0.25);

  const rfColor = "hsl(243 82% 52%)";
  const detrColor = "hsl(28 92% 46%)";
  const matchColor = "hsl(145 68% 34%)";

  const drawSet = (dets, { color, dashed, prefix, bottomTag }) => {
    for (const d of dets) {
      if (!d?.box) continue;
      const b = clampBox(d.box, W, H);
      if (b.width <= 0 || b.height <= 0) continue;
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = lineW;
      if (dashed) ctx.setLineDash([Math.round(scale * 8), Math.round(scale * 5)]);
      ctx.strokeRect(b.xmin, b.ymin, b.width, b.height);
      ctx.setLineDash([]);

      const labelText = `${prefix} ${d.label} ${Math.round((Number(d.score) || 0) * 100)}%`;
      ctx.font = `700 ${fontSize}px "Avenir Next", "Segoe UI", system-ui, sans-serif`;
      const pillW = Math.min(W, ctx.measureText(labelText).width + padX * 2);
      const pillH = fontSize + padY * 2;
      const pillX = Math.max(0, Math.min(W - pillW, bottomTag ? b.xmax - pillW : b.xmin));
      const pillY = bottomTag
        ? Math.max(0, Math.min(H - pillH, b.ymax - pillH))
        : b.ymin - pillH >= 0
        ? b.ymin - pillH
        : Math.min(H - pillH, b.ymin + 2);

      ctx.fillStyle = color;
      ctx.fillRect(pillX, pillY, pillW, pillH);
      ctx.fillStyle = "rgb(255 255 255)";
      ctx.textBaseline = "top";
      ctx.fillText(labelText, pillX + padX, pillY + padY, Math.max(20, pillW - padX * 2));
      ctx.restore();
    }
  };

  if (showDetr) {
    drawSet(detrDets, { color: detrColor, dashed: true, prefix: "DETR", bottomTag: true });
  }
  if (showRf) {
    drawSet(rfDets, { color: rfColor, dashed: false, prefix: "RF", bottomTag: false });
  }

  if (showIouBadges && showRf && showDetr && matchResult?.matched?.length) {
    for (const m of matchResult.matched) {
      const a = clampBox(m.a.box, W, H);
      const b = clampBox(m.b.box, W, H);
      const badge = `IoU ${(m.iou * 100).toFixed(0)}%`;
      ctx.save();
      ctx.font = `700 ${Math.max(11, Math.round(fontSize * 0.9))}px ui-monospace, Menlo, monospace`;
      const tw = ctx.measureText(badge).width + padX * 2;
      const th = Math.round(fontSize * 0.9) + padY * 2;
      const cx = Math.max(0, Math.min(W - tw, Math.max(a.xmin, b.xmin) + 4));
      const cy = Math.max(0, Math.min(H - th, Math.max(a.ymin, b.ymin) + 4));
      ctx.fillStyle = matchColor;
      ctx.fillRect(cx, cy, tw, th);
      ctx.fillStyle = "rgb(255 255 255)";
      ctx.textBaseline = "top";
      ctx.fillText(badge, cx + padX, cy + padY);
      ctx.restore();
    }
  }
}

/**
 * Live Canvas 2D compositor for Wild route:
 *   - "spotlight": dims background while illuminating selected objects with crisp borders
 *   - "bokeh":     blurs background and composites sharp cutouts of selected objects
 *   - "pixelate":  privacy-pixelates ONLY the selected object boxes
 *   - "isolate":   displays ONLY the selected object regions over a studio neutral canvas
 */
export function renderSpotlightEffect(
  canvas,
  img,
  allDets = [],
  selectedIds = new Set(),
  mode = "spotlight",
  intensity = 0.72,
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

  const strength = Math.max(0.15, Math.min(1, Number(intensity) || 0.72));
  const selected = allDets.filter((d) => selectedIds.has(d.id));
  const boxes = selected
    .map((d) => ({ det: d, box: clampBox(d.box, W, H) }))
    .filter((x) => x.box.width > 1 && x.box.height > 1);

  if (!boxes.length) {
    ctx.drawImage(img, 0, 0, W, H);
    drawDetectionsCanvas(canvas, img, allDets, { dashed: true });
    return;
  }

  const scale = Math.max(1, Math.min(W, H) / 480);
  const lineW = Math.max(2.5, Math.round(scale * 2.5));

  if (mode === "pixelate") {
    ctx.drawImage(img, 0, 0, W, H);
    const tmp = document.createElement("canvas");
    const tctx = tmp.getContext("2d");
    for (const { det, box } of boxes) {
      const block = Math.max(6, Math.round(Math.min(box.width, box.height) * (0.04 + strength * 0.14)));
      const sw = Math.max(2, Math.round(box.width / block));
      const sh = Math.max(2, Math.round(box.height / block));
      tmp.width = sw;
      tmp.height = sh;
      tctx.imageSmoothingEnabled = true;
      tctx.clearRect(0, 0, sw, sh);
      tctx.drawImage(img, box.xmin, box.ymin, box.width, box.height, 0, 0, sw, sh);
      ctx.save();
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(tmp, 0, 0, sw, sh, box.xmin, box.ymin, box.width, box.height);
      ctx.strokeStyle = colorForLabel(det.label);
      ctx.lineWidth = lineW;
      ctx.strokeRect(box.xmin, box.ymin, box.width, box.height);
      ctx.restore();
    }
    return;
  }

  if (mode === "bokeh") {
    ctx.save();
    const blurPx = Math.max(2, Math.round(scale * (4 + strength * 16)));
    ctx.filter = `blur(${blurPx}px) brightness(${(1 - strength * 0.22).toFixed(2)})`;
    // Bleed slightly past edges to eliminate white blur fringes
    ctx.drawImage(img, -blurPx, -blurPx, W + blurPx * 2, H + blurPx * 2);
    ctx.restore();
  } else if (mode === "isolate") {
    const cs = getComputedStyle(document.documentElement);
    const bg = cs.getPropertyValue("--bg-secondary").trim() || "rgb(242 239 232)";
    const border = cs.getPropertyValue("--border").trim() || "rgb(226 221 211)";
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, W, H);
    // Subtle neutral studio grid
    const step = Math.max(24, Math.round(Math.min(W, H) / 24));
    ctx.strokeStyle = border;
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let x = step; x < W; x += step) {
      ctx.moveTo(x, 0);
      ctx.lineTo(x, H);
    }
    for (let y = step; y < H; y += step) {
      ctx.moveTo(0, y);
      ctx.lineTo(W, y);
    }
    ctx.stroke();
  } else {
    // Spotlight Dim
    ctx.drawImage(img, 0, 0, W, H);
    ctx.fillStyle = `rgba(12, 12, 16, ${(0.28 + strength * 0.56).toFixed(2)})`;
    ctx.fillRect(0, 0, W, H);
  }

  // Composite crisp foreground regions for every selected object
  for (const { det, box } of boxes) {
    ctx.save();
    ctx.drawImage(img, box.xmin, box.ymin, box.width, box.height, box.xmin, box.ymin, box.width, box.height);
    ctx.strokeStyle = colorForLabel(det.label);
    ctx.lineWidth = lineW * 1.4;
    ctx.strokeRect(box.xmin, box.ymin, box.width, box.height);
    ctx.restore();
  }
}

/** Extract an individual clamped PNG crop of one detection box. */
export function extractCropDataUrl(img, box, padding = 4) {
  const W = img.naturalWidth || img.width || 1;
  const H = img.naturalHeight || img.height || 1;
  const b = clampBox(
    {
      xmin: (Number(box?.xmin) || 0) - padding,
      ymin: (Number(box?.ymin) || 0) - padding,
      xmax: (Number(box?.xmax) || 0) + padding,
      ymax: (Number(box?.ymax) || 0) + padding,
    },
    W,
    H,
  );
  const cw = Math.max(1, Math.round(b.width));
  const ch = Math.max(1, Math.round(b.height));
  const c = document.createElement("canvas");
  c.width = cw;
  c.height = ch;
  c.getContext("2d").drawImage(img, b.xmin, b.ymin, b.width, b.height, 0, 0, cw, ch);
  return {
    dataUrl: c.toDataURL("image/png"),
    width: cw,
    height: ch,
    box: b,
  };
}

// ── Leak-Free Blob Download Manager ───────────────────────────────────────────────────────────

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

// ── Shared Token-Only Component Styles (zero raw hex) ─────────────────────────────────────────

export const RFDETR_CSS = `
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
  .rf-toolbar {
    display: flex;
    flex-wrap: wrap;
    gap: 0.55rem 0.75rem;
    align-items: center;
    margin: 0.75rem 0;
  }
  .rf-field {
    display: flex;
    flex-direction: column;
    gap: 0.25rem;
    min-inline-size: 0;
  }
  .rf-field label {
    font-size: 0.82rem;
    font-weight: 500;
    color: var(--muted);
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
  .rf-stage {
    border: 1px solid var(--border);
    border-radius: var(--radius-sm);
    background: var(--bg-raised);
    padding: 0.65rem;
    min-inline-size: 0;
  }
  .rf-canvas {
    display: block;
    max-inline-size: 100%;
    max-block-size: 62vh;
    inline-size: auto;
    block-size: auto;
    margin-inline: auto;
    border-radius: calc(var(--radius-sm) - 2px);
    background: var(--bg-secondary);
    cursor: crosshair;
  }
  .rf-chip {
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
  .rf-chip:hover {
    border-color: var(--accent);
    color: var(--accent);
    background: var(--bg-raised);
  }
  .rf-chip[aria-pressed="true"] {
    background: var(--accent);
    border-color: var(--accent);
    color: var(--accent-ink);
  }
  .rf-metrics {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(min(100%, 7.8rem), 1fr));
    gap: 0.5rem;
    margin-top: 0.85rem;
  }
  .rf-metric {
    padding: 0.5rem 0.65rem;
    border-radius: var(--radius-sm);
    border: 1px solid var(--border);
    background: var(--bg-raised);
  }
  .rf-metric span {
    display: block;
    font-family: var(--font-mono);
    font-size: 0.69rem;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--muted);
  }
  .rf-metric strong {
    display: block;
    font-family: var(--font-mono);
    font-size: 0.88rem;
    color: var(--color);
    margin-top: 0.15rem;
  }
  .rf-pill-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
    margin: 0.7rem 0;
  }
  .rf-count-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    padding: 0.28rem 0.68rem;
    border-radius: 999px;
    border: 1px solid var(--border);
    background: var(--bg-raised);
    font-family: var(--font-mono);
    font-size: 0.78rem;
  }
  .rf-swatch {
    display: inline-block;
    inline-size: 0.68rem;
    block-size: 0.68rem;
    border-radius: 50%;
    flex: none;
  }
  .rf-check {
    display: inline-flex;
    align-items: center;
    gap: 0.3rem;
    min-block-size: 44px;
    padding-inline-end: 0.35rem;
    font-size: 0.88rem;
    cursor: pointer;
  }
  .rf-check input[type="checkbox"] {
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
  .rf-check input[type="checkbox"]::before {
    content: "";
    inline-size: 20px;
    block-size: 20px;
    border-radius: 5px;
    border: 2px solid var(--border-strong);
    background: var(--bg-raised);
  }
  .rf-check input[type="checkbox"]:checked::before {
    border-color: var(--accent);
    background: var(--accent);
    box-shadow: inset 0 0 0 3px var(--bg-raised);
  }
  .rf-table-wrap {
    overflow-x: auto;
    max-inline-size: 100%;
  }
  .rf-table {
    inline-size: 100%;
  }
  .rf-table caption {
    text-align: start;
    font-family: var(--font-mono);
    font-size: 0.76rem;
    color: var(--muted);
    margin-bottom: 0.45rem;
  }
  .rf-mono {
    font-family: var(--font-mono);
    font-size: 0.8rem;
  }
  .rf-note {
    border-inline-start: 3px solid var(--warn);
    background: color-mix(in srgb, var(--warn) 8%, var(--bg-raised));
    padding: 0.7rem 0.9rem;
    border-radius: 0 var(--radius-sm) var(--radius-sm) 0;
    font-size: 0.88rem;
    margin: 0.8rem 0;
  }
`;
