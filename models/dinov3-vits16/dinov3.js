// Front-end lifecycle-safe Web Worker clients, white-flattened 0x0-guarded image prep,
// canvas feature/heatmap renderers, and XSS-safe DOM helpers for Meta DINOv3 ViT-S/16
// (worker.js) and paired DINOv2 Small (dinov2-worker.js).
//
// Enforces FIFO outbound queues (<= 1 in-flight op per worker), worker-identity guards,
// fatal error/messageerror/load-error teardown for clean Retry recovery, coalesced load(),
// immediate-reject dispose(), and tracked Blob URL cleanup on pagehide.

import {
  computeBoundedDimensions,
  DINOV2_WASM_DTYPE,
  DINOV2_WASM_SIZE_MB,
  flattenRgbaToWhiteRgb,
  validateImageDimensions,
  WASM_DTYPE,
  WASM_SIZE_MB,
} from "./dinov3-core.mjs";

const DINOV3_WORKER_URL = new URL("./worker.js", import.meta.url);
const DINOV2_WORKER_URL = new URL("./dinov2-worker.js", import.meta.url);

export class DinoV3Engine {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = "wasm";
    this.dtype = WASM_DTYPE;
    this.dtypeLabel = "q8 (WASM)";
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
      ? this._workerFactory(DINOV3_WORKER_URL)
      : new Worker(DINOV3_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "DINOv3 ViT-S/16 worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("DINOv3 ViT-S/16 worker sent an unreadable message"));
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
    if (this._inFlight != null || !this._queue.length || !this.worker || !this.ready) return;
    const job = this._queue.shift();
    this._inFlight = job.id;
    this._pending.set(job.id, job);
    if (job.transfer && job.transfer.length) {
      this.worker.postMessage(job.payload, job.transfer);
    } else {
      this.worker.postMessage(job.payload);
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
      case "features": {
        if (msg.id == null) return;
        const job = this._pending.get(msg.id);
        if (!job) return;
        this._pending.delete(msg.id);
        if (this._inFlight === msg.id) this._inFlight = null;
        job.resolve({
          dims: msg.dims || [1, 201, 384],
          seqLen: msg.seqLen ?? 201,
          hidden: msg.hidden ?? 384,
          patchStart: msg.patchStart ?? 5,
          numRegisters: msg.numRegisters ?? 4,
          gridSize: msg.gridSize ?? 14,
          numPatches: msg.numPatches ?? 196,
          clsNorm: msg.clsNorm ?? 0,
          clsUnit: msg.clsUnit,
          meanPatchUnit: msg.meanPatchUnit,
          fusedUnit: msg.fusedUnit,
          registerNorms: msg.registerNorms,
          registerCosToCls: msg.registerCosToCls,
          patchNorms: msg.patchNorms,
          patchCosToCls: msg.patchCosToCls,
          patchUnitFlat: msg.patchUnitFlat || null,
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
        const err = new Error(msg.message || "DINOv3 ViT-S/16 worker error");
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
    // Mark not-ready immediately so no extract job slips into an outgoing backend.
    this.ready = false;

    if (isSameInFlight) {
      return new Promise((resolve, reject) => {
        this._loadWaiters.push({ resolve, reject, loadId: this._activeLoadId });
      });
    }

    // Supersede any in-flight waiters targeting a different backend cleanly so they never receive the wrong backend.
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
   * Run DINOv3 forward pass (strictly FIFO-serialized).
   * Accepts `{ rgb, width, height, includePatches }` or `{ imageUrl, includePatches }`.
   */
  extract({ rgb = null, width = 0, height = 0, imageUrl = null, includePatches = true } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("DINOv3 ViT-S/16 is not initialised yet."));
    }
    const id = ++this._id;
    let payload;
    let transfer = [];

    if (rgb && width > 0 && height > 0) {
      // Clone before transfer so caller buffers (e.g. shared across multi-model stages) stay intact.
      const copy = new Uint8ClampedArray(rgb);
      payload = {
        type: "extract",
        id,
        rgb: copy,
        width,
        height,
        includePatches: Boolean(includePatches),
      };
      transfer = [copy.buffer];
    } else if (imageUrl) {
      payload = {
        type: "extract",
        id,
        imageUrl: String(imageUrl),
        includePatches: Boolean(includePatches),
      };
    } else {
      return Promise.reject(new Error("No valid image pixel buffer or URL provided."));
    }

    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, transfer, resolve, reject });
      this._pumpQueue();
    });
  }

  /** Terminate the worker and immediately reject every queued/in-flight/load promise. */
  dispose(reason = "DINOv3 ViT-S/16 disposed") {
    this._teardownWorker(new Error(reason), { sendDispose: true });
  }
}

export class DinoV2Engine {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = "wasm";
    this.dtype = DINOV2_WASM_DTYPE;
    this.dtypeLabel = "q8 (WASM)";
    this.sizeMB = DINOV2_WASM_SIZE_MB;
    this._loading = false;
    this._loadWaiters = [];
    this._pending = new Map();
    this._queue = [];
    this._inFlight = null;
    this._id = 0;
    this.onProgress = null;
  }

  _ensureWorker() {
    if (this.worker) return this.worker;
    const worker = this._workerFactory
      ? this._workerFactory(DINOV2_WORKER_URL)
      : new Worker(DINOV2_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "DINOv2 Small worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("DINOv2 Small worker sent an unreadable message"));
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
    if (this._inFlight != null || !this._queue.length || !this.worker || !this.ready) return;
    const job = this._queue.shift();
    this._inFlight = job.id;
    this._pending.set(job.id, job);
    if (job.transfer && job.transfer.length) {
      this.worker.postMessage(job.payload, job.transfer);
    } else {
      this.worker.postMessage(job.payload);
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
      this.dtype = msg.dtype || DINOV2_WASM_DTYPE;
      this.dtypeLabel = msg.dtypeLabel || "q8 (WASM)";
      this.sizeMB = msg.sizeMB ?? DINOV2_WASM_SIZE_MB;
      const info = {
        device: this.device,
        dtype: this.dtype,
        dtypeLabel: this.dtypeLabel,
        sizeMB: this.sizeMB,
      };
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      for (const w of waiters) w.resolve(info);
      this._pumpQueue();
    } else if (msg.type === "features") {
      if (msg.id == null) return;
      const job = this._pending.get(msg.id);
      if (!job) return;
      this._pending.delete(msg.id);
      if (this._inFlight === msg.id) this._inFlight = null;
      job.resolve({
        dims: msg.dims || [1, 257, 384],
        seqLen: msg.seqLen ?? 257,
        hidden: msg.hidden ?? 384,
        patchStart: msg.patchStart ?? 1,
        numRegisters: msg.numRegisters ?? 0,
        gridSize: msg.gridSize ?? 16,
        numPatches: msg.numPatches ?? 256,
        clsNorm: msg.clsNorm ?? 0,
        clsUnit: msg.clsUnit,
        meanPatchUnit: msg.meanPatchUnit,
        fusedUnit: msg.fusedUnit,
        registerNorms: msg.registerNorms,
        registerCosToCls: msg.registerCosToCls,
        patchNorms: msg.patchNorms,
        patchCosToCls: msg.patchCosToCls,
        patchUnitFlat: msg.patchUnitFlat || null,
        ms: msg.ms ?? 0,
        device: msg.device || this.device,
        dtype: msg.dtype || this.dtype,
        dtypeLabel: msg.dtypeLabel || this.dtypeLabel,
        sizeMB: msg.sizeMB ?? this.sizeMB,
      });
      this._pumpQueue();
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "DINOv2 Small worker error");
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
      return Promise.resolve({
        device: this.device,
        dtype: this.dtype,
        dtypeLabel: this.dtypeLabel,
        sizeMB: this.sizeMB,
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

  extract({ rgb = null, width = 0, height = 0, imageUrl = null, includePatches = false } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("DINOv2 Small is not initialised yet."));
    }
    const id = ++this._id;
    let payload;
    let transfer = [];

    if (rgb && width > 0 && height > 0) {
      const copy = new Uint8ClampedArray(rgb);
      payload = {
        type: "extract",
        id,
        rgb: copy,
        width,
        height,
        includePatches: Boolean(includePatches),
      };
      transfer = [copy.buffer];
    } else if (imageUrl) {
      payload = {
        type: "extract",
        id,
        imageUrl: String(imageUrl),
        includePatches: Boolean(includePatches),
      };
    } else {
      return Promise.reject(new Error("No valid image pixel buffer or URL provided."));
    }

    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, transfer, resolve, reject });
      this._pumpQueue();
    });
  }

  dispose(reason = "DINOv2 Small disposed") {
    this._teardownWorker(new Error(reason), { sendDispose: true });
  }
}

// ── Image Loading, 0x0 Validation & Transparent-PNG White-Flatten ────────────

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
 * Draw an HTMLImageElement (with optional horizontal flip or normalized crop rectangle)
 * onto an opaque white-flattened offscreen canvas and return a clean RGB Uint8ClampedArray.
 * Transparent PNG pixels flatten cleanly to white instead of turning black.
 */
export function prepareRgbBufferFromImage(
  img,
  { maxEdge = 448, flipX = false, cropRect = null } = {},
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

  // Guaranteed white flatten for transparent PNGs
  ctx.fillStyle = "rgb(255, 255, 255)";
  ctx.fillRect(0, 0, width, height);
  ctx.save();
  if (flipX) {
    ctx.translate(width, 0);
    ctx.scale(-1, 1);
  }
  ctx.drawImage(img, sx, sy, sw, sh, 0, 0, width, height);
  ctx.restore();

  const imgData = ctx.getImageData(0, 0, width, height);
  const rgb = flattenRgbaToWhiteRgb(imgData.data, width, height);
  return {
    rgb,
    width,
    height,
    sourceWidth: check.width,
    sourceHeight: check.height,
  };
}

// ── Perceptual Colormap & Canvas Visualizers ─────────────────────────────────

/** Smooth perceptual inferno/indigo-amber colormap for heatmaps (t in [0, 1]). */
export function heatmapColor(t) {
  const x = Math.max(0, Math.min(1, Number(t) || 0));
  // 5-stop perceptual ramp: deep slate -> indigo -> magenta -> amber -> warm cream
  const stops = [
    [20, 18, 44],
    [66, 54, 178],
    [182, 54, 122],
    [244, 134, 42],
    [253, 240, 152],
  ];
  const scaled = x * (stops.length - 1);
  const lo = Math.floor(scaled);
  const hi = Math.min(stops.length - 1, lo + 1);
  const f = scaled - lo;
  const r = Math.round(stops[lo][0] + (stops[hi][0] - stops[lo][0]) * f);
  const g = Math.round(stops[lo][1] + (stops[hi][1] - stops[lo][1]) * f);
  const b = Math.round(stops[lo][2] + (stops[hi][2] - stops[lo][2]) * f);
  return [r, g, b];
}

/**
 * Draw a photo onto a canvas sized to its natural aspect ratio (never stretched to 3:2!),
 * optionally compositing a patch grid overlay (RGB-PCA, scalar heatmap, foreground mask,
 * selected patch highlight, outlier rings, or top-K correspondence markers).
 */
export function drawPatchOverlayCanvas(
  canvas,
  img,
  {
    maxWidth = 640,
    maxHeight = 560,
    centerCropSquare = false,
    flipX = false,
    cropRect = null,
    gridSize = 14,
    mode = "none", // "none" | "pca" | "heatmap"
    pcaRgb = null,
    fgMask = null,
    scalarGrid = null,
    scalarMin = null,
    scalarMax = null,
    opacity = 0.65,
    smooth = true,
    showGridLines = false,
    selectedPatch = null, // { row, col }
    markers = [], // [{ row, col, label, primary }]
    outlierIndices = null, // Set<number>
  } = {},
) {
  if (!canvas || !img) return null;
  const natW = img.naturalWidth || img.width || 0;
  const natH = img.naturalHeight || img.height || 0;
  const check = validateImageDimensions(natW, natH);
  if (!check.ok) return null;

  let sx = 0;
  let sy = 0;
  let sw = check.width;
  let sh = check.height;

  if (cropRect) {
    sx = Math.max(0, Math.round(cropRect.x * check.width));
    sy = Math.max(0, Math.round(cropRect.y * check.height));
    sw = Math.max(1, Math.min(check.width - sx, Math.round(cropRect.w * check.width)));
    sh = Math.max(1, Math.min(check.height - sy, Math.round(cropRect.h * check.height)));
  } else if (centerCropSquare) {
    const side = Math.min(check.width, check.height);
    sx = Math.floor((check.width - side) / 2);
    sy = Math.floor((check.height - side) / 2);
    sw = side;
    sh = side;
  }

  const scale = Math.min(1, maxWidth / sw, maxHeight / sh);
  const w = Math.max(1, Math.round(sw * scale));
  const h = Math.max(1, Math.round(sh * scale));

  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }

  const ctx = canvas.getContext("2d");
  if (!ctx) return null;

  // White background for transparent PNGs
  ctx.fillStyle = "rgb(255, 255, 255)";
  ctx.fillRect(0, 0, w, h);

  ctx.save();
  if (flipX) {
    ctx.translate(w, 0);
    ctx.scale(-1, 1);
  }
  ctx.drawImage(img, sx, sy, sw, sh, 0, 0, w, h);
  ctx.restore();

  const g = Math.max(1, Number(gridSize) || 14);
  const alpha = Math.max(0, Math.min(1, Number(opacity) ?? 0.65));

  // Build tiny g x g overlay canvas and composite over image
  if (alpha > 0 && (mode === "pca" && pcaRgb || mode === "heatmap" && scalarGrid)) {
    const ov = document.createElement("canvas");
    ov.width = g;
    ov.height = g;
    const octx = ov.getContext("2d");
    const oimg = octx.createImageData(g, g);
    const data = oimg.data;

    if (mode === "pca" && pcaRgb) {
      for (let i = 0; i < g * g; i++) {
        const isFg = !fgMask || fgMask[i];
        data[i * 4] = pcaRgb[i * 3] ?? 0;
        data[i * 4 + 1] = pcaRgb[i * 3 + 1] ?? 0;
        data[i * 4 + 2] = pcaRgb[i * 3 + 2] ?? 0;
        data[i * 4 + 3] = isFg ? Math.round(alpha * 255) : Math.round(alpha * 40);
      }
    } else if (mode === "heatmap" && scalarGrid) {
      let lo = scalarMin;
      let hi = scalarMax;
      if (lo == null || hi == null) {
        lo = Infinity;
        hi = -Infinity;
        for (let i = 0; i < g * g; i++) {
          const v = scalarGrid[i];
          if (v < lo) lo = v;
          if (v > hi) hi = v;
        }
      }
      const span = hi - lo || 1;
      for (let i = 0; i < g * g; i++) {
        const t = Math.max(0, Math.min(1, (scalarGrid[i] - lo) / span));
        const [r, gr, b] = heatmapColor(t);
        data[i * 4] = r;
        data[i * 4 + 1] = gr;
        data[i * 4 + 2] = b;
        data[i * 4 + 3] = Math.round(alpha * 255);
      }
    }

    octx.putImageData(oimg, 0, 0);
    ctx.save();
    ctx.imageSmoothingEnabled = Boolean(smooth);
    ctx.drawImage(ov, 0, 0, w, h);
    ctx.restore();
  }

  const cellW = w / g;
  const cellH = h / g;

  if (showGridLines) {
    ctx.save();
    ctx.strokeStyle = "rgba(255, 255, 255, 0.28)";
    ctx.lineWidth = 1;
    for (let i = 1; i < g; i++) {
      ctx.beginPath();
      ctx.moveTo(Math.round(i * cellW) + 0.5, 0);
      ctx.lineTo(Math.round(i * cellW) + 0.5, h);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(0, Math.round(i * cellH) + 0.5);
      ctx.lineTo(w, Math.round(i * cellH) + 0.5);
      ctx.stroke();
    }
    ctx.restore();
  }

  // Highlight high-norm outlier spike patches with crisp double rings
  if (outlierIndices && outlierIndices.size > 0) {
    ctx.save();
    for (const idx of outlierIndices) {
      const r = Math.floor(idx / g);
      const c = idx % g;
      const x = c * cellW;
      const y = r * cellH;
      ctx.strokeStyle = "rgb(15, 15, 20)";
      ctx.lineWidth = 4;
      ctx.strokeRect(x + 1, y + 1, Math.max(2, cellW - 2), Math.max(2, cellH - 2));
      ctx.strokeStyle = "rgb(255, 224, 92)";
      ctx.lineWidth = 2;
      ctx.strokeRect(x + 1, y + 1, Math.max(2, cellW - 2), Math.max(2, cellH - 2));
    }
    ctx.restore();
  }

  // Highlight selected source patch
  if (selectedPatch && Number.isInteger(selectedPatch.row) && Number.isInteger(selectedPatch.col)) {
    const x = selectedPatch.col * cellW;
    const y = selectedPatch.row * cellH;
    ctx.save();
    ctx.strokeStyle = "rgb(15, 15, 20)";
    ctx.lineWidth = 5;
    ctx.strokeRect(x + 1, y + 1, Math.max(2, cellW - 2), Math.max(2, cellH - 2));
    ctx.strokeStyle = "rgb(255, 255, 255)";
    ctx.lineWidth = 2.5;
    ctx.strokeRect(x + 1, y + 1, Math.max(2, cellW - 2), Math.max(2, cellH - 2));
    ctx.restore();
  }

  // Draw numbered or primary correspondence markers
  if (Array.isArray(markers) && markers.length > 0) {
    ctx.save();
    for (const m of markers) {
      const cx = (m.col + 0.5) * cellW;
      const cy = (m.row + 0.5) * cellH;
      const radius = m.primary ? Math.max(10, Math.min(18, cellW * 0.48)) : Math.max(8, Math.min(14, cellW * 0.36));

      ctx.beginPath();
      ctx.arc(cx, cy, radius + 2, 0, Math.PI * 2);
      ctx.fillStyle = "rgb(15, 15, 20)";
      ctx.fill();

      ctx.beginPath();
      ctx.arc(cx, cy, radius, 0, Math.PI * 2);
      ctx.fillStyle = m.color || (m.primary ? "rgb(63, 53, 232)" : "rgb(244, 134, 42)");
      ctx.fill();

      ctx.lineWidth = 2;
      ctx.strokeStyle = "rgb(255, 255, 255)";
      ctx.stroke();

      if (m.label != null) {
        ctx.fillStyle = "rgb(255, 255, 255)";
        ctx.font = `700 ${Math.round(radius * 1.05)}px system-ui, sans-serif`;
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(String(m.label), cx, cy + 0.5);
      }
    }
    ctx.restore();
  }

  return { width: w, height: h, cellW, cellH };
}

/** Convert pointer coordinates on a rendered canvas into (row, col) on the gridSize x gridSize patch grid. */
export function pointerEventToPatch(event, canvas, gridSize = 14) {
  const rect = canvas.getBoundingClientRect();
  if (!rect.width || !rect.height) return null;
  const x = Math.max(0, Math.min(rect.width - 1e-3, event.clientX - rect.left));
  const y = Math.max(0, Math.min(rect.height - 1e-3, event.clientY - rect.top));
  const col = Math.max(0, Math.min(gridSize - 1, Math.floor((x / rect.width) * gridSize)));
  const row = Math.max(0, Math.min(gridSize - 1, Math.floor((y / rect.height) * gridSize)));
  return { row, col, index: row * gridSize + col };
}

// ── Tracked Blob Downloads (Revoked Cleanly on pagehide) ─────────────────────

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

// ── XSS-Safe DOM Rendering Helpers (createElement + textContent ONLY) ────────

/** Render [CLS] + 4 register tokens + patch median/max L2 norm comparison bars. */
export function renderTokenNormBars(container, items, { emptyText = "Run DINOv3 to inspect token norms." } = {}) {
  const frag = document.createDocumentFragment();
  if (!Array.isArray(items) || items.length === 0) {
    const p = document.createElement("p");
    p.className = "muted";
    p.textContent = emptyText;
    frag.append(p);
    container.replaceChildren(frag);
    return;
  }

  const maxVal = Math.max(0.01, ...items.map((x) => Number(x.value) || 0));
  for (const item of items) {
    const row = document.createElement("div");
    row.className = "dv-bar-row";

    const lbl = document.createElement("span");
    lbl.className = "dv-bar-label";
    lbl.textContent = item.label;
    if (item.title) lbl.title = item.title;

    const track = document.createElement("span");
    track.className = "dv-bar-track";
    const fill = document.createElement("span");
    fill.className = `dv-bar-fill ${item.tone ? "tone-" + item.tone : ""}`.trim();
    const pct = Math.max(2, Math.min(100, ((Number(item.value) || 0) / maxVal) * 100));
    fill.style.inlineSize = `${pct.toFixed(1)}%`;
    track.append(fill);

    const val = document.createElement("span");
    val.className = "dv-bar-val";
    val.textContent = item.displayValue ?? Number(item.value || 0).toFixed(1);

    row.append(lbl, track, val);
    frag.append(row);
  }
  container.replaceChildren(frag);
}
