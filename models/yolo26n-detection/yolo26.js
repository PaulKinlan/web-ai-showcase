// Front-end lifecycle-safe Web Worker clients, white-flattened 0x0-guarded image/video prep,
// exact fitted-rect canvas coordinate mapping, createCamGuard() with _startGen + pagehide
// track cleanup, detection/tripwire/instance canvas renderers, and tracked Blob download helpers.
//
// Stage 1: Yolo26Engine (./worker.js, shared transformers.js 3.7.5, 2.85 MB WASM q8)
// Stage 2: EdgeTamStageClient (reuses ../edgetam-segmentation/worker.js via import.meta.url)
// DOM-only node construction (zero HTML string injection), zero raw hex colors.

import {
  CLASS_PALETTE,
  computeBoundedDimensions,
  DETECTION_FLOOR,
  DEVICE,
  DTYPE,
  EDGETAM_WASM_SIZE_MB,
  flattenRgbaToWhiteRgb,
  getDtypeOption,
  INPUT_SIZE,
  Q8_SIZE_MB,
  rgbToCss,
  validateImageDimensions,
} from "./yolo26-core.mjs";

const YOLO26_WORKER_URL = new URL("./worker.js", import.meta.url);
const EDGETAM_WORKER_URL = new URL("../edgetam-segmentation/worker.js", import.meta.url);

// ── Yolo26Engine ─────────────────────────────────────────────────────────────

export class Yolo26Engine {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = DEVICE;
    this.dtype = DTYPE;
    this.sizeMB = Q8_SIZE_MB;
    this._loadingDtype = null;
    this._loadId = 0;
    this._activeLoadId = null;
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
      ? this._workerFactory(YOLO26_WORKER_URL)
      : new Worker(YOLO26_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "YOLO26 Nano worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("YOLO26 Nano worker sent an unreadable message"));
    });

    this.worker = worker;
    return worker;
  }

  _teardownWorker(err, { sendDispose = false } = {}) {
    this.ready = false;
    this._loadingDtype = null;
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
        if (msg.loadId != null && this._activeLoadId != null && msg.loadId !== this._activeLoadId) {
          break;
        }
        this.ready = true;
        this.device = msg.device || DEVICE;
        this.dtype = msg.dtype || this._loadingDtype || DTYPE;
        this.sizeMB = msg.sizeMB ?? getDtypeOption(this.dtype).sizeMB;
        this._loadingDtype = null;
        this._activeLoadId = null;
        const info = {
          device: this.device,
          dtype: this.dtype,
          sizeMB: this.sizeMB,
        };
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
        job.resolve({
          detections: Array.isArray(msg.detections) ? msg.detections : [],
          ms: Number(msg.ms) || 0,
          device: msg.device || this.device,
          dtype: msg.dtype || this.dtype,
          sizeMB: msg.sizeMB ?? this.sizeMB,
          floor: Number(msg.floor) || DETECTION_FLOOR,
          width: Number(msg.width) || job.width || 0,
          height: Number(msg.height) || job.height || 0,
        });
        this._pumpQueue();
        break;
      }
      case "error": {
        if (
          msg.id == null &&
          msg.loadId != null &&
          this._activeLoadId != null &&
          msg.loadId !== this._activeLoadId
        ) {
          break;
        }
        const err = new Error(msg.message || "YOLO26 Nano worker error");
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

  /** Coalesced load() supporting dtype switching ("q8" | "fp16" | "fp32"). */
  load(onProgress, { dtype = DTYPE } = {}) {
    if (onProgress) this.onProgress = onProgress;
    const targetDtype = getDtypeOption(dtype).id;

    if (this.ready && this.worker && this.dtype === targetDtype) {
      return Promise.resolve({
        device: this.device,
        dtype: this.dtype,
        sizeMB: this.sizeMB,
      });
    }

    const worker = this._ensureWorker();
    const isSameInFlight = this._loadWaiters.length > 0 && this._loadingDtype === targetDtype;
    this.ready = false;

    if (isSameInFlight) {
      return new Promise((resolve, reject) => {
        this._loadWaiters.push({ resolve, reject, loadId: this._activeLoadId });
      });
    }

    if (this._loadWaiters.length > 0) {
      const stale = this._loadWaiters;
      this._loadWaiters = [];
      const supErr = new Error(`Load for "${this._loadingDtype}" superseded by "${targetDtype}"`);
      for (const w of stale) w.reject(supErr);
    }

    const loadId = ++this._loadId;
    this._activeLoadId = loadId;
    this._loadingDtype = targetDtype;
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject, loadId });
      worker.postMessage({ type: "load", dtype: targetDtype, loadId });
    });
  }

  /**
   * Run YOLO26 Nano detection strictly FIFO-serialized.
   * Clones any provided RGB buffer before transferring so caller buffers stay usable.
   */
  detect({
    rgb = null,
    width = 0,
    height = 0,
    image = null,
    threshold = DETECTION_FLOOR,
  } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("YOLO26 Nano is not initialised yet."));
    }
    const id = ++this._id;
    const floor = Math.max(0.05, Math.min(0.95, Number(threshold) || DETECTION_FLOOR));
    let payload;
    let transfer = [];
    let w = 0;
    let h = 0;

    if (rgb && width > 0 && height > 0) {
      const check = validateImageDimensions(width, height);
      if (!check.ok) return Promise.reject(new Error(check.error));
      const copy = new Uint8ClampedArray(rgb);
      w = check.width;
      h = check.height;
      payload = {
        type: "detect",
        id,
        rgb: copy,
        width: w,
        height: h,
        threshold: floor,
        dtype: this.dtype,
      };
      transfer = [copy.buffer];
    } else if (image) {
      payload = {
        type: "detect",
        id,
        image: String(image),
        threshold: floor,
        dtype: this.dtype,
      };
    } else {
      return Promise.reject(new Error("No valid RGB pixel buffer or image URL provided."));
    }

    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, transfer, width: w, height: h, resolve, reject });
      this._pumpQueue();
    });
  }

  /** Terminate the worker and immediately reject every queued/in-flight/load promise. */
  dispose(reason = "YOLO26 Nano disposed") {
    this._teardownWorker(new Error(reason), { sendDispose: true });
  }
}

// ── EdgeTamStageClient (reuses ../edgetam-segmentation/worker.js) ────────────

export class EdgeTamStageClient {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = "wasm";
    this.dtypeLabel = "fp16 enc + fp32 dec";
    this.sizeMB = EDGETAM_WASM_SIZE_MB;
    this.gpu = null;
    this.requestedBackend = null;
    this._loadingBackend = null;
    this._loadId = 0;
    this._activeLoadId = null;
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
        if (msg.loadId != null && this._activeLoadId != null && msg.loadId !== this._activeLoadId) {
          break;
        }
        this.ready = true;
        this.device = msg.device || "wasm";
        this.dtypeLabel = msg.dtypeLabel || this.dtypeLabel;
        this.sizeMB = msg.sizeMB ?? this.sizeMB;
        this.gpu = msg.gpu || this.gpu;
        this.requestedBackend = this._loadingBackend || this.requestedBackend || "auto";
        this._loadingBackend = null;
        this._activeLoadId = null;
        const info = {
          device: this.device,
          dtypeLabel: this.dtypeLabel,
          sizeMB: this.sizeMB,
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
          ms: Number(msg.ms) || 0,
          device: msg.device || this.device,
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
          bestIndex: msg.bestIndex ?? 0,
          ms: Number(msg.ms) || 0,
          device: msg.device || this.device,
          dtypeLabel: msg.dtypeLabel || this.dtypeLabel,
        });
        this._pumpQueue();
        break;
      }
      case "error": {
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
        dtypeLabel: this.dtypeLabel,
        sizeMB: this.sizeMB,
        gpu: this.gpu,
      });
    }
    const worker = this._ensureWorker();
    const isSameInFlight = this._loadWaiters.length > 0 && this._loadingBackend === reqBackend;
    this.ready = false;
    if (isSameInFlight) {
      return new Promise((resolve, reject) => {
        this._loadWaiters.push({ resolve, reject, loadId: this._activeLoadId });
      });
    }
    if (this._loadWaiters.length > 0) {
      const stale = this._loadWaiters;
      this._loadWaiters = [];
      const supErr = new Error(`Load for "${this._loadingBackend}" superseded by "${reqBackend}"`);
      for (const w of stale) w.reject(supErr);
    }
    const loadId = ++this._loadId;
    this._activeLoadId = loadId;
    this._loadingBackend = reqBackend;
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject, loadId });
      worker.postMessage({ type: "load", backend: reqBackend, loadId });
    });
  }

  embed({ imageKey = null, rgb = null, width = 0, height = 0 } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Meta EdgeTAM is not initialised yet."));
    }
    const check = validateImageDimensions(width, height);
    if (!check.ok || !rgb) {
      return Promise.reject(new Error(check.error || "No valid RGB buffer for EdgeTAM embed."));
    }
    const id = ++this._id;
    const copy = new Uint8ClampedArray(rgb);
    const payload = {
      type: "embed",
      id,
      imageKey: imageKey ? String(imageKey) : null,
      rgb: copy,
      width: check.width,
      height: check.height,
    };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, transfer: [copy.buffer], resolve, reject });
      this._pumpQueue();
    });
  }

  segment({ points = [], box = null, colorRgb = CLASS_PALETTE[0], includeOverlays = true } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Meta EdgeTAM is not initialised yet."));
    }
    const id = ++this._id;
    const payload = {
      type: "segment",
      id,
      points: Array.isArray(points) ? points : [],
      box: box || null,
      colorRgb: Array.isArray(colorRgb) ? [...colorRgb] : [...CLASS_PALETTE[0]],
      includeOverlays: Boolean(includeOverlays),
    };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, transfer: [], resolve, reject });
      this._pumpQueue();
    });
  }

  dispose(reason = "Meta EdgeTAM disposed") {
    this._teardownWorker(new Error(reason), { sendDispose: true });
  }
}

// ── Live Webcam Lifecycle Guard (_startGen abort + pagehide track cleanup) ───

export function createCamGuard({
  getUserMedia = typeof navigator !== "undefined" && navigator.mediaDevices?.getUserMedia
    ? (constraints) => navigator.mediaDevices.getUserMedia(constraints)
    : null,
  win = typeof window !== "undefined" ? window : null,
} = {}) {
  let _startGen = 0;
  let activeStream = null;
  let activeVideo = null;

  function stopTracks(stream) {
    if (!stream || typeof stream.getTracks !== "function") return;
    for (const track of stream.getTracks()) {
      try {
        track.stop();
      } catch { /* ignore */ }
    }
  }

  function stop() {
    _startGen += 1;
    const prev = activeStream;
    activeStream = null;
    stopTracks(prev);
    if (activeVideo) {
      try {
        activeVideo.pause?.();
        activeVideo.srcObject = null;
      } catch { /* ignore */ }
      activeVideo = null;
    }
  }

  const onPageHide = () => stop();
  if (win && typeof win.addEventListener === "function") {
    win.addEventListener("pagehide", onPageHide);
  }

  async function start(
    videoEl,
    constraints = { video: { facingMode: "environment", width: { ideal: 640 }, height: { ideal: 480 } }, audio: false },
  ) {
    if (typeof getUserMedia !== "function") {
      throw new Error("Camera access (navigator.mediaDevices.getUserMedia) is unavailable in this browser.");
    }
    stop();
    const myGen = ++_startGen;
    const stream = await getUserMedia(constraints);
    // If stop(), pagehide, or another start() ran while permission was pending, immediately release tracks.
    if (myGen !== _startGen) {
      stopTracks(stream);
      return { aborted: true, stream: null };
    }
    activeStream = stream;
    activeVideo = videoEl || null;
    if (videoEl) {
      try {
        videoEl.srcObject = stream;
        if (typeof videoEl.play === "function") {
          await videoEl.play();
        }
      } catch (err) {
        stopTracks(stream);
        if (activeStream === stream) activeStream = null;
        if (activeVideo === videoEl) activeVideo = null;
        if (videoEl.srcObject === stream) {
          try {
            videoEl.pause?.();
            videoEl.srcObject = null;
          } catch { /* ignore */ }
        }
        if (myGen !== _startGen) {
          return { aborted: true, stream: null };
        }
        throw err;
      }
      if (myGen !== _startGen) {
        stopTracks(stream);
        if (activeStream === stream) activeStream = null;
        if (activeVideo === videoEl) activeVideo = null;
        if (videoEl.srcObject === stream) {
          try {
            videoEl.pause?.();
            videoEl.srcObject = null;
          } catch { /* ignore */ }
        }
        return { aborted: true, stream: null };
      }
    }
    return { aborted: false, stream };
  }

  function destroy() {
    stop();
    if (win && typeof win.removeEventListener === "function") {
      win.removeEventListener("pagehide", onPageHide);
    }
  }

  return {
    start,
    stop,
    destroy,
    get isActive() {
      return activeStream != null;
    },
    get startGen() {
      return _startGen;
    },
  };
}

// ── Media Path Resolution, Image/Video Prep & White-Flatten ──────────────────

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
 * Draw an HTMLImageElement or HTMLVideoElement onto an opaque white-flattened canvas
 * and extract packed RGB Uint8ClampedArray (with strict 0x0 guard).
 */
export function prepareRgbBufferFromSource(source, { maxEdge = INPUT_SIZE } = {}) {
  const natW = source?.videoWidth ?? source?.naturalWidth ?? source?.width ?? 0;
  const natH = source?.videoHeight ?? source?.naturalHeight ?? source?.height ?? 0;
  const check = validateImageDimensions(natW, natH);
  if (!check.ok) throw new Error(check.error);

  const { width, height } = computeBoundedDimensions(check.width, check.height, maxEdge);
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) throw new Error("2D canvas context unavailable.");

  ctx.fillStyle = "rgb(255, 255, 255)";
  ctx.fillRect(0, 0, width, height);
  ctx.drawImage(source, 0, 0, width, height);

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

// ── Exact Fitted-Rect Canvas Coordinate Mapping ──────────────────────────────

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

// ── Canvas Renderers (Zero Raw Hex) ──────────────────────────────────────────

export function closeOverlayBitmaps(overlays) {
  if (!Array.isArray(overlays)) return;
  for (const bmp of overlays) {
    try {
      bmp?.close?.();
    } catch { /* ignore */ }
  }
}

export function drawDetectionsCanvas(
  canvas,
  source,
  detections = [],
  {
    maxWidth = 960,
    maxHeight = 720,
    selectedIndex = -1,
    zone = null,
    draftZone = null,
    zoneTriggered = false,
    showLabels = true,
  } = {},
) {
  if (!canvas || !source) return null;
  const natW = source.videoWidth || source.naturalWidth || source.width || 0;
  const natH = source.videoHeight || source.naturalHeight || source.height || 0;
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
  ctx.drawImage(source, 0, 0, w, h);

  // Optional tripwire zone underlay
  const paintZone = (z, isDraft, triggered) => {
    if (!z) return;
    ctx.save();
    const stroke = isDraft
      ? "rgb(63, 53, 232)"
      : triggered
        ? "rgb(180, 35, 24)"
        : "rgb(14, 122, 95)";
    const fill = isDraft
      ? "rgba(63, 53, 232, 0.14)"
      : triggered
        ? "rgba(180, 35, 24, 0.22)"
        : "rgba(14, 122, 95, 0.14)";
    ctx.lineWidth = Math.max(2.5, Math.round(w / 210));
    ctx.strokeStyle = stroke;
    ctx.fillStyle = fill;
    ctx.setLineDash(isDraft ? [6, 5] : [10, 6]);

    if (z.type === "polygon" && Array.isArray(z.points) && z.points.length >= 3) {
      ctx.beginPath();
      ctx.moveTo(z.points[0].x * w, z.points[0].y * h);
      for (let i = 1; i < z.points.length; i++) {
        ctx.lineTo(z.points[i].x * w, z.points[i].y * h);
      }
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
    } else if (Number.isFinite(z.x1) && Number.isFinite(z.x2)) {
      const rx = z.x1 * w;
      const ry = z.y1 * h;
      const rw = (z.x2 - z.x1) * w;
      const rh = (z.y2 - z.y1) * h;
      ctx.fillRect(rx, ry, rw, rh);
      ctx.strokeRect(rx, ry, rw, rh);
    }
    ctx.restore();
  };

  if (zone) paintZone(zone, false, zoneTriggered);
  if (draftZone) paintZone(draftZone, true, false);

  const fontPx = Math.max(12, Math.min(18, Math.round(w / 48)));
  ctx.font = `600 ${fontPx}px system-ui, -apple-system, sans-serif`;
  ctx.textBaseline = "top";

  for (let i = 0; i < detections.length; i++) {
    const det = detections[i];
    if (!det?.normBox) continue;
    const [nx1, ny1, nx2, ny2] = det.normBox;
    const x1 = nx1 * w;
    const y1 = ny1 * h;
    const bw = Math.max(2, (nx2 - nx1) * w);
    const bh = Math.max(2, (ny2 - ny1) * h);
    const isSel = i === selectedIndex;
    const isTripHit = Boolean(det.inZone);
    const rgb = isTripHit ? [180, 35, 24] : det.rgb || CLASS_PALETTE[i % CLASS_PALETTE.length];

    ctx.save();
    ctx.lineWidth = isSel || isTripHit ? Math.max(3.5, Math.round(w / 180)) : Math.max(2, Math.round(w / 280));
    ctx.strokeStyle = rgbToCss(rgb, 1);
    ctx.fillStyle = rgbToCss(rgb, isSel ? 0.22 : isTripHit ? 0.16 : 0.08);
    ctx.fillRect(x1, y1, bw, bh);
    ctx.strokeRect(x1, y1, bw, bh);

    if (showLabels) {
      const pct = `${Math.round((det.score || 0) * 100)}%`;
      const tag = isTripHit ? `! ${det.label} ${pct}` : `${det.label} ${pct}`;
      const padX = 6;
      const padY = 3;
      const tw = ctx.measureText(tag).width + padX * 2;
      const th = fontPx + padY * 2;
      const lx = Math.max(0, Math.min(w - tw, x1));
      const ly = y1 - th >= 0 ? y1 - th : Math.min(h - th, y1 + 2);
      ctx.fillStyle = rgbToCss(rgb, 0.94);
      ctx.fillRect(lx, ly, tw, th);
      ctx.fillStyle = "rgb(255, 255, 255)";
      ctx.fillText(tag, lx + padX, ly + padY);
    }
    ctx.restore();
  }

  return { width: w, height: h };
}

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

  // Layer 1: EdgeTAM mask ImageBitmaps
  for (let i = 0; i < instances.length; i++) {
    const inst = instances[i];
    if (!inst?.overlay) continue;
    ctx.save();
    ctx.globalAlpha = selectedIndex >= 0 && selectedIndex !== i ? 0.25 : 0.92;
    ctx.drawImage(inst.overlay, 0, 0, w, h);
    ctx.restore();
  }

  // Layer 2: YOLO26n boxes & labels
  const fontPx = Math.max(12, Math.min(17, Math.round(w / 50)));
  ctx.font = `600 ${fontPx}px system-ui, -apple-system, sans-serif`;
  ctx.textBaseline = "top";

  for (let i = 0; i < instances.length; i++) {
    const inst = instances[i];
    if (!inst?.normBox) continue;
    const [nx1, ny1, nx2, ny2] = inst.normBox;
    const x1 = nx1 * w;
    const y1 = ny1 * h;
    const bw = Math.max(2, (nx2 - nx1) * w);
    const bh = Math.max(2, (ny2 - ny1) * h);
    const isSel = i === selectedIndex;
    const rgb = inst.rgb || CLASS_PALETTE[i % CLASS_PALETTE.length];

    ctx.save();
    if (showBoxes || isSel) {
      ctx.lineWidth = isSel ? Math.max(3.5, Math.round(w / 180)) : Math.max(2, Math.round(w / 280));
      ctx.strokeStyle = rgbToCss(rgb, 1);
      ctx.strokeRect(x1, y1, bw, bh);
    }
    if (showLabels) {
      const iouText = Number.isFinite(inst.iou) ? ` · IoU ${inst.iou.toFixed(2)}` : "";
      const tag = `#${i + 1} ${inst.label} ${Math.round((inst.score || 0) * 100)}%${iouText}`;
      const padX = 6;
      const padY = 3;
      const tw = ctx.measureText(tag).width + padX * 2;
      const th = fontPx + padY * 2;
      const lx = Math.max(0, Math.min(w - tw, x1));
      const ly = y1 - th >= 0 ? y1 - th : Math.min(h - th, y1 + 2);
      ctx.fillStyle = rgbToCss(rgb, 0.94);
      ctx.fillRect(lx, ly, tw, th);
      ctx.fillStyle = "rgb(255, 255, 255)";
      ctx.fillText(tag, lx + padX, ly + padY);
    }
    ctx.restore();
  }

  return { width: w, height: h };
}

// ── Tracked Downloads & Cooperative Main-Thread Yield ────────────────────────

const pendingDownloadUrls = new Set();

export function revokePendingDownloads() {
  for (const url of pendingDownloadUrls) {
    try {
      URL.revokeObjectURL(url);
    } catch { /* ignore */ }
  }
  pendingDownloadUrls.clear();
}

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
      pendingDownloadUrls.delete(url);
      try {
        URL.revokeObjectURL(url);
      } catch { /* ignore */ }
    }
  }, 60000);
}

export function canvasToPngBlob(canvas) {
  return new Promise((resolve, reject) => {
    if (!canvas || typeof canvas.toBlob !== "function") {
      reject(new Error("Canvas PNG export is unavailable."));
      return;
    }
    canvas.toBlob((blob) => {
      if (!blob) reject(new Error("Canvas failed to encode PNG."));
      else resolve(blob);
    }, "image/png");
  });
}

/**
 * Cooperative yield to keep INP responsive during batch photo rolls & multi-instance loops
 * (modern-web-guidance: break-up-long-tasks).
 */
export async function yieldToMain() {
  if (typeof globalThis !== "undefined" && typeof globalThis.scheduler?.yield === "function") {
    await globalThis.scheduler.yield();
  } else {
    await new Promise((resolve) => setTimeout(resolve, 0));
  }
}
