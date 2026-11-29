// Front-end lifecycle-safe Web Worker clients, white-flattened 0x0-guarded image/video prep,
// upload/drop/paste wiring (.mie-drop-overlay safe), createCamGuard() with videoEl.play() try/catch
// + _startGen + pagehide cleanup, exact fitted-rect canvas hit-testing, perturbation generator,
// crop extractor, and tracked Blob downloads.
//
// Stage 1: DfineNanoEngine (./worker.js, shared transformers.js 3.7.5, 4.48 MB WASM q8)
// Stage 2: TinyClipStageClient (reuses ../tinyclip-vit-8m-16-text-3m-yfcc15m/worker.js)
// DOM-only node construction (zero HTML string injection), zero raw hex colors.

import {
  CLASS_PALETTE,
  computeBoundedDimensions,
  DETECTION_FLOOR,
  DEVICE,
  DTYPE,
  flattenRgbaToWhiteRgb,
  getDtypeOption,
  INPUT_SIZE,
  Q8_SIZE_MB,
  rgbToCss,
  TINYCLIP_Q8_SIZE_MB,
  validateImageDimensions,
} from "./dfine-nano-core.mjs";

const DFINE_WORKER_URL = new URL("./worker.js", import.meta.url);
const TINYCLIP_WORKER_URL = new URL(
  "../tinyclip-vit-8m-16-text-3m-yfcc15m/worker.js",
  import.meta.url,
);

export function makeDisposeError(reason = "Released from memory") {
  const err = new Error(reason);
  err.isDisposed = true;
  return err;
}

/**
 * Cooperative yield to keep INP responsive during batch rolls and multi-crop loops
 * (modern-web-guidance: break-up-long-tasks).
 */
export async function yieldToMain() {
  if (typeof globalThis !== "undefined" && typeof globalThis.scheduler?.yield === "function") {
    await globalThis.scheduler.yield();
  } else {
    await new Promise((resolve) => setTimeout(resolve, 0));
  }
}

// ── DfineNanoEngine ──────────────────────────────────────────────────────────

export class DfineNanoEngine {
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
      ? this._workerFactory(DFINE_WORKER_URL)
      : new Worker(DFINE_WORKER_URL, { type: "module" });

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
      onFatal(new Error(e?.message || "D-FINE Nano COCO worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("D-FINE Nano COCO worker sent an unreadable message"));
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
          nanCount: Number(msg.nanCount) || 0,
          ms: Number(msg.ms) || 0,
          device: msg.device || this.device,
          dtype: msg.dtype || this.dtype,
          sizeMB: msg.sizeMB ?? this.sizeMB,
          floor: Number(msg.floor) || DETECTION_FLOOR,
          inputSize: Number(msg.inputSize) || INPUT_SIZE,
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
        const err = new Error(msg.message || "D-FINE Nano COCO worker error");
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
      const supErr = makeDisposeError(
        `Load for "${this._loadingDtype}" superseded by "${targetDtype}"`,
      );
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
   * Run D-FINE Nano COCO detection strictly FIFO-serialized.
   * Clones any provided RGB buffer before transferring so caller buffers stay intact.
   */
  detect({
    rgb = null,
    width = 0,
    height = 0,
    image = null,
    threshold = DETECTION_FLOOR,
    inputSize = INPUT_SIZE,
  } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("D-FINE Nano COCO is not initialised yet."));
    }
    const id = ++this._id;
    const floor = Math.max(0.05, Math.min(0.95, Number(threshold) || DETECTION_FLOOR));
    const reqSize = Number(inputSize) || INPUT_SIZE;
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
        inputSize: reqSize,
      };
      transfer = [copy.buffer];
    } else if (image) {
      payload = {
        type: "detect",
        id,
        image: String(image),
        threshold: floor,
        dtype: this.dtype,
        inputSize: reqSize,
      };
    } else {
      return Promise.reject(new Error("No valid RGB pixel buffer or image URL provided."));
    }

    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, transfer, width: w, height: h, resolve, reject });
      this._pumpQueue();
    });
  }

  /** Terminate the worker and immediately reject queued/in-flight/load promises with err.isDisposed = true. */
  dispose(reason = "D-FINE Nano COCO disposed") {
    this._teardownWorker(makeDisposeError(reason), { sendDispose: true });
  }
}

// ── TinyClipStageClient (reuses ../tinyclip-vit-8m-16-text-3m-yfcc15m/worker.js) ─

export class TinyClipStageClient {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = "wasm";
    this.dtype = "q8";
    this.sizeMB = TINYCLIP_Q8_SIZE_MB;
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
      ? this._workerFactory(TINYCLIP_WORKER_URL)
      : new Worker(TINYCLIP_WORKER_URL, { type: "module" });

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
      onFatal(new Error(e?.message || "TinyCLIP ViT-8M/16 worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("TinyCLIP ViT-8M/16 worker sent an unreadable message"));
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
    for (const waiter of this._loadWaiters.splice(0)) waiter.reject(err);
    for (const p of this._pending.values()) p.reject(err);
    this._pending.clear();
    this._inFlight = null;
    for (const q of this._queue.splice(0)) q.reject(err);
  }

  _pumpQueue() {
    while (this._inFlight == null && this._queue.length && this.worker && this.ready) {
      const job = this._queue.shift();
      this._inFlight = job.id;
      this._pending.set(job.id, job);
      try {
        if (job.transfer?.length) this.worker.postMessage(job.payload, job.transfer);
        else this.worker.postMessage(job.payload);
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
      if (msg.loadId != null && this._activeLoadId != null && msg.loadId !== this._activeLoadId) {
        return;
      }
      this.ready = true;
      this.device = msg.device || "wasm";
      this.dtype = msg.dtype || "q8";
      this.sizeMB = msg.sizeMB ?? TINYCLIP_Q8_SIZE_MB;
      this._activeLoadId = null;
      const info = { device: this.device, dtype: this.dtype, sizeMB: this.sizeMB };
      for (const w of this._loadWaiters.splice(0)) w.resolve(info);
      this._pumpQueue();
    } else if (msg.type === "result") {
      const job = this._pending.get(msg.id);
      if (!job) return;
      this._pending.delete(msg.id);
      if (this._inFlight === msg.id) this._inFlight = null;
      const labels = Array.isArray(msg.labels) ? msg.labels : [];
      const scores = Array.isArray(msg.scores) ? msg.scores : [];
      const cosines = Array.isArray(msg.cosines) ? msg.cosines : [];
      const logits = Array.isArray(msg.logits) ? msg.logits : [];
      const ranked = labels
        .map((label, i) => ({
          label,
          score: Number.isFinite(Number(scores[i])) ? Number(scores[i]) : 0,
          cosine: Number.isFinite(Number(cosines[i])) ? Number(cosines[i]) : null,
          logit: Number.isFinite(Number(logits[i])) ? Number(logits[i]) : null,
        }))
        .sort((a, b) => b.score - a.score);
      job.resolve({
        ranked,
        labels,
        scores,
        cosines,
        logits,
        nanCount: Number(msg.nanCount) || 0,
        ms: Number(msg.ms) || 0,
        device: msg.device || this.device,
        dtype: msg.dtype || this.dtype,
        sizeMB: msg.sizeMB ?? this.sizeMB,
      });
      this._pumpQueue();
    } else if (msg.type === "error") {
      if (
        msg.id == null &&
        msg.loadId != null &&
        this._activeLoadId != null &&
        msg.loadId !== this._activeLoadId
      ) {
        return;
      }
      const err = new Error(msg.message || "TinyCLIP ViT-8M/16 worker error");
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

  load(onProgress, { dtype = "q8" } = {}) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker && this.dtype === dtype) {
      return Promise.resolve({ device: this.device, dtype: this.dtype, sizeMB: this.sizeMB });
    }
    const worker = this._ensureWorker();
    if (this._loadWaiters.length > 0) {
      return new Promise((resolve, reject) => {
        this._loadWaiters.push({ resolve, reject, loadId: this._activeLoadId });
      });
    }
    const loadId = ++this._loadId;
    this._activeLoadId = loadId;
    this.ready = false;
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject, loadId });
      worker.postMessage({ type: "load", dtype, loadId });
    });
  }

  classify({
    rgb,
    width,
    height,
    labels = [],
    template = "a photo of {} object",
  } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("TinyCLIP ViT-8M/16 is not initialised yet."));
    }
    const cleanLabels = Array.isArray(labels)
      ? labels.map((l) => String(l ?? "").trim()).filter(Boolean)
      : [];
    if (!cleanLabels.length) {
      return Promise.reject(new Error("Enter at least one Stage 2 open-vocabulary prompt."));
    }
    const check = validateImageDimensions(width, height);
    if (!check.ok || !rgb) {
      return Promise.reject(new Error(check.error || "Invalid crop RGB buffer."));
    }
    const id = ++this._id;
    const copy = new Uint8ClampedArray(rgb);
    const payload = {
      type: "classify",
      id,
      rgb: copy,
      width: check.width,
      height: check.height,
      labels: cleanLabels,
      template,
      dtype: this.dtype,
    };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, transfer: [copy.buffer], resolve, reject });
      this._pumpQueue();
    });
  }

  dispose(reason = "TinyCLIP ViT-8M/16 disposed") {
    this._teardownWorker(makeDisposeError(reason), { sendDispose: true });
  }
}

// ── Live Webcam Lifecycle Guard (_startGen abort + play try/catch + pagehide) ─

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
    constraints = {
      video: { facingMode: "environment", width: { ideal: 640 }, height: { ideal: 480 } },
      audio: false,
    },
  ) {
    if (typeof getUserMedia !== "function") {
      throw new Error(
        "Camera access (navigator.mediaDevices.getUserMedia) is unavailable in this browser.",
      );
    }
    stop();
    const myGen = ++_startGen;
    const stream = await getUserMedia(constraints);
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

export function describeCameraError(err) {
  const name = err?.name || "";
  if (name === "NotAllowedError" || name === "PermissionDeniedError") {
    return "Camera permission was denied. Allow camera access or choose/drop a photo instead.";
  }
  if (name === "NotFoundError" || name === "DevicesNotFoundError") {
    return "No camera hardware was detected on this device. Upload or paste a photo instead.";
  }
  if (name === "NotReadableError" || name === "TrackStartError") {
    return "The camera is in use by another app or tab. Close it and retry.";
  }
  return `Camera unavailable: ${err?.message || err}`;
}

// ── Media Path Resolution & Image/Video/Crop Prep ────────────────────────────

const REPO_ROOT_MARKERS = ["/models/", "/media/", "/public/", "/showcases/"];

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

export function sourceDimensions(source) {
  if (!source) return { width: 0, height: 0 };
  if (source.videoWidth && source.videoHeight) {
    return { width: source.videoWidth, height: source.videoHeight };
  }
  if (source.naturalWidth && source.naturalHeight) {
    return { width: source.naturalWidth, height: source.naturalHeight };
  }
  return { width: source.width || 0, height: source.height || 0 };
}

export function loadImageElement(url) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.decoding = "async";
    img.onload = async () => {
      try {
        if (typeof img.decode === "function") await img.decode().catch(() => {});
      } catch { /* ignore */ }
      const check = validateImageDimensions(
        img.naturalWidth || img.width,
        img.naturalHeight || img.height,
      );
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

export function prepareRgbBufferFromSource(source, { maxEdge = INPUT_SIZE } = {}) {
  const nat = sourceDimensions(source);
  const check = validateImageDimensions(nat.width, nat.height);
  if (!check.ok) throw new Error(check.error);

  const { width, height } = computeBoundedDimensions(check.width, check.height, maxEdge);
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) throw new Error("2D canvas context unavailable.");

  ctx.fillStyle = "rgb(255 255 255)";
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
    toSource: check.width / width,
  };
}

export function snapshotVideoFrame(video) {
  const nat = sourceDimensions(video);
  const check = validateImageDimensions(nat.width, nat.height);
  if (!check.ok) {
    throw new Error("The camera has not delivered a video frame yet — try again in a moment.");
  }
  const canvas = document.createElement("canvas");
  canvas.width = check.width;
  canvas.height = check.height;
  const ctx = canvas.getContext("2d");
  if (!ctx) throw new Error("2D canvas context unavailable.");
  ctx.drawImage(video, 0, 0, check.width, check.height);
  return canvas;
}

export function preparePerturbedCanvas(
  source,
  perturbationId = "baseline",
  { maxEdge = 640 } = {},
) {
  const nat = sourceDimensions(source);
  const check = validateImageDimensions(nat.width, nat.height);
  if (!check.ok) throw new Error(check.error);

  const dims = computeBoundedDimensions(check.width, check.height, maxEdge);
  const canvas = document.createElement("canvas");
  canvas.width = dims.width;
  canvas.height = dims.height;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) throw new Error("2D canvas context unavailable.");

  ctx.save();
  ctx.fillStyle = "rgb(255 255 255)";
  ctx.fillRect(0, 0, dims.width, dims.height);

  if (perturbationId === "low-light") {
    ctx.filter = "brightness(42%) contrast(92%)";
    ctx.drawImage(source, 0, 0, dims.width, dims.height);
  } else if (perturbationId === "blur") {
    ctx.filter = "blur(3px)";
    ctx.drawImage(source, 0, 0, dims.width, dims.height);
  } else if (perturbationId === "hflip") {
    ctx.translate(dims.width, 0);
    ctx.scale(-1, 1);
    ctx.drawImage(source, 0, 0, dims.width, dims.height);
  } else if (perturbationId === "center-crop") {
    const cw = Math.max(1, Math.round(check.width * 0.6));
    const ch = Math.max(1, Math.round(check.height * 0.6));
    const cx = Math.round((check.width - cw) / 2);
    const cy = Math.round((check.height - ch) / 2);
    ctx.drawImage(source, cx, cy, cw, ch, 0, 0, dims.width, dims.height);
  } else {
    ctx.drawImage(source, 0, 0, dims.width, dims.height);
  }
  ctx.restore();

  const rgba = ctx.getImageData(0, 0, dims.width, dims.height).data;
  return {
    canvas,
    rgb: flattenRgbaToWhiteRgb(rgba, dims.width, dims.height),
    width: dims.width,
    height: dims.height,
    sourceWidth: check.width,
    sourceHeight: check.height,
  };
}

export function cropToRgb(source, box, { maxEdge = 448, padFrac = 0.06, withDataUrl = true } = {}) {
  const nat = sourceDimensions(source);
  const check = validateImageDimensions(nat.width, nat.height);
  if (!check.ok) throw new Error(check.error);

  const bw = Math.max(1, box.xmax - box.xmin);
  const bh = Math.max(1, box.ymax - box.ymin);
  const padX = bw * padFrac;
  const padY = bh * padFrac;

  const sx = Math.max(0, Math.floor(box.xmin - padX));
  const sy = Math.max(0, Math.floor(box.ymin - padY));
  const ex = Math.min(check.width, Math.ceil(box.xmax + padX));
  const ey = Math.min(check.height, Math.ceil(box.ymax + padY));
  const sw = Math.max(1, ex - sx);
  const sh = Math.max(1, ey - sy);

  const dims = computeBoundedDimensions(sw, sh, maxEdge);
  const canvas = document.createElement("canvas");
  canvas.width = dims.width;
  canvas.height = dims.height;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) throw new Error("2D canvas context unavailable.");
  ctx.fillStyle = "rgb(255 255 255)";
  ctx.fillRect(0, 0, dims.width, dims.height);
  ctx.drawImage(source, sx, sy, sw, sh, 0, 0, dims.width, dims.height);
  const rgba = ctx.getImageData(0, 0, dims.width, dims.height).data;
  return {
    rgb: flattenRgbaToWhiteRgb(rgba, dims.width, dims.height),
    width: dims.width,
    height: dims.height,
    cropRect: { x: sx, y: sy, width: sw, height: sh },
    dataUrl: withDataUrl ? canvas.toDataURL("image/jpeg", 0.86) : null,
  };
}

export function extractCropDataUrl(source, normBox, { size = 112 } = {}) {
  if (!source || !Array.isArray(normBox) || normBox.length !== 4) return null;
  const nat = sourceDimensions(source);
  const check = validateImageDimensions(nat.width, nat.height);
  if (!check.ok) return null;

  const [nx1, ny1, nx2, ny2] = normBox;
  const sx = Math.max(0, Math.floor(nx1 * check.width));
  const sy = Math.max(0, Math.floor(ny1 * check.height));
  const sw = Math.max(1, Math.min(check.width - sx, Math.ceil((nx2 - nx1) * check.width)));
  const sh = Math.max(1, Math.min(check.height - sy, Math.ceil((ny2 - ny1) * check.height)));

  const canvas = document.createElement("canvas");
  const scale = Math.min(size / sw, size / sh, 1);
  canvas.width = Math.max(24, Math.round(sw * scale));
  canvas.height = Math.max(24, Math.round(sh * scale));
  const ctx = canvas.getContext("2d");
  if (!ctx) return null;
  ctx.fillStyle = "rgb(255 255 255)";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(source, sx, sy, sw, sh, 0, 0, canvas.width, canvas.height);
  return canvas.toDataURL("image/jpeg", 0.84);
}

// ── Upload / Drop / Paste Wiring (.mie-drop-overlay safe) ────────────────────

function isEditableTarget(el) {
  if (!el) return false;
  if (el.isContentEditable) return true;
  const tag = el.tagName;
  return (
    tag === "TEXTAREA" ||
    (tag === "INPUT" && el.type !== "file" && el.type !== "range" && el.type !== "checkbox")
  );
}

export function wireImageInput({
  input,
  dropZone = null,
  onFiles,
  onReject = null,
  multiple = false,
  isLocked = () => false,
  doc = typeof document !== "undefined" ? document : null,
  win = typeof window !== "undefined" ? window : null,
}) {
  const deliver = (files, source) => {
    if (isLocked()) return false;
    const all = [...(files || [])];
    const valid = all.filter((f) => !f.type || f.type.startsWith("image/"));
    if (!valid.length && all.length && source !== "paste") {
      onReject?.(
        `"${all[0].name || "file"}" is ${
          all[0].type || "not an image"
        } — choose a PNG, JPEG, or WebP photo.`,
      );
      return false;
    }
    if (!valid.length) return false;
    onFiles(multiple ? valid : valid.slice(0, 1), source);
    return true;
  };

  const onChange = () => {
    const files = [...(input.files || [])];
    input.value = "";
    deliver(files, "upload");
  };
  const onDragOver = (e) => {
    e.preventDefault();
    if (!isLocked()) dropZone?.classList.add("is-drag");
  };
  const clearDrag = () => dropZone?.classList.remove("is-drag");
  const onDrop = (e) => {
    // Call preventDefault() WITHOUT stopPropagation() so .mie-drop-overlay dismisses on window drop.
    e.preventDefault();
    clearDrag();
    deliver(e.dataTransfer?.files, "drop");
  };
  const onPaste = (e) => {
    if (
      e.defaultPrevented ||
      isEditableTarget(e.target) ||
      isEditableTarget(doc?.activeElement) ||
      input.disabled ||
      isLocked()
    ) {
      return;
    }
    const files = [...(e.clipboardData?.items || [])]
      .filter((it) => it.kind === "file" && it.type.startsWith("image/"))
      .map((it) => it.getAsFile())
      .filter(Boolean);
    if (files.length && deliver(files, "paste")) {
      e.preventDefault();
    }
  };

  input.addEventListener("change", onChange);
  if (dropZone) {
    dropZone.addEventListener("dragenter", onDragOver);
    dropZone.addEventListener("dragover", onDragOver);
    dropZone.addEventListener("dragleave", clearDrag);
    dropZone.addEventListener("drop", onDrop);
  }
  const pasteTarget = win || doc;
  win?.addEventListener?.("drop", clearDrag, true);
  win?.addEventListener?.("dragend", clearDrag, true);
  pasteTarget?.addEventListener?.("paste", onPaste);

  return () => {
    input.removeEventListener("change", onChange);
    win?.removeEventListener?.("drop", clearDrag, true);
    win?.removeEventListener?.("dragend", clearDrag, true);
    pasteTarget?.removeEventListener?.("paste", onPaste);
    if (dropZone) {
      dropZone.removeEventListener("dragenter", onDragOver);
      dropZone.removeEventListener("dragover", onDragOver);
      dropZone.removeEventListener("dragleave", clearDrag);
      dropZone.removeEventListener("drop", onDrop);
    }
  };
}

// ── Exact Fitted-Rect Canvas Coordinate Mapping & Hit-Testing ────────────────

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

/** Return the index of the smallest bounding box enclosing normalized point { x, y }, or -1. */
export function findBoxAtNormPoint(detections, pt) {
  if (!Array.isArray(detections) || !pt) return -1;
  let bestIdx = -1;
  let bestArea = Infinity;
  for (let i = 0; i < detections.length; i += 1) {
    const nb = detections[i]?.normBox;
    if (!Array.isArray(nb) || nb.length !== 4) continue;
    const [x1, y1, x2, y2] = nb;
    if (pt.x >= x1 && pt.x <= x2 && pt.y >= y1 && pt.y <= y2) {
      const area = (x2 - x1) * (y2 - y1);
      if (area < bestArea) {
        bestArea = area;
        bestIdx = i;
      }
    }
  }
  return bestIdx;
}

// ── Canvas Renderers (Zero Raw Hex) ──────────────────────────────────────────

export function drawDetectionsCanvas(
  canvas,
  source,
  detections = [],
  {
    maxWidth = 960,
    maxHeight = 720,
    selectedIndex = -1,
    hoveredIndex = -1,
    showLabels = true,
    activeClass = "",
  } = {},
) {
  if (!canvas || !source) return null;
  const nat = sourceDimensions(source);
  const check = validateImageDimensions(nat.width, nat.height);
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

  ctx.fillStyle = "rgb(255 255 255)";
  ctx.fillRect(0, 0, w, h);
  ctx.drawImage(source, 0, 0, w, h);

  const fontPx = Math.max(12, Math.min(18, Math.round(w / 48)));
  ctx.font = `600 ${fontPx}px system-ui, -apple-system, sans-serif`;
  ctx.textBaseline = "top";

  for (let i = 0; i < detections.length; i += 1) {
    const det = detections[i];
    if (!det?.normBox) continue;
    const [nx1, ny1, nx2, ny2] = det.normBox;
    const x1 = nx1 * w;
    const y1 = ny1 * h;
    const bw = Math.max(2, (nx2 - nx1) * w);
    const bh = Math.max(2, (ny2 - ny1) * h);
    const isSel = i === selectedIndex;
    const isHov = i === hoveredIndex;
    const dimmed = Boolean(activeClass) && det.label !== activeClass && !isSel && !isHov;
    const rgb = det.rgb || CLASS_PALETTE[i % CLASS_PALETTE.length];

    ctx.save();
    if (dimmed) ctx.globalAlpha = 0.22;
    ctx.lineWidth = isSel || isHov
      ? Math.max(3.5, Math.round(w / 175))
      : Math.max(2, Math.round(w / 280));
    ctx.strokeStyle = rgbToCss(rgb, 1);
    ctx.fillStyle = rgbToCss(rgb, isSel ? 0.24 : isHov ? 0.18 : 0.08);
    ctx.fillRect(x1, y1, bw, bh);
    ctx.strokeRect(x1, y1, bw, bh);

    if (showLabels) {
      const pct = `${Math.round((det.score || 0) * 100)}%`;
      const tag = det.clipTop1 ? `#${i + 1} ${det.label} → ${det.clipTop1}` : `${det.label} ${pct}`;
      const padX = 6;
      const padY = 3;
      const tw = ctx.measureText(tag).width + padX * 2;
      const th = fontPx + padY * 2;
      const lx = Math.max(0, Math.min(w - tw, x1));
      const ly = y1 - th >= 0 ? y1 - th : Math.min(h - th, y1 + 2);
      ctx.fillStyle = rgbToCss(rgb, isSel || isHov ? 0.98 : 0.92);
      ctx.fillRect(lx, ly, tw, th);
      ctx.fillStyle = "rgb(255 255 255)";
      ctx.fillText(tag, lx + padX, ly + padY);
    }
    ctx.restore();
  }

  return { width: w, height: h };
}

// ── Tracked Blob Downloads & PNG Export ──────────────────────────────────────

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
