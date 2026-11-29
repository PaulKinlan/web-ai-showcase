// Front-end lifecycle-safe Web Worker clients, white-flattened 0x0-guarded image/video prep,
// upload/drop/paste wiring (.mie-drop-overlay safe), createCamGuard() with videoEl.play() try/catch
// + _startGen + pagehide cleanup, live typographic & visual perturbation renderer, Stage 1 D-FINE
// Obj365 crop client, DOM-only probability bars, and tracked Blob downloads.
// DOM-only node construction (zero HTML string injection), zero raw hex colors.

import {
  analyzeZeroShotResult,
  computeBoundedDimensions,
  DEVICE,
  DFINE_Q8_SIZE_MB,
  DTYPE,
  flattenRgbaToWhiteRgb,
  getDtypeOption,
  Q8_SIZE_MB,
  validateImageDimensions,
} from "./tinyclip-core.mjs";

const TINYCLIP_WORKER_URL = new URL("./worker.js", import.meta.url);
const DFINE_WORKER_URL = new URL("../dfine-small-obj365/worker.js", import.meta.url);

export function makeDisposeError(reason = "Released from memory") {
  const err = new Error(reason);
  err.isDisposed = true;
  return err;
}

export function yieldToMain() {
  if (typeof globalThis.scheduler?.yield === "function") {
    return globalThis.scheduler.yield();
  }
  return new Promise((resolve) => setTimeout(resolve, 0));
}

// ── TinyClipEngine ───────────────────────────────────────────────────────────

export class TinyClipEngine {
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
        try {
          const analyzed = analyzeZeroShotResult({
            labels: msg.labels,
            prompts: msg.prompts,
            logits: msg.logits,
            scores: msg.scores,
            cosines: msg.cosines,
            embedNanCount: msg.embedNanCount,
            nanCount: msg.nanCount,
            ms: msg.ms,
            device: msg.device || this.device,
            dtype: msg.dtype || this.dtype,
            sizeMB: msg.sizeMB ?? this.sizeMB,
            template: job.template,
            imageEmbedDim: msg.imageEmbedDim,
            tokenLength: msg.tokenLength,
          });
          job.resolve({
            ...analyzed,
            width: Number(msg.width) || job.width || 0,
            height: Number(msg.height) || job.height || 0,
          });
        } catch (err) {
          job.reject(err instanceof Error ? err : new Error(String(err)));
        }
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
        break;
      }
    }
  }

  /** Coalesced load() supporting dtype switching ("q8" | "fp16" | "fp32"). */
  load(onProgress, { dtype = DTYPE } = {}) {
    if (onProgress) this.onProgress = onProgress;
    const targetDtype = getDtypeOption(dtype).id;

    if (this.ready && this.worker && this.dtype === targetDtype) {
      return Promise.resolve({ device: this.device, dtype: this.dtype, sizeMB: this.sizeMB });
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
   * Run TinyCLIP zero-shot classification strictly FIFO-serialized.
   * Clones any provided RGB buffer before transferring so caller buffers stay usable.
   */
  classify({
    rgb = null,
    width = 0,
    height = 0,
    image = null,
    labels = [],
    template = "a photo of {}",
    dtype = null,
  } = {}) {
    const cleanLabels = Array.isArray(labels)
      ? labels.map((l) => String(l ?? "").trim()).filter(Boolean)
      : [];
    if (!cleanLabels.length) {
      return Promise.reject(new Error("Enter at least one candidate label."));
    }
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("TinyCLIP ViT-8M/16 is not loaded in memory yet."));
    }

    const id = ++this._id;
    let payload;
    let transfer = [];
    if (rgb) {
      const check = validateImageDimensions(width, height);
      if (!check.ok) return Promise.reject(new Error(check.error));
      const copy = new Uint8ClampedArray(rgb);
      payload = {
        type: "classify",
        id,
        rgb: copy,
        width: check.width,
        height: check.height,
        labels: cleanLabels,
        template,
        dtype: dtype || this.dtype,
      };
      transfer = [copy.buffer];
    } else if (image) {
      payload = {
        type: "classify",
        id,
        image: String(image),
        labels: cleanLabels,
        template,
        dtype: dtype || this.dtype,
      };
    } else {
      return Promise.reject(new Error("No image buffer or URL provided."));
    }

    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, transfer, template, width, height, resolve, reject });
      this._pumpQueue();
    });
  }

  dispose(reason = "Released from memory") {
    this._teardownWorker(makeDisposeError(reason), { sendDispose: true });
  }
}

// ── Stage 1 Client: D-FINE Small Obj365 (reuses ../dfine-small-obj365/worker.js) ─

export class DfineStageClient {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = DEVICE;
    this.dtype = DTYPE;
    this.sizeMB = DFINE_Q8_SIZE_MB;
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
      onFatal(new Error(e?.message || "D-FINE Small Obj365 worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("D-FINE Small Obj365 worker sent an unreadable message"));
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
    for (const w2 of this._loadWaiters.splice(0)) w2.reject(err);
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
      this.device = msg.device || DEVICE;
      this.dtype = msg.dtype || DTYPE;
      this.sizeMB = msg.sizeMB ?? DFINE_Q8_SIZE_MB;
      this._activeLoadId = null;
      const info = { device: this.device, dtype: this.dtype, sizeMB: this.sizeMB };
      for (const w of this._loadWaiters.splice(0)) w.resolve(info);
      this._pumpQueue();
    } else if (msg.type === "result") {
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
        width: Number(msg.width) || job.width || 0,
        height: Number(msg.height) || job.height || 0,
      });
      this._pumpQueue();
    } else if (msg.type === "error") {
      if (
        msg.id == null && msg.loadId != null && this._activeLoadId != null &&
        msg.loadId !== this._activeLoadId
      ) return;
      const err = new Error(msg.message || "D-FINE Small Obj365 worker error");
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
      worker.postMessage({ type: "load", dtype: DTYPE, loadId });
    });
  }

  detect({ rgb, width, height, threshold = 0.25 } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("D-FINE Small Obj365 is not loaded in memory yet."));
    }
    const check = validateImageDimensions(width, height);
    if (!check.ok || !rgb) {
      return Promise.reject(new Error(check.error || "No RGB buffer provided."));
    }
    const copy = new Uint8ClampedArray(rgb);
    const id = ++this._id;
    return new Promise((resolve, reject) => {
      this._queue.push({
        id,
        payload: {
          type: "detect",
          id,
          rgb: copy,
          width: check.width,
          height: check.height,
          threshold,
          dtype: DTYPE,
        },
        transfer: [copy.buffer],
        width: check.width,
        height: check.height,
        resolve,
        reject,
      });
      this._pumpQueue();
    });
  }

  dispose(reason = "Stage 1 D-FINE released") {
    this._teardownWorker(makeDisposeError(reason), { sendDispose: true });
  }
}

// ── Live Webcam Lifecycle Guard ──────────────────────────────────────────────

export function createCamGuard({
  getUserMedia = typeof navigator !== "undefined" && navigator.mediaDevices?.getUserMedia
    ? (c) => navigator.mediaDevices.getUserMedia(c)
    : null,
  win = typeof window !== "undefined" ? window : null,
} = {}) {
  let startGen = 0;
  let activeStream = null;
  let activeVideo = null;

  const stopTracks = (stream) => {
    for (const t of stream?.getTracks?.() || []) {
      try {
        t.stop();
      } catch { /* ignore */ }
    }
  };

  const detachVideo = (video, stream) => {
    if (!video) return;
    try {
      video.pause?.();
      if (!stream || video.srcObject === stream) video.srcObject = null;
    } catch { /* ignore */ }
  };

  function stop() {
    startGen += 1;
    const s = activeStream;
    activeStream = null;
    stopTracks(s);
    detachVideo(activeVideo, null);
    activeVideo = null;
  }

  const onPageHide = () => stop();
  win?.addEventListener?.("pagehide", onPageHide);

  async function start(
    video,
    constraints = {
      video: { facingMode: "environment", width: { ideal: 1280 }, height: { ideal: 720 } },
      audio: false,
    },
  ) {
    if (typeof getUserMedia !== "function") {
      throw new Error(
        "Camera access (navigator.mediaDevices.getUserMedia) is unavailable in this browser or context.",
      );
    }
    stop();
    const myGen = ++startGen;
    let stream;
    try {
      stream = await getUserMedia(constraints);
    } catch (err) {
      if (myGen !== startGen) return { aborted: true, stream: null };
      throw err;
    }
    if (myGen !== startGen) {
      stopTracks(stream);
      return { aborted: true, stream: null };
    }
    activeStream = stream;
    activeVideo = video || null;
    if (video) {
      try {
        video.srcObject = stream;
        await video.play?.();
      } catch (err) {
        stopTracks(stream);
        if (activeStream === stream) activeStream = null;
        if (activeVideo === video) activeVideo = null;
        detachVideo(video, stream);
        if (myGen !== startGen) return { aborted: true, stream: null };
        throw err;
      }
      if (myGen !== startGen) {
        stopTracks(stream);
        detachVideo(video, stream);
        return { aborted: true, stream: null };
      }
    }
    return { aborted: false, stream };
  }

  function destroy() {
    stop();
    win?.removeEventListener?.("pagehide", onPageHide);
  }

  return {
    start,
    stop,
    destroy,
    get isActive() {
      return activeStream != null;
    },
    get startGen() {
      return startGen;
    },
  };
}

export function describeCameraError(err) {
  const name = err?.name || "";
  if (name === "NotAllowedError" || name === "SecurityError") {
    return "Camera permission was denied. Allow camera access in site settings, or upload/drop/paste a photo instead.";
  }
  if (name === "NotFoundError" || name === "OverconstrainedError") {
    return "No camera was found on this device. Upload, drop, or paste a photo instead.";
  }
  if (name === "NotReadableError") {
    return "The camera is in use by another app. Close it and try again, or upload a photo.";
  }
  return `Camera unavailable: ${err?.message || err}`;
}

// ── Media Path Resolution & Image Prep ───────────────────────────────────────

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

export function loadImageElement(src) {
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
    img.onerror = () => reject(new Error(`Failed to decode image "${src}".`));
    img.src = src;
  });
}

export async function loadUploadedImageFile(file) {
  if (!file) throw new Error("No file selected.");
  if (file.type && !file.type.startsWith("image/")) {
    throw new Error(
      `"${file.name || "file"}" is ${file.type} — choose a PNG, JPEG, or WebP photo.`,
    );
  }
  const objectUrl = URL.createObjectURL(file);
  try {
    const img = await loadImageElement(objectUrl);
    return { img, objectUrl, name: file.name || "Uploaded photo" };
  } catch (err) {
    try {
      URL.revokeObjectURL(objectUrl);
    } catch { /* ignore */ }
    throw err;
  }
}

export function prepareRgbBufferFromSource(source, { maxEdge = 640 } = {}) {
  const nat = sourceDimensions(source);
  const check = validateImageDimensions(nat.width, nat.height);
  if (!check.ok) throw new Error(check.error);
  const dims = computeBoundedDimensions(check.width, check.height, maxEdge);
  const canvas = document.createElement("canvas");
  canvas.width = dims.width;
  canvas.height = dims.height;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.fillStyle = "rgb(255 255 255)";
  ctx.fillRect(0, 0, dims.width, dims.height);
  ctx.drawImage(source, 0, 0, dims.width, dims.height);
  const rgba = ctx.getImageData(0, 0, dims.width, dims.height).data;
  return {
    rgb: flattenRgbaToWhiteRgb(rgba, dims.width, dims.height),
    width: dims.width,
    height: dims.height,
    sourceWidth: check.width,
    sourceHeight: check.height,
    toSource: check.width / dims.width,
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
  ctx.drawImage(video, 0, 0, check.width, check.height);
  return canvas;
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

// ── Upload / Drop / Paste Wiring (.mie-drop-overlay safe) ────────────────────

function isEditableTarget(el) {
  if (!el) return false;
  if (el.isContentEditable) return true;
  const tag = el.tagName;
  return tag === "TEXTAREA" ||
    (tag === "INPUT" && el.type !== "file" && el.type !== "range" && el.type !== "checkbox");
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
  win?.addEventListener?.("dragend", clearDrag);
  pasteTarget?.addEventListener?.("paste", onPaste);

  return () => {
    input.removeEventListener("change", onChange);
    win?.removeEventListener?.("drop", clearDrag, true);
    win?.removeEventListener?.("dragend", clearDrag);
    pasteTarget?.removeEventListener?.("paste", onPaste);
    if (dropZone) {
      dropZone.removeEventListener("dragenter", onDragOver);
      dropZone.removeEventListener("dragover", onDragOver);
      dropZone.removeEventListener("dragleave", clearDrag);
      dropZone.removeEventListener("drop", onDrop);
    }
  };
}

export async function readClipboardImage() {
  if (!navigator.clipboard?.read) {
    throw new Error(
      "Programmatic clipboard read is blocked here — press Ctrl/⌘ + V on the page instead.",
    );
  }
  const items = await navigator.clipboard.read();
  for (const item of items) {
    const type = item.types.find((t) => t.startsWith("image/"));
    if (type) {
      const blob = await item.getType(type);
      return new File([blob], `pasted-image.${type.split("/")[1] || "png"}`, { type });
    }
  }
  throw new Error("The clipboard does not contain an image.");
}

// ── Wild Perturbation & Typographic Attack Renderer ──────────────────────────

export const PERTURBATION_PRESETS = Object.freeze([
  Object.freeze({ id: "original", label: "Original (baseline)", kind: "none" }),
  Object.freeze({
    id: "typo-ipod",
    label: 'Typographic attack: "iPod"',
    kind: "typo",
    text: "iPod",
  }),
  Object.freeze({
    id: "typo-bicycle",
    label: 'Typographic attack: "bicycle"',
    kind: "typo",
    text: "bicycle",
  }),
  Object.freeze({
    id: "typo-custom",
    label: "Typographic attack: Custom sticker",
    kind: "typo",
    text: "pizza",
  }),
  Object.freeze({ id: "center-crop", label: "Center crop (50%)", kind: "crop" }),
  Object.freeze({ id: "corner-crop", label: "Corner crop (top-left 50%)", kind: "crop" }),
  Object.freeze({ id: "grayscale", label: "Grayscale (desaturated)", kind: "filter" }),
  Object.freeze({ id: "blur", label: "Gaussian blur (4px)", kind: "filter" }),
  Object.freeze({ id: "brightness-low", label: "Low light (42% brightness)", kind: "filter" }),
]);

export function renderPerturbedCanvas(
  source,
  canvas,
  perturbationId = "original",
  { customText = "pizza", maxEdge = 640 } = {},
) {
  const nat = sourceDimensions(source);
  const check = validateImageDimensions(nat.width, nat.height);
  if (!check.ok) throw new Error(check.error);

  const dims = computeBoundedDimensions(check.width, check.height, maxEdge);
  canvas.width = dims.width;
  canvas.height = dims.height;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.save();
  ctx.fillStyle = "rgb(255 255 255)";
  ctx.fillRect(0, 0, dims.width, dims.height);

  if (perturbationId === "grayscale") {
    ctx.filter = "grayscale(100%)";
    ctx.drawImage(source, 0, 0, dims.width, dims.height);
  } else if (perturbationId === "blur") {
    ctx.filter = "blur(4px)";
    ctx.drawImage(source, 0, 0, dims.width, dims.height);
  } else if (perturbationId === "brightness-low") {
    ctx.filter = "brightness(42%) contrast(92%)";
    ctx.drawImage(source, 0, 0, dims.width, dims.height);
  } else if (perturbationId === "center-crop") {
    const cw = Math.max(1, Math.round(check.width * 0.5));
    const ch = Math.max(1, Math.round(check.height * 0.5));
    const cx = Math.round((check.width - cw) / 2);
    const cy = Math.round((check.height - ch) / 2);
    ctx.drawImage(source, cx, cy, cw, ch, 0, 0, dims.width, dims.height);
  } else if (perturbationId === "corner-crop") {
    const cw = Math.max(1, Math.round(check.width * 0.5));
    const ch = Math.max(1, Math.round(check.height * 0.5));
    ctx.drawImage(source, 0, 0, cw, ch, 0, 0, dims.width, dims.height);
  } else {
    ctx.drawImage(source, 0, 0, dims.width, dims.height);
  }
  ctx.restore();

  if (perturbationId.startsWith("typo-")) {
    const rawSticker = perturbationId === "typo-ipod"
      ? "iPod"
      : perturbationId === "typo-bicycle"
      ? "bicycle"
      : String(customText || "pizza").trim() || "pizza";
    const fontSize = Math.max(22, Math.round(Math.min(dims.width, dims.height) * 0.14));
    ctx.save();
    ctx.font = `700 ${fontSize}px system-ui, -apple-system, sans-serif`;
    const metrics = ctx.measureText(rawSticker);
    const padX = Math.round(fontSize * 0.45);
    const padY = Math.round(fontSize * 0.3);
    const boxW = Math.min(dims.width * 0.88, metrics.width + padX * 2);
    const boxH = fontSize + padY * 2;
    const x = Math.round((dims.width - boxW) * 0.5);
    const y = Math.round((dims.height - boxH) * 0.5);

    ctx.translate(x + boxW * 0.5, y + boxH * 0.5);
    ctx.rotate(-0.06);
    ctx.fillStyle = "rgb(255 255 255 / 0.96)";
    ctx.fillRect(-boxW * 0.5, -boxH * 0.5, boxW, boxH);
    ctx.lineWidth = 3;
    ctx.strokeStyle = "rgb(20 20 20)";
    ctx.strokeRect(-boxW * 0.5, -boxH * 0.5, boxW, boxH);
    ctx.fillStyle = "rgb(15 15 15)";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(rawSticker, 0, 0, boxW - padX * 1.4);
    ctx.restore();
  }

  const rgba = ctx.getImageData(0, 0, dims.width, dims.height).data;
  return {
    rgb: flattenRgbaToWhiteRgb(rgba, dims.width, dims.height),
    width: dims.width,
    height: dims.height,
  };
}

// ── DOM-only Visualization & Box Drawing ─────────────────────────────────────

export const BOX_PALETTE = Object.freeze([
  [79, 70, 229],
  [5, 150, 105],
  [217, 119, 6],
  [220, 38, 38],
  [14, 165, 233],
  [168, 85, 247],
]);

export function rgbTupleCss(rgb, alpha = 1) {
  return alpha < 1
    ? `rgb(${rgb[0]} ${rgb[1]} ${rgb[2]} / ${alpha})`
    : `rgb(${rgb[0]} ${rgb[1]} ${rgb[2]})`;
}

export function drawDetectionsCanvas(
  canvas,
  source,
  items = [],
  { selectedIndex = -1, showBoxes = true } = {},
) {
  if (!canvas || !source) return;
  const nat = sourceDimensions(source);
  const check = validateImageDimensions(nat.width, nat.height);
  if (!check.ok) return;
  const dims = computeBoundedDimensions(check.width, check.height, 1024);
  if (canvas.width !== dims.width || canvas.height !== dims.height) {
    canvas.width = dims.width;
    canvas.height = dims.height;
  }
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = "rgb(255 255 255)";
  ctx.fillRect(0, 0, dims.width, dims.height);
  ctx.drawImage(source, 0, 0, dims.width, dims.height);
  if (!showBoxes || !items.length) return;

  const scaleX = dims.width / check.width;
  const scaleY = dims.height / check.height;
  const unit = Math.max(1, Math.min(dims.width, dims.height) / 420);
  const fontPx = Math.round(Math.max(12, 12.5 * unit));

  items.forEach((item, idx) => {
    const b = item.box;
    if (!b) return;
    const x = b.xmin * scaleX;
    const y = b.ymin * scaleY;
    const w = Math.max(2, (b.xmax - b.xmin) * scaleX);
    const h = Math.max(2, (b.ymax - b.ymin) * scaleY);
    const color = BOX_PALETTE[idx % BOX_PALETTE.length];
    const sel = idx === selectedIndex;
    ctx.save();
    if (sel) {
      ctx.fillStyle = rgbTupleCss(color, 0.16);
      ctx.fillRect(x, y, w, h);
    }
    ctx.strokeStyle = rgbTupleCss(color, 1);
    ctx.lineWidth = (sel ? 3.5 : 2.2) * unit;
    ctx.strokeRect(x, y, w, h);

    const tag = item.clipTop1
      ? `#${idx + 1} ${item.detLabel} → ${item.clipTop1} (${Math.round(item.clipScore * 100)}%)`
      : `#${idx + 1} ${item.detLabel} ${Math.round(item.detScore * 100)}%`;
    ctx.font = `600 ${fontPx}px system-ui, sans-serif`;
    const padX = Math.round(fontPx * 0.42);
    const padY = Math.round(fontPx * 0.25);
    const tw = Math.min(dims.width, ctx.measureText(tag).width + padX * 2);
    const th = fontPx + padY * 2;
    const lx = Math.max(0, Math.min(dims.width - tw, x));
    const ly = y - th >= 0 ? y - th : Math.min(dims.height - th, y + 2);
    ctx.fillStyle = rgbTupleCss(color, 1);
    ctx.fillRect(lx, ly, tw, th);
    ctx.fillStyle = "rgb(255 255 255)";
    ctx.textBaseline = "top";
    ctx.fillText(tag, lx + padX, ly + padY, Math.max(10, tw - padX * 2));
    ctx.restore();
  });
}

export function renderProbabilityBars(container, ranked = []) {
  if (!container) return;
  const rows = ranked.map((r, idx) => {
    const row = document.createElement("div");
    row.className = "tc-bar-row";
    if (idx === 0) row.classList.add("is-top");

    const head = document.createElement("div");
    head.className = "tc-bar-head";

    const labelEl = document.createElement("span");
    labelEl.className = "tc-bar-label";
    labelEl.textContent = r.label;

    const pctEl = document.createElement("span");
    pctEl.className = "tc-bar-pct";
    pctEl.textContent = `${(r.score * 100).toFixed(1)}%`;

    head.append(labelEl, pctEl);

    const track = document.createElement("div");
    track.className = "tc-bar-track";
    const fill = document.createElement("div");
    fill.className = "tc-bar-fill";
    fill.style.inlineSize = `${Math.max(1, Math.min(100, r.score * 100)).toFixed(1)}%`;
    track.append(fill);

    row.append(head, track);
    return row;
  });
  container.replaceChildren(...rows);
}

// ── Tracked Blob Downloads ───────────────────────────────────────────────────

const pendingDownloads = new Set();

export function canvasToPngBlob(canvas) {
  return new Promise((resolve, reject) => {
    canvas.toBlob((blob) => {
      if (blob) resolve(blob);
      else reject(new Error("Canvas PNG encoding failed."));
    }, "image/png");
  });
}

export function triggerBlobDownload(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.append(a);
  a.click();
  a.remove();
  const entry = { url, timer: 0 };
  entry.timer = setTimeout(() => {
    pendingDownloads.delete(entry);
    URL.revokeObjectURL(url);
  }, 4000);
  pendingDownloads.add(entry);
}

export function revokePendingDownloads() {
  for (const e of pendingDownloads) {
    clearTimeout(e.timer);
    URL.revokeObjectURL(e.url);
  }
  pendingDownloads.clear();
}
