// Front-end lifecycle-safe Web Worker clients, white-flattened 0x0-guarded image/video prep,
// upload/drop/paste wiring (.mie-drop-overlay safe), createCamGuard() with videoEl.play() try/catch
// + startGen + pagehide cleanup, 7x7=49 ViT-B/32 patch-grid & occlusion renderer, live typographic
// & degradation perturbation renderer, Stage 2 OpenAI CLIP-B/16 client, DOM-only probability bars &
// pairwise prompt-similarity matrix, and tracked Blob downloads.
// DOM-only node construction (zero HTML string injection), zero raw hex colors.

import {
  analyzeZeroShotResult,
  computeBoundedDimensions,
  DEVICE,
  DTYPE,
  flattenRgbaToWhiteRgb,
  INPUT_SIZE,
  PATCH_GRID_SIDE,
  PATCH_SIZE,
  Q8_SIZE_MB,
  STAGE2_Q8_SIZE_MB,
  validateImageDimensions,
} from "./clip-b32-laion2b-core.mjs";

const CLIP_B32_WORKER_URL = new URL("./worker.js", import.meta.url);
const OPENAI_CLIP_B16_WORKER_URL = new URL("../clip-zero-shot-image/worker.js", import.meta.url);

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

// ── Stage 1 Client: OpenCLIP LAION-2B ViT-B/32 ───────────────────────────────

export class ClipLaionB32Engine {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = DEVICE;
    this.dtype = DTYPE;
    this.sizeMB = Q8_SIZE_MB;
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
      ? this._workerFactory(CLIP_B32_WORKER_URL)
      : new Worker(CLIP_B32_WORKER_URL, { type: "module" });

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
      onFatal(new Error(e?.message || "CLIP-ViT-B/32 LAION-2B worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("CLIP-ViT-B/32 LAION-2B worker sent an unreadable message"));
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
    for (const job of this._pending.values()) job.reject(err);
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
        this.dtype = msg.dtype || DTYPE;
        this.sizeMB = msg.sizeMB ?? Q8_SIZE_MB;
        this._activeLoadId = null;
        const info = { device: this.device, dtype: this.dtype, sizeMB: this.sizeMB };
        for (const waiter of this._loadWaiters.splice(0)) waiter.resolve(info);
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
            textEmbeds: msg.textEmbeds,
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
        const err = new Error(msg.message || "CLIP-ViT-B/32 LAION-2B worker error");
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

  /** Coalesced load() for OpenCLIP LAION-2B ViT-B/32 (q8 WASM). */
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

  /** Run zero-shot image classification strictly FIFO-serialized with cloned RGB buffer transfer. */
  classify({
    rgb = null,
    width = 0,
    height = 0,
    image = null,
    labels = [],
    template = "a photo of {}",
  } = {}) {
    const cleanLabels = Array.isArray(labels)
      ? labels.map((l) => String(l ?? "").trim()).filter(Boolean)
      : [];
    if (!cleanLabels.length) {
      return Promise.reject(new Error("Enter at least one candidate label."));
    }
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("CLIP-ViT-B/32 LAION-2B is not loaded in memory yet."));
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
        dtype: DTYPE,
      };
      transfer = [copy.buffer];
    } else if (image) {
      payload = {
        type: "classify",
        id,
        image: String(image),
        labels: cleanLabels,
        template,
        dtype: DTYPE,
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

// ── Stage 2 Client: OpenAI WIT CLIP ViT-B/16 (../clip-zero-shot-image/worker.js) ──

export class OpenAiClipB16Client {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = DEVICE;
    this.dtype = DTYPE;
    this.sizeMB = STAGE2_Q8_SIZE_MB;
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
      ? this._workerFactory(OPENAI_CLIP_B16_WORKER_URL)
      : new Worker(OPENAI_CLIP_B16_WORKER_URL, { type: "module" });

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
      onFatal(new Error(e?.message || "OpenAI CLIP-B/16 worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("OpenAI CLIP-B/16 worker sent an unreadable message"));
    });

    this.worker = worker;
    return worker;
  }

  _teardownWorker(err) {
    this.ready = false;
    const w = this.worker;
    this.worker = null;
    if (w) {
      try {
        w.terminate();
      } catch { /* ignore */ }
    }
    for (const waiter of this._loadWaiters.splice(0)) waiter.reject(err);
    for (const job of this._pending.values()) job.reject(err);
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
      return;
    }
    if (msg.type === "ready") {
      this.ready = true;
      this.device = msg.device || DEVICE;
      const info = { device: this.device, dtype: this.dtype, sizeMB: this.sizeMB };
      for (const waiter of this._loadWaiters.splice(0)) waiter.resolve(info);
      this._pumpQueue();
      return;
    }
    if (msg.type === "result") {
      if (msg.id == null) return;
      const job = this._pending.get(msg.id);
      if (!job) return;
      this._pending.delete(msg.id);
      if (this._inFlight === msg.id) this._inFlight = null;
      try {
        const imgDims = msg.imgDims;
        const dim = Array.isArray(imgDims) && imgDims.length
          ? Number(imgDims[imgDims.length - 1])
          : 512;
        const analyzed = analyzeZeroShotResult({
          labels: msg.labels || job.labels,
          logits: msg.logits,
          scores: msg.probs,
          cosines: msg.cosines,
          ms: msg.ms,
          device: msg.device || this.device,
          dtype: this.dtype,
          sizeMB: this.sizeMB,
          template: "{}",
          imageEmbedDim: dim,
        });
        job.resolve(analyzed);
      } catch (err) {
        job.reject(err instanceof Error ? err : new Error(String(err)));
      }
      this._pumpQueue();
      return;
    }
    if (msg.type === "error") {
      const err = new Error(msg.message || "OpenAI CLIP-B/16 worker error");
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

  /** Coalesced load() matching ../clip-zero-shot-image/worker.js { type: "load" } contract. */
  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) {
      return Promise.resolve({ device: this.device, dtype: this.dtype, sizeMB: this.sizeMB });
    }
    const worker = this._ensureWorker();
    if (this._loadWaiters.length > 0) {
      return new Promise((resolve, reject) => {
        this._loadWaiters.push({ resolve, reject });
      });
    }
    this.ready = false;
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      worker.postMessage({ type: "load" });
    });
  }

  /** Run OpenAI CLIP-B/16 via { type: "run", id, image, labels } protocol. */
  classify({ image, labels = [] } = {}) {
    const cleanLabels = Array.isArray(labels)
      ? labels.map((l) => String(l ?? "").trim()).filter(Boolean)
      : [];
    if (!cleanLabels.length) {
      return Promise.reject(new Error("Enter at least one candidate label."));
    }
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Stage 2 OpenAI CLIP-B/16 is not loaded in memory yet."));
    }
    if (!image) {
      return Promise.reject(new Error("No image URL provided for Stage 2 OpenAI CLIP-B/16."));
    }
    const id = ++this._id;
    const payload = { type: "run", id, image: String(image), labels: cleanLabels };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, labels: cleanLabels, resolve, reject });
      this._pumpQueue();
    });
  }

  dispose(reason = "Stage 2 OpenAI CLIP-B/16 released") {
    this._teardownWorker(makeDisposeError(reason));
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

export function sourceToDataUrl(source, { maxEdge = 640 } = {}) {
  const nat = sourceDimensions(source);
  const check = validateImageDimensions(nat.width, nat.height);
  if (!check.ok) throw new Error(check.error);
  const dims = computeBoundedDimensions(check.width, check.height, maxEdge);
  const canvas = document.createElement("canvas");
  canvas.width = dims.width;
  canvas.height = dims.height;
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = "rgb(255 255 255)";
  ctx.fillRect(0, 0, dims.width, dims.height);
  ctx.drawImage(source, 0, 0, dims.width, dims.height);
  return canvas.toDataURL("image/jpeg", 0.92);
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

// ── 7x7 = 49 ViT-B/32 Coarse-Patch Grid & Real Occlusion Prep ──────────────

export function drawCenterCrop224(source, targetCanvas) {
  const nat = sourceDimensions(source);
  const check = validateImageDimensions(nat.width, nat.height);
  if (!check.ok) throw new Error(check.error);
  const side = Math.min(check.width, check.height);
  const sx = Math.round((check.width - side) * 0.5);
  const sy = Math.round((check.height - side) * 0.5);
  targetCanvas.width = INPUT_SIZE;
  targetCanvas.height = INPUT_SIZE;
  const ctx = targetCanvas.getContext("2d", { willReadFrequently: true });
  ctx.fillStyle = "rgb(255 255 255)";
  ctx.fillRect(0, 0, INPUT_SIZE, INPUT_SIZE);
  ctx.drawImage(source, sx, sy, side, side, 0, 0, INPUT_SIZE, INPUT_SIZE);
  return targetCanvas;
}

export function renderPatchGridCanvas(
  source,
  canvas,
  { selectedPatch = -1, occludedPatch = -1 } = {},
) {
  drawCenterCrop224(source, canvas);
  const ctx = canvas.getContext("2d", { willReadFrequently: true });

  if (occludedPatch >= 0 && occludedPatch < PATCH_GRID_SIDE * PATCH_GRID_SIDE) {
    const r = Math.floor(occludedPatch / PATCH_GRID_SIDE);
    const c = occludedPatch % PATCH_GRID_SIDE;
    ctx.fillStyle = "rgb(123 117 104)";
    ctx.fillRect(c * PATCH_SIZE, r * PATCH_SIZE, PATCH_SIZE, PATCH_SIZE);
  }

  const rgba = ctx.getImageData(0, 0, INPUT_SIZE, INPUT_SIZE).data;
  const rgb = flattenRgbaToWhiteRgb(rgba, INPUT_SIZE, INPUT_SIZE);

  // Draw the 7x7 grid lines after extracting the clean RGB buffer so inference does not see grid borders.
  ctx.save();
  ctx.strokeStyle = "rgb(255 255 255 / 0.58)";
  ctx.lineWidth = 1;
  for (let i = 1; i < PATCH_GRID_SIDE; i++) {
    const pos = i * PATCH_SIZE + 0.5;
    ctx.beginPath();
    ctx.moveTo(pos, 0);
    ctx.lineTo(pos, INPUT_SIZE);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(0, pos);
    ctx.lineTo(INPUT_SIZE, pos);
    ctx.stroke();
  }

  if (selectedPatch >= 0 && selectedPatch < PATCH_GRID_SIDE * PATCH_GRID_SIDE) {
    const r = Math.floor(selectedPatch / PATCH_GRID_SIDE);
    const c = selectedPatch % PATCH_GRID_SIDE;
    const x = c * PATCH_SIZE;
    const y = r * PATCH_SIZE;
    ctx.strokeStyle = "rgb(63 53 232)";
    ctx.lineWidth = 2.5;
    ctx.strokeRect(x + 1.25, y + 1.25, PATCH_SIZE - 2.5, PATCH_SIZE - 2.5);
    ctx.fillStyle = "rgb(63 53 232 / 0.18)";
    ctx.fillRect(x, y, PATCH_SIZE, PATCH_SIZE);
  }
  ctx.restore();

  return { rgb, width: INPUT_SIZE, height: INPUT_SIZE };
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
  Object.freeze({ id: "center-crop", label: "Tight center crop (45%)", kind: "crop" }),
  Object.freeze({ id: "corner-crop", label: "Corner crop (top-left 45%)", kind: "crop" }),
  Object.freeze({ id: "blur", label: "Gaussian blur (4px)", kind: "filter" }),
  Object.freeze({ id: "brightness-low", label: "Low light (40% brightness)", kind: "filter" }),
  Object.freeze({ id: "grayscale", label: "Grayscale (desaturated)", kind: "filter" }),
  Object.freeze({
    id: "near-distractor",
    label: "Near-synonym distractors (clean image)",
    kind: "semantic",
  }),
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
    ctx.filter = "brightness(40%) contrast(92%)";
    ctx.drawImage(source, 0, 0, dims.width, dims.height);
  } else if (perturbationId === "center-crop") {
    const cw = Math.max(1, Math.round(check.width * 0.45));
    const ch = Math.max(1, Math.round(check.height * 0.45));
    const cx = Math.round((check.width - cw) / 2);
    const cy = Math.round((check.height - ch) / 2);
    ctx.drawImage(source, cx, cy, cw, ch, 0, 0, dims.width, dims.height);
  } else if (perturbationId === "corner-crop") {
    const cw = Math.max(1, Math.round(check.width * 0.45));
    const ch = Math.max(1, Math.round(check.height * 0.45));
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

// ── DOM-only Visualization Helpers ───────────────────────────────────────────

export function renderProbabilityBars(container, ranked = []) {
  if (!container) return;
  const rows = ranked.map((r, idx) => {
    const row = document.createElement("div");
    row.className = "clip-bar-row";
    if (idx === 0) row.classList.add("is-top");

    const head = document.createElement("div");
    head.className = "clip-bar-head";

    const labelEl = document.createElement("span");
    labelEl.className = "clip-bar-label";
    labelEl.textContent = r.label;

    const pctEl = document.createElement("span");
    pctEl.className = "clip-bar-pct";
    pctEl.textContent = `${(r.score * 100).toFixed(1)}%`;

    head.append(labelEl, pctEl);

    const track = document.createElement("div");
    track.className = "clip-bar-track";
    const fill = document.createElement("div");
    fill.className = "clip-bar-fill";
    fill.style.inlineSize = `${Math.max(1, Math.min(100, r.score * 100)).toFixed(1)}%`;
    track.append(fill);

    row.append(head, track);
    return row;
  });
  container.replaceChildren(...rows);
}

export function renderPairwiseMatrixTable(theadEl, tbodyEl, promptMatrix) {
  if (!theadEl || !tbodyEl) return;
  if (!promptMatrix || !promptMatrix.labels?.length) {
    theadEl.replaceChildren();
    const tr = document.createElement("tr");
    const td = document.createElement("td");
    td.className = "muted";
    td.textContent =
      "Run a classification above to compute the 512-d pairwise prompt cosine matrix.";
    tr.append(td);
    tbodyEl.replaceChildren(tr);
    return;
  }

  const { labels, matrix } = promptMatrix;
  const headRow = document.createElement("tr");
  const corner = document.createElement("th");
  corner.scope = "col";
  corner.textContent = "Prompt \\ Prompt";
  headRow.append(corner);
  labels.forEach((lbl, idx) => {
    const th = document.createElement("th");
    th.scope = "col";
    th.className = "clip-mono";
    th.title = lbl;
    th.textContent = `#${idx + 1}`;
    headRow.append(th);
  });
  theadEl.replaceChildren(headRow);

  const bodyRows = labels.map((lbl, r) => {
    const tr = document.createElement("tr");
    const th = document.createElement("th");
    th.scope = "row";
    th.textContent = `#${r + 1} ${lbl}`;
    tr.append(th);
    matrix[r].forEach((sim, c) => {
      const td = document.createElement("td");
      td.className = "clip-mono";
      if (r === c) td.classList.add("clip-matrix-diag");
      else if (sim >= 0.85) td.classList.add("clip-warn");
      td.textContent = Number.isFinite(sim) ? sim.toFixed(3) : "–";
      tr.append(td);
    });
    return tr;
  });
  tbodyEl.replaceChildren(...bodyRows);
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
