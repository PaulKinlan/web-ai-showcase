// Front-end controller for SegFormer-B1 (ADE20K) (/models/segformer-b1-finetuned-ade-512-512/):
// - SerialWorkerClient: FIFO-serialized requests (<= 1 in flight), coalesced load(), worker-identity
//   guards, crash/messageerror/load-error teardown so Retry spawns a clean worker, and epoch-safe
//   dispose() rejecting all work with err.isDisposed = true.
// - SegformerB1Engine (./worker.js, 14.49 MB q8 WASM) + SegformerB0StageClient (../segformer-semantic/worker.js, 4.42 MB q8 WASM).
// - createCamGuard(): _startGen abort + play() try/catch + pagehide track cleanup.
// - wireDropZone() without stopPropagation() + capture-phase drop/dragend cleanup.
// - wirePasteImage() checking !e.defaultPrevented & editable-element guard.
// - wireCameraCapture(): collapsible camera preview + snapshot capture.
// - DOM-only construction (zero .innerHTML), zero raw hex colours, yieldToMain().

import {
  buildClassOverlayRgba,
  buildProbeFilter,
  computeBoundedDimensions,
  decodeOverlayToLabelMap,
  DEVICE,
  DTYPE,
  flattenRgbaToWhiteRgb,
  MAX_FRAME_EDGE,
  NUM_CLASSES,
  STAGE2_DTYPE,
  summarizeSegmentationClasses,
  validateImageDimensions,
} from "./segformer-b1-core.mjs";

const SEGFORMER_B1_WORKER_URL = new URL("./worker.js", import.meta.url);
const SEGFORMER_B0_WORKER_URL = new URL("../segformer-semantic/worker.js", import.meta.url);

export function disposedError(reason = "Released from memory") {
  const err = new Error(reason);
  err.isDisposed = true;
  return err;
}

// ── Lifecycle-safe FIFO Worker Client ────────────────────────────────────────────────────────

export class SerialWorkerClient {
  constructor({ url, name, workerFactory = null, sendDisposeOnTeardown = true } = {}) {
    this._url = url;
    this.name = name || "Model";
    this._workerFactory = workerFactory;
    this._sendDisposeOnTeardown = sendDisposeOnTeardown;
    this.worker = null;
    this.ready = false;
    this.device = DEVICE;
    this.dtype = DTYPE;
    this.onProgress = null;
    this._loadWaiters = [];
    this._loading = false;
    this._pending = new Map();
    this._queue = [];
    this._inFlight = null;
    this._id = 0;
    this._loadId = 0;
    this._epoch = 0;
  }

  _ensureWorker() {
    if (this.worker) return this.worker;
    const worker = this._workerFactory
      ? this._workerFactory(this._url)
      : new Worker(this._url, { type: "module" });
    const fatal = (err) => {
      if (this.worker === worker) this._teardown(err);
    };
    worker.addEventListener("message", (e) => {
      if (this.worker === worker) this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      e?.preventDefault?.();
      fatal(new Error(e?.message || `${this.name} worker crashed or failed to start`));
    });
    worker.addEventListener("messageerror", () => {
      fatal(new Error(`${this.name} worker sent an unreadable message`));
    });
    this.worker = worker;
    return worker;
  }

  _teardown(err, { sendDispose = false } = {}) {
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
    const waiters = this._loadWaiters;
    this._loadWaiters = [];
    for (const w2 of waiters) w2.reject(err);
    const pending = [...this._pending.values()];
    this._pending.clear();
    this._inFlight = null;
    for (const p of pending) p.reject(err);
    const queued = this._queue;
    this._queue = [];
    for (const q of queued) q.reject(err);
  }

  _pump() {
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
        this._inFlight = null;
        job.reject(err instanceof Error ? err : new Error(String(err)));
      }
    }
  }

  _settle(id) {
    const job = this._pending.get(id);
    if (!job) return null;
    this._pending.delete(id);
    if (this._inFlight === id) this._inFlight = null;
    return job;
  }

  _onMessage(msg) {
    if (!msg) return;
    if (msg.type === "progress") {
      this.onProgress?.(msg.p);
    } else if (msg.type === "ready") {
      if (msg.loadId != null && msg.loadId !== this._loadId) return;
      this.ready = true;
      this._loading = false;
      this.device = msg.device || this.device;
      this.dtype = msg.dtype || this.dtype;
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      for (const w of waiters) w.resolve({ device: this.device, dtype: this.dtype });
      this._pump();
    } else if (msg.type === "result") {
      const job = this._settle(msg.id);
      if (!job) return;
      try {
        job.resolve(this._mapResult(msg, job));
      } catch (err) {
        job.reject(err);
      }
      this._pump();
    } else if (msg.type === "error") {
      const err = new Error(msg.message || `${this.name} worker error`);
      if (msg.id != null) {
        const job = this._settle(msg.id);
        if (!job) return;
        job.reject(err);
        this._pump();
      } else if (!this.ready || this._loadWaiters.length) {
        this._teardown(err);
      }
    }
  }

  _mapResult(msg) {
    return msg;
  }

  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) {
      return Promise.resolve({ device: this.device, dtype: this.dtype });
    }
    const worker = this._ensureWorker();
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (!this._loading) {
        this._loading = true;
        const loadId = ++this._loadId;
        try {
          worker.postMessage({ type: "load", loadId });
        } catch (err) {
          this._teardown(err instanceof Error ? err : new Error(String(err)));
        }
      }
    });
  }

  _request(payload, transfer = [], meta = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error(`${this.name} is not initialised yet.`));
    }
    const id = ++this._id;
    const epoch = this._epoch;
    return new Promise((resolve, reject) => {
      this._queue.push({ id, epoch, payload: { ...payload, id }, transfer, meta, resolve, reject });
      this._pump();
    });
  }

  get busy() {
    return this._inFlight != null || this._queue.length > 0;
  }

  dispose(reason = `${this.name} released from memory`) {
    this._epoch += 1;
    this._teardown(disposedError(reason), { sendDispose: this._sendDisposeOnTeardown });
  }
}

// ── SegFormer-B1 & Stage 2 Sibling (SegFormer-B0) Engines ────────────────────────────────────

export class SegformerB1Engine extends SerialWorkerClient {
  constructor({ workerFactory = null } = {}) {
    super({
      url: SEGFORMER_B1_WORKER_URL,
      name: "SegFormer-B1",
      workerFactory,
      sendDisposeOnTeardown: true,
    });
  }

  _mapResult(msg) {
    const width = Math.max(1, Number(msg.width) || 1);
    const height = Math.max(1, Number(msg.height) || 1);
    const overlay = msg.overlay instanceof Uint8ClampedArray
      ? msg.overlay
      : new Uint8ClampedArray(msg.overlay);
    const labelMap = msg.labelMap instanceof Uint8Array
      ? msg.labelMap
      : new Uint8Array(msg.labelMap);
    const confMap = msg.confMap instanceof Uint8Array
      ? msg.confMap
      : new Uint8Array(msg.confMap || width * height);
    const summary = Array.isArray(msg.classes)
      ? {
        classes: msg.classes,
        classCount: msg.classes.length,
        meanConf: Number(msg.meanConf) || 0,
      }
      : summarizeSegmentationClasses(labelMap, confMap, width, height);

    return {
      width,
      height,
      overlay,
      overlayBitmap: msg.overlayBitmap || null,
      labelMap,
      confMap,
      classes: summary.classes,
      classCount: summary.classes.length,
      meanConf: Number.isFinite(Number(msg.meanConf)) ? Number(msg.meanConf) : summary.meanConf,
      logitsShape: Array.isArray(msg.logitsShape) ? msg.logitsShape : [1, NUM_CLASSES, 128, 128],
      nanCount: Number(msg.nanCount) || 0,
      ms: Number(msg.ms) || 0,
      compositeMs: Number(msg.compositeMs) || 0,
      device: msg.device || this.device,
      dtype: msg.dtype || this.dtype,
    };
  }

  segment({ rgb = null, width = 0, height = 0, image = null } = {}) {
    if (rgb) {
      const check = validateImageDimensions(width, height);
      if (!check.ok) return Promise.reject(new Error(check.error));
      const copy = new Uint8ClampedArray(rgb);
      return this._request(
        { type: "segment", rgb: copy, width: check.width, height: check.height },
        [copy.buffer],
      );
    }
    if (image) return this._request({ type: "segment", image: String(image) });
    return Promise.reject(new Error("No RGB buffer or image URL provided."));
  }
}

/**
 * Adapter for sibling ../segformer-semantic/worker.js (SegFormer-B0 ADE20K).
 * Speaks its exact message protocol: { type: "load" } -> { type: "ready", device },
 * { type: "run", id, image: imageURL } -> { type: "result", id, width, height, overlay, overlayBitmap, classes, ... }.
 */
export class SegformerB0StageClient extends SerialWorkerClient {
  constructor({ workerFactory = null } = {}) {
    super({
      url: SEGFORMER_B0_WORKER_URL,
      name: "SegFormer-B0",
      workerFactory,
      sendDisposeOnTeardown: false,
    });
    this.dtype = STAGE2_DTYPE;
  }

  _mapResult(msg) {
    const width = Math.max(1, Number(msg.width) || 1);
    const height = Math.max(1, Number(msg.height) || 1);
    const overlay = msg.overlay instanceof Uint8ClampedArray
      ? msg.overlay
      : new Uint8ClampedArray(msg.overlay);
    const rawClasses = Array.isArray(msg.classes) ? msg.classes : [];
    const labelMap = decodeOverlayToLabelMap(overlay, rawClasses, width, height);
    const summary = summarizeSegmentationClasses(labelMap, null, width, height);
    return {
      width,
      height,
      overlay,
      overlayBitmap: msg.overlayBitmap || null,
      labelMap,
      confMap: null,
      classes: summary.classes,
      classCount: summary.classes.length,
      nanCount: 0,
      ms: Number(msg.ms) || 0,
      compositeMs: Number(msg.compositeMs) || 0,
      device: msg.device || this.device,
      dtype: STAGE2_DTYPE,
    };
  }

  segment({ image = null } = {}) {
    if (!image) {
      return Promise.reject(new Error("Stage 2 SegFormer-B0 requires an image URL or data URL."));
    }
    return this._request({ type: "run", image: String(image) });
  }
}

export function releaseResultResources(result) {
  try {
    result?.overlayBitmap?.close?.();
  } catch { /* ignore */ }
}

// ── Live Camera Lifecycle Guard (_startGen abort + play() try/catch + pagehide) ──────────────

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
    const stream = await getUserMedia(constraints);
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
    return "Camera permission denied. Allow access in site settings, or upload/drop/paste a photo.";
  }
  if (name === "NotFoundError" || name === "OverconstrainedError") {
    return "No camera device found. Upload, drop, or paste a photo instead.";
  }
  if (name === "NotReadableError") {
    return "Camera is in use by another app. Close it and retry, or upload a photo.";
  }
  return `Camera unavailable: ${err?.message || err}`;
}

export function wireCameraCapture({
  openBtn,
  panel,
  videoEl,
  snapBtn,
  closeBtn,
  statusEl,
  onSnapshot,
  isBusy = () => false,
  onStateChange = () => {},
} = {}) {
  const cam = createCamGuard();
  let camOpening = false;
  let camActive = false;
  let camSeq = 0;

  function setCamStatus(text, { ok = false, err = false } = {}) {
    if (!statusEl) return;
    statusEl.textContent = text;
    statusEl.classList.toggle("ok", ok);
    statusEl.classList.toggle("err", err);
  }

  function sync() {
    const busy = isBusy();
    if (openBtn) openBtn.disabled = busy || camOpening;
    if (snapBtn) snapBtn.disabled = !camActive || busy;
    onStateChange({ camActive, camOpening });
  }

  function close(msg = "Camera closed.") {
    camSeq += 1;
    camOpening = false;
    camActive = false;
    cam.stop();
    if (panel) panel.hidden = true;
    setCamStatus(msg);
    sync();
  }

  async function open() {
    if (camActive) {
      close();
      return;
    }
    if (camOpening || isBusy()) return;
    const mySeq = ++camSeq;
    if (panel) panel.hidden = false;
    camOpening = true;
    sync();
    setCamStatus("Requesting camera access — video stays strictly on this device…");
    try {
      const { aborted } = await cam.start(videoEl);
      if (aborted || mySeq !== camSeq) return;
      camOpening = false;
      camActive = true;
      sync();
      setCamStatus("Camera live — press Capture snapshot whenever ready.", { ok: true });
    } catch (err) {
      if (mySeq !== camSeq) return;
      camOpening = false;
      camActive = false;
      sync();
      setCamStatus(describeCameraError(err), { err: true });
    }
  }

  function capture() {
    if (!camActive || isBusy() || !videoEl?.videoWidth) return;
    const nat = sourceSize(videoEl);
    const check = validateImageDimensions(nat.width, nat.height);
    if (!check.ok) {
      setCamStatus("Camera has not delivered a frame yet — wait a moment.", { err: true });
      return;
    }
    const c = document.createElement("canvas");
    c.width = check.width;
    c.height = check.height;
    c.getContext("2d").drawImage(videoEl, 0, 0, check.width, check.height);
    close("Snapshot captured — camera released.");
    onSnapshot?.(c);
  }

  openBtn?.addEventListener("click", () => void open());
  snapBtn?.addEventListener("click", capture);
  closeBtn?.addEventListener("click", () => close());

  return {
    close,
    sync,
    destroy() {
      camSeq += 1;
      camOpening = false;
      camActive = false;
      cam.destroy();
    },
    get isActive() {
      return camActive;
    },
    get isOpening() {
      return camOpening;
    },
  };
}

// ── Media paths, image decode, RGB prep, degradation perturbation ────────────────────────────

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

export function loadImageElement(url) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.decoding = "async";
    img.onload = () => {
      const check = validateImageDimensions(img.naturalWidth, img.naturalHeight);
      if (!check.ok) reject(new Error(check.error));
      else resolve(img);
    };
    img.onerror = () =>
      reject(new Error("Could not decode this image. Use a valid PNG, JPEG, or WebP photo."));
    img.src = url;
  });
}

export async function loadImageFile(file) {
  if (!file) throw new Error("No file selected.");
  if (file.type && !file.type.startsWith("image/")) {
    throw new Error(`"${file.name || "file"}" is ${file.type}, not an image.`);
  }
  const objectUrl = URL.createObjectURL(file);
  try {
    const img = await loadImageElement(objectUrl);
    return { img, objectUrl, name: file.name || "pasted-image.png" };
  } catch (err) {
    try {
      URL.revokeObjectURL(objectUrl);
    } catch { /* ignore */ }
    throw err;
  }
}

export function sourceSize(source) {
  return {
    width: source?.videoWidth || source?.naturalWidth || source?.width || 0,
    height: source?.videoHeight || source?.naturalHeight || source?.height || 0,
  };
}

export function prepareRgb(source, { maxEdge = MAX_FRAME_EDGE } = {}) {
  const nat = sourceSize(source);
  const check = validateImageDimensions(nat.width, nat.height);
  if (!check.ok) throw new Error(check.error);
  const dims = computeBoundedDimensions(check.width, check.height, maxEdge);
  const canvas = document.createElement("canvas");
  canvas.width = dims.width;
  canvas.height = dims.height;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) throw new Error("2D canvas context unavailable.");
  ctx.fillStyle = "rgb(255 255 255)";
  ctx.fillRect(0, 0, dims.width, dims.height);
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(source, 0, 0, dims.width, dims.height);
  const rgba = ctx.getImageData(0, 0, dims.width, dims.height).data;
  return {
    rgb: flattenRgbaToWhiteRgb(rgba, dims.width, dims.height),
    width: dims.width,
    height: dims.height,
    sourceWidth: check.width,
    sourceHeight: check.height,
    canvas,
  };
}

export function canvasToDataUrl(canvas, mime = "image/jpeg", quality = 0.92) {
  return canvas.toDataURL(mime, quality);
}

/**
 * Render a degradation probe in the exact same bounded (W × H) coordinate frame so baseline vs
 * perturbed pixel agreement, per-class IoU, and softmax confidence drift stay apples-to-apples.
 */
export function renderProbeFrame(source, probe = {}, { maxEdge = MAX_FRAME_EDGE } = {}) {
  const nat = sourceSize(source);
  const check = validateImageDimensions(nat.width, nat.height);
  if (!check.ok) throw new Error(check.error);
  const dims = computeBoundedDimensions(check.width, check.height, maxEdge);
  const W = dims.width;
  const H = dims.height;

  const canvas = document.createElement("canvas");
  canvas.width = W;
  canvas.height = H;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) throw new Error("2D canvas context unavailable.");
  ctx.fillStyle = "rgb(124 116 104)";
  ctx.fillRect(0, 0, W, H);

  const downScale = Math.max(
    0.1,
    Math.min(
      1,
      Number(probe.jpegDownscale) < 1 ? Number(probe.jpegDownscale) : Number(probe.scale) || 1,
    ),
  );
  const isBlocky = Number(probe.jpegDownscale) < 1;

  const tmp = document.createElement("canvas");
  tmp.width = Math.max(16, Math.round(W * downScale));
  tmp.height = Math.max(16, Math.round(H * downScale));
  const tctx = tmp.getContext("2d");
  tctx.fillStyle = "rgb(255 255 255)";
  tctx.fillRect(0, 0, tmp.width, tmp.height);
  tctx.imageSmoothingEnabled = !isBlocky;
  tctx.filter = buildProbeFilter(probe);
  tctx.drawImage(source, 0, 0, tmp.width, tmp.height);
  tctx.filter = "none";

  ctx.save();
  ctx.imageSmoothingEnabled = !isBlocky;
  ctx.imageSmoothingQuality = isBlocky ? "low" : "high";
  ctx.drawImage(tmp, 0, 0, W, H);
  ctx.restore();

  const borderFrac = Math.max(0, Math.min(0.45, Number(probe.borderCropFrac) || 0));
  if (borderFrac > 0) {
    const bx = Math.round(W * (borderFrac / 2));
    const by = Math.round(H * (borderFrac / 2));
    ctx.fillStyle = "rgb(28 28 30)";
    ctx.fillRect(0, 0, W, by);
    ctx.fillRect(0, H - by, W, by);
    ctx.fillRect(0, by, bx, H - 2 * by);
    ctx.fillRect(W - bx, by, bx, H - 2 * by);
  }

  const occFrac = Math.max(0, Math.min(0.8, Number(probe.occFraction) || 0));
  if (occFrac > 0) {
    const ow = Math.round(W * occFrac);
    const oh = Math.round(H * occFrac);
    const ox = Math.round((W - ow) / 2);
    const oy = Math.round((H - oh) / 2);
    ctx.fillStyle = "rgb(124 116 104)";
    ctx.fillRect(ox, oy, ow, oh);
  }

  const rgba = ctx.getImageData(0, 0, W, H).data;
  return {
    rgb: flattenRgbaToWhiteRgb(rgba, W, H),
    width: W,
    height: H,
    canvas,
  };
}

// ── Canvas & DOM renderers (zero .innerHTML, zero raw hex) ───────────────────────────────────

const overlayCanvasCache = new WeakMap();
const filteredCanvasCache = new WeakMap();

function overlayDrawable(source, mapW, mapH) {
  if (typeof ImageBitmap !== "undefined" && source instanceof ImageBitmap) return source;
  let off = overlayCanvasCache.get(source);
  if (!off) {
    off = document.createElement("canvas");
    off.width = mapW;
    off.height = mapH;
    off.getContext("2d").putImageData(new ImageData(source, mapW, mapH), 0, 0);
    overlayCanvasCache.set(source, off);
  }
  return off;
}

/**
 * Paint a semantic segmentation overlay over the source image (or pure mask when mapOnly=true).
 * Supports confidence thresholding (`confThreshold`), isolating a single class ID (`highlightClassId`),
 * and filtering to a set of active ADE20K class IDs (`allowedClassIds`).
 */
export function drawSegmentationScene(
  canvas,
  photo,
  result,
  {
    opacity = 0.6,
    mapOnly = false,
    confThreshold = 0,
    highlightClassId = null,
    allowedClassIds = null,
  } = {},
) {
  if (!canvas || !photo) return;
  const size = sourceSize(photo);
  const W = result?.width || size.width || 640;
  const H = result?.height || size.height || 360;
  if (canvas.width !== W || canvas.height !== H) {
    canvas.width = W;
    canvas.height = H;
  }
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, W, H);
  if (!mapOnly) {
    ctx.drawImage(photo, 0, 0, W, H);
  } else {
    ctx.fillStyle = "rgb(24 24 28)";
    ctx.fillRect(0, 0, W, H);
  }
  if (!result) return;

  const thr = Math.max(0, Math.min(1, Number(confThreshold) || 0));
  const hasAllowed = allowedClassIds instanceof Set;
  const hasHighlight = highlightClassId != null && Number.isInteger(highlightClassId);
  const useFiltered = thr > 0.001 || hasHighlight || hasAllowed;

  if (!useFiltered && (result.overlayBitmap || result.overlay)) {
    const drawable = overlayDrawable(
      result.overlayBitmap || result.overlay,
      result.width,
      result.height,
    );
    ctx.save();
    ctx.globalAlpha = mapOnly ? 1 : Math.max(0, Math.min(1, opacity));
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(drawable, 0, 0, W, H);
    ctx.restore();
    return;
  }

  if (result.labelMap) {
    const allowedKey = hasAllowed ? [...allowedClassIds].sort((a, b) => a - b).join(",") : "";
    const cacheKey = `${thr.toFixed(2)}|${hasHighlight ? highlightClassId : ""}|${allowedKey}|${
      mapOnly ? 1 : 0
    }`;
    let entry = filteredCanvasCache.get(result);
    if (!entry || entry.key !== cacheKey) {
      const mw = result.width;
      const mh = result.height;
      const rgba = buildClassOverlayRgba(result.labelMap, result.confMap, mw, mh, {
        confThreshold: thr,
        highlightClassId: hasHighlight ? highlightClassId : -1,
        allowedClassIds: hasAllowed ? allowedClassIds : null,
        mapOnly,
      });
      const off = entry?.canvas || document.createElement("canvas");
      if (off.width !== mw || off.height !== mh) {
        off.width = mw;
        off.height = mh;
      }
      off.getContext("2d").putImageData(new ImageData(rgba, mw, mh), 0, 0);
      entry = { key: cacheKey, canvas: off };
      filteredCanvasCache.set(result, entry);
    }
    ctx.save();
    ctx.globalAlpha = hasHighlight && !mapOnly
      ? Math.max(0.7, Math.min(1, opacity + 0.15))
      : mapOnly
      ? 1
      : Math.max(0, Math.min(1, opacity));
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(entry.canvas, 0, 0, W, H);
    ctx.restore();
  }
}

/** Draw an RGBA diff/disagreement overlay over a faded source image. */
export function drawDiffOverlay(canvas, photo, diffRgba, width, height, { bgAlpha = 0.42 } = {}) {
  if (!canvas || !photo) return;
  const size = sourceSize(photo);
  const W = width || size.width || 640;
  const H = height || size.height || 360;
  if (canvas.width !== W || canvas.height !== H) {
    canvas.width = W;
    canvas.height = H;
  }
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, W, H);
  ctx.save();
  ctx.globalAlpha = bgAlpha;
  ctx.drawImage(photo, 0, 0, W, H);
  ctx.restore();
  if (!diffRgba || diffRgba.length < W * H * 4) return;
  const drawable = overlayDrawable(diffRgba, W, H);
  ctx.save();
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(drawable, 0, 0, W, H);
  ctx.restore();
}

export function renderPresetStrip(container, presets, onSelect, { activeId = null } = {}) {
  const buttons = presets.map((preset) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "sb-sample";
    btn.dataset.id = preset.id;
    btn.setAttribute("aria-pressed", preset.id === activeId ? "true" : "false");
    const img = document.createElement("img");
    img.src = resolveMediaUrl(preset.path);
    img.alt = preset.alt;
    img.loading = "lazy";
    img.decoding = "async";
    img.width = 160;
    img.height = 107;
    const span = document.createElement("span");
    span.textContent = preset.label;
    btn.append(img, span);
    btn.addEventListener("click", () => onSelect(preset));
    return btn;
  });
  container.replaceChildren(...buttons);
  return {
    markActive(id) {
      for (const b of buttons) {
        b.setAttribute("aria-pressed", b.dataset.id === id ? "true" : "false");
      }
    },
    setDisabled(disabled) {
      for (const b of buttons) b.disabled = Boolean(disabled);
    },
  };
}

export function renderConfidenceHistogram(container, { bins = [], total = 0 } = {}) {
  if (!container) return;
  const maxPct = Math.max(1, ...bins.map((b) => b.pct));
  const list = document.createElement("ol");
  list.className = "sb-hist-list";
  list.setAttribute("aria-label", "Per-pixel softmax confidence histogram");
  for (const b of bins) {
    const li = document.createElement("li");
    li.className = "sb-hist-row";
    const lab = document.createElement("span");
    lab.className = "sb-hist-label";
    lab.textContent = b.label;
    const track = document.createElement("span");
    track.className = "sb-bar";
    track.setAttribute("aria-hidden", "true");
    const fill = document.createElement("span");
    fill.style.inlineSize = total > 0 ? `${Math.round((b.pct / maxPct) * 100)}%` : "0%";
    track.append(fill);
    const val = document.createElement("span");
    val.className = "sb-hist-val";
    val.textContent = `${b.pct.toFixed(1)}%`;
    li.append(lab, track, val);
    list.append(li);
  }
  container.replaceChildren(list);
}

// ── Upload / Drag-and-Drop (no stopPropagation) / Window Paste ───────────────────────────────

function isEditable(el) {
  if (!el) return false;
  if (el.isContentEditable) return true;
  const tag = el.tagName;
  return tag === "TEXTAREA" ||
    (tag === "INPUT" && el.type !== "file" && el.type !== "range" && el.type !== "checkbox");
}

export function wireDropZone(
  zone,
  input,
  onFiles,
  { onReject = null, isLocked = () => false, win = typeof window !== "undefined" ? window : null } =
    {},
) {
  if (!zone || !input) return () => {};
  const onClearDrag = () => zone.classList.remove("is-drag");
  const onOver = (e) => {
    e.preventDefault();
    if (!input.disabled && !isLocked()) zone.classList.add("is-drag");
  };
  const onLeave = () => onClearDrag();
  const onDrop = (e) => {
    // Call preventDefault() WITHOUT stopPropagation() so capture/window overlays dismiss cleanly.
    e.preventDefault();
    onClearDrag();
    const raw = [...(e.dataTransfer?.files || [])];
    if (input.disabled || isLocked()) {
      if (raw.length && onReject) {
        onReject("Busy processing the current image — wait before dropping new files.", {
          locked: true,
        });
      }
      return;
    }
    const files = raw.filter((f) => !f.type || f.type.startsWith("image/"));
    if (files.length) onFiles(input.multiple ? files : files.slice(0, 1));
    else if (raw.length && onReject) {
      onReject(
        `Unsupported file type "${raw[0].type || "unknown"}". Drop a PNG, JPEG, or WebP photo.`,
        { locked: false },
      );
    }
  };
  const onChange = () => {
    onClearDrag();
    const files = [...(input.files || [])];
    input.value = "";
    if (input.disabled || isLocked()) {
      if (files.length && onReject) {
        onReject("Busy processing the current image — wait before choosing new files.", {
          locked: true,
        });
      }
      return;
    }
    if (files.length) onFiles(files);
  };
  zone.addEventListener("dragenter", onOver);
  zone.addEventListener("dragover", onOver);
  zone.addEventListener("dragleave", onLeave);
  zone.addEventListener("drop", onDrop);
  input.addEventListener("change", onChange);
  if (win && typeof win.addEventListener === "function") {
    win.addEventListener("drop", onClearDrag, true);
    win.addEventListener("dragend", onClearDrag);
  }
  return () => {
    zone.removeEventListener("dragenter", onOver);
    zone.removeEventListener("dragover", onOver);
    zone.removeEventListener("dragleave", onLeave);
    zone.removeEventListener("drop", onDrop);
    input.removeEventListener("change", onChange);
    if (win && typeof win.removeEventListener === "function") {
      win.removeEventListener("drop", onClearDrag, true);
      win.removeEventListener("dragend", onClearDrag);
    }
  };
}

export function wirePasteImage(
  onFiles,
  {
    isBusy = () => false,
    multiple = false,
    win = typeof window !== "undefined" ? window : null,
    doc = typeof document !== "undefined" ? document : null,
  } = {},
) {
  const target = win && typeof win.addEventListener === "function" ? win : doc;
  if (!target || typeof target.addEventListener !== "function") return () => {};
  const onPaste = (e) => {
    if (e.defaultPrevented || isBusy() || isEditable(doc?.activeElement)) return;
    const cd = e.clipboardData;
    if (!cd) return;
    const files = [];
    if (cd.items && cd.items.length) {
      for (const item of cd.items) {
        if (item.kind === "file" && String(item.type || "").startsWith("image/")) {
          const f = item.getAsFile?.();
          if (f) files.push(f);
        }
      }
    }
    if (!files.length && cd.files && cd.files.length) {
      for (const f of cd.files) {
        if (!f.type || f.type.startsWith("image/")) files.push(f);
      }
    }
    if (!files.length) return;
    e.preventDefault();
    onFiles(multiple ? files : files.slice(0, 1));
  };
  target.addEventListener("paste", onPaste);
  return () => target.removeEventListener("paste", onPaste);
}

// ── Tracked downloads + cooperative yield ────────────────────────────────────────────────────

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
    if (pendingDownloadUrls.delete(url)) {
      try {
        URL.revokeObjectURL(url);
      } catch { /* ignore */ }
    }
  }, 60000);
}

export function downloadText(text, filename, mime = "text/plain;charset=utf-8") {
  triggerBlobDownload(new Blob([text], { type: mime }), filename);
}

export async function yieldToMain() {
  if (typeof globalThis.scheduler?.yield === "function") await globalThis.scheduler.yield();
  else await new Promise((resolve) => setTimeout(resolve, 0));
}
