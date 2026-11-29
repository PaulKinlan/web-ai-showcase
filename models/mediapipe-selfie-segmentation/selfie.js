// MediaPipe Selfie Segmentation — lifecycle-safe Web Worker clients, webcam guard,
// drag-drop/paste helpers, offscreen/canvas matte compositors, and visualisations shared across
// all 5 routes:
//   SelfieSegEngine    -> ./worker.js (shared @huggingface/transformers@3.7.5 — 0.22 MB WASM q8)
//   YuNetStageClient   -> ../../yunet-face-detection/worker.js (0.23 MB ORT WASM 5-landmark faces)
//   createCamGuard()   -> _startGen abort + play() try/catch + pagehide track cleanup
//
// DOM-only node construction (zero HTML string injection), zero raw hex colours (reads CSS design tokens).

import {
  bilinearUpsampleAlpha,
  clamp,
  computeAlphaEdgeFeather,
  computeBoundedDimensions,
  computePaddedYuNetInput,
  DEFAULT_BLUR_PX,
  DEFAULT_FEATHER,
  DEFAULT_THRESHOLD,
  DEVICE,
  DTYPE,
  MAX_PREVIEW_EDGE,
  Q8_SIZE_MB,
  sizeMBForDtype,
  validateImageDimensions,
  YUNET_INPUT_SIZE,
  YUNET_SIZE_MB,
} from "./selfie-core.mjs";

const SELFIE_WORKER_URL = new URL("./worker.js", import.meta.url);
const YUNET_WORKER_URL = new URL("../yunet-face-detection/worker.js", import.meta.url);

function makeDisposeError(reason) {
  const err = new Error(reason);
  err.isDisposed = true;
  return err;
}

// ── Shared FIFO worker-client base ───────────────────────────────────────────

class FifoWorkerClient {
  constructor({ workerFactory = null, url, name }) {
    this._workerFactory = workerFactory;
    this._url = url;
    this._name = name;
    this.worker = null;
    this.ready = false;
    this.onProgress = null;
    this._loadId = 0;
    this._activeLoadId = null;
    this._loadWaiters = [];
    this._pending = new Map();
    this._queue = [];
    this._inFlight = null;
    this._id = 0;
  }

  _ensureWorker() {
    if (this.worker) return this.worker;
    const worker = this._workerFactory
      ? this._workerFactory(this._url)
      : new Worker(this._url, { type: "module" });
    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };
    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || `${this._name} worker crashed or failed to start`));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error(`${this._name} worker sent an unreadable message`));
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

  _settle(id, fn) {
    const job = this._pending.get(id);
    if (!job) return;
    this._pending.delete(id);
    if (this._inFlight === id) this._inFlight = null;
    fn(job);
    this._pumpQueue();
  }

  _resolveReady(info) {
    this.ready = true;
    this._activeLoadId = null;
    const waiters = this._loadWaiters;
    this._loadWaiters = [];
    for (const w of waiters) w.resolve(info);
    this._pumpQueue();
  }

  _handleError(msg) {
    if (
      msg.id == null &&
      msg.loadId != null &&
      this._activeLoadId != null &&
      msg.loadId !== this._activeLoadId
    ) {
      return;
    }
    const err = new Error(msg.message || `${this._name} worker error`);
    if (msg.id != null) {
      this._settle(msg.id, (job) => job.reject(err));
    } else if (!this.ready || this._loadWaiters.length > 0) {
      this._teardownWorker(err);
    } else {
      const firstKey = this._pending.keys().next().value;
      if (firstKey != null) this._settle(firstKey, (job) => job.reject(err));
    }
  }

  load(onProgress, extra = {}) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker && (!extra.dtype || extra.dtype === this.dtype)) {
      return Promise.resolve(this._info());
    }
    const worker = this._ensureWorker();
    if (this._loadWaiters.length > 0 && (!extra.dtype || extra.dtype === this._loadingDtype)) {
      return new Promise((resolve, reject) => {
        this._loadWaiters.push({ resolve, reject });
      });
    }
    const loadId = ++this._loadId;
    this._activeLoadId = loadId;
    this._loadingDtype = extra.dtype || this.dtype;
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      worker.postMessage({ type: "load", loadId, ...extra });
    });
  }

  _enqueue(payload, transfer, extraMeta = {}) {
    return new Promise((resolve, reject) => {
      this._queue.push({ id: payload.id, payload, transfer, resolve, reject, ...extraMeta });
      this._pumpQueue();
    });
  }

  dispose(reason = `${this._name} disposed`) {
    this._teardownWorker(makeDisposeError(reason), { sendDispose: true });
  }
}

// ── SelfieSegEngine (./worker.js) ────────────────────────────────────────────

export class SelfieSegEngine extends FifoWorkerClient {
  constructor({ workerFactory = null } = {}) {
    super({ workerFactory, url: SELFIE_WORKER_URL, name: "MediaPipe Selfie Segmentation" });
    this.device = DEVICE;
    this.dtype = DTYPE;
    this.sizeMB = Q8_SIZE_MB;
  }

  _info() {
    return { device: this.device, dtype: this.dtype, sizeMB: this.sizeMB };
  }

  load(onProgress, { dtype = DTYPE } = {}) {
    return super.load(onProgress, { dtype });
  }

  _onMessage(msg) {
    if (!msg) return;
    switch (msg.type) {
      case "progress":
        this.onProgress?.(msg.p);
        break;
      case "ready":
        if (msg.loadId != null && this._activeLoadId != null && msg.loadId !== this._activeLoadId) {
          break;
        }
        this.device = msg.device || DEVICE;
        this.dtype = msg.dtype || DTYPE;
        this.sizeMB = msg.sizeMB ?? sizeMBForDtype(this.dtype);
        this._resolveReady(this._info());
        break;
      case "result":
        if (msg.id == null) return;
        this._settle(msg.id, (job) => {
          const dtype = msg.dtype || job.dtype || this.dtype;
          this.dtype = dtype;
          this.sizeMB = msg.sizeMB ?? sizeMBForDtype(dtype);
          job.resolve({
            alphas: msg.alphas instanceof Float32Array
              ? msg.alphas
              : new Float32Array(msg.alphas || []),
            maskWidth: Number(msg.maskWidth) || 256,
            maskHeight: Number(msg.maskHeight) || 256,
            origWidth: Number(msg.origWidth) || job.width || 0,
            origHeight: Number(msg.origHeight) || job.height || 0,
            metrics: msg.metrics || null,
            nanCount: Number(msg.nanCount ?? msg.metrics?.nanCount) || 0,
            prepMs: Number(msg.prepMs) || 0,
            inferMs: Number(msg.inferMs) || 0,
            ms: Number(msg.ms) || 0,
            device: msg.device || this.device,
            dtype,
            sizeMB: msg.sizeMB ?? sizeMBForDtype(dtype),
            tensorShape: Array.isArray(msg.tensorShape) ? msg.tensorShape : [1, 1, 256, 256],
          });
        });
        break;
      case "error":
        this._handleError(msg);
        break;
    }
  }

  segment({ rgba, width, height, dtype = DTYPE, threshold = DEFAULT_THRESHOLD } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("MediaPipe Selfie Segmentation is not initialised yet."));
    }
    const check = validateImageDimensions(width, height);
    if (!check.ok) return Promise.reject(new Error(check.error));
    if (!rgba || rgba.length !== check.width * check.height * 4) {
      return Promise.reject(new Error("No valid RGBA pixel buffer provided."));
    }
    const id = ++this._id;
    const copy = new Uint8ClampedArray(rgba);
    return this._enqueue(
      {
        type: "segment",
        id,
        rgba: copy,
        width: check.width,
        height: check.height,
        dtype,
        threshold,
      },
      [copy.buffer],
      { dtype, width: check.width, height: check.height },
    );
  }
}

// ── YuNetStageClient (reuses ../../yunet-face-detection/worker.js) ───────────

export class YuNetStageClient extends FifoWorkerClient {
  constructor({ workerFactory = null } = {}) {
    super({ workerFactory, url: YUNET_WORKER_URL, name: "OpenCV YuNet" });
    this.device = "wasm";
    this.dtype = "fp32";
    this.sizeMB = YUNET_SIZE_MB;
  }

  _info() {
    return { device: this.device, dtype: this.dtype, sizeMB: this.sizeMB };
  }

  _onMessage(msg) {
    if (!msg) return;
    switch (msg.type) {
      case "progress":
        this.onProgress?.(msg.p);
        break;
      case "ready":
        if (msg.loadId != null && this._activeLoadId != null && msg.loadId !== this._activeLoadId) {
          break;
        }
        this.device = msg.device || "wasm";
        this.dtype = msg.dtype || "fp32";
        this.sizeMB = msg.sizeMB ?? YUNET_SIZE_MB;
        this._resolveReady(this._info());
        break;
      case "result":
        if (msg.id == null) return;
        this._settle(msg.id, (job) => {
          job.resolve({
            faces: Array.isArray(msg.faces) ? msg.faces : [],
            rawCandidateCount: Number(msg.rawCandidateCount) || 0,
            nmsSuppressedCount: Number(msg.nmsSuppressedCount) || 0,
            prepMs: Number(msg.prepMs) || 0,
            inferMs: Number(msg.inferMs) || 0,
            postMs: Number(msg.postMs) || 0,
            ms: Number(msg.ms) || 0,
            device: msg.device || this.device,
            dtype: msg.dtype || this.dtype,
            sizeMB: msg.sizeMB ?? YUNET_SIZE_MB,
          });
        });
        break;
      case "error":
        this._handleError(msg);
        break;
    }
  }

  detect({
    rgba,
    scaledW,
    scaledH,
    padW,
    padH,
    origW,
    origH,
    scaleX,
    scaleY,
    scoreThreshold = 0.55,
    nmsThreshold = 0.3,
    maxDetections = 50,
  } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("OpenCV YuNet is not initialised yet."));
    }
    const valid = validateImageDimensions(scaledW, scaledH);
    if (!valid.ok) return Promise.reject(new Error(valid.error));
    if (!rgba || rgba.length < scaledW * scaledH * 4) {
      return Promise.reject(new Error("Invalid RGBA buffer for YuNet detection."));
    }
    const id = ++this._id;
    const copy = new Uint8ClampedArray(rgba);
    return this._enqueue(
      {
        type: "detect",
        id,
        rgba: copy,
        scaledW,
        scaledH,
        padW,
        padH,
        origW,
        origH,
        scaleX,
        scaleY,
        scoreThreshold,
        nmsThreshold,
        maxDetections,
      },
      [copy.buffer],
    );
  }
}

// ── Webcam lifecycle guard ───────────────────────────────────────────────────

export function createCamGuard({
  win = typeof window !== "undefined" ? window : null,
  getUserMedia = null,
} = {}) {
  let stream = null;
  let startGen = 0;
  let boundVideo = null;
  let boundPagehide = false;

  const stopTracks = (s) => {
    if (!s) return;
    for (const track of s.getTracks?.() || []) {
      try {
        track.stop();
      } catch { /* ignore */ }
    }
  };

  const stop = () => {
    startGen += 1;
    if (boundVideo) {
      try {
        boundVideo.pause?.();
      } catch { /* ignore */ }
      boundVideo.srcObject = null;
      boundVideo = null;
    }
    if (stream) {
      stopTracks(stream);
      stream = null;
    }
  };

  const ensurePagehide = () => {
    if (boundPagehide || !win || typeof win.addEventListener !== "function") return;
    boundPagehide = true;
    win.addEventListener("pagehide", stop);
  };

  const start = async (
    videoEl,
    constraints = { video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 } } },
  ) => {
    ensurePagehide();
    stop();
    const myGen = ++startGen;
    const gum = getUserMedia ||
      ((c) => {
        if (!navigator?.mediaDevices?.getUserMedia) {
          return Promise.reject(
            new Error("Camera capture requires HTTPS and navigator.mediaDevices."),
          );
        }
        return navigator.mediaDevices.getUserMedia(c);
      });

    let nextStream;
    try {
      nextStream = await gum(constraints);
    } catch (err) {
      if (myGen !== startGen) {
        return { aborted: true, stream: null };
      }
      throw err;
    }
    if (myGen !== startGen) {
      stopTracks(nextStream);
      return { aborted: true, stream: null };
    }
    stream = nextStream;
    boundVideo = videoEl || null;
    if (videoEl) {
      videoEl.srcObject = nextStream;
      try {
        await videoEl.play?.();
      } catch (err) {
        stop();
        throw err;
      }
      if (myGen !== startGen) {
        stop();
        return { aborted: true, stream: null };
      }
    }
    return { aborted: false, stream: nextStream };
  };

  return {
    start,
    stop,
    get isActive() {
      return stream !== null;
    },
    destroy() {
      stop();
      if (boundPagehide && win && typeof win.removeEventListener === "function") {
        win.removeEventListener("pagehide", stop);
        boundPagehide = false;
      }
    },
  };
}

// ── Image loading & pixel prep ───────────────────────────────────────────────

export function resolveMediaUrl(repoPath) {
  const clean = String(repoPath || "").replace(/^\/+/, "");
  const href = typeof location !== "undefined"
    ? location.href
    : "https://webai.show/models/mediapipe-selfie-segmentation/";
  const idx = href.indexOf("/models/");
  if (idx >= 0) {
    return `${href.slice(0, idx + 1)}${clean}`;
  }
  return `../../${clean}`;
}

export function getSourceDimensions(source) {
  if (!source) return { width: 0, height: 0 };
  const width = Number(source.naturalWidth ?? source.videoWidth ?? source.width ?? 0);
  const height = Number(source.naturalHeight ?? source.videoHeight ?? source.height ?? 0);
  return { width, height };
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
    img.onerror = () => reject(new Error(`Failed to load image (${url})`));
    img.src = url;
  });
}

export async function loadUploadedImageFile(file) {
  if (!file) throw new Error("No image file selected.");
  if (file.type && !file.type.startsWith("image/")) {
    throw new Error(`Unsupported file type "${file.type}". Please choose an image.`);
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

export function sourceToRgba(
  source,
  { maxEdge = MAX_PREVIEW_EDGE, exactWidth = 0, exactHeight = 0 } = {},
) {
  const { width: natW, height: natH } = getSourceDimensions(source);
  const check = validateImageDimensions(natW, natH);
  if (!check.ok) throw new Error(check.error);

  const dims = exactWidth > 0 && exactHeight > 0
    ? { width: Math.round(exactWidth), height: Math.round(exactHeight) }
    : computeBoundedDimensions(check.width, check.height, maxEdge);

  const canvas = document.createElement("canvas");
  canvas.width = dims.width;
  canvas.height = dims.height;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.fillStyle = "rgb(255, 255, 255)";
  ctx.fillRect(0, 0, dims.width, dims.height);
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(source, 0, 0, dims.width, dims.height);
  const rgba = ctx.getImageData(0, 0, dims.width, dims.height).data;
  return { rgba, width: dims.width, height: dims.height, canvas };
}

export function prepareYuNetInput(source, maxSide = YUNET_INPUT_SIZE) {
  const { width: natW, height: natH } = getSourceDimensions(source);
  const pad = computePaddedYuNetInput(natW, natH, maxSide);
  const canvas = document.createElement("canvas");
  canvas.width = pad.scaledW;
  canvas.height = pad.scaledH;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.fillStyle = "rgb(255, 255, 255)";
  ctx.fillRect(0, 0, pad.scaledW, pad.scaledH);
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(source, 0, 0, pad.scaledW, pad.scaledH);
  const rgba = ctx.getImageData(0, 0, pad.scaledW, pad.scaledH).data;
  return { rgba, ...pad };
}

/**
 * Render a perturbation transform onto a bounded preview canvas for Wild robustness probes.
 */
export function renderPerturbedInput(source, spec, { maxEdge = 512 } = {}) {
  const { width: natW, height: natH } = getSourceDimensions(source);
  const check = validateImageDimensions(natW, natH);
  if (!check.ok) throw new Error(check.error);
  const { width: w, height: h } = computeBoundedDimensions(check.width, check.height, maxEdge);

  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.fillStyle = "rgb(255, 255, 255)";
  ctx.fillRect(0, 0, w, h);
  ctx.save();

  if (spec?.filter && "filter" in ctx) {
    ctx.filter = spec.filter;
  }

  if (spec?.flipH) {
    ctx.translate(w, 0);
    ctx.scale(-1, 1);
    ctx.drawImage(source, 0, 0, w, h);
  } else if (spec?.cropRatio && spec.cropRatio < 1) {
    const sw = check.width * spec.cropRatio;
    const sh = check.height * spec.cropRatio;
    const sx = (check.width - sw) / 2;
    const sy = (check.height - sh) / 2;
    ctx.drawImage(source, sx, sy, sw, sh, 0, 0, w, h);
  } else {
    ctx.drawImage(source, 0, 0, w, h);
  }
  ctx.restore();

  if (spec?.occlude) {
    const ox = Math.round(spec.occlude.nx * w);
    const oy = Math.round(spec.occlude.ny * h);
    const ow = Math.round(spec.occlude.nw * w);
    const oh = Math.round(spec.occlude.nh * h);
    ctx.fillStyle = "rgb(25, 24, 22)";
    ctx.fillRect(ox, oy, ow, oh);
  }

  const rgba = ctx.getImageData(0, 0, w, h).data;
  return { rgba, width: w, height: h, canvas };
}

// ── Theme tokens & matte compositors (zero raw hex) ──────────────────────────

export function readToken(name, fallback = "currentColor") {
  if (typeof document === "undefined") return fallback;
  const v = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  return v || fallback;
}

function resolveTokenRgb(name, fallback = [63, 53, 232]) {
  const raw = readToken(name, "");
  if (!raw) return fallback;
  const m = raw.match(/(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)/);
  if (m) return [Number(m[1]), Number(m[2]), Number(m[3])];
  if (typeof document !== "undefined") {
    try {
      const c = document.createElement("canvas");
      c.width = 1;
      c.height = 1;
      const cx = c.getContext("2d");
      if (cx) {
        cx.fillStyle = raw;
        cx.fillRect(0, 0, 1, 1);
        const px = cx.getImageData(0, 0, 1, 1).data;
        return [px[0], px[1], px[2]];
      }
    } catch { /* ignore */ }
  }
  return fallback;
}

/**
 * Composite foreground segmentation over the chosen backdrop mode onto `canvas`.
 * Modes: "cutout" (transparent PNG-ready), "blur" (soft background bokeh), "paper" (warm studio),
 *        "accent" (indigo studio), "alpha" (grayscale probability matte), "overlay" (masked tint).
 */
export function compositeSegmentation(
  canvas,
  source,
  alphas,
  maskW = 256,
  maskH = 256,
  {
    mode = "blur",
    threshold = DEFAULT_THRESHOLD,
    feather = DEFAULT_FEATHER,
    blurPx = DEFAULT_BLUR_PX,
    maxEdge = MAX_PREVIEW_EDGE,
  } = {},
) {
  if (!canvas || !source || !alphas?.length) return null;
  const { width: natW, height: natH } = getSourceDimensions(source);
  const check = validateImageDimensions(natW, natH);
  if (!check.ok) return null;

  const { width: w, height: h } = computeBoundedDimensions(check.width, check.height, maxEdge);
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) return null;

  const upAlpha = bilinearUpsampleAlpha(alphas, maskW, maskH, w, h);
  const alphaByte = computeAlphaEdgeFeather(upAlpha, w, h, { threshold, feather });

  const fgCanvas = document.createElement("canvas");
  fgCanvas.width = w;
  fgCanvas.height = h;
  const fgCtx = fgCanvas.getContext("2d", { willReadFrequently: true });
  fgCtx.imageSmoothingQuality = "high";
  fgCtx.drawImage(source, 0, 0, w, h);
  const fgImg = fgCtx.getImageData(0, 0, w, h);
  const fgData = fgImg.data;
  const total = w * h;

  if (mode === "alpha") {
    const out = ctx.createImageData(w, h);
    const dst = out.data;
    for (let i = 0; i < total; i++) {
      const p4 = i * 4;
      const g = Math.round(clamp(upAlpha[i], 0, 1) * 255);
      dst[p4] = g;
      dst[p4 + 1] = g;
      dst[p4 + 2] = g;
      dst[p4 + 3] = 255;
    }
    ctx.putImageData(out, 0, 0);
    return { width: w, height: h };
  }

  if (mode === "overlay") {
    const accentRgb = resolveTokenRgb("--accent", [63, 53, 232]);
    const out = ctx.createImageData(w, h);
    const dst = out.data;
    for (let i = 0; i < total; i++) {
      const p4 = i * 4;
      const a = alphaByte[i] / 255;
      const tint = (1 - a) * 0.58;
      dst[p4] = Math.round(fgData[p4] * (1 - tint) + accentRgb[0] * tint);
      dst[p4 + 1] = Math.round(fgData[p4 + 1] * (1 - tint) + accentRgb[1] * tint);
      dst[p4 + 2] = Math.round(fgData[p4 + 2] * (1 - tint) + accentRgb[2] * tint);
      dst[p4 + 3] = 255;
    }
    ctx.putImageData(out, 0, 0);
    return { width: w, height: h };
  }

  if (mode === "cutout") {
    for (let i = 0; i < total; i++) {
      fgData[i * 4 + 3] = alphaByte[i];
    }
    ctx.clearRect(0, 0, w, h);
    ctx.putImageData(fgImg, 0, 0);
    return { width: w, height: h };
  }

  if (mode === "paper" || mode === "accent") {
    const bgCanvas = document.createElement("canvas");
    bgCanvas.width = w;
    bgCanvas.height = h;
    const bgCtx = bgCanvas.getContext("2d");
    bgCtx.fillStyle = mode === "accent"
      ? readToken("--accent", "rgb(63, 53, 232)")
      : readToken("--bg-secondary", "rgb(242, 239, 232)");
    bgCtx.fillRect(0, 0, w, h);

    for (let i = 0; i < total; i++) {
      fgData[i * 4 + 3] = alphaByte[i];
    }
    fgCtx.putImageData(fgImg, 0, 0);
    ctx.clearRect(0, 0, w, h);
    ctx.drawImage(bgCanvas, 0, 0);
    ctx.drawImage(fgCanvas, 0, 0);
    return { width: w, height: h };
  }

  // Default: "blur" soft bokeh background
  ctx.save();
  ctx.clearRect(0, 0, w, h);
  if ("filter" in ctx) {
    ctx.filter = `blur(${clamp(blurPx, 0, 40)}px)`;
  }
  ctx.drawImage(source, 0, 0, w, h);
  ctx.restore();

  for (let i = 0; i < total; i++) {
    fgData[i * 4 + 3] = alphaByte[i];
  }
  fgCtx.putImageData(fgImg, 0, 0);
  ctx.drawImage(fgCanvas, 0, 0);
  return { width: w, height: h };
}

/** Draw 10-bin alpha probability histogram on canvas using design tokens only. */
export function drawHistogramCanvas(canvas, histogram = [], total = 65536) {
  if (!canvas) return;
  const w = canvas.width || 440;
  const h = canvas.height || 170;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  const bg = readToken("--bg-raised", "rgb(255, 255, 255)");
  const border = readToken("--border", "rgb(226, 221, 211)");
  const muted = readToken("--muted", "rgb(87, 83, 78)");
  const accent = readToken("--accent", "rgb(63, 53, 232)");
  const good = readToken("--good", "rgb(21, 108, 50)");
  const warn = readToken("--warn", "rgb(138, 90, 0)");

  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, w, h);

  const bins = histogram.length || 10;
  const maxVal = Math.max(1, ...histogram);
  const padL = 14;
  const padR = 14;
  const padT = 18;
  const padB = 28;
  const chartW = w - padL - padR;
  const chartH = h - padT - padB;
  const slotW = chartW / bins;
  const barW = Math.max(6, slotW - 6);

  ctx.strokeStyle = border;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(padL, padT + chartH);
  ctx.lineTo(w - padR, padT + chartH);
  ctx.stroke();

  ctx.font = "500 10px ui-monospace, monospace";
  ctx.textAlign = "center";

  for (let i = 0; i < bins; i++) {
    const val = Number(histogram[i]) || 0;
    const bh = (val / maxVal) * chartH;
    const x = padL + i * slotW + (slotW - barW) / 2;
    const y = padT + chartH - bh;
    if (i <= 1) ctx.fillStyle = muted;
    else if (i >= bins - 2) ctx.fillStyle = good;
    else if (i >= 3 && i <= 6) ctx.fillStyle = warn;
    else ctx.fillStyle = accent;

    ctx.fillRect(x, y, barW, Math.max(1, bh));
    const pct = total > 0 ? Math.round((val / total) * 100) : 0;
    if (pct >= 2) {
      ctx.fillStyle = muted;
      ctx.fillText(`${pct}%`, x + barW / 2, Math.max(10, y - 4));
    }
    ctx.fillStyle = muted;
    ctx.fillText(`.${i}`, x + barW / 2, h - 10);
  }
}

/** Draw threshold sweep curve (0.1 -> 0.9) on canvas using design tokens only. */
export function drawThresholdCurveCanvas(
  canvas,
  sweepRows = [],
  activeThreshold = DEFAULT_THRESHOLD,
) {
  if (!canvas) return;
  const w = canvas.width || 480;
  const h = canvas.height || 200;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  const bg = readToken("--bg-raised", "rgb(255, 255, 255)");
  const border = readToken("--border", "rgb(226, 221, 211)");
  const muted = readToken("--muted", "rgb(87, 83, 78)");
  const accent = readToken("--accent", "rgb(63, 53, 232)");
  const good = readToken("--good", "rgb(21, 108, 50)");

  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, w, h);

  const padL = 40;
  const padR = 16;
  const padT = 18;
  const padB = 30;
  const cw = w - padL - padR;
  const ch = h - padT - padB;

  ctx.strokeStyle = border;
  ctx.lineWidth = 1;
  ctx.font = "500 10px ui-monospace, monospace";
  ctx.fillStyle = muted;
  ctx.textAlign = "right";
  for (const pct of [0, 25, 50, 75, 100]) {
    const y = padT + ch - (pct / 100) * ch;
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(padL + cw, y);
    ctx.stroke();
    ctx.fillText(`${pct}%`, padL - 6, y + 3);
  }

  if (!sweepRows.length) return;

  const xFor = (i) => padL + (sweepRows.length > 1 ? (i / (sweepRows.length - 1)) * cw : cw / 2);
  const yFor = (pct) => padT + ch - (clamp(pct, 0, 100) / 100) * ch;

  ctx.strokeStyle = accent;
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  sweepRows.forEach((r, i) => {
    const x = xFor(i);
    const y = yFor(r.fgPct);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();

  ctx.textAlign = "center";
  sweepRows.forEach((r, i) => {
    const x = xFor(i);
    const y = yFor(r.fgPct);
    const isSelected = Math.abs(r.threshold - activeThreshold) < 0.055;
    ctx.fillStyle = isSelected ? good : accent;
    ctx.beginPath();
    ctx.arc(x, y, isSelected ? 5.5 : 3.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = muted;
    ctx.fillText(r.threshold.toFixed(1), x, h - 10);
  });
}

/** Render either a raw 256x256 alpha matte or an amplified |q8 - fp32| diff map onto canvas. */
export function drawAlphaDiffCanvas(canvas, alphasA, alphasB = null, width = 256, height = 256) {
  if (!canvas || !alphasA?.length) return;
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const img = ctx.createImageData(width, height);
  const dst = img.data;
  const total = width * height;
  const badRgb = resolveTokenRgb("--bad", [180, 35, 24]);

  if (!alphasB) {
    for (let i = 0; i < total; i++) {
      const g = Math.round(clamp(alphasA[i], 0, 1) * 255);
      const p4 = i * 4;
      dst[p4] = g;
      dst[p4 + 1] = g;
      dst[p4 + 2] = g;
      dst[p4 + 3] = 255;
    }
  } else {
    for (let i = 0; i < total; i++) {
      const d = clamp(Math.abs((alphasA[i] || 0) - (alphasB[i] || 0)) * 5, 0, 1);
      const p4 = i * 4;
      dst[p4] = Math.round(24 + (badRgb[0] - 24) * d);
      dst[p4 + 1] = Math.round(24 + (badRgb[1] - 24) * d * 0.4);
      dst[p4 + 2] = Math.round(24 + (badRgb[2] - 24) * d * 0.4);
      dst[p4 + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
}

/**
 * Multi-model compositor: combines Stage 1 Selfie Segmentation matte + Stage 2 YuNet face boxes.
 * Modes:
 *   - "face-bokeh": sharp segmented person + sharp detected face boxes + blurred background
 *   - "bystander-blur": sharp primary speaker + blurred non-primary bystander faces + bokeh background
 *   - "all-faces-blur": segmented foreground cutout on studio paper + all faces privacy-blurred
 *   - "inspect": original image with matte tint + YuNet boxes + 5 facial landmarks
 */
export function drawMultiModelPrivacyCanvas(
  canvas,
  source,
  {
    alphas = null,
    maskW = 256,
    maskH = 256,
    faces = [],
    mode = "face-bokeh",
    threshold = DEFAULT_THRESHOLD,
    blurPx = 16,
    maxEdge = MAX_PREVIEW_EDGE,
  } = {},
) {
  if (!canvas || !source) return null;
  const { width: natW, height: natH } = getSourceDimensions(source);
  const check = validateImageDimensions(natW, natH);
  if (!check.ok) return null;

  const { width: w, height: h, scale } = computeBoundedDimensions(
    check.width,
    check.height,
    maxEdge,
  );
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) return null;

  if (mode === "inspect" || !alphas?.length) {
    if (alphas?.length) {
      compositeSegmentation(canvas, source, alphas, maskW, maskH, {
        mode: "overlay",
        threshold,
        feather: DEFAULT_FEATHER,
        maxEdge,
      });
    } else {
      ctx.drawImage(source, 0, 0, w, h);
    }
  } else if (mode === "all-faces-blur") {
    compositeSegmentation(canvas, source, alphas, maskW, maskH, {
      mode: "paper",
      threshold,
      feather: DEFAULT_FEATHER,
      maxEdge,
    });
  } else {
    compositeSegmentation(canvas, source, alphas, maskW, maskH, {
      mode: "blur",
      threshold,
      feather: DEFAULT_FEATHER,
      blurPx,
      maxEdge,
    });
  }

  // Apply face privacy blur or face sharpness protection
  if (faces.length && mode !== "inspect") {
    const blurCanvas = document.createElement("canvas");
    blurCanvas.width = w;
    blurCanvas.height = h;
    const bCtx = blurCanvas.getContext("2d");
    if ("filter" in bCtx) bCtx.filter = `blur(${Math.max(10, blurPx)}px)`;
    bCtx.drawImage(source, 0, 0, w, h);

    for (const face of faces) {
      const fx = Math.max(0, Math.round(face.box.x * scale));
      const fy = Math.max(0, Math.round(face.box.y * scale));
      const fw = Math.max(1, Math.round(face.box.w * scale));
      const fh = Math.max(1, Math.round(face.box.h * scale));
      const shouldBlur = mode === "all-faces-blur" ||
        (mode === "bystander-blur" && !face.isPrimary);

      if (shouldBlur) {
        ctx.save();
        ctx.beginPath();
        ctx.roundRect(fx, fy, fw, fh, Math.min(14, fw * 0.2));
        ctx.clip();
        ctx.drawImage(blurCanvas, fx, fy, fw, fh, fx, fy, fw, fh);
        ctx.restore();
      } else if (mode === "face-bokeh" || (mode === "bystander-blur" && face.isPrimary)) {
        // Ensure face detail stays crisp even near the 256x256 matte perimeter
        ctx.save();
        ctx.beginPath();
        ctx.roundRect(fx, fy, fw, fh, Math.min(12, fw * 0.15));
        ctx.clip();
        ctx.drawImage(source, face.box.x, face.box.y, face.box.w, face.box.h, fx, fy, fw, fh);
        ctx.restore();
      }
    }
  }

  // Draw clean box annotations
  const accent = readToken("--accent", "rgb(63, 53, 232)");
  const good = readToken("--good", "rgb(21, 108, 50)");
  const warn = readToken("--warn", "rgb(138, 90, 0)");
  const ink = readToken("--accent-ink", "rgb(255, 255, 255)");

  ctx.font = "600 12px ui-monospace, monospace";
  ctx.textBaseline = "top";
  faces.forEach((f, idx) => {
    const fx = f.box.x * scale;
    const fy = f.box.y * scale;
    const fw = f.box.w * scale;
    const fh = f.box.h * scale;
    const color = mode === "bystander-blur"
      ? (f.isPrimary ? good : warn)
      : f.isPrimary
      ? good
      : accent;

    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = f.isPrimary ? 2.5 : 2;
    ctx.strokeRect(fx, fy, fw, fh);

    if (mode === "inspect" && Array.isArray(f.landmarks)) {
      ctx.fillStyle = color;
      for (const lm of f.landmarks) {
        ctx.beginPath();
        ctx.arc(lm.x * scale, lm.y * scale, 3, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    const role = f.isPrimary ? "Primary" : "Bystander";
    const tag = `#${idx + 1} ${role} (${Math.round((f.score || 0) * 100)}%)`;
    const tw = ctx.measureText(tag).width + 10;
    const th = 18;
    const lx = Math.max(0, Math.min(w - tw, fx));
    const ly = fy - th >= 0 ? fy - th : Math.min(h - th, fy + 2);
    ctx.fillStyle = color;
    ctx.fillRect(lx, ly, tw, th);
    ctx.fillStyle = ink;
    ctx.fillText(tag, lx + 5, ly + 3);
    ctx.restore();
  });

  return { width: w, height: h, scale };
}

// ── DOM & input wiring helpers (zero HTML string injection) ───────────────────

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text != null) node.textContent = text;
  return node;
}

export function renderPresetStrip(container, presets, onSelect, { activeId = null } = {}) {
  const buttons = presets.map((preset) => {
    const btn = el("button", "ss-sample-btn");
    btn.type = "button";
    btn.dataset.presetId = preset.id;
    btn.setAttribute("aria-pressed", preset.id === activeId ? "true" : "false");
    const img = document.createElement("img");
    img.src = resolveMediaUrl(preset.repoPath);
    img.alt = preset.alt;
    img.loading = preset.id === activeId ? "eager" : "lazy";
    img.decoding = "async";
    img.width = 160;
    img.height = 106;
    btn.append(img, el("span", "", preset.label));
    btn.addEventListener("click", () => onSelect(preset));
    return btn;
  });
  container.replaceChildren(...buttons);
  return {
    markActive(id) {
      for (const b of buttons) {
        b.setAttribute("aria-pressed", b.dataset.presetId === id ? "true" : "false");
      }
    },
    setDisabled(disabled) {
      for (const b of buttons) b.disabled = Boolean(disabled);
    },
  };
}

/**
 * Drag-and-drop on a full-hitbox <label> upload zone.
 * Calls e.preventDefault() WITHOUT e.stopPropagation() and clears .is-drag on capture-phase
 * window drop / dragend so overlays never stay stuck.
 */
export function wireDropZone(
  zone,
  input,
  onFiles,
  { onReject = null, win = typeof window !== "undefined" ? window : null } = {},
) {
  if (!zone || !input) return () => {};
  const onClearDrag = () => zone.classList.remove("is-drag");
  const onOver = (e) => {
    e.preventDefault();
    if (!input.disabled) zone.classList.add("is-drag");
  };
  const onLeave = () => onClearDrag();
  const onDrop = (e) => {
    e.preventDefault();
    onClearDrag();
    if (input.disabled) return;
    const raw = [...(e.dataTransfer?.files || [])];
    const files = raw.filter((f) => !f.type || f.type.startsWith("image/"));
    if (files.length) onFiles(input.multiple ? files : files.slice(0, 1));
    else if (raw.length && onReject) {
      onReject(`Unsupported file type "${raw[0].type}". Please drop an image file.`);
    }
  };
  const onChange = () => {
    onClearDrag();
    const files = [...(input.files || [])];
    input.value = "";
    if (files.length) onFiles(files);
  };
  zone.addEventListener("dragover", onOver);
  zone.addEventListener("dragleave", onLeave);
  zone.addEventListener("drop", onDrop);
  input.addEventListener("change", onChange);
  if (win && typeof win.addEventListener === "function") {
    win.addEventListener("drop", onClearDrag, true);
    win.addEventListener("dragend", onClearDrag, true);
  }
  return () => {
    zone.removeEventListener("dragover", onOver);
    zone.removeEventListener("dragleave", onLeave);
    zone.removeEventListener("drop", onDrop);
    input.removeEventListener("change", onChange);
    if (win && typeof win.removeEventListener === "function") {
      win.removeEventListener("drop", onClearDrag, true);
      win.removeEventListener("dragend", onClearDrag, true);
    }
  };
}

/**
 * Ctrl/Cmd+V image paste handler on window checking e.defaultPrevented & editable targets.
 */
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
    if (e.defaultPrevented || isBusy()) return;
    const active = doc?.activeElement;
    if (
      active &&
      (active.tagName === "INPUT" || active.tagName === "TEXTAREA" || active.isContentEditable) &&
      active.type !== "file"
    ) {
      return;
    }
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

// ── Tracked downloads + cooperative yield ────────────────────────────────────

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

export function canvasToPngBlob(canvas) {
  return new Promise((resolve, reject) => {
    canvas.toBlob((blob) => {
      if (blob) resolve(blob);
      else reject(new Error("Could not encode PNG image."));
    }, "image/png");
  });
}

export async function yieldToMain() {
  if (typeof globalThis.scheduler?.yield === "function") await globalThis.scheduler.yield();
  else await new Promise((resolve) => setTimeout(resolve, 0));
}
