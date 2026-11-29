// SAM ViT-Base — lifecycle-safe Web Worker clients, ImageBitmap cleanup, 5-input UX helpers,
// and zero-hex design-token canvas renderers shared across all 5 routes:
//   SamBaseEngine       -> ./worker.js (Xenova/sam-vit-base, 105.99 MB WASM q8, FIFO + embed cache)
//   SlimSamStageClient  -> ../slimsam-segment-anything/worker.js (Xenova/slimsam-77-uniform, terminate() on Release)
//   createCamGuard()    -> _startGen abort + videoEl.play() try/catch + pagehide track cleanup
//   wireDropZone()      -> drag-drop without stopPropagation() + capture-phase cleanup
//   wirePasteImage()    -> window paste checking !e.defaultPrevented
//
// DOM-only node construction (zero .innerHTML), zero raw hex colours (tokens read from CSS).

import {
  clampNormPoint,
  computeBoundedDimensions,
  computeMaskMetrics,
  DEFAULT_MASK_RGB,
  DEVICE,
  DTYPE,
  labelAmbiguityMasks,
  MAX_WORKING_EDGE,
  Q8_SIZE_MB,
  SLIMSAM_SIZE_MB,
  validateImageDimensions,
} from "./sam-base-core.mjs";

const SAM_BASE_WORKER_URL = new URL("./worker.js", import.meta.url);
const SLIMSAM_WORKER_URL = new URL("../slimsam-segment-anything/worker.js", import.meta.url);

function makeDisposeError(reason) {
  const err = new Error(reason);
  err.isDisposed = true;
  return err;
}

/** Safely close all ImageBitmap overlays on a segment result to avoid GPU memory leaks. */
export function closeSegmentOverlays(result) {
  if (!result) return;
  if (Array.isArray(result.overlays)) {
    for (const bm of result.overlays) {
      try {
        bm?.close?.();
      } catch { /* ignore */ }
    }
  }
  if (result.overlay) {
    try {
      result.overlay.close?.();
    } catch { /* ignore */ }
  }
}

// ── Shared FIFO Worker Client Base ───────────────────────────────────────────

class FifoSamClient {
  constructor({ workerFactory = null, url, name, defaultSizeMB, supportsDisposeMessage = true }) {
    this._workerFactory = workerFactory;
    this._url = url;
    this._name = name;
    this._supportsDisposeMessage = supportsDisposeMessage;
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
    this.device = DEVICE;
    this.dtype = DTYPE;
    this.sizeMB = defaultSizeMB;
  }

  _info() {
    return { device: this.device, dtype: this.dtype, sizeMB: this.sizeMB };
  }

  _ensureWorker() {
    if (this.worker) return this.worker;
    const worker = this._workerFactory
      ? this._workerFactory(this._url)
      : new Worker(this._url, { type: "module" });
    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err, { sendDispose: false });
    };
    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) {
        // Close any orphaned ImageBitmaps sent by a stale/disposed worker.
        closeSegmentOverlays(e.data);
        return;
      }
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
      if (sendDispose && this._supportsDisposeMessage) {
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

  _settle(id, fn, msgForCleanup = null) {
    const job = this._pending.get(id);
    if (!job) {
      closeSegmentOverlays(msgForCleanup);
      return;
    }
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
      this._teardownWorker(err, { sendDispose: false });
    } else {
      const firstKey = this._pending.keys().next().value;
      if (firstKey != null) this._settle(firstKey, (job) => job.reject(err));
    }
  }

  load(onProgress, extra = {}) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) return Promise.resolve(this._info());
    const worker = this._ensureWorker();
    if (this._loadWaiters.length > 0) {
      return new Promise((resolve, reject) => {
        this._loadWaiters.push({ resolve, reject });
      });
    }
    const loadId = ++this._loadId;
    this._activeLoadId = loadId;
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      worker.postMessage({ type: "load", loadId, ...extra });
    });
  }

  _enqueue(payload, transfer = [], extraMeta = {}) {
    return new Promise((resolve, reject) => {
      this._queue.push({ id: payload.id, payload, transfer, resolve, reject, ...extraMeta });
      this._pumpQueue();
    });
  }

  dispose(reason = `${this._name} disposed`) {
    this._teardownWorker(makeDisposeError(reason), { sendDispose: this._supportsDisposeMessage });
  }
}

// ── SamBaseEngine (./worker.js — Xenova/sam-vit-base) ────────────────────────

export class SamBaseEngine extends FifoSamClient {
  constructor({ workerFactory = null } = {}) {
    super({
      workerFactory,
      url: SAM_BASE_WORKER_URL,
      name: "SAM ViT-Base",
      defaultSizeMB: Q8_SIZE_MB,
      supportsDisposeMessage: true,
    });
  }

  _onMessage(msg) {
    if (!msg) return;
    switch (msg.type) {
      case "progress":
        this.onProgress?.(msg.p);
        break;
      case "ready":
        if (
          msg.loadId != null && this._activeLoadId != null && msg.loadId !== this._activeLoadId
        ) {
          break;
        }
        this.device = msg.device || DEVICE;
        this.dtype = msg.dtype || DTYPE;
        this.sizeMB = msg.sizeMB ?? Q8_SIZE_MB;
        this._resolveReady(this._info());
        break;
      case "embedded":
        if (msg.id == null) return;
        this._settle(msg.id, (job) => {
          job.resolve({
            imageKey: msg.imageKey || "",
            originalSize: msg.originalSize || [0, 0],
            reshapedSize: msg.reshapedSize || [0, 0],
            embeddingDims: msg.embeddingDims || [1, 256, 64, 64],
            ms: Number(msg.ms) || 0,
            cached: Boolean(msg.cached),
            device: msg.device || this.device,
            dtype: msg.dtype || this.dtype,
            sizeMB: msg.sizeMB ?? this.sizeMB,
          });
        });
        break;
      case "result":
        if (msg.id == null) {
          closeSegmentOverlays(msg);
          return;
        }
        this._settle(
          msg.id,
          (job) => {
            const width = Number(msg.width) || 0;
            const height = Number(msg.height) || 0;
            const scores = Array.isArray(msg.scores) ? msg.scores : [];
            const areas = Array.isArray(msg.areas) ? msg.areas : [];
            const labeled = labelAmbiguityMasks(scores, areas, width, height);
            const masks = Array.isArray(msg.masks) ? msg.masks : [];
            const overlays = Array.isArray(msg.overlays) ? msg.overlays : [];
            const bestIndex = Number.isInteger(msg.bestIndex) ? msg.bestIndex : labeled.bestIndex;
            const bestMask = masks[bestIndex] || masks[0] || null;
            const bestMetrics = bestMask ? computeMaskMetrics(bestMask, width, height) : null;
            job.resolve({
              width,
              height,
              masks,
              overlays,
              areas,
              scores,
              candidates: labeled.candidates,
              bestIndex,
              bestScore: scores[bestIndex] ?? 0,
              bestMask,
              bestOverlay: overlays[bestIndex] || overlays[0] || null,
              bestMetrics,
              numMasks: Number(msg.numMasks) || masks.length,
              nanCount: (Number(msg.nanCount) || 0) + labeled.nanCount,
              points: Array.isArray(msg.points) ? msg.points : [],
              ms: Number(msg.ms) || 0,
              device: msg.device || this.device,
              dtype: msg.dtype || this.dtype,
              sizeMB: msg.sizeMB ?? this.sizeMB,
            });
          },
          msg,
        );
        break;
      case "error":
        this._handleError(msg);
        break;
    }
  }

  embed({ rgba, width, height, imageKey = "" } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("SAM ViT-Base is not initialised yet."));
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
        type: "embed",
        id,
        imageKey,
        rgba: copy,
        width: check.width,
        height: check.height,
      },
      [copy.buffer],
    );
  }

  segment({ points = [], overlayRgb = DEFAULT_MASK_RGB } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("SAM ViT-Base is not initialised yet."));
    }
    const cleanPoints = (Array.isArray(points) ? points : []).map(clampNormPoint);
    if (!cleanPoints.length) {
      return Promise.reject(new Error("At least one prompt point is required."));
    }
    const id = ++this._id;
    return this._enqueue({
      type: "segment",
      id,
      points: cleanPoints,
      overlayRgb,
    });
  }
}

// ── SlimSamStageClient (reuses ../slimsam-segment-anything/worker.js) ────────
// Note: ../slimsam-segment-anything/worker.js only handles load/embed/segment (no dispose message),
// so supportsDisposeMessage is false and dispose() cleanly calls worker.terminate().

export class SlimSamStageClient extends FifoSamClient {
  constructor({ workerFactory = null } = {}) {
    super({
      workerFactory,
      url: SLIMSAM_WORKER_URL,
      name: "SlimSAM-77",
      defaultSizeMB: SLIMSAM_SIZE_MB,
      supportsDisposeMessage: false,
    });
    this._cachedImageKey = null;
    this._cachedSize = null;
  }

  _onMessage(msg) {
    if (!msg) return;
    switch (msg.type) {
      case "progress":
        this.onProgress?.(msg.p);
        break;
      case "ready":
        this.device = msg.device || DEVICE;
        this.dtype = "q8/fp32";
        this.sizeMB = SLIMSAM_SIZE_MB;
        this._resolveReady(this._info());
        break;
      case "embedded":
        if (msg.id == null) return;
        this._settle(msg.id, (job) => {
          this._cachedImageKey = job.imageKey || null;
          this._cachedSize = msg.originalSize || [0, 0];
          job.resolve({
            imageKey: this._cachedImageKey || "",
            originalSize: this._cachedSize,
            ms: Number(msg.ms) || 0,
            cached: false,
            device: msg.device || this.device,
            dtype: this.dtype,
            sizeMB: this.sizeMB,
          });
        });
        break;
      case "result":
        if (msg.id == null) {
          closeSegmentOverlays(msg);
          return;
        }
        this._settle(
          msg.id,
          (job) => {
            const width = Number(msg.width) || 0;
            const height = Number(msg.height) || 0;
            const mask = msg.mask instanceof Uint8Array ? msg.mask : new Uint8Array(msg.mask || 0);
            const allScores = Array.isArray(msg.allScores)
              ? msg.allScores
              : [Number(msg.score) || 0];
            let nanCount = 0;
            for (const s of allScores) {
              if (!Number.isFinite(Number(s))) nanCount += 1;
            }
            const score = Number.isFinite(Number(msg.score)) ? Number(msg.score) : 0;
            const metrics = width > 0 && height > 0
              ? computeMaskMetrics(mask, width, height)
              : null;
            job.resolve({
              width,
              height,
              mask,
              overlay: msg.overlay || null,
              score,
              allScores,
              bestIndex: Number(msg.bestIndex) || 0,
              numMasks: Number(msg.numMasks) || allScores.length,
              area: Number(msg.area) || metrics?.area || 0,
              metrics,
              nanCount,
              ms: Number(msg.ms) || 0,
              device: msg.device || this.device,
              dtype: this.dtype,
              sizeMB: this.sizeMB,
            });
          },
          msg,
        );
        break;
      case "error":
        this._handleError(msg);
        break;
    }
  }

  embed({ dataUrl, imageKey = "" } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("SlimSAM-77 is not initialised yet."));
    }
    if (!dataUrl) return Promise.reject(new Error("No image URL provided for SlimSAM-77."));
    if (imageKey && this._cachedImageKey === imageKey && this._cachedSize) {
      return Promise.resolve({
        imageKey,
        originalSize: this._cachedSize,
        ms: 0,
        cached: true,
        device: this.device,
        dtype: this.dtype,
        sizeMB: this.sizeMB,
      });
    }
    const id = ++this._id;
    return this._enqueue({ type: "embed", id, image: dataUrl }, [], { imageKey });
  }

  segment({ points = [] } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("SlimSAM-77 is not initialised yet."));
    }
    const cleanPoints = (Array.isArray(points) ? points : []).map(clampNormPoint);
    if (!cleanPoints.length) {
      return Promise.reject(new Error("At least one prompt point is required."));
    }
    const id = ++this._id;
    return this._enqueue({ type: "segment", id, points: cleanPoints });
  }

  dispose(reason = "SlimSAM-77 disposed") {
    this._cachedImageKey = null;
    this._cachedSize = null;
    super.dispose(reason);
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

  function detachVideo(videoEl, stream) {
    if (!videoEl || (stream && videoEl.srcObject !== stream)) return;
    try {
      videoEl.pause?.();
      videoEl.srcObject = null;
    } catch { /* ignore */ }
  }

  function stop() {
    _startGen += 1;
    const prev = activeStream;
    activeStream = null;
    stopTracks(prev);
    if (activeVideo) {
      detachVideo(activeVideo, null);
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
      video: { facingMode: "environment", width: { ideal: 960 }, height: { ideal: 720 } },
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
    let stream;
    try {
      stream = await getUserMedia(constraints);
    } catch (err) {
      if (myGen !== _startGen) return { aborted: true, stream: null };
      throw err;
    }
    if (myGen !== _startGen) {
      stopTracks(stream);
      return { aborted: true, stream: null };
    }
    activeStream = stream;
    activeVideo = videoEl || null;
    if (videoEl) {
      try {
        videoEl.srcObject = stream;
        if (typeof videoEl.play === "function") await videoEl.play();
      } catch (err) {
        stopTracks(stream);
        if (activeStream === stream) activeStream = null;
        if (activeVideo === videoEl) activeVideo = null;
        detachVideo(videoEl, stream);
        if (myGen !== _startGen) return { aborted: true, stream: null };
        throw err;
      }
      if (myGen !== _startGen) {
        stopTracks(stream);
        if (activeStream === stream) activeStream = null;
        if (activeVideo === videoEl) activeVideo = null;
        detachVideo(videoEl, stream);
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

// ── Media path resolution, image decoding & pixel prep ───────────────────────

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
      reject(new Error("Could not decode image. Use a valid PNG, JPEG, or WebP photo."));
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
    return { img, objectUrl, name: file.name || "Pasted image" };
  } catch (err) {
    try {
      URL.revokeObjectURL(objectUrl);
    } catch { /* ignore */ }
    throw err;
  }
}

export function getSourceDimensions(source) {
  if (!source) return { width: 0, height: 0 };
  return {
    width: source.videoWidth || source.naturalWidth || source.width || 0,
    height: source.videoHeight || source.naturalHeight || source.height || 0,
  };
}

/** Deterministic PRNG for reproducible sensor grain stress tests on Wild. */
function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Rasterize an image/canvas source bounded to maxEdge (<= 960px) with optional degradation filter/noise. */
export function sourceToWorkingFrame(
  source,
  { maxEdge = MAX_WORKING_EDGE, filter = "none", noiseAmp = 0 } = {},
) {
  const { width: natW, height: natH } = getSourceDimensions(source);
  const check = validateImageDimensions(natW, natH);
  if (!check.ok) throw new Error(check.error);
  const dims = computeBoundedDimensions(check.width, check.height, maxEdge);

  const canvas = document.createElement("canvas");
  canvas.width = dims.width;
  canvas.height = dims.height;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) throw new Error("2D canvas context unavailable.");
  ctx.fillStyle = "rgb(255, 255, 255)";
  ctx.fillRect(0, 0, dims.width, dims.height);
  ctx.imageSmoothingQuality = "high";
  ctx.filter = filter && filter !== "none" ? filter : "none";
  ctx.drawImage(source, 0, 0, dims.width, dims.height);
  ctx.filter = "none";

  const imgData = ctx.getImageData(0, 0, dims.width, dims.height);
  if (noiseAmp > 0) {
    const d = imgData.data;
    const rand = mulberry32(2026);
    for (let i = 0; i < d.length; i += 4) {
      const n = (rand() - 0.5) * 2 * noiseAmp;
      d[i] = Math.max(0, Math.min(255, Math.round(d[i] + n)));
      d[i + 1] = Math.max(0, Math.min(255, Math.round(d[i + 1] + n)));
      d[i + 2] = Math.max(0, Math.min(255, Math.round(d[i + 2] + n)));
    }
    ctx.putImageData(imgData, 0, 0);
  }

  return {
    rgba: imgData.data,
    width: dims.width,
    height: dims.height,
    canvas,
  };
}

export function canvasToDataUrl(canvas, type = "image/jpeg", quality = 0.92) {
  return canvas.toDataURL(type, quality);
}

// ── Theme tokens & Canvas renderers (zero raw hex) ───────────────────────────

export function readToken(name, fallback = "currentColor") {
  if (typeof document === "undefined") return fallback;
  const v = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  return v || fallback;
}

/** Parse any CSS rgb()/rgba() string into [r, g, b] for worker overlay tinting. */
export function parseCssRgb(cssColor, fallback = DEFAULT_MASK_RGB) {
  const m = String(cssColor || "").match(/rgba?\(\s*([\d.]+)[\s,]+([\d.]+)[\s,]+([\d.]+)/i);
  if (!m) return fallback;
  return [Math.round(Number(m[1])), Math.round(Number(m[2])), Math.round(Number(m[3]))];
}

export function resolveAccentRgb() {
  if (typeof document === "undefined") return DEFAULT_MASK_RGB;
  const probe = document.createElement("span");
  probe.style.color = "var(--accent)";
  probe.style.display = "none";
  document.body?.append(probe);
  const computed = getComputedStyle(probe).color;
  probe.remove();
  return parseCssRgb(computed, DEFAULT_MASK_RGB);
}

/** Convert a pointer click/tap on a canvas into normalized [0,1] image coordinates. */
export function eventToNorm(canvas, evt) {
  const rect = canvas.getBoundingClientRect();
  if (!rect.width || !rect.height) return { x: 0.5, y: 0.5 };
  const x = (evt.clientX - rect.left) / rect.width;
  const y = (evt.clientY - rect.top) / rect.height;
  return {
    x: Math.min(1, Math.max(0, x)),
    y: Math.min(1, Math.max(0, y)),
  };
}

/**
 * Draw the source frame + worker-baked ImageBitmap mask overlay (single drawImage, zero per-pixel
 * main-thread loops) + accessible positive/negative prompt pins + optional keyboard crosshair.
 */
export function drawInteractiveStage(
  canvas,
  source,
  { overlay = null, width = 0, height = 0, points = [], crosshair = null } = {},
) {
  if (!canvas || !source) return;
  const dims = getSourceDimensions(source);
  const w = width || dims.width;
  const h = height || dims.height;
  if (!w || !h) return;
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  ctx.clearRect(0, 0, w, h);
  ctx.drawImage(source, 0, 0, w, h);

  if (overlay) {
    try {
      ctx.drawImage(overlay, 0, 0, w, h);
    } catch { /* ignore closed bitmap */ }
  }

  const accent = readToken("--accent", "rgb(63, 53, 232)");
  const good = readToken("--good", "rgb(19, 122, 68)");
  const bad = readToken("--bad", "rgb(180, 35, 24)");
  const raised = readToken("--bg-raised", "rgb(255, 255, 255)");
  const rad = Math.max(7, Math.round(Math.min(w, h) / 68));
  const strokeW = Math.max(2, Math.round(rad / 3));

  if (crosshair) {
    const cx = crosshair.x * w;
    const cy = crosshair.y * h;
    const arm = Math.max(12, rad * 1.9);
    ctx.save();
    ctx.strokeStyle = raised;
    ctx.lineWidth = strokeW + 2;
    ctx.beginPath();
    ctx.moveTo(cx - arm, cy);
    ctx.lineTo(cx + arm, cy);
    ctx.moveTo(cx, cy - arm);
    ctx.lineTo(cx, cy + arm);
    ctx.stroke();

    ctx.strokeStyle = accent;
    ctx.lineWidth = strokeW;
    ctx.beginPath();
    ctx.moveTo(cx - arm, cy);
    ctx.lineTo(cx + arm, cy);
    ctx.moveTo(cx, cy - arm);
    ctx.lineTo(cx, cy + arm);
    ctx.stroke();
    ctx.restore();
  }

  for (const p of points) {
    const px = p.x * w;
    const py = p.y * h;
    const isNeg = Number(p.label) === 0;
    ctx.save();
    ctx.beginPath();
    ctx.arc(px, py, rad, 0, Math.PI * 2);
    ctx.fillStyle = isNeg ? bad : good;
    ctx.fill();
    ctx.lineWidth = strokeW;
    ctx.strokeStyle = raised;
    ctx.stroke();

    // Draw crisp + or - glyph inside pin for colour-blind accessibility.
    const sym = rad * 0.5;
    ctx.strokeStyle = raised;
    ctx.lineWidth = Math.max(2, strokeW * 0.85);
    ctx.beginPath();
    ctx.moveTo(px - sym, py);
    ctx.lineTo(px + sym, py);
    if (!isNeg) {
      ctx.moveTo(px, py - sym);
      ctx.lineTo(px, py + sym);
    }
    ctx.stroke();
    ctx.restore();
  }
}

/**
 * Draw a side-by-side mask overlap diff on multi-model/:
 *   Shared pixels (both SlimSAM & SAM ViT-Base) -> --accent
 *   SlimSAM-only pixels                         -> --warn
 *   SAM ViT-Base-only pixels                    -> --good
 */
export function drawMaskDiffCanvas(canvas, source, maskA, maskB, width, height) {
  if (!canvas || !source || !maskA || !maskB || !width || !height) return;
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  ctx.drawImage(source, 0, 0, width, height);

  const probeColor = (token, fb) => {
    const span = document.createElement("span");
    span.style.color = `var(${token})`;
    span.style.display = "none";
    document.body?.append(span);
    const c = getComputedStyle(span).color;
    span.remove();
    return parseCssRgb(c, fb);
  };

  const cBoth = probeColor("--accent", [63, 53, 232]);
  const cOnlyA = probeColor("--warn", [180, 110, 16]);
  const cOnlyB = probeColor("--good", [19, 122, 68]);

  const overlayCanvas = document.createElement("canvas");
  overlayCanvas.width = width;
  overlayCanvas.height = height;
  const octx = overlayCanvas.getContext("2d");
  const imgData = octx.createImageData(width, height);
  const d = imgData.data;
  const n = width * height;
  for (let i = 0; i < n; i++) {
    const a = maskA[i] ? 1 : 0;
    const b = maskB[i] ? 1 : 0;
    if (!a && !b) continue;
    const j = i * 4;
    if (a && b) {
      d[j] = cBoth[0];
      d[j + 1] = cBoth[1];
      d[j + 2] = cBoth[2];
      d[j + 3] = 120;
    } else if (a) {
      d[j] = cOnlyA[0];
      d[j + 1] = cOnlyA[1];
      d[j + 2] = cOnlyA[2];
      d[j + 3] = 175;
    } else {
      d[j] = cOnlyB[0];
      d[j + 1] = cOnlyB[1];
      d[j + 2] = cOnlyB[2];
      d[j + 3] = 175;
    }
  }
  octx.putImageData(imgData, 0, 0);
  ctx.drawImage(overlayCanvas, 0, 0);
}

/** Build a transparent RGBA cutout canvas from a source image and HxW 0/1 mask plane. */
export function renderCutoutCanvas(
  source,
  plane,
  width,
  height,
  { cropToMask = false, padding = 10 } = {},
) {
  const full = document.createElement("canvas");
  full.width = width;
  full.height = height;
  const ctx = full.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(source, 0, 0, width, height);
  const imgData = ctx.getImageData(0, 0, width, height);
  const d = imgData.data;
  let minX = width;
  let minY = height;
  let maxX = -1;
  let maxY = -1;
  for (let y = 0; y < height; y++) {
    const rowOff = y * width;
    for (let x = 0; x < width; x++) {
      const i = rowOff + x;
      if (!plane[i]) {
        d[i * 4 + 3] = 0;
      } else {
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
  }
  ctx.putImageData(imgData, 0, 0);

  if (!cropToMask || maxX < minX || maxY < minY) return full;
  const pad = Math.max(0, Math.round(padding));
  const sx = Math.max(0, minX - pad);
  const sy = Math.max(0, minY - pad);
  const sw = Math.min(width - sx, maxX - minX + 1 + pad * 2);
  const sh = Math.min(height - sy, maxY - minY + 1 + pad * 2);
  const cropped = document.createElement("canvas");
  cropped.width = Math.max(1, sw);
  cropped.height = Math.max(1, sh);
  cropped.getContext("2d").drawImage(full, sx, sy, sw, sh, 0, 0, cropped.width, cropped.height);
  return cropped;
}

export function canvasToPngBlob(canvas) {
  return new Promise((resolve, reject) => {
    canvas.toBlob((blob) => {
      if (blob) resolve(blob);
      else reject(new Error("Could not encode PNG cutout."));
    }, "image/png");
  });
}

// ── DOM & 5-Input UX Helpers (zero .innerHTML) ───────────────────────────────

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text != null) node.textContent = text;
  return node;
}

export function renderPresetStrip(container, presets, onSelect, { activeId = null } = {}) {
  const buttons = presets.map((preset) => {
    const btn = el("button", "sam-sample-btn");
    btn.type = "button";
    btn.dataset.presetId = preset.id;
    btn.setAttribute("aria-pressed", preset.id === activeId ? "true" : "false");
    const img = document.createElement("img");
    img.src = resolveMediaUrl(preset.repoPath);
    img.alt = preset.alt;
    img.loading = "lazy";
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

/** Reusable collapsible live camera capture widget backed by createCamGuard(). */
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
    setCamStatus("Requesting camera access — approve the browser prompt…");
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
      const name = err?.name || "";
      const msg = name === "NotAllowedError"
        ? "Camera permission denied. Allow access in site settings, or upload/drop an image."
        : name === "NotFoundError"
        ? "No camera device found. Upload, drop, or paste an image instead."
        : `Camera unavailable: ${err?.message || err}`;
      setCamStatus(msg, { err: true });
    }
  }

  function capture() {
    if (!camActive || isBusy() || !videoEl?.videoWidth) return;
    const c = document.createElement("canvas");
    c.width = videoEl.videoWidth;
    c.height = videoEl.videoHeight;
    c.getContext("2d").drawImage(videoEl, 0, 0);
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

/**
 * Drag-and-drop on a full-hitbox <label> upload zone.
 * Calls e.preventDefault() WITHOUT e.stopPropagation() + capture-phase window drop/dragend cleanup.
 */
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
    e.preventDefault();
    onClearDrag();
    const raw = [...(e.dataTransfer?.files || [])];
    if (input.disabled || isLocked()) {
      if (raw.length && onReject) {
        onReject("Busy processing the current image — please wait before dropping new files.", {
          locked: true,
        });
      }
      return;
    }
    const files = raw.filter((f) => !f.type || f.type.startsWith("image/"));
    if (files.length) onFiles(input.multiple ? files : files.slice(0, 1));
    else if (raw.length && onReject) {
      onReject(
        `Unsupported file type "${raw[0].type || "unknown"}". Please drop an image file.`,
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
        onReject("Busy processing the current image — please wait before selecting new files.", {
          locked: true,
        });
      }
      return;
    }
    if (files.length) onFiles(files);
  };
  zone.addEventListener("dragover", onOver);
  zone.addEventListener("dragleave", onLeave);
  zone.addEventListener("drop", onDrop);
  input.addEventListener("change", onChange);
  if (win && typeof win.addEventListener === "function") {
    win.addEventListener("drop", onClearDrag, true);
    win.addEventListener("dragend", onClearDrag);
  }
  return () => {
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

/**
 * Window paste listener checking !e.defaultPrevented and ignoring editable inputs.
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

/** scheduler.yield() with setTimeout(0) fallback (modern-web-guidance: break-up-long-tasks). */
export async function yieldToMain() {
  if (typeof globalThis.scheduler?.yield === "function") await globalThis.scheduler.yield();
  else await new Promise((resolve) => setTimeout(resolve, 0));
}
