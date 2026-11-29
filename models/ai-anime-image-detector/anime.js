// AI Anime Image Detector ViT — lifecycle-safe Web Worker clients + DOM/canvas helpers
// shared across all 5 routes:
//   AnimeDetectorEngine → ./worker.js (@huggingface/transformers@4.3.0 local pin, 88.94 MB q8 WASM)
//   TinyClipStageClient → ../tinyclip-vit-8m-16-text-3m-yfcc15m/worker.js (24.28 MB q8 WASM)
//   createCamGuard()    → _startGen abort + play() try/catch + pagehide cleanup
//
// DOM-only node construction (zero .innerHTML), zero raw hex colours (reads CSS tokens).

import {
  analyzeDetection,
  buildPerturbationFilter,
  clamp,
  CLASS_LABELS,
  computeBoundedDimensions,
  DEVICE,
  DTYPE,
  flattenRgbaToWhiteRgb,
  formatPct,
  INPUT_SIZE,
  MAX_PREP_EDGE,
  PATCH_GRID,
  Q8_SIZE_MB,
  svgToDataUrl,
  TINYCLIP_SIZE_MB,
  validateImageDimensions,
} from "./anime-core.mjs";

const ANIME_WORKER_URL = new URL("./worker.js", import.meta.url);
const TINYCLIP_WORKER_URL = new URL(
  "../tinyclip-vit-8m-16-text-3m-yfcc15m/worker.js",
  import.meta.url,
);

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
      e?.preventDefault?.();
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

  load(onProgress, extra = {}, { forceReload = false } = {}) {
    if (onProgress) this.onProgress = onProgress;
    if (!forceReload && this.ready && this.worker) return Promise.resolve(this._info());
    if (forceReload) this.ready = false;
    const worker = this._ensureWorker();
    if (!forceReload && this._loadWaiters.length > 0) {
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

// ── AnimeDetectorEngine (./worker.js) ────────────────────────────────────────

export class AnimeDetectorEngine extends FifoWorkerClient {
  constructor({ workerFactory = null } = {}) {
    super({ workerFactory, url: ANIME_WORKER_URL, name: "AI Anime Image Detector ViT" });
    this.device = DEVICE;
    this.dtype = DTYPE;
    this.sizeMB = Q8_SIZE_MB;
  }

  _info() {
    return { device: this.device, dtype: this.dtype, sizeMB: this.sizeMB };
  }

  load(onProgress) {
    return super.load(onProgress, { dtype: DTYPE });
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
        this.sizeMB = msg.sizeMB ?? Q8_SIZE_MB;
        this._resolveReady(this._info());
        break;
      case "result":
        if (msg.id == null) return;
        this._settle(msg.id, (job) => {
          const analysis = analyzeDetection(msg.scores, { logits: msg.logits });
          job.resolve({
            scores: Array.isArray(msg.scores) ? msg.scores : [],
            logits: Array.isArray(msg.logits) ? msg.logits : null,
            analysis,
            nanCount: (Number(msg.nanCount) || 0) + analysis.nanCount,
            ms: Number(msg.ms) || 0,
            prepMs: Number(msg.prepMs) || 0,
            device: msg.device || this.device,
            dtype: msg.dtype || this.dtype,
            sizeMB: msg.sizeMB ?? this.sizeMB,
            width: Number(msg.width) || job.width || 0,
            height: Number(msg.height) || job.height || 0,
          });
        });
        break;
      case "error":
        this._handleError(msg);
        break;
    }
  }

  classify({ rgba, width, height } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("AI Anime Image Detector ViT is not initialised yet."));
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
        type: "classify",
        id,
        rgba: copy,
        width: check.width,
        height: check.height,
      },
      [copy.buffer],
      { width: check.width, height: check.height },
    );
  }
}

// ── TinyClipStageClient (reuses ../tinyclip-vit-8m-16-text-3m-yfcc15m/worker.js)

export class TinyClipStageClient extends FifoWorkerClient {
  constructor({ workerFactory = null } = {}) {
    super({ workerFactory, url: TINYCLIP_WORKER_URL, name: "TinyCLIP ViT-8M/16" });
    this.device = "wasm";
    this.dtype = "q8";
    this.sizeMB = TINYCLIP_SIZE_MB;
  }

  _info() {
    return { device: this.device, dtype: this.dtype, sizeMB: this.sizeMB };
  }

  load(onProgress) {
    return super.load(onProgress, { dtype: "q8" });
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
        this.dtype = msg.dtype || "q8";
        this.sizeMB = msg.sizeMB ?? TINYCLIP_SIZE_MB;
        this._resolveReady(this._info());
        break;
      case "result":
        if (msg.id == null) return;
        this._settle(msg.id, (job) => {
          const labels = Array.isArray(msg.labels) ? msg.labels : job.labels || [];
          const rawScores = Array.isArray(msg.scores) ? msg.scores : [];
          const pairs = labels
            .map((label, i) => ({ label, score: Number(rawScores[i]) || 0 }))
            .sort((a, b) => b.score - a.score);
          job.resolve({
            scores: pairs,
            logits: Array.isArray(msg.logits) ? msg.logits : null,
            cosines: Array.isArray(msg.cosines) ? msg.cosines : null,
            nanCount: Number(msg.nanCount) || 0,
            ms: Number(msg.ms) || 0,
            device: msg.device || this.device,
            dtype: msg.dtype || this.dtype,
            sizeMB: msg.sizeMB ?? this.sizeMB,
            width: Number(msg.width) || job.width || 0,
            height: Number(msg.height) || job.height || 0,
          });
        });
        break;
      case "error":
        this._handleError(msg);
        break;
    }
  }

  classify({ rgb, width, height, labels = [], template = "an image of {}" } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("TinyCLIP ViT-8M/16 is not initialised yet."));
    }
    const check = validateImageDimensions(width, height);
    if (!check.ok) return Promise.reject(new Error(check.error));
    if (!rgb || rgb.length !== check.width * check.height * 3) {
      return Promise.reject(new Error("Invalid RGB pixel buffer for TinyCLIP."));
    }
    const cleanLabels = (Array.isArray(labels) ? labels : [])
      .map((l) => String(l ?? "").trim())
      .filter(Boolean);
    if (!cleanLabels.length) {
      return Promise.reject(new Error("Provide at least one candidate label for TinyCLIP."));
    }
    const id = ++this._id;
    const copy = new Uint8ClampedArray(rgb);
    return this._enqueue(
      {
        type: "classify",
        id,
        rgb: copy,
        width: check.width,
        height: check.height,
        labels: cleanLabels,
        template,
        dtype: "q8",
      },
      [copy.buffer],
      { labels: cleanLabels, width: check.width, height: check.height },
    );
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

// ── Media path resolution + image decoding + pixel prep ──────────────────────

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

export function getPresetSrc(preset) {
  if (!preset) return "";
  if (preset.kind === "procedural" && preset.svg) return svgToDataUrl(preset.svg);
  return resolveMediaUrl(preset.repoPath);
}

export function loadImageElement(url) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.decoding = "async";
    img.onload = () => {
      const w = img.naturalWidth || img.width;
      const h = img.naturalHeight || img.height;
      const check = validateImageDimensions(w, h);
      if (!check.ok) reject(new Error(check.error));
      else resolve(img);
    };
    img.onerror = () =>
      reject(new Error("Could not decode image. Use a valid PNG, JPEG, or WebP file."));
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

export function sourceToRgba(
  source,
  { crop = null, maxEdge = MAX_PREP_EDGE, targetSize = null, filter = "none" } = {},
) {
  const { width: natW, height: natH } = getSourceDimensions(source);
  const check = validateImageDimensions(natW, natH);
  if (!check.ok) throw new Error(check.error);
  const sx = crop ? Math.max(0, Math.round(crop.x)) : 0;
  const sy = crop ? Math.max(0, Math.round(crop.y)) : 0;
  const sw = crop ? Math.max(1, Math.min(check.width - sx, Math.round(crop.w))) : check.width;
  const sh = crop ? Math.max(1, Math.min(check.height - sy, Math.round(crop.h))) : check.height;

  const dims = targetSize
    ? { width: targetSize, height: targetSize }
    : computeBoundedDimensions(sw, sh, maxEdge);

  const canvas = document.createElement("canvas");
  canvas.width = dims.width;
  canvas.height = dims.height;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) throw new Error("2D canvas context unavailable.");
  ctx.fillStyle = "rgb(255, 255, 255)";
  ctx.fillRect(0, 0, dims.width, dims.height);
  ctx.imageSmoothingQuality = "high";
  ctx.filter = filter && filter !== "none" ? filter : "none";
  ctx.drawImage(source, sx, sy, sw, sh, 0, 0, dims.width, dims.height);
  ctx.filter = "none";
  const rgba = ctx.getImageData(0, 0, dims.width, dims.height).data;
  return { rgba, width: dims.width, height: dims.height, canvas };
}

/** White-flattened RGB payload for Stage 2 TinyCLIP ViT-8M/16. */
export function prepareTinyClipInput(source, maxEdge = 224) {
  const { rgba, width, height } = sourceToRgba(source, { maxEdge });
  const rgb = flattenRgbaToWhiteRgb(rgba, width, height);
  return { rgb, width, height };
}

/**
 * Render an image into a 512×512 canvas with optional occlusion patch, crop, rotation,
 * horizontal mirror, CSS filter, downsample+upscale, or real JPEG/WebP re-encoding.
 */
export async function renderPerturbedInput(
  source,
  {
    size = INPUT_SIZE,
    crop = null,
    maskRect = null,
    maskMode = "neutral",
    rotateDeg = 0,
    mirrorH = false,
    filterParams = {},
    reencode = null,
    smallSize = 0,
  } = {},
) {
  const { width: natW, height: natH } = getSourceDimensions(source);
  const check = validateImageDimensions(natW, natH);
  if (!check.ok) throw new Error(check.error);

  const sx = crop ? Math.max(0, Math.round(crop.x)) : 0;
  const sy = crop ? Math.max(0, Math.round(crop.y)) : 0;
  const sw = crop ? Math.max(1, Math.min(check.width - sx, Math.round(crop.w))) : check.width;
  const sh = crop ? Math.max(1, Math.min(check.height - sy, Math.round(crop.h))) : check.height;

  const canvas = document.createElement("canvas");
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) throw new Error("2D canvas context unavailable.");

  ctx.fillStyle = "rgb(255, 255, 255)";
  ctx.fillRect(0, 0, size, size);
  ctx.imageSmoothingQuality = "high";

  const filter = buildPerturbationFilter(filterParams);
  if (smallSize > 0 && smallSize < size) {
    const tmp = document.createElement("canvas");
    tmp.width = smallSize;
    tmp.height = smallSize;
    const tctx = tmp.getContext("2d");
    tctx.fillStyle = "rgb(255, 255, 255)";
    tctx.fillRect(0, 0, smallSize, smallSize);
    tctx.imageSmoothingQuality = "medium";
    tctx.drawImage(source, sx, sy, sw, sh, 0, 0, smallSize, smallSize);
    ctx.drawImage(tmp, 0, 0, smallSize, smallSize, 0, 0, size, size);
  } else {
    ctx.save();
    ctx.filter = filter;
    if (mirrorH) {
      ctx.translate(size, 0);
      ctx.scale(-1, 1);
      ctx.drawImage(source, sx, sy, sw, sh, 0, 0, size, size);
    } else if (rotateDeg) {
      ctx.translate(size / 2, size / 2);
      ctx.rotate((rotateDeg * Math.PI) / 180);
      ctx.drawImage(source, sx, sy, sw, sh, -size / 2, -size / 2, size, size);
    } else {
      ctx.drawImage(source, sx, sy, sw, sh, 0, 0, size, size);
    }
    ctx.restore();
  }

  if (reencode && reencode.mime) {
    const dataUrl = canvas.toDataURL(reencode.mime, clamp(reencode.quality ?? 0.2, 0.05, 1));
    const decoded = await loadImageElement(dataUrl);
    ctx.clearRect(0, 0, size, size);
    ctx.drawImage(decoded, 0, 0, size, size);
  }

  if (maskRect) {
    ctx.fillStyle = maskMode === "black" ? "rgb(0, 0, 0)" : "rgb(128, 128, 128)";
    ctx.fillRect(maskRect.x, maskRect.y, maskRect.w, maskRect.h);
  }

  const rgba = ctx.getImageData(0, 0, size, size).data;
  return { rgba, width: size, height: size, canvas, filter };
}

// ── Theme tokens & Canvas renderers (zero raw hex) ───────────────────────────

export function readToken(name, fallback = "currentColor") {
  if (typeof document === "undefined") return fallback;
  const v = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  return v || fallback;
}

export function drawPreviewCanvas(canvas, source, { maxSize = 512 } = {}) {
  if (!canvas || !source) return null;
  const { width: natW, height: natH } = getSourceDimensions(source);
  const check = validateImageDimensions(natW, natH);
  if (!check.ok) return null;
  const scale = Math.min(1, maxSize / Math.max(check.width, check.height));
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
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(source, 0, 0, w, h);
  return { width: w, height: h };
}

/**
 * Draw 512×512 preview with signed ViT patch occlusion sensitivity overlay:
 * - Warm red/amber tint where masking lowered P(ai) (region drove AI classification)
 * - Cool indigo/green tint where masking raised P(ai) (region supported Human classification)
 * - Optional 16×16 ViT 32×32-patch grid overlay.
 */
export function drawOcclusionHeatmap(
  canvas,
  source,
  cells = [],
  { size = 512, selectedIndex = -1, showHeat = true, showPatchGrid = true } = {},
) {
  if (!canvas || !source) return null;
  if (canvas.width !== size || canvas.height !== size) {
    canvas.width = size;
    canvas.height = size;
  }
  const ctx = canvas.getContext("2d");
  if (!ctx) return null;
  ctx.fillStyle = "rgb(255, 255, 255)";
  ctx.fillRect(0, 0, size, size);
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(source, 0, 0, size, size);

  const accent = readToken("--accent", "rgb(63, 53, 232)");
  const border = readToken("--border", "rgb(226, 221, 211)");
  const ink = readToken("--accent-ink", "rgb(255, 255, 255)");

  if (showPatchGrid) {
    const step = size / PATCH_GRID;
    ctx.save();
    ctx.strokeStyle = "rgba(120, 120, 140, 0.28)";
    ctx.lineWidth = 1;
    for (let k = 1; k < PATCH_GRID; k++) {
      const p = k * step;
      ctx.beginPath();
      ctx.moveTo(p, 0);
      ctx.lineTo(p, size);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(0, p);
      ctx.lineTo(size, p);
      ctx.stroke();
    }
    ctx.restore();
  }

  cells.forEach((cell, idx) => {
    const x = cell.nx * size;
    const y = cell.ny * size;
    const w = cell.nw * size;
    const h = cell.nh * size;
    if (showHeat && typeof cell.aiDrop === "number") {
      const imp = Math.max(0, Math.min(1, Number(cell.importance) || 0));
      const alpha = 0.08 + imp * 0.56;
      if (cell.aiDrop >= 0) {
        ctx.fillStyle = `rgba(215, 65, 45, ${alpha.toFixed(3)})`;
      } else {
        ctx.fillStyle = `rgba(38, 130, 95, ${alpha.toFixed(3)})`;
      }
      ctx.fillRect(x, y, w, h);
    }

    ctx.save();
    ctx.lineWidth = idx === selectedIndex ? 3.5 : 1.25;
    ctx.strokeStyle = idx === selectedIndex ? accent : border;
    ctx.strokeRect(x, y, w, h);

    if (typeof cell.aiDrop === "number" && w >= 56) {
      const sign = cell.aiDrop >= 0 ? "-" : "+";
      const tag = `${sign}${(Math.abs(cell.aiDrop) * 100).toFixed(1)}%`;
      ctx.font = "600 12px ui-monospace, monospace";
      const tw = ctx.measureText(tag).width + 8;
      ctx.fillStyle = "rgba(25, 24, 22, 0.78)";
      ctx.fillRect(x + 4, y + 4, tw, 18);
      ctx.fillStyle = ink;
      ctx.textBaseline = "top";
      ctx.fillText(tag, x + 8, y + 7);
    }
    ctx.restore();
  });

  return { width: size, height: size };
}

// ── DOM renderers (safe node construction only, zero .innerHTML) ─────────────

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text != null) node.textContent = text;
  return node;
}

export function renderProbabilityBars(container, items = [], { caption = "" } = {}) {
  if (!container) return;
  const fig = el("figure", "an-dist");
  if (caption) fig.append(el("figcaption", "an-dist-cap", caption));
  const list = el("ol", "an-dist-list");
  list.setAttribute("aria-label", caption || "Binary class probabilities");

  if (!items.length) {
    container.replaceChildren(
      el("p", "muted", "Run the classifier to inspect real vs ai probabilities."),
    );
    return;
  }

  items.forEach((item, i) => {
    const li = el("li", "an-row");
    if (i === 0) li.classList.add("is-top");
    const friendly = CLASS_LABELS[item.label] || item.label;
    const labelEl = el("span", "an-row-label", friendly);
    labelEl.title = friendly;
    li.append(labelEl);

    const track = el("span", "an-track");
    track.setAttribute("aria-hidden", "true");
    const bar = el("span", "an-bar");
    if (item.label === "ai") bar.classList.add("is-ai");
    else if (item.label === "real") bar.classList.add("is-real");
    bar.style.inlineSize = `${Math.max(0, Math.min(100, (item.score || 0) * 100)).toFixed(2)}%`;
    track.append(bar);
    li.append(track);

    li.append(el("span", "an-row-val", formatPct(item.score)));
    list.append(li);
  });

  fig.append(list);
  container.replaceChildren(fig);
}

export function renderConfidenceHistogram(
  container,
  { bins = [], total = 0 } = {},
  { ariaLabel = "P(ai) confidence histogram" } = {},
) {
  if (!container) return;
  const maxCount = Math.max(1, ...bins.map((b) => b.count));
  const list = el("ol", "an-dist-list");
  list.setAttribute("aria-label", ariaLabel);

  for (const b of bins) {
    const li = el("li", "an-row");
    li.append(el("span", "an-row-label", b.label));
    const track = el("span", "an-track");
    track.setAttribute("aria-hidden", "true");
    const bar = el("span", "an-bar");
    bar.style.inlineSize = total > 0 ? `${Math.round((b.count / maxCount) * 100)}%` : "0%";
    track.append(bar);
    li.append(track);
    li.append(el("span", "an-row-val", `${b.count}`));
    list.append(li);
  }
  container.replaceChildren(list);
}

export function renderPresetStrip(container, presets, onSelect, { activeId = null } = {}) {
  const buttons = presets.map((preset) => {
    const btn = el("button", "an-sample-btn");
    btn.type = "button";
    btn.dataset.presetId = preset.id;
    btn.setAttribute("aria-pressed", preset.id === activeId ? "true" : "false");
    const img = document.createElement("img");
    img.src = getPresetSrc(preset);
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

/**
 * Drag-and-drop on a full-hitbox <label> upload zone.
 * Calls e.preventDefault() WITHOUT e.stopPropagation() so media-input-enhance.js's
 * .mie-drop-overlay always dismisses cleanly on drop while still respecting defaultPrevented.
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
 * Ctrl/Cmd+V image paste handler respecting e.defaultPrevented and editable targets.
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
