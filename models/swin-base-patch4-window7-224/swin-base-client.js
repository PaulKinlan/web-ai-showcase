// Swin-Base (Patch4 Window7 224) — lifecycle-safe Web Worker clients + DOM/canvas helpers shared
// by all 5 routes:
//   SwinBaseEngine      -> ./worker.js (shared Transformers.js 3.7.5, 97.32 MB WASM q8, FIFO)
//   SwinTinyStageClient -> ../swin-tiny/worker.js (32.39 MB WASM q8 Swin-Tiny head-to-head stage)
//   createCamGuard()    -> _startGen abort + play() try/catch + pagehide track cleanup
//   wireDropZone()      -> drag-drop without stopPropagation() + capture-level cleanup
//   wirePasteImage()    -> window paste checking !e.defaultPrevented
//
// DOM-only node construction (zero .innerHTML), zero raw hex colours (design tokens read from CSS).

import {
  analyzeClassification,
  buildPerturbationFilter,
  computeBoundedDimensions,
  DEFAULT_TOP_K,
  DEVICE,
  DTYPE,
  formatPct,
  getDtypeOption,
  INPUT_SIZE,
  MAX_PREP_EDGE,
  PATCH_GRID,
  Q8_SIZE_MB,
  SWIN_TINY_SIZE_MB,
  validateImageDimensions,
  WINDOW_SIZE,
} from "./swin-base-core.mjs";

const SWIN_BASE_WORKER_URL = new URL("./worker.js", import.meta.url);
const SWIN_TINY_WORKER_URL = new URL("../swin-tiny/worker.js", import.meta.url);

function makeDisposeError(reason) {
  const err = new Error(reason);
  err.isDisposed = true;
  return err;
}

// ── Shared FIFO worker-client base ───────────────────────────────────────────

class FifoWorkerClient {
  constructor({ workerFactory = null, url, name, defaultSizeMB }) {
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
        if (this._resolveSizeMB) this.sizeMB = this._resolveSizeMB(msg);
        else this.sizeMB = msg.sizeMB ?? this.sizeMB;
        this._resolveReady(this._info());
        break;
      case "result":
        if (msg.id == null) return;
        this._settle(msg.id, (job) => {
          const analysis = analyzeClassification(msg.scores, { topK: job.topK ?? DEFAULT_TOP_K });
          job.resolve({
            scores: Array.isArray(msg.scores) ? msg.scores : [],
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

  classify({ rgba, width, height, topK = DEFAULT_TOP_K, allScores = false, dtype = null } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error(`${this._name} is not initialised yet.`));
    }
    const check = validateImageDimensions(width, height);
    if (!check.ok) return Promise.reject(new Error(check.error));
    if (!rgba || rgba.length !== check.width * check.height * 4) {
      return Promise.reject(new Error("No valid RGBA pixel buffer provided."));
    }
    const id = ++this._id;
    const copy = new Uint8ClampedArray(rgba);
    const targetDtype = dtype ? getDtypeOption(dtype).id : null;
    return this._enqueue(
      {
        type: "classify",
        id,
        rgba: copy,
        width: check.width,
        height: check.height,
        topK,
        allScores: Boolean(allScores),
        ...(targetDtype ? { dtype: targetDtype } : {}),
      },
      [copy.buffer],
      { topK, width: check.width, height: check.height },
    );
  }

  dispose(reason = `${this._name} disposed`) {
    this._teardownWorker(makeDisposeError(reason), { sendDispose: true });
  }
}

// ── SwinBaseEngine (./worker.js) ─────────────────────────────────────────────

export class SwinBaseEngine extends FifoWorkerClient {
  constructor({ workerFactory = null } = {}) {
    super({
      workerFactory,
      url: SWIN_BASE_WORKER_URL,
      name: "Swin-Base",
      defaultSizeMB: Q8_SIZE_MB,
    });
  }

  load(onProgress, { dtype = DTYPE } = {}) {
    const opt = getDtypeOption(dtype);
    const needSwitch = this.ready && this.dtype !== opt.id;
    return super.load(onProgress, { dtype: opt.id }, { forceReload: needSwitch });
  }
}

// ── SwinTinyStageClient (reuses ../swin-tiny/worker.js) ──────────────────────

export class SwinTinyStageClient extends FifoWorkerClient {
  constructor({ workerFactory = null } = {}) {
    super({
      workerFactory,
      url: SWIN_TINY_WORKER_URL,
      name: "Swin-Tiny",
      defaultSizeMB: SWIN_TINY_SIZE_MB,
    });
  }

  _resolveSizeMB(msg) {
    return msg.dtype === "q8" ? SWIN_TINY_SIZE_MB : (msg.sizeMB ?? SWIN_TINY_SIZE_MB);
  }

  load(onProgress) {
    return super.load(onProgress, { dtype: "q8" });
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

/** Deterministic PRNG for reproducible sensor noise & OOD textures. */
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

/**
 * Render an image (or procedural OOD texture) into a 224×224 canvas with optional occlusion,
 * noise grain, pixel shift (dx, dy), rotation, mirror, center crop, or CSS canvas filter.
 */
export function renderPerturbedInput(
  source,
  {
    size = INPUT_SIZE,
    crop = null,
    occFraction = 0,
    noiseAmp = 0,
    syntheticOod = false,
    dx = 0,
    dy = 0,
    rotateDeg = 0,
    mirrorH = false,
    filterParams = {},
  } = {},
) {
  const canvas = document.createElement("canvas");
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) throw new Error("2D canvas context unavailable.");

  if (syntheticOod) {
    const rand = mulberry32(4242);
    const cell = 16;
    for (let y = 0; y < size; y += cell) {
      for (let x = 0; x < size; x += cell) {
        const even = ((x / cell + y / cell) & 1) === 0;
        const base = even ? 220 : 28;
        const r = Math.max(0, Math.min(255, Math.round(base + (rand() - 0.5) * 90)));
        const g = Math.max(0, Math.min(255, Math.round((255 - base) * 0.6 + (rand() - 0.5) * 90)));
        const b = Math.max(0, Math.min(255, Math.round(base * 0.5 + (rand() - 0.5) * 110)));
        ctx.fillStyle = `rgb(${r}, ${g}, ${b})`;
        ctx.fillRect(x, y, cell, cell);
      }
    }
    const rgba = ctx.getImageData(0, 0, size, size).data;
    return { rgba, width: size, height: size, canvas, filter: "synthetic-ood" };
  }

  const { width: natW, height: natH } = getSourceDimensions(source);
  const check = validateImageDimensions(natW, natH);
  if (!check.ok) throw new Error(check.error);

  const sx = crop ? Math.max(0, Math.round(crop.x)) : 0;
  const sy = crop ? Math.max(0, Math.round(crop.y)) : 0;
  const sw = crop ? Math.max(1, Math.min(check.width - sx, Math.round(crop.w))) : check.width;
  const sh = crop ? Math.max(1, Math.min(check.height - sy, Math.round(crop.h))) : check.height;

  ctx.fillStyle = "rgb(124, 116, 104)";
  ctx.fillRect(0, 0, size, size);
  ctx.imageSmoothingQuality = "high";

  const filter = buildPerturbationFilter(filterParams);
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
    ctx.drawImage(source, sx, sy, sw, sh, dx, dy, size, size);
  }
  ctx.restore();

  if (occFraction > 0) {
    const mw = Math.round(size * occFraction);
    const mh = Math.round(size * occFraction);
    const mx = Math.round((size - mw) / 2);
    const my = Math.round((size - mh) / 2);
    ctx.fillStyle = "rgb(124, 116, 104)";
    ctx.fillRect(mx, my, mw, mh);
  }

  if (noiseAmp > 0) {
    const imgData = ctx.getImageData(0, 0, size, size);
    const d = imgData.data;
    const rand = mulberry32(1337);
    for (let i = 0; i < d.length; i += 4) {
      const n = (rand() - 0.5) * 2 * noiseAmp;
      d[i] = Math.max(0, Math.min(255, Math.round(d[i] + n)));
      d[i + 1] = Math.max(0, Math.min(255, Math.round(d[i + 1] + n)));
      d[i + 2] = Math.max(0, Math.min(255, Math.round(d[i + 2] + n)));
    }
    ctx.putImageData(imgData, 0, 0);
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

/** Draw image preview with optional 56x56 patch grid and 7x7 shifted-window boundaries. */
export function drawPatchPreviewCanvas(
  canvas,
  source,
  { size = 448, showPatches = false, showWindows = false, shifted = false, crop = null } = {},
) {
  if (!canvas || !source) return null;
  const { width: natW, height: natH } = getSourceDimensions(source);
  const check = validateImageDimensions(natW, natH);
  if (!check.ok) return null;

  const sx = crop ? Math.max(0, Math.round(crop.x)) : 0;
  const sy = crop ? Math.max(0, Math.round(crop.y)) : 0;
  const sw = crop ? Math.max(1, Math.min(check.width - sx, Math.round(crop.w))) : check.width;
  const sh = crop ? Math.max(1, Math.min(check.height - sy, Math.round(crop.h))) : check.height;

  if (canvas.width !== size || canvas.height !== size) {
    canvas.width = size;
    canvas.height = size;
  }
  const ctx = canvas.getContext("2d");
  if (!ctx) return null;
  ctx.fillStyle = "rgb(255, 255, 255)";
  ctx.fillRect(0, 0, size, size);
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(source, sx, sy, sw, sh, 0, 0, size, size);

  const accent = readToken("--accent", "rgb(63, 53, 232)");
  const warn = readToken("--warn", "rgb(180, 110, 16)");
  const border = readToken("--border", "rgb(226, 221, 211)");

  if (showPatches) {
    // Stage-1 56×56 token grid (4×4 px patches in 224 space)
    const step = size / PATCH_GRID;
    ctx.save();
    ctx.strokeStyle = border;
    ctx.globalAlpha = 0.48;
    ctx.lineWidth = 0.75;
    for (let i = 1; i < PATCH_GRID; i++) {
      const p = i * step;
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

  if (showWindows) {
    // Stage-1 8×8 grid of 7×7 token windows (28 px in 224 space; shifted by 3 tokens = 12 px)
    const numWin = PATCH_GRID / WINDOW_SIZE; // 8
    const step = size / numWin;
    const shiftPx = shifted ? (3 / PATCH_GRID) * size : 0;
    ctx.save();
    ctx.strokeStyle = shifted ? warn : accent;
    ctx.lineWidth = 2;
    if (shifted) ctx.setLineDash([6, 4]);
    for (let i = 0; i <= numWin; i++) {
      const p = (i * step + shiftPx) % size;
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
  const fig = el("figure", "sb-dist");
  if (caption) fig.append(el("figcaption", "sb-dist-cap", caption));
  const list = el("ol", "sb-dist-list");
  list.setAttribute("aria-label", caption || "Ranked ImageNet-1k predictions");

  if (!items.length) {
    const empty = el(
      "p",
      "muted",
      "Run Swin-Base to inspect ImageNet-1k class probabilities.",
    );
    container.replaceChildren(empty);
    return;
  }

  items.forEach((item, i) => {
    const li = el("li", "sb-row");
    if (i === 0) li.classList.add("is-top");
    const labelEl = el("span", "sb-row-label", item.label);
    labelEl.title = item.label;
    li.append(labelEl);

    const track = el("span", "sb-track");
    track.setAttribute("aria-hidden", "true");
    const bar = el("span", "sb-bar");
    bar.style.inlineSize = `${Math.max(0, Math.min(100, (item.score || 0) * 100)).toFixed(2)}%`;
    track.append(bar);
    li.append(track);

    li.append(el("span", "sb-row-val", formatPct(item.score)));
    list.append(li);
  });

  fig.append(list);
  container.replaceChildren(fig);
}

export function renderConfidenceHistogram(container, { bins = [], total = 0 } = {}) {
  if (!container) return;
  const maxCount = Math.max(1, ...bins.map((b) => b.count));
  const list = el("ol", "sb-dist-list");
  list.setAttribute("aria-label", "Confidence histogram across tagged photos");

  for (const b of bins) {
    const li = el("li", "sb-row");
    li.append(el("span", "sb-row-label", b.label));
    const track = el("span", "sb-track");
    track.setAttribute("aria-hidden", "true");
    const bar = el("span", "sb-bar");
    bar.style.inlineSize = total > 0 ? `${Math.round((b.count / maxCount) * 100)}%` : "0%";
    track.append(bar);
    li.append(track);
    li.append(el("span", "sb-row-val", `${b.count}`));
    list.append(li);
  }
  container.replaceChildren(list);
}

export function renderPresetStrip(container, presets, onSelect, { activeId = null } = {}) {
  const buttons = presets.map((preset) => {
    const btn = el("button", "sb-sample-btn");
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

/** Reusable collapsible live camera capture widget using createCamGuard. */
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
 * Calls e.preventDefault() WITHOUT e.stopPropagation() so drop overlays dismiss cleanly.
 * Capture-level window drop + dragend cleanup clears .is-drag even outside the zone.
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
 * Ctrl/Cmd+V image paste handler that respects e.defaultPrevented and editable targets
 * so it interoperates cleanly without double-firing.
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
