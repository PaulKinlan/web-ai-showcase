// FairFace Age Classifier — lifecycle-safe Web Worker clients + DOM helpers shared by all 5 routes.
//
//   AgeEngine          → ./worker.js (shared transformers.js 3.7.5, 87.34 MB WASM q8, FIFO classify)
//   YunetStageClient   → ../yunet-face-detection/worker.js (0.23 MB OpenCV YuNet, raw ORT WASM)
//   createCamGuard()   → _startGen abort + play() try/catch + pagehide track cleanup
//
// DOM-only node construction (zero HTML string injection), zero raw hex colours (design tokens are
// read from public/styles.css custom properties at draw time).

import {
  BRACKETS,
  computeAgeStats,
  computeBoundedDimensions,
  DEVICE,
  DTYPE,
  formatPct,
  MAX_PREP_EDGE,
  orderDistribution,
  Q8_SIZE_MB,
  validateImageDimensions,
  YUNET_SIZE_MB,
} from "./age-core.mjs";
import { computePaddedInputSize } from "../yunet-face-detection/yunet-core.mjs";

const AGE_WORKER_URL = new URL("./worker.js", import.meta.url);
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

  /** Crash/teardown: terminate, null the worker, reject everything — the next load() respawns (Retry). */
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
    if (msg.id == null && msg.loadId != null && this._activeLoadId != null && msg.loadId !== this._activeLoadId) return;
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

  /** Coalesced load(): concurrent callers share ONE worker load message. */
  load(onProgress) {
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
      worker.postMessage({ type: "load", loadId });
    });
  }

  _enqueue(payload, transfer) {
    return new Promise((resolve, reject) => {
      this._queue.push({ id: payload.id, payload, transfer, resolve, reject });
      this._pumpQueue();
    });
  }

  /** Epoch-safe dispose: terminate and reject every queued/in-flight/load promise with err.isDisposed. */
  dispose(reason = `${this._name} disposed`) {
    this._teardownWorker(makeDisposeError(reason), { sendDispose: true });
  }
}

// ── AgeEngine (./worker.js) ───────────────────────────────────────────────────

export class AgeEngine extends FifoWorkerClient {
  constructor({ workerFactory = null } = {}) {
    super({ workerFactory, url: AGE_WORKER_URL, name: "FairFace age" });
    this.device = DEVICE;
    this.dtype = DTYPE;
    this.sizeMB = Q8_SIZE_MB;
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
        if (msg.loadId != null && this._activeLoadId != null && msg.loadId !== this._activeLoadId) break;
        this.device = msg.device || DEVICE;
        this.dtype = msg.dtype || DTYPE;
        this.sizeMB = msg.sizeMB ?? Q8_SIZE_MB;
        this._resolveReady(this._info());
        break;
      case "result":
        if (msg.id == null) return;
        this._settle(msg.id, (job) => {
          const dist = orderDistribution(msg.scores);
          job.resolve({
            scores: Array.isArray(msg.scores) ? msg.scores : [],
            dist,
            probs: dist.probs,
            stats: computeAgeStats(dist.probs),
            nanCount: (Number(msg.nanCount) || 0) + dist.nanCount,
            ms: Number(msg.ms) || 0,
            prepMs: Number(msg.prepMs) || 0,
            device: msg.device || this.device,
            dtype: msg.dtype || this.dtype,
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

  /**
   * Classify one RGBA frame strictly FIFO. The caller's buffer is CLONED before transfer so it stays
   * usable; the worker does the 0×0 guard + alpha white-flatten off the main thread.
   */
  classify({ rgba, width, height } = {}) {
    if (!this.worker || !this.ready) return Promise.reject(new Error("FairFace age model is not initialised yet."));
    const check = validateImageDimensions(width, height);
    if (!check.ok) return Promise.reject(new Error(check.error));
    if (!rgba || rgba.length !== check.width * check.height * 4) {
      return Promise.reject(new Error("No valid RGBA pixel buffer provided."));
    }
    const id = ++this._id;
    const copy = new Uint8ClampedArray(rgba);
    return this._enqueue({ type: "classify", id, rgba: copy, width: check.width, height: check.height }, [copy.buffer]);
  }
}

// ── YunetStageClient (reuses ../yunet-face-detection/worker.js) ──────────────

export class YunetStageClient extends FifoWorkerClient {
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
        this.device = msg.device || "wasm";
        this.dtype = msg.dtype || "fp32";
        this.sizeMB = msg.sizeMB ?? YUNET_SIZE_MB;
        this._resolveReady(this._info());
        break;
      case "result":
        if (msg.id == null) return;
        this._settle(msg.id, (job) =>
          job.resolve({
            faces: Array.isArray(msg.faces) ? msg.faces : [],
            ms: Number(msg.ms) || 0,
            inferMs: Number(msg.inferMs) || 0,
            rawCandidateCount: Number(msg.rawCandidateCount) || 0,
            origW: msg.origW,
            origH: msg.origH,
          }),
        );
        break;
      case "error":
        this._handleError(msg);
        break;
    }
  }

  /** Detect faces on a prepareYuNetInput() payload (RGBA cloned before transfer). */
  detect(prep, { scoreThreshold = 0.6, nmsThreshold = 0.3, maxDetections = 40 } = {}) {
    if (!this.worker || !this.ready) return Promise.reject(new Error("OpenCV YuNet is not initialised yet."));
    const check = validateImageDimensions(prep?.scaledW, prep?.scaledH);
    if (!check.ok) return Promise.reject(new Error(check.error));
    if (!prep.rgba || prep.rgba.length < prep.scaledW * prep.scaledH * 4) {
      return Promise.reject(new Error("Invalid RGBA buffer for YuNet detection."));
    }
    const id = ++this._id;
    const copy = new Uint8ClampedArray(prep.rgba);
    return this._enqueue(
      {
        type: "detect",
        id,
        rgba: copy,
        scaledW: prep.scaledW,
        scaledH: prep.scaledH,
        padW: prep.padW,
        padH: prep.padH,
        origW: prep.origW,
        origH: prep.origH,
        scaleX: prep.scaleX,
        scaleY: prep.scaleY,
        scoreThreshold,
        nmsThreshold,
        maxDetections,
      },
      [copy.buffer],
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
  if (win && typeof win.addEventListener === "function") win.addEventListener("pagehide", onPageHide);

  async function start(
    videoEl,
    constraints = { video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 } }, audio: false },
  ) {
    if (typeof getUserMedia !== "function") {
      throw new Error("Camera access (navigator.mediaDevices.getUserMedia) is unavailable in this browser.");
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
    if (win && typeof win.removeEventListener === "function") win.removeEventListener("pagehide", onPageHide);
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

// ── Media path resolution + image decoding ────────────────────────────────────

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
    img.onerror = () => reject(new Error("Could not decode image. Use a valid PNG, JPEG, or WebP photo."));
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

/**
 * Draw (a crop of) an <img>/<video>/<canvas> onto an opaque white canvas with an optional real
 * CanvasRenderingContext2D.filter perturbation, bounded to maxEdge, and read back RGBA.
 */
export function sourceToRgba(source, { crop = null, maxEdge = MAX_PREP_EDGE, filter = "none" } = {}) {
  const { width: natW, height: natH } = getSourceDimensions(source);
  const check = validateImageDimensions(natW, natH);
  if (!check.ok) throw new Error(check.error);
  const sx = crop ? Math.max(0, Math.round(crop.x)) : 0;
  const sy = crop ? Math.max(0, Math.round(crop.y)) : 0;
  const sw = crop ? Math.max(1, Math.min(check.width - sx, Math.round(crop.w))) : check.width;
  const sh = crop ? Math.max(1, Math.min(check.height - sy, Math.round(crop.h))) : check.height;
  const { width, height } = computeBoundedDimensions(sw, sh, maxEdge);
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) throw new Error("2D canvas context unavailable.");
  ctx.fillStyle = "rgb(255, 255, 255)";
  ctx.fillRect(0, 0, width, height);
  ctx.imageSmoothingQuality = "high";
  ctx.filter = filter && filter !== "none" ? filter : "none";
  ctx.drawImage(source, sx, sy, sw, sh, 0, 0, width, height);
  ctx.filter = "none";
  const rgba = ctx.getImageData(0, 0, width, height).data;
  return { rgba, width, height, canvas };
}

/** RGBA payload for the reused YuNet worker (640-padded, white-flattened). */
export function prepareYuNetInput(source, maxSide = 640) {
  const { width, height } = getSourceDimensions(source);
  const dims = computePaddedInputSize(width, height, maxSide);
  const c = document.createElement("canvas");
  c.width = dims.scaledW;
  c.height = dims.scaledH;
  const ctx = c.getContext("2d", { willReadFrequently: true });
  ctx.fillStyle = "rgb(255, 255, 255)";
  ctx.fillRect(0, 0, dims.scaledW, dims.scaledH);
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(source, 0, 0, dims.scaledW, dims.scaledH);
  const rgba = ctx.getImageData(0, 0, dims.scaledW, dims.scaledH).data;
  return { rgba, ...dims };
}

// ── Theme tokens (zero raw hex) ──────────────────────────────────────────────

export function readToken(name, fallback = "currentColor") {
  if (typeof document === "undefined") return fallback;
  const v = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  return v || fallback;
}

/** Draw a source with labelled rectangles (crop frames / face boxes). Returns drawn scale. */
export function drawBoxesCanvas(canvas, source, boxes = [], { maxWidth = 960, maxHeight = 640, selected = -1 } = {}) {
  if (!canvas || !source) return null;
  const { width: natW, height: natH } = getSourceDimensions(source);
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
  ctx.drawImage(source, 0, 0, w, h);
  const accent = readToken("--accent", "rgb(79, 70, 229)");
  const good = readToken("--good", "rgb(22, 128, 61)");
  const bad = readToken("--bad", "rgb(185, 28, 28)");
  const ink = readToken("--accent-ink", "rgb(255, 255, 255)");
  const fontPx = Math.max(12, Math.min(16, Math.round(w / 52)));
  ctx.font = `600 ${fontPx}px system-ui, sans-serif`;
  ctx.textBaseline = "top";
  boxes.forEach((b, i) => {
    const color = b.tone === "good" ? good : b.tone === "bad" ? bad : accent;
    const x = b.x * scale;
    const y = b.y * scale;
    const bw = b.w * scale;
    const bh = b.h * scale;
    ctx.save();
    ctx.lineWidth = i === selected ? 4 : 2.5;
    if (b.dashed) ctx.setLineDash([7, 5]);
    ctx.strokeStyle = color;
    ctx.strokeRect(x, y, bw, bh);
    ctx.setLineDash([]);
    if (b.label) {
      const padX = 5;
      const tw = ctx.measureText(b.label).width + padX * 2;
      const th = fontPx + 6;
      const lx = Math.max(0, Math.min(w - tw, x));
      const ly = y - th >= 0 ? y - th : Math.min(h - th, y + 2);
      ctx.fillStyle = color;
      ctx.fillRect(lx, ly, tw, th);
      ctx.fillStyle = ink;
      ctx.fillText(b.label, lx + padX, ly + 3);
    }
    ctx.restore();
  });
  return { width: w, height: h, scale };
}

/** Map a pointer event on a (CSS-scaled) canvas back to source-image pixel coordinates. */
export function eventToImageCoords(canvas, evt, natW, natH) {
  const rect = canvas.getBoundingClientRect();
  if (!rect.width || !rect.height) return { x: 0, y: 0, nx: 0.5, ny: 0.5 };
  const nx = Math.min(1, Math.max(0, (evt.clientX - rect.left) / rect.width));
  const ny = Math.min(1, Math.max(0, (evt.clientY - rect.top) / rect.height));
  return { x: nx * natW, y: ny * natH, nx, ny };
}

// ── DOM renderers (safe node construction only) ──────────────────────────────

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text != null) node.textContent = text;
  return node;
}

/**
 * Render the full, age-ORDERED 9-bracket probability histogram. `compare` (optional) overlays a
 * second distribution (e.g. baseline vs perturbed). Top-1 is emphasised; every value is real text.
 */
export function renderDistribution(container, probs, { compare = null, caption = "", compareLabel = "baseline", mainLabel = "current" } = {}) {
  if (!container) return;
  const p = Array.isArray(probs) ? probs : probs?.probs || [];
  const c = compare ? (Array.isArray(compare) ? compare : compare.probs || []) : null;
  const stats = computeAgeStats(p);
  const fig = el("figure", "ff-dist");
  if (caption) fig.append(el("figcaption", "ff-dist-cap", caption));
  const list = el("ol", "ff-dist-list");
  list.setAttribute("aria-label", caption || "Apparent-age bracket probabilities, youngest to oldest");
  BRACKETS.forEach((b, i) => {
    const li = el("li", "ff-row");
    if (stats.valid && stats.top1.index === i) li.classList.add("is-top");
    li.append(el("span", "ff-row-label", b.label));
    const track = el("span", "ff-track");
    track.setAttribute("aria-hidden", "true");
    const bar = el("span", "ff-bar");
    bar.style.inlineSize = `${Math.max(0, Math.min(100, (p[i] || 0) * 100)).toFixed(2)}%`;
    track.append(bar);
    if (c) {
      const cbar = el("span", "ff-bar ff-bar-compare");
      cbar.style.inlineSize = `${Math.max(0, Math.min(100, (c[i] || 0) * 100)).toFixed(2)}%`;
      track.append(cbar);
    }
    li.append(track);
    const val = c ? `${formatPct(p[i] || 0)} (${compareLabel} ${formatPct(c[i] || 0)})` : formatPct(p[i] || 0);
    li.append(el("span", "ff-row-val", val));
    list.append(li);
  });
  fig.append(list);
  if (c) {
    const legend = el("p", "ff-legend");
    const a = el("span", "ff-key");
    a.append(el("span", "ff-swatch"), document.createTextNode(` ${mainLabel}`));
    const b2 = el("span", "ff-key");
    b2.append(el("span", "ff-swatch ff-swatch-compare"), document.createTextNode(` ${compareLabel}`));
    legend.append(a, b2);
    fig.append(legend);
  }
  container.replaceChildren(fig);
}

/** Preset thumbnail strip; returns { markActive(id), setDisabled(bool) }. */
export function renderPresetStrip(container, presets, onSelect, { activeId = null } = {}) {
  const buttons = presets.map((preset) => {
    const btn = el("button", "ff-sample-btn");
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
      for (const b of buttons) b.setAttribute("aria-pressed", b.dataset.presetId === id ? "true" : "false");
    },
    setDisabled(disabled) {
      for (const b of buttons) b.disabled = Boolean(disabled);
    },
  };
}

/** Drag-and-drop on a full-hitbox <label> upload zone (paste + camera come from media-input-enhance). */
export function wireDropZone(zone, input, onFiles, { onReject = null } = {}) {
  if (!zone || !input) return () => {};
  const onOver = (e) => {
    e.preventDefault();
    if (!input.disabled) zone.classList.add("is-drag");
  };
  const onLeave = () => zone.classList.remove("is-drag");
  const onDrop = (e) => {
    e.preventDefault();
    zone.classList.remove("is-drag");
    if (input.disabled) return;
    const raw = [...(e.dataTransfer?.files || [])];
    const files = raw.filter((f) => !f.type || f.type.startsWith("image/"));
    if (files.length) onFiles(input.multiple ? files : files.slice(0, 1));
    else if (raw.length && onReject) onReject(`Unsupported file type "${raw[0].type}". Please drop an image file.`);
  };
  const onChange = () => {
    const files = [...(input.files || [])];
    input.value = "";
    if (files.length) onFiles(files);
  };
  zone.addEventListener("dragover", onOver);
  zone.addEventListener("dragleave", onLeave);
  zone.addEventListener("drop", onDrop);
  input.addEventListener("change", onChange);
  return () => {
    zone.removeEventListener("dragover", onOver);
    zone.removeEventListener("dragleave", onLeave);
    zone.removeEventListener("drop", onDrop);
    input.removeEventListener("change", onChange);
  };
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

/** scheduler.yield() with a setTimeout(0) fallback (modern-web-guidance: break-up-long-tasks). */
export async function yieldToMain() {
  if (typeof globalThis.scheduler?.yield === "function") await globalThis.scheduler.yield();
  else await new Promise((resolve) => setTimeout(resolve, 0));
}
