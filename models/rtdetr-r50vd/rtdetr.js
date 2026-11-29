// Front-end controller for RT-DETR R50vd (/models/rtdetr-r50vd/):
// - SerialWorkerClient: FIFO-serialized requests (≤ 1 in flight), coalesced load(), worker-identity
//   guards, crash/messageerror/load-error teardown so Retry spawns a clean worker, and epoch-safe
//   dispose() that rejects everything with err.isDisposed = true (so Release never flashes an error).
// - RtDetrEngine (./worker.js) + VitCropClient (./vit-worker.js, Stage 2 for multi-model/).
// - createCamGuard(): aborts a pending getUserMedia, catches play() failures, pagehide cleanup.
// - Image prep (white-flatten + 0×0 guard), crops, canvas renderer, keyboard-focusable box
//   overlay buttons, upload/drop/paste wiring, and leak-free Blob downloads.
// DOM-only construction (no HTML string sinks), design tokens only (no raw hex colours).

import {
  clampBox,
  colorForLabel,
  computeBoundedDimensions,
  DETECTION_FLOOR,
  DEVICE,
  DTYPE,
  boxToPercentRect,
  flattenRgbaToWhiteRgb,
  normalizeDetections,
  STAGE2_INPUT_SIZE,
  validateImageDimensions,
} from "./rtdetr-core.mjs";

const RTDETR_WORKER_URL = new URL("./worker.js", import.meta.url);
const VIT_WORKER_URL = new URL("./vit-worker.js", import.meta.url);

export function disposedError(reason = "Released from memory") {
  const err = new Error(reason);
  err.isDisposed = true;
  return err;
}

// ── Generic lifecycle-safe worker client ─────────────────────────────────────────────────────

export class SerialWorkerClient {
  constructor({ url, name, workerFactory = null } = {}) {
    this._url = url;
    this.name = name || "Model";
    this._workerFactory = workerFactory;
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
    worker.addEventListener("messageerror", () => fatal(new Error(`${this.name} worker sent an unreadable message`)));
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
        try { w.postMessage({ type: "dispose" }); } catch { /* ignore */ }
      }
      try { w.terminate(); } catch { /* ignore */ }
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
      if (!job) return; // stale / unmatched id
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
        // Load-phase failure: terminate so Retry spawns a clean worker.
        this._teardown(err);
      }
    }
  }

  _mapResult(msg) {
    return msg;
  }

  /** Coalesced load(): concurrent callers share one worker load; safe after crash or dispose. */
  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) return Promise.resolve({ device: this.device, dtype: this.dtype });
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

  /** Release the model — bump the epoch, terminate, and reject all work with err.isDisposed = true. */
  dispose(reason = `${this.name} released from memory`) {
    this._epoch += 1;
    this._teardown(disposedError(reason), { sendDispose: true });
  }
}

// ── RT-DETR R50vd engine ─────────────────────────────────────────────────────────────────────

export class RtDetrEngine extends SerialWorkerClient {
  constructor({ workerFactory = null } = {}) {
    super({ url: RTDETR_WORKER_URL, name: "RT-DETR R50vd", workerFactory });
  }

  _mapResult(msg) {
    const width = Number(msg.width) || 0;
    const height = Number(msg.height) || 0;
    return {
      detections: normalizeDetections(msg.detections, width, height),
      rawCount: Array.isArray(msg.detections) ? msg.detections.length : 0,
      nanCount: Number(msg.nanCount) || 0,
      ms: Number(msg.ms) || 0,
      floor: Number(msg.floor) || DETECTION_FLOOR,
      width,
      height,
      device: msg.device || this.device,
      dtype: msg.dtype || this.dtype,
    };
  }

  /**
   * Detect on a prepared RGB buffer ({ rgb, width, height }) or an absolute image URL ({ image }).
   * The RGB buffer is copied before transfer so the caller's buffer stays usable.
   */
  detect({ rgb = null, width = 0, height = 0, image = null, threshold = DETECTION_FLOOR } = {}) {
    const floor = Math.max(0.05, Math.min(0.95, Number(threshold) || DETECTION_FLOOR));
    if (rgb) {
      const check = validateImageDimensions(width, height);
      if (!check.ok) return Promise.reject(new Error(check.error));
      const copy = new Uint8ClampedArray(rgb);
      return this._request(
        { type: "detect", rgb: copy, width: check.width, height: check.height, threshold: floor },
        [copy.buffer],
      );
    }
    if (image) return this._request({ type: "detect", image: String(image), threshold: floor });
    return Promise.reject(new Error("No RGB buffer or image URL provided."));
  }
}

// ── Stage 2: ViT ImageNet crop classifier ────────────────────────────────────────────────────

export class VitCropClient extends SerialWorkerClient {
  constructor({ workerFactory = null } = {}) {
    super({ url: VIT_WORKER_URL, name: "ViT-B/16 classifier", workerFactory });
  }

  _mapResult(msg) {
    return {
      top: Array.isArray(msg.top) ? msg.top : [],
      ms: Number(msg.ms) || 0,
      device: msg.device || this.device,
      dtype: msg.dtype || this.dtype,
    };
  }

  classify({ rgb, width, height, topK = 5 }) {
    const check = validateImageDimensions(width, height);
    if (!check.ok || !rgb) return Promise.reject(new Error(check.error || "No crop buffer."));
    const copy = new Uint8ClampedArray(rgb);
    return this._request(
      { type: "classify", rgb: copy, width: check.width, height: check.height, topK },
      [copy.buffer],
    );
  }
}

// ── Live webcam lifecycle guard ──────────────────────────────────────────────────────────────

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
      try { t.stop(); } catch { /* ignore */ }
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

  async function start(video, constraints = { video: { facingMode: "environment", width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false }) {
    if (typeof getUserMedia !== "function") {
      throw new Error("Camera access (navigator.mediaDevices.getUserMedia) is unavailable in this browser or context.");
    }
    stop();
    const myGen = ++startGen;
    const stream = await getUserMedia(constraints);
    if (myGen !== startGen) {
      // stop(), pagehide, or a newer start() ran while the permission prompt was pending.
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

/** Human-readable camera failure text for the on-page status region. */
export function describeCameraError(err) {
  const name = err?.name || "";
  if (name === "NotAllowedError" || name === "SecurityError") return "Camera permission was denied. Allow camera access in site settings, or upload/paste a photo instead.";
  if (name === "NotFoundError" || name === "OverconstrainedError") return "No camera was found on this device. Upload, drop, or paste a photo instead.";
  if (name === "NotReadableError") return "The camera is in use by another app. Close it and try again, or upload a photo.";
  return `Camera unavailable: ${err?.message || err}`;
}

// ── Media paths, image decode, RGB prep, crops ───────────────────────────────────────────────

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
    img.onerror = () => reject(new Error("Could not decode this image. Try a PNG, JPEG, or WebP photo."));
    img.src = url;
  });
}

/** Decode a File/Blob into an <img>; returns the object URL so the caller can revoke it later. */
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
    URL.revokeObjectURL(objectUrl);
    throw err;
  }
}

export function sourceSize(source) {
  return {
    width: source?.videoWidth || source?.naturalWidth || source?.width || 0,
    height: source?.videoHeight || source?.naturalHeight || source?.height || 0,
  };
}

/**
 * Draw an <img>/<video>/<canvas> onto an opaque-white canvas bounded to maxEdge and return the
 * packed RGB buffer + the scale back to source pixels. Rejects 0×0 sources.
 */
export function prepareRgb(source, { maxEdge = 1280 } = {}) {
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

/** Crop `rect` (source pixels) out of a source and return { rgb, width, height, dataUrl }. */
export function cropToRgb(source, rect, { maxEdge = STAGE2_INPUT_SIZE * 2, withDataUrl = true } = {}) {
  const w = Math.max(1, Math.round(rect.width));
  const h = Math.max(1, Math.round(rect.height));
  const dims = computeBoundedDimensions(w, h, maxEdge);
  const canvas = document.createElement("canvas");
  canvas.width = dims.width;
  canvas.height = dims.height;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.fillStyle = "rgb(255 255 255)";
  ctx.fillRect(0, 0, dims.width, dims.height);
  ctx.drawImage(source, rect.x, rect.y, w, h, 0, 0, dims.width, dims.height);
  const rgba = ctx.getImageData(0, 0, dims.width, dims.height).data;
  return {
    rgb: flattenRgbaToWhiteRgb(rgba, dims.width, dims.height),
    width: dims.width,
    height: dims.height,
    dataUrl: withDataUrl ? canvas.toDataURL("image/jpeg", 0.85) : null,
  };
}

/** Snapshot the current video frame into a canvas (used by "Take photo"). */
export function snapshotVideo(video) {
  const nat = sourceSize(video);
  const check = validateImageDimensions(nat.width, nat.height);
  if (!check.ok) throw new Error("The camera has not delivered a frame yet — try again in a moment.");
  const c = document.createElement("canvas");
  c.width = check.width;
  c.height = check.height;
  c.getContext("2d").drawImage(video, 0, 0, check.width, check.height);
  return c;
}

export function canvasToBlob(canvas, type = "image/png", quality) {
  return new Promise((resolve, reject) => {
    canvas.toBlob((b) => (b ? resolve(b) : reject(new Error("Canvas export failed."))), type, quality);
  });
}

// ── Canvas renderer ──────────────────────────────────────────────────────────────────────────

/**
 * Draw `source` at width×height and the detections (coordinates in that space). Optional zone
 * (normalized { x1, y1, x2, y2 }) and draft zone underlay for the wild/ zone counter.
 */
export function drawScene(canvas, source, dets = [], {
  width,
  height,
  selectedId = null,
  highlightIds = null,
  zone = null,
  draftZone = null,
  zoneAlert = false,
  showLabels = true,
  dim = false,
} = {}) {
  if (!canvas || !source) return;
  const W = Math.max(1, Math.round(width || sourceSize(source).width));
  const H = Math.max(1, Math.round(height || sourceSize(source).height));
  if (canvas.width !== W || canvas.height !== H) {
    canvas.width = W;
    canvas.height = H;
  }
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = "rgb(255 255 255)";
  ctx.fillRect(0, 0, W, H);
  ctx.drawImage(source, 0, 0, W, H);
  if (dim) {
    ctx.fillStyle = "rgb(0 0 0 / 0.35)";
    ctx.fillRect(0, 0, W, H);
  }
  const unit = Math.max(1, Math.min(W, H) / 420);

  const paintZone = (z, draft) => {
    if (!z) return;
    const x = z.x1 * W;
    const y = z.y1 * H;
    const w = (z.x2 - z.x1) * W;
    const h = (z.y2 - z.y1) * H;
    ctx.save();
    ctx.lineWidth = 2.5 * unit;
    ctx.setLineDash(draft ? [6 * unit, 5 * unit] : [12 * unit, 6 * unit]);
    ctx.strokeStyle = draft ? "hsl(243 75% 55%)" : zoneAlert ? "hsl(4 76% 46%)" : "hsl(160 70% 32%)";
    ctx.fillStyle = draft ? "hsl(243 75% 55% / 0.12)" : zoneAlert ? "hsl(4 76% 46% / 0.16)" : "hsl(160 70% 32% / 0.12)";
    ctx.fillRect(x, y, w, h);
    ctx.strokeRect(x, y, w, h);
    ctx.restore();
  };
  paintZone(zone, false);
  paintZone(draftZone, true);

  const isSel = (d) => d.id === selectedId;
  const ordered = [...dets].sort((a, b) => Number(isSel(a)) - Number(isSel(b)));
  const font = Math.round(Math.max(12, 12.5 * unit));
  for (const d of ordered) {
    if (!d?.box) continue;
    const b = clampBox(d.box, W, H);
    if (b.width <= 0 || b.height <= 0) continue;
    const sel = isSel(d);
    const hi = highlightIds instanceof Set && highlightIds.has(d.id);
    const color = colorForLabel(d.label);
    ctx.save();
    if (sel) {
      ctx.fillStyle = "rgb(255 255 255 / 0.18)";
      ctx.fillRect(b.xmin, b.ymin, b.width, b.height);
      ctx.strokeStyle = "rgb(255 255 255 / 0.95)";
      ctx.lineWidth = 6 * unit;
      ctx.strokeRect(b.xmin, b.ymin, b.width, b.height);
    }
    ctx.strokeStyle = hi ? "hsl(4 76% 46%)" : color;
    ctx.lineWidth = (sel || hi ? 3.6 : 2.2) * unit;
    ctx.strokeRect(b.xmin, b.ymin, b.width, b.height);
    if (showLabels || sel) {
      const text = `${d.label} ${Math.round((Number(d.score) || 0) * 100)}%`;
      ctx.font = `600 ${font}px system-ui, sans-serif`;
      const padX = Math.round(font * 0.45);
      const padY = Math.round(font * 0.25);
      const tw = Math.min(W, ctx.measureText(text).width + padX * 2);
      const th = font + padY * 2;
      const lx = Math.max(0, Math.min(W - tw, b.xmin));
      const ly = b.ymin - th >= 0 ? b.ymin - th : Math.min(H - th, b.ymin + 2);
      ctx.fillStyle = hi ? "hsl(4 76% 46%)" : color;
      ctx.fillRect(lx, ly, tw, th);
      ctx.fillStyle = "rgb(255 255 255)";
      ctx.textBaseline = "top";
      ctx.fillText(text, lx + padX, ly + padY, Math.max(10, tw - padX * 2));
    }
    ctx.restore();
  }
}

/**
 * Render one real <button> per detection over the canvas (percent-positioned inside the same
 * frame), each ≥ 44×44 px and keyboard-focusable. Smaller boxes stack on top so they stay clickable.
 */
export function renderBoxButtons(layer, dets, { width, height, selectedId = null, onSelect, describe } = {}) {
  if (!layer) return;
  const sorted = [...dets].filter((d) => d?.box).sort((a, b) => (b.area || 0) - (a.area || 0));
  const nodes = sorted.map((d, i) => {
    const r = boxToPercentRect(d.box, width, height);
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "rd-box";
    btn.dataset.detId = d.id;
    btn.style.setProperty("--x", `${r.cx}%`);
    btn.style.setProperty("--y", `${r.cy}%`);
    btn.style.setProperty("--w", `${r.width}%`);
    btn.style.setProperty("--h", `${r.height}%`);
    btn.style.zIndex = String(i + 1);
    btn.setAttribute("aria-pressed", d.id === selectedId ? "true" : "false");
    btn.setAttribute(
      "aria-label",
      describe ? describe(d) : `${d.label}, ${Math.round((Number(d.score) || 0) * 100)}% confidence`,
    );
    btn.addEventListener("click", () => onSelect?.(d));
    return btn;
  });
  layer.replaceChildren(...nodes);
}

// ── Upload / drop / paste wiring ─────────────────────────────────────────────────────────────

function isEditable(el) {
  if (!el) return false;
  if (el.isContentEditable) return true;
  const tag = el.tagName;
  return tag === "TEXTAREA" || (tag === "INPUT" && el.type !== "file" && el.type !== "range" && el.type !== "checkbox");
}

/**
 * Wire an <input type="file"> + drop zone + document paste to `onFiles(files, source)`.
 * `isLocked()` lets the page refuse input while a run is in flight.
 */
export function wireImageInput({ input, dropZone = null, onFiles, onReject = null, multiple = false, isLocked = () => false, doc = document }) {
  const deliver = (files, source) => {
    const all = [...(files || [])];
    const list = all.filter((f) => !f.type || f.type.startsWith("image/"));
    if (!list.length && all.length && source !== "paste") {
      // Paste filters silently (clipboards often carry text); upload/drop of a non-image is an on-page error.
      onReject?.(`"${all[0].name || "file"}" is ${all[0].type || "not an image"} — please choose a PNG, JPEG, or WebP photo.`);
      return false;
    }
    if (!list.length || isLocked()) return false;
    onFiles(multiple ? list : list.slice(0, 1), source);
    return true;
  };
  const onChange = () => {
    const files = [...(input.files || [])];
    input.value = "";
    deliver(files, "upload");
  };
  const onOver = (e) => {
    e.preventDefault();
    if (!isLocked()) dropZone?.classList.add("is-drag");
  };
  const onLeave = () => dropZone?.classList.remove("is-drag");
  const onDrop = (e) => {
    // preventDefault only: the event must still bubble to window so media-input-enhance's full-page
    // drop overlay dismisses (its handler no-ops because defaultPrevented is already true).
    e.preventDefault();
    dropZone?.classList.remove("is-drag");
    deliver(e.dataTransfer?.files, "drop");
  };
  const onPaste = (e) => {
    if (e.defaultPrevented || isEditable(e.target) || input.disabled) return;
    const files = [...(e.clipboardData?.items || [])]
      .filter((it) => it.kind === "file" && it.type.startsWith("image/"))
      .map((it) => it.getAsFile())
      .filter(Boolean);
    if (files.length && deliver(files, "paste")) e.preventDefault();
  };
  input.addEventListener("change", onChange);
  if (dropZone) {
    dropZone.addEventListener("dragenter", onOver);
    dropZone.addEventListener("dragover", onOver);
    dropZone.addEventListener("dragleave", onLeave);
    dropZone.addEventListener("drop", onDrop);
  }
  doc.addEventListener("paste", onPaste);
  return () => {
    input.removeEventListener("change", onChange);
    doc.removeEventListener("paste", onPaste);
    if (dropZone) {
      dropZone.removeEventListener("dragenter", onOver);
      dropZone.removeEventListener("dragover", onOver);
      dropZone.removeEventListener("dragleave", onLeave);
      dropZone.removeEventListener("drop", onDrop);
    }
  };
}

/** Explicit "Paste image" button via the async Clipboard API (feature-detected). */
export async function readClipboardImage() {
  if (!navigator.clipboard?.read) {
    throw new Error("This browser blocks programmatic clipboard reads — press Ctrl/⌘ + V on the page instead.");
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

// ── Leak-free Blob downloads ─────────────────────────────────────────────────────────────────

const pendingDownloads = new Set();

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

// ── Shared token-only component styles ───────────────────────────────────────────────────────

export const RTDETR_CSS = `
  button, .button, select, input[type="range"], summary, .model-loader summary,
  .ladder-nav a, .crumbs a, footer a, .rd-links a, .rd-glance a, .img-credit a, details.show-code .sc-meta a {
    min-block-size: 44px;
    min-inline-size: 44px;
  }
  .crumbs a, footer a, .model-loader summary, .rd-links a, .rd-glance a, .img-credit a, details.show-code .sc-meta a {
    display: inline-flex;
    align-items: center;
  }
  .img-credit a { justify-content: center; }
  .rd-badges { display: flex; flex-wrap: wrap; gap: 0.45rem; margin: 0 0 0.6rem; }
  .rd-badge {
    display: inline-flex; align-items: center; padding: 0.2rem 0.6rem; border-radius: 999px;
    border: 1px solid var(--border); background: var(--bg-secondary);
    font-family: var(--font-mono); font-size: 0.74rem; color: var(--color);
  }
  .rd-drop {
    position: relative; overflow: hidden; display: flex; flex-direction: column; align-items: center;
    justify-content: center; gap: 0.2rem; min-block-size: 64px; min-inline-size: 44px;
    padding: 0.8rem 1rem; margin: 0.7rem 0; border: 2px dashed var(--border-strong);
    border-radius: var(--radius-sm); background: var(--bg-secondary); color: var(--color);
    text-align: center; cursor: pointer;
  }
  .rd-drop > * { min-inline-size: 0; overflow-wrap: anywhere; }
  .rd-drop:hover, .rd-drop.is-drag {
    border-color: var(--accent); background: color-mix(in srgb, var(--accent) 8%, var(--bg-raised));
  }
  .rd-drop:focus-within, .rd-drop:has(input:focus-visible) {
    outline: 3px solid var(--accent); outline-offset: 2px; border-color: var(--accent);
  }
  .rd-drop:has(input:disabled) { opacity: 0.55; cursor: not-allowed; }
  .rd-drop input[type="file"] {
    position: absolute; inset: 0; inline-size: 100%; block-size: 100%;
    min-inline-size: 44px; min-block-size: 44px; margin: 0; padding: 0; border: 0;
    opacity: 0; cursor: pointer;
  }
  .rd-row { display: flex; flex-wrap: wrap; gap: 0.55rem 0.8rem; align-items: center; margin: 0.6rem 0; }
  .rd-row > * { min-inline-size: 0; }
  .rd-field { display: flex; flex-direction: column; gap: 0.2rem; min-inline-size: 0; flex: 1 1 12rem; }
  .rd-field label, .rd-field .rd-field-label { font-size: 0.82rem; font-weight: 500; color: var(--muted); }
  .rd-field input[type="range"] { inline-size: 100%; margin-inline: 0; }
  .rd-samples {
    display: grid; grid-template-columns: repeat(auto-fill, minmax(min(100%, 7rem), 1fr));
    gap: 0.5rem; margin: 0.6rem 0;
  }
  .rd-sample {
    display: flex; flex-direction: column; gap: 0.3rem; padding: 0.3rem; min-block-size: 44px;
    border: 2px solid var(--border); border-radius: var(--radius-sm); background: var(--bg-raised);
    color: var(--color); font: inherit; font-size: 0.78rem; text-align: start; cursor: pointer;
  }
  .rd-sample:hover { border-color: var(--accent); }
  .rd-sample[aria-pressed="true"] {
    border-color: var(--accent); box-shadow: 0 0 0 2px color-mix(in srgb, var(--accent) 28%, transparent);
  }
  .rd-sample img { inline-size: 100%; block-size: 4.2rem; object-fit: cover; border-radius: 5px; display: block; }
  .rd-sample span { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .rd-stage {
    display: grid; place-items: center; border: 1px solid var(--border); border-radius: var(--radius-sm);
    background: var(--bg-secondary); padding: 0.5rem; margin-top: 0.6rem; min-inline-size: 0;
  }
  .rd-frame { position: relative; max-inline-size: 100%; line-height: 0; }
  .rd-frame canvas {
    display: block; max-inline-size: 100%; max-block-size: 64vh; inline-size: auto; block-size: auto;
    border-radius: 6px;
  }
  .rd-layer { position: absolute; inset: 0; overflow: clip; }
  .rd-box {
    position: absolute; padding: 0; margin: 0; border: 0; border-radius: 4px; background: transparent;
    box-shadow: none; cursor: pointer;
    --bw: max(var(--w), 44px); --bh: max(var(--h), 44px);
    inline-size: var(--bw); block-size: var(--bh); min-inline-size: 44px; min-block-size: 44px;
    left: clamp(0px, calc(var(--x) - var(--bw) / 2), calc(100% - var(--bw)));
    top: clamp(0px, calc(var(--y) - var(--bh) / 2), calc(100% - var(--bh)));
  }
  .rd-box:hover { background: color-mix(in srgb, var(--accent) 10%, transparent); }
  .rd-box:focus-visible { outline: 3px solid var(--accent); outline-offset: 0; background: color-mix(in srgb, var(--accent) 14%, transparent); }
  .rd-box[aria-pressed="true"] { outline: 3px solid var(--accent-ink); outline-offset: -3px; }
  .rd-chips { display: flex; flex-wrap: wrap; gap: 0.45rem; margin: 0.6rem 0; }
  .rd-chip {
    display: inline-flex; align-items: center; gap: 0.4rem; min-block-size: 44px; padding: 0.3rem 0.8rem;
    border-radius: 999px; border: 1px solid var(--border); background: var(--bg-raised); color: var(--color);
    font: inherit; font-size: 0.82rem; cursor: pointer; box-shadow: var(--shadow-sm);
  }
  .rd-chip:hover { border-color: var(--accent); color: var(--accent); background: var(--bg-raised); }
  .rd-chip[aria-pressed="true"] { background: var(--accent); border-color: var(--accent); color: var(--accent-ink); }
  .rd-swatch { inline-size: 0.7rem; block-size: 0.7rem; border-radius: 50%; flex: none; }
  .rd-metrics {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 8rem), 1fr));
    gap: 0.5rem; margin: 0.7rem 0;
  }
  .rd-metric { padding: 0.5rem 0.65rem; border: 1px solid var(--border); border-radius: var(--radius-sm); background: var(--bg-secondary); min-inline-size: 0; }
  .rd-metric span { display: block; font-family: var(--font-mono); font-size: 0.68rem; text-transform: uppercase; color: var(--muted); }
  .rd-metric strong { display: block; margin-top: 0.15rem; font-family: var(--font-mono); font-size: 0.92rem; overflow-wrap: anywhere; }
  .rd-table-wrap { overflow-x: auto; max-inline-size: 100%; margin-top: 0.6rem; }
  .rd-table { inline-size: 100%; border-collapse: collapse; font-size: 0.84rem; }
  .rd-table caption { text-align: start; font-weight: 600; margin-bottom: 0.4rem; }
  .rd-table th, .rd-table td { padding: 0.45rem 0.5rem; border-bottom: 1px solid var(--border); text-align: start; vertical-align: top; }
  .rd-table th { color: var(--muted); font-size: 0.74rem; text-transform: uppercase; }
  .rd-table tr[aria-current="true"] td { background: color-mix(in srgb, var(--accent) 10%, transparent); }
  .rd-mono { font-family: var(--font-mono); }
  .rd-note {
    border-inline-start: 4px solid var(--accent); background: color-mix(in srgb, var(--accent) 7%, var(--bg-raised));
    padding: 0.7rem 0.9rem; border-radius: 0 var(--radius-sm) var(--radius-sm) 0; font-size: 0.88rem; margin: 0.7rem 0;
  }
  .rd-good { color: var(--good); font-weight: 600; }
  .rd-bad { color: var(--bad); font-weight: 600; }
  .rd-warn { color: var(--warn); font-weight: 600; }
  .rd-bar { block-size: 0.6rem; border-radius: 999px; background: var(--bg-secondary); border: 1px solid var(--border); overflow: hidden; min-inline-size: 3rem; }
  .rd-bar > span { display: block; block-size: 100%; background: var(--accent); }
  .rd-check { display: inline-flex; align-items: center; gap: 0.2rem; min-block-size: 44px; font-size: 0.88rem; cursor: pointer; }
  .rd-check input[type="checkbox"], .rd-check input[type="radio"] {
    inline-size: 44px; block-size: 44px; min-inline-size: 44px; min-block-size: 44px; margin: 0; accent-color: var(--accent); flex: none;
  }
  .rd-cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 14rem), 1fr)); gap: 0.75rem; margin-top: 0.75rem; }
  .rd-card {
    display: block; padding: 0.9rem 1rem; border: 1px solid var(--border); border-radius: var(--radius-sm);
    background: var(--bg-raised); color: var(--color); text-decoration: none; box-shadow: var(--shadow-sm); min-block-size: 44px;
  }
  .rd-card:hover { border-color: var(--accent); }
  .rd-card h3 { margin: 0 0 0.35rem; color: var(--accent); }
  .rd-card p { margin: 0; font-size: 0.88rem; color: var(--muted); }
  .rd-video { display: block; max-inline-size: 100%; max-block-size: 50vh; border-radius: 6px; background: var(--bg-secondary); margin: 0.5rem auto 0; }
  .rd-list { display: grid; gap: 0.4rem; margin: 0.6rem 0; padding: 0; list-style: none; }
  .rd-list button { inline-size: 100%; text-align: start; justify-content: flex-start; }
  pre { max-inline-size: 100%; overflow-x: auto; }
`;

export function injectStyles(doc = document) {
  if (doc.getElementById("rtdetr-css")) return;
  const style = doc.createElement("style");
  style.id = "rtdetr-css";
  style.textContent = RTDETR_CSS;
  doc.head.append(style);
}
