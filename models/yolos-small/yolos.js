// Front-end controller for YOLOS-Small (/models/yolos-small/):
// - SerialWorkerClient: FIFO-serialized requests (<= 1 in flight), coalesced load(), worker-identity
//   guards, crash/messageerror/load-error teardown so Retry spawns a clean worker, and epoch-safe
//   dispose() rejecting everything with err.isDisposed = true (so Release never flashes an error).
// - YolosEngine (./worker.js) + DepthAnythingClient (./depth-worker.js for multi-model/).
// - createCamGuard(): aborts a pending getUserMedia, catches play() failures, pagehide cleanup.
// - Image prep (white-flatten + 0x0 guard + perturbation transform), canvas renderer with optional
//   16x16 ViT patch grid or depth-map underlay, >=44px keyboard-focusable box buttons, upload/drop/paste
//   wiring, and leak-free Blob downloads.
// DOM-only construction (zero HTML string sinks), public/styles.css tokens only (zero raw hex).

import {
  boxToPercentRect,
  clampBox,
  colorForLabel,
  computeBoundedDimensions,
  DEFAULT_SHORT_EDGE,
  DETECTION_FLOOR,
  DEVICE,
  DTYPE,
  flattenRgbaToWhiteRgb,
  normalizeDetections,
  validateImageDimensions,
} from "./yolos-core.mjs";

const YOLOS_WORKER_URL = new URL("./worker.js", import.meta.url);
const DEPTH_WORKER_URL = new URL("./depth-worker.js", import.meta.url);

export function disposedError(reason = "Released from memory") {
  const err = new Error(reason);
  err.isDisposed = true;
  return err;
}

export function yieldToMain() {
  if (typeof scheduler !== "undefined" && typeof scheduler.yield === "function") {
    return scheduler.yield();
  }
  return new Promise((resolve) => setTimeout(resolve, 0));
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
    this.onStep = null;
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
    } else if (msg.type === "step") {
      this.onStep?.(msg);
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

  dispose(reason = `${this.name} released from memory`) {
    this._epoch += 1;
    this._teardown(disposedError(reason), { sendDispose: true });
  }
}

// ── YOLOS-Small engine ───────────────────────────────────────────────────────────────────────

export class YolosEngine extends SerialWorkerClient {
  constructor({ workerFactory = null } = {}) {
    super({ url: YOLOS_WORKER_URL, name: "YOLOS-Small", workerFactory });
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
      shortEdge: Number(msg.shortEdge) || DEFAULT_SHORT_EDGE,
      patchStats: msg.patchStats || null,
      width,
      height,
      device: msg.device || this.device,
      dtype: msg.dtype || this.dtype,
    };
  }

  detect({ rgb = null, width = 0, height = 0, image = null, threshold = DETECTION_FLOOR, shortEdge = DEFAULT_SHORT_EDGE } = {}) {
    const floor = Math.max(0.05, Math.min(0.95, Number(threshold) || DETECTION_FLOOR));
    const edge = Number.isFinite(Number(shortEdge)) ? Math.round(Number(shortEdge)) : DEFAULT_SHORT_EDGE;
    if (rgb) {
      const check = validateImageDimensions(width, height);
      if (!check.ok) return Promise.reject(new Error(check.error));
      const copy = new Uint8ClampedArray(rgb);
      return this._request(
        { type: "detect", rgb: copy, width: check.width, height: check.height, threshold: floor, shortEdge: edge },
        [copy.buffer],
      );
    }
    if (image) return this._request({ type: "detect", image: String(image), threshold: floor, shortEdge: edge });
    return Promise.reject(new Error("No RGB buffer or image URL provided."));
  }
}

// ── Stage 2: Depth Anything v2 Small client ──────────────────────────────────────────────────

export class DepthAnythingClient extends SerialWorkerClient {
  constructor({ workerFactory = null } = {}) {
    super({ url: DEPTH_WORKER_URL, name: "Depth Anything v2 Small", workerFactory });
  }

  _mapResult(msg) {
    const width = Number(msg.width) || 0;
    const height = Number(msg.height) || 0;
    const gray = msg.depth ? new Uint8Array(msg.depth) : new Uint8Array(0);
    return {
      width,
      height,
      gray,
      bitmap: msg.bitmap || null,
      rawMin: Number(msg.rawMin) || 0,
      rawMax: Number(msg.rawMax) || 0,
      nanCount: Number(msg.nanCount) || 0,
      ms: Number(msg.ms) || 0,
      device: msg.device || this.device,
      dtype: msg.dtype || this.dtype,
    };
  }

  estimate({ rgb, width, height } = {}) {
    const check = validateImageDimensions(width, height);
    if (!check.ok || !rgb) return Promise.reject(new Error(check.error || "No RGB buffer provided for depth."));
    const copy = new Uint8ClampedArray(rgb);
    return this._request(
      { type: "estimate", rgb: copy, width: check.width, height: check.height },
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
        if (video.readyState != null && video.readyState < 2 && typeof video.addEventListener === "function") {
          await new Promise((resolve) => {
            let done = false;
            const finish = () => {
              if (done) return;
              done = true;
              video.removeEventListener?.("playing", finish);
              video.removeEventListener?.("loadeddata", finish);
              resolve();
            };
            video.addEventListener("playing", finish, { once: true });
            video.addEventListener("loadeddata", finish, { once: true });
            setTimeout(finish, 1500);
          });
        }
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
  if (name === "NotAllowedError" || name === "SecurityError") return "Camera permission was denied. Allow camera access in site settings, or upload/paste a photo instead.";
  if (name === "NotFoundError" || name === "OverconstrainedError") return "No camera was found on this device. Upload, drop, or paste a photo instead.";
  if (name === "NotReadableError") return "The camera is in use by another app. Close it and try again, or upload a photo.";
  return `Camera unavailable: ${err?.message || err}`;
}

// ── Media paths, image decode, RGB prep, perturbations ───────────────────────────────────────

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

/**
 * Create a perturbed canvas copy (low-light, blur, contrast, or centre crop) + packed RGB for
 * Wild's real inference stress benchmark.
 */
export function preparePerturbedCanvas(source, { filter = "none", cropFrac = 1, maxEdge = 1280 } = {}) {
  const nat = sourceSize(source);
  const check = validateImageDimensions(nat.width, nat.height);
  if (!check.ok) throw new Error(check.error);
  const frac = Math.min(1, Math.max(0.25, Number(cropFrac) || 1));
  const sw = Math.max(1, Math.round(check.width * frac));
  const sh = Math.max(1, Math.round(check.height * frac));
  const sx = Math.floor((check.width - sw) / 2);
  const sy = Math.floor((check.height - sh) / 2);
  const dims = computeBoundedDimensions(sw, sh, maxEdge);
  const canvas = document.createElement("canvas");
  canvas.width = dims.width;
  canvas.height = dims.height;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) throw new Error("2D canvas context unavailable.");
  ctx.fillStyle = "rgb(255 255 255)";
  ctx.fillRect(0, 0, dims.width, dims.height);
  ctx.save();
  if (filter && filter !== "none" && "filter" in ctx) ctx.filter = filter;
  ctx.drawImage(source, sx, sy, sw, sh, 0, 0, dims.width, dims.height);
  ctx.restore();
  const rgba = ctx.getImageData(0, 0, dims.width, dims.height).data;
  return {
    canvas,
    rgb: flattenRgbaToWhiteRgb(rgba, dims.width, dims.height),
    width: dims.width,
    height: dims.height,
  };
}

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

// ── Canvas renderer ──────────────────────────────────────────────────────────────────────────

export function drawScene(canvas, source, dets = [], {
  width,
  height,
  selectedId = null,
  highlightIds = null,
  patchGrid = null,
  depthBitmap = null,
  showLabels = true,
  tagText = null,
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
  if (depthBitmap) ctx.drawImage(depthBitmap, 0, 0, W, H);
  else ctx.drawImage(source, 0, 0, W, H);

  const unit = Math.max(1, Math.min(W, H) / 420);

  if (patchGrid && patchGrid.cols > 0 && patchGrid.rows > 0) {
    ctx.save();
    ctx.strokeStyle = "rgb(255 255 255 / 0.34)";
    ctx.lineWidth = Math.max(0.75, 0.9 * unit);
    const stepX = W / patchGrid.cols;
    const stepY = H / patchGrid.rows;
    ctx.beginPath();
    for (let c = 1; c < patchGrid.cols; c++) {
      const x = c * stepX;
      ctx.moveTo(x, 0);
      ctx.lineTo(x, H);
    }
    for (let r = 1; r < patchGrid.rows; r++) {
      const y = r * stepY;
      ctx.moveTo(0, y);
      ctx.lineTo(W, y);
    }
    ctx.stroke();
    ctx.restore();
  }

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
      const text = tagText ? tagText(d) : `${d.label} ${Math.round((Number(d.score) || 0) * 100)}%`;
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

export function renderBoxButtons(layer, dets, { width, height, selectedId = null, onSelect, describe } = {}) {
  if (!layer) return;
  const sorted = [...dets].filter((d) => d?.box).sort((a, b) => (b.area || 0) - (a.area || 0));
  const nodes = sorted.map((d, i) => {
    const r = boxToPercentRect(d.box, width, height);
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "ys-box";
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

export function wireImageInput({ input, dropZone = null, onFiles, onReject = null, multiple = false, isLocked = () => false, doc = document }) {
  const deliver = (files, source) => {
    const all = [...(files || [])];
    const list = all.filter((f) => !f.type || f.type.startsWith("image/"));
    if (!list.length && all.length && source !== "paste") {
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
  const onLeave = (e) => {
    if (dropZone && e?.relatedTarget && dropZone.contains?.(e.relatedTarget)) return;
    dropZone?.classList.remove("is-drag");
  };
  const onDrop = (e) => {
    // preventDefault ONLY (no stopPropagation) so media-input-enhance's .mie-drop-overlay dismisses cleanly.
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

export const YOLOS_CSS = `
  button, .button, select, input[type="range"], summary, .model-loader summary,
  .ladder-nav a, .crumbs a, footer a, .ys-links a, .ys-glance a, .ys-note a, .img-credit a, details.show-code .sc-meta a {
    min-block-size: 44px;
    min-inline-size: 44px;
  }
  .crumbs a, footer a, .model-loader summary, .ys-links a, .ys-glance a, .ys-note a, .img-credit a, details.show-code .sc-meta a {
    display: inline-flex;
    align-items: center;
  }
  .img-credit a { justify-content: center; }
  .ys-badges { display: flex; flex-wrap: wrap; gap: 0.45rem; margin: 0 0 0.6rem; }
  .ys-badge {
    display: inline-flex; align-items: center; padding: 0.2rem 0.6rem; border-radius: 999px;
    border: 1px solid var(--border); background: var(--bg-secondary);
    font-family: var(--font-mono); font-size: 0.74rem; color: var(--color);
  }
  .ys-drop {
    position: relative; overflow: hidden; display: flex; flex-direction: column; align-items: center;
    justify-content: center; gap: 0.2rem; min-block-size: 64px; min-inline-size: 44px;
    padding: 0.8rem 1rem; margin: 0.7rem 0; border: 2px dashed var(--border-strong);
    border-radius: var(--radius-sm); background: var(--bg-secondary); color: var(--color);
    text-align: center; cursor: pointer;
  }
  .ys-drop > * { min-inline-size: 0; overflow-wrap: anywhere; }
  .ys-drop:hover, .ys-drop.is-drag {
    border-color: var(--accent); background: color-mix(in srgb, var(--accent) 8%, var(--bg-raised));
  }
  .ys-drop:focus-within, .ys-drop:has(input:focus-visible) {
    outline: 3px solid var(--accent); outline-offset: 2px; border-color: var(--accent);
  }
  .ys-drop:has(input:disabled) { opacity: 0.55; cursor: not-allowed; }
  .ys-drop input[type="file"] {
    position: absolute; inset: 0; inline-size: 100%; block-size: 100%;
    min-inline-size: 44px; min-block-size: 44px; margin: 0; padding: 0; border: 0;
    opacity: 0; cursor: pointer;
  }
  .ys-row { display: flex; flex-wrap: wrap; gap: 0.55rem 0.8rem; align-items: center; margin: 0.6rem 0; }
  .ys-row > :not(button, .button) { min-inline-size: 0; }
  .ys-field { display: flex; flex-direction: column; gap: 0.2rem; min-inline-size: 0; flex: 1 1 12rem; }
  .ys-field label { font-size: 0.82rem; font-weight: 500; color: var(--muted); }
  .ys-field input[type="range"] { inline-size: 100%; margin-inline: 0; }
  .ys-samples {
    display: grid; grid-template-columns: repeat(auto-fill, minmax(min(100%, 7rem), 1fr));
    gap: 0.5rem; margin: 0.6rem 0;
  }
  .ys-sample {
    display: flex; flex-direction: column; gap: 0.3rem; padding: 0.3rem; min-block-size: 44px;
    border: 2px solid var(--border); border-radius: var(--radius-sm); background: var(--bg-raised);
    color: var(--color); font: inherit; font-size: 0.78rem; text-align: start; cursor: pointer;
  }
  .ys-sample:hover { border-color: var(--accent); }
  .ys-sample[aria-pressed="true"] {
    border-color: var(--accent); box-shadow: 0 0 0 2px color-mix(in srgb, var(--accent) 28%, transparent);
  }
  .ys-sample img { inline-size: 100%; block-size: 4.2rem; object-fit: cover; border-radius: 5px; display: block; }
  .ys-sample span { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .ys-stage {
    display: grid; place-items: center; border: 1px solid var(--border); border-radius: var(--radius-sm);
    background: var(--bg-secondary); padding: 0.5rem; margin-top: 0.6rem; min-inline-size: 0;
  }
  .ys-frame { position: relative; max-inline-size: 100%; line-height: 0; }
  .ys-frame canvas {
    display: block; max-inline-size: 100%; max-block-size: 64vh; inline-size: auto; block-size: auto;
    border-radius: 6px;
  }
  .ys-layer { position: absolute; inset: 0; overflow: clip; }
  .ys-box {
    position: absolute; padding: 0; margin: 0; border: 0; border-radius: 4px; background: transparent;
    box-shadow: none; cursor: pointer;
    --bw: max(var(--w), 44px); --bh: max(var(--h), 44px);
    inline-size: var(--bw); block-size: var(--bh); min-inline-size: 44px; min-block-size: 44px;
    left: clamp(0px, calc(var(--x) - var(--bw) / 2), calc(100% - var(--bw)));
    top: clamp(0px, calc(var(--y) - var(--bh) / 2), calc(100% - var(--bh)));
  }
  .ys-box:hover { background: color-mix(in srgb, var(--accent) 10%, transparent); }
  .ys-box:focus-visible { outline: 3px solid var(--accent); outline-offset: 0; background: color-mix(in srgb, var(--accent) 14%, transparent); }
  .ys-box[aria-pressed="true"] { outline: 3px solid var(--accent-ink); outline-offset: -3px; }
  .ys-chips { display: flex; flex-wrap: wrap; gap: 0.45rem; margin: 0.6rem 0; }
  .ys-chip {
    display: inline-flex; align-items: center; gap: 0.4rem; min-block-size: 44px; padding: 0.3rem 0.8rem;
    border-radius: 999px; border: 1px solid var(--border); background: var(--bg-raised); color: var(--color);
    font: inherit; font-size: 0.82rem; cursor: pointer; box-shadow: var(--shadow-sm);
  }
  .ys-chip:hover { border-color: var(--accent); color: var(--accent); background: var(--bg-raised); }
  .ys-chip[aria-pressed="true"] { background: var(--accent); border-color: var(--accent); color: var(--accent-ink); }
  .ys-swatch { inline-size: 0.7rem; block-size: 0.7rem; border-radius: 50%; flex: none; }
  .ys-metrics {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 8rem), 1fr));
    gap: 0.5rem; margin: 0.7rem 0;
  }
  .ys-metric { padding: 0.5rem 0.65rem; border: 1px solid var(--border); border-radius: var(--radius-sm); background: var(--bg-secondary); min-inline-size: 0; }
  .ys-metric span { display: block; font-family: var(--font-mono); font-size: 0.68rem; text-transform: uppercase; color: var(--muted); }
  .ys-metric strong { display: block; margin-top: 0.15rem; font-family: var(--font-mono); font-size: 0.92rem; overflow-wrap: anywhere; }
  .ys-table-wrap { overflow-x: auto; max-inline-size: 100%; margin-top: 0.6rem; }
  .ys-table { inline-size: 100%; border-collapse: collapse; font-size: 0.84rem; }
  .ys-table caption { text-align: start; font-weight: 600; margin-bottom: 0.4rem; }
  .ys-table th, .ys-table td { padding: 0.45rem 0.5rem; border-bottom: 1px solid var(--border); text-align: start; vertical-align: top; }
  .ys-table th { color: var(--muted); font-size: 0.74rem; text-transform: uppercase; }
  .ys-table tr[aria-current="true"] td { background: color-mix(in srgb, var(--accent) 10%, transparent); }
  .ys-mono { font-family: var(--font-mono); }
  .ys-note {
    border-inline-start: 4px solid var(--accent); background: color-mix(in srgb, var(--accent) 7%, var(--bg-raised));
    padding: 0.7rem 0.9rem; border-radius: 0 var(--radius-sm) var(--radius-sm) 0; font-size: 0.88rem; margin: 0.7rem 0;
  }
  .ys-good { color: var(--good); font-weight: 600; }
  .ys-bad { color: var(--bad); font-weight: 600; }
  .ys-warn { color: var(--warn); font-weight: 600; }
  .ys-bar { block-size: 0.6rem; border-radius: 999px; background: var(--bg-secondary); border: 1px solid var(--border); overflow: hidden; min-inline-size: 3rem; }
  .ys-bar > span { display: block; block-size: 100%; background: var(--accent); }
  .ys-check { display: inline-flex; align-items: center; gap: 0.35rem; min-block-size: 44px; font-size: 0.88rem; cursor: pointer; }
  .ys-check input[type="checkbox"], .ys-check input[type="radio"] {
    inline-size: 44px; block-size: 44px; min-inline-size: 44px; min-block-size: 44px; margin: 0; accent-color: var(--accent); flex: none;
  }
  .ys-cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 14rem), 1fr)); gap: 0.75rem; margin-top: 0.75rem; }
  .ys-card {
    display: block; padding: 0.9rem 1rem; border: 1px solid var(--border); border-radius: var(--radius-sm);
    background: var(--bg-raised); color: var(--color); text-decoration: none; box-shadow: var(--shadow-sm); min-block-size: 44px;
  }
  .ys-card:hover { border-color: var(--accent); }
  .ys-card h3 { margin: 0 0 0.35rem; color: var(--accent); }
  .ys-card p { margin: 0; font-size: 0.88rem; color: var(--muted); }
  .ys-video:not([hidden]) { display: block; max-inline-size: 100%; max-block-size: 50vh; border-radius: 6px; background: var(--bg-secondary); margin: 0.5rem auto 0; }
  pre { max-inline-size: 100%; overflow-x: auto; }
`;

export function injectStyles(doc = document) {
  if (doc.getElementById("yolos-small-css")) return;
  const style = doc.createElement("style");
  style.id = "yolos-small-css";
  style.textContent = YOLOS_CSS;
  doc.head.append(style);
}
