// Shared browser client for RT-DETRv2 R50vd (/models/rtdetr-v2-r50vd/):
// - SerialWorkerClient: coalesced load(), FIFO request queue (<= 1 in flight), worker-identity
//   guards, crash/messageerror/load-error teardown for clean Retry, and epoch-safe dispose()
//   rejecting pending/queued work with err.isDisposed = true.
// - RtDetrV2Engine (./worker.js) + RtDetrV1Engine (../rtdetr-r50vd/worker.js for v1 vs v2 parity).
// - createCamGuard(): generation-guarded getUserMedia + play() error cleanup + pagehide cleanup.
// - wireImageInput(): drag-drop without stopPropagation() + capture-phase dragend/drop cleanup,
//   window paste listener (!e.defaultPrevented + editable guard), and file input validation.
// - RGB prep, async JPEG/filter/scale/crop stress probe generator, canvas renderer, accessible box
//   overlay buttons, leak-free Blob downloads, and yieldToMain().

import {
  boxToPercentRect,
  clampBox,
  colorForLabel,
  computeBoundedDimensions,
  DETECTION_FLOOR,
  DEVICE,
  DTYPE,
  flattenRgbaToWhiteRgb,
  normalizeDetections,
  STAGE2_DTYPE,
  validateImageDimensions,
} from "./rtdetr-v2-r50-core.mjs";

const RTDETR_V2_WORKER_URL = new URL("./worker.js", import.meta.url);
const RTDETR_V1_WORKER_URL = new URL("../rtdetr-r50vd/worker.js", import.meta.url);

export function disposedError(reason = "Released from memory") {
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

// ── Generic lifecycle-safe worker client ─────────────────────────────────────────────────────

export class SerialWorkerClient {
  constructor({ url, name, dtype = DTYPE, workerFactory = null } = {}) {
    this._url = url;
    this.name = name || "Model";
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = DEVICE;
    this.dtype = dtype;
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
    worker.addEventListener(
      "messageerror",
      () => fatal(new Error(`${this.name} worker sent an unreadable message`)),
    );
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
    this._teardown(disposedError(reason), { sendDispose: true });
  }
}

class BaseRtDetrClient extends SerialWorkerClient {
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

export class RtDetrV2Engine extends BaseRtDetrClient {
  constructor({ workerFactory = null } = {}) {
    super({ url: RTDETR_V2_WORKER_URL, name: "RT-DETRv2 R50vd", dtype: DTYPE, workerFactory });
  }
}

export class RtDetrV1Engine extends BaseRtDetrClient {
  constructor({ workerFactory = null } = {}) {
    super({
      url: RTDETR_V1_WORKER_URL,
      name: "RT-DETR R50vd (v1)",
      dtype: STAGE2_DTYPE,
      workerFactory,
    });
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
        if (
          video.readyState != null &&
          video.readyState < 2 &&
          typeof video.addEventListener === "function"
        ) {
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
  if (name === "NotAllowedError" || name === "SecurityError") {
    return "Camera permission was denied. Allow camera access in site settings, or upload/paste a photo instead.";
  }
  if (name === "NotFoundError" || name === "OverconstrainedError") {
    return "No camera was found on this device. Upload, drop, or paste a photo instead.";
  }
  if (name === "NotReadableError") {
    return "The camera is in use by another app. Close it and try again, or upload a photo.";
  }
  return `Camera unavailable: ${err?.message || err}`;
}

// ── Media paths, image decode, RGB prep, robustness probes ───────────────────────────────────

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
      reject(new Error("Could not decode this image. Try a PNG, JPEG, or WebP photo."));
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
 * Create a perturbed canvas + packed RGB buffer for Wild's robustness stress probes:
 * scale downscale, centre crop, defocus blur, low-light/contrast, or genuine JPEG re-encoding.
 */
export async function preparePerturbedCanvas(
  source,
  { scale = 1, cropFrac = 1, filter = "none", jpegQuality = null, maxEdge = 1280 } = {},
) {
  const nat = sourceSize(source);
  const check = validateImageDimensions(nat.width, nat.height);
  if (!check.ok) throw new Error(check.error);
  const frac = Math.min(1, Math.max(0.25, Number(cropFrac) || 1));
  const sc = Math.min(1, Math.max(0.25, Number(scale) || 1));
  const sw = Math.max(1, Math.round(check.width * frac));
  const sh = Math.max(1, Math.round(check.height * frac));
  const sx = Math.floor((check.width - sw) / 2);
  const sy = Math.floor((check.height - sh) / 2);
  const bounded = computeBoundedDimensions(sw, sh, maxEdge);
  const dw = Math.max(32, Math.round(bounded.width * sc));
  const dh = Math.max(32, Math.round(bounded.height * sc));

  const canvas = document.createElement("canvas");
  canvas.width = dw;
  canvas.height = dh;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) throw new Error("2D canvas context unavailable.");
  ctx.fillStyle = "rgb(255 255 255)";
  ctx.fillRect(0, 0, dw, dh);
  ctx.save();
  if (filter && filter !== "none" && "filter" in ctx) ctx.filter = filter;
  ctx.drawImage(source, sx, sy, sw, sh, 0, 0, dw, dh);
  ctx.restore();

  let finalCanvas = canvas;
  let jpegBytes = null;
  if (jpegQuality != null && Number.isFinite(Number(jpegQuality))) {
    const q = Math.max(0.05, Math.min(0.95, Number(jpegQuality)));
    const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", q));
    if (blob) {
      jpegBytes = blob.size;
      const url = URL.createObjectURL(blob);
      try {
        const decoded = await loadImageElement(url);
        const reCanvas = document.createElement("canvas");
        reCanvas.width = dw;
        reCanvas.height = dh;
        const rctx = reCanvas.getContext("2d", { willReadFrequently: true });
        rctx.drawImage(decoded, 0, 0, dw, dh);
        finalCanvas = reCanvas;
      } finally {
        URL.revokeObjectURL(url);
      }
    }
  }

  const rgba =
    finalCanvas.getContext("2d", { willReadFrequently: true }).getImageData(0, 0, dw, dh).data;
  return {
    canvas: finalCanvas,
    rgb: flattenRgbaToWhiteRgb(rgba, dw, dh),
    width: dw,
    height: dh,
    fullWidth: bounded.width,
    fullHeight: bounded.height,
    jpegBytes,
  };
}

export function snapshotVideo(video) {
  const nat = sourceSize(video);
  const check = validateImageDimensions(nat.width, nat.height);
  if (!check.ok) {
    throw new Error("The camera has not delivered a frame yet — try again in a moment.");
  }
  const c = document.createElement("canvas");
  c.width = check.width;
  c.height = check.height;
  c.getContext("2d").drawImage(video, 0, 0, check.width, check.height);
  return c;
}

// ── Canvas renderer ──────────────────────────────────────────────────────────────────────────

export function drawScene(
  canvas,
  source,
  dets = [],
  {
    width,
    height,
    selectedId = null,
    highlightIds = null,
    compareDets = null,
    compareTag = "v1",
    primaryTag = "v2",
    showCompareTags = false,
  } = {},
) {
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

  const unit = Math.max(1, Math.min(W, H) / 420);
  const font = Math.round(Math.max(12, 12.5 * unit));

  // Optional dashed comparison overlay (used on wild/ baseline comparison & multi-model/ v1 vs v2).
  if (Array.isArray(compareDets) && compareDets.length) {
    ctx.save();
    ctx.setLineDash([6 * unit, 4 * unit]);
    ctx.lineWidth = 2.2 * unit;
    for (const d of compareDets) {
      if (!d?.box) continue;
      const b = clampBox(d.box, W, H);
      if (b.width <= 0 || b.height <= 0) continue;
      ctx.strokeStyle = "hsl(28 84% 46%)";
      ctx.strokeRect(b.xmin, b.ymin, b.width, b.height);
      if (showCompareTags) {
        const text = `${compareTag}: ${d.label} ${Math.round((Number(d.score) || 0) * 100)}%`;
        ctx.font = `600 ${font}px system-ui, sans-serif`;
        const padX = Math.round(font * 0.45);
        const padY = Math.round(font * 0.25);
        const tw = Math.min(W, ctx.measureText(text).width + padX * 2);
        const th = font + padY * 2;
        const lx = Math.max(0, Math.min(W - tw, b.xmax - tw));
        const ly = Math.min(H - th, Math.max(0, b.ymax - th));
        ctx.fillStyle = "hsl(28 84% 40%)";
        ctx.fillRect(lx, ly, tw, th);
        ctx.fillStyle = "rgb(255 255 255)";
        ctx.textBaseline = "top";
        ctx.fillText(text, lx + padX, ly + padY, Math.max(10, tw - padX * 2));
      }
    }
    ctx.restore();
  }

  const isSel = (d) => d.id === selectedId;
  const ordered = [...dets].sort((a, b) => Number(isSel(a)) - Number(isSel(b)));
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
    ctx.lineWidth = (sel || hi ? 3.6 : 2.3) * unit;
    ctx.strokeRect(b.xmin, b.ymin, b.width, b.height);

    const prefix = showCompareTags ? `${primaryTag}: ` : "";
    const text = `${prefix}${d.label} ${Math.round((Number(d.score) || 0) * 100)}%`;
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
    ctx.restore();
  }
}

export function renderBoxButtons(
  layer,
  dets,
  { width, height, selectedId = null, onSelect, describe } = {},
) {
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
      describe
        ? describe(d)
        : `${d.label}, ${Math.round((Number(d.score) || 0) * 100)}% confidence`,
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
  return (
    tag === "TEXTAREA" ||
    (tag === "INPUT" && el.type !== "file" && el.type !== "range" && el.type !== "checkbox")
  );
}

export function wireImageInput({
  input,
  dropZone = null,
  onFiles,
  onReject = null,
  multiple = false,
  isLocked = () => false,
  win = typeof window !== "undefined" ? window : null,
} = {}) {
  const deliver = (files, source) => {
    const all = [...(files || [])];
    const list = all.filter((f) => !f.type || f.type.startsWith("image/"));
    if (!list.length && all.length && source !== "paste") {
      onReject?.(
        `"${all[0].name || "file"}" is ${
          all[0].type || "not an image"
        } — please choose a PNG, JPEG, or WebP photo.`,
      );
      return false;
    }
    if (!list.length || isLocked()) return false;
    onFiles(multiple ? list : list.slice(0, 1), source);
    return true;
  };
  const clearDrag = () => {
    dropZone?.classList?.remove("is-drag");
  };
  const onChange = () => {
    const files = [...(input.files || [])];
    input.value = "";
    deliver(files, "upload");
  };
  const onOver = (e) => {
    e.preventDefault();
    if (!isLocked()) dropZone?.classList?.add("is-drag");
  };
  const onLeave = (e) => {
    if (dropZone && e?.relatedTarget && dropZone.contains?.(e.relatedTarget)) return;
    clearDrag();
  };
  const onDrop = (e) => {
    // preventDefault ONLY (no stopPropagation) so media-input-enhance's overlay dismisses cleanly.
    e.preventDefault();
    clearDrag();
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
  win?.addEventListener?.("paste", onPaste);
  win?.addEventListener?.("dragend", clearDrag, true);
  win?.addEventListener?.("drop", clearDrag, true);

  return () => {
    input.removeEventListener("change", onChange);
    win?.removeEventListener?.("paste", onPaste);
    win?.removeEventListener?.("dragend", clearDrag, true);
    win?.removeEventListener?.("drop", clearDrag, true);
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
    throw new Error(
      "This browser blocks programmatic clipboard reads — press Ctrl/⌘ + V on the page instead.",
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
