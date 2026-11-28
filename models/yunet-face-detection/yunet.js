// Front-end lifecycle-safe Web Worker clients (YuNet 0.23 MB + eDifFIQA 7.3 MB),
// webcam lifecycle guard (_startGen + pagehide cleanup), fitted-rect canvas coordinate mapping,
// white-flattened 0x0-guarded image preparation, eye-aligned face cropper, privacy blur/mosaic/bar
// renderer, AR glasses/crown/mustache snapper, and tracked Blob export helpers.
//
// Strict invariants:
//   - FIFO outbound serialization (<= 1 in-flight op per worker)
//   - Worker-identity guards + fatal error/messageerror/load-error teardown for clean Retry
//   - Immediate-reject dispose()
//   - Zero HTML string injection, zero raw hex colors (reads public/styles.css variables with rgb() fallbacks)

import {
  classifyFaceQuality,
  computeEyeAlignedTransform,
  computePaddedInputSize,
  DEFAULT_INPUT_SIZE,
  DEFAULT_MAX_DETECTIONS,
  DEFAULT_NMS_THRESHOLD,
  DEFAULT_SCORE_THRESHOLD,
  EDIFFIQA_INPUT_SIZE,
  EDIFFIQA_SIZE_MB,
  MODEL_SIZE_MB,
  validateImageDimensions,
} from "./yunet-core.mjs";

const YUNET_WORKER_URL = new URL("./worker.js", import.meta.url);
const EDIFFIQA_WORKER_URL = new URL("../face-image-quality/worker.js", import.meta.url);

// ── YuNetEngine ──────────────────────────────────────────────────────────────

export class YuNetEngine {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = "wasm";
    this.dtype = "fp32";
    this.sizeMB = MODEL_SIZE_MB;
    this.inputNames = ["input"];
    this.outputNames = [];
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
      ? this._workerFactory(YUNET_WORKER_URL)
      : new Worker(YUNET_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "OpenCV YuNet worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("OpenCV YuNet worker sent an unreadable message"));
    });

    this.worker = worker;
    return worker;
  }

  _teardownWorker(err, { sendDispose = false } = {}) {
    this.ready = false;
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
    this._rejectAll(err);
  }

  _rejectAll(err) {
    const loadWaiters = this._loadWaiters;
    this._loadWaiters = [];
    for (const w of loadWaiters) w.reject(err);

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
        this.ready = true;
        this.device = msg.device || "wasm";
        this.dtype = msg.dtype || "fp32";
        this.sizeMB = msg.sizeMB ?? MODEL_SIZE_MB;
        this.inputNames = Array.isArray(msg.inputNames) ? msg.inputNames : ["input"];
        this.outputNames = Array.isArray(msg.outputNames) ? msg.outputNames : [];
        const info = {
          device: this.device,
          dtype: this.dtype,
          sizeMB: this.sizeMB,
          inputNames: this.inputNames,
          outputNames: this.outputNames,
        };
        const waiters = this._loadWaiters;
        this._loadWaiters = [];
        for (const w of waiters) w.resolve(info);
        this._pumpQueue();
        break;
      }
      case "result": {
        if (msg.id == null) return;
        const job = this._pending.get(msg.id);
        if (!job) return;
        this._pending.delete(msg.id);
        if (this._inFlight === msg.id) this._inFlight = null;
        job.resolve(msg);
        this._pumpQueue();
        break;
      }
      case "error": {
        const err = new Error(msg.message || "OpenCV YuNet worker error");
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

  /** Coalesced load() returning { device, dtype, sizeMB, inputNames, outputNames }. */
  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) {
      return Promise.resolve({
        device: this.device,
        dtype: this.dtype,
        sizeMB: this.sizeMB,
        inputNames: this.inputNames,
        outputNames: this.outputNames,
      });
    }
    const worker = this._ensureWorker();
    const alreadyLoading = this._loadWaiters.length > 0;
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (!alreadyLoading) {
        worker.postMessage({ type: "load" });
      }
    });
  }

  /**
   * Detect faces + 5 landmarks on a prepared RGBA buffer (strictly FIFO serialized).
   * Clones caller RGBA before transfer so caller buffers remain usable.
   */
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
    scoreThreshold = DEFAULT_SCORE_THRESHOLD,
    nmsThreshold = DEFAULT_NMS_THRESHOLD,
    maxDetections = DEFAULT_MAX_DETECTIONS,
  }) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("OpenCV YuNet is not initialised yet."));
    }
    const valid = validateImageDimensions(scaledW, scaledH);
    if (!valid.ok) return Promise.reject(new Error(valid.reason));
    if (!rgba || rgba.length < scaledW * scaledH * 4) {
      return Promise.reject(new Error("Invalid RGBA buffer for YuNet detection."));
    }

    const id = ++this._id;
    const copy = new Uint8ClampedArray(rgba);
    const payload = {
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
    };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, transfer: [copy.buffer], resolve, reject });
      this._pumpQueue();
    });
  }

  /** Terminate the worker and immediately reject every queued/in-flight/load promise. */
  dispose(reason = "OpenCV YuNet disposed") {
    this._teardownWorker(new Error(reason), { sendDispose: true });
  }
}

// ── EdiffiqaStageClient (reuses ../face-image-quality/worker.js with FIFO) ───

export class EdiffiqaStageClient {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = "wasm";
    this.sizeMB = EDIFFIQA_SIZE_MB;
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
      ? this._workerFactory(EDIFFIQA_WORKER_URL)
      : new Worker(EDIFFIQA_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "eDifFIQA face-quality worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("eDifFIQA face-quality worker sent an unreadable message"));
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
    const loadWaiters = this._loadWaiters;
    this._loadWaiters = [];
    for (const waiter of loadWaiters) waiter.reject(err);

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
        this.worker.postMessage(job.payload, job.transfer);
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
      this.device = msg.device || "wasm";
      const info = { device: this.device, dtype: "fp32", sizeMB: this.sizeMB };
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      for (const w of waiters) w.resolve(info);
      this._pumpQueue();
      return;
    }
    if (msg.type === "quality") {
      const job = this._pending.get(msg.id);
      if (!job) return;
      this._pending.delete(msg.id);
      if (this._inFlight === msg.id) this._inFlight = null;
      const score = Number(msg.score);
      job.resolve({
        score,
        ms: Number(msg.ms) || 0,
        device: this.device,
        ...classifyFaceQuality(score),
      });
      this._pumpQueue();
      return;
    }
    if (msg.type === "error") {
      const err = new Error(msg.message || "eDifFIQA worker error");
      if (msg.id != null) {
        const job = this._pending.get(msg.id);
        if (!job) return;
        this._pending.delete(msg.id);
        if (this._inFlight === msg.id) this._inFlight = null;
        job.reject(err);
        this._pumpQueue();
      } else {
        this._teardownWorker(err);
      }
    }
  }

  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) {
      return Promise.resolve({ device: this.device, dtype: "fp32", sizeMB: this.sizeMB });
    }
    const worker = this._ensureWorker();
    const alreadyLoading = this._loadWaiters.length > 0;
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (!alreadyLoading) {
        worker.postMessage({ type: "load" });
      }
    });
  }

  /** Score one 112x112 RGBA face crop (cloned before transfer, FIFO serialized). */
  assess(rgba112) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("eDifFIQA quality model is not initialised yet."));
    }
    const expected = EDIFFIQA_INPUT_SIZE * EDIFFIQA_INPUT_SIZE * 4;
    const raw = rgba112?.data ? rgba112.data : rgba112;
    if (!raw || raw.length < expected) {
      return Promise.reject(new Error(`Expected 112x112 RGBA crop (${expected} bytes).`));
    }
    const id = ++this._id;
    const copy = new Uint8ClampedArray(raw.subarray(0, expected));
    const payload = { type: "assess", id, crop: copy };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, transfer: [copy.buffer], resolve, reject });
      this._pumpQueue();
    });
  }

  dispose(reason = "eDifFIQA stage disposed") {
    this._teardownWorker(new Error(reason));
  }
}

// ── Webcam Lifecycle Guard (_startGen pending-getUserMedia abort + pagehide) ─

export function createCamGuard({ getUserMedia = null, videoEl = null } = {}) {
  let _startGen = 0;
  let _stream = null;
  let _pending = false;

  function stopTracks(stream) {
    if (!stream || typeof stream.getTracks !== "function") return;
    for (const track of stream.getTracks()) {
      try {
        track.stop();
      } catch { /* ignore */ }
    }
  }

  function stop() {
    _startGen += 1;
    _pending = false;
    const old = _stream;
    _stream = null;
    stopTracks(old);
    if (videoEl && "srcObject" in videoEl) {
      try {
        videoEl.pause?.();
        videoEl.srcObject = null;
      } catch { /* ignore */ }
    }
  }

  async function start(constraints = { video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 } }, audio: false }) {
    const gum =
      getUserMedia ||
      (typeof navigator !== "undefined" && navigator.mediaDevices?.getUserMedia
        ? (c) => navigator.mediaDevices.getUserMedia(c)
        : null);
    if (!gum) {
      throw new Error("Camera capture is unavailable in this browser or context (requires HTTPS/localhost and mediaDevices.getUserMedia).");
    }

    stop();
    const myGen = ++_startGen;
    _pending = true;
    let stream = null;
    try {
      stream = await gum(constraints);
    } catch (err) {
      if (myGen === _startGen) _pending = false;
      throw err;
    }

    // If stop(), another start(), or pagehide occurred while permission prompt was open,
    // stop every track on the late-arriving MediaStream immediately so no camera LED leaks.
    if (myGen !== _startGen) {
      stopTracks(stream);
      return null;
    }

    _pending = false;
    _stream = stream;
    if (videoEl) {
      try {
        videoEl.srcObject = stream;
        if (typeof videoEl.play === "function") {
          await videoEl.play();
        }
      } catch (err) {
        stopTracks(stream);
        if (_stream === stream) _stream = null;
        if (videoEl.srcObject === stream) {
          try {
            videoEl.pause?.();
            videoEl.srcObject = null;
          } catch { /* ignore */ }
        }
        if (myGen !== _startGen) return null;
        throw err;
      }
      if (myGen !== _startGen) {
        stopTracks(stream);
        if (_stream === stream) _stream = null;
        if (videoEl.srcObject === stream) {
          try {
            videoEl.pause?.();
            videoEl.srcObject = null;
          } catch { /* ignore */ }
        }
        return null;
      }
    }
    return stream;
  }

  function bindPagehide(target = typeof window !== "undefined" ? window : null) {
    if (!target || typeof target.addEventListener !== "function") return () => {};
    const handler = () => stop();
    target.addEventListener("pagehide", handler);
    return () => target.removeEventListener("pagehide", handler);
  }

  return {
    start,
    stop,
    bindPagehide,
    get stream() { return _stream; },
    get active() { return Boolean(_stream); },
    get pending() { return _pending; },
    get startGen() { return _startGen; },
  };
}

// ── Exact Fitted-Rect Canvas Coordinate Mapping ──────────────────────────────

/**
 * Compute the exact content rectangle inside a canvas element's CSS box.
 * Works identically for natural-aspect canvases AND letterboxed/pillarboxed boxes,
 * preventing object-fit: contain click offsets.
 */
export function computeFittedCanvasRect(canvas) {
  const rect = canvas.getBoundingClientRect();
  const boxW = rect.width || 0;
  const boxH = rect.height || 0;
  const cw = canvas.width || 0;
  const ch = canvas.height || 0;
  if (boxW <= 0 || boxH <= 0 || cw <= 0 || ch <= 0) {
    return { left: rect.left || 0, top: rect.top || 0, width: boxW, height: boxH };
  }
  const contentAspect = cw / ch;
  const boxAspect = boxW / boxH;
  let drawW = boxW;
  let drawH = boxH;
  let offX = 0;
  let offY = 0;
  if (Math.abs(boxAspect - contentAspect) > 1e-3) {
    if (boxAspect > contentAspect) {
      drawH = boxH;
      drawW = boxH * contentAspect;
      offX = (boxW - drawW) * 0.5;
    } else {
      drawW = boxW;
      drawH = boxW / contentAspect;
      offY = (boxH - drawH) * 0.5;
    }
  }
  return {
    left: rect.left + offX,
    top: rect.top + offY,
    width: drawW,
    height: drawH,
  };
}

/**
 * Project a pointer/mouse event onto exact original-image pixel coordinates { x, y, inside }.
 */
export function eventToImageCoords(canvas, event, origW = canvas.width, origH = canvas.height) {
  const fit = computeFittedCanvasRect(canvas);
  if (fit.width <= 0 || fit.height <= 0 || origW <= 0 || origH <= 0) {
    return { x: 0, y: 0, normX: 0, normY: 0, inside: false };
  }
  const rx = (event.clientX - fit.left) / fit.width;
  const ry = (event.clientY - fit.top) / fit.height;
  const inside = rx >= 0 && rx <= 1 && ry >= 0 && ry <= 1;
  const normX = Math.max(0, Math.min(1, rx));
  const normY = Math.max(0, Math.min(1, ry));
  return {
    x: normX * origW,
    y: normY * origH,
    normX,
    normY,
    inside,
  };
}

/** Hit-test an image pixel point against detected face boxes (smallest containing face wins). */
export function hitTestFaces(faces, x, y) {
  if (!Array.isArray(faces) || !faces.length) return -1;
  let bestIdx = -1;
  let bestArea = Infinity;
  for (let i = 0; i < faces.length; i++) {
    const b = faces[i].box;
    if (!b) continue;
    if (x >= b.x && x <= b.x + b.w && y >= b.y && y <= b.y + b.h) {
      const area = b.w * b.h;
      if (area < bestArea) {
        bestArea = area;
        bestIdx = i;
      }
    }
  }
  return bestIdx;
}

// ── Image & Media Helpers (White-Flattened + 0x0 Guarded) ────────────────────

export function resolveMediaUrl(repoPath) {
  const clean = String(repoPath || "").replace(/^\/+/, "");
  const pathname = typeof location !== "undefined" ? location.pathname : "/";
  const idx = pathname.indexOf("/models/");
  const base = idx >= 0 ? pathname.slice(0, idx + 1) : "/";
  return `${base}${clean}`;
}

export function loadImageElement(src) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.decoding = "async";
    img.addEventListener("load", () => {
      const valid = validateImageDimensions(img.naturalWidth, img.naturalHeight);
      if (!valid.ok) {
        reject(new Error(valid.reason));
        return;
      }
      resolve(img);
    });
    img.addEventListener("error", () => {
      reject(new Error(`Failed to load image: ${src}`));
    });
    img.src = src;
  });
}

export function getSourceDimensions(source) {
  if (!source) return { width: 0, height: 0 };
  if (typeof HTMLVideoElement !== "undefined" && source instanceof HTMLVideoElement) {
    return { width: source.videoWidth || 0, height: source.videoHeight || 0 };
  }
  return {
    width: source.naturalWidth || source.width || 0,
    height: source.naturalHeight || source.height || 0,
  };
}

/**
 * Prepare a scaled RGBA buffer for YuNet from an <img>, <video>, or <canvas>.
 * Flattens transparent pixels onto white cleanly inside (scaledW x scaledH) and validates > 0x0.
 */
export function prepareYuNetInput(source, maxSide = DEFAULT_INPUT_SIZE) {
  const { width, height } = getSourceDimensions(source);
  const dims = computePaddedInputSize(width, height, maxSide);
  const c = document.createElement("canvas");
  c.width = dims.scaledW;
  c.height = dims.scaledH;
  const ctx = c.getContext("2d", { willReadFrequently: true });
  // Flatten transparent image areas onto white before pixel readback.
  ctx.fillStyle = "rgb(255, 255, 255)";
  ctx.fillRect(0, 0, dims.scaledW, dims.scaledH);
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(source, 0, 0, dims.scaledW, dims.scaledH);
  const rgba = ctx.getImageData(0, 0, dims.scaledW, dims.scaledH).data;
  return { rgba, ...dims };
}

/**
 * Extract an eye-leveled square face crop from any source using YuNet's 5 landmarks.
 * Optional Gaussian blur degradation (for proving eDifFIQA sensitivity in Multi-model).
 */
export function extractAlignedFaceCrop(
  source,
  face,
  { outputSize = 256, eyeYRatio = 0.38, eyeSpanRatio = 0.34, blurPx = 0 } = {},
) {
  const { width, height } = getSourceDimensions(source);
  const valid = validateImageDimensions(width, height);
  if (!valid.ok) throw new Error(valid.reason);

  const tr = computeEyeAlignedTransform(face, { outputSize, eyeYRatio, eyeSpanRatio });
  const c = document.createElement("canvas");
  c.width = tr.outputSize;
  c.height = tr.outputSize;
  const ctx = c.getContext("2d", { willReadFrequently: true });

  ctx.fillStyle = "rgb(255, 255, 255)";
  ctx.fillRect(0, 0, tr.outputSize, tr.outputSize);
  ctx.save();
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  if (blurPx > 0) ctx.filter = `blur(${blurPx}px)`;
  ctx.translate(tr.targetX, tr.targetY);
  ctx.rotate(tr.angleRad);
  ctx.scale(tr.scale, tr.scale);
  ctx.translate(-tr.centerX, -tr.centerY);
  ctx.drawImage(source, 0, 0, valid.width, valid.height);
  ctx.restore();
  ctx.filter = "none";

  const imageData = ctx.getImageData(0, 0, tr.outputSize, tr.outputSize);
  return { canvas: c, imageData, transform: tr };
}

// ── Design-System Token Palette (Zero Raw Hex!) ──────────────────────────────

export function readThemePalette() {
  const fallback = {
    accent: "rgb(67, 56, 202)",
    ok: "rgb(22, 163, 74)",
    warn: "rgb(217, 119, 6)",
    err: "rgb(220, 38, 38)",
    ink: "rgb(24, 24, 27)",
    paper: "rgb(255, 255, 255)",
    muted: "rgb(100, 116, 139)",
  };
  if (typeof window === "undefined" || typeof getComputedStyle !== "function") return fallback;
  const cs = getComputedStyle(document.documentElement);
  const pick = (name, fb) => {
    const val = cs.getPropertyValue(name)?.trim();
    return val || fb;
  };
  return {
    accent: pick("--accent", fallback.accent),
    ok: pick("--good", fallback.ok),
    warn: pick("--warn", fallback.warn),
    err: pick("--bad", fallback.err),
    ink: pick("--color", fallback.ink),
    paper: pick("--bg-raised", fallback.paper),
    muted: pick("--muted", fallback.muted),
  };
}

// ── Canvas Renderers (Overlays, Privacy Redaction, AR Props) ─────────────────

export function drawDetectionOverlay(
  canvas,
  source,
  faces,
  { selectedIndex = -1, showLandmarks = true, showEyeLine = true, showStride = false } = {},
) {
  const { width, height } = getSourceDimensions(source);
  const valid = validateImageDimensions(width, height);
  if (!valid.ok) return;

  canvas.width = valid.width;
  canvas.height = valid.height;
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = "rgb(255, 255, 255)";
  ctx.fillRect(0, 0, valid.width, valid.height);
  ctx.drawImage(source, 0, 0, valid.width, valid.height);

  if (!Array.isArray(faces) || !faces.length) return;
  const pal = readThemePalette();
  const baseStroke = Math.max(2, Math.round(Math.min(valid.width, valid.height) / 260));
  const lmRadius = Math.max(3, Math.round(Math.min(valid.width, valid.height) / 170));
  const fontSize = Math.max(12, Math.round(Math.min(valid.width, valid.height) / 48));

  const lmColors = [
    "rgb(37, 99, 235)",  // Right eye
    "rgb(14, 165, 233)", // Left eye
    "rgb(234, 88, 12)",  // Nose tip
    "rgb(22, 163, 74)",  // Right mouth
    "rgb(147, 51, 234)", // Left mouth
  ];

  faces.forEach((face, idx) => {
    const isSel = idx === selectedIndex;
    const b = face.box;
    ctx.save();
    ctx.lineWidth = isSel ? baseStroke * 1.65 : baseStroke;
    ctx.strokeStyle = isSel ? pal.ok : pal.accent;
    ctx.strokeRect(b.x, b.y, b.w, b.h);

    // Label pill
    const tag = showStride
      ? `#${face.id} · s${face.stride} · ${(face.score * 100).toFixed(0)}%`
      : `#${face.id} · ${(face.score * 100).toFixed(1)}%`;
    ctx.font = `600 ${fontSize}px ui-monospace, SFMono-Regular, Menlo, monospace`;
    const tw = ctx.measureText(tag).width;
    const padX = Math.max(5, Math.round(fontSize * 0.4));
    const pillH = Math.round(fontSize * 1.45);
    const pillX = Math.max(0, Math.min(valid.width - (tw + padX * 2), b.x));
    const pillY = b.y - pillH - 2 >= 0 ? b.y - pillH - 2 : Math.min(valid.height - pillH, b.y + 2);

    ctx.fillStyle = isSel ? pal.ok : pal.accent;
    ctx.fillRect(pillX, pillY, tw + padX * 2, pillH);
    ctx.fillStyle = "rgb(255, 255, 255)";
    ctx.textBaseline = "middle";
    ctx.fillText(tag, pillX + padX, pillY + pillH * 0.5);

    if (showEyeLine && face.landmarks?.length >= 2) {
      const re = face.landmarks[0];
      const le = face.landmarks[1];
      ctx.beginPath();
      ctx.moveTo(re.x, re.y);
      ctx.lineTo(le.x, le.y);
      ctx.strokeStyle = pal.warn;
      ctx.lineWidth = Math.max(1.5, baseStroke * 0.75);
      ctx.stroke();
    }

    if (showLandmarks && Array.isArray(face.landmarks)) {
      face.landmarks.forEach((pt, k) => {
        ctx.beginPath();
        ctx.arc(pt.x, pt.y, lmRadius, 0, Math.PI * 2);
        ctx.fillStyle = lmColors[k % lmColors.length];
        ctx.fill();
        ctx.lineWidth = Math.max(1.5, lmRadius * 0.35);
        ctx.strokeStyle = "rgb(255, 255, 255)";
        ctx.stroke();
      });
    }
    ctx.restore();
  });
}

/**
 * Render privacy redaction (Gaussian blur / pixel mosaic / solid bar) onto selected faces.
 */
export function renderPrivacyRedaction(
  canvas,
  source,
  faces,
  { mode = "blur", strength = 16, redactIds = null, showOutlines = true } = {},
) {
  const { width, height } = getSourceDimensions(source);
  const valid = validateImageDimensions(width, height);
  if (!valid.ok) return;

  canvas.width = valid.width;
  canvas.height = valid.height;
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = "rgb(255, 255, 255)";
  ctx.fillRect(0, 0, valid.width, valid.height);
  ctx.drawImage(source, 0, 0, valid.width, valid.height);

  const pal = readThemePalette();
  const str = Math.max(4, Math.min(48, Math.round(Number(strength) || 16)));
  const off = document.createElement("canvas");
  const offCtx = off.getContext("2d");

  for (const face of faces || []) {
    const shouldRedact = !redactIds || redactIds.has(face.id);
    const padX = face.box.w * 0.12;
    const padY = face.box.h * 0.14;
    const rx = Math.max(0, Math.floor(face.box.x - padX));
    const ry = Math.max(0, Math.floor(face.box.y - padY));
    const rw = Math.min(valid.width - rx, Math.ceil(face.box.w + padX * 2));
    const rh = Math.min(valid.height - ry, Math.ceil(face.box.h + padY * 2));
    if (rw < 2 || rh < 2) continue;

    if (shouldRedact) {
      ctx.save();
      if (mode === "blur") {
        ctx.beginPath();
        ctx.ellipse(rx + rw * 0.5, ry + rh * 0.5, rw * 0.52, rh * 0.52, 0, 0, Math.PI * 2);
        ctx.clip();
        ctx.filter = `blur(${str}px)`;
        ctx.drawImage(source, 0, 0, valid.width, valid.height);
        ctx.filter = "none";
      } else if (mode === "mosaic") {
        const block = Math.max(4, Math.round(str * 0.75));
        const sw = Math.max(2, Math.round(rw / block));
        const sh = Math.max(2, Math.round(rh / block));
        off.width = sw;
        off.height = sh;
        offCtx.imageSmoothingEnabled = true;
        offCtx.drawImage(source, rx, ry, rw, rh, 0, 0, sw, sh);
        ctx.imageSmoothingEnabled = false;
        ctx.drawImage(off, 0, 0, sw, sh, rx, ry, rw, rh);
        ctx.imageSmoothingEnabled = true;
      } else if (mode === "bar") {
        const geom = face.geometry;
        const eyeMid = geom.eyeMidpoint;
        const barW = Math.max(face.box.w * 0.92, geom.interOcularPx * 2.4);
        const barH = Math.max(12, geom.interOcularPx * 0.62);
        ctx.translate(eyeMid.x, eyeMid.y);
        ctx.rotate(geom.rollRad);
        ctx.fillStyle = "rgb(18, 18, 22)";
        ctx.fillRect(-barW * 0.5, -barH * 0.5, barW, barH);
      }
      ctx.restore();
    }

    if (showOutlines) {
      ctx.save();
      ctx.lineWidth = Math.max(2, Math.round(Math.min(valid.width, valid.height) / 300));
      ctx.setLineDash(shouldRedact ? [] : [6, 4]);
      ctx.strokeStyle = shouldRedact ? pal.accent : pal.ok;
      ctx.strokeRect(face.box.x, face.box.y, face.box.w, face.box.h);
      ctx.restore();
    }
  }
}

/**
 * Render vector AR glasses, royal crown, or handlebar mustache snapped cleanly to YuNet's
 * 5-landmark eye midpoint, inter-ocular scale, and exact head-roll angle.
 */
export function renderArProps(
  canvas,
  source,
  faces,
  { propType = "shades", scaleMul = 1.0, showHud = true, mirror = false } = {},
) {
  const { width, height } = getSourceDimensions(source);
  const valid = validateImageDimensions(width, height);
  if (!valid.ok) return;

  canvas.width = valid.width;
  canvas.height = valid.height;
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = "rgb(255, 255, 255)";
  ctx.fillRect(0, 0, valid.width, valid.height);

  ctx.save();
  if (mirror) {
    ctx.translate(valid.width, 0);
    ctx.scale(-1, 1);
  }
  ctx.drawImage(source, 0, 0, valid.width, valid.height);

  const pal = readThemePalette();
  const sMul = Math.max(0.6, Math.min(1.8, Number(scaleMul) || 1.0));

  for (const face of faces || []) {
    const geom = face.geometry;
    const iod = Math.max(12, geom.interOcularPx || face.box.w * 0.4);
    const eyeMid = geom.eyeMidpoint;
    const mouthMid = geom.mouthMidpoint;
    const nose = face.landmarks[2];

    const drawShades = () => {
      ctx.save();
      ctx.translate(eyeMid.x, eyeMid.y);
      ctx.rotate(geom.rollRad);
      const lensW = iod * 0.88 * sMul;
      const lensH = iod * 0.56 * sMul;
      const gap = iod * 0.14 * sMul;
      const frame = Math.max(2, iod * 0.08 * sMul);

      // Temple arms
      ctx.strokeStyle = "rgb(20, 22, 30)";
      ctx.lineWidth = frame;
      ctx.beginPath();
      ctx.moveTo(-(gap * 0.5 + lensW), -lensH * 0.12);
      ctx.lineTo(-(gap * 0.5 + lensW * 1.25), -lensH * 0.25);
      ctx.moveTo(gap * 0.5 + lensW, -lensH * 0.12);
      ctx.lineTo(gap * 0.5 + lensW * 1.25, -lensH * 0.25);
      ctx.stroke();

      // Lenses
      const drawLens = (lx) => {
        ctx.beginPath();
        ctx.roundRect(lx, -lensH * 0.5, lensW, lensH, lensH * 0.28);
        ctx.fillStyle = "rgba(18, 22, 38, 0.86)";
        ctx.fill();
        ctx.lineWidth = frame;
        ctx.strokeStyle = "rgb(24, 24, 34)";
        ctx.stroke();

        // Diagonal specular highlight
        ctx.beginPath();
        ctx.moveTo(lx + lensW * 0.18, -lensH * 0.34);
        ctx.lineTo(lx + lensW * 0.42, -lensH * 0.34);
        ctx.lineTo(lx + lensW * 0.22, lensH * 0.26);
        ctx.lineTo(lx + lensW * 0.08, lensH * 0.26);
        ctx.closePath();
        ctx.fillStyle = "rgba(255, 255, 255, 0.28)";
        ctx.fill();
      };
      drawLens(-(gap * 0.5 + lensW));
      drawLens(gap * 0.5);

      // Bridge
      ctx.beginPath();
      ctx.moveTo(-gap * 0.55, -lensH * 0.12);
      ctx.quadraticCurveTo(0, -lensH * 0.35, gap * 0.55, -lensH * 0.12);
      ctx.lineWidth = frame;
      ctx.strokeStyle = "rgb(24, 24, 34)";
      ctx.stroke();
      ctx.restore();
    };

    const drawVisor = () => {
      ctx.save();
      ctx.translate(eyeMid.x, eyeMid.y);
      ctx.rotate(geom.rollRad);
      const w = iod * 2.25 * sMul;
      const h = iod * 0.68 * sMul;
      const grad = ctx.createLinearGradient(-w * 0.5, 0, w * 0.5, 0);
      grad.addColorStop(0, "rgba(79, 70, 229, 0.88)");
      grad.addColorStop(0.5, "rgba(14, 165, 233, 0.88)");
      grad.addColorStop(1, "rgba(236, 72, 153, 0.88)");
      ctx.beginPath();
      ctx.roundRect(-w * 0.5, -h * 0.5, w, h, h * 0.35);
      ctx.fillStyle = grad;
      ctx.fill();
      ctx.lineWidth = Math.max(2, iod * 0.07);
      ctx.strokeStyle = "rgba(255, 255, 255, 0.9)";
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(-w * 0.38, -h * 0.15);
      ctx.lineTo(w * 0.38, -h * 0.15);
      ctx.lineWidth = Math.max(1.5, iod * 0.05);
      ctx.strokeStyle = "rgba(255, 255, 255, 0.6)";
      ctx.stroke();
      ctx.restore();
    };

    const drawCrown = () => {
      ctx.save();
      ctx.translate(eyeMid.x, eyeMid.y);
      ctx.rotate(geom.rollRad);
      const cw = iod * 2.0 * sMul;
      const ch = iod * 1.15 * sMul;
      const baseY = -iod * 1.15 * sMul;
      ctx.beginPath();
      ctx.moveTo(-cw * 0.5, baseY);
      ctx.lineTo(-cw * 0.55, baseY - ch * 0.85);
      ctx.lineTo(-cw * 0.22, baseY - ch * 0.38);
      ctx.lineTo(0, baseY - ch);
      ctx.lineTo(cw * 0.22, baseY - ch * 0.38);
      ctx.lineTo(cw * 0.55, baseY - ch * 0.85);
      ctx.lineTo(cw * 0.5, baseY);
      ctx.closePath();
      ctx.fillStyle = "rgb(245, 158, 11)";
      ctx.fill();
      ctx.lineWidth = Math.max(2, iod * 0.07);
      ctx.strokeStyle = "rgb(146, 64, 14)";
      ctx.stroke();

      // Crown jewels
      const jewels = [
        { x: -cw * 0.3, y: baseY - ch * 0.22, c: "rgb(220, 38, 38)" },
        { x: 0, y: baseY - ch * 0.25, c: "rgb(37, 99, 235)" },
        { x: cw * 0.3, y: baseY - ch * 0.22, c: "rgb(22, 163, 74)" },
      ];
      for (const j of jewels) {
        ctx.beginPath();
        ctx.arc(j.x, j.y, Math.max(2.5, iod * 0.09 * sMul), 0, Math.PI * 2);
        ctx.fillStyle = j.c;
        ctx.fill();
      }
      ctx.restore();
    };

    const drawMustache = () => {
      const mx = nose.x * 0.45 + mouthMid.x * 0.55;
      const my = nose.y * 0.45 + mouthMid.y * 0.55;
      ctx.save();
      ctx.translate(mx, my);
      ctx.rotate(geom.rollRad);
      const mw = Math.max(iod * 1.45, geom.mouthWidthPx * 1.35) * sMul;
      const mh = iod * 0.42 * sMul;
      ctx.fillStyle = "rgb(55, 38, 28)";
      for (const dir of [-1, 1]) {
        ctx.beginPath();
        ctx.moveTo(0, -mh * 0.15);
        ctx.bezierCurveTo(
          dir * mw * 0.2, -mh * 0.65,
          dir * mw * 0.42, mh * 0.2,
          dir * mw * 0.52, -mh * 0.28,
        );
        ctx.bezierCurveTo(
          dir * mw * 0.46, mh * 0.65,
          dir * mw * 0.18, mh * 0.52,
          0, mh * 0.18,
        );
        ctx.closePath();
        ctx.fill();
      }
      ctx.restore();
    };

    if (propType === "shades") drawShades();
    else if (propType === "visor") drawVisor();
    else if (propType === "crown") drawCrown();
    else if (propType === "mustache") drawMustache();
    else if (propType === "all") {
      drawCrown();
      drawShades();
      drawMustache();
    }

    if (showHud) {
      ctx.save();
      ctx.strokeStyle = pal.ok;
      ctx.lineWidth = Math.max(1.5, iod * 0.04);
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(face.landmarks[0].x, face.landmarks[0].y);
      ctx.lineTo(face.landmarks[1].x, face.landmarks[1].y);
      ctx.stroke();
      ctx.restore();
    }
  }
  ctx.restore();
}

// ── Export, Blob Cleanup & Yield Helpers ─────────────────────────────────────

const pendingDownloadUrls = new Set();

export function revokePendingDownloads() {
  for (const url of pendingDownloadUrls) {
    try {
      URL.revokeObjectURL(url);
    } catch { /* ignore */ }
  }
  pendingDownloadUrls.clear();
}

export function canvasToPngBlob(canvas) {
  return new Promise((resolve, reject) => {
    canvas.toBlob((blob) => {
      if (!blob) reject(new Error("Canvas PNG export returned an empty blob."));
      else resolve(blob);
    }, "image/png");
  });
}

export function downloadBlob(blob, filename) {
  const url = URL.createObjectURL(blob);
  pendingDownloadUrls.add(url);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => {
    if (pendingDownloadUrls.has(url)) {
      URL.revokeObjectURL(url);
      pendingDownloadUrls.delete(url);
    }
  }, 10000);
}

export function downloadTextFile(text, filename, mime = "text/plain;charset=utf-8") {
  downloadBlob(new Blob([text], { type: mime }), filename);
}

/** Cooperative yield to keep INP responsive between multi-face loops (modern-web-guidance: break-up-long-tasks). */
export async function yieldToMain() {
  if (typeof globalThis.scheduler !== "undefined" && typeof globalThis.scheduler.yield === "function") {
    await globalThis.scheduler.yield();
  } else {
    await new Promise((r) => setTimeout(r, 0));
  }
}
