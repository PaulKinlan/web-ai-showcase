// Front-end lifecycle-safe Web Worker clients (PP-DocLayoutV3 130.5 MB + PP-OCRv5 Mobile 21.5 MB),
// 800×800 white-flattened 0x0-guarded image preparation, fitted-rect canvas coordinate mapping,
// 200×200 instance-mask + polygon + reading-order trajectory renderers, region cropper, and
// tracked Blob export helpers.
//
// Strict invariants:
//   - FIFO outbound serialization (<= 1 in-flight op per worker)
//   - Worker-identity guards + fatal error/messageerror/load-error teardown for clean Retry
//   - Immediate-reject dispose() setting err.isDisposed = true (zero .status.err flash on Release)
//   - Zero HTML string injection, zero raw hex colors (reads public/styles.css variables + hsl/rgb)

import {
  DEFAULT_MAX_DETECTIONS,
  DEFAULT_SCORE_THRESHOLD,
  INPUT_SIZE,
  MASK_SIZE,
  MODEL_SIZE_MB,
  OCR_SIZE_MB,
  validateImageDimensions,
} from "./doclayout-core.mjs";

const DOCLAYOUT_WORKER_URL = new URL("./worker.js", import.meta.url);
const PPOCR_WORKER_URL = new URL("../pp-ocrv5-mobile/worker.js", import.meta.url);

function makeDisposedError(reason) {
  const err = new Error(reason);
  err.isDisposed = true;
  return err;
}

export function closeBitmapSafe(bmp) {
  if (bmp && typeof bmp.close === "function") {
    try {
      bmp.close();
    } catch { /* ignore */ }
  }
}

// ── DocLayoutEngine ──────────────────────────────────────────────────────────

export class DocLayoutEngine {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = "wasm";
    this.dtype = "fp32";
    this.sizeMB = MODEL_SIZE_MB;
    this.inputNames = ["im_shape", "image", "scale_factor"];
    this.outputNames = ["fetch_name_0", "fetch_name_1", "fetch_name_2"];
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
      ? this._workerFactory(DOCLAYOUT_WORKER_URL)
      : new Worker(DOCLAYOUT_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "PP-DocLayoutV3 worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("PP-DocLayoutV3 worker sent an unreadable message"));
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
        this.inputNames = Array.isArray(msg.inputNames) ? msg.inputNames : ["im_shape", "image", "scale_factor"];
        this.outputNames = Array.isArray(msg.outputNames) ? msg.outputNames : ["fetch_name_0", "fetch_name_1", "fetch_name_2"];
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
        const err = new Error(msg.message || "PP-DocLayoutV3 worker error");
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
   * Detect 25-class document layout regions, reading-order indices, and 200×200 instance masks
   * on a prepared 800×800 RGBA buffer (strictly FIFO serialized; clones caller buffer).
   */
  detect({
    rgba,
    inputW = INPUT_SIZE,
    inputH = INPUT_SIZE,
    origW,
    origH,
    scoreThreshold = DEFAULT_SCORE_THRESHOLD,
    maxDetections = DEFAULT_MAX_DETECTIONS,
  }) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("PP-DocLayoutV3 is not initialised yet."));
    }
    const valid = validateImageDimensions(inputW, inputH);
    if (!valid.ok) return Promise.reject(new Error(valid.reason));
    const origValid = validateImageDimensions(origW, origH);
    if (!origValid.ok) return Promise.reject(new Error(origValid.reason));
    if (!rgba || rgba.length < inputW * inputH * 4) {
      return Promise.reject(new Error("Invalid RGBA buffer for PP-DocLayoutV3 detection."));
    }

    const id = ++this._id;
    const copy = new Uint8ClampedArray(rgba);
    const payload = {
      type: "detect",
      id,
      rgba: copy,
      inputW,
      inputH,
      origW,
      origH,
      scoreThreshold,
      maxDetections,
    };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, transfer: [copy.buffer], resolve, reject });
      this._pumpQueue();
    });
  }

  /** Terminate the worker and immediately reject every queued/in-flight/load promise with err.isDisposed = true. */
  dispose(reason = "PP-DocLayoutV3 released from memory") {
    this._teardownWorker(makeDisposedError(reason), { sendDispose: true });
  }
}

// ── PpOcrStageClient (reuses ../pp-ocrv5-mobile/worker.js with FIFO + dispose) ──

export class PpOcrStageClient {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = "wasm";
    this.dictSize = 18383;
    this.sizeMB = OCR_SIZE_MB;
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
      ? this._workerFactory(PPOCR_WORKER_URL)
      : new Worker(PPOCR_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "PP-OCRv5 Mobile worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("PP-OCRv5 Mobile worker sent an unreadable message"));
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
    for (const q of queued) {
      closeBitmapSafe(q.payload?.bitmap);
      q.reject(err);
    }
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
        closeBitmapSafe(job.payload?.bitmap);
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
        if (msg.dictSize) this.dictSize = msg.dictSize;
        const info = { device: this.device, dictSize: this.dictSize, sizeMB: this.sizeMB };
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
        const err = new Error(msg.message || "PP-OCRv5 Mobile worker error");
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

  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) {
      return Promise.resolve({ device: this.device, dictSize: this.dictSize, sizeMB: this.sizeMB });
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

  /** Recognize text inside an ImageBitmap crop (strictly FIFO serialized; transfers bitmap zero-copy). */
  recognize(bitmap, opts = {}) {
    if (!this.worker || !this.ready) {
      closeBitmapSafe(bitmap);
      return Promise.reject(new Error("PP-OCRv5 Mobile is not initialised yet."));
    }
    if (!bitmap) {
      return Promise.reject(new Error("Missing ImageBitmap for PP-OCRv5 Mobile OCR."));
    }
    const id = ++this._id;
    const payload = { type: "run", id, bitmap, opts };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, transfer: [bitmap], resolve, reject });
      this._pumpQueue();
    });
  }

  dispose(reason = "PP-OCRv5 Mobile released from memory") {
    this._teardownWorker(makeDisposedError(reason), { sendDispose: true });
  }
}

// ── Image preparation, cropping & coordinate mapping ─────────────────────────

export function resolveMediaUrl(repoPath) {
  return new URL(`../../${repoPath.replace(/^\/+/, "")}`, import.meta.url).href;
}

export function loadImageElement(src) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.decoding = "async";
    img.onload = () => {
      const check = validateImageDimensions(img.naturalWidth, img.naturalHeight);
      if (!check.ok) {
        reject(new Error(check.reason));
        return;
      }
      resolve(img);
    };
    img.onerror = () => reject(new Error(`Failed to decode image (${src})`));
    img.src = src;
  });
}

/**
 * Prepare an 800×800 RGBA buffer (white-flattened for transparent uploads) for PP-DocLayoutV3.
 */
export function prepareDocLayoutInput(imgOrCanvas, targetSize = INPUT_SIZE) {
  const origW = imgOrCanvas?.naturalWidth ?? imgOrCanvas?.width ?? 0;
  const origH = imgOrCanvas?.naturalHeight ?? imgOrCanvas?.height ?? 0;
  const check = validateImageDimensions(origW, origH);
  if (!check.ok) throw new Error(check.reason);

  const canvas = document.createElement("canvas");
  canvas.width = targetSize;
  canvas.height = targetSize;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.fillStyle = "rgb(255, 255, 255)";
  ctx.fillRect(0, 0, targetSize, targetSize);
  ctx.drawImage(imgOrCanvas, 0, 0, check.width, check.height, 0, 0, targetSize, targetSize);
  const { data } = ctx.getImageData(0, 0, targetSize, targetSize);
  return {
    rgba: data,
    inputW: targetSize,
    inputH: targetSize,
    origW: check.width,
    origH: check.height,
    previewCanvas: canvas,
  };
}

/**
 * Crop a layout region from the source image onto a white-backed canvas with optional padding.
 */
export function cropRegionToCanvas(imgOrCanvas, box, { padPx = 8, maxDim = 960, minDim = 32 } = {}) {
  const origW = imgOrCanvas?.naturalWidth ?? imgOrCanvas?.width ?? 0;
  const origH = imgOrCanvas?.naturalHeight ?? imgOrCanvas?.height ?? 0;
  const check = validateImageDimensions(origW, origH);
  if (!check.ok) throw new Error(check.reason);

  const sx = Math.max(0, Math.floor(box.x0 - padPx));
  const sy = Math.max(0, Math.floor(box.y0 - padPx));
  const ex = Math.min(check.width, Math.ceil(box.x1 + padPx));
  const ey = Math.min(check.height, Math.ceil(box.y1 + padPx));
  const sw = Math.max(1, ex - sx);
  const sh = Math.max(1, ey - sy);

  let scale = 1;
  if (Math.max(sw, sh) > maxDim) {
    scale = maxDim / Math.max(sw, sh);
  } else if (Math.min(sw, sh) < minDim) {
    scale = Math.min(2, minDim / Math.min(sw, sh));
  }

  const dw = Math.max(8, Math.round(sw * scale));
  const dh = Math.max(8, Math.round(sh * scale));
  const canvas = document.createElement("canvas");
  canvas.width = dw;
  canvas.height = dh;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.fillStyle = "rgb(255, 255, 255)";
  ctx.fillRect(0, 0, dw, dh);
  ctx.drawImage(imgOrCanvas, sx, sy, sw, sh, 0, 0, dw, dh);
  return canvas;
}

/** Map a pointer event on a canvas to exact image-space coordinates without object-fit drift. */
export function eventToImageCoords(canvas, evt, imgW, imgH) {
  const rect = canvas.getBoundingClientRect();
  if (!rect || rect.width <= 0 || rect.height <= 0 || imgW <= 0 || imgH <= 0) {
    return { x: 0, y: 0, inside: false };
  }
  const scale = Math.min(rect.width / imgW, rect.height / imgH);
  const drawW = imgW * scale;
  const drawH = imgH * scale;
  const offX = (rect.width - drawW) / 2;
  const offY = (rect.height - drawH) / 2;

  const relX = evt.clientX - rect.left - offX;
  const relY = evt.clientY - rect.top - offY;
  const inside = relX >= 0 && relX <= drawW && relY >= 0 && relY <= drawH;
  return {
    x: Math.max(0, Math.min(imgW, relX / scale)),
    y: Math.max(0, Math.min(imgH, relY / scale)),
    inside,
  };
}

/** Hit-test regions at image-space (x, y); smallest containing box wins for nested regions. */
export function hitTestRegions(regions, x, y) {
  if (!Array.isArray(regions) || !regions.length) return -1;
  let bestIdx = -1;
  let bestArea = Infinity;
  for (let i = 0; i < regions.length; i++) {
    const b = regions[i]?.box;
    if (!b) continue;
    if (x >= b.x0 && x <= b.x1 && y >= b.y0 && y <= b.y1) {
      const area = Math.max(1, (b.x1 - b.x0) * (b.y1 - b.y0));
      if (area < bestArea) {
        bestArea = area;
        bestIdx = i;
      }
    }
  }
  return bestIdx;
}

// ── Theme-safe categorical colors (zero raw hex!) ────────────────────────────

const GROUP_HUES = {
  headings: 245,
  body: 205,
  tables_charts: 152,
  figures: 28,
  formulas: 315,
  chrome: 268,
};

export function getThemeTokens() {
  if (typeof document === "undefined" || typeof getComputedStyle !== "function") {
    return {
      accent: "rgb(63, 53, 232)",
      accentInk: "rgb(255, 255, 255)",
      good: "rgb(21, 108, 50)",
      bad: "rgb(180, 35, 24)",
      warn: "rgb(138, 90, 0)",
      ink: "rgb(25, 24, 22)",
      paper: "rgb(255, 255, 255)",
      isDark: false,
    };
  }
  const st = getComputedStyle(document.documentElement);
  const pick = (name, fallback) => st.getPropertyValue(name).trim() || fallback;
  const isDark = typeof matchMedia === "function" && matchMedia("(prefers-color-scheme: dark)").matches;
  return {
    accent: pick("--accent", "rgb(63, 53, 232)"),
    accentInk: pick("--accent-ink", "rgb(255, 255, 255)"),
    good: pick("--good", "rgb(21, 108, 50)"),
    bad: pick("--bad", "rgb(180, 35, 24)"),
    warn: pick("--warn", "rgb(138, 90, 0)"),
    ink: pick("--color", "rgb(25, 24, 22)"),
    paper: pick("--bg-raised", "rgb(255, 255, 255)"),
    isDark,
  };
}

export function getRegionColor(region, alpha = 1) {
  const baseHue = GROUP_HUES[region?.group] ?? 220;
  const classOffset = ((region?.classId ?? 0) * 19) % 42;
  const hue = (baseHue + classOffset) % 360;
  const sat = 76;
  const light = 42;
  return alpha >= 1
    ? `hsl(${hue} ${sat}% ${light}%)`
    : `hsl(${hue} ${sat}% ${light}% / ${alpha})`;
}

// ── Canvas Renderers ─────────────────────────────────────────────────────────

function drawRoundedRect(ctx, x, y, w, h, r) {
  const radius = Math.min(r, w / 2, h / 2);
  ctx.beginPath();
  ctx.moveTo(x + radius, y);
  ctx.lineTo(x + w - radius, y);
  ctx.quadraticCurveTo(x + w, y, x + w, y + radius);
  ctx.lineTo(x + w, y + h - radius);
  ctx.quadraticCurveTo(x + w, y + h, x + w - radius, y + h);
  ctx.lineTo(x + radius, y + h);
  ctx.quadraticCurveTo(x, y + h, x, y + h - radius);
  ctx.lineTo(x, y + radius);
  ctx.quadraticCurveTo(x, y, x + radius, y);
  ctx.closePath();
}

/**
 * Draw PP-DocLayoutV3 results onto a document-sized canvas:
 *   - 200×200 binary instance mask tint + traced polygon contour
 *   - Bounding boxes & class badges
 *   - Reading-order rank pills & optional reading-order trajectory arrows
 *   - Optional spotlight dimming for Wild X-Ray Studio
 */
export function renderDocLayoutCanvas(
  canvas,
  img,
  regions = [],
  {
    showMasks = true,
    showBoxes = true,
    showOrder = true,
    showArrows = false,
    selectedIndex = -1,
    maxOrderStep = Infinity,
    spotlightMode = false,
    spotlightClass = "all",
  } = {},
) {
  const w = img.naturalWidth || img.width;
  const h = img.naturalHeight || img.height;
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  const ctx = canvas.getContext("2d");
  const tokens = getThemeTokens();
  ctx.clearRect(0, 0, w, h);
  ctx.drawImage(img, 0, 0, w, h);

  if (!regions || !regions.length) return;

  const isHighlighted = (reg, idx) => {
    if (reg.orderRank > maxOrderStep) return false;
    if (selectedIndex >= 0) return idx === selectedIndex;
    if (spotlightClass && spotlightClass !== "all") return reg.label === spotlightClass;
    return true;
  };

  if (spotlightMode) {
    ctx.save();
    ctx.fillStyle = "rgba(18, 17, 15, 0.56)";
    ctx.fillRect(0, 0, w, h);
    ctx.restore();
  }

  const baseScale = Math.max(1, Math.min(w, h) / 720);
  const sx = w / MASK_SIZE;
  const sy = h / MASK_SIZE;

  // Pass 1: 200×200 instance masks & traced polygon contours
  if (showMasks) {
    for (let i = 0; i < regions.length; i++) {
      const reg = regions[i];
      if (reg.orderRank > maxOrderStep) continue;
      const active = isHighlighted(reg, i);
      if (spotlightMode && !active) continue;

      if (spotlightMode && reg.polygon && reg.polygon.length >= 3) {
        // Reveal original crisp document pixels inside the spotlighted mask polygon
        ctx.save();
        ctx.beginPath();
        ctx.moveTo(reg.polygon[0].x, reg.polygon[0].y);
        for (let p = 1; p < reg.polygon.length; p++) {
          ctx.lineTo(reg.polygon[p].x, reg.polygon[p].y);
        }
        ctx.closePath();
        ctx.clip();
        ctx.drawImage(img, 0, 0, w, h);
        ctx.restore();
      }

      const crop = reg.maskCrop;
      const fillAlpha = i === selectedIndex ? 0.34 : spotlightMode ? 0.24 : 0.18;
      if (crop && crop.mw > 0 && crop.mh > 0 && crop.bits && crop.bits.length >= crop.mw * crop.mh) {
        ctx.save();
        ctx.fillStyle = getRegionColor(reg, fillAlpha);
        for (let ly = 0; ly < crop.mh; ly++) {
          let runStart = -1;
          for (let lx = 0; lx <= crop.mw; lx++) {
            const on = lx < crop.mw && crop.bits[ly * crop.mw + lx] > 0;
            if (on && runStart < 0) {
              runStart = lx;
            } else if (!on && runStart >= 0) {
              const rx = (crop.mx0 + runStart) * sx;
              const ry = (crop.my0 + ly) * sy;
              const rw = (lx - runStart) * sx + 0.6;
              const rh = sy + 0.6;
              ctx.fillRect(rx, ry, rw, rh);
              runStart = -1;
            }
          }
        }
        ctx.restore();
      }

      if (reg.polygon && reg.polygon.length >= 3) {
        ctx.save();
        ctx.beginPath();
        ctx.moveTo(reg.polygon[0].x, reg.polygon[0].y);
        for (let p = 1; p < reg.polygon.length; p++) {
          ctx.lineTo(reg.polygon[p].x, reg.polygon[p].y);
        }
        ctx.closePath();
        ctx.strokeStyle = getRegionColor(reg, active ? 0.92 : 0.45);
        ctx.lineWidth = (i === selectedIndex ? 3.2 : 1.7) * baseScale;
        ctx.stroke();
        ctx.restore();
      }
    }
  }

  // Pass 2: Bounding boxes
  if (showBoxes) {
    for (let i = 0; i < regions.length; i++) {
      const reg = regions[i];
      if (reg.orderRank > maxOrderStep) continue;
      const active = isHighlighted(reg, i);
      if (spotlightMode && !active) continue;

      const b = reg.box;
      ctx.save();
      ctx.strokeStyle = i === selectedIndex ? tokens.accent : getRegionColor(reg, active ? 0.92 : 0.4);
      ctx.lineWidth = (i === selectedIndex ? 3.2 : 1.8) * baseScale;
      if (showMasks) ctx.setLineDash([6 * baseScale, 4 * baseScale]);
      ctx.strokeRect(b.x0, b.y0, b.w, b.h);
      ctx.restore();
    }
  }

  // Pass 3: Reading-order trajectory arrows (connecting consecutive regions in learned reading order)
  if (showArrows) {
    const visible = regions.filter((reg, idx) => reg.orderRank <= maxOrderStep && (!spotlightMode || isHighlighted(reg, idx)));
    if (visible.length >= 2) {
      ctx.save();
      ctx.lineCap = "round";
      ctx.lineJoin = "round";
      for (let i = 0; i < visible.length - 1; i++) {
        const a = visible[i].centroid;
        const b = visible[i + 1].centroid;
        const dx = b.x - a.x;
        const dy = b.y - a.y;
        const len = Math.hypot(dx, dy);
        if (len < 4) continue;

        const isLatest = i === visible.length - 2 && Number.isFinite(maxOrderStep);
        ctx.strokeStyle = isLatest ? tokens.accent : "rgba(38, 34, 180, 0.72)";
        ctx.fillStyle = isLatest ? tokens.accent : "rgba(38, 34, 180, 0.85)";
        ctx.lineWidth = (isLatest ? 3.4 : 2.2) * baseScale;

        ctx.beginPath();
        ctx.moveTo(a.x, a.y);
        ctx.lineTo(b.x, b.y);
        ctx.stroke();

        // Arrowhead at target centroid
        const headLen = (isLatest ? 13 : 9.5) * baseScale;
        const angle = Math.atan2(dy, dx);
        ctx.beginPath();
        ctx.moveTo(b.x, b.y);
        ctx.lineTo(b.x - headLen * Math.cos(angle - Math.PI / 6), b.y - headLen * Math.sin(angle - Math.PI / 6));
        ctx.lineTo(b.x - headLen * Math.cos(angle + Math.PI / 6), b.y - headLen * Math.sin(angle + Math.PI / 6));
        ctx.closePath();
        ctx.fill();
      }
      ctx.restore();
    }
  }

  // Pass 4: Reading-order & class pills
  if (showOrder) {
    const fontPx = Math.round(12 * baseScale);
    ctx.save();
    ctx.font = `600 ${fontPx}px ui-monospace, Menlo, monospace`;
    ctx.textBaseline = "middle";
    for (let i = 0; i < regions.length; i++) {
      const reg = regions[i];
      if (reg.orderRank > maxOrderStep) continue;
      const active = isHighlighted(reg, i);
      if (spotlightMode && !active) continue;

      const tag = `#${reg.orderRank} ${reg.label} ${Math.round(reg.score * 100)}%`;
      const metrics = ctx.measureText(tag);
      const padX = 6 * baseScale;
      const pillW = metrics.width + padX * 2;
      const pillH = Math.round(19 * baseScale);
      const px = Math.max(2, Math.min(w - pillW - 2, reg.box.x0));
      const py = reg.box.y0 - pillH - 2 >= 2 ? reg.box.y0 - pillH - 2 : Math.min(h - pillH - 2, reg.box.y0 + 2);

      drawRoundedRect(ctx, px, py, pillW, pillH, 4 * baseScale);
      ctx.fillStyle = i === selectedIndex ? tokens.accent : getRegionColor(reg, 0.94);
      ctx.fill();
      ctx.fillStyle = i === selectedIndex ? tokens.accentInk : "rgb(255, 255, 255)";
      ctx.fillText(tag, px + padX, py + pillH / 2 + 0.5);
    }
    ctx.restore();
  }
}

/**
 * Render a 200×200 instance mask magnifier onto canvas for Basics / Wild inspection.
 */
export function renderMaskInspectorCanvas(canvas, region) {
  const size = MASK_SIZE;
  if (canvas.width !== size || canvas.height !== size) {
    canvas.width = size;
    canvas.height = size;
  }
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = "rgb(24, 24, 28)";
  ctx.fillRect(0, 0, size, size);

  // Subtle 20px grid
  ctx.strokeStyle = "rgba(255, 255, 255, 0.1)";
  ctx.lineWidth = 1;
  for (let g = 20; g < size; g += 20) {
    ctx.beginPath();
    ctx.moveTo(g + 0.5, 0);
    ctx.lineTo(g + 0.5, size);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(0, g + 0.5);
    ctx.lineTo(size, g + 0.5);
    ctx.stroke();
  }

  if (!region?.maskCrop || !region.maskCrop.mw || !region.maskCrop.mh) return;
  const { mx0, my0, mw, mh, bits } = region.maskCrop;
  ctx.fillStyle = getRegionColor(region, 0.92);
  for (let ly = 0; ly < mh; ly++) {
    for (let lx = 0; lx < mw; lx++) {
      if (bits[ly * mw + lx] > 0) {
        ctx.fillRect(mx0 + lx, my0 + ly, 1, 1);
      }
    }
  }
  ctx.strokeStyle = "rgb(255, 255, 255)";
  ctx.lineWidth = 1.25;
  ctx.strokeRect(mx0 + 0.5, my0 + 0.5, mw, mh);
}

// ── Cooperative yield & Tracked Blob Exports ─────────────────────────────────

export function yieldToMain() {
  if (typeof globalThis.scheduler?.yield === "function") {
    return globalThis.scheduler.yield();
  }
  return new Promise((resolve) => setTimeout(resolve, 0));
}

const pendingBlobUrls = new Set();

export function revokePendingDownloads() {
  for (const url of pendingBlobUrls) {
    try {
      URL.revokeObjectURL(url);
    } catch { /* ignore */ }
  }
  pendingBlobUrls.clear();
}

export function canvasToPngBlob(canvas) {
  return new Promise((resolve, reject) => {
    canvas.toBlob((blob) => {
      if (!blob) reject(new Error("Canvas PNG encoding returned empty blob."));
      else resolve(blob);
    }, "image/png");
  });
}

export function downloadBlob(blob, filename) {
  const url = URL.createObjectURL(blob);
  pendingBlobUrls.add(url);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.style.display = "none";
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => {
    if (pendingBlobUrls.has(url)) {
      pendingBlobUrls.delete(url);
      try {
        URL.revokeObjectURL(url);
      } catch { /* ignore */ }
    }
  }, 10000);
}

export function downloadTextFile(text, filename, mime = "text/plain;charset=utf-8") {
  downloadBlob(new Blob([text], { type: mime }), filename);
}
