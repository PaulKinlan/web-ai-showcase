// Browser client utilities for BritishWerewolf/U-2-Netp (4.57 MB fp32 ONNX on onnxruntime-web 1.21.0)
// and paired TinyCLIP ViT-8M/16 (24.28 MB q8 WASM) multi-model stage.
//
// Strict invariants:
//   - FIFO outbound serialization (<= 1 in-flight op per worker)
//   - Worker-identity guards + fatal error/messageerror teardown for clean Retry
//   - Immediate-reject dispose() with cancelledByEpoch semantics (zero spurious error flashes)
//   - Zero HTML string injection, zero raw hex colors (reads public/styles.css variables with rgb() fallbacks)
//   - Snapshot-captured PNG / OWASP-safe SVG / formula-safe CSV / JSON exports with tracked URL cleanup

import {
  applyThresholdAndFeather,
  clamp,
  computeLetterboxLayout,
  computeMaskMetrics,
  computeTightCropBox,
  DEFAULT_FEATHER,
  DEFAULT_SOFTNESS,
  DEFAULT_THRESHOLD,
  DEVICE,
  DTYPE,
  extractActiveMask,
  INPUT_NAME,
  INPUT_SIZE,
  MODEL_SIZE_MB,
  OUTPUT_NAMES,
  TINYCLIP_SIZE_MB,
  validateImageDimensions,
} from "./u2netp-core.mjs";

const U2NETP_WORKER_URL = new URL("./worker.js", import.meta.url);
const TINYCLIP_WORKER_URL = new URL("../tinyclip-vit-8m-16-text-3m-yfcc15m/worker.js", import.meta.url);

// ── Cooperative main-thread yield (modern-web-guidance: break-up-long-tasks) ──

export async function yieldToMain() {
  if (typeof globalThis.scheduler?.yield === "function") {
    await globalThis.scheduler.yield();
    return;
  }
  await new Promise((resolve) => setTimeout(resolve, 0));
}

// ── Theme palette reader (reads public/styles.css variables; zero raw hex) ────

export function readThemeColors() {
  if (typeof document === "undefined" || typeof getComputedStyle !== "function") {
    return {
      bg: "rgb(250 248 245)",
      bgRaised: "rgb(255 255 255)",
      bgSecondary: "rgb(243 240 234)",
      ink: "rgb(24 24 27)",
      muted: "rgb(82 82 91)",
      border: "rgb(224 220 212)",
      borderStrong: "rgb(188 182 172)",
      accent: "rgb(63 53 232)",
      good: "rgb(22 128 60)",
      warn: "rgb(180 83 9)",
      bad: "rgb(185 28 28)",
    };
  }
  const s = getComputedStyle(document.documentElement);
  const pick = (name, fb) => (s.getPropertyValue(name) || "").trim() || fb;
  return {
    bg: pick("--bg", "rgb(250 248 245)"),
    bgRaised: pick("--bg-raised", "rgb(255 255 255)"),
    bgSecondary: pick("--bg-secondary", "rgb(243 240 234)"),
    ink: pick("--ink", "rgb(24 24 27)"),
    muted: pick("--muted", "rgb(82 82 91)"),
    border: pick("--border", "rgb(224 220 212)"),
    borderStrong: pick("--border-strong", "rgb(188 182 172)"),
    accent: pick("--accent", "rgb(63 53 232)"),
    good: pick("--good", "rgb(22 128 60)"),
    warn: pick("--warn", "rgb(180 83 9)"),
    bad: pick("--bad", "rgb(185 28 28)"),
  };
}

export function resolveMediaUrl(repoRelativePath, depthFromRoot = 2) {
  const prefix = "../".repeat(Math.max(0, depthFromRoot));
  return `${prefix}${String(repoRelativePath || "").replace(/^\/+/, "")}`;
}

// ── U2NetpEngine (lifecycle-safe FIFO Web Worker client) ──────────────────────

export class U2NetpEngine {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = DEVICE;
    this.dtype = DTYPE;
    this.sizeMB = MODEL_SIZE_MB;
    this.inputNames = [INPUT_NAME];
    this.outputNames = [...OUTPUT_NAMES];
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
      ? this._workerFactory(U2NETP_WORKER_URL)
      : new Worker(U2NETP_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "U-2-Netp worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("U-2-Netp worker sent an unreadable message"));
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
        this.device = msg.device || DEVICE;
        this.dtype = msg.dtype || DTYPE;
        this.sizeMB = msg.sizeMB ?? MODEL_SIZE_MB;
        this.inputNames = Array.isArray(msg.inputNames) ? msg.inputNames : [INPUT_NAME];
        this.outputNames = Array.isArray(msg.outputNames) ? msg.outputNames : [...OUTPUT_NAMES];
        const info = {
          device: this.device,
          dtype: this.dtype,
          sizeMB: this.sizeMB,
          loadMs: msg.loadMs ?? 0,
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
        const err = new Error(msg.message || "U-2-Netp worker error");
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
    const needKick = this._loadWaiters.length === 0;
    const w = this._ensureWorker();
    const p = new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
    });
    if (needKick) {
      try {
        w.postMessage({ type: "load" });
      } catch (err) {
        this._teardownWorker(err instanceof Error ? err : new Error(String(err)));
      }
    }
    return p;
  }

  /**
   * Run U-2-Netp segmentation on a prepared 320×320 RGBA Uint8ClampedArray.
   * Transfers the buffer zero-copy to the Web Worker.
   */
  async segmentPrepared({ rgba, width = INPUT_SIZE, height = INPUT_SIZE, includeStages = true }) {
    if (!this.ready || !this.worker) {
      throw new Error("U-2-Netp model is not initialised yet.");
    }
    const id = ++this._id;
    const copy = rgba instanceof Uint8ClampedArray ? new Uint8ClampedArray(rgba) : new Uint8ClampedArray(rgba);
    return new Promise((resolve, reject) => {
      this._queue.push({
        id,
        payload: { type: "segment", id, rgba: copy, width, height, includeStages },
        transfer: [copy.buffer],
        resolve,
        reject,
      });
      this._pumpQueue();
    });
  }

  /**
   * Convenience end-to-end helper: rasterize a DOM image/canvas according to letterbox or stretch
   * layout, run off-main-thread WASM inference, and return unpadded active masks + layout + timing.
   */
  async segmentSource(source, { mode = "letterbox", includeStages = true } = {}) {
    const { rgba, layout } = rasterizeSourceToU2NetRgba(source, mode);
    const t0 = performance.now();
    const res = await this.segmentPrepared({
      rgba,
      width: layout.targetSize,
      height: layout.targetSize,
      includeStages,
    });
    const totalMs = Math.round(performance.now() - t0);
    const active = extractActiveMask(res.mask, layout);
    const activeStages = {};
    if (res.stages) {
      for (const [key, u8] of Object.entries(res.stages)) {
        const f32 = new Float32Array(u8.length);
        for (let i = 0; i < u8.length; i++) f32[i] = u8[i] / 255;
        activeStages[key] = extractActiveMask(f32, layout).data;
      }
    }
    return {
      ...res,
      layout,
      activeMask: active.data,
      activeWidth: active.width,
      activeHeight: active.height,
      activeStages,
      totalMs,
    };
  }

  /** Release ORT session & terminate worker cleanly; suppresses spurious UI errors via cancelledByEpoch. */
  dispose() {
    const err = new Error("U-2-Netp model released from memory");
    err.cancelledByEpoch = true;
    this._teardownWorker(err, { sendDispose: true });
  }
}

// ── TinyClipStageClient (Stage 2 in multi-model/, reusing built worker) ───────

export class TinyClipStageClient {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = "wasm";
    this.dtype = "q8";
    this.sizeMB = TINYCLIP_SIZE_MB;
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
      ? this._workerFactory(TINYCLIP_WORKER_URL)
      : new Worker(TINYCLIP_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "TinyCLIP worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("TinyCLIP worker sent an unreadable message"));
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
    const waiters = this._loadWaiters;
    this._loadWaiters = [];
    for (const item of waiters) item.reject(err);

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
        this.dtype = msg.dtype || "q8";
        this.sizeMB = msg.sizeMB ?? TINYCLIP_SIZE_MB;
        const info = { device: this.device, dtype: this.dtype, sizeMB: this.sizeMB };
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
        const err = new Error(msg.message || "TinyCLIP worker error");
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
        break;
      }
    }
  }

  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) {
      return Promise.resolve({ device: this.device, dtype: this.dtype, sizeMB: this.sizeMB });
    }
    const needKick = this._loadWaiters.length === 0;
    const w = this._ensureWorker();
    const p = new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
    });
    if (needKick) {
      try {
        w.postMessage({ type: "load", dtype: "q8" });
      } catch (err) {
        this._teardownWorker(err instanceof Error ? err : new Error(String(err)));
      }
    }
    return p;
  }

  classifyRgb({ rgb, width, height, labels, template = "a photo of {}" }) {
    if (!this.ready || !this.worker) {
      throw new Error("TinyCLIP ViT-8M/16 is not initialised yet.");
    }
    const id = ++this._id;
    const copy = new Uint8ClampedArray(rgb);
    return new Promise((resolve, reject) => {
      this._queue.push({
        id,
        payload: {
          type: "classify",
          id,
          rgb: copy,
          width,
          height,
          labels,
          template,
          dtype: "q8",
        },
        transfer: [copy.buffer],
        resolve,
        reject,
      });
      this._pumpQueue();
    });
  }

  dispose() {
    const err = new Error("TinyCLIP model released from memory");
    err.cancelledByEpoch = true;
    this._teardownWorker(err, { sendDispose: true });
  }
}

// ── Image Loading, White-Flattening & Input Rasterization ─────────────────────

export function loadImageElement(url) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.decoding = "async";
    img.onload = () => {
      const w = img.naturalWidth || img.width;
      const h = img.naturalHeight || img.height;
      if (!w || !h) {
        reject(new Error("Decoded image has 0×0 dimensions."));
        return;
      }
      resolve(img);
    };
    img.onerror = () => reject(new Error(`Failed to load image: ${url}`));
    img.src = url;
  });
}

export async function loadUploadedImageFile(file) {
  if (!file || !file.type?.startsWith("image/")) {
    throw new Error("Please select a valid image file (PNG, JPG, WebP, AVIF).");
  }
  const objUrl = URL.createObjectURL(file);
  try {
    const img = await loadImageElement(objUrl);
    return { img, name: file.name || "uploaded-image" };
  } finally {
    URL.revokeObjectURL(objUrl);
  }
}

export function getSourceDimensions(source) {
  const w = source?.naturalWidth || source?.videoWidth || source?.width || 0;
  const h = source?.naturalHeight || source?.videoHeight || source?.height || 0;
  return validateImageDimensions(w, h);
}

/**
 * Draw any source image/canvas onto a white-flattened offscreen canvas (capped at maxEdge px
 * for snappy full-res compositing without giant 4000px memory spikes).
 */
export function prepareWorkingCanvas(source, maxEdge = 1024) {
  const { width: natW, height: natH } = getSourceDimensions(source);
  const scale = Math.min(1, maxEdge / Math.max(natW, natH));
  const w = Math.max(1, Math.round(natW * scale));
  const h = Math.max(1, Math.round(natH * scale));
  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.fillStyle = "rgb(255 255 255)";
  ctx.fillRect(0, 0, w, h);
  ctx.drawImage(source, 0, 0, w, h);
  return { canvas, width: w, height: h, origWidth: natW, origHeight: natH };
}

/**
 * Rasterize source onto a 320×320 canvas matching BritishWerewolf/U-2-Netp preprocessor_config.json.
 * Transparent pixels are flattened onto opaque white first; letterbox right/bottom padding uses black (0).
 */
export function rasterizeSourceToU2NetRgba(source, mode = "letterbox") {
  const { width, height } = getSourceDimensions(source);
  const layout = computeLetterboxLayout(width, height, INPUT_SIZE, mode);
  const c = document.createElement("canvas");
  c.width = layout.targetSize;
  c.height = layout.targetSize;
  const ctx = c.getContext("2d", { willReadFrequently: true });

  // Black letterbox pad matching zero-padding in preprocessor_config.json
  ctx.fillStyle = "rgb(0 0 0)";
  ctx.fillRect(0, 0, layout.targetSize, layout.targetSize);

  // White-flatten active image rectangle so transparent PNGs never bleed black fringe
  ctx.fillStyle = "rgb(255 255 255)";
  ctx.fillRect(0, 0, layout.drawW, layout.drawH);
  ctx.drawImage(source, 0, 0, layout.drawW, layout.drawH);

  const { data } = ctx.getImageData(0, 0, layout.targetSize, layout.targetSize);
  return { rgba: data, layout };
}

/**
 * Extract a white-flattened RGB Uint8ClampedArray (3 channels) for TinyCLIP Stage 2,
 * optionally downscaled to maxEdge so transfer + preprocessing stays fast.
 */
export function canvasToRgbBuffer(canvas, maxEdge = 384) {
  const { width: srcW, height: srcH } = getSourceDimensions(canvas);
  const scale = Math.min(1, maxEdge / Math.max(srcW, srcH));
  const w = Math.max(1, Math.round(srcW * scale));
  const h = Math.max(1, Math.round(srcH * scale));
  const tmp = document.createElement("canvas");
  tmp.width = w;
  tmp.height = h;
  const ctx = tmp.getContext("2d", { willReadFrequently: true });
  ctx.fillStyle = "rgb(255 255 255)";
  ctx.fillRect(0, 0, w, h);
  ctx.drawImage(canvas, 0, 0, w, h);
  const { data } = ctx.getImageData(0, 0, w, h);
  const rgb = new Uint8ClampedArray(w * h * 3);
  for (let i = 0, j = 0; i < data.length; i += 4, j += 3) {
    rgb[j] = data[i];
    rgb[j + 1] = data[i + 1];
    rgb[j + 2] = data[i + 2];
  }
  return { rgb, width: w, height: h };
}

// ── Canvas Compositing & Visualization Helpers ────────────────────────────────

/** Upscale an active float mask (maskW×maskH) smoothly to (outW×outH) Uint8ClampedArray alpha channel. */
export function upscaleMaskToAlphaCanvas(mask, maskW, maskH, outW, outH) {
  const small = document.createElement("canvas");
  small.width = maskW;
  small.height = maskH;
  const sctx = small.getContext("2d");
  const imgData = sctx.createImageData(maskW, maskH);
  const d = imgData.data;
  for (let i = 0; i < maskW * maskH; i++) {
    const a = Math.round(clamp(mask[i], 0, 1) * 255);
    const p = i * 4;
    d[p] = a;
    d[p + 1] = a;
    d[p + 2] = a;
    d[p + 3] = a;
  }
  sctx.putImageData(imgData, 0, 0);

  const full = document.createElement("canvas");
  full.width = outW;
  full.height = outH;
  const fctx = full.getContext("2d");
  fctx.imageSmoothingEnabled = true;
  fctx.imageSmoothingQuality = "high";
  fctx.drawImage(small, 0, 0, outW, outH);
  return full;
}

/** Build a transparent RGBA cutout offscreen canvas from source canvas + refined active mask. */
export function buildTransparentCutoutCanvas(sourceCanvas, refinedMask, maskW, maskH, cropBox = null) {
  const w = sourceCanvas.width;
  const h = sourceCanvas.height;
  const maskCanvas = upscaleMaskToAlphaCanvas(refinedMask, maskW, maskH, w, h);

  const cut = document.createElement("canvas");
  cut.width = w;
  cut.height = h;
  const ctx = cut.getContext("2d");
  ctx.drawImage(sourceCanvas, 0, 0, w, h);
  ctx.globalCompositeOperation = "destination-in";
  ctx.drawImage(maskCanvas, 0, 0, w, h);
  ctx.globalCompositeOperation = "source-over";

  if (!cropBox || cropBox.empty) return cut;

  const cropped = document.createElement("canvas");
  cropped.width = Math.max(1, cropBox.w);
  cropped.height = Math.max(1, cropBox.h);
  const cctx = cropped.getContext("2d");
  cctx.drawImage(cut, cropBox.x, cropBox.y, cropBox.w, cropBox.h, 0, 0, cropBox.w, cropBox.h);
  return cropped;
}

/** Draw subtle checkerboard pattern (reads theme border/bg tokens; zero raw hex). */
export function drawCheckerboard(ctx, width, height, cellSize = 14) {
  const theme = readThemeColors();
  ctx.fillStyle = theme.bgRaised;
  ctx.fillRect(0, 0, width, height);
  ctx.fillStyle = theme.bgSecondary;
  for (let y = 0; y < height; y += cellSize) {
    const shift = ((y / cellSize) & 1) * cellSize;
    for (let x = shift; x < width; x += cellSize * 2) {
      ctx.fillRect(x, y, cellSize, cellSize);
    }
  }
}

/** Render a perceptual saliency heatmap (indigo-to-amber-to-white) onto a target canvas. */
export function renderHeatmapToCanvas(targetCanvas, mask, maskW, maskH) {
  const small = document.createElement("canvas");
  small.width = maskW;
  small.height = maskH;
  const sctx = small.getContext("2d");
  const imgData = sctx.createImageData(maskW, maskH);
  const d = imgData.data;

  for (let i = 0; i < maskW * maskH; i++) {
    const v = clamp(mask[i], 0, 1);
    // Clean perceptual 4-stop ramp: deep slate -> indigo -> warm amber -> paper white
    let r, g, b;
    if (v < 0.33) {
      const t = v / 0.33;
      r = Math.round(18 + t * 45);
      g = Math.round(20 + t * 33);
      b = Math.round(32 + t * 180);
    } else if (v < 0.67) {
      const t = (v - 0.33) / 0.34;
      r = Math.round(63 + t * 155);
      g = Math.round(53 + t * 70);
      b = Math.round(212 - t * 165);
    } else {
      const t = (v - 0.67) / 0.33;
      r = Math.round(218 + t * 35);
      g = Math.round(123 + t * 125);
      b = Math.round(47 + t * 198);
    }
    const p = i * 4;
    d[p] = r;
    d[p + 1] = g;
    d[p + 2] = b;
    d[p + 3] = 255;
  }
  sctx.putImageData(imgData, 0, 0);

  const ctx = targetCanvas.getContext("2d");
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(small, 0, 0, targetCanvas.width, targetCanvas.height);
}

/** Render interactive Before/After Split-Wipe view on Overview canvas. */
export function renderSplitWipeCanvas(
  canvas,
  sourceCanvas,
  refinedMask,
  maskW,
  maskH,
  { splitRatio = 0.5, backdrop = "checker", showDivider = true } = {},
) {
  const w = sourceCanvas.width;
  const h = sourceCanvas.height;
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  const ctx = canvas.getContext("2d");
  const theme = readThemeColors();
  const splitX = Math.round(clamp(splitRatio, 0, 1) * w);

  // Right side (processed output)
  ctx.save();
  if (backdrop === "heatmap") {
    renderHeatmapToCanvas(canvas, refinedMask, maskW, maskH);
  } else if (backdrop === "mask") {
    const maskCanvas = upscaleMaskToAlphaCanvas(refinedMask, maskW, maskH, w, h);
    ctx.fillStyle = "rgb(14 14 18)";
    ctx.fillRect(0, 0, w, h);
    ctx.drawImage(maskCanvas, 0, 0, w, h);
  } else {
    if (backdrop === "white") {
      ctx.fillStyle = "rgb(255 255 255)";
      ctx.fillRect(0, 0, w, h);
    } else if (backdrop === "charcoal") {
      ctx.fillStyle = "rgb(28 29 36)";
      ctx.fillRect(0, 0, w, h);
    } else {
      drawCheckerboard(ctx, w, h, Math.max(12, Math.round(Math.min(w, h) / 36)));
    }
    const cut = buildTransparentCutoutCanvas(sourceCanvas, refinedMask, maskW, maskH);
    ctx.drawImage(cut, 0, 0, w, h);
  }
  ctx.restore();

  // Left side (original photo)
  if (splitX > 0) {
    ctx.save();
    ctx.beginPath();
    ctx.rect(0, 0, splitX, h);
    ctx.clip();
    ctx.drawImage(sourceCanvas, 0, 0, w, h);
    ctx.restore();
  }

  // Crisp divider line & handle
  if (showDivider && splitX > 0 && splitX < w) {
    ctx.save();
    ctx.strokeStyle = theme.accent;
    ctx.lineWidth = Math.max(2, Math.round(w / 320));
    ctx.beginPath();
    ctx.moveTo(splitX, 0);
    ctx.lineTo(splitX, h);
    ctx.stroke();

    const r = Math.max(12, Math.round(Math.min(w, h) * 0.028));
    const cy = Math.round(h / 2);
    ctx.fillStyle = theme.bgRaised;
    ctx.strokeStyle = theme.accent;
    ctx.lineWidth = Math.max(2, Math.round(r / 6));
    ctx.beginPath();
    ctx.arc(splitX, cy, r, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();

    // Subtle left/right chevrons inside divider handle
    ctx.fillStyle = theme.accent;
    const arm = Math.max(3, Math.round(r * 0.34));
    ctx.beginPath();
    ctx.moveTo(splitX - arm * 1.4, cy);
    ctx.lineTo(splitX - arm * 0.4, cy - arm * 0.8);
    ctx.lineTo(splitX - arm * 0.4, cy + arm * 0.8);
    ctx.closePath();
    ctx.fill();

    ctx.beginPath();
    ctx.moveTo(splitX + arm * 1.4, cy);
    ctx.lineTo(splitX + arm * 0.4, cy - arm * 0.8);
    ctx.lineTo(splitX + arm * 0.4, cy + arm * 0.8);
    ctx.closePath();
    ctx.fill();
    ctx.restore();
  }
}

/** Render TP / FP / FN binary mask difference overlay for Wild robustness audit. */
export function renderDiffMaskCanvas(canvas, cleanMask, stressedMask, maskW, maskH, threshold = DEFAULT_THRESHOLD) {
  const small = document.createElement("canvas");
  small.width = maskW;
  small.height = maskH;
  const sctx = small.getContext("2d");
  const imgData = sctx.createImageData(maskW, maskH);
  const d = imgData.data;

  for (let i = 0; i < maskW * maskH; i++) {
    const a = (cleanMask[i] ?? 0) >= threshold;
    const b = (stressedMask[i] ?? 0) >= threshold;
    const p = i * 4;
    if (a && b) {
      // True Positive (retained foreground): calm emerald
      d[p] = 34;
      d[p + 1] = 148;
      d[p + 2] = 88;
      d[p + 3] = 255;
    } else if (a && !b) {
      // False Negative (dropped subject region): terracotta red
      d[p] = 205;
      d[p + 1] = 56;
      d[p + 2] = 56;
      d[p + 3] = 255;
    } else if (!a && b) {
      // False Positive (background bleed): warm amber
      d[p] = 212;
      d[p + 1] = 132;
      d[p + 2] = 24;
      d[p + 3] = 255;
    } else {
      // True Negative (clean background): neutral slate
      d[p] = 26;
      d[p + 1] = 28;
      d[p + 2] = 34;
      d[p + 3] = 255;
    }
  }
  sctx.putImageData(imgData, 0, 0);

  const ctx = canvas.getContext("2d");
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(small, 0, 0, canvas.width, canvas.height);
}

/** Render a clean 16-bin alpha distribution bar chart onto a canvas (BG / Soft-Edge / FG). */
export function renderHistogramCanvas(canvas, histogram16) {
  const w = canvas.width || 320;
  const h = canvas.height || 108;
  const ctx = canvas.getContext("2d");
  const theme = readThemeColors();

  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = theme.bgSecondary;
  ctx.fillRect(0, 0, w, h);

  const bins = Array.isArray(histogram16) && histogram16.length === 16 ? histogram16 : new Array(16).fill(0);
  const maxVal = Math.max(1, ...bins);
  const padX = 10;
  const padTop = 10;
  const padBot = 20;
  const plotW = w - padX * 2;
  const plotH = h - padTop - padBot;
  const gap = 3;
  const barW = Math.max(4, (plotW - gap * 15) / 16);

  for (let i = 0; i < 16; i++) {
    // Log-compressed height so soft-edge bins remain legible beside huge 0/1 spikes
    const norm = Math.log1p(bins[i]) / Math.log1p(maxVal);
    const bh = Math.max(bins[i] > 0 ? 3 : 0, Math.round(norm * plotH));
    const x = padX + i * (barW + gap);
    const y = padTop + plotH - bh;
    if (i <= 1) ctx.fillStyle = theme.borderStrong;
    else if (i >= 14) ctx.fillStyle = theme.good;
    else ctx.fillStyle = theme.warn;
    ctx.fillRect(x, y, barW, bh);
  }

  ctx.fillStyle = theme.muted;
  ctx.font = "11px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.textBaseline = "bottom";
  ctx.textAlign = "left";
  ctx.fillText("0.0 BG", padX, h - 4);
  ctx.textAlign = "center";
  ctx.fillText("0.5 Edge", w / 2, h - 4);
  ctx.textAlign = "right";
  ctx.fillText("1.0 FG", w - padX, h - 4);
}

/**
 * Apply deterministic stress perturbations to a working canvas for the Wild Robustness Lab:
 *   - scalePct (35..100): shrinks subject onto a neutral studio backdrop
 *   - occlusionPct (0..45): draws an opaque matte occluder bar across the center-right band
 *   - noiseSigma (0..60): deterministic PRNG Gaussian-like sensor noise
 *   - brightnessPct (25..100): simulates low-light exposure drop
 */
export function buildPerturbedCanvas(
  sourceCanvas,
  { scalePct = 100, occlusionPct = 0, noiseSigma = 0, brightnessPct = 100 } = {},
) {
  const w = sourceCanvas.width;
  const h = sourceCanvas.height;
  const out = document.createElement("canvas");
  out.width = w;
  out.height = h;
  const ctx = out.getContext("2d", { willReadFrequently: true });

  // Neutral studio grey backdrop for scale-down stress
  ctx.fillStyle = "rgb(148 150 156)";
  ctx.fillRect(0, 0, w, h);

  const scale = clamp(scalePct, 30, 100) / 100;
  const dw = Math.round(w * scale);
  const dh = Math.round(h * scale);
  const ox = Math.round((w - dw) / 2);
  const oy = Math.round((h - dh) / 2);
  ctx.drawImage(sourceCanvas, ox, oy, dw, dh);

  const occ = clamp(occlusionPct, 0, 50) / 100;
  if (occ > 0.01) {
    const bw = Math.max(8, Math.round(w * occ * 0.55));
    const bh = Math.max(8, Math.round(h * occ * 0.72));
    const bx = Math.round(w * 0.52 - bw * 0.35);
    const by = Math.round(h * 0.5 - bh * 0.5);
    ctx.fillStyle = "rgb(36 38 46)";
    ctx.fillRect(bx, by, bw, bh);
  }

  const bright = clamp(brightnessPct, 20, 100) / 100;
  const sigma = clamp(noiseSigma, 0, 80);
  if (bright < 0.99 || sigma > 0.5) {
    const imgData = ctx.getImageData(0, 0, w, h);
    const d = imgData.data;
    // Fast deterministic xorshift32 PRNG for reproducible robustness numbers
    let seed = 0x51a7c3d9;
    const nextRand = () => {
      seed ^= seed << 13;
      seed ^= seed >>> 17;
      seed ^= seed << 5;
      return ((seed >>> 0) / 4294967296) - 0.5;
    };
    for (let i = 0; i < d.length; i += 4) {
      const n = sigma > 0 ? (nextRand() + nextRand() + nextRand()) * sigma * 1.15 : 0;
      d[i] = clamp(Math.round(d[i] * bright + n), 0, 255);
      d[i + 1] = clamp(Math.round(d[i + 1] * bright + n), 0, 255);
      d[i + 2] = clamp(Math.round(d[i + 2] * bright + n), 0, 255);
    }
    ctx.putImageData(imgData, 0, 0);
  }

  return out;
}

/**
 * Convenience helper combining refinement + metrics + tight crop for a single segmentation pass.
 */
export function computeRefinedMaskBundle(
  activeMask,
  activeWidth,
  activeHeight,
  origWidth,
  origHeight,
  {
    threshold = DEFAULT_THRESHOLD,
    softness = DEFAULT_SOFTNESS,
    featherPx = DEFAULT_FEATHER,
    padPct = 8,
    square = false,
  } = {},
) {
  const refined = applyThresholdAndFeather(activeMask, activeWidth, activeHeight, {
    threshold,
    softness,
    featherPx,
  });
  const metrics = computeMaskMetrics(refined, activeWidth, activeHeight, threshold);
  const crop = computeTightCropBox(metrics.bbox, origWidth, origHeight, { padPct, square });
  return { refined, metrics, crop };
}

// ── Drag/Drop & Clipboard Paste Helper ────────────────────────────────────────

export function wireImageDropAndPaste({ dropZone, fileInput, onFiles, multiple = false }) {
  if (fileInput) {
    fileInput.addEventListener("change", () => {
      const files = Array.from(fileInput.files || []).filter((f) => f.type?.startsWith("image/"));
      if (files.length) onFiles(multiple ? files : [files[0]]);
      fileInput.value = "";
    });
  }

  if (dropZone) {
    const setOver = (on) => dropZone.classList.toggle("is-dragover", on);
    dropZone.addEventListener("dragenter", (e) => {
      e.preventDefault();
      setOver(true);
    });
    dropZone.addEventListener("dragover", (e) => {
      e.preventDefault();
      setOver(true);
    });
    dropZone.addEventListener("dragleave", () => setOver(false));
    dropZone.addEventListener("drop", (e) => {
      e.preventDefault();
      setOver(false);
      const files = Array.from(e.dataTransfer?.files || []).filter((f) => f.type?.startsWith("image/"));
      if (files.length) onFiles(multiple ? files : [files[0]]);
    });
  }

  const onPaste = (e) => {
    const tag = document.activeElement?.tagName;
    if (tag === "INPUT" || tag === "TEXTAREA") return;
    const files = [];
    for (const item of e.clipboardData?.items || []) {
      if (item.type?.startsWith("image/")) {
        const f = item.getAsFile();
        if (f) files.push(f);
      }
    }
    if (files.length) {
      e.preventDefault();
      onFiles(multiple ? files : [files[0]]);
    }
  };
  window.addEventListener("paste", onPaste);
  return () => window.removeEventListener("paste", onPaste);
}

// ── Tracked Blob Export Helpers (modern-web-guidance: export-html-media-from-canvas) ──

const pendingDownloadUrls = new Set();

export function triggerBlobDownload(blob, filename) {
  const url = URL.createObjectURL(blob);
  pendingDownloadUrls.add(url);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.rel = "noopener";
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => {
    if (pendingDownloadUrls.has(url)) {
      pendingDownloadUrls.delete(url);
      URL.revokeObjectURL(url);
    }
  }, 8000);
}

export function revokePendingDownloads() {
  for (const url of pendingDownloadUrls) {
    URL.revokeObjectURL(url);
  }
  pendingDownloadUrls.clear();
}

export function exportCanvasPng(canvas, filename) {
  // Snapshot dimensions immediately before async toBlob()
  const snap = document.createElement("canvas");
  snap.width = canvas.width;
  snap.height = canvas.height;
  snap.getContext("2d").drawImage(canvas, 0, 0);
  return new Promise((resolve, reject) => {
    snap.toBlob((blob) => {
      if (!blob) {
        reject(new Error("Canvas PNG encoding failed."));
        return;
      }
      triggerBlobDownload(blob, filename);
      resolve({ bytes: blob.size, width: snap.width, height: snap.height });
    }, "image/png");
  });
}

export function exportTextFile(content, filename, mimeType = "text/plain;charset=utf-8") {
  const blob = new Blob([content], { type: mimeType });
  triggerBlobDownload(blob, filename);
  return blob.size;
}
