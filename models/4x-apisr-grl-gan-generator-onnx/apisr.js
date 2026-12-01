// Browser lifecycle-safe Web Worker clients, procedural low-res line-art/typography presets,
// interactive split-wipe + pixel loupe stage renderer, luminance histogram & tile-seam visualizers,
// drag-drop/paste/file-upload helpers, and tracked Blob/PNG download helpers for
// Xenova/4x_APISR_GRL_GAN_generator-onnx + Stage 1 BritishWerewolf/U-2-Netp.
//
// Zero top-level DOM access so Node 22 tests can import ApisrEngine and U2NetpStageClient cleanly.
// DOM-only node creation, zero raw hex paint strings, strict FIFO worker queues, cancelledByEpoch suppression.

import {
  clamp,
  computeLoupeGeometry,
  computeWorkingInputDims,
  DTYPE,
  EXACT_SIZE_MB,
  MAX_UPLOAD_BYTES,
  SCALE_FACTOR,
  U2NETP_DTYPE,
  U2NETP_INPUT_SIZE,
  U2NETP_SIZE_MB,
  validateImageDimensions,
} from "./apisr-core.mjs";

export const APISR_WORKER_URL = new URL("./worker.js", import.meta.url);
export const U2NETP_WORKER_URL = new URL("../u-2-netp/worker.js", import.meta.url);

function makeDisposedError(reason) {
  const err = new Error(reason || "Model released from memory");
  err.code = "DISPOSED";
  err.isDisposed = true;
  err.cancelledByEpoch = true;
  return err;
}

function makeCancelledError(reason) {
  const err = new Error(reason || "Inference cancelled");
  err.code = "CANCELLED";
  err.isCancelled = true;
  err.cancelledByEpoch = true;
  return err;
}

export function isCancelledError(err) {
  return Boolean(
    err &&
      (err.cancelledByEpoch === true ||
        err.isDisposed === true ||
        err.isCancelled === true ||
        err.code === "DISPOSED" ||
        err.code === "CANCELLED"),
  );
}

/** Cooperative main-thread yield (modern-web-guidance: break-up-long-tasks). */
export function yieldToMain() {
  if (globalThis.scheduler && typeof globalThis.scheduler.yield === "function") {
    return globalThis.scheduler.yield();
  }
  return new Promise((resolve) => setTimeout(resolve, 0));
}

// ── Shared Lifecycle-Safe FIFO Web Worker Client ────────────────────────────

class FifoWorkerClient {
  constructor({ workerFactory = null, url, name }) {
    this._workerFactory = workerFactory;
    this._url = url;
    this._name = name;
    this.worker = null;
    this.ready = false;
    this.readyInfo = null;
    this.onProgress = null;
    this.onTileProgress = null;
    this._loading = false;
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
      this._teardownWorker(err, { sendDispose: false });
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
    this.readyInfo = null;
    this._loading = false;
    const w = this.worker;
    this.worker = null;
    if (w) {
      if (sendDispose) {
        try {
          w.postMessage({ type: "dispose" });
        } catch {
          // Worker already closing.
        }
      }
      try {
        w.terminate();
      } catch {
        // Worker already terminated.
      }
    }

    const waiters = this._loadWaiters.splice(0);
    for (const lw of waiters) lw.reject(err);

    const pending = [...this._pending.values()];
    this._pending.clear();
    this._inFlight = null;
    for (const p of pending) p.reject(err);

    const queued = this._queue.splice(0);
    for (const q of queued) q.reject(err);
  }

  _pumpQueue() {
    while (this._inFlight == null && this._queue.length > 0 && this.worker && this.ready) {
      const job = this._queue.shift();
      this._inFlight = job.id;
      this._pending.set(job.id, job);
      try {
        if (job.transfer && job.transfer.length > 0) {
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

  _settle(id, fn) {
    const job = this._pending.get(id);
    if (!job) return;
    this._pending.delete(id);
    if (this._inFlight === id) this._inFlight = null;
    fn(job);
    this._pumpQueue();
  }

  _onMessage(msg) {
    if (!msg || typeof msg !== "object") return;
    if (msg.type === "progress") {
      if (typeof this.onProgress === "function") this.onProgress(msg.p || msg);
      return;
    }
    if (msg.type === "tileProgress") {
      const job = msg.id != null ? this._pending.get(msg.id) : null;
      if (typeof job?.onTileProgress === "function") job.onTileProgress(msg);
      if (typeof this.onTileProgress === "function") this.onTileProgress(msg);
      return;
    }
    if (msg.type === "disposed") return;
    if (msg.type === "ready") {
      this.ready = true;
      this.readyInfo = msg;
      this._loading = false;
      const waiters = this._loadWaiters.splice(0);
      for (const w of waiters) w.resolve(msg);
      this._pumpQueue();
      return;
    }
    if (msg.type === "cancelled") {
      const err = makeCancelledError(`${this._name} run cancelled`);
      if (msg.id != null) {
        this._settle(msg.id, (job) => job.reject(err));
      } else if (this._inFlight != null) {
        this._settle(this._inFlight, (job) => job.reject(err));
      }
      return;
    }
    if (msg.type === "error") {
      const err = new Error(msg.message || `${this._name} worker error`);
      if (msg.id != null && this._pending.has(msg.id)) {
        this._settle(msg.id, (job) => job.reject(err));
      } else if (this._loading || this._loadWaiters.length > 0) {
        this._teardownWorker(err, { sendDispose: false });
      } else if (this._inFlight != null) {
        this._settle(this._inFlight, (job) => job.reject(err));
      }
      return;
    }
    if (msg.type === "result") {
      if (msg.id != null && this._pending.has(msg.id)) {
        this._settle(msg.id, (job) => job.resolve(msg));
      } else if (this._inFlight != null) {
        this._settle(this._inFlight, (job) => job.resolve(msg));
      }
    }
  }

  load(onProgress) {
    if (typeof onProgress === "function") this.onProgress = onProgress;
    if (this.ready && this.worker) return Promise.resolve(this.readyInfo);
    const worker = this._ensureWorker();
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (!this._loading) {
        this._loading = true;
        try {
          worker.postMessage({ type: "load" });
        } catch (err) {
          this._teardownWorker(err instanceof Error ? err : new Error(String(err)), {
            sendDispose: false,
          });
        }
      }
    });
  }

  _enqueue(payload, transfer = [], extras = {}) {
    return new Promise((resolve, reject) => {
      if (!this.worker || !this.ready) {
        reject(new Error(`${this._name} is not initialised`));
        return;
      }
      this._queue.push({ id: payload.id, payload, transfer, resolve, reject, ...extras });
      this._pumpQueue();
    });
  }

  cancel(id = null) {
    if (!this.worker) return;
    try {
      this.worker.postMessage({ type: "cancel", id });
    } catch {
      // Ignore postMessage failure on closing worker.
    }
    if (id != null) {
      const idx = this._queue.findIndex((q) => q.id === id);
      if (idx >= 0) {
        const [removed] = this._queue.splice(idx, 1);
        removed.reject(makeCancelledError(`${this._name} queued job cancelled`));
      }
    } else if (this._queue.length > 0) {
      const err = makeCancelledError(`${this._name} queue cancelled`);
      for (const q of this._queue.splice(0)) q.reject(err);
    }
  }

  dispose(reason = `${this._name} released from memory`) {
    this._teardownWorker(makeDisposedError(reason), { sendDispose: true });
  }
}

export class ApisrEngine extends FifoWorkerClient {
  constructor({ workerFactory = null } = {}) {
    super({
      workerFactory,
      url: APISR_WORKER_URL,
      name: "4× APISR GRL-GAN",
    });
    this.device = "wasm";
    this.dtype = DTYPE;
    this.sizeMB = EXACT_SIZE_MB;
    this.scale = SCALE_FACTOR;
  }

  async load(onProgress) {
    const info = await super.load(onProgress);
    if (info) {
      this.device = info.device || "wasm";
      this.dtype = info.dtype || DTYPE;
      this.sizeMB = info.sizeMB || EXACT_SIZE_MB;
      this.scale = info.scale || SCALE_FACTOR;
    }
    return info;
  }

  upscale({
    rgba,
    width,
    height,
    refRgba = null,
    tileSize = 96,
    overlap = 8,
    onTileProgress = null,
  }) {
    validateImageDimensions(width, height);
    const id = ++this._id;
    const pixels = new Uint8ClampedArray(rgba);
    const transfer = [pixels.buffer];
    let refCopy = null;
    if (refRgba) {
      refCopy = new Uint8ClampedArray(refRgba);
      transfer.push(refCopy.buffer);
    }
    return this._enqueue(
      {
        type: "run",
        id,
        rgba: pixels,
        width: Math.round(width),
        height: Math.round(height),
        refRgba: refCopy,
        opts: { tileSize, overlap },
      },
      transfer,
      { onTileProgress },
    );
  }
}

export class U2NetpStageClient extends FifoWorkerClient {
  constructor({ workerFactory = null } = {}) {
    super({
      workerFactory,
      url: U2NETP_WORKER_URL,
      name: "U-2-Netp",
    });
    this.device = "wasm";
    this.dtype = U2NETP_DTYPE;
    this.sizeMB = U2NETP_SIZE_MB;
  }

  async load(onProgress) {
    const info = await super.load(onProgress);
    if (info) {
      this.device = info.device || "wasm";
      this.dtype = info.dtype || U2NETP_DTYPE;
      this.sizeMB = info.sizeMB || U2NETP_SIZE_MB;
    }
    return info;
  }

  segment({ rgba, width = U2NETP_INPUT_SIZE, height = U2NETP_INPUT_SIZE, includeStages = false }) {
    const id = ++this._id;
    const pixels = new Uint8ClampedArray(rgba);
    return this._enqueue(
      {
        type: "segment",
        id,
        rgba: pixels,
        width,
        height,
        includeStages,
      },
      [pixels.buffer],
    );
  }
}

// ── Media Path Resolution & Procedural Low-Res Presets (0 Raster Binaries) ─

export function resolveMediaUrl(repoRelPath, depth = 2) {
  const prefix = "../".repeat(depth);
  return prefix + repoRelPath;
}

export function loadImageElement(src) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.decoding = "async";
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error(`Failed to decode image (${src})`));
    img.src = src;
  });
}

export async function loadPresetSource(preset, depth = 2) {
  if (preset.kind === "procedural") {
    const canvas = document.createElement("canvas");
    renderProceduralPresetToCanvas(canvas, preset.id, 512, 384);
    return canvas;
  }
  try {
    return await loadImageElement(resolveMediaUrl(preset.file, depth));
  } catch {
    return await loadImageElement(resolveMediaUrl(preset.fallbackFile, depth));
  }
}

export async function loadUploadedImageFile(file) {
  if (!file) throw new Error("No file selected.");
  if (file.size === 0) throw new Error(`File "${file.name}" is empty (0 bytes).`);
  if (file.size > MAX_UPLOAD_BYTES) {
    throw new Error(
      `File "${file.name}" (${(file.size / 1e6).toFixed(1)} MB) exceeds the 24 MB local browser cap.`,
    );
  }
  const hasImageMime = typeof file.type === "string" && file.type.startsWith("image/");
  const hasImageExt = /\.(png|jpe?g|webp|avif|gif|bmp)$/i.test(file.name || "");
  if (!hasImageMime && !hasImageExt) {
    throw new Error(
      `Unsupported file "${file.name}" (${file.type || "unknown type"}). Please upload a PNG, JPEG, WebP, or AVIF image.`,
    );
  }
  const url = URL.createObjectURL(file);
  try {
    const img = await loadImageElement(url);
    validateImageDimensions(img.naturalWidth || img.width, img.naturalHeight || img.height);
    return { img, name: file.name || "uploaded-image" };
  } catch {
    throw new Error(
      `Could not decode "${file.name}" as a valid image. Try a standard PNG, JPEG, or WebP file.`,
    );
  } finally {
    URL.revokeObjectURL(url);
  }
}

/**
 * Render first-party procedural Canvas line-art or micro-typography test plates (zero raster binaries).
 * Uses explicit rgb() values (zero raw hex strings).
 */
export function renderProceduralPresetToCanvas(canvas, presetId, width = 512, height = 384) {
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d");
  if (!ctx) return canvas;

  if (presetId === "proc-text-plate") {
    // Warm editorial specimen sheet with fine rules, micro-text, and Siemens wedge
    ctx.fillStyle = "rgb(248 245 236)";
    ctx.fillRect(0, 0, width, height);

    ctx.strokeStyle = "rgb(36 33 30)";
    ctx.lineWidth = Math.max(2, width * 0.006);
    ctx.strokeRect(width * 0.04, height * 0.05, width * 0.92, height * 0.9);

    ctx.fillStyle = "rgb(63 53 232)";
    ctx.fillRect(width * 0.04, height * 0.05, width * 0.92, height * 0.14);

    ctx.fillStyle = "rgb(255 255 255)";
    ctx.font = `700 ${Math.round(height * 0.068)}px Georgia, serif`;
    ctx.textBaseline = "middle";
    ctx.fillText("APISR 4x SPECIMEN", width * 0.08, height * 0.12);

    ctx.fillStyle = "rgb(25 24 22)";
    ctx.font = `700 ${Math.round(height * 0.075)}px Georgia, serif`;
    ctx.fillText("Crisp Edge & Glyph Test", width * 0.08, height * 0.29);

    ctx.font = `600 ${Math.round(height * 0.05)}px ui-monospace, Menlo, monospace`;
    ctx.fillText("0123456789  AaBbCcDdEeFf", width * 0.08, height * 0.41);

    ctx.font = `500 ${Math.round(height * 0.042)}px system-ui, sans-serif`;
    ctx.fillStyle = "rgb(52 48 44)";
    ctx.fillText("GRL-GAN 4x super-resolution recovers fine strokes", width * 0.08, height * 0.52);
    ctx.fillText("and suppresses ringing across high-contrast ink.", width * 0.08, height * 0.59);

    // Fine resolution bar chart (bottom left)
    const barY = height * 0.69;
    const barH = height * 0.19;
    let bx = width * 0.08;
    const gaps = [14, 10, 8, 6, 5, 4, 3, 2.5];
    for (const g of gaps) {
      for (let k = 0; k < 3; k++) {
        ctx.fillStyle = "rgb(25 24 22)";
        ctx.fillRect(bx, barY, g * 0.55, barH);
        bx += g * 1.15;
      }
      bx += 6;
    }

    // Concentric radial target (bottom right)
    const cx = width * 0.81;
    const cy = height * 0.77;
    const maxR = height * 0.13;
    for (let s = 0; s < 12; s++) {
      const a0 = (s / 12) * Math.PI * 2;
      const a1 = ((s + 0.5) / 12) * Math.PI * 2;
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.arc(cx, cy, maxR, a0, a1);
      ctx.closePath();
      ctx.fillStyle = s % 2 === 0 ? "rgb(63 53 232)" : "rgb(28 26 24)";
      ctx.fill();
    }
    ctx.beginPath();
    ctx.arc(cx, cy, maxR * 0.25, 0, Math.PI * 2);
    ctx.fillStyle = "rgb(248 245 236)";
    ctx.fill();
    return canvas;
  }

  // Default: proc-cel-crest (cel-shaded anime/comic style crest with crisp dark outlines & speedlines)
  const bgGrad = ctx.createLinearGradient(0, 0, 0, height);
  bgGrad.addColorStop(0, "rgb(244 238 224)");
  bgGrad.addColorStop(1, "rgb(220 226 248)");
  ctx.fillStyle = bgGrad;
  ctx.fillRect(0, 0, width, height);

  // Manga diagonal cel speedlines
  ctx.strokeStyle = "rgb(63 53 232 / 0.18)";
  ctx.lineWidth = Math.max(2, width * 0.005);
  for (let i = -height; i < width + height; i += width * 0.055) {
    ctx.beginPath();
    ctx.moveTo(i, 0);
    ctx.lineTo(i - height * 0.45, height);
    ctx.stroke();
  }

  const cx = width * 0.5;
  const cy = height * 0.5;
  const r = Math.min(width, height) * 0.36;

  // Outer inked shield emblem
  ctx.beginPath();
  ctx.moveTo(cx, cy - r * 1.05);
  ctx.lineTo(cx + r * 0.92, cy - r * 0.55);
  ctx.lineTo(cx + r * 0.72, cy + r * 0.58);
  ctx.lineTo(cx, cy + r * 1.08);
  ctx.lineTo(cx - r * 0.72, cy + r * 0.58);
  ctx.lineTo(cx - r * 0.92, cy - r * 0.55);
  ctx.closePath();
  ctx.fillStyle = "rgb(48 54 148)";
  ctx.fill();
  ctx.lineWidth = Math.max(4, width * 0.014);
  ctx.strokeStyle = "rgb(20 19 18)";
  ctx.stroke();

  // Two-tone cel highlight band on right half of shield
  ctx.save();
  ctx.clip();
  ctx.fillStyle = "rgb(88 102 232)";
  ctx.fillRect(cx, cy - r * 1.2, r * 1.2, r * 2.4);
  // Crisp diagonal cel shadow slash
  ctx.beginPath();
  ctx.moveTo(cx - r, cy + r * 0.25);
  ctx.lineTo(cx + r, cy - r * 0.55);
  ctx.lineTo(cx + r, cy + r * 1.2);
  ctx.lineTo(cx - r, cy + r * 1.2);
  ctx.closePath();
  ctx.fillStyle = "rgb(26 30 88 / 0.42)";
  ctx.fill();
  ctx.restore();

  // Re-stroke shield ink border cleanly
  ctx.beginPath();
  ctx.moveTo(cx, cy - r * 1.05);
  ctx.lineTo(cx + r * 0.92, cy - r * 0.55);
  ctx.lineTo(cx + r * 0.72, cy + r * 0.58);
  ctx.lineTo(cx, cy + r * 1.08);
  ctx.lineTo(cx - r * 0.72, cy + r * 0.58);
  ctx.lineTo(cx - r * 0.92, cy - r * 0.55);
  ctx.closePath();
  ctx.lineWidth = Math.max(4, width * 0.014);
  ctx.strokeStyle = "rgb(20 19 18)";
  ctx.stroke();

  // Crisp amber 5-point cel star in center
  ctx.beginPath();
  const outerR = r * 0.62;
  const innerR = r * 0.27;
  for (let i = 0; i < 10; i++) {
    const a = -Math.PI / 2 + (i * Math.PI) / 5;
    const rad = i % 2 === 0 ? outerR : innerR;
    const px = cx + Math.cos(a) * rad;
    const py = cy + Math.sin(a) * rad;
    if (i === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  }
  ctx.closePath();
  ctx.fillStyle = "rgb(248 188 52)";
  ctx.fill();
  ctx.lineWidth = Math.max(3, width * 0.01);
  ctx.strokeStyle = "rgb(20 19 18)";
  ctx.stroke();

  // Inner specular crescent highlight + bold ribbon text
  ctx.beginPath();
  ctx.arc(cx - r * 0.14, cy - r * 0.14, r * 0.11, 0, Math.PI * 2);
  ctx.fillStyle = "rgb(255 248 220)";
  ctx.fill();

  ctx.fillStyle = "rgb(22 20 19)";
  ctx.fillRect(width * 0.06, height * 0.08, width * 0.24, height * 0.11);
  ctx.fillStyle = "rgb(255 255 255)";
  ctx.font = `700 ${Math.round(height * 0.055)}px ui-monospace, Menlo, monospace`;
  ctx.textBaseline = "middle";
  ctx.fillText("CEL 4X", width * 0.085, height * 0.138);

  return canvas;
}

/**
 * Extract both the working low-res input RGBA (inW × inH) AND the aligned high-res clean reference
 * RGBA (outW × outH = 4·inW × 4·inH) from an HTMLImageElement or HTMLCanvasElement.
 */
export function extractWorkingBundle(source, { maxSide = 128, crop = null } = {}) {
  const natW = source.naturalWidth || source.width;
  const natH = source.naturalHeight || source.height;
  validateImageDimensions(natW, natH);

  const sx = crop ? Math.round(crop.x * natW) : 0;
  const sy = crop ? Math.round(crop.y * natH) : 0;
  const sw = crop ? Math.max(16, Math.round(crop.w * natW)) : natW;
  const sh = crop ? Math.max(16, Math.round(crop.h * natH)) : natH;

  const dims = computeWorkingInputDims(sw, sh, maxSide);

  const refCanvas = document.createElement("canvas");
  refCanvas.width = dims.outW;
  refCanvas.height = dims.outH;
  const refCtx = refCanvas.getContext("2d", { willReadFrequently: true });
  refCtx.imageSmoothingEnabled = true;
  refCtx.imageSmoothingQuality = "high";
  refCtx.drawImage(source, sx, sy, sw, sh, 0, 0, dims.outW, dims.outH);
  const refRgba = new Uint8ClampedArray(refCtx.getImageData(0, 0, dims.outW, dims.outH).data);

  const inCanvas = document.createElement("canvas");
  inCanvas.width = dims.inW;
  inCanvas.height = dims.inH;
  const inCtx = inCanvas.getContext("2d", { willReadFrequently: true });
  inCtx.imageSmoothingEnabled = true;
  inCtx.imageSmoothingQuality = "high";
  inCtx.drawImage(refCanvas, 0, 0, dims.outW, dims.outH, 0, 0, dims.inW, dims.inH);
  const inRgba = new Uint8ClampedArray(inCtx.getImageData(0, 0, dims.inW, dims.inH).data);

  return {
    ...dims,
    inRgba,
    refRgba,
    srcCrop: { sx, sy, sw, sh },
  };
}

/** Draw an RGBA Uint8ClampedArray directly onto a target HTMLCanvasElement. */
export function drawRgbaToCanvas(canvas, rgba, width, height) {
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  ctx.putImageData(new ImageData(new Uint8ClampedArray(rgba), width, height), 0, 0);
}

/** Paint a crisp neutral transparency checkerboard backdrop (zero raw hex literals). */
export function drawCheckerBackdrop(ctx, width, height, cellPx = 12) {
  const step = Math.max(4, Math.round(cellPx));
  for (let y = 0; y < height; y += step) {
    for (let x = 0; x < width; x += step) {
      const even = (((x / step) | 0) + ((y / step) | 0)) % 2 === 0;
      ctx.fillStyle = even ? "rgb(240 237 230)" : "rgb(218 214 206)";
      ctx.fillRect(x, y, Math.min(step, width - x), Math.min(step, height - y));
    }
  }
}

/**
 * Render the interactive Split-Wipe (Left: 4× Bicubic, Right: 4× APISR or Detail-Gain |Δ|)
 * with optional interactive magnifying Pixel Loupe (Left half Bicubic, Right half APISR).
 */
export function renderSplitWipeStage(
  canvas,
  {
    leftRgba,
    rightRgba,
    width,
    height,
    splitPct = 50,
    leftLabel = "4× Bicubic",
    rightLabel = "4× APISR GRL-GAN",
    loupeEnabled = true,
    loupeX = 0.5,
    loupeY = 0.5,
    loupeMag = 4,
    tilePlan = null,
    showTileGrid = false,
  },
) {
  if (!leftRgba || !rightRgba || !width || !height) return;
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  const leftOff = document.createElement("canvas");
  leftOff.width = width;
  leftOff.height = height;
  leftOff.getContext("2d").putImageData(new ImageData(new Uint8ClampedArray(leftRgba), width, height), 0, 0);

  const rightOff = document.createElement("canvas");
  rightOff.width = width;
  rightOff.height = height;
  rightOff.getContext("2d").putImageData(new ImageData(new Uint8ClampedArray(rightRgba), width, height), 0, 0);

  const splitX = Math.round((clamp(splitPct, 0, 100, 50) / 100) * width);

  // Paint right image full-frame, then clip left portion
  ctx.clearRect(0, 0, width, height);
  ctx.drawImage(rightOff, 0, 0);
  ctx.save();
  ctx.beginPath();
  ctx.rect(0, 0, splitX, height);
  ctx.clip();
  ctx.drawImage(leftOff, 0, 0);
  ctx.restore();

  // Optional overlapping tile grid boundaries
  if (showTileGrid && tilePlan && (tilePlan.cols > 1 || tilePlan.rows > 1)) {
    ctx.save();
    ctx.strokeStyle = "rgb(242 196 100 / 0.85)";
    ctx.lineWidth = 1.5;
    const stepPx = tilePlan.tileSize * SCALE_FACTOR;
    for (let x = stepPx; x < width; x += stepPx) {
      ctx.beginPath();
      ctx.moveTo(x + 0.5, 0);
      ctx.lineTo(x + 0.5, height);
      ctx.stroke();
    }
    for (let y = stepPx; y < height; y += stepPx) {
      ctx.beginPath();
      ctx.moveTo(0, y + 0.5);
      ctx.lineTo(width, y + 0.5);
      ctx.stroke();
    }
    ctx.restore();
  }

  // Split divider line & handle
  ctx.save();
  ctx.strokeStyle = "rgb(255 255 255 / 0.95)";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(splitX + 0.5, 0);
  ctx.lineTo(splitX + 0.5, height);
  ctx.stroke();

  ctx.strokeStyle = "rgb(25 24 22 / 0.45)";
  ctx.lineWidth = 1;
  ctx.strokeRect(splitX - 1.5, 0, 3, height);

  // Corner labels
  ctx.font = "600 12px ui-monospace, Menlo, monospace";
  ctx.textBaseline = "top";
  const pad = 8;
  const drawBadge = (text, x, alignRight = false) => {
    const m = ctx.measureText(text);
    const bw = Math.ceil(m.width) + 12;
    const bh = 22;
    const bx = alignRight ? Math.max(pad, x - bw) : x;
    ctx.fillStyle = "rgb(25 24 22 / 0.78)";
    ctx.fillRect(bx, pad, bw, bh);
    ctx.fillStyle = "rgb(249 248 244)";
    ctx.fillText(text, bx + 6, pad + 5);
  };
  if (splitX > 76) drawBadge(leftLabel, pad, false);
  if (width - splitX > 92) drawBadge(rightLabel, width - pad, true);
  ctx.restore();

  // Interactive split magnifying pixel loupe (left half Bicubic, right half APISR)
  if (loupeEnabled) {
    const geom = computeLoupeGeometry({
      normX: loupeX,
      normY: loupeY,
      imgW: width,
      imgH: height,
      stageW: width,
      stageH: height,
      magnification: loupeMag,
      loupeDiameter: Math.min(152, Math.round(Math.min(width, height) * 0.42)),
    });

    const lx = geom.cx - geom.radius;
    const ly = geom.cy - geom.radius;
    const dia = geom.diameter;

    ctx.save();
    // Subtle drop shadow around loupe ring
    ctx.beginPath();
    ctx.arc(geom.cx, geom.cy, geom.radius + 3, 0, Math.PI * 2);
    ctx.fillStyle = "rgb(25 24 22 / 0.35)";
    ctx.fill();

    // Clip to loupe circle — right half APISR, left half Bicubic (nearest-neighbor pixel crispness!)
    ctx.beginPath();
    ctx.arc(geom.cx, geom.cy, geom.radius, 0, Math.PI * 2);
    ctx.clip();
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(rightOff, geom.sx, geom.sy, geom.sw, geom.sh, lx, ly, dia, dia);

    ctx.save();
    ctx.beginPath();
    ctx.rect(lx, ly, geom.radius, dia);
    ctx.clip();
    ctx.drawImage(leftOff, geom.sx, geom.sy, geom.sw, geom.sh, lx, ly, dia, dia);
    ctx.restore();

    // Loupe vertical split crosshair
    ctx.strokeStyle = "rgb(255 255 255 / 0.9)";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(geom.cx, ly);
    ctx.lineTo(geom.cx, ly + dia);
    ctx.stroke();

    // Loupe footer magnification chip positioned inside wider chord of the circle (zero clipping)
    const tag = `${geom.magnification}× BIC|APISR`;
    ctx.font = "600 10px ui-monospace, Menlo, monospace";
    const tw = Math.ceil(ctx.measureText(tag).width) + 10;
    const chipY = ly + dia - 28;
    ctx.fillStyle = "rgb(25 24 22 / 0.84)";
    ctx.fillRect(geom.cx - tw / 2, chipY, tw, 16);
    ctx.fillStyle = "rgb(249 248 244)";
    ctx.textBaseline = "middle";
    ctx.fillText(tag, geom.cx - tw / 2 + 5, chipY + 8);
    ctx.restore();

    // Crisp indigo loupe bezel
    ctx.save();
    ctx.beginPath();
    ctx.arc(geom.cx, geom.cy, geom.radius, 0, Math.PI * 2);
    ctx.strokeStyle = "rgb(63 53 232)";
    ctx.lineWidth = 2.5;
    ctx.stroke();
    ctx.restore();
  }
}

/** Render a dual-series 32-bin luminance histogram comparing Bicubic vs 4× APISR. */
export function renderHistogramCanvas(canvas, histBicubic, histNeural) {
  const ctx = canvas.getContext("2d");
  if (!ctx || !histBicubic || !histNeural) return;
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);

  const style = getComputedStyle(document.documentElement);
  const bg = style.getPropertyValue("--bg-secondary").trim() || "rgb(242 239 232)";
  const accent = style.getPropertyValue("--accent").trim() || "rgb(63 53 232)";
  const muted = style.getPropertyValue("--muted").trim() || "rgb(87 83 78)";
  const border = style.getPropertyValue("--border").trim() || "rgb(226 221 211)";

  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, w, h);

  let maxVal = 0.02;
  for (let i = 0; i < histBicubic.length; i++) {
    if (histBicubic[i] > maxVal) maxVal = histBicubic[i];
    if (histNeural[i] > maxVal) maxVal = histNeural[i];
  }

  const bins = histNeural.length;
  const padX = 12;
  const padY = 12;
  const plotW = w - padX * 2;
  const plotH = h - padY * 2;
  const barW = plotW / bins;

  ctx.strokeStyle = border;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(padX, h - padY + 0.5);
  ctx.lineTo(w - padX, h - padY + 0.5);
  ctx.stroke();

  // Bicubic bars (muted translucent)
  ctx.fillStyle = muted;
  ctx.globalAlpha = 0.35;
  for (let i = 0; i < bins; i++) {
    const bh = (histBicubic[i] / maxVal) * plotH;
    ctx.fillRect(padX + i * barW + 1, h - padY - bh, Math.max(2, barW - 2), bh);
  }

  // APISR polyline (accent)
  ctx.globalAlpha = 1;
  ctx.strokeStyle = accent;
  ctx.lineWidth = 2;
  ctx.beginPath();
  for (let i = 0; i < bins; i++) {
    const x = padX + (i + 0.5) * barW;
    const y = h - padY - (histNeural[i] / maxVal) * plotH;
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.stroke();
}

/** Prepare a 320×320 RGBA frame for Stage 1 U-2-Netp saliency segmentation. */
export function prepareU2NetInputFromRgba(rgba, width, height) {
  const src = document.createElement("canvas");
  src.width = width;
  src.height = height;
  src.getContext("2d").putImageData(new ImageData(new Uint8ClampedArray(rgba), width, height), 0, 0);

  const dst = document.createElement("canvas");
  dst.width = U2NETP_INPUT_SIZE;
  dst.height = U2NETP_INPUT_SIZE;
  const dctx = dst.getContext("2d", { willReadFrequently: true });
  dctx.imageSmoothingEnabled = true;
  dctx.imageSmoothingQuality = "high";
  dctx.drawImage(src, 0, 0, width, height, 0, 0, U2NETP_INPUT_SIZE, U2NETP_INPUT_SIZE);
  return new Uint8ClampedArray(dctx.getImageData(0, 0, U2NETP_INPUT_SIZE, U2NETP_INPUT_SIZE).data);
}

/** Paint a 4× cutout RGBA buffer over a selected backdrop (checker / paper / dark / bokeh). */
export function renderCutoutPreviewCanvas(canvas, cutoutRgba, outW, outH, { bgMode = "checker", bgRgba = null } = {}) {
  if (canvas.width !== outW || canvas.height !== outH) {
    canvas.width = outW;
    canvas.height = outH;
  }
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  if (bgMode === "paper") {
    ctx.fillStyle = "rgb(249 248 244)";
    ctx.fillRect(0, 0, outW, outH);
  } else if (bgMode === "dark") {
    ctx.fillStyle = "rgb(24 23 21)";
    ctx.fillRect(0, 0, outW, outH);
  } else if (bgMode === "bokeh" && bgRgba) {
    const bgCanvas = document.createElement("canvas");
    bgCanvas.width = outW;
    bgCanvas.height = outH;
    bgCanvas.getContext("2d").putImageData(new ImageData(new Uint8ClampedArray(bgRgba), outW, outH), 0, 0);
    ctx.save();
    ctx.filter = "blur(10px) brightness(0.76)";
    ctx.drawImage(bgCanvas, -12, -12, outW + 24, outH + 24);
    ctx.restore();
  } else {
    drawCheckerBackdrop(ctx, outW, outH, 14);
  }

  const fgCanvas = document.createElement("canvas");
  fgCanvas.width = outW;
  fgCanvas.height = outH;
  fgCanvas.getContext("2d").putImageData(new ImageData(new Uint8ClampedArray(cutoutRgba), outW, outH), 0, 0);
  ctx.drawImage(fgCanvas, 0, 0);
}

// ── Drag-Drop, Paste & Tracked File Exports ─────────────────────────────────

export function wireImageDropAndPaste({ dropZone, fileInput, multiple = false, onFiles }) {
  if (fileInput) {
    fileInput.addEventListener("change", () => {
      const files = Array.from(fileInput.files || []);
      fileInput.value = "";
      if (files.length) onFiles(multiple ? files : [files[0]]);
    });
  }
  if (dropZone) {
    const setOver = (flag) => dropZone.classList.toggle("is-dragover", flag);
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
      const files = Array.from(e.dataTransfer?.files || []);
      if (files.length) onFiles(multiple ? files : [files[0]]);
    });
  }
  const onPaste = (e) => {
    const items = Array.from(e.clipboardData?.items || []);
    const files = [];
    for (const item of items) {
      if (item.kind === "file") {
        const f = item.getAsFile();
        if (f) files.push(f);
      }
    }
    if (files.length) onFiles(multiple ? files : [files[0]]);
  };
  window.addEventListener("paste", onPaste);
  return () => window.removeEventListener("paste", onPaste);
}

const activeBlobUrls = new Set();

export function revokePendingDownloads() {
  for (const url of activeBlobUrls) {
    try {
      URL.revokeObjectURL(url);
    } catch {
      // Ignore already-revoked URLs.
    }
  }
  activeBlobUrls.clear();
}

export function triggerBlobDownload(blob, filename) {
  const url = URL.createObjectURL(blob);
  activeBlobUrls.add(url);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.style.display = "none";
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => {
    activeBlobUrls.delete(url);
    try {
      URL.revokeObjectURL(url);
    } catch {
      // Ignore.
    }
  }, 60_000);
  return blob.size;
}

export function exportTextFile(content, filename, mimeType = "text/plain;charset=utf-8") {
  const blob = new Blob([content], { type: mimeType });
  return triggerBlobDownload(blob, filename);
}

export async function exportRgbaAsPng(rgba, width, height, filename) {
  const c = document.createElement("canvas");
  c.width = width;
  c.height = height;
  c.getContext("2d").putImageData(new ImageData(new Uint8ClampedArray(rgba), width, height), 0, 0);
  const blob = await new Promise((resolve, reject) => {
    c.toBlob((b) => (b ? resolve(b) : reject(new Error("PNG encoding failed"))), "image/png");
  });
  return triggerBlobDownload(blob, filename);
}
