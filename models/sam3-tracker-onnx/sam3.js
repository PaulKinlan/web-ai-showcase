// Front-end lifecycle-safe Web Worker clients (SAM 3 Tracker + reused RT-DETRv2 Stage 1),
// Canvas stage/burst/occlusion rendering, pointer & keyboard coordinate helpers, drag/drop/paste
// wiring, PNG/ZIP/JSON downloads, and DOM-only telemetry rendering.
//
// Zero HTML string sinks, zero raw hex paint colors, strict FIFO queues, err.isDisposed = true.

import {
  BURST_STAGE_HEIGHT,
  BURST_STAGE_WIDTH,
  clamp,
  compositeEffectFrame,
  computeBoundedDimensions,
  computeBurstFrameRect,
  MAX_STAGE_EDGE,
  RTDETR_SIZE_MB,
  validateImageDimensions,
  WASM_SIZE_MB,
  WEBGPU_DTYPE,
  WEBGPU_SIZE_MB,
} from "./sam3-core.mjs";

const SAM3_WORKER_URL = new URL("./worker.js", import.meta.url);
const RTDETR_WORKER_URL = new URL("../rtdetr-v2-r18vd/worker.js", import.meta.url);

// Multi-instance RGB palette (no hex literals — WCAG-distinct saturated tints for canvas overlays)
export const INSTANCE_PALETTE_RGB = Object.freeze([
  Object.freeze([63, 53, 232]),   // editorial indigo
  Object.freeze([21, 108, 50]),   // forest emerald
  Object.freeze([180, 35, 24]),   // crimson
  Object.freeze([138, 90, 0]),    // amber ochre
  Object.freeze([14, 116, 144]),  // deep teal
  Object.freeze([126, 34, 206]),  // royal violet
  Object.freeze([194, 65, 12]),   // burnt orange
  Object.freeze([3, 105, 161]),   // cobalt blue
]);

function makeDisposeError(reason) {
  const err = new Error(reason);
  err.isDisposed = true;
  return err;
}

// ── Shared FIFO Worker Client Base ───────────────────────────────────────────

class FifoWorkerClient {
  constructor({ workerFactory = null, url, name, supportsDisposeMsg = true }) {
    this._workerFactory = workerFactory;
    this._url = url;
    this._name = name;
    this._supportsDisposeMsg = supportsDisposeMsg;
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
      if (sendDispose && this._supportsDisposeMsg) {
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

  load(onProgress, extra = {}) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker && !extra.forceReload) {
      return Promise.resolve(this._info());
    }
    const worker = this._ensureWorker();
    if (this._loadWaiters.length > 0 && !extra.forceReload) {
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

  _enqueue(payload, transfer = []) {
    return new Promise((resolve, reject) => {
      this._queue.push({ id: payload.id, payload, transfer, resolve, reject });
      this._pumpQueue();
    });
  }

  dispose(reason = `${this._name} disposed`) {
    this._teardownWorker(makeDisposeError(reason), { sendDispose: true });
  }
}

// ── Sam3TrackerEngine (./worker.js) ──────────────────────────────────────────

export class Sam3TrackerEngine extends FifoWorkerClient {
  constructor({ workerFactory = null } = {}) {
    super({ workerFactory, url: SAM3_WORKER_URL, name: "SAM 3 Tracker", supportsDisposeMsg: true });
    this.device = "webgpu";
    this.dtype = WEBGPU_DTYPE;
    this.dtypeLabel = "q4f16 (WEBGPU)";
    this.preferredDevice = "auto";
    this.sizeMB = WEBGPU_SIZE_MB;
    this.hasWebGPU = false;
    this.shaderF16 = false;
    this.sessions = {};
    this.loadMs = 0;
  }

  _info() {
    return {
      device: this.device,
      dtype: this.dtype,
      dtypeLabel: this.dtypeLabel,
      preferredDevice: this.preferredDevice,
      sizeMB: this.sizeMB,
      hasWebGPU: this.hasWebGPU,
      shaderF16: this.shaderF16,
      sessions: this.sessions,
      loadMs: this.loadMs,
    };
  }

  load(onProgress, { preferredDevice = "auto", forceReload = false } = {}) {
    const requested = preferredDevice === "webgpu" || preferredDevice === "wasm"
      ? preferredDevice
      : "auto";
    const needsReload = forceReload || (this.ready && requested !== this.preferredDevice);
    if (needsReload) {
      this.ready = false;
    }
    return super.load(onProgress, { preferredDevice: requested, forceReload: needsReload });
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
        this.dtype = msg.dtype || (this.device === "webgpu" ? "q4f16" : "q4");
        this.dtypeLabel = msg.dtypeLabel || `${this.dtype} (${this.device.toUpperCase()})`;
        this.preferredDevice = msg.preferredDevice || "auto";
        this.sizeMB = msg.sizeMB ?? (this.dtype === "q4f16" ? WEBGPU_SIZE_MB : WASM_SIZE_MB);
        this.hasWebGPU = Boolean(msg.hasWebGPU);
        this.shaderF16 = Boolean(msg.shaderF16);
        this.sessions = msg.sessions || {};
        this.loadMs = Number(msg.loadMs) || 0;
        this._resolveReady(this._info());
        break;
      case "encoded":
        if (msg.id == null) return;
        this._settle(msg.id, (job) => {
          job.resolve({
            frameKey: msg.frameKey,
            cached: Boolean(msg.cached),
            width: Number(msg.width) || 0,
            height: Number(msg.height) || 0,
            embeddingLevels: Number(msg.embeddingLevels) || 3,
            embeddingShapes: msg.embeddingShapes || {},
            reshapedInputSizes: msg.reshapedInputSizes || [1008, 1008],
            ms: Number(msg.ms) || 0,
            device: msg.device || this.device,
            dtype: msg.dtype || this.dtype,
          });
        });
        break;
      case "segmented":
        if (msg.id == null) return;
        this._settle(msg.id, (job) => {
          job.resolve({
            frameKey: msg.frameKey,
            width: Number(msg.width) || 0,
            height: Number(msg.height) || 0,
            masks: Array.isArray(msg.masks) ? msg.masks : [],
            areas: Array.isArray(msg.areas) ? msg.areas : [],
            scores: Array.isArray(msg.scores) ? msg.scores : [],
            objScore: msg.objScore ?? null,
            bestIndex: Number(msg.bestIndex) || 0,
            numMasks: Number(msg.numMasks) || 0,
            predMaskDims: Array.isArray(msg.predMaskDims) ? msg.predMaskDims : [1, 1, 3, 288, 288],
            embeddingShapes: msg.embeddingShapes || {},
            nanCount: Number(msg.nanCount) || 0,
            ms: Number(msg.ms) || 0,
            device: msg.device || this.device,
            dtype: msg.dtype || this.dtype,
          });
        });
        break;
      case "frames-cleared":
        if (msg.id != null) {
          this._settle(msg.id, (job) => job.resolve({ cleared: true }));
        }
        break;
      case "error":
        this._handleError(msg);
        break;
    }
  }

  encodeFrame({ frameKey, rgba, width, height }) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("SAM 3 Tracker is not initialised yet."));
    }
    const check = validateImageDimensions(width, height);
    if (!check.ok) return Promise.reject(new Error(check.error));
    if (!rgba || rgba.length !== check.width * check.height * 4) {
      return Promise.reject(new Error("Invalid RGBA pixel buffer for SAM 3 Tracker."));
    }
    const id = ++this._id;
    const copy = new Uint8ClampedArray(rgba);
    return this._enqueue(
      {
        type: "encode",
        id,
        frameKey: String(frameKey || `frame-${id}`),
        rgba: copy.buffer,
        width: check.width,
        height: check.height,
      },
      [copy.buffer],
    );
  }

  segmentFrame({ frameKey, points = [], box = null }) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("SAM 3 Tracker is not initialised yet."));
    }
    const hasPts = Array.isArray(points) && points.length > 0;
    const hasBox = Array.isArray(box) && box.length === 4;
    if (!hasPts && !hasBox) {
      return Promise.reject(new Error("Provide at least one foreground/background point or box."));
    }
    const id = ++this._id;
    return this._enqueue({
      type: "segment",
      id,
      frameKey: String(frameKey || ""),
      points: hasPts ? points.map((p) => ({ x: p.x, y: p.y, label: p.label ?? 1 })) : [],
      box: hasBox ? [...box] : null,
    });
  }

  clearFrames() {
    if (!this.worker || !this.ready) return Promise.resolve({ cleared: true });
    const id = ++this._id;
    return this._enqueue({ type: "clear-frames", id });
  }
}

// ── RtDetrV2StageClient (reuses ../rtdetr-v2-r18vd/worker.js) ────────────────

export class RtDetrV2StageClient extends FifoWorkerClient {
  constructor({ workerFactory = null } = {}) {
    super({
      workerFactory,
      url: RTDETR_WORKER_URL,
      name: "RT-DETRv2",
      supportsDisposeMsg: false,
    });
    this.device = "wasm";
    this.dtype = "q8";
    this.sizeMB = RTDETR_SIZE_MB;
  }

  _info() {
    return {
      device: this.device,
      dtype: this.dtype,
      sizeMB: this.sizeMB,
    };
  }

  _onMessage(msg) {
    if (!msg) return;
    switch (msg.type) {
      case "progress":
        this.onProgress?.(msg.p);
        break;
      case "ready":
        this.device = msg.device || "wasm";
        this._resolveReady(this._info());
        break;
      case "result":
        if (msg.id == null) return;
        this._settle(msg.id, (job) => {
          job.resolve({
            detections: Array.isArray(msg.detections) ? msg.detections : [],
            ms: Number(msg.ms) || 0,
            device: msg.device || this.device,
          });
        });
        break;
      case "error":
        this._handleError(msg);
        break;
    }
  }

  detect(imageUrlOrDataUrl) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("RT-DETRv2 object detector is not initialised yet."));
    }
    const img = String(imageUrlOrDataUrl || "").trim();
    if (!img) {
      return Promise.reject(new Error("Provide an image URL or data URL for RT-DETRv2 detection."));
    }
    const id = ++this._id;
    return this._enqueue({ type: "run", id, image: img });
  }
}

// ── Hardware Capability Probe ────────────────────────────────────────────────

export async function probeWebGpuCapability() {
  if (typeof navigator === "undefined" || !("gpu" in navigator) || !navigator.gpu) {
    return {
      available: false,
      shaderF16: false,
      description: "No WebGPU adapter detected — automatic CPU WASM q4 (378.8 MB) fallback ready.",
      recommendedDevice: "wasm",
      recommendedDtype: "q4",
      recommendedSizeMB: WASM_SIZE_MB,
    };
  }
  try {
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) {
      return {
        available: false,
        shaderF16: false,
        description: "navigator.gpu returned no adapter — automatic CPU WASM q4 (378.8 MB) fallback ready.",
        recommendedDevice: "wasm",
        recommendedDtype: "q4",
        recommendedSizeMB: WASM_SIZE_MB,
      };
    }
    const shaderF16 = Boolean(adapter.features && adapter.features.has("shader-f16"));
    const info = adapter.info || {};
    const vendor = [info.vendor, info.architecture].filter(Boolean).join(" ").trim();
    const label = vendor ? `WebGPU (${vendor})` : "WebGPU adapter";
    return {
      available: true,
      shaderF16,
      description: shaderF16
        ? `${label} with shader-f16 — fast q4f16 (${WEBGPU_SIZE_MB} MB) active by default.`
        : `${label} without shader-f16 — WebGPU q4 (${WASM_SIZE_MB} MB) active by default.`,
      recommendedDevice: "webgpu",
      recommendedDtype: shaderF16 ? "q4f16" : "q4",
      recommendedSizeMB: shaderF16 ? WEBGPU_SIZE_MB : WASM_SIZE_MB,
    };
  } catch (err) {
    return {
      available: false,
      shaderF16: false,
      description: `WebGPU probe fell back to CPU WASM q4 (${WASM_SIZE_MB} MB): ${err?.message || err}`,
      recommendedDevice: "wasm",
      recommendedDtype: "q4",
      recommendedSizeMB: WASM_SIZE_MB,
    };
  }
}

// ── Asset Loading & Canvas Synthesis Helpers ─────────────────────────────────

export function resolveRootAssetUrl(rootPrefix, relPath) {
  const prefix = rootPrefix.endsWith("/") ? rootPrefix : `${rootPrefix}/`;
  return `${prefix}${relPath}`;
}

export function loadImageElement(src, fallbackSrc = null) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.decoding = "async";
    img.crossOrigin = "anonymous";
    let triedFallback = false;
    img.onload = () => {
      if (!img.naturalWidth || !img.naturalHeight) {
        reject(new Error("Decoded image has 0x0 dimensions."));
        return;
      }
      resolve(img);
    };
    img.onerror = () => {
      if (!triedFallback && fallbackSrc) {
        triedFallback = true;
        img.src = fallbackSrc;
        return;
      }
      reject(new Error(`Could not load image asset "${src}".`));
    };
    img.src = src;
  });
}

export function extractBoundedRgba(source, maxEdge = MAX_STAGE_EDGE) {
  const srcW = source.naturalWidth || source.videoWidth || source.width || 0;
  const srcH = source.naturalHeight || source.videoHeight || source.height || 0;
  const dims = computeBoundedDimensions(srcW, srcH, maxEdge);
  if (dims.width <= 0 || dims.height <= 0) {
    throw new Error("Source image has invalid dimensions.");
  }
  const canvas = document.createElement("canvas");
  canvas.width = dims.width;
  canvas.height = dims.height;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(source, 0, 0, dims.width, dims.height);
  const imgData = ctx.getImageData(0, 0, dims.width, dims.height);
  return {
    canvas,
    rgba: new Uint8ClampedArray(imgData.data),
    width: dims.width,
    height: dims.height,
  };
}

export function generateBurstFramesFromImage(
  img,
  motionProfile,
  frameCount = 6,
  outW = BURST_STAGE_WIDTH,
  outH = BURST_STAGE_HEIGHT,
) {
  const srcW = img.naturalWidth || img.width;
  const srcH = img.naturalHeight || img.height;
  const frames = [];
  for (let i = 0; i < frameCount; i++) {
    const rect = computeBurstFrameRect(i, frameCount, motionProfile, srcW, srcH, outW, outH);
    const canvas = document.createElement("canvas");
    canvas.width = outW;
    canvas.height = outH;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    ctx.drawImage(img, rect.sx, rect.sy, rect.sw, rect.sh, 0, 0, outW, outH);
    const rgba = new Uint8ClampedArray(ctx.getImageData(0, 0, outW, outH).data);
    frames.push({
      index: i,
      label: `Frame ${i + 1}`,
      width: outW,
      height: outH,
      rgba,
      cropRect: rect,
    });
  }
  return frames;
}

export function buildOccludedFrameRgba(srcRgba, width, height, barCenterNorm = 0.5, barWidthFrac = 0.18) {
  const out = new Uint8ClampedArray(srcRgba);
  const barW = Math.max(12, Math.round(width * clamp(barWidthFrac, 0.05, 0.45)));
  const xStart = clamp(Math.round(width * barCenterNorm - barW / 2), 0, width - barW);
  const xEnd = xStart + barW;
  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = xStart; x < xEnd; x++) {
      const j = (row + x) * 4;
      const stripe = ((x + y) & 15) < 8 ? 36 : 52;
      out[j] = stripe;
      out[j + 1] = stripe + 4;
      out[j + 2] = stripe + 12;
      out[j + 3] = 255;
    }
  }
  return { rgba: out, xStart, xEnd, barWidthPx: barW };
}

// ── Theme-Safe Canvas Drawing (Zero Raw Hex Literals) ────────────────────────

function readThemeStrokeColors() {
  const cs = typeof getComputedStyle === "function" && typeof document !== "undefined"
    ? getComputedStyle(document.documentElement)
    : null;
  return {
    accent: cs?.getPropertyValue("--accent")?.trim() || "rgb(63, 53, 232)",
    good: cs?.getPropertyValue("--good")?.trim() || "rgb(21, 108, 50)",
    bad: cs?.getPropertyValue("--bad")?.trim() || "rgb(180, 35, 24)",
    warn: cs?.getPropertyValue("--warn")?.trim() || "rgb(138, 90, 0)",
    inkLight: "rgb(255, 255, 255)",
    inkDark: "rgb(25, 24, 22)",
  };
}

export function drawStageComposite(canvas, srcRgba, width, height, {
  maskU8 = null,
  effect = "mask-overlay",
  invertMask = false,
  blurRadius = 14,
  featherPx = 1,
  points = [],
  box = null,
  crosshair = null,
  showContour = true,
  tintRgb = [63, 53, 232],
} = {}) {
  if (!canvas || !srcRgba || width <= 0 || height <= 0) return null;
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
  const ctx = canvas.getContext("2d");
  const { displayRgba, exportRgba } = maskU8
    ? compositeEffectFrame(srcRgba, maskU8, width, height, {
      effect,
      invertMask,
      blurRadius,
      featherPx,
      showContour,
      tintRgb,
    })
    : { displayRgba: srcRgba, exportRgba: srcRgba };

  ctx.putImageData(new ImageData(displayRgba, width, height), 0, 0);

  const colors = readThemeStrokeColors();

  // Draw bounding box prompt (crisp solid dual-stroke outline)
  if (Array.isArray(box) && box.length === 4) {
    const bx1 = box[0] * width;
    const by1 = box[1] * height;
    const bw = (box[2] - box[0]) * width;
    const bh = (box[3] - box[1]) * height;
    ctx.save();
    ctx.lineWidth = 4;
    ctx.strokeStyle = colors.inkLight;
    ctx.strokeRect(bx1, by1, bw, bh);
    ctx.lineWidth = 2;
    ctx.strokeStyle = colors.accent;
    ctx.strokeRect(bx1, by1, bw, bh);
    ctx.restore();
  }

  // Draw foreground (+1) and background (0) point prompts
  if (Array.isArray(points) && points.length > 0) {
    for (const pt of points) {
      const px = pt.x * width;
      const py = pt.y * height;
      const isFg = (pt.label ?? 1) === 1;
      ctx.save();
      ctx.beginPath();
      ctx.arc(px, py, 8, 0, Math.PI * 2);
      ctx.fillStyle = isFg ? colors.good : colors.bad;
      ctx.fill();
      ctx.lineWidth = 2.5;
      ctx.strokeStyle = colors.inkLight;
      ctx.stroke();

      // Inner + or - glyph
      ctx.strokeStyle = colors.inkLight;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(px - 3.5, py);
      ctx.lineTo(px + 3.5, py);
      if (isFg) {
        ctx.moveTo(px, py - 3.5);
        ctx.lineTo(px, py + 3.5);
      }
      ctx.stroke();
      ctx.restore();
    }
  }

  // Optional keyboard crosshair cursor
  if (crosshair && Number.isFinite(crosshair.x) && Number.isFinite(crosshair.y)) {
    const cx = crosshair.x * width;
    const cy = crosshair.y * height;
    ctx.save();
    ctx.strokeStyle = colors.inkLight;
    ctx.lineWidth = 3.5;
    ctx.beginPath();
    ctx.moveTo(cx - 11, cy);
    ctx.lineTo(cx + 11, cy);
    ctx.moveTo(cx, cy - 11);
    ctx.lineTo(cx, cy + 11);
    ctx.stroke();

    ctx.strokeStyle = colors.accent;
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    ctx.moveTo(cx - 11, cy);
    ctx.lineTo(cx + 11, cy);
    ctx.moveTo(cx, cy - 11);
    ctx.lineTo(cx, cy + 11);
    ctx.stroke();
    ctx.restore();
  }

  return exportRgba;
}

export function drawMultiInstanceComposite(canvas, srcRgba, width, height, instances, {
  selectedIndex = -1,
  showBoxes = true,
  showMasks = true,
  showLabels = true,
} = {}) {
  if (!canvas || !srcRgba || width <= 0 || height <= 0) return;
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
  const ctx = canvas.getContext("2d");
  const out = new Uint8ClampedArray(srcRgba);
  const pixelCount = width * height;

  if (showMasks && Array.isArray(instances)) {
    for (let k = 0; k < instances.length; k++) {
      if (selectedIndex >= 0 && selectedIndex !== k) continue;
      const inst = instances[k];
      if (!inst?.mask || inst.mask.length !== pixelCount) continue;
      const [tr, tg, tb] = INSTANCE_PALETTE_RGB[k % INSTANCE_PALETTE_RGB.length];
      const alpha = selectedIndex === k ? 0.52 : 0.40;
      const mask = inst.mask;
      for (let y = 0; y < height; y++) {
        const row = y * width;
        for (let x = 0; x < width; x++) {
          const i = row + x;
          if (mask[i] < 128) continue;
          const j = i * 4;
          const edge =
            x === 0 || x === width - 1 || y === 0 || y === height - 1 ||
            mask[i - 1] < 128 || mask[i + 1] < 128 || mask[i - width] < 128 || mask[i + width] < 128;
          if (edge) {
            out[j] = tr;
            out[j + 1] = tg;
            out[j + 2] = tb;
          } else {
            out[j] = Math.round(out[j] * (1 - alpha) + tr * alpha);
            out[j + 1] = Math.round(out[j + 1] * (1 - alpha) + tg * alpha);
            out[j + 2] = Math.round(out[j + 2] * (1 - alpha) + tb * alpha);
          }
          out[j + 3] = 255;
        }
      }
    }
  }

  ctx.putImageData(new ImageData(out, width, height), 0, 0);

  if (Array.isArray(instances) && (showBoxes || showLabels)) {
    ctx.save();
    ctx.font = "600 13px system-ui, -apple-system, sans-serif";
    ctx.textBaseline = "top";
    for (let k = 0; k < instances.length; k++) {
      if (selectedIndex >= 0 && selectedIndex !== k) continue;
      const inst = instances[k];
      const [tr, tg, tb] = INSTANCE_PALETTE_RGB[k % INSTANCE_PALETTE_RGB.length];
      const box = inst.normBox;
      if (!box) continue;
      const x1 = box[0] * width;
      const y1 = box[1] * height;
      const bw = (box[2] - box[0]) * width;
      const bh = (box[3] - box[1]) * height;
      if (showBoxes) {
        ctx.lineWidth = 3.5;
        ctx.strokeStyle = "rgb(255, 255, 255)";
        ctx.strokeRect(x1, y1, bw, bh);
        ctx.lineWidth = 2;
        ctx.strokeStyle = `rgb(${tr}, ${tg}, ${tb})`;
        ctx.strokeRect(x1, y1, bw, bh);
      }
      if (showLabels) {
        const tag = `#${k + 1} ${inst.label} ${(inst.score * 100).toFixed(0)}%` +
          (Number.isFinite(inst.samIou) ? ` · IoU ${inst.samIou.toFixed(2)}` : "");
        const tw = Math.ceil(ctx.measureText(tag).width) + 10;
        const ty = y1 >= 22 ? y1 - 21 : y1 + 3;
        const tx = clamp(x1, 2, Math.max(2, width - tw - 2));
        ctx.fillStyle = `rgb(${tr}, ${tg}, ${tb})`;
        ctx.fillRect(tx, ty, tw, 20);
        ctx.fillStyle = "rgb(255, 255, 255)";
        ctx.fillText(tag, tx + 5, ty + 3);
      }
    }
    ctx.restore();
  }
}

export function eventToNorm(canvas, event) {
  const rect = canvas.getBoundingClientRect();
  if (!rect.width || !rect.height) return { x: 0.5, y: 0.5 };
  return {
    x: Number(clamp((event.clientX - rect.left) / rect.width, 0.005, 0.995).toFixed(4)),
    y: Number(clamp((event.clientY - rect.top) / rect.height, 0.005, 0.995).toFixed(4)),
  };
}

export function rgbaToCanvas(rgba, width, height) {
  const c = document.createElement("canvas");
  c.width = width;
  c.height = height;
  c.getContext("2d").putImageData(new ImageData(new Uint8ClampedArray(rgba), width, height), 0, 0);
  return c;
}

export function canvasToPngBytes(canvas) {
  return new Promise((resolve, reject) => {
    canvas.toBlob(async (blob) => {
      if (!blob) {
        reject(new Error("Canvas PNG encoding failed."));
        return;
      }
      try {
        resolve(new Uint8Array(await blob.arrayBuffer()));
      } catch (err) {
        reject(err);
      }
    }, "image/png");
  });
}

export function rgbaToDataUrl(rgba, width, height, mime = "image/jpeg", quality = 0.92) {
  const c = rgbaToCanvas(rgba, width, height);
  return c.toDataURL(mime, quality);
}

// ── File Upload, Drag/Drop, Paste, Downloads & Yield ─────────────────────────

export function loadUploadedImageFile(file) {
  return new Promise((resolve, reject) => {
    if (!file) {
      reject(new Error("No file selected."));
      return;
    }
    const name = file.name || "uploaded-image";
    const type = String(file.type || "").toLowerCase();
    const looksImage = type.startsWith("image/") || /\.(png|jpe?g|webp|avif|gif|bmp)$/i.test(name);
    if (!looksImage) {
      reject(new Error(`Unsupported file "${name}". Drop or choose a PNG, JPEG, or WebP image.`));
      return;
    }
    const objectUrl = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
      if (!img.naturalWidth || !img.naturalHeight) {
        URL.revokeObjectURL(objectUrl);
        reject(new Error(`File "${name}" decoded to 0x0 pixels.`));
        return;
      }
      resolve({ img, objectUrl, name });
    };
    img.onerror = () => {
      URL.revokeObjectURL(objectUrl);
      reject(new Error(`Could not decode "${name}" as a valid image.`));
    };
    img.src = objectUrl;
  });
}

export function wireDropZone({ dropZone, fileInput, onFiles, onReject, isLocked, multiple = false }) {
  if (fileInput) {
    fileInput.addEventListener("change", () => {
      const files = Array.from(fileInput.files || []);
      fileInput.value = "";
      if (!files.length) return;
      if (isLocked?.()) {
        onReject?.("Wait for the active pass to finish or cancel it before changing input.", { locked: true });
        return;
      }
      onFiles(multiple ? files : [files[0]]);
    });
  }
  if (!dropZone) return;
  for (const evName of ["dragenter", "dragover"]) {
    dropZone.addEventListener(evName, (e) => {
      e.preventDefault();
      dropZone.classList.add("is-dragover");
    });
  }
  for (const evName of ["dragleave", "dragend"]) {
    dropZone.addEventListener(evName, () => {
      dropZone.classList.remove("is-dragover");
    });
  }
  dropZone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropZone.classList.remove("is-dragover");
    const files = Array.from(e.dataTransfer?.files || []);
    if (!files.length) return;
    if (isLocked?.()) {
      onReject?.("Wait for the active pass to finish or cancel it before dropping files.", { locked: true });
      return;
    }
    onFiles(multiple ? files : [files[0]]);
  });
}

export function wirePasteImage({ onFiles, onReject, isLocked, multiple = false }) {
  window.addEventListener("paste", (e) => {
    const target = e.target;
    if (target && (target.tagName === "INPUT" || target.tagName === "TEXTAREA")) return;
    const items = Array.from(e.clipboardData?.items || []);
    const files = items
      .filter((it) => it.kind === "file")
      .map((it) => it.getAsFile())
      .filter(Boolean);
    if (!files.length) return;
    if (isLocked?.()) {
      onReject?.("Wait for the active pass to finish before pasting.", { locked: true });
      return;
    }
    onFiles(multiple ? files : [files[0]]);
  });
}

const pendingBlobUrls = new Set();

export function triggerBlobDownload(blob, filename) {
  const url = URL.createObjectURL(blob);
  pendingBlobUrls.add(url);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => {
    try {
      URL.revokeObjectURL(url);
    } catch { /* ignore */ }
    pendingBlobUrls.delete(url);
  }, 8000);
}

export function revokePendingDownloads() {
  for (const url of pendingBlobUrls) {
    try {
      URL.revokeObjectURL(url);
    } catch { /* ignore */ }
  }
  pendingBlobUrls.clear();
}

export async function yieldToMain() {
  if (typeof globalThis.scheduler?.yield === "function") {
    await globalThis.scheduler.yield();
    return;
  }
  await new Promise((resolve) => setTimeout(resolve, 0));
}

export function renderMetricBars(container, items) {
  if (!container) return;
  const frag = document.createDocumentFragment();
  for (const item of items || []) {
    const row = document.createElement("div");
    row.className = "sam3-bar-row";

    const lbl = document.createElement("span");
    lbl.className = "sam3-bar-label";
    lbl.textContent = item.label;
    lbl.title = item.label;

    const track = document.createElement("span");
    track.className = "sam3-bar-track";
    const fill = document.createElement("span");
    fill.className = item.tone ? `sam3-bar-fill tone-${item.tone}` : "sam3-bar-fill";
    const pct = clamp(Number(item.ratio) || 0, 0, 1) * 100;
    fill.style.inlineSize = `${pct.toFixed(1)}%`;
    track.append(fill);

    const val = document.createElement("span");
    val.className = "sam3-bar-val";
    val.textContent = item.displayValue;

    row.append(lbl, track, val);
    frag.append(row);
  }
  container.replaceChildren(frag);
}
