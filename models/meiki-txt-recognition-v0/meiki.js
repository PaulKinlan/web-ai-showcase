// Browser client utilities, worker engines, procedural Japanese/English Canvas 2D plate renderers,
// bounding-box visualizers, and tracked exports for rtr46/meiki.txt.recognition.v0 (18.59 MB fp32
// raw ONNX on onnxruntime-web 1.21.0 WASM) and paired Stage 2 OPUS-MT JA->EN (108.71 MB q8 WASM).
//
// Strict invariants:
//   - FIFO outbound serialization (<= 1 in-flight op per worker)
//   - Worker-identity guards + fatal error/messageerror teardown for clean Retry
//   - Immediate-reject dispose() with cancelledByEpoch semantics (zero spurious error flashes)
//   - Zero HTML string injection (DOM-only node creation), zero raw hex colors (reads public/styles.css tokens)
//   - Zero external unledgered images (procedural Canvas 2D typography plates + local upload/paste)
//   - Cooperative yieldToMain() (scheduler.yield with setTimeout(0) fallback)
//   - Pre-await canvas snapshot exports + tracked ObjectURL cleanup on pagehide

import {
  clamp,
  computeLineResizeLayout,
  DEFAULT_CONFIDENCE,
  DEFAULT_X_OVERLAP,
  DEVICE,
  DTYPE,
  INPUT_HEIGHT,
  INPUT_WIDTH,
  MODEL_SIZE_MB,
  OPUS_DTYPE,
  OPUS_SIZE_MB,
  validateImageDimensions,
} from "./meiki-core.mjs";

const MEIKI_WORKER_URL = new URL("./worker.js", import.meta.url);
const OPUS_JA_WORKER_URL = new URL("../opus-mt-ja-en/worker.js", import.meta.url);

export const JA_FONT_STACK =
  '"Hiragino Kaku Gothic ProN", "Hiragino Sans", "Noto Sans JP", "Noto Sans CJK JP", "Yu Gothic", "Meiryo", system-ui, sans-serif';

const pendingDownloadUrls = new Set();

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
      bg: "rgb(249 248 244)",
      bgRaised: "rgb(255 255 255)",
      bgSecondary: "rgb(242 239 232)",
      ink: "rgb(25 24 22)",
      muted: "rgb(87 83 78)",
      border: "rgb(226 221 211)",
      borderStrong: "rgb(133 126 116)",
      accent: "rgb(63 53 232)",
      accentInk: "rgb(255 255 255)",
      good: "rgb(21 108 50)",
      warn: "rgb(138 90 0)",
      bad: "rgb(180 35 24)",
    };
  }
  const s = getComputedStyle(document.documentElement);
  const pick = (name, fb) => (s.getPropertyValue(name) || "").trim() || fb;
  return {
    bg: pick("--bg", "rgb(249 248 244)"),
    bgRaised: pick("--bg-raised", "rgb(255 255 255)"),
    bgSecondary: pick("--bg-secondary", "rgb(242 239 232)"),
    ink: pick("--color", "rgb(25 24 22)"),
    muted: pick("--muted", "rgb(87 83 78)"),
    border: pick("--border", "rgb(226 221 211)"),
    borderStrong: pick("--border-strong", "rgb(133 126 116)"),
    accent: pick("--accent", "rgb(63 53 232)"),
    accentInk: pick("--accent-ink", "rgb(255 255 255)"),
    good: pick("--good", "rgb(21 108 50)"),
    warn: pick("--warn", "rgb(138 90 0)"),
    bad: pick("--bad", "rgb(180 35 24)"),
  };
}

// ── MeikiOcrEngine (lifecycle-safe FIFO Web Worker client) ────────────────────

export class MeikiOcrEngine {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = DEVICE;
    this.dtype = DTYPE;
    this.sizeMB = MODEL_SIZE_MB;
    this.inputNames = ["images", "orig_target_sizes"];
    this.outputNames = ["labels", "boxes", "scores"];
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
      ? this._workerFactory(MEIKI_WORKER_URL)
      : new Worker(MEIKI_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(
        new Error(e?.message || "meiki.txt.recognition.v0 worker crashed or failed to start"),
      );
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("meiki.txt.recognition.v0 worker sent an unreadable message"));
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
        } catch {
          // Worker already closed.
        }
      }
      try {
        w.terminate();
      } catch {
        // Worker already terminated.
      }
    }
    this._rejectAll(err);
  }

  _rejectAll(err) {
    const waiters = this._loadWaiters;
    this._loadWaiters = [];
    for (const w of waiters) w.reject(err);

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
    if (!msg || typeof msg !== "object") return;
    switch (msg.type) {
      case "progress":
        this.onProgress?.(msg.p);
        break;
      case "ready": {
        this.ready = true;
        this.device = msg.device || DEVICE;
        this.dtype = msg.dtype || DTYPE;
        this.sizeMB = msg.sizeMB ?? MODEL_SIZE_MB;
        this.inputNames = Array.isArray(msg.inputNames)
          ? msg.inputNames
          : ["images", "orig_target_sizes"];
        this.outputNames = Array.isArray(msg.outputNames)
          ? msg.outputNames
          : ["labels", "boxes", "scores"];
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
        const err = new Error(msg.message || "meiki.txt.recognition.v0 worker error");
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

  /** Coalesced load(): concurrent callers share one worker load request. */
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

  /** Run off-main-thread recognition on a prepared 960×32 RGBA buffer (zero-copy transfer). */
  recognizePrepared({
    rgba,
    width = INPUT_WIDTH,
    height = INPUT_HEIGHT,
    origW = INPUT_WIDTH,
    origH = INPUT_HEIGHT,
    effectiveW = INPUT_WIDTH,
    effectiveH = INPUT_HEIGHT,
    channelOrder = "rgb",
    confidenceThreshold = DEFAULT_CONFIDENCE,
    xOverlapThreshold = DEFAULT_X_OVERLAP,
  }) {
    if (!this.ready || !this.worker) {
      return Promise.reject(new Error("meiki.txt.recognition.v0 model is not initialised yet."));
    }
    const id = ++this._id;
    const copy = new Uint8ClampedArray(rgba);
    return new Promise((resolve, reject) => {
      this._queue.push({
        id,
        payload: {
          type: "recognize",
          id,
          rgba: copy,
          width,
          height,
          origW,
          origH,
          effectiveW,
          effectiveH,
          channelOrder,
          confidenceThreshold,
          xOverlapThreshold,
        },
        transfer: [copy.buffer],
        resolve,
        reject,
      });
      this._pumpQueue();
    });
  }

  /** Rasterize a full banner/crop canvas or image to 960×32 and run real WASM inference. */
  async recognizeSource(
    source,
    {
      rect = null,
      channelOrder = "rgb",
      confidenceThreshold = DEFAULT_CONFIDENCE,
      xOverlapThreshold = DEFAULT_X_OVERLAP,
    } = {},
  ) {
    const { rgba, layout, paddedCanvas } = rasterizeLineCropTo960x32(source, rect);
    const t0 = performance.now();
    const res = await this.recognizePrepared({
      rgba,
      width: layout.targetW,
      height: layout.targetH,
      origW: layout.origW,
      origH: layout.origH,
      effectiveW: layout.effectiveW,
      effectiveH: layout.effectiveH,
      channelOrder,
      confidenceThreshold,
      xOverlapThreshold,
    });
    const totalMs = Math.round((performance.now() - t0) * 10) / 10;
    return { ...res, layout, paddedCanvas, totalMs };
  }

  /** Release ORT session & terminate worker cleanly; suppresses spurious UI errors. */
  dispose() {
    const err = new Error("meiki.txt.recognition.v0 model released from memory");
    err.cancelledByEpoch = true;
    this._teardownWorker(err, { sendDispose: true });
  }
}

// ── OpusJaStageClient (Stage 2 in multi-model/, reusing built opus-mt-ja-en worker) ──

export class OpusJaStageClient {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = "wasm";
    this.dtype = OPUS_DTYPE;
    this.sizeMB = OPUS_SIZE_MB;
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
      ? this._workerFactory(OPUS_JA_WORKER_URL)
      : new Worker(OPUS_JA_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "OPUS-MT JA→EN worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("OPUS-MT JA→EN worker sent an unreadable message"));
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
        } catch {
          // Worker already closed.
        }
      }
      try {
        w.terminate();
      } catch {
        // Worker already terminated.
      }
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
        this.worker.postMessage(job.payload);
        return;
      } catch (err) {
        this._pending.delete(job.id);
        if (this._inFlight === job.id) this._inFlight = null;
        job.reject(err instanceof Error ? err : new Error(String(err)));
      }
    }
  }

  _onMessage(msg) {
    if (!msg || typeof msg !== "object") return;
    switch (msg.type) {
      case "progress":
        this.onProgress?.(msg.p);
        break;
      case "ready": {
        this.ready = true;
        this.device = msg.device || "wasm";
        const info = {
          device: this.device,
          dtype: this.dtype,
          sizeMB: this.sizeMB,
          vocabSize: msg.vocabSize || 60716,
          maxLength: msg.maxLength || 512,
        };
        const waiters = this._loadWaiters;
        this._loadWaiters = [];
        for (const w of waiters) w.resolve(info);
        this._pumpQueue();
        break;
      }
      case "stream": {
        if (msg.id != null && this._pending.has(msg.id)) {
          this._pending.get(msg.id).onStream?.(msg.text);
        }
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
        const err = new Error(msg.message || "OPUS-MT JA→EN worker error");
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
        w.postMessage({ type: "load" });
      } catch (err) {
        this._teardownWorker(err instanceof Error ? err : new Error(String(err)));
      }
    }
    return p;
  }

  translate(
    { text, numBeams = 1, maxNewTokens = 160, splitSentences = true, includeTokens = true },
    { onStream = null } = {},
  ) {
    if (!this.ready || !this.worker) {
      return Promise.reject(new Error("OPUS-MT JA→EN model is not initialised yet."));
    }
    const id = ++this._id;
    return new Promise((resolve, reject) => {
      this._queue.push({
        id,
        payload: {
          type: "translate",
          id,
          payload: { text, numBeams, maxNewTokens, splitSentences, includeTokens },
        },
        onStream,
        resolve,
        reject,
      });
      this._pumpQueue();
    });
  }

  dispose() {
    const err = new Error("OPUS-MT JA→EN model released from memory");
    err.cancelledByEpoch = true;
    this._teardownWorker(err, { sendDispose: true });
  }
}

// ── Procedural Typography Plate & Multi-Line Sheet Renderers (Zero External Images) ──

/**
 * Render a crisp procedural Japanese/English horizontal banner plate onto an offscreen Canvas 2D.
 * Supports configurable font height, color themes, Gaussian blur, and wide >48-char stress plates.
 */
export function renderTypographyPlateCanvas({
  text = "東京駅へようこそ Hello 2026",
  width = 960,
  height = 38,
  fontSize = 24,
  bg = "rgb(20 26 38)",
  fg = "rgb(245 247 252)",
  blurPx = 0,
  autoFitWidth = false,
  tightCrop = true,
} = {}) {
  const maxW = Math.max(160, Math.round(width));
  const safeH = Math.max(28, Math.round(height));
  const line = String(text || "").trim() || "東京駅へようこそ";

  const probe = document.createElement("canvas");
  const pctx = probe.getContext("2d");
  let px = clamp(Math.round(fontSize), 8, Math.max(10, safeH - 6));
  pctx.font = `600 ${px}px ${JA_FONT_STACK}`;
  let measured = pctx.measureText(line).width;

  if (autoFitWidth && measured > maxW - 24 && measured > 0) {
    px = Math.max(10, Math.floor(px * ((maxW - 24) / measured)));
    pctx.font = `600 ${px}px ${JA_FONT_STACK}`;
    measured = pctx.measureText(line).width;
  }

  const safeW = tightCrop ? clamp(Math.ceil(measured + 28), 160, maxW) : maxW;
  const raw = document.createElement("canvas");
  raw.width = safeW;
  raw.height = safeH;
  const ctx = raw.getContext("2d", { willReadFrequently: true });

  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, safeW, safeH);

  ctx.font = `600 ${px}px ${JA_FONT_STACK}`;
  ctx.fillStyle = fg;
  ctx.textBaseline = "middle";
  ctx.textAlign = "left";
  ctx.fillText(line, 14, Math.round(safeH / 2) + 1);

  if (blurPx > 0.05) {
    return applyGaussianBlurCanvas(raw, blurPx, bg);
  }
  return raw;
}

/** Apply a deterministic Canvas 2D Gaussian blur on an opaque backdrop. */
export function applyGaussianBlurCanvas(srcCanvas, blurPx = 1.5, fillBg = "rgb(20 26 38)") {
  const w = srcCanvas.width;
  const h = srcCanvas.height;
  const out = document.createElement("canvas");
  out.width = w;
  out.height = h;
  const ctx = out.getContext("2d", { willReadFrequently: true });
  ctx.fillStyle = fillBg;
  ctx.fillRect(0, 0, w, h);
  ctx.save();
  ctx.filter = `blur(${clamp(Number(blurPx) || 0, 0, 8).toFixed(1)}px)`;
  ctx.drawImage(srcCanvas, 0, 0);
  ctx.restore();
  return out;
}

/** Render a multi-line procedural subtitle / manga / departure sheet onto Canvas 2D. */
export function renderMultiLineSheetCanvas(sheet) {
  const w = sheet.width || 960;
  const h = sheet.height || 360;
  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });

  ctx.fillStyle = sheet.bg || "rgb(18 22 36)";
  ctx.fillRect(0, 0, w, h);

  // Header bar
  const headerH = 44;
  ctx.fillStyle = sheet.headerBg || "rgb(28 36 62)";
  ctx.fillRect(0, 0, w, headerH);
  ctx.strokeStyle = sheet.border || "rgb(86 102 146)";
  ctx.lineWidth = 1;
  ctx.strokeRect(0.5, 0.5, w - 1, h - 1);
  ctx.beginPath();
  ctx.moveTo(0, headerH + 0.5);
  ctx.lineTo(w, headerH + 0.5);
  ctx.stroke();

  ctx.fillStyle = sheet.fg || "rgb(248 250 255)";
  ctx.globalAlpha = 0.72;
  ctx.font = `600 13px var(--font-mono), monospace`;
  ctx.textBaseline = "middle";
  ctx.fillText(sheet.headerText || sheet.label || "MULTI-LINE TEXT SHEET", 20, headerH / 2);
  ctx.globalAlpha = 1;

  const lines = sheet.lines || [];
  const usableH = h - headerH - 16;
  const rowH = Math.floor(usableH / Math.max(1, lines.length));

  ctx.font = `600 24px ${JA_FONT_STACK}`;
  ctx.textBaseline = "middle";
  ctx.textAlign = "left";

  lines.forEach((line, idx) => {
    const rowTop = headerH + 8 + idx * rowH;
    const centerY = Math.round(rowTop + rowH / 2);

    if (idx > 0) {
      ctx.save();
      ctx.globalAlpha = 0.2;
      ctx.strokeStyle = sheet.border || "rgb(86 102 146)";
      ctx.beginPath();
      ctx.moveTo(16, rowTop);
      ctx.lineTo(w - 16, rowTop);
      ctx.stroke();
      ctx.restore();
    }

    ctx.fillStyle = sheet.fg || "rgb(248 250 255)";
    ctx.fillText(line.text, 28, centerY);
  });

  return canvas;
}

// ── Line Crop Preprocessing to Exact 960×32 Black-Padded Tensor Input ────────

export function getSourceDimensions(source) {
  const w = source?.naturalWidth || source?.videoWidth || source?.width || 0;
  const h = source?.naturalHeight || source?.videoHeight || source?.height || 0;
  return validateImageDimensions(w, h);
}

/**
 * Aspect-preserving resize to height 32 (capped at width 960) with black zero-padding on the right
 * and bottom, matching rtr46/meiki.txt.recognition.v0 inference.py exactly.
 */
export function rasterizeLineCropTo960x32(source, rect = null) {
  const { width: srcW, height: srcH } = getSourceDimensions(source);
  const sx = rect ? clamp(Math.floor(rect.x), 0, Math.max(0, srcW - 1)) : 0;
  const sy = rect ? clamp(Math.floor(rect.y), 0, Math.max(0, srcH - 1)) : 0;
  const sw = rect ? clamp(Math.round(rect.w), 1, srcW - sx) : srcW;
  const sh = rect ? clamp(Math.round(rect.h), 1, srcH - sy) : srcH;

  const layout = computeLineResizeLayout(sw, sh, INPUT_WIDTH, INPUT_HEIGHT);
  const paddedCanvas = document.createElement("canvas");
  paddedCanvas.width = INPUT_WIDTH;
  paddedCanvas.height = INPUT_HEIGHT;
  const ctx = paddedCanvas.getContext("2d", { willReadFrequently: true });

  // Zero-pad with pure black matching np.pad(..., constant_values=0)
  ctx.fillStyle = "rgb(0 0 0)";
  ctx.fillRect(0, 0, INPUT_WIDTH, INPUT_HEIGHT);

  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(source, sx, sy, sw, sh, 0, 0, layout.effectiveW, layout.effectiveH);

  const { data } = ctx.getImageData(0, 0, INPUT_WIDTH, INPUT_HEIGHT);
  return { rgba: data, layout, paddedCanvas };
}

// ── Annotated Bounding-Box & Score Histogram Canvas 2D Renderers ─────────────

/**
 * Render source banner onto targetCanvas with crisp per-character bounding boxes and floating
 * character labels above each box (returns hitBoxes in canvas CSS-normalized space for hover/click).
 */
export function renderAnnotatedLineCanvas(
  targetCanvas,
  sourceCanvas,
  parsed,
  {
    selectedIndex = -1,
    showAccepted = true,
    showSuppressed = false,
    showBelow = false,
  } = {},
) {
  const theme = readThemeColors();
  const srcW = sourceCanvas.width;
  const srcH = sourceCanvas.height;

  const topBand = 38;
  const bottomBand = 24;
  const padX = 14;
  const maxStageW = 960;
  const scale = clamp((maxStageW - padX * 2) / Math.max(1, srcW), 0.5, 1.9);
  const drawW = Math.round(srcW * scale);
  const drawH = Math.max(46, Math.round(srcH * scale));
  const dispW = Math.max(520, drawW + padX * 2);
  const offsetX = Math.round((dispW - drawW) / 2);
  const totalH = topBand + drawH + bottomBand;

  if (targetCanvas.width !== dispW || targetCanvas.height !== totalH) {
    targetCanvas.width = dispW;
    targetCanvas.height = totalH;
  }

  const ctx = targetCanvas.getContext("2d");
  ctx.fillStyle = theme.bgSecondary;
  ctx.fillRect(0, 0, dispW, totalH);

  // Subtle frame around banner image
  ctx.drawImage(sourceCanvas, offsetX, topBand, drawW, drawH);
  ctx.strokeStyle = theme.borderStrong;
  ctx.lineWidth = 1;
  ctx.strokeRect(offsetX - 0.5, topBand - 0.5, drawW + 1, drawH + 1);

  const hitBoxes = [];
  if (!parsed) return hitBoxes;

  const sx = drawW / srcW;
  const sy = drawH / srcH;

  // 1. Optional below-cutoff raw proposals (faint muted outlines)
  if (showBelow && Array.isArray(parsed.rawSlots)) {
    ctx.save();
    ctx.strokeStyle = theme.borderStrong;
    ctx.globalAlpha = 0.45;
    ctx.lineWidth = 1;
    ctx.setLineDash([2, 3]);
    for (const s of parsed.rawSlots) {
      if (s.status !== "below-cutoff") continue;
      const [x1, y1, x2, y2] = s.bbox;
      ctx.strokeRect(
        offsetX + x1 * sx,
        topBand + y1 * sy,
        Math.max(2, (x2 - x1) * sx),
        Math.max(4, (y2 - y1) * sy),
      );
    }
    ctx.restore();
  }

  // 2. Optional NMS-suppressed duplicate proposals (dashed amber outlines)
  if (showSuppressed && Array.isArray(parsed.suppressedByNms)) {
    ctx.save();
    ctx.strokeStyle = theme.warn;
    ctx.lineWidth = 1.5;
    ctx.setLineDash([4, 3]);
    for (const s of parsed.suppressedByNms) {
      const [x1, y1, x2, y2] = s.bbox;
      const bx = offsetX + x1 * sx;
      const by = topBand + y1 * sy;
      const bw = Math.max(3, (x2 - x1) * sx);
      const bh = Math.max(6, (y2 - y1) * sy);
      ctx.strokeRect(bx, by, bw, bh);
    }
    ctx.restore();
  }

  // 3. Accepted characters (solid crisp boxes + character callouts)
  if (showAccepted && Array.isArray(parsed.accepted)) {
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    parsed.accepted.forEach((item, idx) => {
      const [x1, y1, x2, y2] = item.bbox;
      const bx = offsetX + x1 * sx;
      const by = topBand + y1 * sy;
      const bw = Math.max(4, (x2 - x1) * sx);
      const bh = Math.max(8, (y2 - y1) * sy);
      const isSel = idx === selectedIndex;

      hitBoxes.push({ idx, x: bx, y: by, w: bw, h: bh, item });

      ctx.save();
      if (isSel) {
        ctx.fillStyle = theme.accent;
        ctx.globalAlpha = 0.24;
        ctx.fillRect(bx, by, bw, bh);
        ctx.globalAlpha = 1;
        ctx.strokeStyle = theme.accent;
        ctx.lineWidth = 2.5;
      } else {
        ctx.strokeStyle = item.score >= 0.7
          ? theme.good
          : item.score >= 0.35
          ? theme.accent
          : theme.warn;
        ctx.lineWidth = 1.5;
      }
      ctx.strokeRect(bx, by, bw, bh);

      // Character label badge in top band
      const cx = bx + bw / 2;
      const labelBg = isSel ? theme.accent : theme.bgRaised;
      const labelFg = isSel ? theme.accentInk : theme.ink;
      const boxW = Math.max(18, Math.min(28, bw + 2));
      ctx.fillStyle = labelBg;
      ctx.fillRect(cx - boxW / 2, 6, boxW, 24);
      ctx.strokeStyle = isSel ? theme.accent : theme.border;
      ctx.lineWidth = 1;
      ctx.strokeRect(cx - boxW / 2 + 0.5, 6.5, boxW - 1, 23);

      ctx.fillStyle = labelFg;
      ctx.font = `600 13px ${JA_FONT_STACK}`;
      ctx.fillText(item.char, cx, 18);

      // Confidence percentage tick in bottom band for selected or spaced slots
      if (isSel || parsed.accepted.length <= 26 || idx % 2 === 0) {
        ctx.fillStyle = isSel ? theme.accent : theme.muted;
        ctx.font = `500 10px ui-monospace, monospace`;
        ctx.fillText(`${Math.round(item.score * 100)}`, cx, topBand + drawH + 13);
      }
      ctx.restore();
    });
  }

  return hitBoxes;
}

/** Render the 48-slot D-FINE detection confidence distribution chart (for basics/). */
export function renderScoreHistogramCanvas(targetCanvas, rawSlots, confidenceThreshold = 0.1) {
  const theme = readThemeColors();
  const w = targetCanvas.width || 640;
  const h = targetCanvas.height || 140;
  const ctx = targetCanvas.getContext("2d");

  ctx.fillStyle = theme.bg;
  ctx.fillRect(0, 0, w, h);

  const padL = 36;
  const padR = 12;
  const padT = 14;
  const padB = 22;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;

  // Horizontal guide lines at 0.0, 0.5, 1.0
  ctx.strokeStyle = theme.border;
  ctx.lineWidth = 1;
  ctx.font = "500 10px ui-monospace, monospace";
  ctx.fillStyle = theme.muted;
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";

  for (const tick of [0, 0.5, 1]) {
    const y = padT + (1 - tick) * plotH;
    ctx.beginPath();
    ctx.moveTo(padL, y + 0.5);
    ctx.lineTo(w - padR, y + 0.5);
    ctx.stroke();
    ctx.fillText(tick.toFixed(1), padL - 6, y);
  }

  const sorted = [...(rawSlots || [])].sort((a, b) => b.score - a.score);
  const count = Math.max(1, sorted.length || 48);
  const step = plotW / count;
  const barW = Math.max(2, step - 2);

  sorted.forEach((slot, idx) => {
    const barH = Math.max(1, clamp(slot.score, 0, 1) * plotH);
    const x = padL + idx * step + 1;
    const y = padT + plotH - barH;
    ctx.fillStyle = slot.status === "accepted"
      ? theme.accent
      : slot.status === "nms-suppressed"
      ? theme.warn
      : theme.borderStrong;
    ctx.fillRect(x, y, barW, barH);
  });

  // Live confidence threshold horizontal dashed line
  const cutY = padT + (1 - clamp(confidenceThreshold, 0, 1)) * plotH;
  ctx.save();
  ctx.strokeStyle = theme.bad;
  ctx.lineWidth = 1.5;
  ctx.setLineDash([5, 3]);
  ctx.beginPath();
  ctx.moveTo(padL, cutY);
  ctx.lineTo(w - padR, cutY);
  ctx.stroke();
  ctx.restore();

  ctx.fillStyle = theme.muted;
  ctx.textAlign = "left";
  ctx.fillText(
    `48 D-FINE slots sorted by score · cutoff ${confidenceThreshold.toFixed(2)}`,
    padL,
    h - 8,
  );
}

/** Render multi-line sheet canvas with interactive strip selection boxes (for practical/). */
export function renderSheetWithStripsCanvas(
  targetCanvas,
  sheetCanvas,
  strips,
  { selectedStripId = null, draftRect = null } = {},
) {
  const theme = readThemeColors();
  const w = sheetCanvas.width;
  const h = sheetCanvas.height;
  if (targetCanvas.width !== w || targetCanvas.height !== h) {
    targetCanvas.width = w;
    targetCanvas.height = h;
  }
  const ctx = targetCanvas.getContext("2d");
  ctx.drawImage(sheetCanvas, 0, 0);

  for (let i = 0; i < (strips || []).length; i++) {
    const s = strips[i];
    const isSel = s.id === selectedStripId;
    const stroke = s.status === "done"
      ? theme.good
      : s.status === "running"
      ? theme.accent
      : s.status === "error"
      ? theme.bad
      : isSel
      ? theme.accent
      : theme.warn;

    ctx.save();
    ctx.fillStyle = stroke;
    ctx.globalAlpha = isSel ? 0.18 : 0.09;
    ctx.fillRect(s.x, s.y, s.w, s.h);
    ctx.globalAlpha = 1;
    ctx.strokeStyle = stroke;
    ctx.lineWidth = isSel ? 2.5 : 1.5;
    ctx.strokeRect(s.x + 0.5, s.y + 0.5, s.w - 1, s.h - 1);

    // Tag pill-free crisp rectangular index badge at top-left
    const tag = `${i + 1}`;
    ctx.fillStyle = stroke;
    ctx.fillRect(s.x, s.y, 24, 18);
    ctx.fillStyle = theme.accentInk;
    ctx.font = "700 11px ui-monospace, monospace";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(tag, s.x + 12, s.y + 9);
    ctx.restore();
  }

  if (draftRect && draftRect.w > 4 && draftRect.h > 4) {
    ctx.save();
    ctx.strokeStyle = theme.accent;
    ctx.fillStyle = theme.accent;
    ctx.globalAlpha = 0.2;
    ctx.fillRect(draftRect.x, draftRect.y, draftRect.w, draftRect.h);
    ctx.globalAlpha = 1;
    ctx.lineWidth = 2;
    ctx.setLineDash([6, 4]);
    ctx.strokeRect(draftRect.x, draftRect.y, draftRect.w, draftRect.h);
    ctx.restore();
  }
}

// ── Image Upload / Drag-Drop / Clipboard Paste & Tracked Exports ─────────────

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
    img.onerror = () => reject(new Error(`Failed to decode image.`));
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
    const canvas = document.createElement("canvas");
    const maxW = 1440;
    const scale = Math.min(1, maxW / Math.max(img.naturalWidth, 1));
    canvas.width = Math.max(1, Math.round(img.naturalWidth * scale));
    canvas.height = Math.max(1, Math.round(img.naturalHeight * scale));
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    ctx.fillStyle = "rgb(255 255 255)";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
    return { canvas, name: file.name || "uploaded-crop" };
  } finally {
    URL.revokeObjectURL(objUrl);
  }
}

export function wireImageDropAndPaste({ dropZone, fileInput, onFile }) {
  if (fileInput) {
    fileInput.addEventListener("change", async () => {
      const file = fileInput.files?.[0];
      fileInput.value = "";
      if (file) await onFile(file);
    });
  }
  if (dropZone) {
    const prevent = (e) => {
      e.preventDefault();
      e.stopPropagation();
    };
    dropZone.addEventListener("dragenter", (e) => {
      prevent(e);
      dropZone.classList.add("is-dragover");
    });
    dropZone.addEventListener("dragover", (e) => {
      prevent(e);
      dropZone.classList.add("is-dragover");
    });
    dropZone.addEventListener("dragleave", () => {
      dropZone.classList.remove("is-dragover");
    });
    dropZone.addEventListener("drop", async (e) => {
      prevent(e);
      dropZone.classList.remove("is-dragover");
      const file = e.dataTransfer?.files?.[0];
      if (file) await onFile(file);
    });
  }
  if (typeof window !== "undefined") {
    window.addEventListener("paste", async (e) => {
      const items = e.clipboardData?.items;
      if (!items) return;
      for (const item of items) {
        if (item.type?.startsWith("image/")) {
          const file = item.getAsFile();
          if (file) {
            await onFile(file);
            return;
          }
        }
      }
    });
  }
}

function triggerBlobDownload(blob, filename) {
  const url = URL.createObjectURL(blob);
  pendingDownloadUrls.add(url);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.rel = "noopener";
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => {
    URL.revokeObjectURL(url);
    pendingDownloadUrls.delete(url);
  }, 5000);
}

export function revokePendingDownloads() {
  for (const url of pendingDownloadUrls) {
    try {
      URL.revokeObjectURL(url);
    } catch {
      // Ignore revoke errors.
    }
  }
  pendingDownloadUrls.clear();
}

export function exportTextFile(content, filename, mimeType = "text/plain;charset=utf-8") {
  const text = String(content ?? "");
  const blob = new Blob([text], { type: mimeType });
  triggerBlobDownload(blob, filename);
  return blob.size;
}

/** Capture immutable canvas snapshot before async PNG encoding (modern-web-guidance). */
export async function exportCanvasPng(canvas, filename) {
  const snap = document.createElement("canvas");
  snap.width = canvas.width;
  snap.height = canvas.height;
  snap.getContext("2d").drawImage(canvas, 0, 0);
  const blob = await new Promise((resolve, reject) => {
    snap.toBlob((b) => (b ? resolve(b) : reject(new Error("PNG encoding failed."))), "image/png");
  });
  triggerBlobDownload(blob, filename);
  return { width: snap.width, height: snap.height, bytes: blob.size };
}

export async function copyTextToClipboard(text) {
  const value = String(text ?? "");
  if (!value) return false;
  if (navigator.clipboard?.writeText) {
    await navigator.clipboard.writeText(value);
    return true;
  }
  return false;
}
