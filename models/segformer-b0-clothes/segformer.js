// Browser client utilities for Xenova/segformer_b0_clothes (4.38 MB q8 ONNX on Transformers.js 3.7.5
// CPU WASM) and paired FashionCLIP 2.0 (reusing built ../fashion-clip/worker.js) multi-model stage.
//
// Strict invariants:
//   - FIFO outbound serialization (<= 1 in-flight op per worker)
//   - Worker-identity guards + fatal error/messageerror teardown for clean Retry
//   - Immediate-reject dispose() with cancelledByEpoch semantics (zero spurious error flashes)
//   - Zero HTML string injection (DOM node builders only), zero raw hex colors
//   - Cooperative yieldToMain() (scheduler.yield with setTimeout(0) fallback)
//   - Tracked ObjectURL export downloads with reliable pagehide cleanup

import {
  applyOklchGarmentTint,
  BACKEND,
  buildMaskOverlayRgba,
  CLOTHES_CLASSES,
  countNonFinite,
  DTYPE,
  FASHION_CLIP_DTYPE,
  FASHION_CLIP_SIZE_MB,
  MAX_UPLOAD_BYTES,
  MODEL_SIZE_MB,
  summarizeClassCoverage,
  validateImageDimensions,
} from "./segformer-core.mjs";

const SEGFORMER_WORKER_URL = new URL("./worker.js", import.meta.url);
const FASHION_CLIP_WORKER_URL = new URL("../fashion-clip/worker.js", import.meta.url);

// ── Cooperative main-thread yield (modern-web-guidance: break-up-long-tasks) ──

export async function yieldToMain() {
  if (typeof globalThis.scheduler?.yield === "function") {
    await globalThis.scheduler.yield();
    return;
  }
  await new Promise((resolve) => setTimeout(resolve, 0));
}

export function resolveMediaUrl(repoRelativePath, depthFromRoot = 2) {
  const prefix = "../".repeat(Math.max(0, depthFromRoot));
  return `${prefix}${String(repoRelativePath || "").replace(/^\/+/, "")}`;
}

function makeCancelError(message) {
  const err = new Error(message);
  err.cancelledByEpoch = true;
  err.isDisposed = true;
  return err;
}

export function isDisposedError(err) {
  return Boolean(err?.cancelledByEpoch || err?.isDisposed);
}

// ── SegFormerClothesEngine (lifecycle-safe FIFO Web Worker client) ───────────

export class SegFormerClothesEngine {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = BACKEND;
    this.dtype = DTYPE;
    this.sizeMB = MODEL_SIZE_MB;
    this.initMs = 0;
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
      ? this._workerFactory(SEGFORMER_WORKER_URL)
      : new Worker(SEGFORMER_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (ev) => {
      if (this.worker !== worker) return;
      this._onMessage(ev.data);
    });
    worker.addEventListener("error", (ev) => {
      onFatal(new Error(ev?.message || "SegFormer-B0 worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("SegFormer-B0 worker sent an unreadable message"));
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
    const waiters = this._loadWaiters;
    this._loadWaiters = [];
    for (const w of waiters) w.reject(err);

    const pending = [...this._pending.values()];
    this._pending.clear();
    for (const p of pending) p.reject(err);

    const queued = this._queue;
    this._queue = [];
    for (const q of queued) q.reject(err);

    this._inFlight = null;
  }

  _onMessage(msg) {
    if (!msg) return;
    if (msg.type === "progress") {
      this.onProgress?.(msg.p);
      return;
    }
    if (msg.type === "ready") {
      this.ready = true;
      this.device = msg.device || BACKEND;
      this.dtype = msg.dtype || DTYPE;
      this.initMs = msg.initMs ?? this.initMs;
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      const info = {
        device: this.device,
        dtype: this.dtype,
        sizeMB: this.sizeMB,
        initMs: this.initMs,
      };
      for (const w of waiters) w.resolve(info);
      this._pump();
      return;
    }
    if (msg.type === "segmented") {
      const entry = this._pending.get(msg.id);
      if (entry) {
        this._pending.delete(msg.id);
        this._inFlight = null;
        const classMap = new Uint8Array(msg.classMapBuffer);
        const confMap = new Uint8Array(msg.confMapBuffer);
        entry.resolve({
          width: msg.width,
          height: msg.height,
          inputSize: msg.inputSize,
          pixelDims: msg.pixelDims,
          logitsDims: msg.logitsDims,
          classMap,
          confMap,
          overlayBitmap: msg.overlayBitmap || null,
          nanCount: msg.nanCount ?? 0,
          elapsedMs: msg.elapsedMs ?? 0,
          device: msg.device || this.device,
          dtype: msg.dtype || this.dtype,
        });
        this._pump();
      }
      return;
    }
    if (msg.type === "error") {
      const err = new Error(msg.message || "SegFormer-B0 worker error");
      if (msg.id && this._pending.has(msg.id)) {
        const entry = this._pending.get(msg.id);
        this._pending.delete(msg.id);
        this._inFlight = null;
        entry.reject(err);
        this._pump();
      } else {
        this._teardownWorker(err);
      }
    }
  }

  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) {
      return Promise.resolve({
        device: this.device,
        dtype: this.dtype,
        sizeMB: this.sizeMB,
        initMs: this.initMs,
      });
    }
    const needStart = this._loadWaiters.length === 0;
    const promise = new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
    });
    if (needStart) {
      const worker = this._ensureWorker();
      worker.postMessage({ type: "load" });
    }
    return promise;
  }

  _enqueue(buildPayload) {
    return new Promise((resolve, reject) => {
      this._queue.push({ buildPayload, resolve, reject });
      this._pump();
    });
  }

  _pump() {
    if (this._inFlight || !this._queue.length || !this.worker || !this.ready) return;
    const next = this._queue.shift();
    const id = ++this._id;
    const { msg, transfer } = next.buildPayload(id);
    this._inFlight = id;
    this._pending.set(id, { resolve: next.resolve, reject: next.reject });
    if (transfer && transfer.length > 0) {
      this.worker.postMessage(msg, transfer);
    } else {
      this.worker.postMessage(msg);
    }
  }

  segmentRgba({ rgba, width, height, inputSize = 512 }) {
    validateImageDimensions(width, height);
    return this._enqueue((id) => {
      const copy = new Uint8ClampedArray(rgba);
      return {
        msg: {
          type: "segment",
          id,
          rgbaBuffer: copy.buffer,
          width,
          height,
          inputSize,
        },
        transfer: [copy.buffer],
      };
    });
  }

  dispose(reason = "SegFormer-B0 released from memory") {
    this._teardownWorker(makeCancelError(reason), { sendDispose: true });
  }
}

// ── FashionClipStageClient (reuses built models/fashion-clip/worker.js) ──────

export class FashionClipStageClient {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = BACKEND;
    this.dtype = FASHION_CLIP_DTYPE;
    this.sizeMB = FASHION_CLIP_SIZE_MB;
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
      ? this._workerFactory(FASHION_CLIP_WORKER_URL)
      : new Worker(FASHION_CLIP_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (ev) => {
      if (this.worker !== worker) return;
      this._onMessage(ev.data);
    });
    worker.addEventListener("error", (ev) => {
      onFatal(new Error(ev?.message || "FashionCLIP worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("FashionCLIP worker sent an unreadable message"));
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
    const waiters = this._loadWaiters;
    this._loadWaiters = [];
    for (const waiter of waiters) waiter.reject(err);

    const pending = [...this._pending.values()];
    this._pending.clear();
    for (const p of pending) p.reject(err);

    const queued = this._queue;
    this._queue = [];
    for (const q of queued) q.reject(err);

    this._inFlight = null;
  }

  _onMessage(msg) {
    if (!msg) return;
    if (msg.type === "progress") {
      this.onProgress?.(msg.progress || msg.p);
      return;
    }
    if (msg.type === "ready" && msg.kind === "fashion") {
      this.ready = true;
      this.device = msg.device || BACKEND;
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      const info = { device: this.device, dtype: this.dtype, sizeMB: this.sizeMB };
      for (const w of waiters) w.resolve(info);
      this._pump();
      return;
    }
    if (msg.type === "result") {
      const entry = this._pending.get(msg.id);
      if (entry) {
        this._pending.delete(msg.id);
        this._inFlight = null;
        const nanCount =
          countNonFinite(msg.probabilities || []) +
          countNonFinite(msg.cosines || []) +
          countNonFinite(msg.logits || []);
        entry.resolve({
          labels: msg.labels || [],
          probabilities: msg.probabilities || [],
          logits: msg.logits || [],
          cosines: msg.cosines || [],
          imageDimensions: msg.imageDimensions || null,
          textDimensions: msg.textDimensions || null,
          elapsedMs: msg.elapsedMs ?? 0,
          device: msg.device || this.device,
          nanCount,
        });
        this._pump();
      }
      return;
    }
    if (msg.type === "error") {
      const err = new Error(msg.message || "FashionCLIP worker error");
      if (msg.id && this._pending.has(msg.id)) {
        const entry = this._pending.get(msg.id);
        this._pending.delete(msg.id);
        this._inFlight = null;
        entry.reject(err);
        this._pump();
      } else {
        this._teardownWorker(err);
      }
    }
  }

  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) {
      return Promise.resolve({ device: this.device, dtype: this.dtype, sizeMB: this.sizeMB });
    }
    const needStart = this._loadWaiters.length === 0;
    const promise = new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
    });
    if (needStart) {
      const worker = this._ensureWorker();
      worker.postMessage({ type: "load", kind: "fashion" });
    }
    return promise;
  }

  _pump() {
    if (this._inFlight || !this._queue.length || !this.worker || !this.ready) return;
    const next = this._queue.shift();
    const id = ++this._id;
    this._inFlight = id;
    this._pending.set(id, { resolve: next.resolve, reject: next.reject });
    this.worker.postMessage({
      type: "classify",
      id,
      kind: "fashion",
      image: next.image,
      labels: next.labels,
    });
  }

  classify(image, labels) {
    if (!Array.isArray(labels) || labels.length === 0) {
      return Promise.reject(new Error("Supply at least one FashionCLIP prompt label."));
    }
    return new Promise((resolve, reject) => {
      this._queue.push({ image, labels: [...labels], resolve, reject });
      this._pump();
    });
  }

  dispose(reason = "FashionCLIP Stage 2 released from memory") {
    this._teardownWorker(makeCancelError(reason));
  }
}

// ── Procedural Headless Atelier Tailor-Form Renderer (Zero Faces, Zero Hex) ──

function drawBackdrop(ctx, w, h) {
  const bg = ctx.createLinearGradient(0, 0, 0, h);
  bg.addColorStop(0, "rgb(245 241 233)");
  bg.addColorStop(0.76, "rgb(235 229 217)");
  bg.addColorStop(1, "rgb(220 212 198)");
  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, w, h);

  ctx.fillStyle = "rgb(206 198 184)";
  ctx.fillRect(0, Math.round(h * 0.78), w, 2);

  ctx.fillStyle = "rgba(38, 33, 27, 0.14)";
  ctx.beginPath();
  ctx.ellipse(w * 0.5, h * 0.945, w * 0.27, 15, 0, 0, Math.PI * 2);
  ctx.fill();
}

function drawNeckFinial(ctx, cx, s) {
  const wood = ctx.createLinearGradient(cx - 16 * s, 48 * s, cx + 16 * s, 80 * s);
  wood.addColorStop(0, "rgb(154 114 78)");
  wood.addColorStop(0.5, "rgb(116 80 50)");
  wood.addColorStop(1, "rgb(82 54 32)");
  ctx.fillStyle = wood;
  ctx.fillRect(cx - 9 * s, 58 * s, 18 * s, 24 * s);
  ctx.beginPath();
  ctx.ellipse(cx, 58 * s, 14 * s, 9 * s, 0, 0, Math.PI * 2);
  ctx.fill();

  const linen = ctx.createLinearGradient(cx - 18 * s, 78 * s, cx + 18 * s, 112 * s);
  linen.addColorStop(0, "rgb(225 212 192)");
  linen.addColorStop(0.5, "rgb(208 193 170)");
  linen.addColorStop(1, "rgb(188 172 148)");
  ctx.fillStyle = linen;
  ctx.fillRect(cx - 15 * s, 78 * s, 30 * s, 32 * s);
}

function drawHat(ctx, cx, s, c0, c1, c2) {
  const g = ctx.createLinearGradient(cx - 52 * s, 18 * s, cx + 52 * s, 64 * s);
  g.addColorStop(0, c0);
  g.addColorStop(0.6, c1);
  g.addColorStop(1, c2);
  ctx.fillStyle = g;
  ctx.beginPath();
  ctx.ellipse(cx, 42 * s, 48 * s, 26 * s, 0, Math.PI, 0);
  ctx.lineTo(cx + 48 * s, 60 * s);
  ctx.lineTo(cx - 48 * s, 60 * s);
  ctx.closePath();
  ctx.fill();

  ctx.fillStyle = c2;
  ctx.beginPath();
  ctx.roundRect(cx - 50 * s, 48 * s, 100 * s, 16 * s, 6 * s);
  ctx.fill();
}

function drawBoots(ctx, cx, y, s, c0, c1) {
  for (const dir of [-1, 1]) {
    const sx = dir < 0 ? cx - 84 * s : cx + 12 * s;
    const g = ctx.createLinearGradient(sx, y, sx + 72 * s, y + 36 * s);
    g.addColorStop(0, c0);
    g.addColorStop(1, c1);
    ctx.fillStyle = g;
    ctx.beginPath();
    ctx.roundRect(sx, y, 72 * s, 35 * s, 10 * s);
    ctx.fill();
    ctx.fillStyle = "rgba(18, 14, 10, 0.42)";
    ctx.fillRect(sx + 4 * s, y + 29 * s, 64 * s, 6 * s);
  }
}

function drawTote(ctx, x, y, w, h, strapX, strapY, c0, c1) {
  ctx.strokeStyle = c1;
  ctx.lineWidth = 6;
  ctx.beginPath();
  ctx.moveTo(strapX, strapY);
  ctx.quadraticCurveTo(x + w * 0.2, y - 44, x + w * 0.42, y + 5);
  ctx.stroke();

  const g = ctx.createLinearGradient(x, y, x + w, y + h);
  g.addColorStop(0, c0);
  g.addColorStop(1, c1);
  ctx.fillStyle = g;
  ctx.beginPath();
  ctx.roundRect(x, y, w, h, 10);
  ctx.fill();

  ctx.fillStyle = "rgb(208 174 96)";
  ctx.fillRect(x + w / 2 - 8, y + 22, 16, 10);
}

export function renderProceduralOutfit(ctx, presetId, w = 512, h = 640) {
  const s = w / 512;
  const cx = Math.round(w / 2);
  drawBackdrop(ctx, w, h);
  drawNeckFinial(ctx, cx, s);

  if (presetId === "gallery-skirt") {
    drawHat(ctx, cx, s, "rgb(142 58 68)", "rgb(112 42 52)", "rgb(92 32 40)");

    const topGrad = ctx.createLinearGradient(cx - 110 * s, 108 * s, cx + 110 * s, 312 * s);
    topGrad.addColorStop(0, "rgb(198 152 104)");
    topGrad.addColorStop(0.5, "rgb(174 126 80)");
    topGrad.addColorStop(1, "rgb(138 94 56)");
    ctx.fillStyle = topGrad;
    ctx.beginPath();
    ctx.moveTo(cx - 60 * s, 108 * s);
    ctx.lineTo(cx + 60 * s, 108 * s);
    ctx.lineTo(cx + 114 * s, 144 * s);
    ctx.lineTo(cx + 136 * s, 308 * s);
    ctx.lineTo(cx + 90 * s, 314 * s);
    ctx.lineTo(cx + 70 * s, 206 * s);
    ctx.lineTo(cx + 66 * s, 314 * s);
    ctx.lineTo(cx - 66 * s, 314 * s);
    ctx.lineTo(cx - 70 * s, 206 * s);
    ctx.lineTo(cx - 90 * s, 314 * s);
    ctx.lineTo(cx - 136 * s, 308 * s);
    ctx.lineTo(cx - 114 * s, 144 * s);
    ctx.closePath();
    ctx.fill();

    ctx.fillStyle = "rgb(74 48 32)";
    ctx.fillRect(cx - 66 * s, 312 * s, 132 * s, 16 * s);
    ctx.fillStyle = "rgb(212 178 102)";
    ctx.fillRect(cx - 11 * s, 314 * s, 22 * s, 12 * s);

    const skirtGrad = ctx.createLinearGradient(cx - 114 * s, 328 * s, cx + 114 * s, 544 * s);
    skirtGrad.addColorStop(0, "rgb(66 84 134)");
    skirtGrad.addColorStop(0.5, "rgb(48 64 110)");
    skirtGrad.addColorStop(1, "rgb(34 46 84)");
    ctx.fillStyle = skirtGrad;
    ctx.beginPath();
    ctx.moveTo(cx - 66 * s, 328 * s);
    ctx.lineTo(cx + 66 * s, 328 * s);
    ctx.lineTo(cx + 116 * s, 544 * s);
    ctx.lineTo(cx - 116 * s, 544 * s);
    ctx.closePath();
    ctx.fill();

    for (let i = -4; i <= 4; i++) {
      ctx.strokeStyle = i % 2 === 0 ? "rgba(255, 255, 255, 0.14)" : "rgba(10, 14, 28, 0.24)";
      ctx.lineWidth = 3.5 * s;
      ctx.beginPath();
      ctx.moveTo(cx + i * 14 * s, 332 * s);
      ctx.lineTo(cx + i * 24 * s, 542 * s);
      ctx.stroke();
    }

    drawBoots(ctx, cx, 556 * s, s, "rgb(64 46 38)", "rgb(38 26 22)");
    drawTote(ctx, cx + 88 * s, 334 * s, 76 * s, 88 * s, cx + 40 * s, 114 * s, "rgb(98 124 96)", "rgb(66 88 66)");
    return;
  }

  if (presetId === "minimal-dress") {
    drawHat(ctx, cx, s, "rgb(196 172 134)", "rgb(168 144 106)", "rgb(122 96 66)");

    const dressGrad = ctx.createLinearGradient(cx - 108 * s, 110 * s, cx + 108 * s, 546 * s);
    dressGrad.addColorStop(0, "rgb(192 98 68)");
    dressGrad.addColorStop(0.5, "rgb(166 76 50)");
    dressGrad.addColorStop(1, "rgb(128 56 36)");
    ctx.fillStyle = dressGrad;
    ctx.beginPath();
    ctx.moveTo(cx - 52 * s, 110 * s);
    ctx.lineTo(cx + 52 * s, 110 * s);
    ctx.lineTo(cx + 80 * s, 154 * s);
    ctx.lineTo(cx + 70 * s, 290 * s);
    ctx.lineTo(cx + 114 * s, 546 * s);
    ctx.lineTo(cx - 114 * s, 546 * s);
    ctx.lineTo(cx - 70 * s, 290 * s);
    ctx.lineTo(cx - 80 * s, 154 * s);
    ctx.closePath();
    ctx.fill();

    for (let i = -3; i <= 3; i++) {
      ctx.strokeStyle = i % 2 === 0 ? "rgba(255, 240, 228, 0.14)" : "rgba(48, 18, 12, 0.22)";
      ctx.lineWidth = 4 * s;
      ctx.beginPath();
      ctx.moveTo(cx + i * 15 * s, 174 * s);
      ctx.quadraticCurveTo(cx + i * 18 * s, 348 * s, cx + i * 28 * s, 540 * s);
      ctx.stroke();
    }

    ctx.fillStyle = "rgb(66 44 30)";
    ctx.fillRect(cx - 72 * s, 284 * s, 144 * s, 16 * s);
    ctx.fillStyle = "rgb(214 182 108)";
    ctx.fillRect(cx - 10 * s, 286 * s, 20 * s, 12 * s);

    drawBoots(ctx, cx, 556 * s, s, "rgb(78 54 40)", "rgb(46 32 24)");
    drawTote(ctx, cx + 88 * s, 326 * s, 78 * s, 92 * s, cx + 40 * s, 116 * s, "rgb(74 78 88)", "rgb(46 50 58)");
    return;
  }

  // Default: "atelier-blazer" — Structured Navy Blazer + Olive Chinos + Knit Hat + Scarf + Belt + Tote + Boots
  drawHat(ctx, cx, s, "rgb(72 94 124)", "rgb(52 70 96)", "rgb(38 54 76)");

  const blazerGrad = ctx.createLinearGradient(cx - 124 * s, 108 * s, cx + 124 * s, 346 * s);
  blazerGrad.addColorStop(0, "rgb(62 90 144)");
  blazerGrad.addColorStop(0.5, "rgb(44 68 114)");
  blazerGrad.addColorStop(1, "rgb(30 48 84)");
  ctx.fillStyle = blazerGrad;
  ctx.beginPath();
  ctx.moveTo(cx - 64 * s, 108 * s);
  ctx.lineTo(cx + 64 * s, 108 * s);
  ctx.lineTo(cx + 114 * s, 144 * s);
  ctx.lineTo(cx + 138 * s, 314 * s);
  ctx.lineTo(cx + 92 * s, 322 * s);
  ctx.lineTo(cx + 72 * s, 206 * s);
  ctx.lineTo(cx + 66 * s, 344 * s);
  ctx.lineTo(cx - 66 * s, 344 * s);
  ctx.lineTo(cx - 72 * s, 206 * s);
  ctx.lineTo(cx - 92 * s, 322 * s);
  ctx.lineTo(cx - 138 * s, 314 * s);
  ctx.lineTo(cx - 114 * s, 144 * s);
  ctx.closePath();
  ctx.fill();

  ctx.fillStyle = "rgb(30 48 84)";
  ctx.beginPath();
  ctx.moveTo(cx - 34 * s, 108 * s);
  ctx.lineTo(cx, 212 * s);
  ctx.lineTo(cx + 34 * s, 108 * s);
  ctx.closePath();
  ctx.fill();

  ctx.fillStyle = "rgb(240 235 224)";
  ctx.beginPath();
  ctx.moveTo(cx - 22 * s, 108 * s);
  ctx.lineTo(cx, 188 * s);
  ctx.lineTo(cx + 22 * s, 108 * s);
  ctx.closePath();
  ctx.fill();

  const scarfGrad = ctx.createLinearGradient(cx - 42 * s, 98 * s, cx + 44 * s, 214 * s);
  scarfGrad.addColorStop(0, "rgb(196 84 64)");
  scarfGrad.addColorStop(1, "rgb(154 56 40)");
  ctx.fillStyle = scarfGrad;
  ctx.beginPath();
  ctx.roundRect(cx - 40 * s, 98 * s, 80 * s, 30 * s, 12 * s);
  ctx.fill();
  ctx.fillRect(cx + 11 * s, 120 * s, 26 * s, 94 * s);

  ctx.fillStyle = "rgb(98 62 36)";
  ctx.fillRect(cx - 64 * s, 336 * s, 128 * s, 16 * s);
  ctx.fillStyle = "rgb(212 178 96)";
  ctx.fillRect(cx - 11 * s, 338 * s, 22 * s, 12 * s);

  const pantsGrad = ctx.createLinearGradient(cx - 72 * s, 352 * s, cx + 72 * s, 556 * s);
  pantsGrad.addColorStop(0, "rgb(106 118 78)");
  pantsGrad.addColorStop(0.5, "rgb(88 99 64)");
  pantsGrad.addColorStop(1, "rgb(68 78 48)");
  ctx.fillStyle = pantsGrad;
  ctx.beginPath();
  ctx.moveTo(cx - 64 * s, 352 * s);
  ctx.lineTo(cx + 64 * s, 352 * s);
  ctx.lineTo(cx + 72 * s, 554 * s);
  ctx.lineTo(cx + 15 * s, 554 * s);
  ctx.lineTo(cx + 3 * s, 434 * s);
  ctx.lineTo(cx - 3 * s, 434 * s);
  ctx.lineTo(cx - 15 * s, 554 * s);
  ctx.lineTo(cx - 72 * s, 554 * s);
  ctx.closePath();
  ctx.fill();

  drawBoots(ctx, cx, 554 * s, s, "rgb(82 56 40)", "rgb(46 30 20)");
  drawTote(ctx, cx + 88 * s, 336 * s, 76 * s, 90 * s, cx + 38 * s, 114 * s, "rgb(156 98 54)", "rgb(112 66 34)");
}

// ── Image Loading, Upload Validation & Canvas Utilities ────────────────────────

export function loadImageElement(src) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.decoding = "async";
    img.onload = () => {
      if (!img.naturalWidth || !img.naturalHeight) {
        reject(new Error("Image decoded with zero dimensions."));
        return;
      }
      resolve(img);
    };
    img.onerror = () => reject(new Error(`Could not decode image from ${src}`));
    img.src = src;
  });
}

export async function loadUploadedImageFile(file) {
  if (!file) throw new Error("No file selected.");
  if (file.size > MAX_UPLOAD_BYTES) {
    throw new Error(`File "${file.name}" exceeds the 25 MB browser limit.`);
  }
  const hasImageMime = typeof file.type === "string" && file.type.startsWith("image/");
  const hasImageExt = /\.(png|jpe?g|webp|avif|gif|bmp)$/i.test(file.name || "");
  if (!hasImageMime && !hasImageExt) {
    throw new Error(
      `Unsupported file "${file.name}" (${file.type || "unknown MIME"}). Choose a PNG, JPEG, WebP, or AVIF image.`,
    );
  }
  const objectUrl = URL.createObjectURL(file);
  try {
    const img = await loadImageElement(objectUrl);
    validateImageDimensions(img.naturalWidth, img.naturalHeight);
    return { img, name: file.name || "uploaded-photo" };
  } catch (err) {
    throw new Error(`Could not decode "${file.name}" as a valid image (${err?.message || err}).`);
  } finally {
    URL.revokeObjectURL(objectUrl);
  }
}

export function prepareWorkingCanvas(source, maxDim = 560) {
  const origWidth = source.naturalWidth || source.width;
  const origHeight = source.naturalHeight || source.height;
  validateImageDimensions(origWidth, origHeight);
  const scale = Math.min(1, maxDim / Math.max(origWidth, origHeight));
  const width = Math.max(16, Math.round(origWidth * scale));
  const height = Math.max(16, Math.round(origHeight * scale));

  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(source, 0, 0, width, height);
  const rgba = new Uint8ClampedArray(ctx.getImageData(0, 0, width, height).data);
  return { canvas, rgba, width, height, origWidth, origHeight };
}

export async function loadSceneBundle(scene, depthFromRoot = 2, maxDim = 560) {
  if (scene.kind === "procedural") {
    const canvas = document.createElement("canvas");
    canvas.width = scene.width || 512;
    canvas.height = scene.height || 640;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    renderProceduralOutfit(ctx, scene.id, canvas.width, canvas.height);
    const rgba = new Uint8ClampedArray(ctx.getImageData(0, 0, canvas.width, canvas.height).data);
    return {
      canvas,
      rgba,
      width: canvas.width,
      height: canvas.height,
      origWidth: canvas.width,
      origHeight: canvas.height,
    };
  }
  const img = await loadImageElement(resolveMediaUrl(scene.file, depthFromRoot));
  return prepareWorkingCanvas(img, maxDim);
}

export function makeProceduralThumbnailUrl(presetId, w = 160, h = 120) {
  const full = document.createElement("canvas");
  full.width = 256;
  full.height = 320;
  renderProceduralOutfit(full.getContext("2d"), presetId, 256, 320);

  const thumb = document.createElement("canvas");
  thumb.width = w;
  thumb.height = h;
  const tctx = thumb.getContext("2d");
  tctx.fillStyle = "rgb(245 241 233)";
  tctx.fillRect(0, 0, w, h);
  const scale = Math.min(w / full.width, h / full.height);
  const dw = full.width * scale;
  const dh = full.height * scale;
  tctx.drawImage(full, (w - dw) / 2, (h - dh) / 2, dw, dh);
  return thumb.toDataURL("image/png");
}

export function renderCompositeStage(canvas, sourceRgba, width, height, {
  classMap = null,
  confMap = null,
  showMask = true,
  maskOpacity = 0.58,
  maskMode = "18-class",
  threshold = 0,
  highlightClass = null,
  selectedTintClasses = null,
  tint = null,
} = {}) {
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d");

  let baseRgba = sourceRgba;
  let tintStats = { modifiedPixels: 0, lockedPixelsPreserved: width * height };
  if (classMap && tint?.enabled && selectedTintClasses?.size) {
    const res = applyOklchGarmentTint({
      sourceRgba,
      classMap,
      confMap,
      width,
      height,
      selectedClasses: selectedTintClasses,
      tint,
      minConfidence: threshold,
    });
    baseRgba = res.rgba;
    tintStats = res;
  }

  ctx.putImageData(new ImageData(new Uint8ClampedArray(baseRgba), width, height), 0, 0);

  if (classMap && showMask && maskOpacity > 0) {
    const overlayRgba = buildMaskOverlayRgba(classMap, confMap, width, height, {
      mode: maskMode,
      threshold,
      highlightClass,
      opacity: maskOpacity,
    });
    const ovCanvas = document.createElement("canvas");
    ovCanvas.width = width;
    ovCanvas.height = height;
    ovCanvas.getContext("2d").putImageData(new ImageData(overlayRgba, width, height), 0, 0);
    ctx.drawImage(ovCanvas, 0, 0);
  }

  return tintStats;
}

export function renderMaskOnlyCanvas(canvas, classMap, confMap, width, height, {
  mode = "18-class",
  threshold = 0,
  highlightClass = null,
} = {}) {
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = "rgb(245 241 233)";
  ctx.fillRect(0, 0, width, height);
  if (!classMap) return;
  const overlayRgba = buildMaskOverlayRgba(classMap, confMap, width, height, {
    mode,
    threshold,
    highlightClass,
    opacity: 0.94,
  });
  const ov = document.createElement("canvas");
  ov.width = width;
  ov.height = height;
  ov.getContext("2d").putImageData(new ImageData(overlayRgba, width, height), 0, 0);
  ctx.drawImage(ov, 0, 0);
}

export function renderRgbaToCanvas(canvas, rgba, width, height) {
  canvas.width = width;
  canvas.height = height;
  canvas.getContext("2d").putImageData(new ImageData(new Uint8ClampedArray(rgba), width, height), 0, 0);
}

export function rgbaToDataUrl(rgba, width, height, maxDim = 384) {
  const src = document.createElement("canvas");
  src.width = width;
  src.height = height;
  src.getContext("2d").putImageData(new ImageData(new Uint8ClampedArray(rgba), width, height), 0, 0);
  const scale = Math.min(1, maxDim / Math.max(width, height));
  const dw = Math.max(32, Math.round(width * scale));
  const dh = Math.max(32, Math.round(height * scale));
  const out = document.createElement("canvas");
  out.width = dw;
  out.height = dh;
  out.getContext("2d").drawImage(src, 0, 0, dw, dh);
  return out.toDataURL("image/png");
}

export function inspectCanvasPixel(canvas, clientX, clientY, classMap, confMap, width, height) {
  if (!classMap || !width || !height) return null;
  const rect = canvas.getBoundingClientRect();
  if (!rect.width || !rect.height) return null;
  const x = Math.max(0, Math.min(width - 1, Math.floor(((clientX - rect.left) / rect.width) * width)));
  const y = Math.max(0, Math.min(height - 1, Math.floor(((clientY - rect.top) / rect.height) * height)));
  const idx = y * width + x;
  const clsIdx = classMap[idx] < CLOTHES_CLASSES.length ? classMap[idx] : 0;
  const meta = CLOTHES_CLASSES[clsIdx];
  const confPct = confMap ? +((confMap[idx] / 255) * 100).toFixed(1) : 100;
  return { x, y, classIndex: clsIdx, meta, confPct };
}

// ── Drag-Drop, Paste & Tracked File Export Helpers ───────────────────────────

export function wireImageDropAndPaste({ dropZone, fileInput, multiple = false, onFiles }) {
  if (fileInput) {
    fileInput.addEventListener("change", () => {
      const files = [...(fileInput.files || [])];
      fileInput.value = "";
      if (files.length) onFiles(multiple ? files : [files[0]]);
    });
  }
  if (dropZone) {
    dropZone.addEventListener("dragover", (ev) => {
      ev.preventDefault();
      dropZone.classList.add("is-dragover");
    });
    dropZone.addEventListener("dragleave", () => {
      dropZone.classList.remove("is-dragover");
    });
    dropZone.addEventListener("drop", (ev) => {
      ev.preventDefault();
      dropZone.classList.remove("is-dragover");
      const files = [...(ev.dataTransfer?.files || [])];
      if (files.length) onFiles(multiple ? files : [files[0]]);
    });
  }
  if (typeof window !== "undefined") {
    window.addEventListener("paste", (ev) => {
      const items = [...(ev.clipboardData?.items || [])];
      const files = items
        .filter((it) => it.kind === "file")
        .map((it) => it.getAsFile())
        .filter(Boolean);
      if (files.length) onFiles(multiple ? files : [files[0]]);
    });
  }
}

const pendingBlobUrls = new Set();

export function exportTextFile(content, filename, mimeType) {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  pendingBlobUrls.add(url);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  setTimeout(() => {
    URL.revokeObjectURL(url);
    pendingBlobUrls.delete(url);
  }, 5000);
  return blob.size;
}

export function revokePendingDownloads() {
  for (const url of pendingBlobUrls) {
    try {
      URL.revokeObjectURL(url);
    } catch { /* ignore */ }
  }
  pendingBlobUrls.clear();
}

export { summarizeClassCoverage };
