// Browser client utilities, Web Worker engines, procedural Canvas scenes, Wild 5-regime
// stress generators, and interactive DBNet visualizers for PaddlePaddle/PP-OCRv6_small_det_onnx.
//
// Invariants:
//   - FIFO outbound serialization (<= 1 in-flight op per worker)
//   - Worker-identity guards + fatal error/messageerror teardown for clean Retry
//   - Immediate-reject dispose() with cancelledByEpoch semantics (zero error flashes)
//   - Zero HTML string injection (DOM node builders only), zero raw hex colors
//   - Cooperative yieldToMain() (scheduler.yield with setTimeout(0) fallback)
//   - Tracked ObjectURL export downloads with reliable pagehide cleanup

import {
  applyHorizontalMotionBlurRgba,
  buildProbHeatmapRgba,
  clamp,
  computeDetResizeDims,
  DET_DEFAULT_BOX_THRESH,
  DET_DEFAULT_LIMIT,
  DET_DEFAULT_THRESH,
  DET_DEFAULT_UNCLIP_RATIO,
  DET_EXACT_MB,
  DET_SIZE_MB,
  DEVICE,
  DTYPE,
  MAX_UPLOAD_BYTES,
  REC_EXACT_MB,
  REC_SIZE_MB,
  REC_TARGET_HEIGHT,
  REC_VOCAB_SIZE,
  validateImageDimensions,
  WILD_REGIMES,
} from "./ppocr-det-core.mjs";

const DET_WORKER_URL = new URL("./worker.js", import.meta.url);
const REC_WORKER_URL = new URL("./rec-worker.js", import.meta.url);
const SVG_NS = "http://www.w3.org/2000/svg";

// ── Cooperative main-thread yield (modern-web-guidance: break-up-long-tasks) ──

export async function yieldToMain() {
  if (typeof globalThis.scheduler?.yield === "function") {
    await globalThis.scheduler.yield();
    return;
  }
  await new Promise((resolve) => setTimeout(resolve, 0));
}

// ── Theme palette reader (public/styles.css CSS variables; zero raw hex) ──────

export function readThemeColors() {
  if (typeof document === "undefined" || typeof getComputedStyle !== "function") {
    return {
      bg: "rgb(249, 248, 244)",
      bgRaised: "rgb(255, 255, 255)",
      bgSecondary: "rgb(242, 239, 232)",
      ink: "rgb(25, 24, 22)",
      muted: "rgb(87, 83, 78)",
      border: "rgb(226, 221, 211)",
      borderStrong: "rgb(133, 126, 116)",
      accent: "rgb(63, 53, 232)",
      accentInk: "rgb(255, 255, 255)",
      good: "rgb(21, 108, 50)",
      warn: "rgb(138, 90, 0)",
      bad: "rgb(180, 35, 24)",
    };
  }
  const s = getComputedStyle(document.documentElement);
  const pick = (name, fb) => (s.getPropertyValue(name) || "").trim() || fb;
  return {
    bg: pick("--bg", "rgb(249, 248, 244)"),
    bgRaised: pick("--bg-raised", "rgb(255, 255, 255)"),
    bgSecondary: pick("--bg-secondary", "rgb(242, 239, 232)"),
    ink: pick("--color", "rgb(25, 24, 22)"),
    muted: pick("--muted", "rgb(87, 83, 78)"),
    border: pick("--border", "rgb(226, 221, 211)"),
    borderStrong: pick("--border-strong", "rgb(133, 126, 116)"),
    accent: pick("--accent", "rgb(63, 53, 232)"),
    accentInk: pick("--accent-ink", "rgb(255, 255, 255)"),
    good: pick("--good", "rgb(21, 108, 50)"),
    warn: pick("--warn", "rgb(138, 90, 0)"),
    bad: pick("--bad", "rgb(180, 35, 24)"),
  };
}

export function resolveMediaUrl(repoRelativePath, depthFromRoot = 2) {
  const prefix = "../".repeat(Math.max(0, depthFromRoot));
  return `${prefix}${String(repoRelativePath || "").replace(/^\/+/, "")}`;
}

// ── PpOcrDetEngine (Stage 1 DBNet Detector Worker Client) ─────────────────────

export class PpOcrDetEngine {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = DEVICE;
    this.dtype = DTYPE;
    this.sizeMB = DET_SIZE_MB;
    this.exactMB = DET_EXACT_MB;
    this.yamlDefaults = null;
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
      ? this._workerFactory(DET_WORKER_URL)
      : new Worker(DET_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "PP-OCRv6 detector worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("PP-OCRv6 detector worker sent an unreadable message"));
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
          // Ignore post errors during teardown
        }
      }
      try {
        w.terminate();
      } catch {
        // Ignore terminate errors
      }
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
        this.sizeMB = msg.sizeMB ?? DET_SIZE_MB;
        this.exactMB = msg.exactMB ?? DET_EXACT_MB;
        this.yamlDefaults = msg.yamlDefaults || null;
        const info = {
          device: this.device,
          dtype: this.dtype,
          sizeMB: this.sizeMB,
          exactMB: this.exactMB,
          loadMs: msg.loadMs ?? 0,
          inputName: msg.inputName || "x",
          outputName: msg.outputName || "fetch_name_0",
          yamlDefaults: this.yamlDefaults,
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
        const probMap = msg.probBuffer ? new Float32Array(msg.probBuffer) : null;
        job.resolve({ ...msg, probMap });
        this._pumpQueue();
        break;
      }
      case "error": {
        const err = new Error(msg.message || "PP-OCRv6 detector worker error");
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
      default:
        break;
    }
  }

  load(onProgress = null) {
    if (typeof onProgress === "function") this.onProgress = onProgress;
    if (this.ready && this.worker) {
      return Promise.resolve({
        device: this.device,
        dtype: this.dtype,
        sizeMB: this.sizeMB,
        exactMB: this.exactMB,
        yamlDefaults: this.yamlDefaults,
      });
    }
    const needPost = this._loadWaiters.length === 0;
    const worker = this._ensureWorker();
    const promise = new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
    });
    if (needPost) {
      try {
        worker.postMessage({ type: "load" });
      } catch (err) {
        this._teardownWorker(err instanceof Error ? err : new Error(String(err)));
      }
    }
    return promise;
  }

  detectRgba({ rgba, nw, nh, origWidth = nw, origHeight = nh, opts = {} }) {
    if (!this.ready || !this.worker) {
      return Promise.reject(new Error("PP-OCRv6 detector is not loaded yet."));
    }
    const id = ++this._id;
    const copy = rgba instanceof Uint8ClampedArray ? new Uint8ClampedArray(rgba) : new Uint8ClampedArray(rgba || []);
    return new Promise((resolve, reject) => {
      this._queue.push({
        id,
        resolve,
        reject,
        payload: {
          type: "detect",
          id,
          rgbaBuffer: copy.buffer,
          nw,
          nh,
          origWidth,
          origHeight,
          opts,
        },
        transfer: [copy.buffer],
      });
      this._pumpQueue();
    });
  }

  detectCanvas(sourceCanvas, opts = {}) {
    const origWidth = sourceCanvas.width;
    const origHeight = sourceCanvas.height;
    const limit = opts.limit ?? DET_DEFAULT_LIMIT;
    const { nw, nh } = computeDetResizeDims(origWidth, origHeight, limit);
    const scratch = document.createElement("canvas");
    scratch.width = nw;
    scratch.height = nh;
    const ctx = scratch.getContext("2d", { willReadFrequently: true });
    ctx.drawImage(sourceCanvas, 0, 0, origWidth, origHeight, 0, 0, nw, nh);
    const { data } = ctx.getImageData(0, 0, nw, nh);
    return this.detectRgba({ rgba: data, nw, nh, origWidth, origHeight, opts });
  }

  dispose(reason = "PP-OCRv6 detector released from memory") {
    const err = new Error(reason);
    err.cancelledByEpoch = true;
    err.isDisposed = true;
    this._teardownWorker(err, { sendDispose: true });
  }
}

// ── PpOcrRecEngine (Stage 2 CTC Recognizer Worker Client) ─────────────────────

export class PpOcrRecEngine {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = DEVICE;
    this.dtype = DTYPE;
    this.sizeMB = REC_SIZE_MB;
    this.exactMB = REC_EXACT_MB;
    this.vocabSize = REC_VOCAB_SIZE;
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
      ? this._workerFactory(REC_WORKER_URL)
      : new Worker(REC_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "PP-OCRv6 recognizer worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("PP-OCRv6 recognizer worker sent an unreadable message"));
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
          // Ignore teardown post error
        }
      }
      try {
        w.terminate();
      } catch {
        // Ignore terminate error
      }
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
        this.sizeMB = msg.sizeMB ?? REC_SIZE_MB;
        this.exactMB = msg.exactMB ?? REC_EXACT_MB;
        this.vocabSize = msg.vocabSize ?? REC_VOCAB_SIZE;
        const info = {
          device: this.device,
          dtype: this.dtype,
          sizeMB: this.sizeMB,
          exactMB: this.exactMB,
          vocabSize: this.vocabSize,
          dictChars: msg.dictChars ?? this.vocabSize - 2,
          loadMs: msg.loadMs ?? 0,
        };
        const waiters = this._loadWaiters;
        this._loadWaiters = [];
        for (const w of waiters) w.resolve(info);
        this._pumpQueue();
        break;
      }
      case "recResult": {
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
        const err = new Error(msg.message || "PP-OCRv6 recognizer worker error");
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
      default:
        break;
    }
  }

  load(onProgress = null) {
    if (typeof onProgress === "function") this.onProgress = onProgress;
    if (this.ready && this.worker) {
      return Promise.resolve({
        device: this.device,
        dtype: this.dtype,
        sizeMB: this.sizeMB,
        exactMB: this.exactMB,
        vocabSize: this.vocabSize,
      });
    }
    const needPost = this._loadWaiters.length === 0;
    const worker = this._ensureWorker();
    const promise = new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
    });
    if (needPost) {
      try {
        worker.postMessage({ type: "load" });
      } catch (err) {
        this._teardownWorker(err instanceof Error ? err : new Error(String(err)));
      }
    }
    return promise;
  }

  recognizeCrops(crops, { minRecScore = 0.25 } = {}) {
    if (!this.ready || !this.worker) {
      return Promise.reject(new Error("PP-OCRv6 recognizer is not loaded yet."));
    }
    const id = ++this._id;
    const transfer = [];
    const payloadCrops = crops.map((c) => {
      const copy = c.rgba instanceof Uint8ClampedArray ? new Uint8ClampedArray(c.rgba) : new Uint8ClampedArray(c.rgba || []);
      transfer.push(copy.buffer);
      return {
        boxIndex: c.boxIndex,
        width: c.width,
        height: c.height,
        rgbaBuffer: copy.buffer,
      };
    });
    return new Promise((resolve, reject) => {
      this._queue.push({
        id,
        resolve,
        reject,
        payload: { type: "recognizeCrops", id, crops: payloadCrops, minRecScore },
        transfer,
      });
      this._pumpQueue();
    });
  }

  recognizeRegions(sourceCanvas, boxes = [], opts = {}) {
    const maxLines = opts.maxLines ?? 45;
    const targetH = opts.targetHeight ?? REC_TARGET_HEIGHT;
    const subset = boxes.slice(0, maxLines);
    const crops = subset.map((region) => {
      const extracted = extractOrientedLineCrop(sourceCanvas, region, targetH);
      return {
        boxIndex: region.index,
        width: extracted.width,
        height: extracted.height,
        rgba: extracted.rgba,
        dataUrl: extracted.dataUrl,
      };
    });
    return this.recognizeCrops(crops, opts).then((res) => ({
      ...res,
      cropThumbs: new Map(crops.map((c) => [c.boxIndex, c.dataUrl])),
    }));
  }

  dispose(reason = "PP-OCRv6 recognizer released from memory") {
    const err = new Error(reason);
    err.cancelledByEpoch = true;
    err.isDisposed = true;
    this._teardownWorker(err, { sendDispose: true });
  }
}

// ── Oriented Line Crop Extraction (shared by practical/ gallery & multi-model/ Stage 2) ──

export function extractOrientedLineCrop(sourceCanvas, region, targetH = REC_TARGET_HEIGHT) {
  const padW = Math.min(10, Math.max(3, region.h * 0.18));
  const srcW = Math.max(8, region.w + padW * 2);
  const srcH = Math.max(6, region.h);
  const targetW = clamp(Math.round(srcW * (targetH / srcH)), 32, 1280);

  const canvas = document.createElement("canvas");
  canvas.width = targetW;
  canvas.height = targetH;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.fillStyle = "rgb(255, 255, 255)";
  ctx.fillRect(0, 0, targetW, targetH);
  ctx.save();
  ctx.translate(targetW / 2, targetH / 2);
  ctx.scale(targetW / srcW, targetH / srcH);
  ctx.rotate(-(region.angleRad || 0));
  ctx.translate(-region.cx, -region.cy);
  ctx.drawImage(sourceCanvas, 0, 0);
  ctx.restore();

  const { data } = ctx.getImageData(0, 0, targetW, targetH);
  return {
    canvas,
    width: targetW,
    height: targetH,
    rgba: data,
    dataUrl: canvas.toDataURL("image/png"),
  };
}

// ── Procedural Canvas Scene Generators (zero new raster binaries, zero raw hex) ──

function paintStreetSignsScene(canvas) {
  const w = 960;
  const h = 600;
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });

  // Daylight sky + architectural curb + asphalt road
  const sky = ctx.createLinearGradient(0, 0, 0, 290);
  sky.addColorStop(0, "rgb(142, 184, 224)");
  sky.addColorStop(1, "rgb(220, 232, 242)");
  ctx.fillStyle = sky;
  ctx.fillRect(0, 0, w, 290);

  // Warm brick & plaster storefront backdrop
  ctx.fillStyle = "rgb(218, 206, 188)";
  ctx.fillRect(0, 140, 320, 220);
  ctx.fillStyle = "rgb(194, 178, 158)";
  ctx.fillRect(670, 120, 290, 240);
  ctx.fillStyle = "rgb(180, 176, 168)";
  ctx.fillRect(0, 345, w, 45);
  ctx.fillStyle = "rgb(74, 80, 90)";
  ctx.fillRect(0, 388, w, 212);
  ctx.fillStyle = "rgb(236, 202, 74)";
  ctx.fillRect(465, 420, 12, 70);
  ctx.fillRect(465, 520, 12, 65);

  // Overhead highway directional sign (EXIT 42B / OAK AVE)
  ctx.fillStyle = "rgb(140, 152, 166)";
  ctx.fillRect(250, 0, 14, 34);
  ctx.fillRect(576, 0, 14, 34);
  ctx.fillStyle = "rgb(16, 108, 66)";
  ctx.fillRect(195, 28, 450, 126);
  ctx.strokeStyle = "rgb(248, 250, 252)";
  ctx.lineWidth = 4;
  ctx.strokeRect(203, 36, 434, 110);
  ctx.fillStyle = "rgb(255, 255, 255)";
  ctx.textAlign = "left";
  ctx.textBaseline = "middle";
  ctx.font = "700 32px sans-serif";
  ctx.fillText("EXIT 42B", 224, 68);
  ctx.font = "700 34px sans-serif";
  ctx.fillText("OAK AVE NORTH", 224, 118);

  // House number plaque 418 on left building
  ctx.fillStyle = "rgb(248, 246, 240)";
  ctx.fillRect(36, 204, 112, 58);
  ctx.strokeStyle = "rgb(36, 40, 48)";
  ctx.lineWidth = 3;
  ctx.strokeRect(36, 204, 112, 58);
  ctx.fillStyle = "rgb(20, 24, 30)";
  ctx.textAlign = "center";
  ctx.font = "700 36px monospace";
  ctx.fillText("418", 92, 235);

  // Regulatory Speed Limit sign
  ctx.fillStyle = "rgb(250, 250, 248)";
  ctx.fillRect(722, 165, 168, 134);
  ctx.strokeStyle = "rgb(24, 28, 34)";
  ctx.lineWidth = 4;
  ctx.strokeRect(728, 171, 156, 122);
  ctx.fillStyle = "rgb(18, 22, 28)";
  ctx.font = "700 22px sans-serif";
  ctx.fillText("SPEED LIMIT", 806, 205);
  ctx.font = "700 50px sans-serif";
  ctx.fillText("35", 806, 258);

  // Left rear sedan with crisp plate 7TRK 492
  ctx.fillStyle = "rgb(52, 70, 96)";
  ctx.fillRect(110, 392, 290, 146);
  ctx.fillStyle = "rgb(246, 249, 252)";
  ctx.fillRect(178, 456, 156, 48);
  ctx.strokeStyle = "rgb(30, 41, 59)";
  ctx.lineWidth = 2.5;
  ctx.strokeRect(178, 456, 156, 48);
  ctx.fillStyle = "rgb(15, 23, 42)";
  ctx.font = "700 28px monospace";
  ctx.fillText("7TRK 492", 256, 482);

  // Right commercial delivery van with METRO EXPRESS banner and yellow plate LDN 64K
  ctx.fillStyle = "rgb(234, 238, 244)";
  ctx.fillRect(542, 332, 316, 214);
  ctx.strokeStyle = "rgb(132, 142, 156)";
  ctx.lineWidth = 2;
  ctx.strokeRect(542, 332, 316, 214);
  ctx.fillStyle = "rgb(28, 56, 128)";
  ctx.fillRect(566, 366, 268, 44);
  ctx.fillStyle = "rgb(252, 253, 255)";
  ctx.font = "700 24px sans-serif";
  ctx.fillText("METRO EXPRESS", 700, 390);
  ctx.fillStyle = "rgb(250, 222, 72)";
  ctx.fillRect(622, 464, 156, 48);
  ctx.strokeStyle = "rgb(30, 41, 59)";
  ctx.lineWidth = 2.5;
  ctx.strokeRect(622, 464, 156, 48);
  ctx.fillStyle = "rgb(15, 23, 42)";
  ctx.font = "700 28px monospace";
  ctx.fillText("LDN 64K", 700, 490);
}

function paintThermalReceiptScene(canvas) {
  const w = 760;
  const h = 640;
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });

  // Warm wooden counter backdrop
  ctx.fillStyle = "rgb(218, 210, 196)";
  ctx.fillRect(0, 0, w, h);

  // Thermal receipt slip
  ctx.fillStyle = "rgb(252, 250, 244)";
  ctx.fillRect(120, 26, 520, 588);
  ctx.strokeStyle = "rgb(196, 188, 174)";
  ctx.lineWidth = 2;
  ctx.strokeRect(120, 26, 520, 588);

  ctx.fillStyle = "rgb(24, 24, 28)";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.font = "700 26px monospace";
  ctx.fillText("HARBOR COFFEE ROASTERS", 380, 68);
  ctx.font = "500 18px monospace";
  ctx.fillText("418 OAK AVE · SAN MATEO CA", 380, 102);
  ctx.fillText("ORDER #4082 · 2026-12-01 08:42", 380, 134);

  ctx.strokeStyle = "rgb(160, 156, 148)";
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(156, 162);
  ctx.lineTo(604, 162);
  ctx.stroke();

  const items = [
    ["ESPRESSO DOUBLE", "$4.50"],
    ["OAT FLAT WHITE", "$5.25"],
    ["ALMOND CROISSANT", "$4.75"],
    ["COLD BREW BOTTLE", "$4.20"],
  ];
  let y = 202;
  ctx.font = "600 20px monospace";
  for (const [label, price] of items) {
    ctx.textAlign = "left";
    ctx.fillText(label, 158, y);
    ctx.textAlign = "right";
    ctx.fillText(price, 602, y);
    y += 48;
  }

  ctx.beginPath();
  ctx.moveTo(156, 384);
  ctx.lineTo(604, 384);
  ctx.stroke();

  const totals = [
    ["SUBTOTAL", "$18.70"],
    ["CA TAX 8.5%", "$1.59"],
    ["TOTAL DUE", "$20.29"],
  ];
  y = 420;
  for (let i = 0; i < totals.length; i++) {
    ctx.font = i === 2 ? "700 24px monospace" : "600 20px monospace";
    ctx.textAlign = "left";
    ctx.fillText(totals[i][0], 158, y);
    ctx.textAlign = "right";
    ctx.fillText(totals[i][1], 602, y);
    y += 46;
  }

  ctx.textAlign = "center";
  ctx.font = "600 18px monospace";
  ctx.fillText("VISA CONTACTLESS 4821 · AUTH 884120", 380, 568);
}

function paintCommercialInvoiceScene(canvas) {
  const w = 900;
  const h = 620;
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });

  ctx.fillStyle = "rgb(249, 248, 244)";
  ctx.fillRect(0, 0, w, h);
  ctx.strokeStyle = "rgb(210, 204, 194)";
  ctx.lineWidth = 2;
  ctx.strokeRect(24, 24, w - 48, h - 48);

  ctx.fillStyle = "rgb(24, 28, 38)";
  ctx.textBaseline = "middle";
  ctx.textAlign = "left";
  ctx.font = "700 32px sans-serif";
  ctx.fillText("COMMERCIAL INVOICE", 56, 74);

  ctx.textAlign = "right";
  ctx.font = "700 22px monospace";
  ctx.fillText("INV-2026-0841", 844, 74);

  ctx.textAlign = "left";
  ctx.font = "600 19px sans-serif";
  ctx.fillText("BILL TO: NORTHSTAR LOGISTICS LTD", 56, 134);
  ctx.fillText("PO NUMBER: PO-77219", 56, 170);
  ctx.textAlign = "right";
  ctx.fillText("ISSUE DATE: 2026-12-01", 844, 134);
  ctx.fillText("DUE DATE: 2026-12-31", 844, 170);

  // Table header band
  ctx.fillStyle = "rgb(235, 232, 224)";
  ctx.fillRect(52, 212, 796, 44);
  ctx.fillStyle = "rgb(24, 28, 38)";
  ctx.font = "700 18px monospace";
  ctx.textAlign = "left";
  ctx.fillText("SKU", 66, 234);
  ctx.fillText("DESCRIPTION", 206, 234);
  ctx.textAlign = "right";
  ctx.fillText("QTY", 648, 234);
  ctx.fillText("AMOUNT", 832, 234);

  const rows = [
    ["NS-401", "BARCODE THERMAL LABELS", "12", "$480.00"],
    ["NS-812", "OPTICAL SCANNER DOCK", "4", "$760.00"],
    ["NS-990", "PALLET FREIGHT KIT", "2", "$460.00"],
  ];
  let y = 288;
  ctx.font = "500 19px monospace";
  for (const r of rows) {
    ctx.textAlign = "left";
    ctx.fillText(r[0], 66, y);
    ctx.fillText(r[1], 206, y);
    ctx.textAlign = "right";
    ctx.fillText(r[2], 648, y);
    ctx.fillText(r[3], 832, y);
    ctx.strokeStyle = "rgb(220, 215, 206)";
    ctx.beginPath();
    ctx.moveTo(52, y + 26);
    ctx.lineTo(848, y + 26);
    ctx.stroke();
    y += 58;
  }

  ctx.textAlign = "right";
  ctx.font = "600 20px monospace";
  ctx.fillText("SUBTOTAL: $1,700.00", 832, 474);
  ctx.fillText("FREIGHT: $140.00", 832, 512);
  ctx.font = "700 26px monospace";
  ctx.fillText("AMOUNT DUE: $1,840.00", 832, 558);
}

function paintParkingPlatesScene(canvas) {
  const w = 920;
  const h = 580;
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });

  ctx.fillStyle = "rgb(66, 72, 82)";
  ctx.fillRect(0, 0, w, h);

  // Overhead parking garage beam sign
  ctx.fillStyle = "rgb(24, 58, 122)";
  ctx.fillRect(58, 34, 804, 86);
  ctx.strokeStyle = "rgb(244, 246, 250)";
  ctx.lineWidth = 3;
  ctx.strokeRect(66, 42, 788, 70);
  ctx.fillStyle = "rgb(255, 255, 255)";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.font = "700 32px sans-serif";
  ctx.fillText("LEVEL 2 · EV CHARGING ONLY", 460, 78);

  // Three distinct license plates in crisp stalls
  const plates = [
    { x: 66, y: 186, bg: "rgb(248, 250, 252)", bar: "rgb(36, 78, 162)", top: "CALIFORNIA", text: "8KLP 209" },
    { x: 344, y: 186, bg: "rgb(252, 224, 68)", bar: "rgb(26, 62, 138)", top: "UNITED KINGDOM", text: "LDN 64K" },
    { x: 622, y: 186, bg: "rgb(248, 250, 252)", bar: "rgb(30, 64, 152)", top: "DEUTSCHLAND", text: "B-MW 4021" },
  ];
  for (const p of plates) {
    ctx.fillStyle = "rgb(34, 38, 46)";
    ctx.fillRect(p.x - 10, p.y - 10, 252, 146);
    ctx.fillStyle = p.bg;
    ctx.fillRect(p.x, p.y, 232, 126);
    ctx.fillStyle = p.bar;
    ctx.fillRect(p.x, p.y, 232, 32);
    ctx.fillStyle = "rgb(255, 255, 255)";
    ctx.font = "700 15px sans-serif";
    ctx.fillText(p.top, p.x + 116, p.y + 17);
    ctx.fillStyle = "rgb(18, 22, 28)";
    ctx.font = "700 34px monospace";
    ctx.fillText(p.text, p.x + 116, p.y + 82);
  }

  // Painted pillar markers below
  const bays = [
    { x: 182, label: "BAY 04" },
    { x: 460, label: "ZONE 2A" },
    { x: 738, label: "MAX 2.1M" },
  ];
  for (const bay of bays) {
    ctx.fillStyle = "rgb(245, 206, 62)";
    ctx.fillRect(bay.x - 102, 412, 204, 72);
    ctx.fillStyle = "rgb(20, 24, 30)";
    ctx.font = "700 30px sans-serif";
    ctx.fillText(bay.label, bay.x, 450);
  }
}

export function renderProceduralScene(id, canvas = document.createElement("canvas")) {
  if (id === "thermal-receipt") paintThermalReceiptScene(canvas);
  else if (id === "commercial-invoice") paintCommercialInvoiceScene(canvas);
  else if (id === "parking-plates") paintParkingPlatesScene(canvas);
  else paintStreetSignsScene(canvas);
  return canvas;
}

export function createProceduralThumbUrl(id) {
  const full = renderProceduralScene(id);
  const thumb = document.createElement("canvas");
  thumb.width = 160;
  thumb.height = 100;
  thumb.getContext("2d").drawImage(full, 0, 0, 160, 100);
  return thumb.toDataURL("image/png");
}

// ── Wild 5-Regime Stress Suite Scene & Ground-Truth Box Generators ────────────

function measureTextBox(ctx, text, x, y, fontSize, align = "left") {
  const m = ctx.measureText(text);
  const w = Math.max(10, m.width);
  let x0 = x;
  if (align === "center") x0 = x - w / 2;
  else if (align === "right") x0 = x - w;
  const padX = Math.max(3, fontSize * 0.16);
  const padY = Math.max(2, fontSize * 0.22);
  return {
    x0: Math.round(x0 - padX),
    y0: Math.round(y - fontSize * 0.56 - padY),
    x1: Math.round(x0 + w + padX),
    y1: Math.round(y + fontSize * 0.56 + padY),
  };
}

function rotatedRectAabb(cx, cy, w, h, angleRad) {
  const hw = w / 2;
  const hh = h / 2;
  const cos = Math.cos(angleRad);
  const sin = Math.sin(angleRad);
  const corners = [
    [-hw, -hh],
    [hw, -hh],
    [hw, hh],
    [-hw, hh],
  ].map(([dx, dy]) => ({
    x: cx + dx * cos - dy * sin,
    y: cy + dx * sin + dy * cos,
  }));
  let x0 = Infinity;
  let y0 = Infinity;
  let x1 = -Infinity;
  let y1 = -Infinity;
  for (const c of corners) {
    if (c.x < x0) x0 = c.x;
    if (c.x > x1) x1 = c.x;
    if (c.y < y0) y0 = c.y;
    if (c.y > y1) y1 = c.y;
  }
  return {
    x0: Math.round(x0),
    y0: Math.round(y0),
    x1: Math.round(x1),
    y1: Math.round(y1),
  };
}

export function renderWildRegimeScene(regimeId, canvas = document.createElement("canvas")) {
  const regime = WILD_REGIMES.find((r) => r.id === regimeId) || WILD_REGIMES[0];
  const w = regime.width;
  const h = regime.height;
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  const groundTruthBoxes = [];

  if (regime.id === "tiny-8px") {
    ctx.fillStyle = "rgb(252, 251, 247)";
    ctx.fillRect(0, 0, w, h);
    ctx.strokeStyle = "rgb(214, 210, 202)";
    ctx.lineWidth = 2;
    ctx.strokeRect(24, 24, w - 48, h - 48);

    // Clear 14px title + 8 micro-scale 8px-9px fine-print lines
    ctx.fillStyle = "rgb(22, 24, 28)";
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.font = "700 18px sans-serif";
    const hdr = "COMPLIANCE MICRO-LABEL SPECIFICATION (8PX BODY)";
    ctx.fillText(hdr, 56, 66);
    groundTruthBoxes.push({ label: hdr, box: measureTextBox(ctx, hdr, 56, 66, 18, "left") });

    const lines = [
      "LOT 2026-Q4-8841  SERIAL SN-90412-AX  TEMP RANGE -20C TO +65C",
      "INPUT 5V DC 2.4A  FCC ID 2AX9-OCRV6  CONFORMS TO UL STD 62368",
      "CALIBRATION DATE 2026-11-18  OPERATOR ID 0419  PASS VERIFIED",
      "KEEP DRY  DO NOT INCINERATE  RECYCLE ELECTRONIC ASSEMBLY ONLY",
      "BATCH HASH A95A01E4  CHECKSUM OK  FIRMWARE REV 6.0.4-SMALL",
      "MANUFACTURED FOR NORTHSTAR INSTRUMENTS  SAN MATEO CA 94401",
      "INSPECTION NOTE: DBNET STRIDE-4 FEATURE MAP RESOLUTION TEST",
      "WARRANTY VOID IF TAMPER SEAL BROKEN  REF DOC ISO-19005-2B",
    ];
    let y = 128;
    for (const line of lines) {
      ctx.font = "700 9px monospace";
      ctx.fillText(line, 56, y);
      groundTruthBoxes.push({ label: line, box: measureTextBox(ctx, line, 56, y, 9, "left") });
      y += 46;
    }
  } else if (regime.id === "skewed-18") {
    const sky = ctx.createLinearGradient(0, 0, 0, h);
    sky.addColorStop(0, "rgb(186, 208, 228)");
    sky.addColorStop(1, "rgb(228, 232, 236)");
    ctx.fillStyle = sky;
    ctx.fillRect(0, 0, w, h);

    const deg = 18;
    const rad = (deg * Math.PI) / 180;
    const signs = [
      { cx: 300, cy: 140, text: "EXIT 18A DOWNTOWN", bg: "rgb(16, 108, 66)", fg: "rgb(255, 255, 255)", fs: 28 },
      { cx: 615, cy: 175, text: "TERMINAL B GATES", bg: "rgb(26, 66, 138)", fg: "rgb(255, 255, 255)", fs: 26 },
      { cx: 285, cy: 295, text: "PLATFORM 4 SOUTH", bg: "rgb(248, 248, 244)", fg: "rgb(20, 24, 30)", fs: 26 },
      { cx: 625, cy: 335, text: "PARKING GARAGE P2", bg: "rgb(245, 206, 62)", fg: "rgb(20, 24, 30)", fs: 25 },
      { cx: 450, cy: 448, text: "AIRPORT EXPRESS 5 MIN", bg: "rgb(182, 34, 34)", fg: "rgb(255, 255, 255)", fs: 26 },
    ];
    for (const s of signs) {
      ctx.font = `700 ${s.fs}px sans-serif`;
      const tw = ctx.measureText(s.text).width;
      const bw = tw + 34;
      const bh = s.fs + 24;
      ctx.save();
      ctx.translate(s.cx, s.cy);
      ctx.rotate(rad);
      ctx.fillStyle = s.bg;
      ctx.fillRect(-bw / 2, -bh / 2, bw, bh);
      ctx.strokeStyle = s.fg;
      ctx.lineWidth = 2.5;
      ctx.strokeRect(-bw / 2 + 4, -bh / 2 + 4, bw - 8, bh - 8);
      ctx.fillStyle = s.fg;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(s.text, 0, 1);
      ctx.restore();
      groundTruthBoxes.push({
        label: s.text,
        box: rotatedRectAabb(s.cx, s.cy, tw + 10, s.fs + 8, rad),
      });
    }
  } else if (regime.id === "low-contrast") {
    // Mottled warm thermal receipt stock with low-contrast faded thermal ink
    ctx.fillStyle = "rgb(232, 227, 215)";
    ctx.fillRect(0, 0, w, h);
    for (let band = 0; band < h; band += 28) {
      ctx.fillStyle = band % 56 === 0 ? "rgba(214, 208, 194, 0.45)" : "rgba(244, 240, 232, 0.35)";
      ctx.fillRect(150, band, 600, 14);
    }
    ctx.fillStyle = "rgba(238, 234, 224, 0.85)";
    ctx.fillRect(160, 24, 580, 492);
    ctx.strokeStyle = "rgb(212, 206, 194)";
    ctx.strokeRect(160, 24, 580, 492);

    // Low-contrast faded thermal ink (~18-22% luminance delta)
    ctx.fillStyle = "rgb(184, 180, 170)";
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    const lines = [
      { text: "CORNER MARKET RECEIPT #904", fs: 24, y: 74 },
      { text: "DATE 2026-12-01  REG 04", fs: 20, y: 132 },
      { text: "SOURDOUGH LOAF        $6.40", fs: 20, y: 192 },
      { text: "ORGANIC OAT MILK      $4.95", fs: 20, y: 248 },
      { text: "ROASTED ALMONDS       $7.80", fs: 20, y: 304 },
      { text: "SUBTOTAL             $19.15", fs: 21, y: 368 },
      { text: "TOTAL PAID           $20.78", fs: 23, y: 424 },
      { text: "CARD **** 1904  APPROVED", fs: 19, y: 478 },
    ];
    for (const l of lines) {
      ctx.font = `700 ${l.fs}px monospace`;
      ctx.fillText(l.text, 206, l.y);
      groundTruthBoxes.push({ label: l.text, box: measureTextBox(ctx, l.text, 206, l.y, l.fs, "left") });
    }
  } else if (regime.id === "motion-blur") {
    // Crisp high-contrast street signs + plates, then horizontally motion-blurred
    ctx.fillStyle = "rgb(92, 100, 112)";
    ctx.fillRect(0, 0, w, h);

    const panels = [
      { x: 96, y: 66, w: 310, h: 74, bg: "rgb(18, 108, 66)", fg: "rgb(255, 255, 255)", text: "OAK AVE NORTH", fs: 28 },
      { x: 492, y: 66, w: 310, h: 74, bg: "rgb(26, 66, 138)", fg: "rgb(255, 255, 255)", text: "EXIT 42B WEST", fs: 28 },
      { x: 96, y: 214, w: 310, h: 74, bg: "rgb(248, 250, 252)", fg: "rgb(18, 22, 28)", text: "7TRK 492", fs: 34 },
      { x: 492, y: 214, w: 310, h: 74, bg: "rgb(250, 222, 72)", fg: "rgb(18, 22, 28)", text: "LDN 64K", fs: 34 },
      { x: 96, y: 366, w: 310, h: 74, bg: "rgb(248, 250, 252)", fg: "rgb(18, 22, 28)", text: "SPEED LIMIT 35", fs: 26 },
      { x: 492, y: 366, w: 310, h: 74, bg: "rgb(186, 32, 32)", fg: "rgb(255, 255, 255)", text: "BUS LANE ONLY", fs: 26 },
    ];
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    for (const p of panels) {
      ctx.fillStyle = p.bg;
      ctx.fillRect(p.x, p.y, p.w, p.h);
      ctx.fillStyle = p.fg;
      ctx.font = `700 ${p.fs}px monospace`;
      ctx.fillText(p.text, p.x + p.w / 2, p.y + p.h / 2 + 1);
      groundTruthBoxes.push({
        label: p.text,
        box: measureTextBox(ctx, p.text, p.x + p.w / 2, p.y + p.h / 2 + 1, p.fs, "center"),
      });
    }

    const imgData = ctx.getImageData(0, 0, w, h);
    const blurred = applyHorizontalMotionBlurRgba(imgData.data, w, h, 7);
    ctx.putImageData(new ImageData(blurred, w, h), 0, 0);
  } else {
    // dense-table: 4 columns x 7 rows compact financial ledger
    ctx.fillStyle = "rgb(252, 251, 247)";
    ctx.fillRect(0, 0, w, h);
    const left = 46;
    const top = 46;
    const colW = [196, 248, 178, 186];
    const rowH = 62;
    const rows = [
      ["TICKER", "INSTRUMENT", "VOLUME", "CHANGE"],
      ["NS-101", "NORTHSTAR BOND", "14,820", "+1.42%"],
      ["HB-204", "HARBOR EQUITY", "8,940", "-0.65%"],
      ["MT-318", "METRO TRANSIT", "22,410", "+2.18%"],
      ["PK-409", "PACIFIC SOLAR", "19,305", "+0.94%"],
      ["GL-512", "GLOBAL FREIGHT", "11,275", "-1.12%"],
      ["VX-620", "VERTEX OPTICS", "31,040", "+3.05%"],
    ];

    for (let r = 0; r < rows.length; r++) {
      const y = top + r * rowH;
      if (r === 0) {
        ctx.fillStyle = "rgb(235, 232, 224)";
        ctx.fillRect(left, y, colW.reduce((a, b) => a + b, 0), rowH);
      }
      let cx = left;
      for (let c = 0; c < 4; c++) {
        ctx.strokeStyle = "rgb(198, 193, 184)";
        ctx.lineWidth = 1.5;
        ctx.strokeRect(cx, y, colW[c], rowH);

        ctx.fillStyle = "rgb(22, 25, 30)";
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        const fs = r === 0 ? 18 : 17;
        ctx.font = r === 0 ? `700 ${fs}px monospace` : `600 ${fs}px monospace`;
        const tx = cx + 16;
        const ty = y + rowH / 2;
        ctx.fillText(rows[r][c], tx, ty);
        groundTruthBoxes.push({
          label: rows[r][c],
          box: measureTextBox(ctx, rows[r][c], tx, ty, fs, "left"),
        });
        cx += colW[c];
      }
    }
  }

  return { canvas, width: w, height: h, groundTruthBoxes, regime };
}

// ── Interactive DBNet Overlay, Heatmap & Ablation Chart Renderers ─────────────

export function renderDetectionOverlay(
  canvas,
  sourceCanvas,
  {
    boxes = [],
    probMap = null,
    nw = 0,
    nh = 0,
    thresh = DET_DEFAULT_THRESH,
    mode = "polygons",
    selectedIndex = null,
    groundTruthBoxes = null,
    recognizedByIndex = null,
  } = {},
) {
  const w = sourceCanvas.width;
  const h = sourceCanvas.height;
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d");
  const theme = readThemeColors();

  if (mode === "heatmap-only" && probMap && nw && nh) {
    const heat = document.createElement("canvas");
    heat.width = nw;
    heat.height = nh;
    const hctx = heat.getContext("2d");
    const rgba = buildProbHeatmapRgba(probMap, nw, nh, thresh);
    hctx.putImageData(new ImageData(rgba, nw, nh), 0, 0);
    ctx.drawImage(heat, 0, 0, w, h);
  } else {
    ctx.drawImage(sourceCanvas, 0, 0, w, h);
    if (mode === "heatmap-blend" && probMap && nw && nh) {
      const heat = document.createElement("canvas");
      heat.width = nw;
      heat.height = nh;
      const hctx = heat.getContext("2d");
      const rgba = buildProbHeatmapRgba(probMap, nw, nh, thresh);
      hctx.putImageData(new ImageData(rgba, nw, nh), 0, 0);
      ctx.save();
      ctx.globalAlpha = 0.62;
      ctx.drawImage(heat, 0, 0, w, h);
      ctx.restore();
    }
  }

  // Optional Wild ground-truth boxes drawn first in muted warn outline
  if (Array.isArray(groundTruthBoxes) && groundTruthBoxes.length) {
    ctx.save();
    ctx.strokeStyle = theme.warn;
    ctx.lineWidth = 2;
    ctx.setLineDash([6, 4]);
    for (const gt of groundTruthBoxes) {
      const b = gt.box || gt;
      ctx.strokeRect(b.x0, b.y0, b.x1 - b.x0, b.y1 - b.y0);
    }
    ctx.restore();
  }

  // Draw live DBNet oriented polygons
  if (mode !== "heatmap-only") {
    for (const b of boxes) {
      const isSel = selectedIndex != null && b.index === selectedIndex;
      const pts = b.points || [];
      if (pts.length < 4) continue;
      ctx.save();
      ctx.beginPath();
      ctx.moveTo(pts[0].x, pts[0].y);
      for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i].x, pts[i].y);
      ctx.closePath();
      ctx.fillStyle = isSel ? "rgba(63, 53, 232, 0.24)" : "rgba(63, 53, 232, 0.11)";
      ctx.fill();
      ctx.strokeStyle = isSel ? theme.good : theme.accent;
      ctx.lineWidth = isSel ? 3.2 : 2.2;
      ctx.stroke();

      // Crisp corner badge with box index (and optional Stage 2 recognized text)
      const rec = recognizedByIndex?.get?.(b.index);
      const tag = rec && rec.text ? `${b.index}: ${rec.text.slice(0, 22)}` : `#${b.index}`;
      ctx.font = "700 12px monospace";
      const tw = ctx.measureText(tag).width + 10;
      const bx = clamp(b.box.x0, 0, Math.max(0, w - tw));
      const by = b.box.y0 >= 19 ? b.box.y0 - 18 : b.box.y1 + 2;
      ctx.fillStyle = isSel ? theme.good : theme.accent;
      ctx.fillRect(bx, by, tw, 17);
      ctx.fillStyle = theme.accentInk;
      ctx.textBaseline = "middle";
      ctx.textAlign = "left";
      ctx.fillText(tag, bx + 5, by + 9);
      ctx.restore();
    }
  }
}

export function renderHeatmapCanvas(canvas, probMap, nw, nh, thresh = DET_DEFAULT_THRESH) {
  const ctx = canvas.getContext("2d");
  const theme = readThemeColors();
  if (!probMap || !nw || !nh) {
    ctx.fillStyle = theme.bgSecondary;
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    return;
  }
  const scratch = document.createElement("canvas");
  scratch.width = nw;
  scratch.height = nh;
  const rgba = buildProbHeatmapRgba(probMap, nw, nh, thresh);
  scratch.getContext("2d").putImageData(new ImageData(rgba, nw, nh), 0, 0);
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(scratch, 0, 0, canvas.width, canvas.height);
}

/** Hit-test click coordinates on the detection overlay canvas against oriented boxes. */
export function hitTestDetectionBox(boxes, x, y) {
  for (let i = boxes.length - 1; i >= 0; i--) {
    const b = boxes[i];
    if (x >= b.box.x0 && x <= b.box.x1 && y >= b.box.y0 && y <= b.box.y1) {
      return b;
    }
  }
  return null;
}

/** Render Basics SVG ablation chart (Detected Boxes & Raw Components vs Threshold 0.2..0.7). */
export function renderAblationChartSvg(svgEl, thresholdRows = [], activeThresh = 0.2) {
  const el = (tag, attrs = {}, text = null) => {
    const node = document.createElementNS(SVG_NS, tag);
    for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, String(v));
    if (text != null) node.textContent = text;
    return node;
  };

  svgEl.replaceChildren();
  const W = 680;
  const H = 240;
  const padL = 48;
  const padR = 24;
  const padT = 22;
  const padB = 38;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  svgEl.append(el("rect", { x: 0, y: 0, width: W, height: H, class: "det-chart-bg" }));
  if (!thresholdRows.length) return;

  const maxCount = Math.max(
    4,
    ...thresholdRows.map((r) => Math.max(r.rawComponentCount, r.boxCount)),
  );
  const xAt = (i) =>
    thresholdRows.length > 1 ? padL + (i / (thresholdRows.length - 1)) * plotW : padL + plotW / 2;
  const yAt = (v) => padT + plotH - (v / maxCount) * plotH;

  // Horizontal grid lines
  for (let s = 0; s <= 4; s++) {
    const val = Math.round((maxCount * s) / 4);
    const y = yAt(val);
    svgEl.append(el("line", { x1: padL, y1: y, x2: W - padR, y2: y, class: "det-chart-grid" }));
    svgEl.append(
      el("text", { x: padL - 8, y: y + 4, "text-anchor": "end", class: "det-chart-label" }, String(val)),
    );
  }

  // Raw connected components polyline (warn)
  const rawPts = thresholdRows.map((r, i) => `${xAt(i).toFixed(1)},${yAt(r.rawComponentCount).toFixed(1)}`).join(" ");
  svgEl.append(el("polyline", { points: rawPts, class: "det-chart-line-raw" }));

  // Filtered DBNet boxes polyline (accent)
  const boxPts = thresholdRows.map((r, i) => `${xAt(i).toFixed(1)},${yAt(r.boxCount).toFixed(1)}`).join(" ");
  svgEl.append(el("polyline", { points: boxPts, class: "det-chart-line-box" }));

  // Data points & X-axis labels
  thresholdRows.forEach((r, i) => {
    const x = xAt(i);
    const isActive = Math.abs(r.thresh - activeThresh) < 0.03;
    if (isActive) {
      svgEl.append(el("line", { x1: x, y1: padT, x2: x, y2: padT + plotH, class: "det-chart-active" }));
    }
    svgEl.append(el("circle", { cx: x, cy: yAt(r.rawComponentCount), r: isActive ? 5.5 : 4, class: "det-chart-dot-raw" }));
    svgEl.append(el("circle", { cx: x, cy: yAt(r.boxCount), r: isActive ? 6 : 4.5, class: "det-chart-dot-box" }));
    svgEl.append(
      el("text", { x, y: H - 12, "text-anchor": "middle", class: "det-chart-label" }, `t=${r.thresh.toFixed(1)}`),
    );
  });
}

// ── Image Loading, Upload Validation, Drop/Paste & Tracked Exports ────────────

export function loadImageElement(src, fallbackSrc = null) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.decoding = "async";
    img.onload = () => resolve(img);
    img.onerror = () => {
      if (fallbackSrc && fallbackSrc !== src) {
        loadImageElement(fallbackSrc, null).then(resolve, reject);
      } else {
        reject(new Error(`Could not decode image: ${src}`));
      }
    };
    img.src = src;
  });
}

export function imageToCanvas(img, maxSide = 1280) {
  const origW = img.naturalWidth || img.width;
  const origH = img.naturalHeight || img.height;
  validateImageDimensions(origW, origH);
  const scale = Math.min(maxSide / Math.max(origW, origH), 1);
  const w = Math.max(8, Math.round(origW * scale));
  const h = Math.max(8, Math.round(origH * scale));
  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  canvas.getContext("2d", { willReadFrequently: true }).drawImage(img, 0, 0, w, h);
  return { canvas, width: w, height: h, origWidth: origW, origHeight: origH };
}

export async function loadPresetToCanvas(preset, depthFromRoot = 2) {
  if (preset.kind === "procedural") {
    const canvas = renderProceduralScene(preset.id);
    return {
      canvas,
      width: canvas.width,
      height: canvas.height,
      origWidth: canvas.width,
      origHeight: canvas.height,
    };
  }
  const src = resolveMediaUrl(preset.file, depthFromRoot);
  const fallback = preset.fallbackFile ? resolveMediaUrl(preset.fallbackFile, depthFromRoot) : null;
  const img = await loadImageElement(src, fallback);
  return imageToCanvas(img, 1280);
}

export async function loadUploadedImageFile(file) {
  if (!file) throw new Error("No file selected.");
  if (file.size === 0) throw new Error(`"${file.name || "File"}" is empty (0 bytes).`);
  if (file.size > MAX_UPLOAD_BYTES) {
    throw new Error(
      `"${file.name}" is ${(file.size / 1e6).toFixed(1)} MB — exceeds the ${Math.round(MAX_UPLOAD_BYTES / 1e6)} MB local limit.`,
    );
  }
  const type = String(file.type || "").toLowerCase();
  const ext = String(file.name || "").toLowerCase();
  const looksImage =
    type.startsWith("image/") || /\.(?:png|jpe?g|webp|gif|bmp|avif|svg)$/i.test(ext);
  if (!looksImage) {
    throw new Error(
      `Unsupported file "${file.name || "upload"}" (${file.type || "unknown type"}). Please upload a PNG, JPEG, WebP, or AVIF image.`,
    );
  }
  const url = URL.createObjectURL(file);
  try {
    const img = await loadImageElement(url);
    const bundle = imageToCanvas(img, 1280);
    return { ...bundle, name: file.name || "uploaded-image" };
  } catch {
    throw new Error(
      `Could not decode "${file.name || "file"}" as a valid image. Select a preset or try another image file.`,
    );
  } finally {
    URL.revokeObjectURL(url);
  }
}

export function wireImageDropAndPaste({ dropZone, fileInput, multiple = false, onFiles }) {
  if (fileInput) {
    fileInput.addEventListener("change", () => {
      const files = Array.from(fileInput.files || []);
      fileInput.value = "";
      if (files.length) onFiles(multiple ? files : [files[0]]);
    });
  }
  if (dropZone) {
    const stop = (e) => {
      e.preventDefault();
      e.stopPropagation();
    };
    dropZone.addEventListener("dragenter", (e) => {
      stop(e);
      dropZone.classList.add("is-dragover");
    });
    dropZone.addEventListener("dragover", (e) => {
      stop(e);
      dropZone.classList.add("is-dragover");
    });
    dropZone.addEventListener("dragleave", (e) => {
      stop(e);
      dropZone.classList.remove("is-dragover");
    });
    dropZone.addEventListener("drop", (e) => {
      stop(e);
      dropZone.classList.remove("is-dragover");
      const files = Array.from(e.dataTransfer?.files || []);
      if (files.length) onFiles(multiple ? files : [files[0]]);
    });
  }
  window.addEventListener("paste", (e) => {
    const items = Array.from(e.clipboardData?.items || []);
    const files = items
      .filter((it) => it.kind === "file" && it.type.startsWith("image/"))
      .map((it) => it.getAsFile())
      .filter(Boolean);
    if (files.length) onFiles(multiple ? files : [files[0]]);
  });
}

const pendingBlobUrls = new Set();
export function exportTextFile(text, filename, mimeType = "text/plain;charset=utf-8") {
  const blob = new Blob([text], { type: mimeType });
  const url = URL.createObjectURL(blob);
  pendingBlobUrls.add(url);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => {
    URL.revokeObjectURL(url);
    pendingBlobUrls.delete(url);
  }, 15_000);
  return blob.size;
}

export function revokePendingDownloads() {
  for (const url of pendingBlobUrls) {
    try {
      URL.revokeObjectURL(url);
    } catch {
      // Ignore cleanup error
    }
  }
  pendingBlobUrls.clear();
}

export { DET_DEFAULT_BOX_THRESH, DET_DEFAULT_LIMIT, DET_DEFAULT_THRESH, DET_DEFAULT_UNCLIP_RATIO };
