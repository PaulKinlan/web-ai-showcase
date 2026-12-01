// Frontend FIFO Web Worker clients (Qwen3.5-0.8B WebGPU + reused PP-OCRv5 Mobile CPU WASM),
// procedural Canvas 2D document/chart/diagram generators (zero new raster binaries), zero-person
// media/assets loader, ViT patch-grid / occlusion / OCR overlay renderers, drag-drop & paste
// wiring, and tracked Blob downloads.
//
// DOM-only node construction (no HTML string sinks), zero raw hex colors, strict FIFO worker queues,
// err.isDisposed = true on dispose.

import {
  computeBoundedDimensions,
  DEFAULT_MAX_IMAGE_EDGE,
  PP_OCR_SIZE_MB,
  Q4F16_SIZE_MB,
  SCENE_CATALOG,
  validateImageDimensions,
  VISION_STRIDE_PX,
} from "./qwen35-core.mjs";

const QWEN35_WORKER_URL = new URL("./worker.js", import.meta.url);
const PP_OCR_WORKER_URL = new URL("../pp-ocrv5-mobile/worker.js", import.meta.url);

function makeDisposeError(reason) {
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

// ── Shared FIFO Worker Client Base ───────────────────────────────────────────

class FifoWorkerClient {
  constructor({ workerFactory = null, url, name }) {
    this._workerFactory = workerFactory;
    this._url = url;
    this._name = name;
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
      if (sendDispose) {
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
    if (this.ready && this.worker) return Promise.resolve(this._info());
    const worker = this._ensureWorker();
    if (this._loadWaiters.length > 0) {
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

  _enqueue(payload, transfer = [], extraMeta = {}) {
    return new Promise((resolve, reject) => {
      this._queue.push({ id: payload.id, payload, transfer, resolve, reject, ...extraMeta });
      this._pumpQueue();
    });
  }

  dispose(reason = `${this._name} disposed`) {
    this._teardownWorker(makeDisposeError(reason), { sendDispose: true });
  }
}

// ── Qwen35Engine (./worker.js) ───────────────────────────────────────────────

export class Qwen35Engine extends FifoWorkerClient {
  constructor({ workerFactory = null } = {}) {
    super({ workerFactory, url: QWEN35_WORKER_URL, name: "Qwen3.5-0.8B" });
    this.device = "webgpu";
    this.dtype = "q4f16";
    this.dtypeLabel = "q4f16 (WebGPU)";
    this.hasF16 = true;
    this.sizeMB = Q4F16_SIZE_MB;
    this.sessions = [];
  }

  _info() {
    return {
      device: this.device,
      dtype: this.dtype,
      dtypeLabel: this.dtypeLabel,
      hasF16: this.hasF16,
      sizeMB: this.sizeMB,
      sessions: this.sessions,
    };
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
        this.device = msg.device || "webgpu";
        this.dtype = msg.dtype || "q4f16";
        this.dtypeLabel = msg.dtypeLabel || `${this.dtype} (WebGPU)`;
        this.hasF16 = msg.hasF16 ?? true;
        this.sizeMB = msg.sizeMB ?? Q4F16_SIZE_MB;
        this.sessions = Array.isArray(msg.sessions) ? msg.sessions : [];
        this._resolveReady(this._info());
        break;
      case "prefill": {
        const job = this._pending.get(msg.id);
        job?.onPrefill?.(msg);
        break;
      }
      case "token": {
        const job = this._pending.get(msg.id);
        job?.onToken?.(msg);
        break;
      }
      case "result":
        if (msg.id == null) return;
        this._settle(msg.id, (job) => job.resolve(msg));
        break;
      case "error":
        this._handleError(msg);
        break;
      default:
        break;
    }
  }

  generate(
    {
      messages,
      rgbaBuffer = null,
      width = 0,
      height = 0,
      enableThinking = false,
      maxNewTokens = 192,
      repetitionPenalty = 1.15,
      doSample = false,
      temperature = 0.6,
      topP = 0.95,
      topK = 20,
    },
    { onPrefill = null, onToken = null } = {},
  ) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Qwen3.5-0.8B is not initialised yet."));
    }
    if (!Array.isArray(messages) || messages.length === 0) {
      return Promise.reject(new Error("generate() requires a non-empty messages array."));
    }
    const id = ++this._id;
    const payload = {
      type: "generate",
      id,
      messages,
      enableThinking: Boolean(enableThinking),
      maxNewTokens,
      repetitionPenalty,
      doSample: Boolean(doSample),
      temperature,
      topP,
      topK,
    };
    const transfer = [];
    if (rgbaBuffer) {
      const buf = rgbaBuffer instanceof ArrayBuffer
        ? rgbaBuffer
        : rgbaBuffer.buffer.slice(rgbaBuffer.byteOffset, rgbaBuffer.byteOffset + rgbaBuffer.byteLength);
      payload.rgbaBuffer = buf;
      payload.width = width;
      payload.height = height;
      transfer.push(buf);
    }
    const promise = this._enqueue(payload, transfer, { onPrefill, onToken });
    promise.runId = id;
    return promise;
  }

  stop(id = null) {
    if (!this.worker) return;
    try {
      this.worker.postMessage({ type: "stop", id: id ?? this._inFlight });
    } catch { /* ignore */ }
  }
}

// ── PpOcrStageClient (../pp-ocrv5-mobile/worker.js) ──────────────────────────

export class PpOcrStageClient extends FifoWorkerClient {
  constructor({ workerFactory = null } = {}) {
    super({ workerFactory, url: PP_OCR_WORKER_URL, name: "PP-OCRv5 Mobile" });
    this.device = "wasm";
    this.dtype = "fp32";
    this.sizeMB = PP_OCR_SIZE_MB;
    this.dictSize = 18383;
  }

  _info() {
    return {
      device: this.device,
      dtype: this.dtype,
      sizeMB: this.sizeMB,
      dictSize: this.dictSize,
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
        if (msg.dictSize) this.dictSize = msg.dictSize;
        this._resolveReady(this._info());
        break;
      case "result":
        if (msg.id == null) return;
        this._settle(msg.id, (job) => job.resolve(msg));
        break;
      case "error":
        this._handleError(msg);
        break;
      default:
        break;
    }
  }

  recognize(bitmap, opts = {}) {
    if (!this.worker || !this.ready) {
      bitmap?.close?.();
      return Promise.reject(new Error("PP-OCRv5 Mobile is not initialised yet."));
    }
    const id = ++this._id;
    return this._enqueue({ type: "run", id, bitmap, opts }, bitmap ? [bitmap] : []);
  }
}

// ── Procedural Canvas 2D Plates (Zero Raster Files, Zero Raw Hex) ────────────

export function renderProceduralPlate(id) {
  const c = document.createElement("canvas");
  if (id === "coffee-receipt") {
    c.width = 560;
    c.height = 560;
    const ctx = c.getContext("2d");
    ctx.fillStyle = "rgb(250, 247, 240)";
    ctx.fillRect(0, 0, c.width, c.height);
    ctx.strokeStyle = "rgb(206, 198, 184)";
    ctx.lineWidth = 2;
    ctx.strokeRect(20, 18, c.width - 40, c.height - 36);

    ctx.fillStyle = "rgb(25, 24, 22)";
    ctx.font = "700 26px system-ui, -apple-system, sans-serif";
    ctx.fillText("NORTHSIDE COFFEE ROASTERS", 50, 72);

    ctx.fillStyle = "rgb(54, 51, 46)";
    ctx.font = "500 20px ui-monospace, Menlo, monospace";
    ctx.fillText("Date: 2026-11-27  09:42", 50, 114);
    ctx.fillText("Order #4821  Table 7", 50, 148);

    ctx.strokeStyle = "rgb(156, 149, 137)";
    ctx.beginPath();
    ctx.moveTo(48, 170);
    ctx.lineTo(512, 170);
    ctx.stroke();

    ctx.fillStyle = "rgb(25, 24, 22)";
    ctx.font = "600 22px ui-monospace, Menlo, monospace";
    ctx.fillText("Double Espresso        $4.20", 50, 214);
    ctx.fillText("Almond Croissant       $4.75", 50, 256);
    ctx.fillText("Oat Flat White         $5.40", 50, 298);

    ctx.strokeStyle = "rgb(156, 149, 137)";
    ctx.beginPath();
    ctx.moveTo(48, 322);
    ctx.lineTo(512, 322);
    ctx.stroke();

    ctx.fillText("Subtotal              $14.35", 50, 366);
    ctx.fillText("Sales Tax 8%           $1.15", 50, 408);

    ctx.font = "700 26px ui-monospace, Menlo, monospace";
    ctx.fillText("TOTAL DUE             $15.50", 50, 458);

    ctx.fillStyle = "rgb(59, 57, 53)";
    ctx.font = "500 18px system-ui, sans-serif";
    ctx.fillText("Help: hello@northside.coffee", 50, 508);
    return c;
  }

  if (id === "quarterly-chart") {
    c.width = 640;
    c.height = 420;
    const ctx = c.getContext("2d");
    ctx.fillStyle = "rgb(255, 255, 255)";
    ctx.fillRect(0, 0, c.width, c.height);
    ctx.strokeStyle = "rgb(220, 216, 206)";
    ctx.lineWidth = 2;
    ctx.strokeRect(14, 14, c.width - 28, c.height - 28);

    ctx.fillStyle = "rgb(25, 24, 22)";
    ctx.font = "700 24px Georgia, serif";
    ctx.fillText("ACME CLOUD — 2026 QUARTERLY REVENUE ($K)", 42, 60);

    const baseLineY = 338;
    const topY = 104;
    const maxVal = 250;
    const bars = [
      { q: "Q1 2026", val: 124, color: "rgb(63, 53, 232)" },
      { q: "Q2 2026", val: 168, color: "rgb(49, 108, 220)" },
      { q: "Q3 2026", val: 152, color: "rgb(21, 108, 50)" },
      { q: "Q4 2026", val: 215, color: "rgb(138, 90, 0)" },
    ];

    ctx.strokeStyle = "rgb(228, 224, 215)";
    ctx.lineWidth = 1;
    ctx.font = "500 15px ui-monospace, Menlo, monospace";
    for (let v = 0; v <= 250; v += 50) {
      const y = baseLineY - ((v / maxVal) * (baseLineY - topY));
      ctx.beginPath();
      ctx.moveTo(86, y);
      ctx.lineTo(596, y);
      ctx.stroke();
      ctx.fillStyle = "rgb(87, 83, 78)";
      ctx.fillText(`$${v}k`, 34, y + 5);
    }

    ctx.strokeStyle = "rgb(87, 83, 78)";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(86, topY);
    ctx.lineTo(86, baseLineY);
    ctx.lineTo(596, baseLineY);
    ctx.stroke();

    bars.forEach((b, idx) => {
      const x = 122 + idx * 120;
      const w = 74;
      const h = (b.val / maxVal) * (baseLineY - topY);
      const y = baseLineY - h;
      ctx.fillStyle = b.color;
      ctx.fillRect(x, y, w, h);

      ctx.fillStyle = "rgb(25, 24, 22)";
      ctx.font = "700 18px ui-monospace, Menlo, monospace";
      ctx.fillText(`$${b.val}k`, x + 6, y - 10);

      ctx.font = "600 16px system-ui, sans-serif";
      ctx.fillText(b.q, x + 4, baseLineY + 28);
    });

    ctx.fillStyle = "rgb(87, 83, 78)";
    ctx.font = "500 15px system-ui, sans-serif";
    ctx.fillText("Annual Total: $659k  |  Peak Quarter: Q4 ($215k, +41% QoQ)", 42, 392);
    return c;
  }

  if (id === "invoice-slip") {
    c.width = 640;
    c.height = 480;
    const ctx = c.getContext("2d");
    ctx.fillStyle = "rgb(255, 255, 255)";
    ctx.fillRect(0, 0, c.width, c.height);
    ctx.strokeStyle = "rgb(210, 206, 198)";
    ctx.lineWidth = 2;
    ctx.strokeRect(18, 18, c.width - 36, c.height - 36);

    ctx.fillStyle = "rgb(29, 42, 92)";
    ctx.fillRect(18, 18, c.width - 36, 74);
    ctx.fillStyle = "rgb(255, 255, 255)";
    ctx.font = "700 28px Georgia, serif";
    ctx.fillText("INVOICE #INV-2026-0842", 42, 65);

    ctx.fillStyle = "rgb(25, 24, 22)";
    ctx.font = "600 20px system-ui, sans-serif";
    ctx.fillText("Client: Harbor Robotics Studio", 42, 132);
    ctx.font = "500 19px ui-monospace, Menlo, monospace";
    ctx.fillText("Issued: 2026-11-15   Due: 2026-12-15", 42, 168);
    ctx.fillText("Contact: billing@acme-labs.example", 42, 204);

    ctx.strokeStyle = "rgb(180, 174, 164)";
    ctx.beginPath();
    ctx.moveTo(42, 228);
    ctx.lineTo(598, 228);
    ctx.stroke();

    ctx.fillStyle = "rgb(25, 24, 22)";
    ctx.font = "600 20px ui-monospace, Menlo, monospace";
    ctx.fillText("Edge Vision Kit (x2)         $1,840.00", 42, 272);
    ctx.fillText("Calibration Rig (x1)           $640.00", 42, 314);

    ctx.strokeStyle = "rgb(180, 174, 164)";
    ctx.beginPath();
    ctx.moveTo(42, 342);
    ctx.lineTo(598, 342);
    ctx.stroke();

    ctx.fillStyle = "rgb(21, 108, 50)";
    ctx.font = "700 26px ui-monospace, Menlo, monospace";
    ctx.fillText("TOTAL DUE                   $2,480.00", 42, 392);

    ctx.fillStyle = "rgb(87, 83, 78)";
    ctx.font = "500 16px system-ui, sans-serif";
    ctx.fillText("Terms: Net 30  |  Wire Ref: HARBOR-0842", 42, 438);
    return c;
  }

  // "hybrid-diagram"
  c.width = 680;
  c.height = 380;
  const ctx = c.getContext("2d");
  ctx.fillStyle = "rgb(249, 248, 244)";
  ctx.fillRect(0, 0, c.width, c.height);
  ctx.strokeStyle = "rgb(210, 204, 194)";
  ctx.lineWidth = 2;
  ctx.strokeRect(14, 14, c.width - 28, c.height - 28);

  ctx.fillStyle = "rgb(25, 24, 22)";
  ctx.font = "700 22px Georgia, serif";
  ctx.fillText("Qwen3.5-0.8B Hybrid Attention Pipeline (24 Layers)", 36, 54);

  const boxes = [
    { x: 36, y: 100, w: 146, h: 150, fill: "rgb(236, 234, 252)", stroke: "rgb(63, 53, 232)", title: "Vision ViT", lines: ["12 layers", "Patch 16px", "2x2 merge", "768 -> 1024"] },
    { x: 214, y: 100, w: 170, h: 150, fill: "rgb(232, 246, 236)", stroke: "rgb(21, 108, 50)", title: "3x Linear Attn", lines: ["Gated DeltaNet", "Conv kernel 4", "18 / 24 layers", "O(1) state"] },
    { x: 416, y: 100, w: 170, h: 150, fill: "rgb(252, 242, 220)", stroke: "rgb(138, 90, 0)", title: "1x Full Attn", lines: ["Gated GQA 8:2", "Head dim 256", "6 / 24 layers", "L4..L24"] },
  ];

  for (const b of boxes) {
    ctx.fillStyle = b.fill;
    ctx.fillRect(b.x, b.y, b.w, b.h);
    ctx.strokeStyle = b.stroke;
    ctx.lineWidth = 2;
    ctx.strokeRect(b.x, b.y, b.w, b.h);
    ctx.fillStyle = "rgb(25, 24, 22)";
    ctx.font = "700 18px system-ui, sans-serif";
    ctx.fillText(b.title, b.x + 12, b.y + 32);
    ctx.font = "500 15px ui-monospace, Menlo, monospace";
    b.lines.forEach((ln, li) => {
      ctx.fillText(ln, b.x + 12, b.y + 62 + li * 24);
    });
  }

  ctx.strokeStyle = "rgb(63, 53, 232)";
  ctx.lineWidth = 3;
  for (const [x1, x2] of [[182, 212], [384, 414]]) {
    ctx.beginPath();
    ctx.moveTo(x1, 175);
    ctx.lineTo(x2, 175);
    ctx.stroke();
  }

  ctx.fillStyle = "rgb(25, 24, 22)";
  ctx.font = "600 16px ui-monospace, Menlo, monospace";
  ctx.fillText("Repeat [3x Linear + 1x Full] x 6 = 24 Layers | WebGPU q4f16 (666.1 MB)", 36, 304);
  ctx.fillStyle = "rgb(87, 83, 78)";
  ctx.font = "500 15px system-ui, sans-serif";
  ctx.fillText("Vocab: 248,320 tokens | Context: 262,144 | Apache-2.0", 36, 336);
  return c;
}

// ── Scene & Uploaded Image Helpers ───────────────────────────────────────────

const loadedSceneCache = new Map();

export async function loadSceneSource(sceneId) {
  if (loadedSceneCache.has(sceneId)) return loadedSceneCache.get(sceneId);
  const spec = SCENE_CATALOG.find((s) => s.id === sceneId);
  if (!spec) throw new Error(`Unknown starter scene: ${sceneId}`);
  if (spec.kind === "procedural") {
    const canvas = renderProceduralPlate(spec.id);
    const item = {
      id: spec.id,
      label: spec.label,
      alt: spec.alt,
      attribution: spec.attribution,
      source: canvas,
      width: canvas.width,
      height: canvas.height,
    };
    loadedSceneCache.set(sceneId, item);
    return item;
  }

  const url = new URL(`../../media/assets/${spec.assetFile}`, import.meta.url).href;
  const img = new Image();
  img.decoding = "async";
  await new Promise((resolve, reject) => {
    img.onload = () => resolve();
    img.onerror = () => reject(new Error(`Failed to load starter image ${spec.assetFile}`));
    img.src = url;
  });
  const width = img.naturalWidth || img.width;
  const height = img.naturalHeight || img.height;
  const check = validateImageDimensions(width, height);
  if (!check.ok) throw new Error(check.reason);

  const item = {
    id: spec.id,
    label: spec.label,
    alt: spec.alt,
    attribution: spec.attribution,
    source: img,
    width,
    height,
  };
  loadedSceneCache.set(sceneId, item);
  return item;
}

export async function loadUploadedImageFile(file) {
  if (!file) throw new Error("No file selected.");
  const name = String(file.name || "uploaded-image");
  const type = String(file.type || "");
  const looksImage = /^image\/(png|jpeg|webp|gif|bmp|avif)$/i.test(type) ||
    /\.(png|jpe?g|webp|gif|bmp|avif)$/i.test(name);
  if (!looksImage) {
    throw new Error(`Unsupported file "${name}" (${type || "unknown type"}). Drop a PNG, JPEG, or WebP image.`);
  }
  const objectUrl = URL.createObjectURL(file);
  const img = new Image();
  img.decoding = "async";
  try {
    await new Promise((resolve, reject) => {
      img.onload = () => resolve();
      img.onerror = () => reject(new Error(`Could not decode "${name}" as a valid image.`));
      img.src = objectUrl;
    });
  } catch (err) {
    try { URL.revokeObjectURL(objectUrl); } catch { /* ignore */ }
    throw err;
  }
  const width = img.naturalWidth || img.width;
  const height = img.naturalHeight || img.height;
  const check = validateImageDimensions(width, height);
  if (!check.ok) {
    try { URL.revokeObjectURL(objectUrl); } catch { /* ignore */ }
    throw new Error(`Invalid image "${name}": ${check.reason}`);
  }
  return { img, objectUrl, width, height, name };
}

export function prepareRgbaFromSource(
  source,
  { maxEdge = DEFAULT_MAX_IMAGE_EDGE, cropBox = null, occludeBox = null } = {},
) {
  const srcW = source.naturalWidth || source.width || 0;
  const srcH = source.naturalHeight || source.height || 0;
  const check = validateImageDimensions(srcW, srcH);
  if (!check.ok) throw new Error(check.reason);

  let sx = 0;
  let sy = 0;
  let sw = srcW;
  let sh = srcH;
  if (cropBox) {
    sx = Math.max(0, Math.min(srcW - 16, Math.round((cropBox.x ?? 0) * srcW)));
    sy = Math.max(0, Math.min(srcH - 16, Math.round((cropBox.y ?? 0) * srcH)));
    sw = Math.max(16, Math.min(srcW - sx, Math.round((cropBox.w ?? 1) * srcW)));
    sh = Math.max(16, Math.min(srcH - sy, Math.round((cropBox.h ?? 1) * srcH)));
  }

  const bounded = computeBoundedDimensions(sw, sh, maxEdge, VISION_STRIDE_PX);
  const canvas = document.createElement("canvas");
  canvas.width = bounded.width;
  canvas.height = bounded.height;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.fillStyle = "rgb(255, 255, 255)";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(source, sx, sy, sw, sh, 0, 0, canvas.width, canvas.height);

  if (occludeBox) {
    const ox = Math.round((occludeBox.x ?? 0.2) * canvas.width);
    const oy = Math.round((occludeBox.y ?? 0.2) * canvas.height);
    const ow = Math.round((occludeBox.w ?? 0.6) * canvas.width);
    const oh = Math.round((occludeBox.h ?? 0.6) * canvas.height);
    ctx.fillStyle = "rgb(28, 30, 36)";
    ctx.fillRect(ox, oy, ow, oh);
    ctx.strokeStyle = "rgb(230, 172, 60)";
    ctx.lineWidth = 3;
    ctx.strokeRect(ox + 2, oy + 2, Math.max(4, ow - 4), Math.max(4, oh - 4));
    ctx.fillStyle = "rgb(245, 243, 238)";
    ctx.font = "700 16px ui-monospace, Menlo, monospace";
    ctx.fillText(occludeBox.label || "OCCLUDED", ox + 10, oy + Math.min(oh - 10, 26));
  }

  const imageData = ctx.getImageData(0, 0, canvas.width, canvas.height);
  return {
    rgbaBuffer: imageData.data.buffer,
    width: canvas.width,
    height: canvas.height,
    previewCanvas: canvas,
  };
}

export async function createBitmapFromSource(source) {
  const srcW = source.naturalWidth || source.width || 0;
  const srcH = source.naturalHeight || source.height || 0;
  const check = validateImageDimensions(srcW, srcH);
  if (!check.ok) throw new Error(check.reason);
  if (typeof createImageBitmap === "function") {
    return await createImageBitmap(source);
  }
  throw new Error("createImageBitmap() is unavailable in this browser.");
}

// ── Canvas Visualization Helpers (Design Tokens Only, Zero Raw Hex) ──────────

function cssToken(name, fallback) {
  if (typeof document === "undefined") return fallback;
  const v = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  return v || fallback;
}

export function drawSceneCanvas(
  canvas,
  source,
  { showPatchGrid = false, stridePx = VISION_STRIDE_PX, ocrLines = null, maxDisplayW = 640 } = {},
) {
  if (!canvas || !source) return;
  const srcW = source.naturalWidth || source.width || 384;
  const srcH = source.naturalHeight || source.height || 384;
  const scale = srcW > maxDisplayW ? maxDisplayW / srcW : 1;
  const w = Math.max(64, Math.round(srcW * scale));
  const h = Math.max(64, Math.round(srcH * scale));
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, w, h);
  ctx.drawImage(source, 0, 0, w, h);

  if (showPatchGrid && stridePx > 0) {
    const stepX = Math.max(12, stridePx * scale);
    const stepY = Math.max(12, stridePx * scale);
    ctx.save();
    ctx.strokeStyle = "rgba(63, 53, 232, 0.42)";
    ctx.lineWidth = 1;
    for (let x = stepX; x < w; x += stepX) {
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, h);
      ctx.stroke();
    }
    for (let y = stepY; y < h; y += stepY) {
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(w, y);
      ctx.stroke();
    }
    ctx.restore();
  }

  if (Array.isArray(ocrLines) && ocrLines.length) {
    const sx = w / srcW;
    const sy = h / srcH;
    const accent = cssToken("--accent", "rgb(63, 53, 232)");
    const good = cssToken("--good", "rgb(21, 108, 50)");
    ctx.save();
    ctx.lineWidth = 2;
    ocrLines.forEach((line, idx) => {
      const pts = line.points;
      if (Array.isArray(pts) && pts.length === 4) {
        ctx.strokeStyle = idx % 2 === 0 ? accent : good;
        ctx.fillStyle = "rgba(63, 53, 232, 0.12)";
        ctx.beginPath();
        ctx.moveTo(pts[0].x * sx, pts[0].y * sy);
        for (let p = 1; p < 4; p++) ctx.lineTo(pts[p].x * sx, pts[p].y * sy);
        ctx.closePath();
        ctx.fill();
        ctx.stroke();

        const bx = Math.max(2, Math.min(w - 26, pts[0].x * sx));
        const by = Math.max(16, pts[0].y * sy - 2);
        ctx.fillStyle = accent;
        ctx.fillRect(bx, by - 14, 22, 15);
        ctx.fillStyle = "rgb(255, 255, 255)";
        ctx.font = "700 11px ui-monospace, Menlo, monospace";
        ctx.fillText(String(idx + 1), bx + 4, by - 3);
      }
    });
    ctx.restore();
  }
}

export function createThumbCanvas(source, size = 96) {
  const c = document.createElement("canvas");
  c.className = "q35-thumb-canvas";
  c.width = size;
  c.height = size;
  const ctx = c.getContext("2d");
  const sw = source.naturalWidth || source.width || size;
  const sh = source.naturalHeight || source.height || size;
  const side = Math.min(sw, sh);
  const sx = Math.round((sw - side) / 2);
  const sy = Math.round((sh - side) / 2);
  ctx.drawImage(source, sx, sy, side, side, 0, 0, size, size);
  return c;
}

export function renderMetricBars(container, items) {
  if (!container) return;
  const frag = document.createDocumentFragment();
  for (const item of Array.isArray(items) ? items : []) {
    const row = document.createElement("div");
    row.className = "q35-bar-row";

    const head = document.createElement("div");
    head.className = "q35-bar-head";
    const lbl = document.createElement("span");
    lbl.textContent = String(item.label || "");
    const val = document.createElement("strong");
    val.textContent = String(item.displayValue ?? "");
    head.append(lbl, val);

    const track = document.createElement("div");
    track.className = "q35-bar-track";
    const fill = document.createElement("div");
    fill.className = item.tone ? `q35-bar-fill is-${item.tone}` : "q35-bar-fill";
    const pct = Math.max(0, Math.min(100, (Number(item.ratio) || 0) * 100));
    fill.style.inlineSize = `${pct.toFixed(1)}%`;
    track.append(fill);

    row.append(head, track);
    frag.append(row);
  }
  container.replaceChildren(frag);
}

export function renderLayerTopology(container, topology) {
  if (!container || !topology) return;
  const frag = document.createDocumentFragment();
  for (const layer of topology.layers) {
    const cell = document.createElement("div");
    cell.className = layer.kind === "full_attention" ? "q35-layer-cell is-full" : "q35-layer-cell is-linear";
    cell.title = `Layer ${layer.index}: ${layer.kind} (${layer.kvType})`;
    const num = document.createElement("span");
    num.className = "q35-layer-num";
    num.textContent = `L${layer.index}`;
    const tag = document.createElement("span");
    tag.className = "q35-layer-kind";
    tag.textContent = layer.kind === "full_attention" ? "Full" : "Lin";
    cell.append(num, tag);
    frag.append(cell);
  }
  container.replaceChildren(frag);
}

// ── Drag-Drop, Paste, and Tracked Blob Downloads ─────────────────────────────

export function wireDropZone(el, onFiles) {
  if (!el || typeof onFiles !== "function") return;
  const setOver = (on) => el.classList.toggle("is-dragover", on);
  el.addEventListener("dragover", (e) => {
    e.preventDefault();
    setOver(true);
  });
  el.addEventListener("dragleave", (e) => {
    if (!el.contains(e.relatedTarget)) setOver(false);
  });
  el.addEventListener("drop", (e) => {
    e.preventDefault();
    setOver(false);
    const files = e.dataTransfer?.files;
    if (files && files.length) onFiles(Array.from(files));
  });
}

export function wirePasteImage(onFiles) {
  if (typeof window === "undefined" || typeof onFiles !== "function") return;
  window.addEventListener("paste", (e) => {
    const items = e.clipboardData?.items;
    if (!items) return;
    const files = [];
    for (const it of items) {
      if (it.kind === "file") {
        const f = it.getAsFile();
        if (f) files.push(f);
      }
    }
    if (files.length) onFiles(files);
  });
}

const pendingBlobUrls = new Set();

export function triggerBlobDownload(blob, filename) {
  const url = URL.createObjectURL(blob);
  pendingBlobUrls.add(url);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.hidden = true;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => {
    if (pendingBlobUrls.has(url)) {
      pendingBlobUrls.delete(url);
      try { URL.revokeObjectURL(url); } catch { /* ignore */ }
    }
  }, 5000);
}

export function revokePendingDownloads() {
  for (const url of pendingBlobUrls) {
    try { URL.revokeObjectURL(url); } catch { /* ignore */ }
  }
  pendingBlobUrls.clear();
}
