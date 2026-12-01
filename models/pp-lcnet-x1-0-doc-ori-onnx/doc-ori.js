// Shared browser module for all 5 PaddlePaddle/PP-LCNet_x1_0_doc_ori_onnx routes.
//
// Enforces:
//   - Pure DOM API + createElementNS only (zero HTML string injection)
//   - Zero raw hex literals anywhere
//   - Dedicated off-main-thread Web Worker clients with coalesced load, FIFO serialization,
//     cancelledByEpoch dispose isolation, and clean crash recovery on Retry
//   - Reuses built ../pp-ocrv5-mobile/worker.js for Stage 2 on multi-model/
//   - Cooperative yieldToMain() (scheduler.yield with setTimeout(0) fallback)

import {
  applyPerturbationToRgba,
  DEVICE,
  DOC_HEIGHT,
  DOC_WIDTH,
  DTYPE,
  MAX_UPLOAD_BYTES,
  MAX_UPLOAD_SIDE,
  MODEL_SIZE_MB,
  normalizeRotationAngle,
  ORIENTATION_ANGLES,
  PP_OCRV5_DTYPE,
  PP_OCRV5_SIZE_MB,
  renderUprightDocumentPreset,
  rotatedDimensions,
  validateImageDimensions,
} from "./doc-ori-core.mjs";

const DOC_ORI_WORKER_URL = new URL("./worker.js", import.meta.url);
const PP_OCRV5_WORKER_URL = new URL("../pp-ocrv5-mobile/worker.js", import.meta.url);
const SVG_NS = "http://www.w3.org/2000/svg";

const pendingBlobUrls = new Set();

export async function yieldToMain() {
  if (typeof globalThis.scheduler?.yield === "function") {
    await globalThis.scheduler.yield();
  } else {
    await new Promise((resolve) => setTimeout(resolve, 0));
  }
}

// ── Stage 1 Worker Client: PP-LCNet_x1_0_doc_ori_onnx ────────────────────────

export class DocOriEngine {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = DEVICE;
    this.dtype = DTYPE;
    this.sizeMB = MODEL_SIZE_MB;
    this.initMs = 0;
    this.labels = [...ORIENTATION_ANGLES];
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
      ? this._workerFactory(DOC_ORI_WORKER_URL)
      : new Worker(DOC_ORI_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "PP-LCNet orientation worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("PP-LCNet orientation worker sent an unreadable message"));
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
          /* ignore */
        }
      }
      try {
        w.terminate();
      } catch {
        /* ignore */
      }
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
    for (const q of queued) {
      if (q.payload?.bitmap) {
        try {
          q.payload.bitmap.close?.();
        } catch {
          /* ignore */
        }
      }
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
        this.initMs = Number(msg.initMs || 0);
        if (Array.isArray(msg.labels) && msg.labels.length === 4) {
          this.labels = [...msg.labels];
        }
        const info = {
          device: this.device,
          dtype: this.dtype,
          sizeMB: this.sizeMB,
          initMs: this.initMs,
          inputName: msg.inputName || "x",
          outputName: msg.outputName || "fetch_name_0",
          labels: [...this.labels],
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
        const err = new Error(msg.message || "PP-LCNet worker error");
        if (msg.id != null) {
          const job = this._pending.get(msg.id);
          if (!job) return;
          this._pending.delete(msg.id);
          if (this._inFlight === msg.id) this._inFlight = null;
          job.reject(err);
          this._pumpQueue();
        } else if (!this.ready || this._loadWaiters.length > 0) {
          this._teardownWorker(err);
        }
        break;
      }
      default:
        break;
    }
  }

  load(onProgress) {
    if (typeof onProgress === "function") this.onProgress = onProgress;
    if (this.ready && this.worker) {
      return Promise.resolve({
        device: this.device,
        dtype: this.dtype,
        sizeMB: this.sizeMB,
        initMs: this.initMs,
        labels: [...this.labels],
      });
    }
    const needKick = this._loadWaiters.length === 0;
    const w = this._ensureWorker();
    const p = new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
    });
    if (needKick) {
      try {
        w.postMessage({ type: "load", loadId: ++this._id });
      } catch (err) {
        this._teardownWorker(err instanceof Error ? err : new Error(String(err)));
      }
    }
    return p;
  }

  classifyBitmap(bitmap, opts = {}) {
    if (!this.ready || !this.worker) {
      try {
        bitmap?.close?.();
      } catch {
        /* ignore */
      }
      return Promise.reject(new Error("PP-LCNet orientation model is not initialised yet."));
    }
    const id = ++this._id;
    return new Promise((resolve, reject) => {
      this._queue.push({
        id,
        payload: { type: "classify", id, bitmap, opts },
        transfer: bitmap ? [bitmap] : [],
        resolve,
        reject,
      });
      this._pumpQueue();
    });
  }

  async classifyCanvas(canvas, opts = {}) {
    if (!this.ready || !this.worker) {
      throw new Error("PP-LCNet orientation model is not initialised yet.");
    }
    const bitmap = await createImageBitmap(canvas);
    return this.classifyBitmap(bitmap, opts);
  }

  dispose() {
    const err = new Error("PP-LCNet orientation worker disposed");
    err.cancelledByEpoch = true;
    err.isDisposed = true;
    this._teardownWorker(err, { sendDispose: true });
  }
}

// ── Stage 2 Worker Client: Reused Built models/pp-ocrv5-mobile/worker.js ─────

export class PpOcrv5StageClient {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = "wasm";
    this.dtype = PP_OCRV5_DTYPE;
    this.sizeMB = PP_OCRV5_SIZE_MB;
    this.dictSize = 18383;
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
      ? this._workerFactory(PP_OCRV5_WORKER_URL)
      : new Worker(PP_OCRV5_WORKER_URL, { type: "module" });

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
        } catch {
          /* ignore */
        }
      }
      try {
        w.terminate();
      } catch {
        /* ignore */
      }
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
    for (const q of queued) {
      if (q.payload?.bitmap) {
        try {
          q.payload.bitmap.close?.();
        } catch {
          /* ignore */
        }
      }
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
        this.dictSize = Number(msg.dictSize || 18383);
        const info = {
          device: this.device,
          dtype: this.dtype,
          sizeMB: this.sizeMB,
          dictSize: this.dictSize,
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
        }
        break;
      }
      default:
        break;
    }
  }

  load(onProgress) {
    if (typeof onProgress === "function") this.onProgress = onProgress;
    if (this.ready && this.worker) {
      return Promise.resolve({
        device: this.device,
        dtype: this.dtype,
        sizeMB: this.sizeMB,
        dictSize: this.dictSize,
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

  recognizeBitmap(bitmap, opts = {}) {
    if (!this.ready || !this.worker) {
      try {
        bitmap?.close?.();
      } catch {
        /* ignore */
      }
      return Promise.reject(new Error("PP-OCRv5 Mobile stage is not initialised yet."));
    }
    const id = ++this._id;
    return new Promise((resolve, reject) => {
      this._queue.push({
        id,
        payload: { type: "run", id, bitmap, opts },
        transfer: bitmap ? [bitmap] : [],
        resolve,
        reject,
      });
      this._pumpQueue();
    });
  }

  async recognizeCanvas(canvas, opts = {}) {
    if (!this.ready || !this.worker) {
      throw new Error("PP-OCRv5 Mobile stage is not initialised yet.");
    }
    const bitmap = await createImageBitmap(canvas);
    return this.recognizeBitmap(bitmap, opts);
  }

  dispose() {
    const err = new Error("PP-OCRv5 Mobile worker disposed");
    err.cancelledByEpoch = true;
    err.isDisposed = true;
    this._teardownWorker(err, { sendDispose: true });
  }
}

// ── Procedural Document Generation, Rotation & Perturbation Canvases ──────────

export function rotateCanvasCW(sourceCanvas, angleCW) {
  const norm = normalizeRotationAngle(angleCW);
  const srcW = sourceCanvas.width;
  const srcH = sourceCanvas.height;
  const { width, height } = rotatedDimensions(srcW, srcH, norm);

  const out = document.createElement("canvas");
  out.width = width;
  out.height = height;
  const ctx = out.getContext("2d", { willReadFrequently: true });
  ctx.fillStyle = "rgb(252 251 247)";
  ctx.fillRect(0, 0, width, height);
  ctx.save();
  ctx.translate(width / 2, height / 2);
  ctx.rotate((norm * Math.PI) / 180);
  ctx.drawImage(sourceCanvas, -srcW / 2, -srcH / 2, srcW, srcH);
  ctx.restore();
  return out;
}

export function renderPresetBundle(presetId, { rotationCW = null, width = DOC_WIDTH, height = DOC_HEIGHT } = {}) {
  const uprightCanvas = document.createElement("canvas");
  uprightCanvas.width = width;
  uprightCanvas.height = height;
  const uctx = uprightCanvas.getContext("2d", { willReadFrequently: true });
  const preset = renderUprightDocumentPreset(uctx, presetId, width, height);

  const angle = rotationCW == null ? preset.initialRotation : normalizeRotationAngle(rotationCW);
  const rotatedCanvas = rotateCanvasCW(uprightCanvas, angle);

  return {
    preset,
    uprightCanvas,
    canvas: rotatedCanvas,
    rotationCW: angle,
    width: rotatedCanvas.width,
    height: rotatedCanvas.height,
    origWidth: rotatedCanvas.width,
    origHeight: rotatedCanvas.height,
    sourceLabel: preset.label,
  };
}

export function paintCanvasFit(targetCanvas, sourceCanvas, { maxSide = 680 } = {}) {
  const sw = sourceCanvas.width;
  const sh = sourceCanvas.height;
  const scale = Math.min(1, maxSide / Math.max(sw, sh));
  const dw = Math.max(1, Math.round(sw * scale));
  const dh = Math.max(1, Math.round(sh * scale));
  targetCanvas.width = dw;
  targetCanvas.height = dh;
  const ctx = targetCanvas.getContext("2d");
  ctx.fillStyle = "rgb(252 251 247)";
  ctx.fillRect(0, 0, dw, dh);
  ctx.drawImage(sourceCanvas, 0, 0, sw, sh, 0, 0, dw, dh);
}

export function renderCropPreviewCanvas(canvasEl, rgba, size = 224) {
  canvasEl.width = size;
  canvasEl.height = size;
  const ctx = canvasEl.getContext("2d");
  ctx.clearRect(0, 0, size, size);
  if (!rgba || rgba.length < size * size * 4) {
    ctx.fillStyle = "rgb(241 238 231)";
    ctx.fillRect(0, 0, size, size);
    return;
  }
  const imgData = new ImageData(new Uint8ClampedArray(rgba), size, size);
  ctx.putImageData(imgData, 0, 0);
}

export function buildPerturbedCanvas(sourceCanvas, perturbationId) {
  const sw = sourceCanvas.width;
  const sh = sourceCanvas.height;
  const scale = Math.min(1, 560 / Math.max(sw, sh));
  const bw = Math.max(64, Math.round(sw * scale));
  const bh = Math.max(64, Math.round(sh * scale));

  const work = document.createElement("canvas");
  work.width = bw;
  work.height = bh;
  const wctx = work.getContext("2d", { willReadFrequently: true });
  wctx.drawImage(sourceCanvas, 0, 0, sw, sh, 0, 0, bw, bh);

  const imgData = wctx.getImageData(0, 0, bw, bh);
  const transformed = applyPerturbationToRgba(imgData.data, bw, bh, perturbationId);

  const out = document.createElement("canvas");
  out.width = transformed.width;
  out.height = transformed.height;
  const octx = out.getContext("2d");
  octx.putImageData(new ImageData(transformed.rgba, transformed.width, transformed.height), 0, 0);
  return out;
}

export function renderOcrOverlayCanvas(targetCanvas, sourceCanvas, lines = [], { maxSide = 640 } = {}) {
  const sw = sourceCanvas.width;
  const sh = sourceCanvas.height;
  const scale = Math.min(1, maxSide / Math.max(sw, sh));
  const dw = Math.max(1, Math.round(sw * scale));
  const dh = Math.max(1, Math.round(sh * scale));

  targetCanvas.width = dw;
  targetCanvas.height = dh;
  const ctx = targetCanvas.getContext("2d");
  ctx.drawImage(sourceCanvas, 0, 0, sw, sh, 0, 0, dw, dh);

  const strokeStyle = "rgb(56 46 214)";
  const fillStyle = "rgb(56 46 214 / 0.14)";
  const badgeBg = "rgb(21 108 50)";
  const badgeFg = "rgb(255 255 255)";

  ctx.save();
  ctx.lineWidth = 2;
  ctx.font = "bold 11px 'SF Mono', Menlo, monospace";

  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    const pts = line.points;
    if (!Array.isArray(pts) || pts.length < 4) continue;
    ctx.beginPath();
    ctx.moveTo(pts[0].x * scale, pts[0].y * scale);
    for (let k = 1; k < pts.length; k++) {
      ctx.lineTo(pts[k].x * scale, pts[k].y * scale);
    }
    ctx.closePath();
    ctx.fillStyle = fillStyle;
    ctx.fill();
    ctx.strokeStyle = strokeStyle;
    ctx.stroke();

    const bx = Math.max(2, Math.min(dw - 24, pts[0].x * scale));
    const by = Math.max(14, pts[0].y * scale);
    ctx.fillStyle = badgeBg;
    ctx.fillRect(bx, by - 13, 20, 14);
    ctx.fillStyle = badgeFg;
    ctx.fillText(String(i + 1), bx + 3, by - 2);
  }
  ctx.restore();
}

// ── Pure-DOM 4-Angle Softmax Probability Chart (Zero innerHTML) ──────────────

export function renderSoftmaxChart(hostEl, result) {
  const scores = result?.scores || ORIENTATION_ANGLES.map((angle) => ({ angle, probability: 0, probPct: 0 }));
  const predicted = result ? result.predictedAngle : null;
  const runnerUp = result ? result.secondBestAngle : null;

  const nodes = scores.map((s) => {
    const row = document.createElement("div");
    row.className = "ori-prob-row";
    if (predicted !== null && s.angle === predicted) row.classList.add("is-winner");
    else if (runnerUp !== null && s.angle === runnerUp) row.classList.add("is-runner");

    const head = document.createElement("div");
    head.className = "ori-prob-head";

    const label = document.createElement("strong");
    const angleTag = s.angle === 0 ? "0° (Upright)" : `${s.angle}° CW`;
    label.textContent =
      predicted !== null && s.angle === predicted ? `${angleTag} · Predicted` : angleTag;

    const val = document.createElement("span");
    val.className = "ori-mono";
    val.textContent = result ? `${s.probPct.toFixed(2)}% (${s.probability.toFixed(4)})` : "–";
    head.append(label, val);

    const track = document.createElement("div");
    track.className = "ori-bar-track";
    const fill = document.createElement("div");
    fill.className =
      predicted !== null && s.angle === predicted ? "ori-bar-fill is-winner" : "ori-bar-fill";
    fill.style.width = result ? `${Math.max(1.5, Math.min(100, s.probPct))}%` : "0%";
    track.append(fill);

    row.append(head, track);
    return row;
  });

  hostEl.replaceChildren(...nodes);
}

// ── Interactive 4-Quadrant Rotation Wheel SVG (Basics Route, Zero Hex) ────────

export function renderRotationWheelSvg(svgEl, { selectedAngle = 0, predictedAngle = null, scores = null, onSelectAngle = null } = {}) {
  const scoreMap = new Map((scores || []).map((s) => [s.angle, s.probPct]));
  const make = (tag, attrs = {}) => {
    const el = document.createElementNS(SVG_NS, tag);
    for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, String(v));
    return el;
  };

  const cx = 160;
  const cy = 160;
  const outerR = 124;
  const innerR = 46;

  const nodes = [];
  nodes.push(make("circle", { cx, cy, r: outerR, class: "ori-wheel-ring" }));
  nodes.push(make("line", { x1: cx - outerR, y1: cy, x2: cx + outerR, y2: cy, class: "ori-wheel-axis" }));
  nodes.push(make("line", { x1: cx, y1: cy - outerR, x2: cx, y2: cy + outerR, class: "ori-wheel-axis" }));

  const quadCoords = [
    { angle: 0, x: cx, y: cy - 86, label: "0°", sub: "Upright" },
    { angle: 90, x: cx + 86, y: cy, label: "90°", sub: "CW Right" },
    { angle: 180, x: cx, y: cy + 86, label: "180°", sub: "Inverted" },
    { angle: 270, x: cx - 86, y: cy, label: "270°", sub: "CW Left" },
  ];

  // Pointer needle rendered underneath the hub circle so center degree text remains crisp and unobstructed
  const needleAngle = predictedAngle != null ? predictedAngle : selectedAngle;
  const rad = ((needleAngle - 90) * Math.PI) / 180;
  const nx = cx + Math.cos(rad) * 58;
  const ny = cy + Math.sin(rad) * 58;
  nodes.push(make("line", { x1: cx, y1: cy, x2: nx.toFixed(1), y2: ny.toFixed(1), class: "ori-wheel-needle" }));
  nodes.push(make("circle", { cx, cy, r: innerR, class: "ori-wheel-hub" }));

  for (const q of quadCoords) {
    const g = make("g", {
      class: [
        "ori-wheel-node",
        q.angle === selectedAngle ? "is-selected" : "",
        predictedAngle != null && q.angle === predictedAngle ? "is-predicted" : "",
      ]
        .filter(Boolean)
        .join(" "),
      tabindex: "0",
      role: "button",
      "aria-label": `Set test rotation to ${q.angle} degrees (${q.sub})`,
      "aria-pressed": String(q.angle === selectedAngle),
    });

    g.append(make("circle", { cx: q.x, cy: q.y, r: 28 }));
    const tMain = make("text", { x: q.x, y: q.y - 2, "text-anchor": "middle", class: "ori-wheel-deg" });
    tMain.textContent = q.label;
    const tSub = make("text", { x: q.x, y: q.y + 13, "text-anchor": "middle", class: "ori-wheel-pct" });
    const pct = scoreMap.get(q.angle);
    tSub.textContent = pct != null ? `${pct.toFixed(1)}%` : q.sub;
    g.append(tMain, tSub);

    if (onSelectAngle) {
      g.addEventListener("click", () => onSelectAngle(q.angle));
      g.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          onSelectAngle(q.angle);
        }
      });
    }
    nodes.push(g);
  }

  const centerText = make("text", { x: cx, y: cy + 5, "text-anchor": "middle", class: "ori-wheel-center" });
  centerText.textContent = predictedAngle != null ? `${predictedAngle}°` : `${selectedAngle}°`;
  nodes.push(centerText);

  svgEl.replaceChildren(...nodes);
}

// ── File Upload Validation, Drag-Drop & Paste ─────────────────────────────────

const BLOCKED_EXTENSIONS = /\.(?:exe|dll|bat|cmd|sh|msi|dmg|pkg|zip|tar|gz|pdf|docx?|xlsx?|txt|json|csv)$/i;

export async function loadUploadedImageFile(file) {
  if (!file) throw new Error("No file selected.");
  const name = String(file.name || "uploaded-scan");
  if (file.size === 0) {
    throw new Error(`"${name}" is empty (0 bytes). Choose a PNG, JPEG, or WebP document scan.`);
  }
  if (file.size > MAX_UPLOAD_BYTES) {
    throw new Error(
      `"${name}" is ${(file.size / 1e6).toFixed(1)} MB (limit ${(MAX_UPLOAD_BYTES / 1e6).toFixed(0)} MB).`,
    );
  }
  const hasImageMime = typeof file.type === "string" && file.type.startsWith("image/");
  if ((!hasImageMime && BLOCKED_EXTENSIONS.test(name)) || (file.type && !hasImageMime)) {
    throw new Error(
      `Unsupported file "${name}" (${file.type || "non-image"}). Upload a PNG, JPEG, or WebP scan, or pick a starter preset below.`,
    );
  }

  const url = URL.createObjectURL(file);
  try {
    const img = await new Promise((resolve, reject) => {
      const el = new Image();
      el.decoding = "async";
      el.onload = () => {
        if (!el.naturalWidth || !el.naturalHeight) {
          reject(new Error(`"${name}" could not be decoded as a valid raster image.`));
        } else {
          resolve(el);
        }
      };
      el.onerror = () =>
        reject(new Error(`"${name}" is not a readable image file. Upload PNG/JPEG/WebP or pick a preset.`));
      el.src = url;
    });

    const { width: origW, height: origH } = validateImageDimensions(img.naturalWidth, img.naturalHeight);
    const scale = Math.min(1, MAX_UPLOAD_SIDE / Math.max(origW, origH));
    const w = Math.max(1, Math.round(origW * scale));
    const h = Math.max(1, Math.round(origH * scale));
    const canvas = document.createElement("canvas");
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    ctx.drawImage(img, 0, 0, origW, origH, 0, 0, w, h);

    return {
      canvas,
      width: w,
      height: h,
      origWidth: origW,
      origHeight: origH,
      name,
    };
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
    const toggle = (active) => dropZone.classList.toggle("is-dragover", active);
    dropZone.addEventListener("dragover", (e) => {
      e.preventDefault();
      toggle(true);
    });
    dropZone.addEventListener("dragleave", () => toggle(false));
    dropZone.addEventListener("drop", (e) => {
      e.preventDefault();
      toggle(false);
      const files = Array.from(e.dataTransfer?.files || []);
      if (files.length) onFiles(multiple ? files : [files[0]]);
    });
  }

  window.addEventListener("paste", (e) => {
    const items = Array.from(e.clipboardData?.items || []);
    const files = items
      .filter((it) => it.kind === "file")
      .map((it) => it.getAsFile())
      .filter(Boolean);
    if (files.length) onFiles(multiple ? files : [files[0]]);
  });
}

// ── PNG / ZIP / Text Exports & Object URL Cleanup ─────────────────────────────

export function canvasToPngUint8(canvas) {
  return new Promise((resolve, reject) => {
    canvas.toBlob((blob) => {
      if (!blob) {
        reject(new Error("Could not encode deskewed PNG image."));
        return;
      }
      blob.arrayBuffer().then((ab) => resolve(new Uint8Array(ab)), reject);
    }, "image/png");
  });
}

export function exportBlobFile(blob, filename) {
  const url = URL.createObjectURL(blob);
  pendingBlobUrls.add(url);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => {
    URL.revokeObjectURL(url);
    pendingBlobUrls.delete(url);
  }, 4000);
  return blob.size;
}

export function exportTextFile(content, filename, mime = "text/plain;charset=utf-8") {
  const blob = new Blob([content], { type: mime });
  return exportBlobFile(blob, filename);
}

export function revokePendingDownloads() {
  for (const url of pendingBlobUrls) {
    try {
      URL.revokeObjectURL(url);
    } catch {
      /* ignore */
    }
  }
  pendingBlobUrls.clear();
}
