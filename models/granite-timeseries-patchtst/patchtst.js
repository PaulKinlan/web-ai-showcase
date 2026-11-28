// Front-end controller & theme-aware HiDPI Canvas 2D visualizations for Granite PatchTST routes:
//   - PatchTSTEngine: strictly FIFO-serialized outbound queue, worker-identity guards,
//     error/messageerror + load-phase teardown for Retry, coalesced load(), and immediate-reject
//     dispose() tagged err.isDisposed = true so intentional Release never flashes .status.err.
//   - TimestralStageClient: lifecycle-safe FIFO Stage 2 client reusing ../timestral-5m/worker.js
//     (onnx-community/Timestral-5M-ONNX, 21.21 MB fp32 WASM) with ZERO weight duplication.
//   - Theme-aware HiDPI Canvas 2D renderers strictly reading public/styles.css CSS variables
//     (ZERO raw hex literals, pure DOM builders only, zero label overlap on 360px mobile).
//   - Tracked ObjectURL download lifecycle (revokePendingDownloads on pagehide).

import {
  CONTEXT_LENGTH,
  NUM_CHANNELS,
  PREDICTION_LENGTH,
  TIMESTRAL_HORIZON,
  TIMESTRAL_NQ,
  TIMESTRAL_Q_IDX,
  unpackPredictions,
} from "./patchtst-core.mjs";

const PATCHTST_WORKER_URL = new URL("./worker.js", import.meta.url);
const TIMESTRAL_WORKER_URL = new URL("../timestral-5m/worker.js", import.meta.url);

function makeDisposedError(reason) {
  const err = new Error(reason);
  err.isDisposed = true;
  return err;
}

// ── Stage 1 Client: IBM Granite PatchTST Worker ──

export class PatchTSTEngine {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = "wasm";
    this.dtype = "q8";
    this.meta = null;
    this.onProgress = null;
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
      ? this._workerFactory(PATCHTST_WORKER_URL)
      : new Worker(PATCHTST_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "Granite PatchTST worker failed to start or crashed"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("Granite PatchTST worker message deserialization failed"));
    });

    this.worker = worker;
    return worker;
  }

  _teardownWorker(err, { sendDispose = false } = {}) {
    this.ready = false;
    this._loading = false;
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
    this._inFlight = null;
    for (const p of pending) p.reject(err);

    const queued = this._queue;
    this._queue = [];
    for (const q of queued) q.reject(err);
  }

  _pumpQueue() {
    if (this._inFlight != null || !this._queue.length || !this.worker || !this.ready) return;
    const job = this._queue.shift();
    this._inFlight = job.id;
    this._pending.set(job.id, job);
    this.worker.postMessage(job.payload, job.transfer || []);
  }

  _onMessage(msg) {
    if (!msg || typeof msg !== "object") return;
    if (msg.type === "progress") {
      this.onProgress?.(msg.p);
    } else if (msg.type === "ready") {
      this.ready = true;
      this._loading = false;
      this.device = msg.device || "wasm";
      this.dtype = msg.dtype || "q8";
      this.meta = {
        contextLength: msg.contextLength || CONTEXT_LENGTH,
        predictionLength: msg.predictionLength || PREDICTION_LENGTH,
        numChannels: msg.numChannels || NUM_CHANNELS,
        patchLength: msg.patchLength || 12,
        patchStride: msg.patchStride || 12,
        numPatches: msg.numPatches || 42,
      };
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      for (const w of waiters) w.resolve(this);
      this._pumpQueue();
    } else if (msg.type === "batchProgress") {
      if (msg.id != null && this._pending.has(msg.id)) {
        this._pending.get(msg.id).onStep?.(msg);
      }
    } else if (msg.type === "result") {
      if (msg.id != null) {
        const job = this._pending.get(msg.id);
        if (!job) return;
        this._pending.delete(msg.id);
        if (this._inFlight === msg.id) this._inFlight = null;
        if (msg.mode === "forecast" && msg.predictions) {
          const unpacked = unpackPredictions(msg.predictions);
          job.resolve({ ...msg, byChannel: unpacked.byChannel, nanCount: msg.nanCount ?? unpacked.nanCount });
        } else {
          job.resolve(msg);
        }
        this._pumpQueue();
      }
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "Granite PatchTST worker error");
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
    }
  }

  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) return Promise.resolve(this);
    const worker = this._ensureWorker();
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (this._loadWaiters.length === 1 && !this._loading) {
        this._loading = true;
        worker.postMessage({ type: "load" });
      }
    });
  }

  /** Run a single 7-channel 512->96 PatchTST forecast (non-destructive transferable copy). */
  forecast(pastValues) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Granite PatchTST model is not initialised yet."));
    }
    const id = ++this._id;
    const copy = pastValues instanceof Float32Array
      ? pastValues.slice()
      : Float32Array.from(pastValues || []);
    const payload = { type: "forecast", id, pastValues: copy };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, transfer: [copy.buffer], resolve, reject });
      this._pumpQueue();
    });
  }

  /** Run a multi-window rolling backtest off-thread. Returns { jobId, promise }. */
  rollingBacktest(channelsRaw, windows, onStep = null) {
    if (!this.worker || !this.ready) {
      return {
        jobId: 0,
        promise: Promise.reject(new Error("Granite PatchTST model is not initialised yet.")),
      };
    }
    const id = ++this._id;
    const copies = channelsRaw.map((ch) => Float64Array.from(ch));
    const transfer = copies.map((c) => c.buffer);
    const payload = { type: "rollingBacktest", id, channelsRaw: copies, windows };
    const promise = new Promise((resolve, reject) => {
      this._queue.push({ id, payload, transfer, onStep, resolve, reject });
      this._pumpQueue();
    });
    return { jobId: id, promise };
  }

  cancelBatch(jobId) {
    if (!jobId) return;
    const qIdx = this._queue.findIndex((j) => j.id === jobId);
    if (qIdx >= 0) {
      const [removed] = this._queue.splice(qIdx, 1);
      removed.resolve({
        type: "result",
        mode: "rollingBacktest",
        id: jobId,
        results: [],
        totalMs: 0,
        cancelled: true,
        device: this.device,
      });
      return;
    }
    if (this.worker && this._inFlight === jobId) {
      try {
        this.worker.postMessage({ type: "cancel", id: jobId });
      } catch { /* ignore */ }
    }
  }

  dispose(reason = "Granite PatchTST engine released from memory") {
    this._teardownWorker(makeDisposedError(reason), { sendDispose: true });
  }
}

// ── Stage 2 Client: Mistral Timestral-5M Worker (reusing ../timestral-5m/worker.js) ──

export class TimestralStageClient {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = "wasm";
    this.onProgress = null;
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
      ? this._workerFactory(TIMESTRAL_WORKER_URL)
      : new Worker(TIMESTRAL_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "Timestral-5M worker failed to start or crashed"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("Timestral-5M worker message deserialization failed"));
    });

    this.worker = worker;
    return worker;
  }

  _teardownWorker(err, { sendDispose = false } = {}) {
    this.ready = false;
    this._loading = false;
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
    this._inFlight = null;
    for (const p of pending) p.reject(err);

    const queued = this._queue;
    this._queue = [];
    for (const q of queued) q.reject(err);
  }

  _pumpQueue() {
    if (this._inFlight != null || !this._queue.length || !this.worker || !this.ready) return;
    const job = this._queue.shift();
    this._inFlight = job.id;
    this._pending.set(job.id, job);
    this.worker.postMessage(job.payload, job.transfer || []);
  }

  _onMessage(msg) {
    if (!msg || typeof msg !== "object") return;
    if (msg.type === "progress") {
      this.onProgress?.(msg.p);
    } else if (msg.type === "ready") {
      this.ready = true;
      this._loading = false;
      this.device = msg.device || "wasm";
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      for (const w of waiters) w.resolve(this);
      this._pumpQueue();
    } else if (msg.type === "result") {
      if (msg.id != null) {
        const job = this._pending.get(msg.id);
        if (!job) return;
        this._pending.delete(msg.id);
        if (this._inFlight === msg.id) this._inFlight = null;
        job.resolve(msg);
        this._pumpQueue();
      }
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "Timestral-5M worker error");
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
    }
  }

  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) return Promise.resolve(this);
    const worker = this._ensureWorker();
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (this._loadWaiters.length === 1 && !this._loading) {
        this._loading = true;
        worker.postMessage({ type: "load" });
      }
    });
  }

  forecast(context, opts = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Timestral-5M model is not initialised yet."));
    }
    const id = ++this._id;
    const copy = context instanceof Float64Array
      ? context.slice()
      : Float64Array.from(context || [], (v) => (v == null || v === "" ? Number.NaN : Number(v)));
    const payload = { type: "forecast", id, context: copy, opts };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, transfer: [copy.buffer], resolve, reject });
      this._pumpQueue();
    });
  }

  dispose(reason = "Timestral-5M stage released from memory") {
    this._teardownWorker(makeDisposedError(reason), { sendDispose: true });
  }
}

// ── Pure DOM Builders (no HTML string injection) ──

export function clearEl(node) {
  while (node && node.firstChild) node.removeChild(node.firstChild);
}

export function el(tag, attrs = {}, children = []) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null || v === false) continue;
    if (k === "className") node.className = v;
    else if (k === "text") node.textContent = v;
    else if (k === "dataset") {
      for (const [dk, dv] of Object.entries(v)) node.dataset[dk] = dv;
    } else if (k === "style" && typeof v === "object") {
      Object.assign(node.style, v);
    } else if (v === true) {
      node.setAttribute(k, "");
    } else {
      node.setAttribute(k, String(v));
    }
  }
  const list = Array.isArray(children) ? children : [children];
  for (const ch of list) {
    if (ch == null) continue;
    node.appendChild(typeof ch === "string" ? document.createTextNode(ch) : ch);
  }
  return node;
}

// ── Tracked Blob Downloads (clean pagehide revocation) ──

const pendingDownloadUrls = new Set();

export function triggerBlobDownload(content, filename, mimeType = "text/plain;charset=utf-8") {
  const blob = content instanceof Blob ? content : new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  pendingDownloadUrls.add(url);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => {
    if (pendingDownloadUrls.has(url)) {
      pendingDownloadUrls.delete(url);
      URL.revokeObjectURL(url);
    }
  }, 4000);
}

export function revokePendingDownloads() {
  for (const url of pendingDownloadUrls) {
    URL.revokeObjectURL(url);
  }
  pendingDownloadUrls.clear();
}

// ── Theme-Aware Canvas 2D Helpers (ZERO raw hex — strictly public/styles.css variables) ──

export function readThemeTokens() {
  const cs = getComputedStyle(document.documentElement);
  const pick = (name) => cs.getPropertyValue(name).trim();
  return {
    bg: pick("--bg-raised") || pick("--bg"),
    bgSubtle: pick("--bg-secondary") || pick("--bg"),
    fg: pick("--color"),
    muted: pick("--muted"),
    border: pick("--border"),
    borderStrong: pick("--border-strong"),
    accent: pick("--accent"),
    good: pick("--good"),
    warn: pick("--warn"),
    bad: pick("--bad"),
    fontMono: pick("--font-mono") || "ui-monospace, monospace",
    fontBody: pick("--font-body") || "system-ui, sans-serif",
  };
}

function setupHiDpiCanvas(canvas) {
  const rect = canvas.getBoundingClientRect();
  const cssW = Math.max(120, Math.round(rect.width || canvas.width || 600));
  const cssH = Math.max(52, Math.round(rect.height || canvas.height || 240));
  const dpr = Math.min(window.devicePixelRatio || 1, 2.5);
  const targetW = Math.round(cssW * dpr);
  const targetH = Math.round(cssH * dpr);
  if (canvas.width !== targetW || canvas.height !== targetH) {
    canvas.width = targetW;
    canvas.height = targetH;
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w: cssW, h: cssH };
}

export function formatCompactNum(v) {
  if (!Number.isFinite(v)) return "—";
  const abs = Math.abs(v);
  if (abs >= 1e6) return `${(v / 1e6).toFixed(1)}M`;
  if (abs >= 1e4) return `${(v / 1e3).toFixed(1)}k`;
  if (abs >= 100) return v.toFixed(0);
  if (abs >= 10) return v.toFixed(1);
  return v.toFixed(2);
}

/**
 * Draw the main HiDPI time-series canvas for Granite PatchTST:
 *   - Historical context tail (up to 512 steps) + 96-step PatchTST forecast
 *   - Optional baseline/previous forecast (e.g. seasonal naive or pre-shock comparison)
 *   - Optional held-out actual ground truth + residual anomaly rings
 *   - Optional Timestral-5M 21-quantile fan overlay (for Multi-Model head-to-head route)
 *   - Optional editable shock zone highlight (last 128 steps on Wild route)
 *   - Interactive crosshair + adaptive non-overlapping ticks down to 360px mobile
 */
export function drawForecastChart(canvas, {
  context = [],
  forecast = null,
  baselineForecast = null,
  actual = null,
  timestralQuantiles = null,
  ensembleForecast = null,
  anomalies = [],
  horizon = PREDICTION_LENGTH,
  historyTail = 192,
  selectedStep = null,
  editableTailSteps = 0,
  unit = "",
  channelLabel = "",
} = {}) {
  if (!canvas) return null;
  const { ctx, w, h } = setupHiDpiCanvas(canvas);
  const t = readThemeTokens();
  const narrow = w < 440;
  const padL = narrow ? 46 : 56;
  const padR = narrow ? 12 : 18;
  const padT = 22;
  const padB = 30;
  const plotW = Math.max(80, w - padL - padR);
  const plotH = Math.max(60, h - padT - padB);

  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = t.bg;
  ctx.fillRect(0, 0, w, h);

  const H = Math.max(1, Math.min(PREDICTION_LENGTH, Math.round(horizon || PREDICTION_LENGTH)));
  const tailLen = Math.min(context.length, Math.max(24, historyTail));
  const ctxSlice = context.slice(context.length - tailLen);
  const totalPts = tailLen + H;

  let minY = Infinity;
  let maxY = -Infinity;
  const pushVal = (v) => {
    if (!Number.isFinite(v)) return;
    if (v < minY) minY = v;
    if (v > maxY) maxY = v;
  };
  for (const v of ctxSlice) pushVal(v);
  if (forecast) for (let i = 0; i < Math.min(forecast.length, H); i++) pushVal(forecast[i]);
  if (baselineForecast) for (let i = 0; i < Math.min(baselineForecast.length, H); i++) pushVal(baselineForecast[i]);
  if (actual) for (let i = 0; i < Math.min(actual.length, H); i++) pushVal(actual[i]);
  if (ensembleForecast) for (let i = 0; i < Math.min(ensembleForecast.length, H); i++) pushVal(ensembleForecast[i]);
  if (timestralQuantiles && timestralQuantiles.length >= TIMESTRAL_NQ) {
    const tmH = Math.min(TIMESTRAL_HORIZON, H, Math.floor(timestralQuantiles.length / TIMESTRAL_NQ));
    for (let i = 0; i < tmH; i++) {
      const base = i * TIMESTRAL_NQ;
      pushVal(timestralQuantiles[base + TIMESTRAL_Q_IDX.p05]);
      pushVal(timestralQuantiles[base + TIMESTRAL_Q_IDX.p95]);
    }
  }

  if (!Number.isFinite(minY) || !Number.isFinite(maxY)) {
    minY = 0;
    maxY = 100;
  }
  const span = Math.max(maxY - minY, Math.abs(maxY) * 0.08, 1);
  const yLo = minY - span * 0.1;
  const yHi = maxY + span * 0.12;

  const xOf = (idx) => padL + (idx / Math.max(totalPts - 1, 1)) * plotW;
  const yOf = (val) => padT + (1 - (val - yLo) / Math.max(yHi - yLo, 1e-9)) * plotH;
  const valFromY = (ly) => yLo + (1 - (ly - padT) / Math.max(plotH, 1)) * (yHi - yLo);

  const splitX = xOf(tailLen - 1);

  // Optional editable shock zone highlight (last editableTailSteps of history)
  if (editableTailSteps > 0) {
    const editStartIdx = Math.max(0, tailLen - editableTailSteps);
    const editX0 = xOf(editStartIdx);
    ctx.save();
    ctx.fillStyle = t.warn;
    ctx.globalAlpha = 0.09;
    ctx.fillRect(editX0, padT, splitX - editX0, plotH);
    ctx.strokeStyle = t.warn;
    ctx.globalAlpha = 0.5;
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(editX0, padT);
    ctx.lineTo(editX0, padT + plotH);
    ctx.stroke();
    ctx.restore();
  }

  // Shaded forecast horizon region
  ctx.save();
  ctx.fillStyle = t.bgSubtle;
  ctx.fillRect(splitX, padT, padL + plotW - splitX, plotH);
  ctx.restore();

  // Horizontal gridlines + Y-axis labels
  const yTicks = narrow ? 4 : 5;
  ctx.font = `11px ${t.fontMono}`;
  ctx.textBaseline = "middle";
  ctx.textAlign = "right";
  for (let i = 0; i <= yTicks; i++) {
    const frac = i / yTicks;
    const val = yLo + (yHi - yLo) * (1 - frac);
    const y = padT + frac * plotH;
    ctx.strokeStyle = t.border;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(padL + plotW, y);
    ctx.stroke();
    ctx.fillStyle = t.muted;
    ctx.fillText(formatCompactNum(val), padL - 6, y);
  }

  // Vertical forecast origin divider
  ctx.save();
  ctx.strokeStyle = t.borderStrong;
  ctx.setLineDash([4, 3]);
  ctx.lineWidth = 1.25;
  ctx.beginPath();
  ctx.moveTo(splitX, padT);
  ctx.lineTo(splitX, padT + plotH);
  ctx.stroke();
  ctx.restore();

  // Adaptive non-overlapping top labels
  ctx.font = `11px ${t.fontMono}`;
  ctx.textBaseline = "top";
  const leftLbl = narrow
    ? (channelLabel ? `${channelLabel} (${tailLen})` : `Hist (${tailLen})`)
    : (channelLabel ? `${channelLabel} · last ${tailLen} of 512 steps` : `Observed history (${tailLen} steps)`);
  const rightLbl = narrow
    ? (unit ? `+${H} (${unit})` : `+${H} fcst`)
    : (unit ? `+${H} forecast (${unit})` : `+${H} PatchTST forecast`);
  const leftW = ctx.measureText(leftLbl).width;
  const rightW = ctx.measureText(rightLbl).width;
  ctx.fillStyle = t.muted;
  ctx.textAlign = "left";
  ctx.fillText(leftLbl, padL + 4, 5);
  if (padL + 4 + leftW + 8 < padL + plotW - rightW) {
    ctx.textAlign = "right";
    ctx.fillStyle = t.accent;
    ctx.fillText(rightLbl, padL + plotW, 5);
  }

  // Optional Timestral-5M 21-quantile fan (80% & 95% bands + p50 line in warn color)
  if (timestralQuantiles && timestralQuantiles.length >= TIMESTRAL_NQ) {
    const tmH = Math.min(TIMESTRAL_HORIZON, H, Math.floor(timestralQuantiles.length / TIMESTRAL_NQ));
    const drawBand = (loIdx, hiIdx, alpha) => {
      ctx.save();
      ctx.fillStyle = t.warn;
      ctx.globalAlpha = alpha;
      ctx.beginPath();
      const lastObs = ctxSlice[tailLen - 1];
      if (Number.isFinite(lastObs)) ctx.moveTo(splitX, yOf(lastObs));
      for (let i = 0; i < tmH; i++) {
        const x = xOf(tailLen + i);
        const y = yOf(timestralQuantiles[i * TIMESTRAL_NQ + hiIdx]);
        if (i === 0 && !Number.isFinite(lastObs)) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      for (let i = tmH - 1; i >= 0; i--) {
        ctx.lineTo(xOf(tailLen + i), yOf(timestralQuantiles[i * TIMESTRAL_NQ + loIdx]));
      }
      if (Number.isFinite(lastObs)) ctx.lineTo(splitX, yOf(lastObs));
      ctx.closePath();
      ctx.fill();
      ctx.restore();
    };
    drawBand(TIMESTRAL_Q_IDX.p05, TIMESTRAL_Q_IDX.p95, 0.14);
    drawBand(TIMESTRAL_Q_IDX.p10, TIMESTRAL_Q_IDX.p90, 0.22);

    ctx.save();
    ctx.strokeStyle = t.warn;
    ctx.lineWidth = 2;
    ctx.setLineDash([5, 3]);
    ctx.beginPath();
    for (let i = 0; i < tmH; i++) {
      const x = xOf(tailLen + i);
      const y = yOf(timestralQuantiles[i * TIMESTRAL_NQ + TIMESTRAL_Q_IDX.p50]);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
    ctx.restore();
  }

  // Observed context line
  ctx.save();
  ctx.strokeStyle = t.fg;
  ctx.lineWidth = 1.8;
  ctx.lineJoin = "round";
  ctx.beginPath();
  let penDown = false;
  for (let i = 0; i < tailLen; i++) {
    const v = ctxSlice[i];
    if (!Number.isFinite(v)) {
      penDown = false;
      continue;
    }
    const x = xOf(i);
    const y = yOf(v);
    if (!penDown) {
      ctx.moveTo(x, y);
      penDown = true;
    } else {
      ctx.lineTo(x, y);
    }
  }
  ctx.stroke();
  ctx.restore();

  // Optional baseline / pre-shock reference forecast (dashed muted line)
  if (baselineForecast && baselineForecast.length) {
    const bLen = Math.min(baselineForecast.length, H);
    ctx.save();
    ctx.strokeStyle = t.muted;
    ctx.lineWidth = 1.5;
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    if (Number.isFinite(ctxSlice[tailLen - 1])) ctx.moveTo(splitX, yOf(ctxSlice[tailLen - 1]));
    for (let i = 0; i < bLen; i++) {
      const x = xOf(tailLen + i);
      const y = yOf(baselineForecast[i]);
      if (i === 0 && !Number.isFinite(ctxSlice[tailLen - 1])) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
    ctx.restore();
  }

  // Held-out actual ground-truth curve
  if (actual && actual.length) {
    const aLen = Math.min(actual.length, H);
    ctx.save();
    ctx.strokeStyle = t.good;
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    let started = false;
    for (let i = 0; i < aLen; i++) {
      const v = Number(actual[i]);
      if (!Number.isFinite(v)) {
        started = false;
        continue;
      }
      const x = xOf(tailLen + i);
      const y = yOf(v);
      if (!started) {
        ctx.moveTo(x, y);
        started = true;
      } else {
        ctx.lineTo(x, y);
      }
    }
    ctx.stroke();
    ctx.restore();
  }

  // Granite PatchTST forecast line (accent solid)
  if (forecast && forecast.length) {
    const fLen = Math.min(forecast.length, H);
    ctx.save();
    ctx.strokeStyle = t.accent;
    ctx.lineWidth = 2.4;
    ctx.lineJoin = "round";
    ctx.beginPath();
    if (Number.isFinite(ctxSlice[tailLen - 1])) ctx.moveTo(splitX, yOf(ctxSlice[tailLen - 1]));
    for (let i = 0; i < fLen; i++) {
      const x = xOf(tailLen + i);
      const y = yOf(forecast[i]);
      if (i === 0 && !Number.isFinite(ctxSlice[tailLen - 1])) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
    ctx.restore();
  }

  // Optional 50/50 ensemble line (Multi-model route)
  if (ensembleForecast && ensembleForecast.length) {
    const eLen = Math.min(ensembleForecast.length, H);
    ctx.save();
    ctx.strokeStyle = t.fg;
    ctx.lineWidth = 2;
    ctx.setLineDash([2, 2]);
    ctx.beginPath();
    for (let i = 0; i < eLen; i++) {
      const x = xOf(tailLen + i);
      const y = yOf(ensembleForecast[i]);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
    ctx.restore();
  }

  // Anomaly circles
  if (anomalies && anomalies.length) {
    ctx.save();
    for (const a of anomalies) {
      if (a.step < 1 || a.step > H) continue;
      const x = xOf(tailLen + a.step - 1);
      const y = yOf(a.actual);
      ctx.strokeStyle = a.severity === "critical" ? t.bad : t.warn;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(x, y, 5, 0, Math.PI * 2);
      ctx.stroke();
    }
    ctx.restore();
  }

  // Interactive selected forecast step crosshair (1..H)
  if (selectedStep != null && selectedStep >= 1 && selectedStep <= H && forecast && forecast.length >= selectedStep) {
    const idx = selectedStep - 1;
    const sx = xOf(tailLen + idx);
    const fy = yOf(forecast[idx]);
    ctx.save();
    ctx.strokeStyle = t.accent;
    ctx.lineWidth = 1.25;
    ctx.setLineDash([2, 2]);
    ctx.beginPath();
    ctx.moveTo(sx, padT);
    ctx.lineTo(sx, padT + plotH);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = t.accent;
    ctx.beginPath();
    ctx.arc(sx, fy, 4.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  }

  // Adaptive non-overlapping X-axis tick labels
  ctx.font = `11px ${t.fontMono}`;
  ctx.fillStyle = t.muted;
  ctx.textBaseline = "top";
  const xTickIndices = narrow
    ? [0, tailLen - 1, tailLen + H - 1]
    : [0, Math.floor((tailLen - 1) * 0.5), tailLen - 1, tailLen + Math.floor(H * 0.5) - 1, tailLen + H - 1];

  let lastRightEdge = -Infinity;
  for (let i = 0; i < xTickIndices.length; i++) {
    const idx = xTickIndices[i];
    const x = xOf(idx);
    const rel = idx - (tailLen - 1);
    const label = rel === 0 ? "t=0" : (rel > 0 ? `+${rel}` : `${rel}`);
    const metrics = ctx.measureText(label);
    const half = metrics.width * 0.5;
    let align = "center";
    let leftEdge = x - half;
    let rightEdge = x + half;
    if (i === 0) {
      align = "left";
      leftEdge = x;
      rightEdge = x + metrics.width;
    } else if (i === xTickIndices.length - 1) {
      align = "right";
      leftEdge = x - metrics.width;
      rightEdge = x;
    }
    if (leftEdge < lastRightEdge + 8) continue;
    ctx.textAlign = align;
    ctx.fillText(label, x, padT + plotH + 8);
    lastRightEdge = rightEdge;
  }

  return {
    padL,
    padR,
    padT,
    padB,
    plotW,
    plotH,
    tailLen,
    horizon: H,
    totalPts,
    yLo,
    yHi,
    xOf,
    yOf,
    valFromY,
    stepFromClientX(clientX) {
      const r = canvas.getBoundingClientRect();
      const lx = clientX - r.left;
      const frac = (lx - padL) / Math.max(plotW, 1);
      const pt = Math.round(frac * (totalPts - 1));
      const hStep = pt - tailLen + 1;
      if (hStep < 1 || hStep > H) return null;
      return hStep;
    },
    historyEditFromClient(clientX, clientY) {
      const r = canvas.getBoundingClientRect();
      const lx = clientX - r.left;
      const ly = clientY - r.top;
      const frac = (lx - padL) / Math.max(plotW, 1);
      const pt = Math.round(frac * (totalPts - 1));
      if (pt < 0 || pt >= tailLen) return null;
      const clampedY = Math.max(padT, Math.min(padT + plotH, ly));
      return {
        tailIndex: pt,
        contextIndex: context.length - tailLen + pt,
        value: valFromY(clampedY),
      };
    },
  };
}

/**
 * Draw a compact 7-channel sparkline card canvas (history tail + 96-step PatchTST forecast).
 */
export function drawSparkline(canvas, {
  context = [],
  forecast = null,
  actual = null,
  historyTail = 128,
  horizon = PREDICTION_LENGTH,
  active = false,
} = {}) {
  if (!canvas) return;
  const { ctx, w, h } = setupHiDpiCanvas(canvas);
  const t = readThemeTokens();
  const pad = 6;
  const plotW = Math.max(40, w - pad * 2);
  const plotH = Math.max(24, h - pad * 2);

  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = t.bg;
  ctx.fillRect(0, 0, w, h);

  const tailLen = Math.min(context.length, historyTail);
  const ctxSlice = context.slice(context.length - tailLen);
  const H = forecast ? Math.min(forecast.length, horizon) : horizon;
  const totalPts = tailLen + H;

  let minY = Infinity;
  let maxY = -Infinity;
  for (const v of ctxSlice) {
    if (Number.isFinite(v)) {
      if (v < minY) minY = v;
      if (v > maxY) maxY = v;
    }
  }
  if (forecast) {
    for (let i = 0; i < H; i++) {
      const v = forecast[i];
      if (Number.isFinite(v)) {
        if (v < minY) minY = v;
        if (v > maxY) maxY = v;
      }
    }
  }
  if (actual) {
    for (let i = 0; i < Math.min(actual.length, H); i++) {
      const v = actual[i];
      if (Number.isFinite(v)) {
        if (v < minY) minY = v;
        if (v > maxY) maxY = v;
      }
    }
  }
  if (!Number.isFinite(minY) || !Number.isFinite(maxY)) {
    minY = 0;
    maxY = 1;
  }
  const span = Math.max(maxY - minY, 1e-4);
  const yLo = minY - span * 0.1;
  const yHi = maxY + span * 0.1;

  const xOf = (idx) => pad + (idx / Math.max(totalPts - 1, 1)) * plotW;
  const yOf = (val) => pad + (1 - (val - yLo) / Math.max(yHi - yLo, 1e-9)) * plotH;
  const splitX = xOf(tailLen - 1);

  // Shaded forecast half
  ctx.fillStyle = t.bgSubtle;
  ctx.fillRect(splitX, pad, pad + plotW - splitX, plotH);

  // History line
  ctx.strokeStyle = active ? t.fg : t.muted;
  ctx.lineWidth = 1.4;
  ctx.beginPath();
  for (let i = 0; i < tailLen; i++) {
    const x = xOf(i);
    const y = yOf(ctxSlice[i]);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.stroke();

  // Optional actual truth line
  if (actual && actual.length) {
    ctx.strokeStyle = t.good;
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    for (let i = 0; i < Math.min(actual.length, H); i++) {
      const x = xOf(tailLen + i);
      const y = yOf(actual[i]);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
  }

  // PatchTST forecast line
  if (forecast && forecast.length) {
    ctx.strokeStyle = t.accent;
    ctx.lineWidth = active ? 2.0 : 1.7;
    ctx.beginPath();
    ctx.moveTo(splitX, yOf(ctxSlice[tailLen - 1]));
    for (let i = 0; i < H; i++) {
      ctx.lineTo(xOf(tailLen + i), yOf(forecast[i]));
    }
    ctx.stroke();
  }
}

/**
 * Draw the 42 Patch-12 tokens + [CLS] token visualization (for Basics route).
 */
export function drawPatchTokensChart(canvas, tokenInfo) {
  if (!canvas || !tokenInfo?.patches?.length) return;
  const { ctx, w, h } = setupHiDpiCanvas(canvas);
  const t = readThemeTokens();
  const narrow = w < 420;
  const padL = narrow ? 12 : 16;
  const padR = 12;
  const padT = 24;
  const padB = 26;
  const plotW = Math.max(80, w - padL - padR);
  const plotH = Math.max(48, h - padT - padB);

  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = t.bg;
  ctx.fillRect(0, 0, w, h);

  const patches = tokenInfo.patches;
  const totalSlots = patches.length + 1; // [CLS] + 42 patches
  const slotW = plotW / totalSlots;
  const barW = Math.max(2.5, slotW * 0.72);
  const maxAbsZ = Math.max(1.5, ...patches.map((p) => Math.abs(p.zMean)));

  ctx.font = `11px ${t.fontMono}`;
  ctx.fillStyle = t.muted;
  ctx.textBaseline = "top";
  ctx.textAlign = "left";
  ctx.fillText(
    narrow
      ? `[CLS] + 42×12 patches (43 tokens)`
      : `Token sequence: [CLS] + 42 Patch-12 tokens = 43 Transformer tokens (bar = standardized z-mean)`,
    padL,
    5,
  );

  // Baseline zero line
  const midY = padT + plotH * 0.5;
  ctx.strokeStyle = t.border;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(padL, midY);
  ctx.lineTo(padL + plotW, midY);
  ctx.stroke();

  // Slot 0: [CLS] token
  const clsX = padL + (slotW - barW) * 0.5;
  ctx.fillStyle = t.warn;
  ctx.fillRect(clsX, padT + 4, barW, plotH - 8);

  // Slots 1..42: Patch-12 tokens
  for (let i = 0; i < patches.length; i++) {
    const p = patches[i];
    const x = padL + (i + 1) * slotW + (slotW - barW) * 0.5;
    const norm = Math.max(-1, Math.min(1, p.zMean / maxAbsZ));
    const barH = Math.max(3, Math.abs(norm) * (plotH * 0.44));
    ctx.fillStyle = p.zMean >= 0 ? t.accent : t.good;
    if (p.zMean >= 0) {
      ctx.fillRect(x, midY - barH, barW, barH);
    } else {
      ctx.fillRect(x, midY, barW, barH);
    }
  }

  // Sparse non-overlapping X labels
  ctx.fillStyle = t.muted;
  ctx.textBaseline = "top";
  const labelSlots = narrow ? [0, 1, 21, 42] : [0, 1, 10, 21, 32, 42];
  let lastRight = -Infinity;
  for (const s of labelSlots) {
    const x = padL + (s + 0.5) * slotW;
    const lbl = s === 0 ? "CLS" : `P${s}`;
    const mw = ctx.measureText(lbl).width;
    const left = s === 0 ? padL : (s === 42 ? padL + plotW - mw : x - mw * 0.5);
    if (left < lastRight + 8) continue;
    ctx.textAlign = s === 0 ? "left" : (s === 42 ? "right" : "center");
    ctx.fillText(lbl, s === 0 ? padL : (s === 42 ? padL + plotW : x), padT + plotH + 7);
    lastRight = left + mw;
  }
}

/**
 * Draw horizontal channel-independence impact bars showing exact measured |Δpred| / σ
 * across all 7 channels when one channel is perturbed.
 */
export function drawChannelImpactChart(canvas, impact, channelNames = []) {
  if (!canvas || !impact?.perChannel?.length) return;
  const { ctx, w, h } = setupHiDpiCanvas(canvas);
  const t = readThemeTokens();
  const narrow = w < 420;
  const padL = narrow ? 52 : 68;
  const padR = narrow ? 54 : 66;
  const padT = 22;
  const padB = 12;
  const plotW = Math.max(60, w - padL - padR);
  const plotH = Math.max(60, h - padT - padB);

  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = t.bg;
  ctx.fillRect(0, 0, w, h);

  ctx.font = `11px ${t.fontMono}`;
  ctx.fillStyle = t.muted;
  ctx.textBaseline = "top";
  ctx.textAlign = "left";
  ctx.fillText(
    narrow ? "Max |Δpred| (% of ch σ)" : "Max forecast shift |Δpred| (% of channel σ) — target vs 6 other channels",
    padL,
    4,
  );

  const items = impact.perChannel;
  const maxPct = Math.max(10, ...items.map((x) => x.normMaxPct));
  const rowH = plotH / items.length;
  const barH = Math.max(10, rowH * 0.62);

  for (let i = 0; i < items.length; i++) {
    const it = items[i];
    const y = padT + i * rowH + (rowH - barH) * 0.5;
    const bw = Math.max(2, (it.normMaxPct / maxPct) * plotW);

    ctx.fillStyle = t.bgSubtle;
    ctx.fillRect(padL, y, plotW, barH);

    ctx.fillStyle = it.isTarget ? t.accent : t.good;
    ctx.fillRect(padL, y, bw, barH);

    ctx.fillStyle = it.isTarget ? t.fg : t.muted;
    ctx.textBaseline = "middle";
    ctx.textAlign = "right";
    ctx.fillText(channelNames[i] || `Ch ${i}`, padL - 6, y + barH * 0.5);

    ctx.textAlign = "left";
    ctx.fillStyle = it.isTarget ? t.accent : t.muted;
    ctx.fillText(`${it.normMaxPct.toFixed(2)}%`, padL + plotW + 6, y + barH * 0.5);
  }
}
