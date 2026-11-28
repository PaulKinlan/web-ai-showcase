// Front-end controller & HiDPI Canvas 2D visualizations for Timestral-5M routes:
//   - TimestralEngine: strictly FIFO-serialized outbound queue, worker-identity guards,
//     error/messageerror + load-phase error teardown for Retry, coalesced load(), and
//     immediate-reject dispose() (tagged err.isDisposed = true so user Release never flashes .err).
//   - ZeroShotRiskStageClient: lifecycle-safe FIFO client reusing models/zero-shot-text/worker.js
//     (Xenova/nli-deberta-v3-xsmall, 70 MB q8 WASM, MIT) with zero weight duplication.
//   - Theme-aware HiDPI Canvas 2D renderers strictly reading public/styles.css CSS variables
//     (ZERO raw hex literals, pure DOM builders only, zero label overlap on 360px mobile).
//   - Tracked ObjectURL download lifecycle (revokePendingDownloads on pagehide).

import {
  HORIZON,
  NQ,
  QUANTILE_INDEX,
  QUANTILE_KNOTS,
} from "./timestral-core.mjs";

const TIMESTRAL_WORKER_URL = new URL("./worker.js", import.meta.url);
const ZERO_SHOT_WORKER_URL = new URL("../zero-shot-text/worker.js", import.meta.url);

function makeDisposedError(reason) {
  const err = new Error(reason);
  err.isDisposed = true;
  return err;
}

/**
 * Lifecycle-safe client for Timestral-5M worker.js.
 * Guarantees <= 1 in-flight request per worker via a FIFO outbound queue, ignores stale
 * response IDs, tears down dead/failed workers so Retry always spawns a fresh worker, and
 * rejects all queued/in-flight promises immediately on dispose().
 */
export class TimestralEngine {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = "wasm";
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
      this.meta = {
        inputNames: msg.inputNames || ["scaled", "missing", "time_mask", "variate_mask", "positions"],
        outputNames: msg.outputNames || ["preds"],
        contextLength: msg.contextLength || 512,
        horizonLength: msg.horizonLength || HORIZON,
        quantileCount: msg.quantileCount || NQ,
      };
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      for (const w of waiters) w.resolve(this);
      this._pumpQueue();
    } else if (msg.type === "batchProgress") {
      if (msg.id != null && this._pending.has(msg.id)) {
        const job = this._pending.get(msg.id);
        job.onStep?.(msg);
      }
    } else if (msg.type === "result") {
      if (msg.id != null) {
        const job = this._pending.get(msg.id);
        if (!job) return; // Ignore stale or unmatched response IDs.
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

  /** Coalesced load(): concurrent callers share one { type: "load" } message. */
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

  /** Run a single 21-quantile Timestral-5M forecast (FIFO-serialized, non-destructive copy). */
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

  /**
   * Run a multi-window rolling backtest batch inside the worker (FIFO-serialized).
   * Returns { jobId, promise } so callers can cancel mid-batch cleanly.
   */
  rollingBacktest(series, windows, opts = {}, onStep = null) {
    if (!this.worker || !this.ready) {
      return {
        jobId: 0,
        promise: Promise.reject(new Error("Timestral-5M model is not initialised yet.")),
      };
    }
    const id = ++this._id;
    const copy = Float64Array.from(series || [], (v) => (v == null || v === "" ? Number.NaN : Number(v)));
    const payload = { type: "rollingBacktest", id, series: copy, windows, opts };
    const promise = new Promise((resolve, reject) => {
      this._queue.push({ id, payload, transfer: [copy.buffer], onStep, resolve, reject });
      this._pumpQueue();
    });
    return { jobId: id, promise };
  }

  cancelBatch(jobId) {
    if (!jobId) return;
    const qIdx = this._queue.findIndex((j) => j.id === jobId);
    if (qIdx >= 0) {
      const [removed] = this._queue.splice(qIdx, 1);
      removed.resolve({ type: "result", mode: "rollingBacktest", id: jobId, results: [], totalMs: 0, cancelled: true, device: this.device });
      return;
    }
    if (this.worker && this._inFlight === jobId) {
      try {
        this.worker.postMessage({ type: "cancel", id: jobId });
      } catch { /* ignore */ }
    }
  }

  /** Terminate the worker and immediately reject every queued and in-flight promise cleanly. */
  dispose(reason = "Timestral-5M engine released from memory") {
    this._teardownWorker(makeDisposedError(reason), { sendDispose: true });
  }
}

/**
 * Lifecycle-safe Stage 2 client reusing models/zero-shot-text/worker.js
 * (Xenova/nli-deberta-v3-xsmall, 70 MB q8 WASM, MIT) with ZERO weight duplication.
 * Adds strict outbound FIFO serialization, worker-identity guards, error/messageerror +
 * load-phase teardown for Retry, coalesced load(), and immediate-reject dispose().
 */
export class ZeroShotRiskStageClient {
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
      ? this._workerFactory(ZERO_SHOT_WORKER_URL)
      : new Worker(ZERO_SHOT_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "Zero-Shot NLI worker failed to start or crashed"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("Zero-Shot NLI worker message deserialization failed"));
    });

    this.worker = worker;
    return worker;
  }

  _teardownWorker(err) {
    this.ready = false;
    this._loading = false;
    const w = this.worker;
    this.worker = null;
    if (w) {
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
    if (this._inFlight != null || !this._queue.length || !this.worker || !this.ready) return;
    const job = this._queue.shift();
    this._inFlight = job.id;
    this._pending.set(job.id, job);
    this.worker.postMessage(job.payload);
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
      const err = new Error(msg.message || "Zero-Shot NLI worker error");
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

  classify(text, labels, multiLabel = true) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("DeBERTa-v3 Zero-Shot NLI model is not initialised yet."));
    }
    const id = ++this._id;
    const payload = { type: "run", id, text: String(text || ""), labels: [...labels], multiLabel: Boolean(multiLabel) };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, resolve, reject });
      this._pumpQueue();
    });
  }

  dispose(reason = "DeBERTa-v3 Zero-Shot NLI released from memory") {
    this._teardownWorker(makeDisposedError(reason));
  }
}

// ── Safe DOM builders & tracked Blob downloads ──

export function clearEl(node) {
  while (node && node.firstChild) {
    node.removeChild(node.firstChild);
  }
}

export function el(tag, attrs = {}, children = []) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null || v === false) continue;
    if (k === "text") node.textContent = String(v);
    else if (k === "className") node.className = String(v);
    else if (k === "dataset" && typeof v === "object") {
      for (const [dk, dv] of Object.entries(v)) node.dataset[dk] = String(dv);
    } else if (v === true) node.setAttribute(k, "");
    else node.setAttribute(k, String(v));
  }
  for (const child of Array.isArray(children) ? children : [children]) {
    if (child == null) continue;
    node.appendChild(typeof child === "string" ? document.createTextNode(child) : child);
  }
  return node;
}

const activeDownloadUrls = new Set();

export function triggerBlobDownload(blob, filename) {
  const url = URL.createObjectURL(blob);
  activeDownloadUrls.add(url);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => {
    URL.revokeObjectURL(url);
    activeDownloadUrls.delete(url);
  }, 15000);
}

export function revokePendingDownloads() {
  for (const url of activeDownloadUrls) {
    try {
      URL.revokeObjectURL(url);
    } catch { /* ignore */ }
  }
  activeDownloadUrls.clear();
}

// ── Design-system token reader (ZERO raw hex literals!) ──

function readThemeTokens() {
  const cs = getComputedStyle(document.documentElement);
  const get = (name, fallback) => cs.getPropertyValue(name).trim() || fallback;
  return {
    bg: get("--bg-raised", "Canvas"),
    bgSubtle: get("--bg-secondary", "Canvas"),
    fg: get("--color", "CanvasText"),
    muted: get("--muted", "GrayText"),
    border: get("--border", "GrayText"),
    borderStrong: get("--border-strong", "GrayText"),
    accent: get("--accent", "Highlight"),
    good: get("--good", "CanvasText"),
    warn: get("--warn", "CanvasText"),
    bad: get("--bad", "CanvasText"),
    fontMono: get("--font-mono", "ui-monospace, monospace"),
    fontBody: get("--font-body", "system-ui, sans-serif"),
  };
}

function setupHiDpiCanvas(canvas) {
  const rect = canvas.getBoundingClientRect();
  const cssW = Math.max(240, Math.round(rect.width || canvas.width || 640));
  const cssH = Math.max(120, Math.round(rect.height || canvas.height || 260));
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
 * Draw HiDPI Canvas 2D 21-quantile probabilistic fan chart with historical context, missing-value
 * gap bands, optional held-out ground truth, anomaly rings, optional +x/-x branch lines, and
 * interactive step crosshair. Guarantees zero label overlap down to 360px mobile viewports.
 */
export function drawFanChart(canvas, {
  context = [],
  quantiles = null,
  actual = null,
  horizon = HORIZON,
  historyTail = 96,
  show50 = true,
  show80 = true,
  show95 = true,
  showTruth = true,
  selectedStep = null,
  anomalies = [],
  unit = "",
  posQuantiles = null,
  negQuantiles = null,
  showBranches = false,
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

  const H = Math.max(1, Math.min(HORIZON, Math.round(horizon || HORIZON)));
  const tailLen = Math.min(context.length, Math.max(16, historyTail));
  const ctxSlice = context.slice(context.length - tailLen);
  const totalPts = tailLen + H;

  // Compute clean Y-axis bounds across visible context, active bands, and optional actuals
  let minY = Infinity;
  let maxY = -Infinity;
  const pushVal = (v) => {
    if (!Number.isFinite(v)) return;
    if (v < minY) minY = v;
    if (v > maxY) maxY = v;
  };
  for (const v of ctxSlice) pushVal(v);
  if (quantiles && quantiles.length >= H * NQ) {
    for (let i = 0; i < H; i++) {
      const base = i * NQ;
      pushVal(quantiles[base + QUANTILE_INDEX.p50]);
      if (show95) {
        pushVal(quantiles[base + QUANTILE_INDEX.p05]);
        pushVal(quantiles[base + QUANTILE_INDEX.p95]);
      } else if (show80) {
        pushVal(quantiles[base + QUANTILE_INDEX.p10]);
        pushVal(quantiles[base + QUANTILE_INDEX.p90]);
      } else if (show50) {
        pushVal(quantiles[base + QUANTILE_INDEX.p25]);
        pushVal(quantiles[base + QUANTILE_INDEX.p75]);
      }
    }
  }
  if (showBranches && posQuantiles && negQuantiles) {
    for (let i = 0; i < H; i++) {
      pushVal(posQuantiles[i * NQ + QUANTILE_INDEX.p50]);
      pushVal(negQuantiles[i * NQ + QUANTILE_INDEX.p50]);
    }
  }
  if (showTruth && actual) {
    for (let i = 0; i < Math.min(actual.length, H); i++) pushVal(actual[i]);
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

  // Shaded forecast horizon region
  const splitX = xOf(tailLen - 1);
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

  // Highlight missing-value gaps in historical context
  let gapStart = -1;
  ctx.save();
  ctx.fillStyle = t.warn;
  ctx.globalAlpha = 0.14;
  for (let i = 0; i <= tailLen; i++) {
    const isMiss = i < tailLen && !Number.isFinite(ctxSlice[i]);
    if (isMiss && gapStart < 0) gapStart = i;
    if ((!isMiss || i === tailLen) && gapStart >= 0) {
      const gx0 = xOf(Math.max(0, gapStart - 0.4));
      const gx1 = xOf(Math.min(tailLen - 1, i - 0.6));
      ctx.fillRect(gx0, padT, Math.max(3, gx1 - gx0), plotH);
      gapStart = -1;
    }
  }
  ctx.restore();

  // Vertical origin divider ("t = 0")
  ctx.save();
  ctx.strokeStyle = t.borderStrong;
  ctx.setLineDash([4, 3]);
  ctx.lineWidth = 1.25;
  ctx.beginPath();
  ctx.moveTo(splitX, padT);
  ctx.lineTo(splitX, padT + plotH);
  ctx.stroke();
  ctx.restore();

  // Top zone labels (adaptive + measured collision check so 360px screens never overlap/clip)
  ctx.font = `11px ${t.fontMono}`;
  ctx.textBaseline = "top";
  const leftLbl = narrow ? `Ctx (${tailLen})` : `Observed context (${tailLen} steps)`;
  const rightLbl = narrow
    ? (unit ? `+${H} (${unit})` : `+${H} fcst`)
    : (unit ? `+${H} forecast (${unit})` : `+${H} forecast`);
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

  // Draw nested quantile bands: 95% -> 80% -> 50%
  const drawBand = (loIdx, hiIdx, alpha) => {
    if (!quantiles || quantiles.length < H * NQ) return;
    ctx.save();
    ctx.fillStyle = t.accent;
    ctx.globalAlpha = alpha;
    ctx.beginPath();
    // Anchor band smoothly from last finite observed value if present
    const lastObs = ctxSlice.findLast ? ctxSlice.findLast(Number.isFinite) : [...ctxSlice].reverse().find(Number.isFinite);
    const hasAnchor = Number.isFinite(lastObs);
    if (hasAnchor) ctx.moveTo(splitX, yOf(lastObs));
    for (let i = 0; i < H; i++) {
      const x = xOf(tailLen + i);
      const y = yOf(quantiles[i * NQ + hiIdx]);
      if (i === 0 && !hasAnchor) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    for (let i = H - 1; i >= 0; i--) {
      const x = xOf(tailLen + i);
      const y = yOf(quantiles[i * NQ + loIdx]);
      ctx.lineTo(x, y);
    }
    if (hasAnchor) ctx.lineTo(splitX, yOf(lastObs));
    ctx.closePath();
    ctx.fill();
    ctx.restore();
  };

  if (show95) drawBand(QUANTILE_INDEX.p05, QUANTILE_INDEX.p95, 0.12);
  if (show80) drawBand(QUANTILE_INDEX.p10, QUANTILE_INDEX.p90, 0.2);
  if (show50) drawBand(QUANTILE_INDEX.p25, QUANTILE_INDEX.p75, 0.3);

  // Observed context line (breaks cleanly over NaN missing gaps)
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

  // Optional +x and mirrored -x sign-flip branch lines (for basics/ anatomy)
  if (showBranches && posQuantiles && negQuantiles) {
    const drawBranch = (arr, color, dash) => {
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.4;
      ctx.setLineDash(dash);
      ctx.beginPath();
      for (let i = 0; i < H; i++) {
        const x = xOf(tailLen + i);
        const y = yOf(arr[i * NQ + QUANTILE_INDEX.p50]);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
      ctx.restore();
    };
    drawBranch(posQuantiles, t.good, [5, 3]);
    drawBranch(negQuantiles, t.warn, [2, 3]);
  }

  // Forecast median (p50) line
  if (quantiles && quantiles.length >= H * NQ) {
    ctx.save();
    ctx.strokeStyle = t.accent;
    ctx.lineWidth = 2.4;
    ctx.lineJoin = "round";
    ctx.beginPath();
    const lastFiniteIdx = (() => {
      for (let i = tailLen - 1; i >= 0; i--) if (Number.isFinite(ctxSlice[i])) return i;
      return -1;
    })();
    if (lastFiniteIdx >= 0) {
      ctx.moveTo(xOf(lastFiniteIdx), yOf(ctxSlice[lastFiniteIdx]));
    }
    for (let i = 0; i < H; i++) {
      const x = xOf(tailLen + i);
      const y = yOf(quantiles[i * NQ + QUANTILE_INDEX.p50]);
      if (i === 0 && lastFiniteIdx < 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
    ctx.restore();
  }

  // Optional held-out ground-truth curve + dots
  if (showTruth && actual && actual.length) {
    const aLen = Math.min(actual.length, H);
    ctx.save();
    ctx.strokeStyle = t.good;
    ctx.lineWidth = 1.9;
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

    ctx.fillStyle = t.good;
    for (let i = 0; i < aLen; i++) {
      const v = Number(actual[i]);
      if (!Number.isFinite(v)) continue;
      ctx.beginPath();
      ctx.arc(xOf(tailLen + i), yOf(v), 2.5, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.restore();
  }

  // Highlight quantile-breach anomalies
  if (anomalies && anomalies.length) {
    ctx.save();
    for (const a of anomalies) {
      if (a.step < 1 || a.step > H) continue;
      const x = xOf(tailLen + a.step - 1);
      const y = yOf(a.actual);
      ctx.strokeStyle = a.severity === "critical-95" ? t.bad : t.warn;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(x, y, 5.5, 0, Math.PI * 2);
      ctx.stroke();
    }
    ctx.restore();
  }

  // Interactive selected forecast step crosshair (1..H)
  if (selectedStep != null && selectedStep >= 1 && selectedStep <= H && quantiles) {
    const idx = selectedStep - 1;
    const sx = xOf(tailLen + idx);
    const p50Y = yOf(quantiles[idx * NQ + QUANTILE_INDEX.p50]);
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
    ctx.arc(sx, p50Y, 4.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  }

  // Adaptive non-overlapping X-axis tick labels (fewer ticks on 360px mobile)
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
    stepFromClientX(clientX) {
      const r = canvas.getBoundingClientRect();
      const lx = clientX - r.left;
      const frac = (lx - padL) / Math.max(plotW, 1);
      const pt = Math.round(frac * (totalPts - 1));
      const hStep = pt - tailLen + 1;
      if (hStep < 1 || hStep > H) return null;
      return hStep;
    },
  };
}

/**
 * Draw the 16 causal Welford patch-32 normalization bars ("See inside" surface):
 * shows observed vs missing occupancy and causal Welford scale per patch P0..P15.
 */
export function drawPatchStatsChart(canvas, patchStats = []) {
  if (!canvas) return;
  const { ctx, w, h } = setupHiDpiCanvas(canvas);
  const t = readThemeTokens();
  const narrow = w < 420;
  const padL = narrow ? 34 : 42;
  const padR = 10;
  const padT = 20;
  const padB = 24;
  const plotW = Math.max(80, w - padL - padR);
  const plotH = Math.max(40, h - padT - padB);

  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = t.bg;
  ctx.fillRect(0, 0, w, h);

  const count = patchStats.length || 16;
  const maxScale = Math.max(1e-6, ...patchStats.map((p) => (p.keyValid ? p.scale : 0)));
  const slotW = plotW / count;
  const barW = Math.max(6, slotW * 0.68);

  ctx.font = `11px ${t.fontMono}`;
  ctx.fillStyle = t.muted;
  ctx.textAlign = "left";
  ctx.textBaseline = "top";
  ctx.fillText(
    narrow ? "16 patches · Welford σ" : "16 causal patches (32 steps each · height = Welford σ)",
    padL,
    4,
  );

  for (let i = 0; i < count; i++) {
    const p = patchStats[i] || { observedCount: 0, missingCount: 32, scale: 0, keyValid: false };
    const x = padL + i * slotW + (slotW - barW) * 0.5;
    const barH = p.keyValid ? Math.max(4, (p.scale / maxScale) * (plotH - 6)) : 4;
    const y = padT + plotH - barH;

    // Background slot frame
    ctx.fillStyle = t.bgSubtle;
    ctx.fillRect(x, padT, barW, plotH);

    // Causal scale fill (muted if left-pad inactive, warn if partial missing, accent if full)
    ctx.save();
    if (!p.keyValid) {
      ctx.fillStyle = t.border;
    } else if (p.missingCount > 0) {
      ctx.fillStyle = t.warn;
      ctx.globalAlpha = 0.78;
    } else {
      ctx.fillStyle = t.accent;
      ctx.globalAlpha = 0.78;
    }
    ctx.fillRect(x, y, barW, barH);
    ctx.restore();

    // Non-overlapping X labels (every 2nd or 4th patch)
    const step = narrow ? 4 : 2;
    if (i % step === 0 || i === count - 1) {
      ctx.fillStyle = t.muted;
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      ctx.fillText(`P${i}`, x + barW * 0.5, padT + plotH + 6);
    }
  }
}

/**
 * Draw the full 21-knot empirical CDF curve (0.01..0.99) for a single forecast step h.
 */
export function drawQuantileCdfChart(canvas, allQuantiles = [], { actualValue = null, stepIndex = 1, unit = "" } = {}) {
  if (!canvas) return;
  const { ctx, w, h } = setupHiDpiCanvas(canvas);
  const t = readThemeTokens();
  const padL = 44;
  const padR = 14;
  const padT = 22;
  const padB = 28;
  const plotW = Math.max(80, w - padL - padR);
  const plotH = Math.max(50, h - padT - padB);

  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = t.bg;
  ctx.fillRect(0, 0, w, h);

  if (!allQuantiles || allQuantiles.length < NQ) {
    ctx.font = `12px ${t.fontBody}`;
    ctx.fillStyle = t.muted;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText("Run inference to inspect the 21-quantile CDF", w * 0.5, h * 0.5);
    return;
  }

  let minX = Math.min(...allQuantiles);
  let maxX = Math.max(...allQuantiles);
  if (Number.isFinite(actualValue)) {
    minX = Math.min(minX, actualValue);
    maxX = Math.max(maxX, actualValue);
  }
  const span = Math.max(maxX - minX, 1e-4);
  minX -= span * 0.08;
  maxX += span * 0.08;

  const xOf = (v) => padL + ((v - minX) / Math.max(maxX - minX, 1e-9)) * plotW;
  const yOf = (tau) => padT + (1 - tau) * plotH;

  // Grid at 0.1, 0.5, 0.9
  ctx.font = `11px ${t.fontMono}`;
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (const tau of [0.1, 0.5, 0.9]) {
    const y = yOf(tau);
    ctx.strokeStyle = t.border;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(padL + plotW, y);
    ctx.stroke();
    ctx.fillStyle = t.muted;
    ctx.fillText(`p${Math.round(tau * 100)}`, padL - 6, y);
  }

  // Highlight 80% [p10, p90] shaded zone
  const x10 = xOf(allQuantiles[QUANTILE_INDEX.p10]);
  const x90 = xOf(allQuantiles[QUANTILE_INDEX.p90]);
  ctx.save();
  ctx.fillStyle = t.accent;
  ctx.globalAlpha = 0.12;
  ctx.fillRect(x10, padT, Math.max(2, x90 - x10), plotH);
  ctx.restore();

  // CDF curve + 21 knot markers
  ctx.strokeStyle = t.accent;
  ctx.lineWidth = 2;
  ctx.beginPath();
  for (let j = 0; j < NQ; j++) {
    const x = xOf(allQuantiles[j]);
    const y = yOf(QUANTILE_KNOTS[j]);
    if (j === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.stroke();

  ctx.fillStyle = t.accent;
  for (let j = 0; j < NQ; j++) {
    const x = xOf(allQuantiles[j]);
    const y = yOf(QUANTILE_KNOTS[j]);
    ctx.beginPath();
    ctx.arc(x, y, j === QUANTILE_INDEX.p50 ? 4 : 2.5, 0, Math.PI * 2);
    ctx.fill();
  }

  // Optional actual truth vertical marker
  if (Number.isFinite(actualValue)) {
    const ax = xOf(actualValue);
    ctx.save();
    ctx.strokeStyle = t.good;
    ctx.lineWidth = 2;
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    ctx.moveTo(ax, padT);
    ctx.lineTo(ax, padT + plotH);
    ctx.stroke();
    ctx.restore();
  }

  // Header + X bounds
  ctx.font = `11px ${t.fontMono}`;
  ctx.textBaseline = "top";
  ctx.textAlign = "left";
  ctx.fillStyle = t.muted;
  ctx.fillText(`Step +${stepIndex} CDF (21 knots)${unit ? ` · ${unit}` : ""}`, padL, 4);

  ctx.textAlign = "left";
  ctx.fillText(formatCompactNum(minX), padL, padT + plotH + 8);
  ctx.textAlign = "center";
  ctx.fillStyle = t.accent;
  ctx.fillText(`p50=${formatCompactNum(allQuantiles[QUANTILE_INDEX.p50])}`, padL + plotW * 0.5, padT + plotH + 8);
  ctx.textAlign = "right";
  ctx.fillStyle = t.muted;
  ctx.fillText(formatCompactNum(maxX), padL + plotW, padT + plotH + 8);
}

/**
 * Draw horizontal Stage 2 Zero-Shot NLI risk posture confidence bars on multi-model/.
 */
export function drawRiskBarsChart(canvas, scored = []) {
  if (!canvas) return;
  const { ctx, w, h } = setupHiDpiCanvas(canvas);
  const t = readThemeTokens();
  const narrow = w < 440;
  const padL = 12;
  const padR = 54;
  const padT = 14;
  const padB = 10;

  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = t.bg;
  ctx.fillRect(0, 0, w, h);

  if (!scored.length) {
    ctx.font = `12px ${t.fontBody}`;
    ctx.fillStyle = t.muted;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    if (narrow) {
      ctx.fillText("Run Stage 2 (DeBERTa-v3 NLI)", w * 0.5, h * 0.5 - 9);
      ctx.fillText("to classify risk postures", w * 0.5, h * 0.5 + 9);
    } else {
      ctx.fillText("Run Stage 2 (DeBERTa-v3 Zero-Shot NLI) to classify forecast risk postures", w * 0.5, h * 0.5);
    }
    return;
  }

  const rowH = Math.max(32, Math.floor((h - padT - padB) / scored.length));
  const barMaxW = Math.max(60, w - padL - padR);

  for (let i = 0; i < scored.length; i++) {
    const item = scored[i];
    const y0 = padT + i * rowH;
    const pct = Math.max(0, Math.min(1, Number(item.score) || 0));
    const maxChars = narrow ? 36 : 62;
    const label = item.label.length > maxChars ? `${item.label.slice(0, maxChars - 1)}…` : item.label;

    ctx.font = `12px ${t.fontBody}`;
    ctx.fillStyle = t.fg;
    ctx.textAlign = "left";
    ctx.textBaseline = "top";
    ctx.fillText(label, padL, y0);

    const barY = y0 + 16;
    const barH = Math.max(8, rowH - 22);
    ctx.fillStyle = t.bgSubtle;
    ctx.fillRect(padL, barY, barMaxW, barH);

    ctx.fillStyle = i === 0 ? t.accent : t.borderStrong;
    ctx.fillRect(padL, barY, Math.max(2, barMaxW * pct), barH);

    ctx.font = `11px ${t.fontMono}`;
    ctx.fillStyle = i === 0 ? t.accent : t.muted;
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    ctx.fillText(`${(pct * 100).toFixed(1)}%`, w - 10, barY + barH * 0.5);
  }
}
