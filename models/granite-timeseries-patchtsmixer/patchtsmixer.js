// Front-end controller, worker clients, and theme-aware HiDPI Canvas 2D visualizations for
// IBM Granite Time-Series PatchTSMixer (onnx-community/granite-timeseries-patchtsmixer).
//
// Invariants enforced:
//   - Pure DOM builders only (zero HTML string injection)
//   - Semantic design tokens only (Canvas 2D reads public/styles.css CSS custom properties live)
//   - Strictly FIFO-serialized worker clients with coalesced load(), worker-identity guards,
//     error/messageerror teardown for Retry, and immediate-reject dispose() tagged isDisposed +
//     cancelledByEpoch so intentional Release never flashes .status.err
//   - Stage 2 PatchTSTStageClient reuses ../granite-timeseries-patchtst/worker.js directly
//   - Tracked ObjectURL downloads revoked cleanly on pagehide

import {
  CONTEXT_LENGTH,
  NUM_CHANNELS,
  NUM_PATCHES,
  PATCH_LENGTH,
  PATCH_STRIDE,
  PREDICTION_LENGTH,
  unpackPredictions,
} from "./patchtsmixer-core.mjs";

const PATCHTSMIXER_WORKER_URL = new URL("./worker.js", import.meta.url);
const PATCHTST_STAGE2_WORKER_URL = new URL("../granite-timeseries-patchtst/worker.js", import.meta.url);

function makeDisposedError(reason) {
  const err = new Error(reason);
  err.isDisposed = true;
  err.cancelledByEpoch = true;
  return err;
}

/** Yield back to the browser event loop (modern-web-guidance: break-up-long-tasks). */
export async function yieldToMain() {
  if (typeof globalThis !== "undefined" && globalThis.scheduler && typeof globalThis.scheduler.yield === "function") {
    await globalThis.scheduler.yield();
    return;
  }
  await new Promise((resolve) => setTimeout(resolve, 0));
}

// ── Stage 1 Client: IBM Granite PatchTSMixer Worker (0.29 MB int8 WASM) ──────

export class PatchTSMixerEngine {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = "wasm";
    this.dtype = "int8";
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
      ? this._workerFactory(PATCHTSMIXER_WORKER_URL)
      : new Worker(PATCHTSMIXER_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "Granite PatchTSMixer worker failed to start or crashed"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("Granite PatchTSMixer worker message deserialization failed"));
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
          // Ignore postMessage failure during teardown.
        }
      }
      try {
        w.terminate();
      } catch {
        // Ignore terminate failure.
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
      this.dtype = msg.dtype || "int8";
      this.meta = {
        contextLength: msg.contextLength || CONTEXT_LENGTH,
        predictionLength: msg.predictionLength || PREDICTION_LENGTH,
        numChannels: msg.numChannels || NUM_CHANNELS,
        patchLength: msg.patchLength || PATCH_LENGTH,
        patchStride: msg.patchStride || PATCH_STRIDE,
        numPatches: msg.numPatches || NUM_PATCHES,
        dModel: msg.dModel || 48,
        numLayers: msg.numLayers || 2,
        mixerMode: msg.mixerMode || "common_channel",
      };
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
        if (msg.mode === "forecast" && msg.predictions) {
          const unpacked = unpackPredictions(msg.predictions);
          job.resolve({
            ...msg,
            byChannel: unpacked.byChannel,
            nanCount: msg.nanCount ?? unpacked.nanCount,
          });
        } else {
          job.resolve(msg);
        }
        this._pumpQueue();
      }
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "Granite PatchTSMixer worker error");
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

  forecast(pastValues) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Granite PatchTSMixer model is not initialised yet."));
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

  dispose(reason = "Granite PatchTSMixer engine released from memory") {
    this._teardownWorker(makeDisposedError(reason), { sendDispose: true });
  }
}

// ── Stage 2 Client: Reused Built Granite PatchTST Worker (0.77 MB q8 WASM) ───

export class PatchTSTStageClient {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = "wasm";
    this.dtype = "q8";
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
      ? this._workerFactory(PATCHTST_STAGE2_WORKER_URL)
      : new Worker(PATCHTST_STAGE2_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "Stage 2 Granite PatchTST worker failed to start or crashed"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("Stage 2 Granite PatchTST worker message deserialization failed"));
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
          // Ignore postMessage failure during teardown.
        }
      }
      try {
        w.terminate();
      } catch {
        // Ignore terminate failure.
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
      this.dtype = msg.dtype || "q8";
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
        if (msg.mode === "forecast" && msg.predictions) {
          const unpacked = unpackPredictions(msg.predictions);
          job.resolve({
            ...msg,
            byChannel: unpacked.byChannel,
            nanCount: msg.nanCount ?? unpacked.nanCount,
          });
        } else {
          job.resolve(msg);
        }
        this._pumpQueue();
      }
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "Stage 2 Granite PatchTST worker error");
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

  forecast(pastValues) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Stage 2 Granite PatchTST model is not initialised yet."));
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

  dispose(reason = "Stage 2 Granite PatchTST released from memory") {
    this._teardownWorker(makeDisposedError(reason), { sendDispose: true });
  }
}

// ── Pure DOM Helpers & Tracked Downloads ─────────────────────────────────────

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
      for (const [dk, dv] of Object.entries(v)) node.dataset[dk] = String(dv);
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

const pendingDownloadUrls = new Set();

export function exportTextFile(filename, content, mimeType = "text/plain;charset=utf-8") {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  pendingDownloadUrls.add(url);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => {
    if (pendingDownloadUrls.delete(url)) {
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

export function subscribeColorScheme(onChange) {
  if (typeof window === "undefined" || typeof window.matchMedia !== "function") return () => {};
  const mql = window.matchMedia("(prefers-color-scheme: dark)");
  const handler = () => onChange();
  if (typeof mql.addEventListener === "function") {
    mql.addEventListener("change", handler);
    return () => mql.removeEventListener("change", handler);
  }
  return () => {};
}

// ── Theme Token Resolution (Zero Raw Hex) ────────────────────────────────────

function readTheme() {
  const cs = getComputedStyle(document.documentElement);
  const v = (name, fallback) => cs.getPropertyValue(name).trim() || fallback;
  return {
    bg: v("--bg-raised", "Canvas"),
    bgSec: v("--bg-secondary", "Canvas"),
    border: v("--border", "GrayText"),
    borderStrong: v("--border-strong", "GrayText"),
    ink: v("--color", "CanvasText"),
    muted: v("--muted", "GrayText"),
    accent: v("--accent", "Highlight"),
    good: v("--good", "CanvasText"),
    bad: v("--bad", "CanvasText"),
    warn: v("--warn", "CanvasText"),
    mono: v("--font-mono", "ui-monospace, monospace"),
  };
}

function prepCanvas(canvas, fallbackHeight = 260) {
  const rect = canvas.getBoundingClientRect();
  const cssW = Math.max(240, Math.round(rect.width || canvas.width || 640));
  const cssH = Math.max(80, Math.round(rect.height || canvas.height || fallbackHeight));
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  if (canvas.width !== Math.round(cssW * dpr) || canvas.height !== Math.round(cssH * dpr)) {
    canvas.width = Math.round(cssW * dpr);
    canvas.height = Math.round(cssH * dpr);
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w: cssW, h: cssH, theme: readTheme() };
}

function fmtAxis(val) {
  if (!Number.isFinite(val)) return "0";
  const abs = Math.abs(val);
  if (abs >= 1000) return `${(val / 1000).toFixed(1)}k`;
  if (abs >= 100) return val.toFixed(0);
  if (abs >= 10) return val.toFixed(1);
  return val.toFixed(2);
}

// ── Canvas 1: Main Forecast Horizon Chart (Interactive Crosshair) ────────────

export function drawForecastChart(
  canvas,
  {
    history = [],
    tailSteps = 192,
    forecast = null,
    secondaryForecast = null,
    actual = null,
    naive = null,
    anomalies = null,
    selectedStep = null,
    channelLabel = "",
    unit = "",
    forecastLabel = "PatchTSMixer (+96)",
  } = {},
) {
  const { ctx, w, h, theme } = prepCanvas(canvas, 270);
  ctx.fillStyle = theme.bg;
  ctx.fillRect(0, 0, w, h);

  const histLen = Math.min(history.length, Math.max(32, tailSteps));
  const histSlice = history.slice(history.length - histLen);
  const fLen = forecast?.length || PREDICTION_LENGTH;
  const totalPts = histLen + fLen;

  const padL = w < 420 ? 44 : 54;
  const padR = 14;
  const padT = 22;
  const padB = 28;
  const plotW = Math.max(80, w - padL - padR);
  const plotH = Math.max(60, h - padT - padB);

  let yMin = Infinity;
  let yMax = -Infinity;
  const scan = (arr) => {
    if (!arr) return;
    for (let i = 0; i < arr.length; i++) {
      const v = arr[i];
      if (!Number.isFinite(v)) continue;
      if (v < yMin) yMin = v;
      if (v > yMax) yMax = v;
    }
  };
  scan(histSlice);
  scan(forecast);
  scan(secondaryForecast);
  scan(actual);
  scan(naive);
  if (!Number.isFinite(yMin) || !Number.isFinite(yMax)) {
    yMin = 0;
    yMax = 1;
  }
  const span = Math.max(1e-4, yMax - yMin);
  yMin -= span * 0.1;
  yMax += span * 0.12;

  const xAt = (idx) => padL + (idx / Math.max(1, totalPts - 1)) * plotW;
  const yAt = (v) => padT + ((yMax - v) / (yMax - yMin)) * plotH;
  const splitX = xAt(histLen - 1);

  // Shaded forecast region
  ctx.fillStyle = theme.bgSec;
  ctx.fillRect(splitX, padT, padL + plotW - splitX, plotH);

  // Horizontal grid + Y ticks
  ctx.font = `11px ${theme.mono}`;
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (let i = 0; i <= 4; i++) {
    const frac = i / 4;
    const y = padT + frac * plotH;
    const val = yMax - frac * (yMax - yMin);
    ctx.strokeStyle = theme.border;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(padL + plotW, y);
    ctx.stroke();

    ctx.fillStyle = theme.muted;
    ctx.fillText(fmtAxis(val), padL - 6, y);
  }

  // Boundary divider at t = 0
  ctx.strokeStyle = theme.borderStrong;
  ctx.lineWidth = 1;
  ctx.setLineDash([4, 3]);
  ctx.beginPath();
  ctx.moveTo(splitX, padT);
  ctx.lineTo(splitX, padT + plotH);
  ctx.stroke();
  ctx.setLineDash([]);

  const drawLine = (arr, startIdx, color, width = 2, dash = []) => {
    if (!arr || !arr.length) return;
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.lineJoin = "round";
    ctx.setLineDash(dash);
    ctx.beginPath();
    let started = false;
    for (let i = 0; i < arr.length; i++) {
      const v = arr[i];
      if (!Number.isFinite(v)) {
        started = false;
        continue;
      }
      const x = xAt(startIdx + i);
      const y = yAt(v);
      if (!started) {
        ctx.moveTo(x, y);
        started = true;
      } else {
        ctx.lineTo(x, y);
      }
    }
    ctx.stroke();
    ctx.restore();
  };

  // History
  drawLine(histSlice, 0, theme.ink, 1.8);
  // Seasonal naive reference
  if (naive) drawLine(naive, histLen, theme.muted, 1.4, [4, 4]);
  // Secondary forecast (e.g., ablated or stressed curve)
  if (secondaryForecast) drawLine(secondaryForecast, histLen, theme.warn, 2.0, [6, 3]);
  // Held-out actual
  if (actual) drawLine(actual, histLen, theme.good, 2.0);
  // Primary PatchTSMixer forecast
  if (forecast) drawLine(forecast, histLen, theme.accent, 2.4);

  // Optional anomaly breach rings
  if (Array.isArray(anomalies) && anomalies.length) {
    for (const a of anomalies.slice(0, 18)) {
      const stepIdx = a.step - 1;
      if (stepIdx < 0 || stepIdx >= fLen) continue;
      const x = xAt(histLen + stepIdx);
      const y = yAt(a.actual);
      ctx.beginPath();
      ctx.arc(x, y, a.severity === "critical" ? 4.5 : 3.5, 0, Math.PI * 2);
      ctx.strokeStyle = a.severity === "critical" ? theme.bad : theme.warn;
      ctx.lineWidth = 1.8;
      ctx.stroke();
    }
  }

  // Interactive crosshair at selectedStep (1..fLen)
  if (selectedStep != null && selectedStep >= 1 && selectedStep <= fLen && forecast) {
    const idx = selectedStep - 1;
    const cx = xAt(histLen + idx);
    ctx.strokeStyle = theme.accent;
    ctx.lineWidth = 1;
    ctx.setLineDash([2, 2]);
    ctx.beginPath();
    ctx.moveTo(cx, padT);
    ctx.lineTo(cx, padT + plotH);
    ctx.stroke();
    ctx.setLineDash([]);

    const fy = yAt(forecast[idx]);
    ctx.fillStyle = theme.accent;
    ctx.beginPath();
    ctx.arc(cx, fy, 4, 0, Math.PI * 2);
    ctx.fill();

    if (actual && Number.isFinite(actual[idx])) {
      ctx.fillStyle = theme.good;
      ctx.beginPath();
      ctx.arc(cx, yAt(actual[idx]), 3.5, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  // Top header annotation (collision-free even at 360px)
  ctx.fillStyle = theme.muted;
  ctx.font = `11px ${theme.mono}`;
  ctx.textAlign = "left";
  ctx.textBaseline = "top";
  const titleText = unit ? `${channelLabel} (${unit})` : channelLabel;
  ctx.fillText(titleText.slice(0, w < 420 ? 22 : 44), padL, 5);
  ctx.textAlign = "right";
  ctx.fillStyle = theme.accent;
  ctx.fillText(forecastLabel.slice(0, w < 420 ? 20 : 34), padL + plotW, 5);

  // Bottom X labels
  ctx.fillStyle = theme.muted;
  ctx.textBaseline = "bottom";
  ctx.textAlign = "left";
  ctx.fillText(`-${histLen}`, padL, h - 6);
  ctx.textAlign = "center";
  ctx.fillText("t=0", splitX, h - 6);
  ctx.textAlign = "right";
  ctx.fillText(`+${fLen}`, padL + plotW, h - 6);

  return {
    stepFromClientX(clientX) {
      const rect = canvas.getBoundingClientRect();
      const x = clientX - rect.left;
      if (x < splitX) return 1;
      const frac = Math.max(0, Math.min(1, (x - splitX) / Math.max(1, padL + plotW - splitX)));
      return Math.max(1, Math.min(fLen, Math.round(frac * (fLen - 1)) + 1));
    },
  };
}

// ── Canvas 2: Compact Synchronized Sparkline ─────────────────────────────────

export function drawSparkline(canvas, { history = [], forecast = null, actual = null } = {}) {
  const { ctx, w, h, theme } = prepCanvas(canvas, 56);
  ctx.fillStyle = theme.bgSec;
  ctx.fillRect(0, 0, w, h);

  const tail = history.slice(-96);
  const fLen = forecast?.length || PREDICTION_LENGTH;
  const total = tail.length + fLen;
  let yMin = Infinity;
  let yMax = -Infinity;
  for (const arr of [tail, forecast, actual]) {
    if (!arr) continue;
    for (let i = 0; i < arr.length; i++) {
      const v = arr[i];
      if (!Number.isFinite(v)) continue;
      if (v < yMin) yMin = v;
      if (v > yMax) yMax = v;
    }
  }
  if (!Number.isFinite(yMin)) {
    yMin = 0;
    yMax = 1;
  }
  const pad = 4;
  const span = Math.max(1e-4, yMax - yMin);
  const xAt = (i) => pad + (i / Math.max(1, total - 1)) * (w - pad * 2);
  const yAt = (v) => pad + ((yMax - v) / span) * (h - pad * 2);

  const splitX = xAt(tail.length - 1);
  ctx.strokeStyle = theme.border;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(splitX, 2);
  ctx.lineTo(splitX, h - 2);
  ctx.stroke();

  const trace = (arr, offset, color, lw) => {
    if (!arr?.length) return;
    ctx.strokeStyle = color;
    ctx.lineWidth = lw;
    ctx.beginPath();
    for (let i = 0; i < arr.length; i++) {
      const x = xAt(offset + i);
      const y = yAt(arr[i]);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
  };
  trace(tail, 0, theme.ink, 1.3);
  if (actual) trace(actual, tail.length, theme.good, 1.3);
  if (forecast) trace(forecast, tail.length, theme.accent, 1.8);
}

// ── Canvas 3: Patch-16 × 32 Context Window Strip (Basics) ────────────────────

export function drawPatch16Strip(canvas, { tokenInfo = null, highlightTailPatches = 6 } = {}) {
  const { ctx, w, h, theme } = prepCanvas(canvas, 175);
  ctx.fillStyle = theme.bg;
  ctx.fillRect(0, 0, w, h);
  if (!tokenInfo?.patches?.length) return;

  const padL = 34;
  const padR = 12;
  const padT = 22;
  const padB = 26;
  const plotW = Math.max(80, w - padL - padR);
  const plotH = Math.max(40, h - padT - padB);
  const n = tokenInfo.patches.length;
  const gap = Math.max(1, Math.floor(plotW / (n * 5)));
  const barW = Math.max(3, (plotW - gap * (n - 1)) / n);
  const maxStd = tokenInfo.maxPatchStd || 1;

  for (let i = 0; i < n; i++) {
    const p = tokenInfo.patches[i];
    const norm = Math.max(0.08, Math.min(1, p.std / maxStd));
    const bh = norm * plotH;
    const x = padL + i * (barW + gap);
    const y = padT + (plotH - bh);
    const isTail = i >= n - highlightTailPatches;
    ctx.fillStyle = isTail ? theme.warn : theme.accent;
    ctx.fillRect(x, y, barW, bh);
  }

  ctx.strokeStyle = theme.border;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(padL, padT + plotH);
  ctx.lineTo(padL + plotW, padT + plotH);
  ctx.stroke();

  ctx.font = `11px ${theme.mono}`;
  ctx.fillStyle = theme.muted;
  ctx.textAlign = "left";
  ctx.textBaseline = "top";
  ctx.fillText("32 Patch-16 tokens (512 steps · 0 remainder)", padL, 5);
  ctx.textBaseline = "bottom";
  ctx.fillText("P0 (t=0..15)", padL, h - 5);
  ctx.textAlign = "right";
  ctx.fillText("P31 (t=496..511)", padL + plotW, h - 5);
}

// ── Canvas 4: 1-Exogenous vs 3-Exogenous Ablation Shift Bars (Basics) ────────

export function drawAblationShiftChart(canvas, { shift1 = null, shift3 = null, channelNames = [] } = {}) {
  const { ctx, w, h, theme } = prepCanvas(canvas, 220);
  ctx.fillStyle = theme.bg;
  ctx.fillRect(0, 0, w, h);
  if (!shift1?.rows?.length) return;

  const padL = 52;
  const padR = 14;
  const padT = 24;
  const padB = 30;
  const plotW = Math.max(80, w - padL - padR);
  const plotH = Math.max(60, h - padT - padB);

  let maxPct = 1;
  for (const r of shift1.rows) if (r.normPct > maxPct) maxPct = r.normPct;
  if (shift3?.rows) {
    for (const r of shift3.rows) if (r.normPct > maxPct) maxPct = r.normPct;
  }
  maxPct = Math.ceil(maxPct * 1.15);

  const groupW = plotW / NUM_CHANNELS;
  const barW = Math.max(6, Math.min(20, groupW * 0.34));

  ctx.font = `11px ${theme.mono}`;
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (let i = 0; i <= 3; i++) {
    const y = padT + (i / 3) * plotH;
    const val = maxPct * (1 - i / 3);
    ctx.strokeStyle = theme.border;
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(padL + plotW, y);
    ctx.stroke();
    ctx.fillStyle = theme.muted;
    ctx.fillText(`${val.toFixed(0)}%`, padL - 6, y);
  }

  for (let c = 0; c < NUM_CHANNELS; c++) {
    const r1 = shift1.rows[c];
    const r3 = shift3?.rows?.[c] || null;
    const cx = padL + (c + 0.5) * groupW;
    const h1 = Math.max(2, (r1.normPct / maxPct) * plotH);
    ctx.fillStyle = r1.role === "ablated" ? theme.accent : theme.good;
    ctx.fillRect(cx - barW - 1, padT + plotH - h1, barW, h1);

    if (r3) {
      const h3 = Math.max(2, (r3.normPct / maxPct) * plotH);
      ctx.fillStyle = r3.role === "ablated" ? theme.warn : theme.bad;
      ctx.fillRect(cx + 1, padT + plotH - h3, barW, h3);
    }

    ctx.fillStyle = c === shift1.targetChannel ? theme.accent : theme.muted;
    ctx.textAlign = "center";
    ctx.textBaseline = "bottom";
    const lbl = (channelNames[c] || `C${c}`).slice(0, 5);
    ctx.fillText(lbl, cx, h - 6);
  }

  ctx.textAlign = "left";
  ctx.textBaseline = "top";
  ctx.fillStyle = theme.muted;
  ctx.fillText("Max forecast shift (% of channel σ): 1-exog vs 3-exog", padL, 5);
}

// ── Canvas 5: 5-Regime Stress Suite MAE Bar Chart (Wild) ─────────────────────

export function drawStressBarsChart(canvas, { baseMae = 0, regimeResults = [], selectedRegimeId = null } = {}) {
  const { ctx, w, h, theme } = prepCanvas(canvas, 210);
  ctx.fillStyle = theme.bg;
  ctx.fillRect(0, 0, w, h);
  if (!regimeResults.length) return;

  const entries = [
    { id: "baseline", label: "Baseline", mae: baseMae },
    ...regimeResults.map((r) => ({ id: r.id, label: r.shortLabel, mae: r.channelMae ?? 0 })),
  ];
  let maxVal = 0.01;
  for (const e of entries) if (e.mae > maxVal) maxVal = e.mae;
  maxVal *= 1.18;

  const padL = w < 420 ? 96 : 122;
  const padR = 54;
  const padT = 22;
  const padB = 14;
  const plotW = Math.max(60, w - padL - padR);
  const rowH = Math.max(20, (h - padT - padB) / entries.length);

  ctx.font = `11px ${theme.mono}`;
  ctx.fillStyle = theme.muted;
  ctx.textAlign = "left";
  ctx.textBaseline = "top";
  ctx.fillText("Focused channel MAE across clean baseline & 5 stress regimes", 8, 5);

  entries.forEach((e, idx) => {
    const y = padT + idx * rowH + 4;
    const bh = Math.max(12, rowH - 8);
    const bw = Math.max(3, (e.mae / maxVal) * plotW);
    const isBase = e.id === "baseline";
    const isSel = e.id === selectedRegimeId;

    ctx.fillStyle = isSel ? theme.accent : theme.ink;
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    ctx.fillText(e.label, padL - 8, y + bh / 2);

    ctx.fillStyle = isBase ? theme.good : isSel ? theme.accent : theme.warn;
    ctx.fillRect(padL, y, bw, bh);

    ctx.fillStyle = theme.muted;
    ctx.textAlign = "left";
    ctx.fillText(fmtAxis(e.mae), padL + bw + 6, y + bh / 2);
  });
}

// ── Canvas 6: Multi-Model PatchTSMixer vs PatchTST + Ensemble Chart ──────────

export function drawMultiModelChart(
  canvas,
  {
    history = [],
    tsmForecast = null,
    tstForecast = null,
    ensembleForecast = null,
    actual = null,
    channelLabel = "",
    unit = "",
  } = {},
) {
  const { ctx, w, h, theme } = prepCanvas(canvas, 280);
  ctx.fillStyle = theme.bg;
  ctx.fillRect(0, 0, w, h);

  const histLen = Math.min(history.length, 144);
  const histSlice = history.slice(history.length - histLen);
  const fLen = PREDICTION_LENGTH;
  const total = histLen + fLen;

  const padL = w < 420 ? 44 : 54;
  const padR = 14;
  const padT = 22;
  const padB = 28;
  const plotW = Math.max(80, w - padL - padR);
  const plotH = Math.max(60, h - padT - padB);

  let yMin = Infinity;
  let yMax = -Infinity;
  for (const arr of [histSlice, tsmForecast, tstForecast, ensembleForecast, actual]) {
    if (!arr) continue;
    for (let i = 0; i < arr.length; i++) {
      const v = arr[i];
      if (!Number.isFinite(v)) continue;
      if (v < yMin) yMin = v;
      if (v > yMax) yMax = v;
    }
  }
  if (!Number.isFinite(yMin)) {
    yMin = 0;
    yMax = 1;
  }
  const span = Math.max(1e-4, yMax - yMin);
  yMin -= span * 0.1;
  yMax += span * 0.12;

  const xAt = (idx) => padL + (idx / Math.max(1, total - 1)) * plotW;
  const yAt = (v) => padT + ((yMax - v) / (yMax - yMin)) * plotH;
  const splitX = xAt(histLen - 1);

  ctx.fillStyle = theme.bgSec;
  ctx.fillRect(splitX, padT, padL + plotW - splitX, plotH);

  ctx.font = `11px ${theme.mono}`;
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (let i = 0; i <= 4; i++) {
    const frac = i / 4;
    const y = padT + frac * plotH;
    const val = yMax - frac * (yMax - yMin);
    ctx.strokeStyle = theme.border;
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(padL + plotW, y);
    ctx.stroke();
    ctx.fillStyle = theme.muted;
    ctx.fillText(fmtAxis(val), padL - 6, y);
  }

  ctx.strokeStyle = theme.borderStrong;
  ctx.setLineDash([4, 3]);
  ctx.beginPath();
  ctx.moveTo(splitX, padT);
  ctx.lineTo(splitX, padT + plotH);
  ctx.stroke();
  ctx.setLineDash([]);

  const trace = (arr, start, color, lw, dash = []) => {
    if (!arr?.length) return;
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = lw;
    ctx.lineJoin = "round";
    ctx.setLineDash(dash);
    ctx.beginPath();
    for (let i = 0; i < arr.length; i++) {
      const v = arr[i];
      if (!Number.isFinite(v)) continue;
      const x = xAt(start + i);
      const y = yAt(v);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
    ctx.restore();
  };

  trace(histSlice, 0, theme.ink, 1.7);
  if (actual) trace(actual, histLen, theme.good, 2.0);
  if (tstForecast) trace(tstForecast, histLen, theme.warn, 2.1);
  if (tsmForecast) trace(tsmForecast, histLen, theme.accent, 2.3);
  if (ensembleForecast) trace(ensembleForecast, histLen, theme.ink, 1.8, [5, 3]);

  ctx.fillStyle = theme.muted;
  ctx.textAlign = "left";
  ctx.textBaseline = "top";
  const lbl = unit ? `${channelLabel} (${unit})` : channelLabel;
  ctx.fillText(lbl.slice(0, w < 420 ? 22 : 42), padL, 5);
  ctx.textAlign = "right";
  ctx.fillStyle = theme.accent;
  ctx.fillText("PatchTSMixer vs PatchTST (+96)", padL + plotW, 5);

  ctx.fillStyle = theme.muted;
  ctx.textBaseline = "bottom";
  ctx.textAlign = "left";
  ctx.fillText(`-${histLen}`, padL, h - 6);
  ctx.textAlign = "center";
  ctx.fillText("t=0", splitX, h - 6);
  ctx.textAlign = "right";
  ctx.fillText(`+${fLen}`, padL + plotW, h - 6);
}
