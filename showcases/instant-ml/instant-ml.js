// Interactive controller, hardened FIFO multi-worker orchestration, HiDPI Canvas 2D
// forecast + 21-quantile uncertainty fan + What-If shock painter, Kumo in-context
// risk/LOCO UI, and WebMCP registration for /showcases/instant-ml/ (Instant ML Studio).
//
// Reuses the 3 exact standalone model workers with ZERO weight duplication:
//   Stage 1: ../../models/granite-timeseries-patchtst/worker.js (0.77 MB q8 WASM)
//   Stage 2: ../../models/timestral-5m/worker.js                 (21.2 MB fp32 WASM)
//   Stage 3: ../../models/kumo-tabular-classifier/worker.js      (115.8 MB fp32 WASM)
//
// Strictly token-based styling via public/styles.css CSS variables (ZERO raw hex literals,
// ZERO .innerHTML, ZERO runtime version pins, literal modelId strings at every loader call).

import {
  alignedTimestralBands,
  applyQueryPatch,
  applyShockDeltas,
  buildPresetShockDeltas,
  buildTabularSpecFromRows,
  captureStudioSnapshot,
  computeForecastTelemetry,
  CONTEXT_LENGTH,
  deriveRiskQueryFromForecast,
  DISPLAY_HISTORY_STEPS,
  extractTimestralBands,
  FORECAST_PACK_STAGE_IDS,
  formatStudioForecastCsv,
  formatStudioReportJson,
  FULL_STUDIO_STAGE_IDS,
  getOperationalDatasetById,
  isStudioIdle,
  OPERATIONAL_DATASETS,
  packMultivariatePastValues,
  paintWhatIfShock,
  parseQueryInputValue,
  parseSpreadsheetDataset,
  PATCHTST_CHANNELS,
  PATCHTST_HORIZON,
  resolvePipelineStatus,
  sanitizeFileToken,
  SHOCK_WINDOW_STEPS,
  STAGE_BY_ID,
  TIMESTRAL_HORIZON,
  unpackPatchTSTPredictions,
  validateShockSigma,
} from "./instant-ml-core.mjs";

export const STAGE_WORKER_URLS = Object.freeze({
  patchtst: new URL("../../models/granite-timeseries-patchtst/worker.js", import.meta.url),
  timestral: new URL("../../models/timestral-5m/worker.js", import.meta.url),
  kumo: new URL("../../models/kumo-tabular-classifier/worker.js", import.meta.url),
});

function makeDisposedError(reason) {
  const err = new Error(reason || "Model released from memory.");
  err.isDisposed = true;
  err.code = "DISPOSED";
  return err;
}

export function isDisposedError(err) {
  return Boolean(err && (err.isDisposed === true || err.code === "DISPOSED"));
}

/**
 * Cooperative main-thread yield per modern-web-guidance (break-up-long-tasks).
 * Uses scheduler.yield() where available with setTimeout(0) fallback for Safari.
 */
export async function yieldToMain() {
  if (typeof globalThis.scheduler?.yield === "function") {
    await globalThis.scheduler.yield();
  } else {
    await new Promise((resolve) => setTimeout(resolve, 0));
  }
}

// ── Hardened FIFO Multi-Worker Stage Client ─────────────────────────────────────────────────────

/**
 * Lifecycle-safe, strictly FIFO-serialized client wrapping any of the 3 reused standalone
 * model workers. Enforces <= 1 in-flight operation per worker, worker-identity guards on
 * every event, loading-only progress forwarding, load-phase error teardown for Retry, and
 * immediate err.isDisposed rejection on intentional Release.
 */
export class StudioStageClient {
  constructor({ stageId, workerUrl, label = stageId, workerFactory = null }) {
    this.stageId = stageId;
    this.workerUrl = workerUrl;
    this.label = label;
    this._workerFactory = workerFactory;

    this.worker = null;
    this.ready = false;
    this.device = "wasm";
    this.onProgress = null;
    this.disposeSeq = 0;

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
      ? this._workerFactory(this.workerUrl)
      : new Worker(this.workerUrl, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(worker, err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data, worker);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || `${this.label} worker failed to start or crashed.`));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error(`${this.label} worker message deserialization failed.`));
    });

    this.worker = worker;
    return worker;
  }

  _teardownWorker(worker, err, { sendDispose = false } = {}) {
    if (this.worker === worker) this.worker = null;
    this.ready = false;
    this._loading = false;
    if (worker) {
      if (sendDispose) {
        try {
          worker.postMessage({ type: "dispose" });
        } catch { /* ignore */ }
      }
      try {
        worker.terminate();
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
    while (this._inFlight == null && this._queue.length > 0) {
      const job = this._queue.shift();
      if (!this.worker || this.worker !== job.worker || !this.ready) {
        job.reject(makeDisposedError(`${this.label} was released before this request started.`));
        continue;
      }
      this._inFlight = job.id;
      this._pending.set(job.id, job);
      try {
        job.worker.postMessage(job.payload, job.transfer || []);
      } catch (err) {
        this._pending.delete(job.id);
        this._inFlight = null;
        job.reject(err instanceof Error ? err : new Error(String(err)));
      }
    }
  }

  _onMessage(msg, worker) {
    if (!msg || typeof msg !== "object") return;
    if (msg.type === "progress") {
      if (this._loading) this.onProgress?.(msg.p);
      return;
    }
    if (msg.type === "ready") {
      this.ready = true;
      this._loading = false;
      this.device = msg.device || "wasm";
      const info = { stageId: this.stageId, device: this.device };
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      for (const w of waiters) w.resolve(info);
      this._pumpQueue();
      return;
    }
    if (msg.type === "batchProgress") {
      if (msg.id != null && this._pending.has(msg.id)) {
        this._pending.get(msg.id).onStep?.(msg);
      }
      return;
    }
    if (msg.type === "result") {
      if (msg.id == null) return;
      const job = this._pending.get(msg.id);
      if (!job) return;
      this._pending.delete(msg.id);
      if (this._inFlight === msg.id) this._inFlight = null;
      job.resolve(msg);
      this._pumpQueue();
      return;
    }
    if (msg.type === "error") {
      const err = new Error(msg.message || `${this.label} inference error.`);
      if (msg.id != null && this._pending.has(msg.id)) {
        const job = this._pending.get(msg.id);
        this._pending.delete(msg.id);
        if (this._inFlight === msg.id) this._inFlight = null;
        job.reject(err);
        this._pumpQueue();
      } else if (!this.ready || this._loadWaiters.length > 0) {
        this._teardownWorker(worker, err);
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

  /** Coalesced load(): concurrent callers share a single worker boot & { type: "load" } message. */
  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) {
      return Promise.resolve({ stageId: this.stageId, device: this.device });
    }
    const worker = this._ensureWorker();
    const shouldPost = !this._loading;
    this._loading = true;
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (shouldPost) {
        try {
          worker.postMessage({ type: "load" });
        } catch (err) {
          this._teardownWorker(worker, err instanceof Error ? err : new Error(String(err)));
        }
      }
    });
  }

  /** Enqueue one FIFO-serialized request onto this stage's worker. */
  request(payloadBuilder, { transfer = [], onStep = null } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error(`${this.label} is not initialised yet.`));
    }
    const worker = this.worker;
    const id = ++this._id;
    const payload = typeof payloadBuilder === "function"
      ? payloadBuilder(id)
      : { ...payloadBuilder, id };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, worker, payload, transfer, onStep, resolve, reject });
      this._pumpQueue();
    });
  }

  cancel(jobId = null) {
    if (!this.worker) return;
    try {
      this.worker.postMessage({ type: "cancel", id: jobId });
    } catch { /* ignore */ }
  }

  /** Release worker session & memory cleanly, tagging in-flight rejections err.isDisposed = true. */
  dispose(reason = `${this.label} released from memory`) {
    this.disposeSeq++;
    const w = this.worker;
    const err = makeDisposedError(reason);
    this._teardownWorker(w, err, { sendDispose: true });
  }
}

// ── Hardened Unified MutationObserver Pack Driver ───────────────────────────────────────────────

/**
 * Drive a mounted lib/model-loader.js `.model-loader` root cleanly to settlement across
 * every lifecycle state (`checking`, `download-required`, `partial`, `check-timeout`,
 * `released`, `error` -> single Retry before active load, `downloading`/`initialising` ->
 * `ready`/`unsupported`/`error`/`released`). Never hangs `state.packing` and never loops.
 */
export function driveLoaderElement(root, { ObserverImpl = globalThis.MutationObserver } = {}) {
  if (!root) return Promise.resolve("missing");
  const initialState = root.dataset?.state || "";
  if (initialState === "ready" || initialState === "unsupported") {
    return Promise.resolve(initialState);
  }

  return new Promise((resolve) => {
    let settled = false;
    let obs = null;
    let retriedError = false;
    let retriedTimeout = false;
    let triggeredPrimary = false;
    let sawActiveLoad = initialState === "downloading" || initialState === "initialising";

    const finish = (outcome) => {
      if (settled) return;
      settled = true;
      try {
        obs?.disconnect?.();
      } catch { /* ignore */ }
      resolve(outcome);
    };

    const clickPrimary = () => {
      const btn = root.querySelector(".loader-actions button:not(.secondary)") ||
        root.querySelector(".loader-actions button");
      if (!btn) return false;
      btn.click();
      return true;
    };

    const handleState = (isInitial = false) => {
      if (settled) return;
      const cur = root.dataset?.state || "";

      if (cur === "ready" || cur === "unsupported") {
        finish(cur);
        return;
      }

      if (cur === "downloading" || cur === "initialising") {
        sawActiveLoad = true;
        return;
      }

      if (cur === "checking") {
        return;
      }

      if (cur === "error") {
        // Allow one Retry click when entering on "error" or transitioning checking -> error before load
        if (!retriedError && !sawActiveLoad) {
          retriedError = true;
          const btn = root.querySelector(".loader-actions button");
          if (!btn) {
            finish("error");
            return;
          }
          btn.click();
          if ((root.dataset?.state || "") !== "error") {
            handleState(false);
          }
          return;
        }
        finish("error");
        return;
      }

      if (cur === "released") {
        // Mid-wait Release resolves cleanly so pack starter never hangs
        if (sawActiveLoad || (triggeredPrimary && !isInitial)) {
          finish("released");
          return;
        }
        triggeredPrimary = true;
        if (!clickPrimary()) {
          finish("released");
          return;
        }
        if ((root.dataset?.state || "") !== "released") {
          handleState(false);
        }
        return;
      }

      if (cur === "check-timeout") {
        if (sawActiveLoad || retriedTimeout) {
          finish(cur);
          return;
        }
        retriedTimeout = true;
        if (!clickPrimary()) {
          finish(cur);
          return;
        }
        if ((root.dataset?.state || "") !== cur) {
          handleState(false);
        }
        return;
      }

      if (cur === "download-required" || cur === "partial") {
        if (sawActiveLoad || triggeredPrimary) {
          finish(cur);
          return;
        }
        triggeredPrimary = true;
        if (!clickPrimary()) {
          finish(cur);
          return;
        }
        if ((root.dataset?.state || "") !== cur) {
          handleState(false);
        }
        return;
      }

      finish(cur || "unknown");
    };

    if (typeof ObserverImpl === "function") {
      obs = new ObserverImpl(() => handleState(false));
      obs.observe(root, { attributes: true, attributeFilter: ["data-state"] });
    }
    handleState(true);
  });
}

// ── WebMCP Progressive Registration with AbortController Cleanup ────────────────────────────────

/**
 * Register Instant ML Studio tools with the browser's WebMCP `navigator.modelContext`
 * API when available, passing an AbortSignal and unregistering cleanly on abort/pagehide.
 */
export function registerStudioWebMcpTools(
  api,
  { nav = globalThis.navigator, controller = null } = {},
) {
  const mc = nav?.modelContext;
  if (!mc || typeof mc.registerTool !== "function") {
    return { registered: [], cleanup: () => {} };
  }
  const ac = controller || new AbortController();
  const signal = ac.signal;
  const toolDefs = [
    {
      name: "instant_ml_get_snapshot",
      description:
        "Return the immutable JSON snapshot of Instant ML Studio's live PatchTST 96-step forecast, Timestral-5M 21-quantile uncertainty fan, and Kumo Tabular risk probabilities.",
      inputSchema: { type: "object", properties: {} },
      execute: async () => api.getSnapshot(),
    },
    {
      name: "instant_ml_apply_shock",
      description:
        "Inject a signed What-If shock (+sigma surge, -sigma drop, or 0 to reset) on the focused telemetry channel and re-run PatchTST + Timestral locally.",
      inputSchema: {
        type: "object",
        properties: {
          sigma: { type: "number", minimum: -4, maximum: 4 },
        },
        required: ["sigma"],
      },
      execute: async ({ sigma } = {}) => api.applyShockSigma(sigma),
    },
    {
      name: "instant_ml_classify_query",
      description:
        "Update one or more fields on the Kumo Tabular What-If query row and run zero-training in-context risk classification locally.",
      inputSchema: {
        type: "object",
        properties: {
          patch: { type: "object" },
        },
        required: ["patch"],
      },
      execute: async ({ patch }) => api.classifyQueryPatch(patch || {}),
    },
  ];

  const registered = [];
  for (const def of toolDefs) {
    try {
      mc.registerTool(def, { signal });
      registered.push(def.name);
    } catch {
      // Progressive enhancement: ignore unsupported signature or duplicate tool name.
    }
  }

  let cleaned = false;
  const cleanup = () => {
    if (cleaned) return;
    cleaned = true;
    try {
      if (!ac.signal.aborted) ac.abort();
    } catch { /* ignore */ }
    if (typeof mc.unregisterTool === "function") {
      for (const name of registered) {
        try {
          mc.unregisterTool(name);
        } catch { /* ignore */ }
      }
    }
  };
  signal.addEventListener("abort", cleanup, { once: true });

  return { registered, controller: ac, cleanup };
}

// ── Theme-Aware Canvas Palette (Strictly Design Tokens — ZERO Raw Hex!) ─────────────────────────

function readThemePalette() {
  const cs = getComputedStyle(document.documentElement);
  const pick = (name, fallback) => cs.getPropertyValue(name).trim() || fallback;
  return {
    color: pick("--color", "rgb(25 24 22)"),
    bg: pick("--background", "rgb(249 248 244)"),
    bgSecondary: pick("--bg-secondary", "rgb(242 239 232)"),
    bgRaised: pick("--bg-raised", "rgb(255 255 255)"),
    border: pick("--border", "rgb(226 221 211)"),
    borderStrong: pick("--border-strong", "rgb(133 126 116)"),
    muted: pick("--muted", "rgb(87 83 78)"),
    accent: pick("--accent", "rgb(63 53 232)"),
    good: pick("--good", "rgb(21 108 50)"),
    bad: pick("--bad", "rgb(180 35 24)"),
    warn: pick("--warn", "rgb(138 90 0)"),
    fontMono: pick("--font-mono", "ui-monospace, monospace"),
    fontBody: pick("--font-body", "system-ui, sans-serif"),
  };
}

function fmtNum(v, decimals = 1) {
  if (!Number.isFinite(v)) return "—";
  const abs = Math.abs(v);
  if (abs >= 1000) return v.toFixed(0);
  if (abs >= 100) return v.toFixed(Math.min(decimals, 1));
  if (abs >= 10) return v.toFixed(decimals);
  return v.toFixed(Math.max(decimals, 2));
}

function clearEl(node) {
  while (node && node.firstChild) node.removeChild(node.firstChild);
}

function makeEl(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") node.className = String(v);
    else if (k === "text") node.textContent = String(v);
    else if (k.startsWith("data-")) node.setAttribute(k, String(v));
    else if (k in node && k !== "list" && k !== "role" && !k.startsWith("aria-")) node[k] = v;
    else node.setAttribute(k, String(v));
  }
  for (const c of children) {
    if (c === null || c === undefined || c === false) continue;
    node.append(typeof c === "string" ? document.createTextNode(c) : c);
  }
  return node;
}

// ── Tracked Blob / PNG Download Lifecycle ───────────────────────────────────────────────────────

const pendingObjectUrls = new Set();

export function revokePendingDownloads() {
  for (const url of pendingObjectUrls) {
    try {
      URL.revokeObjectURL(url);
    } catch { /* ignore */ }
  }
  pendingObjectUrls.clear();
}

function deliverBlobDownload(blob, filename) {
  const url = URL.createObjectURL(blob);
  pendingObjectUrls.add(url);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.style.display = "none";
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => {
    pendingObjectUrls.delete(url);
    try {
      URL.revokeObjectURL(url);
    } catch { /* ignore */ }
  }, 4000);
}

// ── Main Studio Chart Geometry & Renderer ───────────────────────────────────────────────────────

/**
 * Compute responsive plot geometry for the Forecast + 21-Quantile Uncertainty Fan chart
 * so axis ticks, badges, and shock-zone overlays remain collision-free down to 360px mobile.
 */
export function computeChartGeometry(cssWidth, cssHeight) {
  const compact = cssWidth < 460;
  const padLeft = compact ? 44 : 56;
  const padRight = compact ? 12 : 18;
  const padTop = compact ? 26 : 30;
  const padBottom = compact ? 28 : 32;
  const plotW = Math.max(80, cssWidth - padLeft - padRight);
  const plotH = Math.max(80, cssHeight - padTop - padBottom);
  const totalSteps = DISPLAY_HISTORY_STEPS + PATCHTST_HORIZON; // 128 observed + 96 forecast = 224
  return {
    compact,
    padLeft,
    padRight,
    padTop,
    padBottom,
    plotW,
    plotH,
    totalSteps,
    nowStepIndex: DISPLAY_HISTORY_STEPS - 1,
    shockStartPlotIndex: DISPLAY_HISTORY_STEPS - SHOCK_WINDOW_STEPS,
  };
}

/**
 * Project a pointer position in CSS pixels onto chart step index & data value.
 */
export function projectPointerToChart(relX, relY, geom, yMin, yMax) {
  const xNorm = (relX - geom.padLeft) / geom.plotW;
  const plotStep = Math.round(xNorm * (geom.totalSteps - 1));
  const clampedPlotStep = Math.max(0, Math.min(geom.totalSteps - 1, plotStep));
  const yNorm = 1 - (relY - geom.padTop) / geom.plotH;
  const dataVal = yMin + Math.max(-0.15, Math.min(1.15, yNorm)) * (yMax - yMin);
  const inShockZone = clampedPlotStep >= geom.shockStartPlotIndex &&
    clampedPlotStep <= geom.nowStepIndex &&
    relY >= geom.padTop - 8 &&
    relY <= geom.padTop + geom.plotH + 8;
  const contextStepIndex = clampedPlotStep + (CONTEXT_LENGTH - DISPLAY_HISTORY_STEPS);
  return {
    plotStep: clampedPlotStep,
    contextStepIndex,
    forecastStep: clampedPlotStep >= DISPLAY_HISTORY_STEPS
      ? clampedPlotStep - DISPLAY_HISTORY_STEPS
      : -1,
    dataVal,
    inShockZone,
  };
}

function computeChartYDomain({ baseSlice, effSlice, ptForecast, tmBands }) {
  let lo = Infinity;
  let hi = -Infinity;
  const scan = (arr) => {
    if (!arr) return;
    for (let i = 0; i < arr.length; i++) {
      const v = arr[i];
      if (Number.isFinite(v)) {
        if (v < lo) lo = v;
        if (v > hi) hi = v;
      }
    }
  };
  scan(baseSlice);
  scan(effSlice);
  scan(ptForecast);
  if (tmBands) {
    scan(tmBands.p05);
    scan(tmBands.p95);
  }
  if (!Number.isFinite(lo) || !Number.isFinite(hi)) return { yMin: 0, yMax: 100 };
  const span = Math.max(1e-3, hi - lo);
  return {
    yMin: lo - span * 0.14,
    yMax: hi + span * 0.18,
  };
}

function drawForecastCanvas(canvas, drawState) {
  const rect = canvas.getBoundingClientRect();
  const cssW = Math.max(280, Math.round(rect.width || 680));
  const cssH = Math.max(240, Math.round(rect.height || 340));
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const targetW = Math.round(cssW * dpr);
  const targetH = Math.round(cssH * dpr);
  if (canvas.width !== targetW || canvas.height !== targetH) {
    canvas.width = targetW;
    canvas.height = targetH;
  }

  const ctx = canvas.getContext("2d");
  ctx.save();
  ctx.scale(dpr, dpr);

  const pal = readThemePalette();
  const geom = computeChartGeometry(cssW, cssH);
  const {
    baseHistory512,
    effHistory512,
    ptForecast,
    tmBands,
    hoverPlotStep,
    channelUnit,
    hasShock,
    frozenDomain,
  } = drawState;

  const sliceStart = CONTEXT_LENGTH - DISPLAY_HISTORY_STEPS;
  const baseSlice = baseHistory512.subarray(sliceStart);
  const effSlice = effHistory512.subarray(sliceStart);
  // While a shock drag is in progress the Y-domain stays frozen so the painted point tracks the pointer.
  const domain = frozenDomain || computeChartYDomain({ baseSlice, effSlice, ptForecast, tmBands });
  const { yMin, yMax } = domain;

  const xOf = (plotStep) => geom.padLeft + (plotStep / (geom.totalSteps - 1)) * geom.plotW;
  const yOf = (val) => geom.padTop + (1 - (val - yMin) / Math.max(1e-6, yMax - yMin)) * geom.plotH;

  // Background
  ctx.fillStyle = pal.bgRaised;
  ctx.fillRect(0, 0, cssW, cssH);

  // Subtle Forecast Region Shading (right of Now)
  const nowX = xOf(geom.nowStepIndex);
  ctx.fillStyle = pal.bgSecondary;
  ctx.globalAlpha = 0.55;
  ctx.fillRect(nowX, geom.padTop, geom.padLeft + geom.plotW - nowX, geom.plotH);
  ctx.globalAlpha = 1;

  // Interactive What-If Shock Painter Zone (last 48 observed steps before Now)
  const shockX0 = xOf(geom.shockStartPlotIndex);
  ctx.fillStyle = pal.warn;
  ctx.globalAlpha = 0.08;
  ctx.fillRect(shockX0, geom.padTop, nowX - shockX0, geom.plotH);
  ctx.globalAlpha = 1;
  ctx.strokeStyle = pal.warn;
  ctx.globalAlpha = 0.35;
  ctx.setLineDash([3, 3]);
  ctx.beginPath();
  ctx.moveTo(shockX0, geom.padTop);
  ctx.lineTo(shockX0, geom.padTop + geom.plotH);
  ctx.stroke();
  ctx.setLineDash([]);
  ctx.globalAlpha = 1;

  // Horizontal Grid + Y-axis labels
  const tickCount = geom.compact ? 4 : 5;
  ctx.font = `500 ${geom.compact ? 10 : 11}px ${pal.fontMono}`;
  ctx.textBaseline = "middle";
  ctx.textAlign = "right";
  for (let i = 0; i <= tickCount; i++) {
    const frac = i / tickCount;
    const val = yMin + (1 - frac) * (yMax - yMin);
    const y = geom.padTop + frac * geom.plotH;
    ctx.strokeStyle = pal.border;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(geom.padLeft, y);
    ctx.lineTo(geom.padLeft + geom.plotW, y);
    ctx.stroke();
    ctx.fillStyle = pal.muted;
    ctx.fillText(fmtNum(val, 1), geom.padLeft - 6, y);
  }

  // Vertical "Now (t=0)" Divider
  ctx.strokeStyle = pal.borderStrong;
  ctx.lineWidth = 1.4;
  ctx.setLineDash([4, 4]);
  ctx.beginPath();
  ctx.moveTo(nowX, geom.padTop);
  ctx.lineTo(nowX, geom.padTop + geom.plotH);
  ctx.stroke();
  ctx.setLineDash([]);

  // Top Region Callouts — measured & downgraded progressively so they never collide (even at 360px)
  ctx.font = `600 ${geom.compact ? 9.5 : 10.5}px ${pal.fontMono}`;
  ctx.textBaseline = "alphabetic";
  const rightEdge = geom.padLeft + geom.plotW;
  const calloutPairs = [
    ["Paint What-If shock", "PatchTST (+96) · Timestral (±90%)"],
    ["Paint shock", "PatchTST · Timestral ±90%"],
    ["Drag shock", "Forecast (+96)"],
    ["Shock", "+96"],
  ];
  let [leftCallout, rightCallout] = calloutPairs[calloutPairs.length - 1];
  for (const [l, r] of calloutPairs) {
    const leftEnd = shockX0 + 4 + ctx.measureText(l).width;
    const rightStart = rightEdge - ctx.measureText(r).width;
    if (leftEnd + 10 <= rightStart) {
      leftCallout = l;
      rightCallout = r;
      break;
    }
  }
  ctx.textAlign = "left";
  ctx.fillStyle = pal.warn;
  ctx.fillText(leftCallout, shockX0 + 4, geom.padTop - 8);
  ctx.textAlign = "right";
  ctx.fillStyle = pal.accent;
  ctx.fillText(rightCallout, rightEdge, geom.padTop - 8);

  // Timestral-5M 21-Quantile Uncertainty Bands (steps 0..31 -> plotStep 128..159)
  if (tmBands) {
    const H = tmBands.horizon;
    const anchorX = xOf(geom.nowStepIndex);
    const anchorY = yOf(effSlice[effSlice.length - 1]);

    // Outer p05..p95 (90% credible fan)
    ctx.beginPath();
    ctx.moveTo(anchorX, anchorY);
    for (let h = 0; h < H; h++) ctx.lineTo(xOf(DISPLAY_HISTORY_STEPS + h), yOf(tmBands.p95[h]));
    for (let h = H - 1; h >= 0; h--) {
      ctx.lineTo(xOf(DISPLAY_HISTORY_STEPS + h), yOf(tmBands.p05[h]));
    }
    ctx.closePath();
    ctx.fillStyle = pal.good;
    ctx.globalAlpha = 0.14;
    ctx.fill();

    // Inner p25..p75 (50% interquartile fan)
    ctx.beginPath();
    ctx.moveTo(anchorX, anchorY);
    for (let h = 0; h < H; h++) ctx.lineTo(xOf(DISPLAY_HISTORY_STEPS + h), yOf(tmBands.p75[h]));
    for (let h = H - 1; h >= 0; h--) {
      ctx.lineTo(xOf(DISPLAY_HISTORY_STEPS + h), yOf(tmBands.p25[h]));
    }
    ctx.closePath();
    ctx.fillStyle = pal.good;
    ctx.globalAlpha = 0.24;
    ctx.fill();
    ctx.globalAlpha = 1;

    // Timestral p50 median line
    ctx.beginPath();
    ctx.moveTo(anchorX, anchorY);
    for (let h = 0; h < H; h++) ctx.lineTo(xOf(DISPLAY_HISTORY_STEPS + h), yOf(tmBands.p50[h]));
    ctx.strokeStyle = pal.good;
    ctx.lineWidth = 2;
    ctx.setLineDash([5, 3]);
    ctx.stroke();
    ctx.setLineDash([]);
  }

  // Baseline History Ghost Line (visible when What-If shock is active)
  if (hasShock) {
    ctx.beginPath();
    for (let i = 0; i < baseSlice.length; i++) {
      const x = xOf(i);
      const y = yOf(baseSlice[i]);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.strokeStyle = pal.muted;
    ctx.lineWidth = 1.4;
    ctx.setLineDash([3, 3]);
    ctx.stroke();
    ctx.setLineDash([]);
  }

  // Effective Observed History Line
  ctx.beginPath();
  for (let i = 0; i < effSlice.length; i++) {
    const x = xOf(i);
    const y = yOf(effSlice[i]);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.strokeStyle = pal.color;
  ctx.lineWidth = 2.1;
  ctx.stroke();

  // Highlight shocked segment in warn token so edits pop unmistakably
  if (hasShock) {
    ctx.beginPath();
    for (let i = geom.shockStartPlotIndex; i < effSlice.length; i++) {
      const x = xOf(i);
      const y = yOf(effSlice[i]);
      if (i === geom.shockStartPlotIndex) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.strokeStyle = pal.warn;
    ctx.lineWidth = 2.6;
    ctx.stroke();
  }

  // IBM Granite PatchTST 96-Step Multivariate Forecast Line
  if (ptForecast?.length) {
    ctx.beginPath();
    ctx.moveTo(xOf(geom.nowStepIndex), yOf(effSlice[effSlice.length - 1]));
    let peakH = 0;
    let peakVal = -Infinity;
    for (let h = 0; h < ptForecast.length; h++) {
      const v = ptForecast[h];
      if (v > peakVal) {
        peakVal = v;
        peakH = h;
      }
      ctx.lineTo(xOf(DISPLAY_HISTORY_STEPS + h), yOf(v));
    }
    ctx.strokeStyle = pal.accent;
    ctx.lineWidth = 2.5;
    ctx.stroke();

    // Mark PatchTST forecast peak cleanly
    const px = xOf(DISPLAY_HISTORY_STEPS + peakH);
    const py = yOf(peakVal);
    ctx.fillStyle = pal.accent;
    ctx.beginPath();
    ctx.arc(px, py, 3.8, 0, Math.PI * 2);
    ctx.fill();
  }

  // Hover Crosshair & Highlight Dots
  if (hoverPlotStep != null && hoverPlotStep >= 0 && hoverPlotStep < geom.totalSteps) {
    const hx = xOf(hoverPlotStep);
    ctx.strokeStyle = pal.borderStrong;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(hx, geom.padTop);
    ctx.lineTo(hx, geom.padTop + geom.plotH);
    ctx.stroke();

    if (hoverPlotStep < DISPLAY_HISTORY_STEPS) {
      const hy = yOf(effSlice[hoverPlotStep]);
      ctx.fillStyle = hasShock && hoverPlotStep >= geom.shockStartPlotIndex ? pal.warn : pal.color;
      ctx.beginPath();
      ctx.arc(hx, hy, 4.5, 0, Math.PI * 2);
      ctx.fill();
    } else {
      const fh = hoverPlotStep - DISPLAY_HISTORY_STEPS;
      if (ptForecast && fh < ptForecast.length) {
        ctx.fillStyle = pal.accent;
        ctx.beginPath();
        ctx.arc(hx, yOf(ptForecast[fh]), 4.5, 0, Math.PI * 2);
        ctx.fill();
      }
      if (tmBands && fh < tmBands.horizon) {
        ctx.fillStyle = pal.good;
        ctx.beginPath();
        ctx.arc(hx, yOf(tmBands.p50[fh]), 4, 0, Math.PI * 2);
        ctx.fill();
      }
    }
  }

  // X-Axis Ticks (strictly non-overlapping at 360px!)
  const xTicks = geom.compact
    ? [
      { step: 0, label: `t-${DISPLAY_HISTORY_STEPS}` },
      { step: geom.nowStepIndex, label: "Now" },
      { step: DISPLAY_HISTORY_STEPS + 31, label: "+32" },
      { step: geom.totalSteps - 1, label: "+96" },
    ]
    : [
      { step: 0, label: `t-${DISPLAY_HISTORY_STEPS}` },
      { step: geom.shockStartPlotIndex, label: `t-${SHOCK_WINDOW_STEPS}` },
      { step: geom.nowStepIndex, label: "Now (t=0)" },
      { step: DISPLAY_HISTORY_STEPS + 31, label: "t+32 (TM)" },
      { step: geom.totalSteps - 1, label: "t+96 (PT)" },
    ];
  ctx.font = `500 ${geom.compact ? 10 : 10.5}px ${pal.fontMono}`;
  ctx.fillStyle = pal.muted;
  ctx.textBaseline = "top";
  for (let i = 0; i < xTicks.length; i++) {
    const tick = xTicks[i];
    const tx = xOf(tick.step);
    ctx.textAlign = i === 0 ? "left" : i === xTicks.length - 1 ? "right" : "center";
    ctx.fillText(tick.label, tx, geom.padTop + geom.plotH + 8);
  }

  // Unit tag on bottom-left corner if present
  if (channelUnit && !geom.compact) {
    ctx.textAlign = "right";
    ctx.textBaseline = "alphabetic";
    ctx.fillStyle = pal.muted;
    ctx.fillText(channelUnit, geom.padLeft - 6, geom.padTop - 8);
  }

  ctx.restore();
  return { geom, yMin, yMax };
}

function drawMiniSparkline(canvas, history512, forecast96, isFocused) {
  const cssW = 140;
  const cssH = 40;
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  if (canvas.width !== cssW * dpr || canvas.height !== cssH * dpr) {
    canvas.width = cssW * dpr;
    canvas.height = cssH * dpr;
  }
  const ctx = canvas.getContext("2d");
  ctx.save();
  ctx.scale(dpr, dpr);

  const pal = readThemePalette();
  ctx.clearRect(0, 0, cssW, cssH);

  const hist = history512.subarray(CONTEXT_LENGTH - 64);
  const total = hist.length + (forecast96 ? forecast96.length : 0);
  let lo = Infinity;
  let hi = -Infinity;
  for (let i = 0; i < hist.length; i++) {
    if (hist[i] < lo) lo = hist[i];
    if (hist[i] > hi) hi = hist[i];
  }
  if (forecast96) {
    for (let i = 0; i < forecast96.length; i++) {
      if (forecast96[i] < lo) lo = forecast96[i];
      if (forecast96[i] > hi) hi = forecast96[i];
    }
  }
  const span = Math.max(1e-5, hi - lo);
  const xOf = (idx) => 3 + (idx / Math.max(1, total - 1)) * (cssW - 6);
  const yOf = (val) => 4 + (1 - (val - lo) / span) * (cssH - 8);

  // Observed segment
  ctx.beginPath();
  for (let i = 0; i < hist.length; i++) {
    const x = xOf(i);
    const y = yOf(hist[i]);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.strokeStyle = isFocused ? pal.color : pal.muted;
  ctx.lineWidth = 1.5;
  ctx.stroke();

  // Forecast segment
  if (forecast96?.length) {
    ctx.beginPath();
    ctx.moveTo(xOf(hist.length - 1), yOf(hist[hist.length - 1]));
    for (let h = 0; h < forecast96.length; h++) {
      ctx.lineTo(xOf(hist.length + h), yOf(forecast96[h]));
    }
    ctx.strokeStyle = pal.accent;
    ctx.lineWidth = 1.8;
    ctx.stroke();
  }
  ctx.restore();
}

// ── Main Studio Initialiser ─────────────────────────────────────────────────────────────────────

export function initInstantMlStudio({ createModelLoader }) {
  const $ = (id) => document.getElementById(id);

  const presetRow = $("presetRow");
  const csvFileInput = $("csvFileInput");
  const csvFileLabel = $("csvFileLabel");
  const workspaceFrame = $("workspaceFrame");
  const datasetMeta = $("datasetMeta");
  const loadForecastPackBtn = $("loadForecastPackBtn");
  const loadFullStudioBtn = $("loadFullStudioBtn");
  const runAllBtn = $("runAllBtn");
  const studioStatus = $("studioStatus");
  const studioProgress = $("studioProgress");

  const channelBar = $("channelBar");
  const forecastCanvas = $("forecastCanvas");
  const crosshairReadout = $("crosshairReadout");
  const shockSurgeBtn = $("shockSurgeBtn");
  const shockDropBtn = $("shockDropBtn");
  const shockResetBtn = $("shockResetBtn");
  const syncForecastRiskBtn = $("syncForecastRiskBtn");

  const mPtPeak = $("mPtPeak");
  const mTmSpread = $("mTmSpread");
  const mAgreement = $("mAgreement");
  const mLatency = $("mLatency");
  const sparkGrid = $("sparkGrid");

  const exportCsvBtn = $("exportCsvBtn");
  const exportJsonBtn = $("exportJsonBtn");
  const exportPngBtn = $("exportPngBtn");
  const exportStatus = $("exportStatus");

  const kumoTargetRow = $("kumoTargetRow");
  const kumoTargetSelect = $("kumoTargetSelect");
  const kumoMetaBadge = $("kumoMetaBadge");
  const kumoUnavailable = $("kumoUnavailable");
  const kumoRiskCard = $("kumoRiskCard");
  const kumoPredClass = $("kumoPredClass");
  const kumoConfReadout = $("kumoConfReadout");
  const kumoGaugeTrack = $("kumoGaugeTrack");
  const kumoGaugeFill = $("kumoGaugeFill");
  const kumoPredMeta = $("kumoPredMeta");
  const kumoProbBars = $("kumoProbBars");
  const kumoSampleTrays = $("kumoSampleTrays");
  const exportClassifierBtn = $("exportClassifierBtn");
  const kumoQueryForm = $("kumoQueryForm");
  const kumoClassifyBtn = $("kumoClassifyBtn");
  const kumoLocoBtn = $("kumoLocoBtn");
  const kumoResetQueryBtn = $("kumoResetQueryBtn");
  const kumoLocoHost = $("kumoLocoHost");

  const clients = {
    patchtst: new StudioStageClient({
      stageId: "patchtst",
      workerUrl: STAGE_WORKER_URLS.patchtst,
      label: STAGE_BY_ID.patchtst.shortName,
    }),
    timestral: new StudioStageClient({
      stageId: "timestral",
      workerUrl: STAGE_WORKER_URLS.timestral,
      label: STAGE_BY_ID.timestral.shortName,
    }),
    kumo: new StudioStageClient({
      stageId: "kumo",
      workerUrl: STAGE_WORKER_URLS.kumo,
      label: STAGE_BY_ID.kumo.shortName,
    }),
  };

  const state = {
    dataset: OPERATIONAL_DATASETS[0],
    focusChannelIndex: OPERATIONAL_DATASETS[0].defaultChannelIndex,
    shocks: {}, // channelIndex -> Float64Array(512)
    packed: null,
    queryRow: { ...OPERATIONAL_DATASETS[0].tabular.defaultQueryRow },

    ready: { patchtst: false, timestral: false, kumo: false },
    packing: false,
    busy: false,
    runSeq: 0,
    kumoSeq: 0,
    autoInitTimer: null,
    queryDebounceTimer: null,

    patchtstResult: null,
    timestralResult: null,
    kumoResult: null,
    locoRanking: null,
    timingsMs: { patchtst: null, timestral: null, kumo: null, loco: null },
    nanCounts: { patchtst: 0, timestral: 0, kumo: 0 },

    hoverPlotStep: null,
    lastChartMetrics: null,
    isPaintingShock: false,
    dragDomain: null,
    kumoQueryDirty: false,
    pendingRerun: false,
    restoreFocusId: null,
  };

  function focusedBands() {
    return alignedTimestralBands(state.timestralResult, state.focusChannelIndex);
  }

  function cancelPendingTimers() {
    if (state.queryDebounceTimer) {
      clearTimeout(state.queryDebounceTimer);
      state.queryDebounceTimer = null;
    }
    if (state.autoInitTimer) {
      clearTimeout(state.autoInitTimer);
      state.autoInitTimer = null;
    }
  }

  function clearTimestralResult() {
    state.timestralResult = null;
    state.timingsMs.timestral = null;
    state.nanCounts.timestral = 0;
  }

  function setStatus(text, tone = "") {
    studioStatus.textContent = text;
    studioStatus.className = tone ? `status ${tone}` : "status";
  }

  function setInlineProgress(ratio, indeterminate = false) {
    if (!studioProgress) return;
    if (ratio == null) {
      studioProgress.hidden = true;
      studioProgress.value = 0;
      return;
    }
    studioProgress.hidden = false;
    if (indeterminate) {
      studioProgress.removeAttribute("value");
    } else {
      studioProgress.value = Math.max(0, Math.min(100, Math.round(ratio * 100)));
    }
  }

  function setExportStatus(text, tone = "") {
    exportStatus.textContent = text;
    exportStatus.className = tone ? `status ${tone}` : "status";
  }

  function hasAnyShockOnChannel(chIdx = state.focusChannelIndex) {
    const arr = state.shocks[chIdx];
    if (!arr) return false;
    for (let i = 0; i < arr.length; i++) {
      if (Math.abs(arr[i]) > 1e-6) return true;
    }
    return false;
  }

  function hasAnyShock() {
    for (const key of Object.keys(state.shocks)) {
      if (hasAnyShockOnChannel(Number(key))) return true;
    }
    return false;
  }

  function repackDataset() {
    state.packed = packMultivariatePastValues(state.dataset.channels, state.shocks);
  }

  function syncButtons() {
    const busyOrPack = state.busy || state.packing;
    const anyReady = state.ready.patchtst || state.ready.timestral || state.ready.kumo;
    const forecastPackReady = state.ready.patchtst && state.ready.timestral;
    const fullStudioReady = forecastPackReady && state.ready.kumo;

    loadForecastPackBtn.disabled = busyOrPack || forecastPackReady;
    loadForecastPackBtn.textContent = forecastPackReady
      ? "Forecast Pack Ready"
      : state.packing
      ? "Downloading…"
      : "Download & Forecast (~22 MB)";

    loadFullStudioBtn.disabled = busyOrPack || fullStudioReady;
    loadFullStudioBtn.textContent = fullStudioReady
      ? "Full Studio Ready"
      : state.packing
      ? "Downloading…"
      : "Download Full Studio (~138 MB)";

    runAllBtn.hidden = !anyReady;
    runAllBtn.disabled = busyOrPack || !anyReady;
    csvFileInput.disabled = busyOrPack;
    csvFileLabel.dataset.disabled = busyOrPack ? "true" : "false";

    shockResetBtn.disabled = busyOrPack || !hasAnyShock();
    shockSurgeBtn.disabled = busyOrPack;
    shockDropBtn.disabled = busyOrPack;

    const hasBridge = Boolean(
      state.dataset?.tabular?.available !== false &&
        Object.keys(state.dataset?.tabular?.forecastBridge || {}).length > 0 &&
        state.patchtstResult?.byChannel,
    );
    syncForecastRiskBtn.disabled = busyOrPack || !hasBridge;

    const hasTabular = state.dataset?.tabular?.available !== false;
    kumoClassifyBtn.disabled = busyOrPack || !hasTabular;
    kumoClassifyBtn.textContent = state.ready.kumo ? "Re-classify" : "Classify (~116 MB)";
    kumoLocoBtn.disabled = busyOrPack || !hasTabular ||
      (state.dataset.tabular.featureSchema?.length || 0) < 2;
    kumoLocoBtn.textContent = state.ready.kumo ? "Feature Impact" : "Feature Impact (~116 MB)";
    kumoResetQueryBtn.disabled = busyOrPack || !hasTabular;
    if (exportClassifierBtn) exportClassifierBtn.disabled = busyOrPack || !hasTabular;

    const hasExportable = Boolean(
      state.patchtstResult || state.timestralResult || state.kumoResult,
    );
    exportCsvBtn.disabled = busyOrPack || !hasExportable;
    exportJsonBtn.disabled = busyOrPack || !hasExportable;
    exportPngBtn.disabled = busyOrPack;

    // Gate every state-mutating surface (datasets, channels, query row, target column) while busy.
    for (const b of presetRow.querySelectorAll("button")) b.disabled = busyOrPack;
    for (const b of channelBar.querySelectorAll("button")) b.disabled = busyOrPack;
    for (const b of sparkGrid.querySelectorAll("button")) b.disabled = busyOrPack;
    kumoTargetSelect.disabled = busyOrPack;
    const active = document.activeElement;
    if (busyOrPack && active && kumoQueryForm.contains(active) && active.id) {
      state.restoreFocusId = active.id;
    }
    // Number inputs go readOnly (keeps caret/focus during the ~150 ms run); selects are disabled.
    for (const inp of kumoQueryForm.querySelectorAll("input")) inp.readOnly = busyOrPack;
    for (const sel of kumoQueryForm.querySelectorAll("select")) sel.disabled = busyOrPack;
    if (!busyOrPack && state.restoreFocusId) {
      const el = document.getElementById(state.restoreFocusId);
      state.restoreFocusId = null;
      if (el && kumoQueryForm.contains(el) && document.activeElement !== el) {
        el.focus({ preventScroll: true });
      }
    }
  }

  function focusChannel(i) {
    if (!isStudioIdle(state) || state.focusChannelIndex === i) return;
    state.focusChannelIndex = i;
    state.hoverPlotStep = null;
    // Timestral-5M is univariate: its bands belong to the previous channel and must never be reused.
    clearTimestralResult();
    renderChannelBar();
    renderChartAndMetrics();
    renderSparkGrid();
    syncButtons();
    if (state.ready.timestral) void runTimestralOnly();
  }

  function renderPresetStrip() {
    clearEl(presetRow);
    for (const ds of OPERATIONAL_DATASETS) {
      const active = !state.dataset.isUploaded && state.dataset.id === ds.id;
      const btn = makeEl(
        "button",
        {
          type: "button",
          class: active ? "preset-pill active" : "preset-pill",
          "aria-pressed": active ? "true" : "false",
          "data-dataset": ds.id,
        },
        makeEl("strong", { text: ds.shortTitle }),
        makeEl("span", { text: ds.subtitle }),
      );
      btn.disabled = state.busy || state.packing;
      btn.addEventListener("click", () => {
        if (isStudioIdle(state)) selectDataset(ds);
      });
      presetRow.append(btn);
    }
  }

  function renderChannelBar() {
    clearEl(channelBar);
    const chs = state.dataset.channels.slice(0, PATCHTST_CHANNELS);
    for (let i = 0; i < chs.length; i++) {
      const ch = chs[i];
      const active = i === state.focusChannelIndex;
      const shocked = hasAnyShockOnChannel(i);
      const label = ch.unit ? `${ch.name} (${ch.unit})` : ch.name;
      const btn = makeEl("button", {
        type: "button",
        class: active ? "secondary ch-pill active" : "secondary ch-pill",
        "aria-pressed": active ? "true" : "false",
        "data-channel": String(i),
        text: shocked ? `${label} *` : label,
      });
      btn.disabled = state.busy || state.packing;
      btn.addEventListener("click", () => focusChannel(i));
      channelBar.append(btn);
    }
  }

  function renderCrosshairReadout() {
    const ch = state.dataset.channels[state.focusChannelIndex] || state.dataset.channels[0];
    const unit = ch?.unit ? ` ${ch.unit}` : "";
    const step = state.hoverPlotStep;
    const base512 = state.packed.baseChannels[state.focusChannelIndex];
    const eff512 = state.packed.effectiveChannels[state.focusChannelIndex];
    const pt = state.patchtstResult?.byChannel?.[state.focusChannelIndex] || null;
    const tm = focusedBands();

    if (step == null) {
      const shockTag = hasAnyShockOnChannel() ? " · What-If shock active" : "";
      crosshairReadout.textContent =
        `Focused KPI: ${ch.label} (${ch.name}) · Drag inside the amber zone to paint a What-If shock, or hover any step to inspect values.${shockTag}`;
      return;
    }

    if (step < DISPLAY_HISTORY_STEPS) {
      const idx = CONTEXT_LENGTH - DISPLAY_HISTORY_STEPS + step;
      const rel = step - (DISPLAY_HISTORY_STEPS - 1);
      const val = eff512[idx];
      const base = base512[idx];
      const delta = val - base;
      const shockText = Math.abs(delta) > 1e-4
        ? ` (shock ${delta >= 0 ? "+" : ""}${fmtNum(delta, 2)}${unit})`
        : "";
      crosshairReadout.textContent = `Observed t${rel === 0 ? "=0 (Now)" : rel}: ${
        fmtNum(val, 2)
      }${unit}${shockText}`;
    } else {
      const fh = step - DISPLAY_HISTORY_STEPS;
      const parts = [`Forecast t+${fh + 1}`];
      if (pt && fh < pt.length) parts.push(`PatchTST: ${fmtNum(pt[fh], 2)}${unit}`);
      if (tm && fh < tm.horizon) {
        parts.push(`Timestral p50: ${fmtNum(tm.p50[fh], 2)}${unit}`);
        parts.push(`90% band [${fmtNum(tm.p05[fh], 1)}, ${fmtNum(tm.p95[fh], 1)}]`);
      }
      crosshairReadout.textContent = parts.join(" · ");
    }
  }

  function renderChartAndMetrics() {
    if (!state.packed) repackDataset();
    const ch = state.dataset.channels[state.focusChannelIndex] || state.dataset.channels[0];
    const base512 = state.packed.baseChannels[state.focusChannelIndex];
    const eff512 = state.packed.effectiveChannels[state.focusChannelIndex];
    const pt = state.patchtstResult?.byChannel?.[state.focusChannelIndex] || null;
    const tm = focusedBands();

    state.lastChartMetrics = drawForecastCanvas(forecastCanvas, {
      baseHistory512: base512,
      effHistory512: eff512,
      ptForecast: pt,
      tmBands: tm,
      hoverPlotStep: state.hoverPlotStep,
      channelUnit: ch?.unit || "",
      hasShock: hasAnyShockOnChannel(),
      frozenDomain: state.isPaintingShock ? state.dragDomain : null,
    });

    const telem = computeForecastTelemetry({
      baseHistory512: base512,
      effectiveHistory512: eff512,
      patchtstChannel: pt,
      timestralBands: tm,
    });
    const unit = ch?.unit ? ` ${ch.unit}` : "";

    mPtPeak.textContent = telem.patchtstPeak != null
      ? `${fmtNum(telem.patchtstPeak, 1)}${unit}`
      : "—";
    mTmSpread.textContent = telem.timestralSpread90 != null
      ? `±${fmtNum(telem.timestralSpread90 / 2, 2)}${unit}`
      : "—";
    mAgreement.textContent = telem.agreementMae != null
      ? `${fmtNum(telem.agreementMae, 2)} MAE (${Math.round(telem.inside90Pct)}% in band)`
      : "—";

    const latParts = [];
    if (state.timingsMs.patchtst != null) latParts.push(`PT ${state.timingsMs.patchtst}ms`);
    if (state.timingsMs.timestral != null) latParts.push(`TM ${state.timingsMs.timestral}ms`);
    if (state.timingsMs.kumo != null) latParts.push(`KM ${state.timingsMs.kumo}ms`);
    const totalNans = state.nanCounts.patchtst + state.nanCounts.timestral + state.nanCounts.kumo;
    mLatency.textContent = latParts.length ? `${latParts.join(" · ")} · ${totalNans} NaN` : "—";

    renderCrosshairReadout();
    return telem;
  }

  function renderSparkGrid() {
    clearEl(sparkGrid);
    const chs = state.dataset.channels.slice(0, PATCHTST_CHANNELS);
    for (let i = 0; i < chs.length; i++) {
      const ch = chs[i];
      const active = i === state.focusChannelIndex;
      const eff512 = state.packed.effectiveChannels[i];
      const pt = state.patchtstResult?.byChannel?.[i] || null;
      const last = eff512[eff512.length - 1];
      const endPred = pt ? pt[pt.length - 1] : null;
      const delta = endPred != null ? endPred - last : null;
      const unit = ch.unit ? ` ${ch.unit}` : "";

      const canvas = makeEl("canvas", {
        class: "spark-canvas",
        width: 140,
        height: 40,
        "aria-hidden": "true",
      });
      const deltaText = delta != null
        ? `${delta >= 0 ? "+" : ""}${fmtNum(delta, 1)}${unit}`
        : `${fmtNum(last, 1)}${unit}`;

      const card = makeEl(
        "button",
        {
          type: "button",
          class: active ? "spark-card active" : "spark-card",
          "aria-pressed": active ? "true" : "false",
          "data-spark-channel": String(i),
        },
        makeEl(
          "span",
          { class: "spark-head" },
          makeEl("strong", { text: ch.name }),
          makeEl("span", {
            class: delta == null
              ? "spark-delta"
              : delta >= 0
              ? "spark-delta is-up"
              : "spark-delta is-down",
            text: deltaText,
          }),
        ),
        canvas,
      );
      card.disabled = state.busy || state.packing;
      card.addEventListener("click", () => focusChannel(i));
      sparkGrid.append(card);
      drawMiniSparkline(canvas, eff512, pt, active);
    }
  }

  function renderKumoQueryForm() {
    clearEl(kumoQueryForm);
    const tab = state.dataset.tabular;

    // Target selector for uploaded CSVs with multiple candidate label columns
    if (state.dataset.isUploaded && (state.dataset.targetCandidates?.length || 0) > 1) {
      kumoTargetRow.hidden = false;
      clearEl(kumoTargetSelect);
      for (const col of state.dataset.targetCandidates) {
        const opt = makeEl("option", { value: col, text: col, selected: col === tab.targetCol });
        kumoTargetSelect.append(opt);
      }
    } else {
      kumoTargetRow.hidden = true;
    }

    if (tab.available === false) {
      kumoUnavailable.hidden = false;
      kumoUnavailable.textContent = tab.unavailableReason;
      kumoRiskCard.hidden = true;
      kumoMetaBadge.textContent = "No categorical target column";
      clearEl(kumoLocoHost);
      return;
    }

    kumoUnavailable.hidden = true;
    kumoRiskCard.hidden = false;
    kumoMetaBadge.textContent =
      `Target: ${tab.targetCol} · ${tab.contextRows.length} labeled context rows · ${tab.riskClasses.length} classes · 0 training steps`;

    for (const field of tab.featureSchema) {
      const wrap = makeEl("div", { class: "q-field" });
      const inputId = `kumo-q-${field.name.replace(/[^a-zA-Z0-9_-]/g, "_")}`;
      wrap.append(makeEl("label", { for: inputId, text: field.label }));

      if (field.type === "categorical") {
        const sel = makeEl("select", { id: inputId, "data-feature": field.name });
        for (const optVal of field.options || []) {
          sel.append(makeEl("option", {
            value: optVal,
            text: optVal,
            selected: String(state.queryRow[field.name]) === String(optVal),
          }));
        }
        sel.addEventListener("change", () => {
          if (state.busy || state.packing) return;
          onQueryFieldEdited(field.name, sel.value);
        });
        wrap.append(sel);
      } else {
        const inp = makeEl("input", {
          id: inputId,
          type: "number",
          "data-feature": field.name,
          value: state.queryRow[field.name] ?? "",
          min: field.min,
          max: field.max,
          step: field.step || "any",
        });
        inp.addEventListener("input", () => {
          if (inp.readOnly) return;
          // Empty field stays "" (Kumo imputes a missing value) — never Number("") === 0.
          onQueryFieldEdited(field.name, parseQueryInputValue(inp.value));
        });
        wrap.append(inp);
      }
      kumoQueryForm.append(wrap);
    }
  }

  function renderKumoSampleTrays() {
    if (!kumoSampleTrays) return;
    clearEl(kumoSampleTrays);
    const tab = state.dataset.tabular;
    if (!tab || tab.available === false) return;

    const classes = tab.riskClasses || [];
    const grouped = new Map(classes.map((cls) => [cls, []]));
    for (let i = 0; i < (tab.contextRows?.length || 0); i++) {
      const label = tab.yContextLabels?.[i];
      if (!grouped.has(label)) grouped.set(label, []);
      grouped.get(label).push({ index: i, row: tab.contextRows[i] });
    }

    const previewFields = (tab.featureSchema || []).slice(0, 2);
    for (const cls of classes) {
      const items = grouped.get(cls) || [];
      const sev = tab.classSeverity?.[cls] || "accent";
      const card = makeEl("div", { class: `ml-tray-card is-${sev}` });

      card.append(
        makeEl(
          "div",
          { class: "ml-tray-title-row" },
          makeEl("strong", { text: cls }),
          makeEl("span", { class: "ml-tray-count", text: `${items.length} samples` }),
        ),
      );

      const list = makeEl("div", { class: "ml-tray-samples" });
      const tail = items.slice(-2).reverse();
      for (const entry of tail) {
        const summary = previewFields
          .map((f) => {
            const val = entry.row?.[f.name];
            return `${f.name.split("_")[0]}=${val === "" || val == null ? "∅" : val}`;
          })
          .join(" · ");
        list.append(
          makeEl(
            "div",
            { class: "ml-tray-chip", title: JSON.stringify(entry.row) },
            makeEl("span", { text: summary || `Row #${entry.index + 1}` }),
          ),
        );
      }
      card.append(list);

      const teachBtn = makeEl("button", {
        type: "button",
        class: "secondary ml-tray-teach-btn",
        text: `+ Teach ${cls}`,
      });
      teachBtn.disabled = state.busy || state.packing;
      teachBtn.addEventListener("click", () => {
        if (state.busy || state.packing) return;
        tab.contextRows.push({ ...state.queryRow });
        tab.yContextLabels.push(cls);
        state.locoRanking = null;
        kumoMetaBadge.textContent =
          `Target: ${tab.targetCol} · ${tab.contextRows.length} labeled context rows · ${tab.riskClasses.length} classes · 0 training steps`;
        renderKumoSampleTrays();
        renderLocoRanking();
        setStatus(
          `Added live query snapshot to "${cls}" sample tray (${tab.contextRows.length} context rows).`,
          "ok",
        );
        if (state.ready.kumo) {
          void runFullPipeline({ runForecasts: false, runKumo: true, includeLoco: false });
        }
      });
      card.append(teachBtn);
      kumoSampleTrays.append(card);
    }
  }

  function renderKumoOutput() {
    clearEl(kumoProbBars);
    const tab = state.dataset.tabular;
    if (tab.available === false) return;

    const pred = state.kumoResult?.predictions?.[0] || null;
    if (!pred) {
      kumoPredClass.textContent = state.ready.kumo ? "Ready to classify" : "Classify (~116 MB)";
      kumoPredClass.className = "risk-badge";
      if (kumoConfReadout) kumoConfReadout.textContent = "–";
      if (kumoGaugeTrack) kumoGaugeTrack.setAttribute("aria-valuenow", "0");
      if (kumoGaugeFill) {
        kumoGaugeFill.className = "ml-gauge-fill";
        kumoGaugeFill.style.inlineSize = "0%";
      }
      kumoPredMeta.textContent = state.ready.kumo
        ? "Click Re-classify or tweak any What-If query feature below."
        : "Click Classify (~116 MB) below or Download Full Studio (~138 MB) to run zero-training classification.";
      return;
    }

    const sev = tab.classSeverity?.[pred.predLabel] || "accent";
    kumoPredClass.textContent = pred.predLabel;
    kumoPredClass.className = `risk-badge is-${sev}`;
    const confPctNum = Math.max(0, Math.min(100, pred.confidence * 100));
    const confPct = confPctNum.toFixed(1);
    const marginPct = (pred.margin * 100).toFixed(1);
    const ent = pred.entropy.toFixed(2);
    const ms = state.timingsMs.kumo != null ? `${state.timingsMs.kumo} ms` : "—";
    if (kumoConfReadout) kumoConfReadout.textContent = `${confPct}%`;
    if (kumoGaugeTrack) {
      kumoGaugeTrack.setAttribute("aria-valuenow", String(Math.round(confPctNum)));
    }
    if (kumoGaugeFill) {
      kumoGaugeFill.className = `ml-gauge-fill is-${sev}`;
      kumoGaugeFill.style.inlineSize = `${confPct}%`;
    }
    kumoPredMeta.textContent = `+${marginPct}% margin · ${ent} bits entropy · ${ms} WASM`;

    const classes = state.kumoResult.classes || tab.riskClasses;
    for (let i = 0; i < classes.length; i++) {
      const cls = classes[i];
      const p = pred.probs[i] ?? 0;
      const pct = Math.max(0, Math.min(100, p * 100));
      const cSev = tab.classSeverity?.[cls] || "accent";

      const row = makeEl(
        "div",
        { class: i === pred.predIndex ? "prob-row is-top" : "prob-row" },
        makeEl(
          "div",
          { class: "prob-head" },
          makeEl("span", { class: "prob-label", text: cls }),
          makeEl("strong", { class: "prob-val", text: `${pct.toFixed(1)}%` }),
        ),
        makeEl(
          "div",
          { class: "prob-track", "aria-hidden": "true" },
          makeEl("div", {
            class: `prob-fill is-${cSev}`,
            style: `inline-size:${pct.toFixed(1)}%`,
          }),
        ),
      );
      kumoProbBars.append(row);
    }
  }

  function renderLocoRanking() {
    clearEl(kumoLocoHost);
    if (!Array.isArray(state.locoRanking) || state.locoRanking.length === 0) {
      kumoLocoHost.append(
        makeEl("p", {
          class: "muted loco-empty",
          text: state.ready.kumo
            ? "Click Compute LOCO Importance to run leave-one-column-out ablation across all features."
            : "Leave-One-Column-Out feature importance appears here once Kumo Tabular loads.",
        }),
      );
      return;
    }

    const maxTv = Math.max(0.05, ...state.locoRanking.map((r) => r.tvDistance || 0));
    const list = makeEl("div", { class: "loco-list" });
    for (const item of state.locoRanking) {
      const tvPct = (item.tvDistance * 100).toFixed(1);
      const barPct = Math.max(3, Math.min(100, (item.tvDistance / maxTv) * 100));
      const dropSign = item.targetProbDrop >= 0 ? "-" : "+";
      const dropPct = (Math.abs(item.targetProbDrop) * 100).toFixed(1);

      const headChildren = [
        makeEl("span", { class: "loco-col", text: `${item.column} = ${item.value}` }),
        makeEl("span", {
          class: "loco-metric",
          text: `ΔTV ${tvPct}% (${dropSign}${dropPct}%)`,
        }),
      ];
      if (item.flipped) {
        headChildren.push(makeEl("span", { class: "loco-flip", text: `→ ${item.ablatedLabel}` }));
      }

      list.append(
        makeEl(
          "div",
          { class: "loco-row" },
          makeEl("div", { class: "loco-head" }, ...headChildren),
          makeEl(
            "div",
            { class: "loco-track", "aria-hidden": "true" },
            makeEl("div", {
              class: item.flipped ? "loco-fill is-flip" : "loco-fill",
              style: `inline-size:${barPct.toFixed(1)}%`,
            }),
          ),
        ),
      );
    }
    kumoLocoHost.append(list);
  }

  function onQueryFieldEdited(name, value) {
    const patched = applyQueryPatch(state.queryRow, { [name]: value });
    state.queryRow = patched.queryRow;
    if (!patched.changed) return;
    state.kumoQueryDirty = true;
    // LOCO ranking explained the previous query row; drop it rather than show stale importances.
    state.locoRanking = null;
    renderLocoRanking();
    scheduleLiveKumoClassify();
  }

  function selectDataset(dataset, { runIfReady = true } = {}) {
    cancelPendingTimers();
    state.dataset = dataset;
    state.focusChannelIndex = dataset.defaultChannelIndex || 0;
    state.shocks = {};
    state.queryRow = { ...(dataset.tabular?.defaultQueryRow || {}) };
    state.patchtstResult = null;
    state.timestralResult = null;
    state.kumoResult = null;
    state.locoRanking = null;
    state.hoverPlotStep = null;
    state.kumoQueryDirty = false;
    state.timingsMs = { patchtst: null, timestral: null, kumo: null, loco: null };
    state.nanCounts = { patchtst: 0, timestral: 0, kumo: 0 };

    datasetMeta.textContent = dataset.description;
    repackDataset();
    renderPresetStrip();
    renderChannelBar();
    renderChartAndMetrics();
    renderSparkGrid();
    renderKumoQueryForm();
    renderKumoSampleTrays();
    renderKumoOutput();
    renderLocoRanking();
    syncButtons();

    if (runIfReady && (state.ready.patchtst || state.ready.timestral || state.ready.kumo)) {
      void runFullPipeline({ includeLoco: true });
    }
  }

  // ── Coordinated Multi-Model Inference Pipelines ───────────────────────────────────────────────

  function buildKumoPayload() {
    const tab = state.dataset.tabular;
    const featureColumns = tab.featureSchema.map((f) => f.name);
    const columnTypes = Object.fromEntries(tab.featureSchema.map((f) => [f.name, f.type]));
    return {
      contextRows: tab.contextRows,
      yContextLabels: tab.yContextLabels,
      queryRows: [{ ...state.queryRow }],
      featureColumns,
      columnTypes,
      classNames: tab.riskClasses,
    };
  }

  async function runStagePatchTST(mySeq) {
    const myDispose = clients.patchtst.disposeSeq;
    const pastCopy = state.packed.pastValues.slice();
    const res = await clients.patchtst.request(
      (id) => ({ type: "forecast", id, pastValues: pastCopy }),
      { transfer: [pastCopy.buffer] },
    );
    if (mySeq !== state.runSeq || myDispose !== clients.patchtst.disposeSeq) return null;
    const unpacked = unpackPatchTSTPredictions(
      res.predictions,
      PATCHTST_HORIZON,
      PATCHTST_CHANNELS,
    );
    const nanCount = res.nanCount ?? unpacked.nanCount;
    state.patchtstResult = {
      byChannel: unpacked.byChannel,
      outputShape: res.outputShape,
      inferMs: res.inferMs,
      ms: res.ms,
      nanCount,
    };
    state.timingsMs.patchtst = res.inferMs ?? res.ms;
    state.nanCounts.patchtst = nanCount;
    return { label: "PatchTST", ms: state.timingsMs.patchtst, nanCount };
  }

  async function runStageTimestral(mySeq) {
    const myDispose = clients.timestral.disposeSeq;
    const capturedChannelIndex = state.focusChannelIndex;
    const eff512 = state.packed.effectiveChannels[capturedChannelIndex];
    const ctxCopy = eff512.slice();
    let allNonNeg = true;
    for (let i = 0; i < ctxCopy.length; i++) {
      if (ctxCopy[i] < 0) {
        allNonNeg = false;
        break;
      }
    }
    const res = await clients.timestral.request(
      (id) => ({
        type: "forecast",
        id,
        context: ctxCopy,
        opts: { horizon: TIMESTRAL_HORIZON, symmetric: true, clipNonnegative: allNonNeg },
      }),
      { transfer: [ctxCopy.buffer] },
    );
    if (
      mySeq !== state.runSeq ||
      myDispose !== clients.timestral.disposeSeq ||
      capturedChannelIndex !== state.focusChannelIndex
    ) {
      return null;
    }
    const bands = extractTimestralBands(res.quantiles, TIMESTRAL_HORIZON);
    const nanCount = (res.nanCount ?? 0) + bands.nanCount;
    state.timestralResult = {
      channelIndex: capturedChannelIndex,
      bands,
      summary: res.summary,
      outputShape: res.outputShape,
      inferMs: res.inferMs,
      ms: res.ms,
      nanCount,
    };
    state.timingsMs.timestral = res.inferMs ?? res.ms;
    state.nanCounts.timestral = nanCount;
    return { label: "Timestral-5M", ms: state.timingsMs.timestral, nanCount };
  }

  async function runStageKumo(mySeq, { includeLoco = false } = {}) {
    if (state.dataset.tabular?.available === false) return null;
    const myDispose = clients.kumo.disposeSeq;
    const payload = buildKumoPayload();

    if (includeLoco && payload.featureColumns.length >= 2) {
      const res = await clients.kumo.request(
        (id) => ({ type: "ablate", id, payload }),
        {
          onStep: (p) => {
            if (mySeq === state.runSeq) {
              setStatus(`Kumo LOCO feature ablation (${p.step}/${p.total}: omitting ${p.column})…`);
            }
          },
        },
      );
      if (mySeq !== state.runSeq || myDispose !== clients.kumo.disposeSeq) return null;
      state.kumoResult = {
        predictions: [res.baseline.prediction],
        classes: res.baseline.classes,
        contextCount: res.baseline.contextCount,
        numFeatures: res.baseline.numFeatures,
        inputShapes: res.baseline.inputShapes,
        outputShape: res.baseline.outputShape,
        nanCount: res.baseline.nanCount ?? 0,
        inferMs: res.baseline.inferMs,
        ms: res.baseline.ms,
      };
      state.locoRanking = res.ranking || [];
      state.kumoQueryDirty = false;
      state.timingsMs.kumo = res.baseline.inferMs ?? res.baseline.ms;
      state.timingsMs.loco = res.totalMs;
      state.nanCounts.kumo = res.baseline.nanCount ?? 0;
      return { label: "Kumo + LOCO", ms: res.totalMs, nanCount: state.nanCounts.kumo };
    }

    const res = await clients.kumo.request((id) => ({ type: "classify", id, payload }));
    if (mySeq !== state.runSeq || myDispose !== clients.kumo.disposeSeq) return null;
    state.kumoResult = res;
    state.kumoQueryDirty = false;
    state.timingsMs.kumo = res.inferMs ?? res.ms;
    state.nanCounts.kumo = res.nanCount ?? 0;
    return { label: "Kumo Tabular", ms: state.timingsMs.kumo, nanCount: state.nanCounts.kumo };
  }

  async function runFullPipeline({
    runForecasts = true,
    runKumo = true,
    includeLoco = false,
    priorOutcomes = [],
  } = {}) {
    const mySeq = ++state.runSeq;
    state.busy = true;
    repackDataset();
    syncButtons();

    const outcomes = [...priorOutcomes];
    const activeNames = [];
    if (runForecasts && state.ready.patchtst) activeNames.push("PatchTST");
    if (runForecasts && state.ready.timestral) activeNames.push("Timestral-5M");
    if (runKumo && state.ready.kumo && state.dataset.tabular?.available !== false) {
      activeNames.push(includeLoco ? "Kumo + LOCO" : "Kumo Tabular");
    }

    if (activeNames.length === 0) {
      state.busy = false;
      syncButtons();
      const resolved = resolvePipelineStatus(outcomes);
      setStatus(resolved.text, resolved.tone);
      return;
    }

    setStatus(`Running ${activeNames.join(" + ")} locally on CPU WASM…`);

    // Execute ready stages cleanly in parallel across their isolated Web Workers!
    const tasks = [];
    if (runForecasts && state.ready.patchtst) {
      tasks.push(
        runStagePatchTST(mySeq)
          .then((
            r,
          ) => (r
            ? {
              status: r.nanCount > 0 ? "warn" : "ok",
              label: r.label,
              ms: r.ms,
              message: r.nanCount > 0 ? `${r.nanCount} NaNs` : "",
            }
            : null)
          )
          .catch((err) => ({
            status: isDisposedError(err) ? "disposed" : "error",
            disposed: isDisposedError(err),
            label: "PatchTST",
            message: String(err?.message || err),
          })),
      );
    }
    if (runForecasts && state.ready.timestral) {
      tasks.push(
        runStageTimestral(mySeq)
          .then((
            r,
          ) => (r
            ? {
              status: r.nanCount > 0 ? "warn" : "ok",
              label: r.label,
              ms: r.ms,
              message: r.nanCount > 0 ? `${r.nanCount} NaNs` : "",
            }
            : null)
          )
          .catch((err) => ({
            status: isDisposedError(err) ? "disposed" : "error",
            disposed: isDisposedError(err),
            label: "Timestral-5M",
            message: String(err?.message || err),
          })),
      );
    }
    if (runKumo && state.ready.kumo && state.dataset.tabular?.available !== false) {
      tasks.push(
        runStageKumo(mySeq, { includeLoco })
          .then((
            r,
          ) => (r
            ? {
              status: r.nanCount > 0 ? "warn" : "ok",
              label: r.label,
              ms: r.ms,
              message: r.nanCount > 0 ? `${r.nanCount} NaNs` : "",
            }
            : null)
          )
          .catch((err) => ({
            status: isDisposedError(err) ? "disposed" : "error",
            disposed: isDisposedError(err),
            label: "Kumo Tabular",
            message: String(err?.message || err),
          })),
      );
    }

    const settled = await Promise.all(tasks);
    if (mySeq !== state.runSeq) return;

    for (const item of settled) {
      if (item) outcomes.push(item);
    }

    state.busy = false;
    renderChartAndMetrics();
    renderSparkGrid();
    renderKumoOutput();
    renderLocoRanking();
    syncButtons();

    const resolved = resolvePipelineStatus(outcomes);
    setStatus(resolved.text, resolved.tone);

    if (state.pendingRerun && isStudioIdle(state)) {
      state.pendingRerun = false;
      void runFullPipeline({ includeLoco: Boolean(state.ready.kumo && !state.locoRanking) });
    }
  }

  async function runTimestralOnly() {
    if (!state.ready.timestral) return;
    await runFullPipeline({ runForecasts: true, runKumo: false });
  }

  function scheduleLiveKumoClassify() {
    if (!state.ready.kumo || state.dataset.tabular?.available === false) return;
    if (state.queryDebounceTimer) clearTimeout(state.queryDebounceTimer);
    state.queryDebounceTimer = setTimeout(() => {
      state.queryDebounceTimer = null;
      if (isStudioIdle(state) && state.ready.kumo) {
        void runFullPipeline({ runForecasts: false, runKumo: true, includeLoco: false });
      }
    }, 150);
  }

  // ── 1-Click Two-Tier Starter Packs (Uses controller.triggerPrimaryAction() + Inline Progress) ─

  const loaders = {};
  const loaderProgressMap = new Map();

  function refreshAggregateLoadProgress() {
    let sum = 0;
    let totalWeight = 0;
    let anyActive = false;
    let anyPercent = false;
    for (const [id, snap] of loaderProgressMap.entries()) {
      const busy = snap?.state === "downloading" || snap?.state === "initialising";
      if (!busy) continue;
      anyActive = true;
      const weight = STAGE_BY_ID[id]?.sizeMB || 1;
      totalWeight += weight;
      if (Number.isFinite(snap?.progress?.percent)) {
        anyPercent = true;
        sum += (snap.progress.percent / 100) * weight;
      }
    }
    if (!anyActive && !state.packing) {
      setInlineProgress(null);
      return;
    }
    if (!anyPercent || totalWeight <= 0) {
      setInlineProgress(0, true);
      return;
    }
    setInlineProgress(sum / totalWeight, false);
  }

  function waitForSettledStageCheck(controller, timeoutMs = 3000) {
    if (!controller?.getSnapshot || !controller?.subscribe) return Promise.resolve();
    if (controller.getSnapshot()?.state !== "checking") return Promise.resolve();
    return new Promise((resolve) => {
      let done = false;
      const finish = () => {
        if (done) return;
        done = true;
        clearTimeout(timer);
        unsub();
        resolve();
      };
      const timer = setTimeout(finish, timeoutMs);
      const unsub = controller.subscribe((snap) => {
        if (snap?.state !== "checking") finish();
      });
    });
  }

  async function triggerStageLoader(stageId) {
    if (state.ready[stageId]) return "ready";
    const ctrl = loaders[stageId];
    if (ctrl?.triggerPrimaryAction) {
      await waitForSettledStageCheck(ctrl);
      if (state.ready[stageId]) return "ready";
      const snap = ctrl.getSnapshot?.();
      if (snap?.state === "unsupported" || snap?.state === "check-timeout") return snap.state;
      await ctrl.triggerPrimaryAction();
      const after = ctrl.getSnapshot?.()?.state;
      if (state.ready[stageId] || after === "ready") return "ready";
      return after || "error";
    }
    const mount = $(`loader-${stageId}`);
    const root = mount?.querySelector(".model-loader");
    return driveLoaderElement(root);
  }

  async function downloadPack(stageIds, label, { includeLocoOnKumo = true } = {}) {
    if (state.packing) return;
    state.packing = true;
    syncButtons();
    setInlineProgress(0, true);
    setStatus(`Downloading & initialising ${label} locally via shared Cache Storage…`);

    const priorOutcomes = [];
    try {
      const settled = await Promise.allSettled(stageIds.map((id) => triggerStageLoader(id)));
      for (let i = 0; i < stageIds.length; i++) {
        const sid = stageIds[i];
        const r = settled[i];
        if (r.status === "rejected") {
          priorOutcomes.push({
            status: "error",
            disposed: false,
            label: STAGE_BY_ID[sid].shortName,
            message: String(r.reason?.message || r.reason),
          });
        } else if (
          r.value === "error" || r.value === "unsupported" || r.value === "check-timeout"
        ) {
          priorOutcomes.push({
            status: "error",
            disposed: false,
            label: STAGE_BY_ID[sid].shortName,
            message: `loader settled with "${r.value}" — check Engine & Local Models to retry`,
          });
        } else if (r.value === "released") {
          priorOutcomes.push({
            status: "disposed",
            disposed: true,
            label: STAGE_BY_ID[sid].shortName,
            message: "released",
          });
        }
      }
    } finally {
      state.packing = false;
      refreshAggregateLoadProgress();
      syncButtons();
    }

    const readyInPack = stageIds.filter((id) => state.ready[id]);
    if (readyInPack.length > 0 && state.busy) {
      state.pendingRerun = true; // runFullPipeline() picks this up once the in-flight run settles
    } else if (readyInPack.length > 0) {
      const runForecasts = readyInPack.includes("patchtst") || readyInPack.includes("timestral");
      const runKumo = readyInPack.includes("kumo");
      await runFullPipeline({
        runForecasts,
        runKumo,
        includeLoco: runKumo && includeLocoOnKumo && !state.locoRanking,
        priorOutcomes,
      });
    } else if (priorOutcomes.length > 0) {
      const resolved = resolvePipelineStatus(priorOutcomes);
      setStatus(resolved.text, resolved.tone);
    }
  }

  // ── 3 Shared Model Loaders (Exact 1:1 Standalone Cache Keys + Literal modelIds, ungrouped) ────

  function onStageReady(stageId) {
    state.ready[stageId] = true;
    syncButtons();
    renderKumoOutput();
    renderLocoRanking();

    // Suppress per-stage auto-runs while downloadPack() coordinates multiple stages
    if (!isStudioIdle(state)) return;
    if (state.autoInitTimer) clearTimeout(state.autoInitTimer);
    state.autoInitTimer = setTimeout(() => {
      state.autoInitTimer = null;
      if (!isStudioIdle(state)) return;
      const needForecast = (state.ready.patchtst && !state.patchtstResult) ||
        (state.ready.timestral && !state.timestralResult);
      const needKumo = state.ready.kumo && !state.kumoResult &&
        state.dataset.tabular?.available !== false;
      if (needForecast || needKumo) {
        void runFullPipeline({
          runForecasts: needForecast,
          runKumo: needKumo,
          includeLoco: needKumo && !state.locoRanking,
        });
      }
    }, 60);
  }

  function onStageDispose(stageId) {
    state.ready[stageId] = false;
    if (stageId === "patchtst") {
      state.patchtstResult = null;
      state.timingsMs.patchtst = null;
      state.nanCounts.patchtst = 0;
    } else if (stageId === "timestral") {
      clearTimestralResult();
    } else if (stageId === "kumo") {
      state.kumoResult = null;
      state.locoRanking = null;
      state.timingsMs.kumo = null;
      state.timingsMs.loco = null;
      state.nanCounts.kumo = 0;
    }
    renderChartAndMetrics();
    renderSparkGrid();
    renderKumoOutput();
    renderLocoRanking();
    syncButtons();
    // Neutral calm status — NEVER flash .status.err on intentional Release!
    setStatus(
      `${STAGE_BY_ID[stageId].shortName} released from memory. Weights stay cached on your device.`,
      "",
    );
  }

  loaders.patchtst = createModelLoader({
    mount: $("loader-patchtst"),
    group: false,
    model: {
      modelId: "onnx-community/granite-timeseries-patchtst",
      runtime: "transformers",
      dtype: "q8",
      sizeMB: 0.77,
      requiresWebGPU: false,
    },
    load: (onProgress) => clients.patchtst.load(onProgress),
    onReady: () => onStageReady("patchtst"),
    dispose: () => clients.patchtst.dispose("Granite PatchTST released from memory"),
    onDispose: () => onStageDispose("patchtst"),
  });

  loaders.timestral = createModelLoader({
    mount: $("loader-timestral"),
    group: false,
    model: {
      modelId: "onnx-community/Timestral-5M-ONNX",
      runtime: "onnxruntime-web",
      dtype: "fp32",
      sizeMB: 21.2,
      requiresWebGPU: false,
    },
    load: (onProgress) => clients.timestral.load(onProgress),
    onReady: () => onStageReady("timestral"),
    dispose: () => clients.timestral.dispose("Timestral-5M released from memory"),
    onDispose: () => onStageDispose("timestral"),
  });

  loaders.kumo = createModelLoader({
    mount: $("loader-kumo"),
    group: false,
    model: {
      modelId: "onnx-community/kumo-tabular-small-classifier-ONNX",
      runtime: "onnxruntime-web",
      dtype: "fp32",
      sizeMB: 115.8,
      requiresWebGPU: false,
    },
    load: (onProgress) => clients.kumo.load(onProgress),
    onReady: () => onStageReady("kumo"),
    dispose: () => clients.kumo.dispose("Kumo Tabular released from memory"),
    onDispose: () => onStageDispose("kumo"),
  });

  for (const [stageId, ctrl] of Object.entries(loaders)) {
    ctrl?.subscribe?.((snap) => {
      loaderProgressMap.set(stageId, snap);
      refreshAggregateLoadProgress();
    });
  }

  // ── Pointer & Direct-Manipulation What-If Shock Painter on Forecast Canvas ────────────────────

  function paintShockFromPointer(e) {
    if (!state.lastChartMetrics) return;
    const rect = forecastCanvas.getBoundingClientRect();
    const relX = e.clientX - rect.left;
    const relY = e.clientY - rect.top;
    const { geom, yMin, yMax } = state.lastChartMetrics;
    const proj = projectPointerToChart(relX, relY, geom, yMin, yMax);
    state.hoverPlotStep = proj.plotStep;

    const chIdx = state.focusChannelIndex;
    const base512 = state.packed.baseChannels[chIdx];
    const nextDeltas = paintWhatIfShock(
      base512,
      state.shocks[chIdx],
      proj.contextStepIndex,
      proj.dataVal,
      { radius: 2 },
    );
    state.shocks[chIdx] = nextDeltas;
    repackDataset();
    renderChartAndMetrics(); // spark grid + channel pills refresh once on pointerup
  }

  forecastCanvas.addEventListener("pointerdown", (e) => {
    if (!isStudioIdle(state) || !state.lastChartMetrics) return;
    const rect = forecastCanvas.getBoundingClientRect();
    const relX = e.clientX - rect.left;
    const relY = e.clientY - rect.top;
    const { geom, yMin, yMax } = state.lastChartMetrics;
    const proj = projectPointerToChart(relX, relY, geom, yMin, yMax);
    if (!proj.inShockZone) {
      state.hoverPlotStep = proj.plotStep;
      renderChartAndMetrics();
      return;
    }
    cancelPendingTimers();
    state.dragDomain = { yMin, yMax };
    state.isPaintingShock = true;
    forecastCanvas.setPointerCapture?.(e.pointerId);
    syncButtons();
    paintShockFromPointer(e);
  });

  forecastCanvas.addEventListener("pointermove", (e) => {
    if (!state.lastChartMetrics) return;
    const rect = forecastCanvas.getBoundingClientRect();
    const relX = e.clientX - rect.left;
    const relY = e.clientY - rect.top;
    const { geom, yMin, yMax } = state.lastChartMetrics;
    const proj = projectPointerToChart(relX, relY, geom, yMin, yMax);
    if (state.isPaintingShock) {
      paintShockFromPointer(e);
    } else if (state.hoverPlotStep !== proj.plotStep) {
      state.hoverPlotStep = proj.plotStep;
      renderChartAndMetrics();
    }
  });

  function finishShockPaint() {
    if (!state.isPaintingShock) return;
    state.isPaintingShock = false;
    state.dragDomain = null;
    renderChannelBar();
    renderChartAndMetrics();
    renderSparkGrid();
    syncButtons();
    // Also catch up any Kumo work whose debounce/auto-init timer was cancelled by this drag.
    const runKumo = Boolean(
      state.ready.kumo &&
        state.dataset.tabular?.available !== false &&
        (state.kumoQueryDirty || !state.kumoResult),
    );
    const runForecasts = state.ready.patchtst || state.ready.timestral;
    if ((runForecasts || runKumo) && !state.busy && !state.packing) {
      void runFullPipeline({ runForecasts, runKumo, includeLoco: runKumo && !state.locoRanking });
    }
  }

  forecastCanvas.addEventListener("pointerup", finishShockPaint);
  forecastCanvas.addEventListener("pointercancel", finishShockPaint);
  forecastCanvas.addEventListener("pointerleave", () => {
    if (state.isPaintingShock) return;
    if (state.hoverPlotStep != null) {
      state.hoverPlotStep = null;
      renderChartAndMetrics();
    }
  });

  // ── Accessible Shock Presets, Forecast->Risk Sync & File Import ───────────────────────────────

  async function applyShockSigma(rawSigma) {
    if (!isStudioIdle(state)) return { busy: true };
    const checked = validateShockSigma(rawSigma);
    if (!checked.ok) return { error: checked.error };
    const sigma = checked.sigma;
    const chIdx = state.focusChannelIndex;
    const base512 = state.packed.baseChannels[chIdx];
    if (!sigma) {
      delete state.shocks[chIdx];
    } else {
      state.shocks[chIdx] = buildPresetShockDeltas(base512, { sigma, width: 18 });
    }
    repackDataset();
    renderChannelBar();
    renderChartAndMetrics();
    renderSparkGrid();
    syncButtons();
    if ((state.ready.patchtst || state.ready.timestral) && !state.busy && !state.packing) {
      await runFullPipeline({ runForecasts: true, runKumo: false });
    }
    return buildSnapshot();
  }

  shockSurgeBtn.addEventListener("click", () => {
    void applyShockSigma(2.2);
  });

  shockDropBtn.addEventListener("click", () => {
    void applyShockSigma(-2.2);
  });

  shockResetBtn.addEventListener("click", () => {
    if (state.busy || state.packing) return;
    state.shocks = {};
    repackDataset();
    renderChannelBar();
    renderChartAndMetrics();
    renderSparkGrid();
    syncButtons();
    if (state.ready.patchtst || state.ready.timestral) {
      void runFullPipeline({ runForecasts: true, runKumo: false });
    }
  });

  syncForecastRiskBtn.addEventListener("click", () => {
    if (state.busy || state.packing || !state.patchtstResult?.byChannel) return;
    const bridged = deriveRiskQueryFromForecast(
      state.dataset,
      state.queryRow,
      state.patchtstResult.byChannel,
      focusedBands(),
      state.focusChannelIndex,
    );
    if (!bridged.updatedFields.length) return;
    state.queryRow = bridged.queryRow;
    state.kumoQueryDirty = true;
    state.locoRanking = null;
    renderKumoQueryForm();
    if (state.ready.kumo) {
      void runFullPipeline({ runForecasts: false, runKumo: true, includeLoco: true });
    } else {
      setStatus(
        `Synced forecast peaks (${
          bridged.updatedFields.join(", ")
        }) into Kumo's query row. Load Kumo to classify.`,
        "",
      );
    }
  });

  kumoClassifyBtn.addEventListener("click", () => {
    if (state.busy || state.packing) return;
    if (state.ready.kumo) {
      void runFullPipeline({ runForecasts: false, runKumo: true, includeLoco: false });
      return;
    }
    void downloadPack(["kumo"], "Kumo Tabular Small (~116 MB)", { includeLocoOnKumo: false });
  });

  kumoLocoBtn.addEventListener("click", () => {
    if (state.busy || state.packing) return;
    if (state.ready.kumo) {
      void runFullPipeline({ runForecasts: false, runKumo: true, includeLoco: true });
      return;
    }
    void downloadPack(["kumo"], "Kumo Tabular Small (~116 MB)", { includeLocoOnKumo: true });
  });

  if (exportClassifierBtn) {
    exportClassifierBtn.addEventListener("click", () => {
      if (state.busy || state.packing || state.dataset.tabular?.available === false) return;
      const tab = state.dataset.tabular;
      const payload = {
        schema: "webai.instant-ml-classifier.v1",
        datasetId: state.dataset.id,
        datasetTitle: state.dataset.title,
        targetCol: tab.targetCol,
        riskClasses: tab.riskClasses,
        classSeverity: tab.classSeverity,
        featureSchema: tab.featureSchema,
        contextRows: tab.contextRows,
        yContextLabels: tab.yContextLabels,
        queryRow: state.queryRow,
        lastPrediction: state.kumoResult?.predictions?.[0] || null,
        locoRanking: state.locoRanking || null,
        exportedAt: new Date().toISOString(),
      };
      const blob = new Blob([JSON.stringify(payload, null, 2)], {
        type: "application/json;charset=utf-8",
      });
      deliverBlobDownload(
        blob,
        `instant-ml-classifier-${sanitizeFileToken(state.dataset.id)}.json`,
      );
      setStatus(
        `Exported few-shot classifier state (${tab.contextRows.length} context samples across ${tab.riskClasses.length} classes).`,
        "ok",
      );
    });
  }

  kumoResetQueryBtn.addEventListener("click", () => {
    if (state.busy || state.packing) return;
    state.queryRow = { ...(state.dataset.tabular?.defaultQueryRow || {}) };
    state.kumoQueryDirty = true;
    state.locoRanking = null;
    renderKumoQueryForm();
    renderLocoRanking();
    if (state.ready.kumo) {
      void runFullPipeline({ runForecasts: false, runKumo: true, includeLoco: false });
    }
  });

  kumoTargetSelect.addEventListener("change", () => {
    if (!state.dataset.isUploaded || state.busy || state.packing) return;
    const nextTarget = kumoTargetSelect.value;
    state.dataset.tabular = buildTabularSpecFromRows(
      state.dataset.rawRows,
      state.dataset.headers,
      state.dataset.colMeta,
      nextTarget,
    );
    state.queryRow = { ...(state.dataset.tabular.defaultQueryRow || {}) };
    state.kumoResult = null;
    state.locoRanking = null;
    renderKumoQueryForm();
    renderKumoSampleTrays();
    renderKumoOutput();
    renderLocoRanking();
    syncButtons();
    if (state.ready.kumo && state.dataset.tabular.available !== false) {
      void runFullPipeline({ runForecasts: false, runKumo: true, includeLoco: true });
    }
  });

  async function ingestUploadedFile(file) {
    if (!file || !isStudioIdle(state)) return;
    if (file.size > 15 * 1024 * 1024) {
      setStatus(
        "File exceeds 15 MB browser safety limit. Please select a smaller CSV/TSV/JSON file.",
        "err",
      );
      return;
    }
    cancelPendingTimers();
    state.busy = true; // hold across the async read + parse so no run/edit can interleave
    syncButtons();
    setStatus(`Parsing ${file.name} locally…`);
    let parsed = null;
    try {
      const text = await file.text();
      await yieldToMain();
      parsed = parseSpreadsheetDataset(text, { fileName: file.name });
    } catch (err) {
      setStatus(`Could not parse ${file.name}: ${String(err?.message || err)}`, "err");
    } finally {
      state.busy = false;
      syncButtons();
    }
    if (!parsed) return;
    selectDataset(parsed, { runIfReady: true });
    if (!state.ready.patchtst && !state.ready.timestral && !state.ready.kumo) {
      setStatus(
        `Loaded ${file.name} (${parsed.totalRows} rows · ${parsed.channels.length} numeric channels) locally. Click Load Forecast Pack (~22 MB) or Load Full Studio (~138 MB).`,
        "ok",
      );
    }
  }

  csvFileInput.addEventListener("change", () => {
    const file = csvFileInput.files?.[0];
    csvFileInput.value = "";
    if (file) void ingestUploadedFile(file);
  });

  workspaceFrame.addEventListener("dragover", (e) => {
    e.preventDefault();
    workspaceFrame.dataset.dropHover = "true";
  });
  workspaceFrame.addEventListener("dragleave", (e) => {
    if (!workspaceFrame.contains(e.relatedTarget)) {
      delete workspaceFrame.dataset.dropHover;
    }
  });
  workspaceFrame.addEventListener("drop", (e) => {
    e.preventDefault();
    delete workspaceFrame.dataset.dropHover;
    const file = e.dataTransfer?.files?.[0];
    if (file) void ingestUploadedFile(file);
  });

  // ── Pack Starter & Run Buttons ────────────────────────────────────────────────────────────────

  loadForecastPackBtn.addEventListener("click", () => {
    void downloadPack(FORECAST_PACK_STAGE_IDS, "Forecast Pack (PatchTST + Timestral-5M)");
  });
  loadFullStudioBtn.addEventListener("click", () => {
    void downloadPack(
      FULL_STUDIO_STAGE_IDS,
      "Full Studio (PatchTST + Timestral-5M + Kumo Tabular)",
    );
  });
  runAllBtn.addEventListener("click", () => {
    if (!state.busy && !state.packing) {
      void runFullPipeline({ includeLoco: Boolean(state.ready.kumo && !state.locoRanking) });
    }
  });

  // ── Immutable Snapshot Exporters (CSV, JSON, PNG) ─────────────────────────────────────────────

  function buildSnapshot() {
    const base512 = state.packed.baseChannels[state.focusChannelIndex];
    const eff512 = state.packed.effectiveChannels[state.focusChannelIndex];
    const telemetry = computeForecastTelemetry({
      baseHistory512: base512,
      effectiveHistory512: eff512,
      patchtstChannel: state.patchtstResult?.byChannel?.[state.focusChannelIndex] || null,
      timestralBands: focusedBands(),
    });
    return captureStudioSnapshot({
      dataset: state.dataset,
      focusChannelIndex: state.focusChannelIndex,
      patchtstResult: state.patchtstResult,
      timestralResult: focusedBands() ? state.timestralResult : null,
      kumoResult: state.kumoResult,
      locoRanking: state.locoRanking,
      queryRow: state.queryRow,
      telemetry,
      timingsMs: state.timingsMs,
    });
  }

  exportCsvBtn.addEventListener("click", () => {
    if (state.busy || state.packing) return;
    const snap = buildSnapshot();
    const csv = formatStudioForecastCsv(snap);
    const blob = new Blob([csv], { type: "text/csv;charset=utf-8" });
    deliverBlobDownload(
      blob,
      `instant-ml-${sanitizeFileToken(snap.datasetId)}-${
        sanitizeFileToken(snap.focusChannelName)
      }.csv`,
    );
    setExportStatus(
      `Exported formula-safe RFC 4180 CSV (${snap.channelNames.length} channels · ${snap.datasetTitle}).`,
      "ok",
    );
  });

  exportJsonBtn.addEventListener("click", () => {
    if (state.busy || state.packing) return;
    const snap = buildSnapshot();
    const json = formatStudioReportJson(snap);
    const blob = new Blob([json], { type: "application/json;charset=utf-8" });
    deliverBlobDownload(blob, `instant-ml-${sanitizeFileToken(snap.datasetId)}-report.json`);
    setExportStatus(`Exported immutable JSON report (${snap.datasetTitle}).`, "ok");
  });

  exportPngBtn.addEventListener("click", () => {
    if (state.busy || state.packing) return;
    const snap = buildSnapshot();
    forecastCanvas.toBlob((blob) => {
      if (!blob) {
        setExportStatus("PNG chart encoding failed in this browser.", "err");
        return;
      }
      deliverBlobDownload(
        blob,
        `instant-ml-${sanitizeFileToken(snap.datasetId)}-${
          sanitizeFileToken(snap.focusChannelName)
        }.png`,
      );
      setExportStatus(
        `Saved high-DPI forecast chart PNG (${forecastCanvas.width}×${forecastCanvas.height}).`,
        "ok",
      );
    }, "image/png");
  });

  // ── Responsive Canvas Redraw, Theme Reactivity & WebMCP Lifecycle ────────────────────────────

  const ro = typeof ResizeObserver === "function"
    ? new ResizeObserver(() => renderChartAndMetrics())
    : null;
  ro?.observe(forecastCanvas);

  const darkMq = typeof window !== "undefined" && window.matchMedia
    ? window.matchMedia("(prefers-color-scheme: dark)")
    : null;
  const onThemeChange = () => {
    renderChartAndMetrics();
    renderSparkGrid();
  };
  darkMq?.addEventListener?.("change", onThemeChange);

  const mcpHandle = registerStudioWebMcpTools({
    getSnapshot: () => buildSnapshot(),
    applyShockSigma: (sigma) => applyShockSigma(sigma),
    classifyQueryPatch: async (patch) => {
      if (!isStudioIdle(state)) return { busy: true };
      if (state.dataset.tabular?.available === false) {
        return { error: state.dataset.tabular.unavailableReason };
      }
      const patched = applyQueryPatch(state.queryRow, patch || {});
      state.queryRow = patched.queryRow;
      if (patched.changed) {
        state.kumoQueryDirty = true;
        state.locoRanking = null; // non-LOCO classify below: never pair new query with stale LOCO
      }
      renderKumoQueryForm();
      renderLocoRanking();
      if (state.ready.kumo) {
        await runFullPipeline({ runForecasts: false, runKumo: true, includeLoco: false });
      }
      return buildSnapshot();
    },
  });

  function teardown() {
    cancelPendingTimers();
    mcpHandle.cleanup();
    revokePendingDownloads();
    ro?.disconnect?.();
    darkMq?.removeEventListener?.("change", onThemeChange);
  }

  window.addEventListener("pagehide", teardown);

  // Initial synchronous workbench render (instant above-the-fold interactivity before models download!)
  selectDataset(OPERATIONAL_DATASETS[0], { runIfReady: false });

  return {
    state,
    clients,
    buildSnapshot,
    applyShockSigma,
    downloadPack,
    cleanup: teardown,
  };
}
