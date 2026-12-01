// Time-Series Forecast Lab Controller (/showcases/forecast-lab/, standalone PWA: forecast.webai.show)
// Runs 3 distinct CPU-WASM neural time-series foundation models strictly off the main thread (~22.3 MB total):
//   Stage 1: ../../models/timestral-5m/worker.js                 (onnx-community/Timestral-5M-ONNX, 21.2 MB fp32)
//   Stage 2: ../../models/granite-timeseries-patchtst/worker.js  (onnx-community/granite-timeseries-patchtst, 0.77 MB q8)
//   Stage 3: ./patchtsmixer-worker.js                            (onnx-community/granite-timeseries-patchtsmixer, 0.29 MB int8)
//
// Zero DOM access at module top level so Node unit tests can import WORKER_URLS, StageWorkerClient,
// isDisposedError, yieldToMain, and registerForecastLabWebMcpTools cleanly.

import {
  applyDropoutMask,
  applyPointEdit,
  applyShockPulse,
  applyTrendShift,
  buildBenchmarkReportJson,
  buildDatasetSplit,
  buildForecastCsv,
  buildLeaderboard,
  buildStandaloneSvg,
  COMBINED_PACK_SIZE_MB,
  computeConsensusForecast,
  computeSeasonalNaive,
  computeSeriesStats,
  CONTEXT_LENGTH,
  detectForecastAnomalies,
  evaluateForecastMetrics,
  FORECAST_PRESETS,
  getPresetById,
  imputeLinear,
  MAX_UPLOAD_BYTES,
  packGranitePastValues,
  parseTimeSeriesText,
  PATCHTSMIXER_DTYPE,
  PATCHTSMIXER_RUNTIME,
  PATCHTSMIXER_SIZE_MB,
  PATCHTST_DTYPE,
  PATCHTST_RUNTIME,
  PATCHTST_SIZE_MB,
  PREDICTION_LENGTH,
  stitchTimestralChunks,
  TIMESTRAL_CHUNK,
  TIMESTRAL_DTYPE,
  TIMESTRAL_RUNTIME,
  TIMESTRAL_SIZE_MB,
  unpackGranitePredictions,
} from "./forecast-core.mjs";

export const WORKER_URLS = Object.freeze({
  timestral: new URL("../../models/timestral-5m/worker.js", import.meta.url),
  patchtst: new URL("../../models/granite-timeseries-patchtst/worker.js", import.meta.url),
  patchtsmixer: new URL("./patchtsmixer-worker.js", import.meta.url),
});

function makeDisposedError(message) {
  const err = new Error(message || "Model released from memory");
  err.code = "DISPOSED";
  err.isDisposed = true;
  return err;
}

export function isDisposedError(err) {
  return Boolean(
    err && (err.isDisposed === true || err.code === "DISPOSED" || err.cancelledByEpoch === true),
  );
}

export function yieldToMain() {
  if (globalThis.scheduler && typeof globalThis.scheduler.yield === "function") {
    return globalThis.scheduler.yield();
  }
  return new Promise((resolve) => setTimeout(resolve, 0));
}

// ── Lifecycle-Safe FIFO Stage Worker Client ──────────────────────────────────

export class StageWorkerClient {
  constructor({
    label,
    workerUrl,
    workerFactory = null,
    resultTypes = ["result"],
    supportsDispose = true,
  }) {
    this.label = label;
    this.workerUrl = workerUrl;
    this._workerFactory = workerFactory;
    this._resultTypes = new Set(resultTypes);
    this._supportsDispose = Boolean(supportsDispose);

    this.worker = null;
    this.ready = false;
    this.readyInfo = null;
    this.disposeSeq = 0;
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
      ? this._workerFactory(this.workerUrl)
      : new Worker(this.workerUrl, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this.disposeSeq += 1;
      this._teardown(worker, err, { sendDispose: false });
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data, worker);
    });
    worker.addEventListener("error", (e) => {
      e?.preventDefault?.();
      onFatal(new Error(e?.message || `${this.label} worker crashed or failed to start`));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error(`${this.label} worker sent an unreadable message`));
    });

    this.worker = worker;
    return worker;
  }

  _teardown(worker, err, { sendDispose = false } = {}) {
    if (this.worker === worker) this.worker = null;
    this.ready = false;
    this.readyInfo = null;
    this._loading = false;
    if (worker) {
      if (sendDispose && this._supportsDispose) {
        try {
          worker.postMessage({ type: "dispose" });
        } catch {
          // Worker already closing.
        }
      }
      try {
        worker.terminate();
      } catch {
        // Worker already terminated.
      }
    }
    this._rejectAll(err);
  }

  _rejectAll(err) {
    const loadWaiters = this._loadWaiters.splice(0);
    for (const w of loadWaiters) w.reject(err);

    const queued = this._queue.splice(0);
    for (const q of queued) q.reject(err);

    const pending = [...this._pending.values()];
    this._pending.clear();
    this._inFlight = null;
    for (const p of pending) p.reject(err);
  }

  _onMessage(msg, worker) {
    if (!msg || typeof msg !== "object" || this.worker !== worker) return;

    if (msg.type === "progress") {
      if (typeof this.onProgress === "function") {
        this.onProgress(msg.p || msg);
      }
      return;
    }

    if (msg.type === "ready") {
      this.ready = true;
      this.readyInfo = msg;
      this._loading = false;
      const waiters = this._loadWaiters.splice(0);
      for (const w of waiters) w.resolve(msg);
      return;
    }

    if (msg.type === "disposed" || msg.type === "batchProgress") {
      return;
    }

    if (msg.type === "error") {
      const err = new Error(msg.message || `${this.label} inference failed`);
      if (msg.id != null && this._pending.has(msg.id)) {
        const entry = this._pending.get(msg.id);
        this._pending.delete(msg.id);
        if (this._inFlight === entry) this._inFlight = null;
        entry.reject(err);
        this._drainQueue();
        return;
      }
      if (this._loading || this._loadWaiters.length > 0) {
        this._loading = false;
        const waiters = this._loadWaiters.splice(0);
        for (const w of waiters) w.reject(err);
        return;
      }
      if (this._inFlight) {
        const cur = this._inFlight;
        this._pending.delete(cur.id);
        this._inFlight = null;
        cur.reject(err);
        this._drainQueue();
      }
      return;
    }

    if (this._resultTypes.has(msg.type)) {
      let entry = null;
      if (msg.id != null && this._pending.has(msg.id)) {
        entry = this._pending.get(msg.id);
        this._pending.delete(msg.id);
      } else if (this._inFlight) {
        entry = this._inFlight;
        this._pending.delete(entry.id);
      }
      if (entry) {
        if (this._inFlight === entry) this._inFlight = null;
        entry.resolve(msg);
        this._drainQueue();
      }
    }
  }

  _drainQueue() {
    if (this._inFlight || this._queue.length === 0) return;
    if (!this.worker) return;
    const next = this._queue.shift();
    if (next.disposeSeq !== this.disposeSeq) {
      next.reject(makeDisposedError(`${this.label} released from memory`));
      this._drainQueue();
      return;
    }
    this._inFlight = next;
    this._pending.set(next.id, next);
    try {
      this.worker.postMessage(next.message, next.transfer);
    } catch (err) {
      this._pending.delete(next.id);
      this._inFlight = null;
      next.reject(err);
      this._drainQueue();
    }
  }

  load(onProgress) {
    if (typeof onProgress === "function") this.onProgress = onProgress;
    if (this.ready && this.worker) return Promise.resolve(this.readyInfo);

    const worker = this._ensureWorker();
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (!this._loading) {
        this._loading = true;
        try {
          worker.postMessage({ type: "load" });
        } catch (err) {
          this._loading = false;
          const waiters = this._loadWaiters.splice(0);
          for (const w of waiters) w.reject(err);
        }
      }
    });
  }

  request(payload, transfer = []) {
    const worker = this._ensureWorker();
    if (!worker) return Promise.reject(new Error(`${this.label} worker unavailable`));
    const id = ++this._id;
    const seq = this.disposeSeq;
    return new Promise((resolve, reject) => {
      this._queue.push({
        id,
        disposeSeq: seq,
        message: { ...payload, id },
        transfer,
        resolve,
        reject,
      });
      this._drainQueue();
    });
  }

  async dispose(reason = "Model released from memory") {
    this.disposeSeq += 1;
    const worker = this.worker;
    if (!worker) {
      this.ready = false;
      this.readyInfo = null;
      this._loading = false;
      this._rejectAll(makeDisposedError(reason));
      return;
    }
    this._teardown(worker, makeDisposedError(reason), { sendDispose: true });
  }

  terminate() {
    this.disposeSeq += 1;
    this._teardown(this.worker, makeDisposedError("Page closed"), { sendDispose: false });
  }
}

// ── WebMCP Imperative Tool Registration (document.modelContext || navigator.modelContext) ──

export function registerForecastLabWebMcpTools(handlers, explicitContext = null) {
  const modelContext =
    explicitContext ||
    (typeof document !== "undefined" ? document.modelContext : null) ||
    (typeof navigator !== "undefined" ? navigator.modelContext : null);

  if (!modelContext || typeof modelContext.registerTool !== "function") {
    return { registered: [], cleanup: () => {} };
  }

  const controller = new AbortController();
  const registered = [];

  const defs = [
    {
      name: "inspect_forecast_lab",
      description:
        "Inspect the active Time-Series Forecast Lab dataset, user chart perturbations, 3-model readiness, walk-forward MAE/RMSE/sMAPE leaderboard, and anomaly residual flags.",
      inputSchema: { type: "object", properties: {} },
      annotations: { readOnlyHint: true },
      execute: () => {
        const s = handlers.getState();
        return {
          datasetId: s.dataset?.id || null,
          datasetTitle: s.dataset?.title || null,
          channel: s.dataset?.channels?.[s.channelIdx]?.label || null,
          horizon: s.horizon,
          editCount: s.editCount,
          ready: { ...s.ready },
          walkForwardMode: s.walkForwardMode,
          leaderboard: s.leaderboard.map((r) => ({
            rank: r.rank,
            id: r.id,
            mae: Number(r.mae.toFixed(3)),
            rmse: Number(r.rmse.toFixed(3)),
            smape: Number(r.smape.toFixed(2)),
            inferMs: r.inferMs,
          })),
          anomalies: {
            critical: s.anomalies?.critCount ?? 0,
            warning: s.anomalies?.warnCount ?? 0,
          },
        };
      },
    },
    {
      name: "inject_series_perturbation",
      description:
        "Switch domain preset or inject a shock pulse, trend shift, or NaN missing-value dropout onto the active lookback series.",
      inputSchema: {
        type: "object",
        properties: {
          presetId: {
            type: "string",
            enum: FORECAST_PRESETS.map((p) => p.id),
            description: "Optional domain preset identifier to load.",
          },
          action: {
            type: "string",
            enum: ["shock", "trend", "dropout", "reset"],
            description: "Perturbation operator to apply to the lookback window.",
          },
          stepOffsetFromEnd: {
            type: "number",
            description: "Steps back from forecast origin (1..512).",
          },
          sigma: {
            type: "number",
            description: "Magnitude in standard deviations (0.5..4.0).",
          },
        },
      },
      execute: (input = {}) => handlers.applyWebMcpPerturbation(input),
    },
    {
      name: "export_forecast_benchmark",
      description:
        "Export the OWASP formula-safe CSV, standalone vector SVG chart, and JSON benchmark report for the active forecast run.",
      inputSchema: { type: "object", properties: {} },
      annotations: { readOnlyHint: true },
      execute: () => handlers.exportBundle(),
    },
  ];

  for (const def of defs) {
    try {
      modelContext.registerTool(def, { signal: controller.signal });
      registered.push(def.name);
    } catch {
      // Feature-detected WebMCP registration is optional.
    }
  }

  return {
    registered,
    cleanup: () => controller.abort(),
  };
}

// ── Main Showcase Controller ─────────────────────────────────────────────────

export function initForecastLab({
  createModelLoader,
  createModelPack,
  initStudioBar,
  hydrateShowCode,
  doc = globalThis.document,
} = {}) {
  const dom = doc;
  const $ = (id) => dom.getElementById(id);

  const shell = initStudioBar?.({
    root: dom,
    standaloneHost: "forecast.webai.show",
    canonicalUrl: "https://webai.show/showcases/forecast-lab/",
  }) || {};

  hydrateShowCode?.(dom);

  const workspaceFrame = $("workspaceFrame");
  const presetGroup = $("presetGroup");
  const seriesFileInput = $("seriesFileInput");
  const runAllBtn = $("runAllBtn");
  const toolGroup = $("toolGroup");
  const undoEditBtn = $("undoEditBtn");
  const resetEditsBtn = $("resetEditsBtn");
  const walkForwardBtn = $("walkForwardBtn");
  const openExportBtn = $("openExportBtn");
  const channelSelect = $("channelSelect");
  const horizonSelect = $("horizonSelect");
  const editBadge = $("editBadge");
  const canvas = $("forecastCanvas");
  const canvasA11ySubtree = $("canvasA11ySubtree");
  const strengthSlider = $("strengthSlider");
  const strengthOut = $("strengthOut");
  const zoomSlider = $("zoomSlider");
  const zoomOut = $("zoomOut");
  const cursorTelemetry = $("cursorTelemetry");
  const studioStatus = $("studioStatus");
  const pipelineProgress = $("pipelineProgress");

  // Right column — Leaderboard & Anomalies
  const leaderboardMeta = $("leaderboardMeta");
  const metricWinner = $("metricWinner");
  const metricBestMae = $("metricBestMae");
  const metricCoverage = $("metricCoverage");
  const metricTotalMs = $("metricTotalMs");
  const leaderboardBody = $("leaderboardBody");
  const anomalyMeta = $("anomalyMeta");
  const layerFanBtn = $("layerFanBtn");
  const layerPatchTstBtn = $("layerPatchTstBtn");
  const layerPatchMixerBtn = $("layerPatchMixerBtn");
  const layerTruthBtn = $("layerTruthBtn");
  const anomalyList = $("anomalyList");
  const quickCsvBtn = $("quickCsvBtn");
  const quickSvgBtn = $("quickSvgBtn");
  const quickJsonBtn = $("quickJsonBtn");
  const openExportCardBtn = $("openExportCardBtn");

  // Diagnostics & Export Dialog
  const diagTimestral = $("diagTimestral");
  const diagPatchTst = $("diagPatchTst");
  const diagPatchMixer = $("diagPatchMixer");
  const diagIntegrity = $("diagIntegrity");
  const exportDialog = $("exportDialog");
  const exportSvgPreview = $("exportSvgPreview");
  const exportJsonPreview = $("exportJsonPreview");
  const exportDialogStatus = $("exportDialogStatus");
  const dialogCsvBtn = $("dialogCsvBtn");
  const dialogSvgBtn = $("dialogSvgBtn");
  const dialogJsonBtn = $("dialogJsonBtn");
  const dialogCopyJsonBtn = $("dialogCopyJsonBtn");
  const dialogCloseBtn = $("dialogCloseBtn");
  const dialogDoneBtn = $("dialogDoneBtn");

  const timestralClient = new StageWorkerClient({
    label: "Stage 1 · Mistral Timestral-5M",
    workerUrl: WORKER_URLS.timestral,
    resultTypes: ["result"],
    supportsDispose: true,
  });

  const patchtstClient = new StageWorkerClient({
    label: "Stage 2 · IBM Granite PatchTST",
    workerUrl: WORKER_URLS.patchtst,
    resultTypes: ["result"],
    supportsDispose: true,
  });

  const patchtsmixerClient = new StageWorkerClient({
    label: "Stage 3 · IBM Granite PatchTSMixer",
    workerUrl: WORKER_URLS.patchtsmixer,
    resultTypes: ["result"],
    supportsDispose: true,
  });

  const state = {
    dataset: FORECAST_PRESETS[0],
    channelIdx: 0,
    horizon: PREDICTION_LENGTH, // 96 steps (512 -> 96)
    visibleContext: 192,
    activeTool: "drag", // drag | shock | trend | dropout
    strengthSigma: 2.5,
    split: null,
    editedContextByChannel: [],
    undoStack: [],
    editCount: 0,
    layers: {
      fan: true,
      patchtst: true,
      patchtsmixer: true,
      truth: true,
    },
    cursorGlobalIdx: null, // 0 .. visibleContext + horizon - 1
    focusedAnomalyStep: null,
    results: {
      timestral: null,
      patchtst: null,
      patchtsmixer: null,
      consensus: null,
      naive: null,
    },
    leaderboard: [],
    anomalies: null,
    walkForwardMode: "single-origin",
    ready: {
      timestral: false,
      patchtst: false,
      patchtsmixer: false,
    },
    busy: false,
    pendingRerun: false,
    autoRunTriggered: false,
    epoch: 0,
    diagnostics: {
      timestralMs: null,
      timestralNan: 0,
      patchtstMs: null,
      patchtstNan: 0,
      patchtsmixerMs: null,
      patchtsmixerNan: 0,
      imputedCount: 0,
    },
  };

  let timestralLoader = null;
  let patchtstLoader = null;
  let patchtsmixerLoader = null;
  let studioPack = null;
  let lastSvgBlobUrl = null;
  let chartLayout = null;
  let pointerDragging = false;
  let dragChanged = false;
  let lastDragIdx = null;
  let supportsHtmlInCanvas = false;

  const ctx2d = canvas?.getContext?.("2d") || null;
  if (
    canvas &&
    typeof globalThis.HTMLCanvasElement !== "undefined" &&
    "requestPaint" in globalThis.HTMLCanvasElement.prototype
  ) {
    supportsHtmlInCanvas = true;
    canvas.onpaint = () => paintChart();
  }

  // ── Status, Progress & Download Helpers ────────────────────────────────────

  function setStatus(message, tone = "") {
    if (!studioStatus) return;
    studioStatus.textContent = message;
    studioStatus.classList.remove("ok", "err");
    if (tone === "ok") studioStatus.classList.add("ok");
    else if (tone === "err") studioStatus.classList.add("err");
  }

  function setProgress(value, max = 100, visible = true) {
    if (!pipelineProgress) return;
    pipelineProgress.hidden = !visible;
    if (!visible) return;
    pipelineProgress.max = max;
    if (value == null) pipelineProgress.removeAttribute("value");
    else pipelineProgress.value = value;
  }

  function triggerBlobDownload(blob, filename) {
    const url = URL.createObjectURL(blob);
    try {
      const a = dom.createElement("a");
      a.href = url;
      a.download = filename;
      dom.body.appendChild(a);
      a.click();
      a.remove();
    } finally {
      URL.revokeObjectURL(url);
    }
  }

  async function copyTextSafe(text, label) {
    try {
      if (!navigator.clipboard?.writeText) throw new Error("Clipboard API unavailable");
      await navigator.clipboard.writeText(text);
      if (exportDialogStatus) exportDialogStatus.textContent = `Copied ${label} to clipboard.`;
      setStatus(`Copied ${label} to clipboard.`, "ok");
    } catch {
      if (exportDialogStatus) exportDialogStatus.textContent = "Clipboard blocked — use Download instead.";
      setStatus("Clipboard copy blocked by browser policy — use the Download buttons.", "err");
    }
  }

  // ── Active Channel & Context Helpers ───────────────────────────────────────

  function getActiveChannelMeta() {
    return state.dataset.channels[state.channelIdx] || state.dataset.channels[0];
  }

  function getActiveContext() {
    return state.editedContextByChannel[state.channelIdx] || new Float64Array(0);
  }

  function getActiveHoldout() {
    return state.split?.holdoutByChannel?.[state.channelIdx] || new Float64Array(0);
  }

  function countMissingInContext(arr) {
    let missing = 0;
    for (let i = 0; i < arr.length; i++) {
      if (!Number.isFinite(arr[i])) missing++;
    }
    return missing;
  }

  function clearResults() {
    state.results = {
      timestral: null,
      patchtst: null,
      patchtsmixer: null,
      consensus: null,
      naive: null,
    };
    state.leaderboard = [];
    state.anomalies = null;
    state.walkForwardMode = "single-origin";
    state.focusedAnomalyStep = null;
  }

  function loadDataset(dataset, { keepChannel = false } = {}) {
    state.epoch += 1;
    state.dataset = dataset;
    state.channelIdx = keepChannel ? Math.min(state.channelIdx, dataset.channels.length - 1) : 0;
    state.split = buildDatasetSplit(dataset.channels, { horizon: state.horizon });
    state.editedContextByChannel = state.split.contextByChannel.map((arr) => Float64Array.from(arr));
    state.undoStack = [];
    state.editCount = 0;
    state.cursorGlobalIdx = null;
    clearResults();

    populatePresetButtons();
    populateChannelSelect();
    renderAll();

    if (allThreeReady()) {
      void runAllForecasters();
    } else {
      const ch = getActiveChannelMeta();
      setStatus(
        `Loaded "${dataset.title}" (${ch.label}, ${state.split.contextByChannel[0].length} lookback -> ${state.horizon} horizon). Drag points or click Download & Forecast All 3 (~${COMBINED_PACK_SIZE_MB.toFixed(1)} MB CPU WASM).`,
      );
    }
  }

  function populatePresetButtons() {
    if (!presetGroup) return;
    presetGroup.replaceChildren();
    for (const preset of FORECAST_PRESETS) {
      const btn = dom.createElement("button");
      btn.type = "button";
      btn.className = "fl-preset-btn";
      btn.dataset.preset = preset.id;
      btn.setAttribute("aria-pressed", state.dataset.id === preset.id ? "true" : "false");

      const title = dom.createElement("strong");
      title.textContent = preset.title;
      const sub = dom.createElement("span");
      sub.textContent = preset.subtitle;
      btn.append(title, sub);

      btn.addEventListener("click", () => {
        loadDataset(getPresetById(preset.id));
      });
      presetGroup.append(btn);
    }
  }

  function populateChannelSelect() {
    if (!channelSelect) return;
    channelSelect.replaceChildren();
    state.dataset.channels.forEach((ch, idx) => {
      const opt = dom.createElement("option");
      opt.value = String(idx);
      opt.textContent = ch.unit ? `${ch.label} (${ch.unit})` : ch.label;
      if (idx === state.channelIdx) opt.selected = true;
      channelSelect.append(opt);
    });
  }

  function allThreeReady() {
    return state.ready.timestral && state.ready.patchtst && state.ready.patchtsmixer;
  }

  function readyCount() {
    return (
      (state.ready.timestral ? 1 : 0) +
      (state.ready.patchtst ? 1 : 0) +
      (state.ready.patchtsmixer ? 1 : 0)
    );
  }

  // ── Direct Manipulation Editing & Undo Stack ───────────────────────────────

  function pushUndoSnapshot() {
    const snap = state.editedContextByChannel.map((arr) => Float64Array.from(arr));
    state.undoStack.push(snap);
    if (state.undoStack.length > 25) state.undoStack.shift();
  }

  function commitContextMutation(nextSeries, description) {
    state.editedContextByChannel[state.channelIdx] = nextSeries;
    state.editCount += 1;
    state.walkForwardMode = "single-origin";
    renderEditBadge();
    syncControls();
    requestChartPaint();
    updateCursorTelemetry();
    if (description) setStatus(description);
  }

  function undoLastEdit() {
    if (state.undoStack.length === 0) return;
    state.editedContextByChannel = state.undoStack.pop();
    state.editCount = Math.max(0, state.editCount - 1);
    renderEditBadge();
    syncControls();
    requestChartPaint();
    updateCursorTelemetry();
    if (allThreeReady()) void runAllForecasters();
    else setStatus("Reverted last chart edit.", "ok");
  }

  function resetAllEdits() {
    if (!state.split) return;
    state.editedContextByChannel = state.split.contextByChannel.map((arr) => Float64Array.from(arr));
    state.undoStack = [];
    state.editCount = 0;
    renderEditBadge();
    syncControls();
    requestChartPaint();
    updateCursorTelemetry();
    if (allThreeReady()) void runAllForecasters();
    else setStatus("Reset all perturbations back to original preset series.", "ok");
  }

  // ── Interactive HiDPI Canvas Rendering (Theme-Aware Semantic Tokens) ───────

  function readThemePalette() {
    const styles = getComputedStyle(dom.documentElement);
    const get = (name, fallback) => styles.getPropertyValue(name).trim() || fallback;
    return {
      bg: get("--background", "rgb(249 248 244)"),
      bgRaised: get("--bg-raised", "rgb(255 255 255)"),
      bgSecondary: get("--bg-secondary", "rgb(242 239 232)"),
      ink: get("--color", "rgb(25 24 22)"),
      muted: get("--muted", "rgb(87 83 78)"),
      border: get("--border", "rgb(226 221 211)"),
      borderStrong: get("--border-strong", "rgb(133 126 116)"),
      accent: get("--accent", "rgb(63 53 232)"),
      good: get("--good", "rgb(21 108 50)"),
      bad: get("--bad", "rgb(180 35 24)"),
      warn: get("--warn", "rgb(138 90 0)"),
      fontMono: get("--font-mono", "ui-monospace, Menlo, monospace"),
    };
  }

  function requestChartPaint() {
    if (supportsHtmlInCanvas && typeof canvas?.requestPaint === "function") {
      canvas.requestPaint();
    } else {
      paintChart();
    }
  }

  function paintChart() {
    if (!canvas || !ctx2d || !state.split) return;
    const rect = canvas.getBoundingClientRect();
    const cssW = Math.max(260, Math.round(rect.width || 640));
    const cssH = Math.max(220, Math.round(rect.height || 310));
    const dpr = Math.min(2, globalThis.devicePixelRatio || 1);
    const targetW = Math.round(cssW * dpr);
    const targetH = Math.round(cssH * dpr);
    if (canvas.width !== targetW || canvas.height !== targetH) {
      canvas.width = targetW;
      canvas.height = targetH;
    }

    const pal = readThemePalette();
    const c = ctx2d;
    c.save();
    c.scale(dpr, dpr);

    const padL = cssW < 420 ? 46 : 58;
    const padR = 16;
    const padT = 22;
    const padB = 34;
    const plotW = Math.max(40, cssW - padL - padR);
    const plotH = Math.max(40, cssH - padT - padB);

    const fullCtx = getActiveContext();
    const ctxLen = fullCtx.length;
    const visCtx = Math.min(ctxLen, Math.max(32, state.visibleContext));
    const ctxOffset = ctxLen - visCtx;
    const ctxSlice = fullCtx.subarray(ctxOffset, ctxLen);
    const origSlice = state.split.contextByChannel[state.channelIdx].subarray(ctxOffset, ctxLen);
    const holdout = getActiveHoldout();
    const H = state.horizon;
    const totalSteps = visCtx + H;

    let lo = Infinity;
    let hi = -Infinity;
    const scan = (arr, limit = Infinity) => {
      if (!arr) return;
      for (let i = 0; i < Math.min(arr.length, limit); i++) {
        const v = arr[i];
        if (Number.isFinite(v)) {
          if (v < lo) lo = v;
          if (v > hi) hi = v;
        }
      }
    };
    scan(ctxSlice);
    scan(origSlice);
    if (state.layers.truth) scan(holdout, H);
    if (state.layers.fan && state.results.timestral) {
      scan(state.results.timestral.p05, H);
      scan(state.results.timestral.p95, H);
    }
    if (state.layers.patchtst) scan(state.results.patchtst, H);
    if (state.layers.patchtsmixer) scan(state.results.patchtsmixer, H);
    if (!Number.isFinite(lo) || !Number.isFinite(hi)) {
      lo = 0;
      hi = 100;
    }
    const span = Math.max(hi - lo, 1e-3);
    lo -= span * 0.1;
    hi += span * 0.1;

    const xAt = (idx) => padL + (idx / Math.max(1, totalSteps - 1)) * plotW;
    const yAt = (val) => padT + (1 - (val - lo) / (hi - lo)) * plotH;
    const valAtY = (y) => hi - ((y - padT) / plotH) * (hi - lo);
    const idxAtX = (x) => Math.round(((x - padL) / plotW) * (totalSteps - 1));

    chartLayout = {
      cssW,
      cssH,
      padL,
      padR,
      padT,
      padB,
      plotW,
      plotH,
      visCtx,
      ctxOffset,
      horizon: H,
      totalSteps,
      lo,
      hi,
      xAt,
      yAt,
      valAtY,
      idxAtX,
    };

    // Background & plot surface
    c.fillStyle = pal.bgRaised;
    c.fillRect(0, 0, cssW, cssH);

    // Subtle shaded forecast zone (t >= visCtx)
    const splitX = xAt(visCtx - 1);
    c.save();
    c.globalAlpha = 0.06;
    c.fillStyle = pal.accent;
    c.fillRect(splitX, padT, padL + plotW - splitX, plotH);
    c.restore();

    // Missing-value NaN dropout vertical ribbons inside lookback window
    c.save();
    c.globalAlpha = 0.16;
    c.fillStyle = pal.bad;
    const stepPx = Math.max(2, plotW / Math.max(1, totalSteps - 1));
    for (let i = 0; i < visCtx; i++) {
      if (!Number.isFinite(ctxSlice[i])) {
        c.fillRect(xAt(i) - stepPx * 0.5, padT, stepPx, plotH);
      }
    }
    c.restore();

    // Horizontal grid lines + Y ticks
    c.strokeStyle = pal.border;
    c.lineWidth = 1;
    c.fillStyle = pal.muted;
    c.font = `11px ${pal.fontMono}`;
    c.textAlign = "right";
    c.textBaseline = "middle";
    for (let g = 0; g <= 4; g++) {
      const frac = g / 4;
      const y = padT + frac * plotH;
      const v = hi - frac * (hi - lo);
      c.beginPath();
      c.moveTo(padL, y);
      c.lineTo(padL + plotW, y);
      c.stroke();
      c.fillText(Math.abs(v) >= 100 ? v.toFixed(0) : v.toFixed(1), padL - 7, y);
    }

    // Forecast origin divider
    c.strokeStyle = pal.borderStrong;
    c.lineWidth = 1.5;
    c.beginPath();
    c.moveTo(splitX, padT);
    c.lineTo(splitX, padT + plotH);
    c.stroke();

    // Labels for Lookback vs Forecast zones (compact on narrow mobile to guarantee 0px label overlap)
    c.fillStyle = pal.muted;
    c.font = `${cssW < 420 ? 9.5 : 10}px ${pal.fontMono}`;
    c.textAlign = "left";
    c.textBaseline = "top";
    const lookbackLabel = cssW < 420 ? `LOOKBACK (-${visCtx}..0)` : `EDITABLE LOOKBACK (-${visCtx}..0)`;
    const forecastLabel = cssW < 420 ? `FORECAST (+${H})` : `FORECAST (+1..+${H})`;
    c.fillText(lookbackLabel, padL + 4, 5);
    c.textAlign = "right";
    c.fillText(forecastLabel, padL + plotW - 4, 5);

    // X-axis tick labels with minimum horizontal spacing guard (zero collision at 360px/390px)
    c.textBaseline = "top";
    c.textAlign = "center";
    const xTicks = [
      { idx: 0, label: `-${visCtx}` },
      { idx: Math.round(visCtx * 0.5), label: `-${Math.round(visCtx * 0.5)}` },
      { idx: visCtx - 1, label: cssW < 420 ? "0" : "Origin (0)" },
      ...(cssW >= 420 ? [{ idx: Math.min(totalSteps - 1, visCtx + 31), label: "+32" }] : []),
    ];
    if (H >= 96) xTicks.push({ idx: totalSteps - 1, label: `+${H}` });
    let lastTickX = -Infinity;
    for (const tk of xTicks) {
      const tx = Math.max(padL + 16, Math.min(padL + plotW - 16, xAt(tk.idx)));
      if (tx - lastTickX < 44) continue;
      lastTickX = tx;
      c.fillText(tk.label, tx, padT + plotH + 8);
    }

    // Timestral 95% and 80% quantile fan bands
    if (state.layers.fan && state.results.timestral) {
      const tm = state.results.timestral;
      const drawBand = (lowArr, highArr, alpha) => {
        const n = Math.min(lowArr.length, highArr.length, H);
        if (n < 2) return;
        c.save();
        c.globalAlpha = alpha;
        c.fillStyle = pal.warn;
        c.beginPath();
        for (let i = 0; i < n; i++) {
          const x = xAt(visCtx + i);
          const y = yAt(highArr[i]);
          if (i === 0) c.moveTo(x, y);
          else c.lineTo(x, y);
        }
        for (let i = n - 1; i >= 0; i--) {
          c.lineTo(xAt(visCtx + i), yAt(lowArr[i]));
        }
        c.closePath();
        c.fill();
        c.restore();
      };
      drawBand(tm.p05, tm.p95, 0.18);
      drawBand(tm.p10, tm.p90, 0.30);
    }

    const drawSeries = (arr, startIdx, limit, color, width = 2, alpha = 1) => {
      if (!arr) return;
      const n = Math.min(arr.length, limit);
      c.save();
      c.strokeStyle = color;
      c.lineWidth = width;
      c.globalAlpha = alpha;
      c.lineJoin = "round";
      c.lineCap = "round";
      c.beginPath();
      let drawing = false;
      for (let i = 0; i < n; i++) {
        const v = arr[i];
        if (Number.isFinite(v)) {
          const x = xAt(startIdx + i);
          const y = yAt(v);
          if (!drawing) {
            c.moveTo(x, y);
            drawing = true;
          } else {
            c.lineTo(x, y);
          }
        } else {
          drawing = false;
        }
      }
      c.stroke();
      c.restore();
    };

    // Faint ghost of original series when user has perturbed points
    if (state.editCount > 0) {
      drawSeries(origSlice, 0, visCtx, pal.muted, 1.3, 0.48);
    }

    // Observed context series
    drawSeries(ctxSlice, 0, visCtx, pal.ink, 2.2, 1);

    // Holdout ground truth
    if (state.layers.truth && holdout.length > 0) {
      drawSeries(holdout, visCtx, H, pal.good, 2.0, 0.92);
    }

    // 3 Neural Forecaster Curves
    if (state.layers.patchtst && state.results.patchtst) {
      drawSeries(state.results.patchtst, visCtx, H, pal.accent, 2.3, 1);
    }
    if (state.layers.patchtsmixer && state.results.patchtsmixer) {
      drawSeries(state.results.patchtsmixer, visCtx, H, pal.bad, 2.0, 0.94);
    }
    if (state.layers.fan && state.results.timestral) {
      drawSeries(state.results.timestral.p50, visCtx, H, pal.warn, 2.3, 1);
    }

    // Anomaly breach markers on holdout
    if (state.layers.truth && state.anomalies?.flags?.length) {
      for (const flag of state.anomalies.flags.slice(0, 20)) {
        if (flag.step > H) continue;
        const cx = xAt(visCtx + flag.step - 1);
        const cy = yAt(flag.actual);
        const isFocused = state.focusedAnomalyStep === flag.step;
        c.save();
        c.strokeStyle = flag.severity === "critical" ? pal.bad : pal.warn;
        c.lineWidth = isFocused ? 3 : 2;
        c.beginPath();
        c.arc(cx, cy, isFocused ? 7 : 4.5, 0, Math.PI * 2);
        c.stroke();
        c.restore();
      }
    }

    // Crosshair & active edit point highlight
    if (state.cursorGlobalIdx != null && state.cursorGlobalIdx >= 0 && state.cursorGlobalIdx < totalSteps) {
      const gx = xAt(state.cursorGlobalIdx);
      c.save();
      c.strokeStyle = pal.accent;
      c.globalAlpha = 0.5;
      c.lineWidth = 1.2;
      c.beginPath();
      c.moveTo(gx, padT);
      c.lineTo(gx, padT + plotH);
      c.stroke();
      c.restore();

      if (state.cursorGlobalIdx < visCtx) {
        const val = ctxSlice[state.cursorGlobalIdx];
        if (Number.isFinite(val)) {
          c.save();
          c.fillStyle = pal.accent;
          c.strokeStyle = pal.bgRaised;
          c.lineWidth = 2;
          c.beginPath();
          c.arc(gx, yAt(val), 5.5, 0, Math.PI * 2);
          c.fill();
          c.stroke();
          c.restore();
        }
      }
    }

    c.restore();
  }

  function updateA11ySubtree() {
    if (!canvasA11ySubtree || !state.split) return;
    const ch = getActiveChannelMeta();
    const ctx = getActiveContext();
    const missing = countMissingInContext(ctx);
    const top = state.leaderboard[0];
    const parts = [
      `${state.dataset.title} (${ch.label}, ${ch.unit || "units"}).`,
      `${ctx.length} lookback steps, ${state.horizon} forecast horizon, ${state.editCount} edits, ${missing} missing dropout steps.`,
    ];
    if (top) {
      parts.push(
        `Top forecaster: ${top.name} with MAE ${top.mae.toFixed(2)}, RMSE ${top.rmse.toFixed(2)}, sMAPE ${top.smape.toFixed(1)}%.`,
      );
    }
    if (state.anomalies) {
      parts.push(
        `${state.anomalies.critCount} critical and ${state.anomalies.warnCount} warning residual anomalies detected.`,
      );
    }
    canvasA11ySubtree.textContent = parts.join(" ");
  }

  function updateCursorTelemetry() {
    if (!cursorTelemetry || !chartLayout || !state.split) return;
    const ch = getActiveChannelMeta();
    const u = ch.unit ? ` ${ch.unit}` : "";
    const gx = state.cursorGlobalIdx;
    if (gx == null) {
      cursorTelemetry.textContent =
        "Hover or drag in the lookback zone to sculpt points, inject shocks, shift trends, or paint NaN dropouts. Keyboard: ←/→ step, ↑/↓ adjust, Del NaN, Enter forecast.";
      return;
    }

    if (gx < chartLayout.visCtx) {
      const ctxIdx = chartLayout.ctxOffset + gx;
      const val = getActiveContext()[ctxIdx];
      const stepRel = gx - chartLayout.visCtx + 1;
      const valStr = Number.isFinite(val) ? `${val.toFixed(2)}${u}` : "NaN (missing dropout)";
      cursorTelemetry.textContent = `Lookback step ${stepRel} (ctx #${ctxIdx + 1}) · Value: ${valStr} · Tool: ${state.activeTool}`;
      return;
    }

    const h = gx - chartLayout.visCtx;
    const hold = getActiveHoldout();
    const parts = [`Forecast step +${h + 1}`];
    if (h < hold.length && Number.isFinite(hold[h])) parts.push(`Truth ${hold[h].toFixed(2)}${u}`);
    if (state.results.timestral && h < state.results.timestral.p50.length) {
      parts.push(
        `Timestral ${state.results.timestral.p50[h].toFixed(2)} [${state.results.timestral.p10[h].toFixed(1)}..${state.results.timestral.p90[h].toFixed(1)}]`,
      );
    }
    if (state.results.patchtst && h < state.results.patchtst.length) {
      parts.push(`PatchTST ${state.results.patchtst[h].toFixed(2)}`);
    }
    if (state.results.patchtsmixer && h < state.results.patchtsmixer.length) {
      parts.push(`PatchTSMixer ${state.results.patchtsmixer[h].toFixed(2)}`);
    }
    cursorTelemetry.textContent = parts.join(" · ");
  }

  // ── Pointer & Keyboard Direct Manipulation on #forecastCanvas ──────────────

  function getPointerPlotCoords(e) {
    if (!canvas || !chartLayout) return null;
    const rect = canvas.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;
    const gx = Math.max(0, Math.min(chartLayout.totalSteps - 1, chartLayout.idxAtX(x)));
    const val = chartLayout.valAtY(y);
    return { x, y, gx, val };
  }

  function applyDirectPointerTool(pt, { isDragMove = false } = {}) {
    if (!pt || !chartLayout || pt.gx >= chartLayout.visCtx) return false;
    const ctxIdx = chartLayout.ctxOffset + pt.gx;
    const cur = getActiveContext();
    const nonneg = Boolean(state.dataset.nonnegative);

    if (state.activeTool === "drag") {
      const next = applyPointEdit(cur, ctxIdx, pt.val, { radius: 2, nonnegative: nonneg });
      state.editedContextByChannel[state.channelIdx] = next;
      if (!isDragMove || lastDragIdx !== ctxIdx) {
        lastDragIdx = ctxIdx;
        dragChanged = true;
      }
      requestChartPaint();
      updateCursorTelemetry();
      return true;
    }

    if (state.activeTool === "dropout") {
      const next = applyDropoutMask(cur, ctxIdx, { length: isDragMove ? 4 : 14 });
      state.editedContextByChannel[state.channelIdx] = next;
      dragChanged = true;
      requestChartPaint();
      updateCursorTelemetry();
      return true;
    }

    if (!isDragMove && state.activeTool === "shock") {
      const curVal = Number.isFinite(cur[ctxIdx]) ? cur[ctxIdx] : computeSeriesStats(cur).mean;
      const dir = pt.val >= curVal ? 1 : -1;
      const next = applyShockPulse(cur, ctxIdx, {
        sigma: state.strengthSigma,
        width: 14,
        direction: dir,
        nonnegative: nonneg,
      });
      commitContextMutation(
        next,
        `Injected ${dir > 0 ? "+" : "-"}${state.strengthSigma.toFixed(1)}σ shock at step ${pt.gx - chartLayout.visCtx + 1}.`,
      );
      if (allThreeReady()) void runAllForecasters();
      return true;
    }

    if (!isDragMove && state.activeTool === "trend") {
      const curVal = Number.isFinite(cur[ctxIdx]) ? cur[ctxIdx] : computeSeriesStats(cur).mean;
      const dir = pt.val >= curVal ? 1 : -1;
      const next = applyTrendShift(cur, ctxIdx, {
        sigma: Math.max(0.6, state.strengthSigma * 0.65),
        rampSteps: 14,
        direction: dir,
        nonnegative: nonneg,
      });
      commitContextMutation(
        next,
        `Applied ${dir > 0 ? "upward" : "downward"} regime trend shift from step ${pt.gx - chartLayout.visCtx + 1} to origin.`,
      );
      if (allThreeReady()) void runAllForecasters();
      return true;
    }

    return false;
  }

  canvas?.addEventListener("pointerdown", (e) => {
    if (e.button !== 0 && e.pointerType === "mouse") return;
    const pt = getPointerPlotCoords(e);
    if (!pt) return;
    state.cursorGlobalIdx = pt.gx;
    if (pt.gx >= chartLayout.visCtx) {
      requestChartPaint();
      updateCursorTelemetry();
      return;
    }
    pushUndoSnapshot();
    dragChanged = false;
    lastDragIdx = null;
    if (state.activeTool === "drag" || state.activeTool === "dropout") {
      pointerDragging = true;
      try {
        canvas.setPointerCapture?.(e.pointerId);
      } catch {
        // Synthetic test events may lack active pointerId.
      }
    }
    applyDirectPointerTool(pt, { isDragMove: false });
  });

  canvas?.addEventListener("pointermove", (e) => {
    const pt = getPointerPlotCoords(e);
    if (!pt) return;
    state.cursorGlobalIdx = pt.gx;
    if (pointerDragging) {
      applyDirectPointerTool(pt, { isDragMove: true });
    } else {
      requestChartPaint();
      updateCursorTelemetry();
    }
  });

  function finishPointerDrag() {
    if (!pointerDragging) return;
    pointerDragging = false;
    if (dragChanged) {
      state.editCount += 1;
      state.walkForwardMode = "single-origin";
      renderEditBadge();
      syncControls();
      const missing = countMissingInContext(getActiveContext());
      const msg = state.activeTool === "dropout"
        ? `Carved missing-value NaN dropout (${missing} NaN steps; native Timestral mask + disclosed Granite imputation).`
        : `Edited lookback trajectory (${state.editCount} perturbation${state.editCount === 1 ? "" : "s"}).`;
      setStatus(msg);
      if (allThreeReady()) void runAllForecasters();
    }
    dragChanged = false;
    lastDragIdx = null;
  }

  canvas?.addEventListener("pointerup", finishPointerDrag);
  canvas?.addEventListener("pointercancel", finishPointerDrag);

  canvas?.addEventListener("keydown", (e) => {
    if (!chartLayout || !state.split) return;
    const stepJump = e.shiftKey ? 16 : 1;
    if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
      e.preventDefault();
      const cur = state.cursorGlobalIdx ?? chartLayout.visCtx - 1;
      const next = Math.max(0, Math.min(chartLayout.totalSteps - 1, cur + (e.key === "ArrowRight" ? stepJump : -stepJump)));
      state.cursorGlobalIdx = next;
      requestChartPaint();
      updateCursorTelemetry();
      return;
    }

    if (e.key === "ArrowUp" || e.key === "ArrowDown") {
      e.preventDefault();
      const gx = state.cursorGlobalIdx ?? chartLayout.visCtx - 1;
      if (gx >= chartLayout.visCtx) return;
      const ctxIdx = chartLayout.ctxOffset + gx;
      const curSeries = getActiveContext();
      const stats = computeSeriesStats(curSeries);
      const delta = (e.key === "ArrowUp" ? 1 : -1) * (e.shiftKey ? 1.0 : 0.3) * stats.std;
      const base = Number.isFinite(curSeries[ctxIdx]) ? curSeries[ctxIdx] : stats.mean;
      pushUndoSnapshot();
      const next = applyPointEdit(curSeries, ctxIdx, base + delta, {
        radius: 1,
        nonnegative: Boolean(state.dataset.nonnegative),
      });
      commitContextMutation(next, `Adjusted lookback point #${ctxIdx + 1} via keyboard.`);
      if (allThreeReady()) void runAllForecasters();
      return;
    }

    if (e.key === "Delete" || e.key === "Backspace") {
      e.preventDefault();
      const gx = state.cursorGlobalIdx ?? chartLayout.visCtx - 1;
      if (gx >= chartLayout.visCtx) return;
      const ctxIdx = chartLayout.ctxOffset + gx;
      const curSeries = getActiveContext();
      pushUndoSnapshot();
      if (Number.isFinite(curSeries[ctxIdx])) {
        const next = applyDropoutMask(curSeries, ctxIdx, { length: 8 });
        commitContextMutation(next, `Marked 8-step NaN dropout at lookback #${ctxIdx + 1}.`);
      } else {
        const imp = imputeLinear(curSeries).values;
        const next = Float64Array.from(curSeries);
        next[ctxIdx] = imp[ctxIdx];
        commitContextMutation(next, `Restored lookback point #${ctxIdx + 1} via linear interpolation.`);
      }
      if (allThreeReady()) void runAllForecasters();
      return;
    }

    if (e.key === "s" || e.key === "S") {
      e.preventDefault();
      const gx = Math.min(chartLayout.visCtx - 1, state.cursorGlobalIdx ?? chartLayout.visCtx - 12);
      pushUndoSnapshot();
      const next = applyShockPulse(getActiveContext(), chartLayout.ctxOffset + gx, {
        sigma: state.strengthSigma,
        width: 14,
        direction: 1,
        nonnegative: Boolean(state.dataset.nonnegative),
      });
      commitContextMutation(next, `Injected +${state.strengthSigma.toFixed(1)}σ shock via keyboard.`);
      if (allThreeReady()) void runAllForecasters();
      return;
    }

    if (e.key === "t" || e.key === "T") {
      e.preventDefault();
      const gx = Math.min(chartLayout.visCtx - 1, state.cursorGlobalIdx ?? chartLayout.visCtx - 24);
      pushUndoSnapshot();
      const next = applyTrendShift(getActiveContext(), chartLayout.ctxOffset + gx, {
        sigma: Math.max(0.6, state.strengthSigma * 0.65),
        rampSteps: 14,
        direction: 1,
        nonnegative: Boolean(state.dataset.nonnegative),
      });
      commitContextMutation(next, "Applied upward trend shift via keyboard.");
      if (allThreeReady()) void runAllForecasters();
      return;
    }

    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      void runAllForecasters();
    }
  });

  // ── Rendering: Badges, Leaderboard, Anomaly Flags, Diagnostics ─────────────

  function renderEditBadge() {
    if (!editBadge) return;
    const missing = countMissingInContext(getActiveContext());
    editBadge.textContent = `${state.editCount} edit${state.editCount === 1 ? "" : "s"} · ${missing} NaN`;
    editBadge.dataset.modified = state.editCount > 0 || missing > 0 ? "true" : "false";
  }

  function renderLeaderboard() {
    if (!leaderboardBody) return;
    const ch = getActiveChannelMeta();
    const u = ch.unit ? ` ${ch.unit}` : "";

    if (leaderboardMeta) {
      leaderboardMeta.textContent = state.walkForwardMode === "walk-forward"
        ? `Walk-Forward (${state.split?.walkForwardOrigins?.length || 1} origins · 512 -> ${state.horizon})`
        : `Holdout Split (512 -> ${state.horizon})`;
    }

    const top = state.leaderboard[0] || null;
    if (metricWinner) metricWinner.textContent = top ? top.name : "—";
    if (metricBestMae) metricBestMae.textContent = top ? `${top.mae.toFixed(2)}${u}` : "—";
    const tmRow = state.leaderboard.find((r) => r.id === "timestral");
    if (metricCoverage) {
      metricCoverage.textContent = tmRow?.coverage80 != null
        ? `${(tmRow.coverage80 * 100).toFixed(0)}%`
        : "—";
    }
    const totalMs =
      (state.diagnostics.timestralMs || 0) +
      (state.diagnostics.patchtstMs || 0) +
      (state.diagnostics.patchtsmixerMs || 0);
    if (metricTotalMs) metricTotalMs.textContent = totalMs > 0 ? `${totalMs.toFixed(1)} ms` : "—";

    leaderboardBody.replaceChildren();
    if (state.leaderboard.length === 0) {
      const tr = dom.createElement("tr");
      const td = dom.createElement("td");
      td.colSpan = 5;
      td.className = "muted";
      td.textContent =
        "Awaiting live 3-model inference. Click Download & Forecast All 3 to rank MAE, RMSE, and sMAPE.";
      tr.append(td);
      leaderboardBody.append(tr);
      return;
    }

    for (const row of state.leaderboard) {
      const tr = dom.createElement("tr");
      if (row.rank === 1) tr.dataset.winner = "true";

      const tdModel = dom.createElement("td");
      const cell = dom.createElement("div");
      cell.className = "fl-model-cell";
      const strong = dom.createElement("strong");
      strong.textContent = `#${row.rank} ${row.name}`;
      const sub = dom.createElement("span");
      sub.textContent = row.architecture;
      cell.append(strong, sub);
      tdModel.append(cell);

      const tdMae = dom.createElement("td");
      tdMae.className = "mono";
      tdMae.textContent = `${row.mae.toFixed(2)}`;

      const tdRmse = dom.createElement("td");
      tdRmse.className = "mono";
      tdRmse.textContent = `${row.rmse.toFixed(2)}`;

      const tdSmape = dom.createElement("td");
      tdSmape.className = "mono";
      tdSmape.textContent = `${row.smape.toFixed(1)}%`;

      const tdMs = dom.createElement("td");
      tdMs.className = "mono";
      tdMs.textContent = row.inferMs != null ? `${row.inferMs.toFixed(1)} ms` : "baseline";

      tr.append(tdModel, tdMae, tdRmse, tdSmape, tdMs);
      leaderboardBody.append(tr);
    }
  }

  function renderAnomalies() {
    if (!anomalyList) return;
    anomalyList.replaceChildren();
    const ch = getActiveChannelMeta();
    const u = ch.unit ? ` ${ch.unit}` : "";

    if (!state.anomalies) {
      if (anomalyMeta) anomalyMeta.textContent = "Awaiting 3-model run";
      const li = dom.createElement("li");
      li.className = "fl-anomaly-empty";
      li.textContent =
        "Run all 3 neural forecasters to flag holdout steps that breach Timestral's 80%/95% fan bands or exceed 2σ consensus residuals.";
      anomalyList.append(li);
      return;
    }

    const { critCount, warnCount, flags } = state.anomalies;
    if (anomalyMeta) {
      anomalyMeta.textContent = flags.length
        ? `${critCount} critical · ${warnCount} warning`
        : "0 breaches · well-calibrated";
    }

    if (flags.length === 0) {
      const li = dom.createElement("li");
      li.className = "fl-anomaly-empty";
      li.textContent = "All holdout steps stayed within Timestral quantile bands and 2σ consensus residuals.";
      anomalyList.append(li);
      return;
    }

    for (const flag of flags.slice(0, 12)) {
      const li = dom.createElement("li");
      const btn = dom.createElement("button");
      btn.type = "button";
      btn.className = "fl-anomaly-btn";
      btn.dataset.severity = flag.severity;

      const left = dom.createElement("span");
      const badge = dom.createElement("span");
      badge.className = "fl-sev-tag";
      badge.dataset.severity = flag.severity;
      badge.textContent = flag.severity === "critical" ? "▲ Critical" : "◆ Warning";

      const title = dom.createElement("span");
      title.textContent = ` Step +${flag.step} (${flag.direction === "high" ? "spike" : "dip"}: ${flag.actual.toFixed(1)} vs ${flag.predicted.toFixed(1)}${u})`;
      left.append(badge, title);

      const meta = dom.createElement("span");
      meta.className = "fl-anomaly-meta";
      meta.textContent = flag.reason;

      btn.append(left, meta);
      btn.addEventListener("click", () => {
        state.focusedAnomalyStep = flag.step;
        if (chartLayout) {
          state.cursorGlobalIdx = Math.min(
            chartLayout.totalSteps - 1,
            chartLayout.visCtx + flag.step - 1,
          );
        }
        requestChartPaint();
        updateCursorTelemetry();
      });
      li.append(btn);
      anomalyList.append(li);
    }
  }

  function renderDiagnostics() {
    const d = state.diagnostics;
    if (diagTimestral) {
      diagTimestral.textContent = d.timestralMs != null
        ? `${d.timestralMs.toFixed(1)} ms · ${d.timestralNan} NaN`
        : state.ready.timestral
        ? "Ready · CPU WASM"
        : "Not loaded";
    }
    if (diagPatchTst) {
      diagPatchTst.textContent = d.patchtstMs != null
        ? `${d.patchtstMs.toFixed(1)} ms · ${d.patchtstNan} NaN`
        : state.ready.patchtst
        ? "Ready · CPU WASM"
        : "Not loaded";
    }
    if (diagPatchMixer) {
      diagPatchMixer.textContent = d.patchtsmixerMs != null
        ? `${d.patchtsmixerMs.toFixed(1)} ms · ${d.patchtsmixerNan} NaN`
        : state.ready.patchtsmixer
        ? "Ready · CPU WASM"
        : "Not loaded";
    }
    if (diagIntegrity) {
      const totalNan = d.timestralNan + d.patchtstNan + d.patchtsmixerNan;
      diagIntegrity.textContent = `${totalNan} NaN · ${d.imputedCount} imputed · CPU WASM`;
    }
  }

  function syncControls() {
    const allReady = allThreeReady();
    if (runAllBtn) {
      runAllBtn.disabled = state.busy;
      runAllBtn.textContent = state.busy
        ? "Forecasting 3 Models…"
        : allReady
        ? "Run All 3 Forecasters"
        : `Download & Forecast All 3 (~${COMBINED_PACK_SIZE_MB.toFixed(1)} MB)`;
    }
    if (walkForwardBtn) {
      walkForwardBtn.disabled = state.busy || !allReady;
    }
    if (undoEditBtn) undoEditBtn.disabled = state.undoStack.length === 0;
    if (resetEditsBtn) resetEditsBtn.disabled = state.editCount === 0;

    for (const btn of toolGroup?.querySelectorAll("[data-tool]") || []) {
      btn.setAttribute("aria-pressed", btn.dataset.tool === state.activeTool ? "true" : "false");
    }
    layerFanBtn?.setAttribute("aria-pressed", state.layers.fan ? "true" : "false");
    layerPatchTstBtn?.setAttribute("aria-pressed", state.layers.patchtst ? "true" : "false");
    layerPatchMixerBtn?.setAttribute("aria-pressed", state.layers.patchtsmixer ? "true" : "false");
    layerTruthBtn?.setAttribute("aria-pressed", state.layers.truth ? "true" : "false");
  }

  function renderAll() {
    renderEditBadge();
    renderLeaderboard();
    renderAnomalies();
    renderDiagnostics();
    syncControls();
    requestChartPaint();
    updateCursorTelemetry();
    updateA11ySubtree();
  }

  // ── Off-Main-Thread 3-Model Inference & Walk-Forward Backtester ────────────

  function waitUntilNotChecking(controller, timeoutMs = 4500) {
    const snap = controller?.getSnapshot?.();
    if (!snap || snap.state !== "checking") return Promise.resolve(snap);
    return new Promise((resolve) => {
      let done = false;
      let unsub = () => {};
      const finish = (nextSnap) => {
        if (done) return;
        done = true;
        clearTimeout(timer);
        unsub();
        resolve(nextSnap);
      };
      const timer = setTimeout(() => finish(controller?.getSnapshot?.()), timeoutMs);
      unsub = controller.subscribe?.((nextSnap) => {
        if (nextSnap && nextSnap.state !== "checking") finish(nextSnap);
      }) || (() => {});
    });
  }

  async function ensureModelLoaded(key, loader) {
    if (state.ready[key]) return true;
    if (!loader) return false;
    await waitUntilNotChecking(loader);
    if (state.ready[key]) return true;
    await loader.triggerPrimaryAction();
    return state.ready[key];
  }

  /**
   * Run Timestral-5M across 32 (single-shot) or 96 (3x32 autoregressive rollout) horizon steps.
   */
  async function runTimestralHorizon(contextArr, { horizon = state.horizon, nonnegative = true } = {}) {
    const numChunks = Math.max(1, Math.ceil(horizon / TIMESTRAL_CHUNK));
    const chunks = [];
    let rolling = Array.from(contextArr);
    let totalInferMs = 0;
    let totalNan = 0;

    for (let k = 0; k < numChunks; k++) {
      const res = await timestralClient.request({
        type: "forecast",
        context: rolling.slice(-CONTEXT_LENGTH),
        opts: {
          horizon: TIMESTRAL_CHUNK,
          symmetric: true,
          clipNonnegative: nonnegative,
        },
      });
      totalInferMs += res.inferMs ?? res.ms ?? 0;
      totalNan += res.nanCount ?? 0;
      const qArr = res.quantiles instanceof Float64Array
        ? res.quantiles
        : new Float64Array(res.quantiles);
      chunks.push(qArr);

      if (k < numChunks - 1) {
        const nextSteps = [];
        for (let s = 0; s < TIMESTRAL_CHUNK; s++) {
          nextSteps.push(qArr[s * 21 + 10]); // feed p50 median forward
        }
        rolling = rolling.concat(nextSteps);
      }
    }

    const stitched = stitchTimestralChunks(chunks, horizon);
    return {
      ...stitched,
      inferMs: Math.round(totalInferMs * 10) / 10,
      nanCount: totalNan + stitched.nanCount,
    };
  }

  async function runAllForecasters() {
    if (!state.split) return;
    if (state.busy) {
      state.pendingRerun = true;
      return;
    }
    state.busy = true;
    state.pendingRerun = false;
    syncControls();
    const myEpoch = state.epoch;

    try {
      if (!allThreeReady()) {
        setProgress(null, 100, true);
        setStatus(
          `Downloading 3 CPU WASM forecasters (~${COMBINED_PACK_SIZE_MB.toFixed(1)} MB total: Timestral-5M + Granite PatchTST + Granite PatchTSMixer)…`,
        );
        const [ok1, ok2, ok3] = await Promise.all([
          ensureModelLoaded("timestral", timestralLoader),
          ensureModelLoaded("patchtst", patchtstLoader),
          ensureModelLoaded("patchtsmixer", patchtsmixerLoader),
        ]);
        if (myEpoch !== state.epoch) return;
        if (!ok1 || !ok2 || !ok3) {
          setStatus("One or more neural forecasters failed to initialize. Check the Local AI Engine panel below.", "err");
          return;
        }
      }

      setProgress(45, 100, true);
      const ch = getActiveChannelMeta();
      setStatus(`Running Timestral-5M, Granite PatchTST & Granite PatchTSMixer on ${ch.label} (512 -> ${state.horizon})…`);
      await yieldToMain();

      const ctx7 = state.editedContextByChannel;
      const packed = packGranitePastValues(ctx7);
      const activeCtx = getActiveContext();
      const nonneg = Boolean(state.dataset.nonnegative);

      // Run all 3 isolated Web Workers concurrently off the main thread!
      const [tmRes, ptRaw, mxRaw] = await Promise.all([
        runTimestralHorizon(activeCtx, { horizon: state.horizon, nonnegative: nonneg }),
        patchtstClient.request(
          { type: "forecast", pastValues: packed.pastValues.slice() },
        ),
        patchtsmixerClient.request(
          { type: "forecast", pastValues: packed.pastValues.slice() },
        ),
      ]);
      if (myEpoch !== state.epoch) return;

      const ptUnpacked = unpackGranitePredictions(ptRaw.predictions, PREDICTION_LENGTH);
      const mxUnpacked = unpackGranitePredictions(mxRaw.predictions, PREDICTION_LENGTH);

      const ptCh = ptUnpacked.byChannel[state.channelIdx].subarray(0, state.horizon);
      const mxCh = mxUnpacked.byChannel[state.channelIdx].subarray(0, state.horizon);
      const consensus = computeConsensusForecast({
        timestralP50: tmRes.p50,
        patchtst: ptCh,
        patchtsmixer: mxCh,
        horizon: state.horizon,
      });
      const naive = computeSeasonalNaive(activeCtx, state.horizon, state.dataset.seasonPeriod || 24);
      const holdout = getActiveHoldout();

      state.results = {
        timestral: tmRes,
        patchtst: ptCh,
        patchtsmixer: mxCh,
        consensus,
        naive,
      };
      state.walkForwardMode = "single-origin";
      state.diagnostics = {
        timestralMs: tmRes.inferMs,
        timestralNan: tmRes.nanCount,
        patchtstMs: ptRaw.inferMs ?? ptRaw.ms ?? 0,
        patchtstNan: (ptRaw.nanCount ?? 0) + ptUnpacked.nanCount,
        patchtsmixerMs: mxRaw.inferMs ?? mxRaw.ms ?? 0,
        patchtsmixerNan: (mxRaw.nanCount ?? 0) + mxUnpacked.nanCount,
        imputedCount: packed.imputedCount,
      };

      const entries = [
        {
          id: "timestral",
          name: "Timestral-5M",
          architecture: state.horizon > 32 ? "21.2 MB · 3×32 rollout" : "21.2 MB · 21 quantiles",
          sizeLabel: "21.2 MB fp32",
          inferMs: state.diagnostics.timestralMs,
          nanCount: state.diagnostics.timestralNan,
          metrics: evaluateForecastMetrics(holdout, tmRes.p50, { naivePred: naive, quantiles: tmRes }),
        },
        {
          id: "patchtst",
          name: "Granite PatchTST",
          architecture: "0.77 MB · Patch-12 ViT",
          sizeLabel: "0.77 MB q8",
          inferMs: state.diagnostics.patchtstMs,
          nanCount: state.diagnostics.patchtstNan,
          metrics: evaluateForecastMetrics(holdout, ptCh, { naivePred: naive }),
        },
        {
          id: "patchtsmixer",
          name: "Granite PatchTSMixer",
          architecture: "0.29 MB · MLP-Mixer",
          sizeLabel: "0.29 MB int8",
          inferMs: state.diagnostics.patchtsmixerMs,
          nanCount: state.diagnostics.patchtsmixerNan,
          metrics: evaluateForecastMetrics(holdout, mxCh, { naivePred: naive }),
        },
        {
          id: "consensus",
          name: "3-Model Consensus",
          architecture: "Equal-weight ensemble",
          sizeLabel: "Ensemble",
          inferMs:
            state.diagnostics.timestralMs +
            state.diagnostics.patchtstMs +
            state.diagnostics.patchtsmixerMs,
          nanCount: 0,
          metrics: evaluateForecastMetrics(holdout, consensus, { naivePred: naive }),
        },
        {
          id: "naive",
          name: "Seasonal Naive",
          architecture: `${state.dataset.seasonPeriod || 24}-step persistence`,
          sizeLabel: "Baseline",
          inferMs: null,
          nanCount: 0,
          metrics: evaluateForecastMetrics(holdout, naive, { naivePred: naive }),
        },
      ];

      state.leaderboard = buildLeaderboard(entries);
      state.anomalies = detectForecastAnomalies({
        actual: holdout,
        consensus,
        timestral: tmRes,
        contextStd: computeSeriesStats(activeCtx).std,
      });

      setProgress(100, 100, true);
      renderAll();

      const totalMs = (
        state.diagnostics.timestralMs +
        state.diagnostics.patchtstMs +
        state.diagnostics.patchtsmixerMs
      ).toFixed(1);
      const winner = state.leaderboard[0];
      const u = ch.unit ? ` ${ch.unit}` : "";
      const anomNote = state.anomalies?.flags?.length
        ? ` · ${state.anomalies.critCount} critical / ${state.anomalies.warnCount} warning anomalies`
        : " · 0 residual anomalies";
      setStatus(
        `3-model forecast complete in ${totalMs} ms (0 NaN). #1 ${winner ? `${winner.name} MAE ${winner.mae.toFixed(2)}${u}` : "ready"}${anomNote}.`,
        "ok",
      );
    } catch (err) {
      if (!isDisposedError(err)) {
        setStatus(`Forecast error: ${String(err?.message || err)}`, "err");
      }
    } finally {
      state.busy = false;
      setProgress(0, 100, false);
      syncControls();
      if (state.pendingRerun && allThreeReady()) {
        state.pendingRerun = false;
        void runAllForecasters();
      }
    }
  }

  /**
   * Run genuine multi-origin walk-forward backtesting across all 3 models (up to 3 historical origins).
   */
  async function runWalkForwardBacktest() {
    if (!state.split || !allThreeReady() || state.busy) return;
    const origins = state.split.walkForwardOrigins || [];
    if (origins.length === 0) return;

    state.busy = true;
    syncControls();
    const myEpoch = state.epoch;

    try {
      setProgress(25, 100, true);
      setStatus(`Running ${origins.length}-origin walk-forward backtest across all 3 CPU WASM forecasters…`);
      await yieldToMain();

      const rawChannels = state.dataset.channels.map((ch) => Array.from(ch.values));
      const nonneg = Boolean(state.dataset.nonnegative);

      // Run PatchTST & PatchTSMixer rollingBacktest + Timestral sequential origins
      const [ptBatch, mxBatch] = await Promise.all([
        patchtstClient.request({
          type: "rollingBacktest",
          channelsRaw: rawChannels,
          windows: origins,
        }),
        patchtsmixerClient.request({
          type: "rollingBacktest",
          channelsRaw: rawChannels,
          windows: origins,
        }),
      ]);
      if (myEpoch !== state.epoch) return;

      const tmAllActual = [];
      const tmAllPred = [];
      const tmAllP05 = [];
      const tmAllP10 = [];
      const tmAllP90 = [];
      const tmAllP95 = [];
      const ptAllPred = [];
      const mxAllPred = [];
      const consAllPred = [];
      const naiveAllPred = [];
      let tmMsTotal = 0;

      for (let i = 0; i < origins.length; i++) {
        const orig = origins[i];
        const start = Math.max(0, orig.splitIndex - CONTEXT_LENGTH);
        const ctxSlice = rawChannels[state.channelIdx].slice(start, orig.splitIndex);
        const truth = rawChannels[state.channelIdx].slice(orig.splitIndex, orig.splitIndex + orig.horizon);

        const tmRes = await runTimestralHorizon(ctxSlice, { horizon: orig.horizon, nonnegative: nonneg });
        if (myEpoch !== state.epoch) return;
        tmMsTotal += tmRes.inferMs;

        const ptItem = ptBatch.results[i];
        const mxItem = mxBatch.results[i];
        const ptCh = unpackGranitePredictions(ptItem.predictions, PREDICTION_LENGTH).byChannel[state.channelIdx];
        const mxCh = unpackGranitePredictions(mxItem.predictions, PREDICTION_LENGTH).byChannel[state.channelIdx];
        const naive = computeSeasonalNaive(ctxSlice, orig.horizon, state.dataset.seasonPeriod || 24);

        for (let h = 0; h < orig.horizon; h++) {
          tmAllActual.push(truth[h]);
          tmAllPred.push(tmRes.p50[h]);
          tmAllP05.push(tmRes.p05[h]);
          tmAllP10.push(tmRes.p10[h]);
          tmAllP90.push(tmRes.p90[h]);
          tmAllP95.push(tmRes.p95[h]);
          ptAllPred.push(ptCh[h]);
          mxAllPred.push(mxCh[h]);
          consAllPred.push((tmRes.p50[h] + ptCh[h] + mxCh[h]) / 3);
          naiveAllPred.push(naive[h]);
        }
        setProgress(35 + Math.round(((i + 1) / origins.length) * 60), 100, true);
      }

      const aggQ = { p05: tmAllP05, p10: tmAllP10, p90: tmAllP90, p95: tmAllP95 };
      const ptTotalMs = ptBatch.totalMs ?? 0;
      const mxTotalMs = mxBatch.totalMs ?? 0;

      state.walkForwardMode = "walk-forward";
      state.leaderboard = buildLeaderboard([
        {
          id: "timestral",
          name: "Timestral-5M",
          architecture: `${origins.length}× walk-forward · 21 quantiles`,
          sizeLabel: "21.2 MB fp32",
          inferMs: Math.round((tmMsTotal / origins.length) * 10) / 10,
          originsCount: origins.length,
          metrics: evaluateForecastMetrics(tmAllActual, tmAllPred, { naivePred: naiveAllPred, quantiles: aggQ }),
        },
        {
          id: "patchtst",
          name: "Granite PatchTST",
          architecture: `${origins.length}× walk-forward · Patch-12`,
          sizeLabel: "0.77 MB q8",
          inferMs: Math.round((ptTotalMs / origins.length) * 10) / 10,
          originsCount: origins.length,
          metrics: evaluateForecastMetrics(tmAllActual, ptAllPred, { naivePred: naiveAllPred }),
        },
        {
          id: "patchtsmixer",
          name: "Granite PatchTSMixer",
          architecture: `${origins.length}× walk-forward · MLP-Mixer`,
          sizeLabel: "0.29 MB int8",
          inferMs: Math.round((mxTotalMs / origins.length) * 10) / 10,
          originsCount: origins.length,
          metrics: evaluateForecastMetrics(tmAllActual, mxAllPred, { naivePred: naiveAllPred }),
        },
        {
          id: "consensus",
          name: "3-Model Consensus",
          architecture: `${origins.length}× equal-weight mean`,
          sizeLabel: "Ensemble",
          inferMs: Math.round(((tmMsTotal + ptTotalMs + mxTotalMs) / origins.length) * 10) / 10,
          originsCount: origins.length,
          metrics: evaluateForecastMetrics(tmAllActual, consAllPred, { naivePred: naiveAllPred }),
        },
        {
          id: "naive",
          name: "Seasonal Naive",
          architecture: `${state.dataset.seasonPeriod || 24}-step persistence`,
          sizeLabel: "Baseline",
          inferMs: null,
          originsCount: origins.length,
          metrics: evaluateForecastMetrics(tmAllActual, naiveAllPred, { naivePred: naiveAllPred }),
        },
      ]);

      renderAll();
      const top = state.leaderboard[0];
      setStatus(
        `Walk-forward backtest across ${origins.length} origins (${tmAllActual.length} steps) complete. Winner: ${top?.name} (MAE ${top?.mae.toFixed(2)}, sMAPE ${top?.smape.toFixed(1)}%).`,
        "ok",
      );
    } catch (err) {
      if (!isDisposedError(err)) {
        setStatus(`Walk-forward backtest failed: ${String(err?.message || err)}`, "err");
      }
    } finally {
      state.busy = false;
      setProgress(0, 100, false);
      syncControls();
    }
  }

  // ── Export Bundle Builders (OWASP CSV, Standalone SVG, JSON Report) ────────

  function createExportBundle() {
    const ch = getActiveChannelMeta();
    const csv = buildForecastCsv({
      datasetTitle: state.dataset.title,
      channelLabel: ch.label,
      unit: ch.unit || state.dataset.unit || "",
      horizon: state.horizon,
      actual: getActiveHoldout(),
      timestral: state.results.timestral,
      patchtst: state.results.patchtst,
      patchtsmixer: state.results.patchtsmixer,
      consensus: state.results.consensus,
      naive: state.results.naive,
      anomalies: state.anomalies,
    });
    const svg = buildStandaloneSvg({
      title: state.dataset.title,
      channelLabel: ch.label,
      unit: ch.unit || state.dataset.unit || "",
      context: getActiveContext(),
      holdout: getActiveHoldout(),
      timestral: state.results.timestral,
      patchtst: state.results.patchtst,
      patchtsmixer: state.results.patchtsmixer,
      anomalies: state.anomalies,
      contextVisible: state.visibleContext,
      horizon: state.horizon,
    });
    const json = buildBenchmarkReportJson({
      presetId: state.dataset.id,
      datasetTitle: state.dataset.title,
      channelLabel: ch.label,
      unit: ch.unit || state.dataset.unit || "",
      horizon: state.horizon,
      editCount: state.editCount,
      missingCount: countMissingInContext(getActiveContext()),
      leaderboard: state.leaderboard,
      anomalies: state.anomalies,
      diagnostics: state.diagnostics,
      walkForwardMode: state.walkForwardMode,
    });
    return { csv, svg, json };
  }

  function refreshExportDialog() {
    const { svg, json } = createExportBundle();
    if (exportSvgPreview) {
      if (lastSvgBlobUrl) URL.revokeObjectURL(lastSvgBlobUrl);
      lastSvgBlobUrl = URL.createObjectURL(new Blob([svg], { type: "image/svg+xml;charset=utf-8" }));
      exportSvgPreview.src = lastSvgBlobUrl;
    }
    if (exportJsonPreview) exportJsonPreview.textContent = json;
    if (exportDialogStatus) {
      exportDialogStatus.textContent = `Ready to export ${state.dataset.id} (512 -> ${state.horizon} steps, OWASP formula-safe CSV).`;
    }
  }

  function downloadCsvFile() {
    const { csv } = createExportBundle();
    triggerBlobDownload(
      new Blob([csv], { type: "text/csv;charset=utf-8" }),
      `forecast-lab-${state.dataset.id}.csv`,
    );
    setStatus(`Downloaded OWASP formula-safe forecast-lab-${state.dataset.id}.csv.`, "ok");
  }

  function downloadSvgFile() {
    const { svg } = createExportBundle();
    triggerBlobDownload(
      new Blob([svg], { type: "image/svg+xml;charset=utf-8" }),
      `forecast-lab-${state.dataset.id}.svg`,
    );
    setStatus(`Downloaded standalone vector chart forecast-lab-${state.dataset.id}.svg.`, "ok");
  }

  function downloadJsonFile() {
    const { json } = createExportBundle();
    triggerBlobDownload(
      new Blob([json + "\n"], { type: "application/json;charset=utf-8" }),
      `forecast-lab-${state.dataset.id}-benchmark.json`,
    );
    setStatus(`Downloaded benchmark report forecast-lab-${state.dataset.id}-benchmark.json.`, "ok");
  }

  // ── Uploaded CSV / JSON Handling & Drag-Drop / PWA launchQueue ─────────────

  async function loadUploadedFile(file) {
    if (!file) return;
    if (file.size > MAX_UPLOAD_BYTES) {
      setStatus(
        `File "${file.name}" exceeds the ${Math.round(MAX_UPLOAD_BYTES / (1024 * 1024))} MB upload limit.`,
        "err",
      );
      return;
    }
    try {
      const text = await file.text();
      const parsed = parseTimeSeriesText(text, file.name);
      loadDataset(parsed);
    } catch (err) {
      setStatus(`Could not parse "${file.name}": ${String(err?.message || err)}`, "err");
    }
  }

  seriesFileInput?.addEventListener("change", () => {
    const file = seriesFileInput.files?.[0];
    if (file) void loadUploadedFile(file);
    seriesFileInput.value = "";
  });

  if (workspaceFrame) {
    workspaceFrame.addEventListener("dragover", (e) => {
      e.preventDefault();
      workspaceFrame.dataset.dropHover = "true";
    });
    workspaceFrame.addEventListener("dragleave", () => {
      delete workspaceFrame.dataset.dropHover;
    });
    workspaceFrame.addEventListener("drop", (e) => {
      e.preventDefault();
      delete workspaceFrame.dataset.dropHover;
      const file = e.dataTransfer?.files?.[0];
      if (file) void loadUploadedFile(file);
    });
  }

  if (globalThis.launchQueue?.setConsumer) {
    globalThis.launchQueue.setConsumer(async (launchParams) => {
      const handle = launchParams?.files?.[0];
      if (!handle) return;
      try {
        const file = await handle.getFile();
        await loadUploadedFile(file);
      } catch (err) {
        setStatus(`Could not open launched time-series file: ${String(err?.message || err)}`, "err");
      }
    });
  }

  // ── UI Event Wiring ────────────────────────────────────────────────────────

  runAllBtn?.addEventListener("click", () => void runAllForecasters());
  walkForwardBtn?.addEventListener("click", () => void runWalkForwardBacktest());
  undoEditBtn?.addEventListener("click", undoLastEdit);
  resetEditsBtn?.addEventListener("click", resetAllEdits);

  for (const btn of toolGroup?.querySelectorAll("[data-tool]") || []) {
    btn.addEventListener("click", () => {
      state.activeTool = btn.dataset.tool;
      syncControls();
      updateCursorTelemetry();
    });
  }

  channelSelect?.addEventListener("change", () => {
    state.channelIdx = Math.max(0, Number(channelSelect.value) || 0);
    state.cursorGlobalIdx = null;
    clearResults();
    renderAll();
    if (allThreeReady()) void runAllForecasters();
  });

  horizonSelect?.addEventListener("change", () => {
    state.horizon = Number(horizonSelect.value) === 32 ? 32 : PREDICTION_LENGTH;
    loadDataset(state.dataset, { keepChannel: true });
  });

  strengthSlider?.addEventListener("input", () => {
    state.strengthSigma = Number(strengthSlider.value) || 2.5;
    if (strengthOut) strengthOut.textContent = `${state.strengthSigma.toFixed(1)}σ`;
  });

  zoomSlider?.addEventListener("input", () => {
    state.visibleContext = Number(zoomSlider.value) || 192;
    if (zoomOut) zoomOut.textContent = `${state.visibleContext} steps`;
    requestChartPaint();
    updateCursorTelemetry();
  });

  const bindLayerToggle = (btn, key) => {
    btn?.addEventListener("click", () => {
      state.layers[key] = !state.layers[key];
      syncControls();
      requestChartPaint();
    });
  };
  bindLayerToggle(layerFanBtn, "fan");
  bindLayerToggle(layerPatchTstBtn, "patchtst");
  bindLayerToggle(layerPatchMixerBtn, "patchtsmixer");
  bindLayerToggle(layerTruthBtn, "truth");

  quickCsvBtn?.addEventListener("click", downloadCsvFile);
  quickSvgBtn?.addEventListener("click", downloadSvgFile);
  quickJsonBtn?.addEventListener("click", downloadJsonFile);
  dialogCsvBtn?.addEventListener("click", downloadCsvFile);
  dialogSvgBtn?.addEventListener("click", downloadSvgFile);
  dialogJsonBtn?.addEventListener("click", downloadJsonFile);
  dialogCopyJsonBtn?.addEventListener("click", () => {
    void copyTextSafe(createExportBundle().json, "JSON benchmark report");
  });

  // Declarative dialog preview refresh + progressive Invoker Commands fallback
  const hasNativeInvokers = Boolean(
    globalThis.HTMLButtonElement?.prototype && "commandForElement" in globalThis.HTMLButtonElement.prototype,
  );
  for (const trigger of [openExportBtn, openExportCardBtn]) {
    trigger?.addEventListener("click", () => {
      refreshExportDialog();
      if (!hasNativeInvokers && exportDialog && !exportDialog.open && typeof exportDialog.showModal === "function") {
        exportDialog.showModal();
      }
    });
  }
  if (!hasNativeInvokers && exportDialog) {
    for (const closer of [dialogCloseBtn, dialogDoneBtn]) {
      closer?.addEventListener("click", () => {
        if (exportDialog.open) exportDialog.close();
      });
    }
  }
  exportDialog?.addEventListener("click", (e) => {
    if (e.target === exportDialog && exportDialog.open) exportDialog.close();
  });

  // HiDPI Canvas ResizeObserver & Dark Mode MediaQuery live repaints
  let resizeObserver = null;
  if (canvas && typeof globalThis.ResizeObserver === "function") {
    resizeObserver = new ResizeObserver(() => requestChartPaint());
    const supportsDpc =
      typeof globalThis.ResizeObserverEntry !== "undefined" &&
      "devicePixelContentBoxSize" in globalThis.ResizeObserverEntry.prototype;
    try {
      resizeObserver.observe(canvas, supportsDpc ? { box: "device-pixel-content-box" } : undefined);
    } catch {
      resizeObserver.observe(canvas);
    }
  }

  const darkMql = globalThis.matchMedia?.("(prefers-color-scheme: dark)") || null;
  const onThemeChange = () => requestChartPaint();
  darkMql?.addEventListener?.("change", onThemeChange);

  // ── Shared createModelLoader + createModelPack({ tuckIndividual: true }) ───

  function maybeAutoForecastOnWarmReady() {
    if (allThreeReady() && !state.autoRunTriggered && !state.busy && !state.results.timestral) {
      state.autoRunTriggered = true;
      void runAllForecasters();
    }
  }

  timestralLoader = createModelLoader({
    mount: $("loader-timestral"),
    group: false,
    label: "Stage 1 · Mistral Timestral-5M",
    model: {
      modelId: "onnx-community/Timestral-5M-ONNX",
      runtime: TIMESTRAL_RUNTIME,
      dtype: TIMESTRAL_DTYPE,
      sizeMB: TIMESTRAL_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => timestralClient.load(onProgress),
    onReady: () => {
      state.ready.timestral = true;
      renderDiagnostics();
      syncControls();
      maybeAutoForecastOnWarmReady();
    },
    onError: (err) => {
      state.ready.timestral = false;
      setStatus(`Stage 1 Timestral-5M load error: ${String(err?.message || err)}`, "err");
      renderDiagnostics();
      syncControls();
    },
    dispose: () => timestralClient.dispose("Timestral-5M released from memory"),
    onDispose: () => {
      state.ready.timestral = false;
      state.results.timestral = null;
      renderDiagnostics();
      syncControls();
    },
  });

  patchtstLoader = createModelLoader({
    mount: $("loader-patchtst"),
    group: false,
    label: "Stage 2 · IBM Granite PatchTST",
    model: {
      modelId: "onnx-community/granite-timeseries-patchtst",
      runtime: PATCHTST_RUNTIME,
      dtype: PATCHTST_DTYPE,
      sizeMB: PATCHTST_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => patchtstClient.load(onProgress),
    onReady: () => {
      state.ready.patchtst = true;
      renderDiagnostics();
      syncControls();
      maybeAutoForecastOnWarmReady();
    },
    onError: (err) => {
      state.ready.patchtst = false;
      setStatus(`Stage 2 Granite PatchTST load error: ${String(err?.message || err)}`, "err");
      renderDiagnostics();
      syncControls();
    },
    dispose: () => patchtstClient.dispose("Granite PatchTST released from memory"),
    onDispose: () => {
      state.ready.patchtst = false;
      state.results.patchtst = null;
      renderDiagnostics();
      syncControls();
    },
  });

  patchtsmixerLoader = createModelLoader({
    mount: $("loader-patchtsmixer"),
    group: false,
    label: "Stage 3 · IBM Granite PatchTSMixer",
    model: {
      modelId: "onnx-community/granite-timeseries-patchtsmixer",
      runtime: PATCHTSMIXER_RUNTIME,
      dtype: PATCHTSMIXER_DTYPE,
      sizeMB: PATCHTSMIXER_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => patchtsmixerClient.load(onProgress),
    onReady: () => {
      state.ready.patchtsmixer = true;
      renderDiagnostics();
      syncControls();
      maybeAutoForecastOnWarmReady();
    },
    onError: (err) => {
      state.ready.patchtsmixer = false;
      setStatus(`Stage 3 Granite PatchTSMixer load error: ${String(err?.message || err)}`, "err");
      renderDiagnostics();
      syncControls();
    },
    dispose: () => patchtsmixerClient.dispose("Granite PatchTSMixer released from memory"),
    onDispose: () => {
      state.ready.patchtsmixer = false;
      state.results.patchtsmixer = null;
      renderDiagnostics();
      syncControls();
    },
  });

  const packMount = dom.querySelector("[data-model-pack]");
  if (packMount && typeof createModelPack === "function") {
    studioPack = createModelPack({
      mount: packMount,
      loaders: [timestralLoader, patchtstLoader, patchtsmixerLoader],
      title: `Forecast Lab 3-Model Pack (~${COMBINED_PACK_SIZE_MB.toFixed(1)} MB CPU WASM · 3 Models)`,
      description:
        "Downloads Mistral Timestral-5M (21.2 MB fp32 probabilistic 21-quantile forecaster), IBM Granite PatchTST (0.77 MB q8 Patch-12), and IBM Granite PatchTSMixer (0.29 MB int8 MLP-Mixer) once and caches them locally.",
      tuckIndividual: true,
    });
  }

  // Register WebMCP imperative tools with pagehide AbortController teardown
  const webMcp = registerForecastLabWebMcpTools({
    getState: () => state,
    applyWebMcpPerturbation: ({ presetId, action, stepOffsetFromEnd = 16, sigma = 2.5 } = {}) => {
      if (presetId) loadDataset(getPresetById(presetId));
      if (action === "reset") {
        resetAllEdits();
        return { ok: true, action: "reset", editCount: state.editCount };
      }
      const cur = getActiveContext();
      const idx = Math.max(0, cur.length - Math.max(1, Math.round(stepOffsetFromEnd)));
      const nonneg = Boolean(state.dataset.nonnegative);
      if (action === "shock") {
        pushUndoSnapshot();
        commitContextMutation(applyShockPulse(cur, idx, { sigma, width: 14, direction: 1, nonnegative: nonneg }));
      } else if (action === "trend") {
        pushUndoSnapshot();
        commitContextMutation(applyTrendShift(cur, idx, { sigma: sigma * 0.65, rampSteps: 14, direction: 1, nonnegative: nonneg }));
      } else if (action === "dropout") {
        pushUndoSnapshot();
        commitContextMutation(applyDropoutMask(cur, idx, { length: 14 }));
      }
      if (allThreeReady()) void runAllForecasters();
      return { ok: true, datasetId: state.dataset.id, editCount: state.editCount, readyCount: readyCount() };
    },
    exportBundle: () => createExportBundle(),
  });

  globalThis.addEventListener("pagehide", () => {
    webMcp.cleanup();
    shell.destroy?.();
    resizeObserver?.disconnect?.();
    darkMql?.removeEventListener?.("change", onThemeChange);
    if (lastSvgBlobUrl) URL.revokeObjectURL(lastSvgBlobUrl);
    timestralClient.terminate();
    patchtstClient.terminate();
    patchtsmixerClient.terminate();
  });

  // Boot with Web Traffic RPS preset
  loadDataset(FORECAST_PRESETS[0]);

  return {
    state,
    studioPack,
    loadDataset,
    runAllForecasters,
    runWalkForwardBacktest,
    undoLastEdit,
    resetAllEdits,
    createExportBundle,
  };
}
