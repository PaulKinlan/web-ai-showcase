// Portrait Studio Controller (/showcases/portrait-studio/, standalone PWA: portrait.webai.show)
// Chains 3 core audited sibling CPU-WASM model workers (32.30 MB base) + optional Stage 1b (+7.27 MB)
// + 1 pure-JS Euclidean trimap/compositing worker strictly off the main thread:
//   Stage 1:  ../../models/yunet-face-detection/worker.js        (0.23 MB fp32, onnxruntime-web 1.21.0)
//   Stage 1b: ../../models/face-image-quality/worker.js          (7.27 MB fp32, optional biometric audit)
//   Stage 2:  ../../models/u-2-netp/worker.js                    (4.57 MB fp32, onnxruntime-web 1.21.0)
//   Stage 3:  ../../models/vitmatte-small-distinctions-646/worker.js (27.50 MB q8, Transformers.js 3.7.5)
//   Helper:   ./trimap-worker.js                                 (pure ESM EDT + backdrop compositing)
//
// Zero DOM access at module top level so Node unit tests can import WORKER_URLS, StageWorkerClient,
// isDisposedError, yieldToMain, and registerPortraitWebMcpTools cleanly.

import {
  BACKDROP_SWATCHES,
  BASE_PACK_SIZE_MB,
  buildComplianceReportJson,
  buildTrimapVisualRgba,
  clamp,
  classifyBiometricQuality,
  computeAlignedFaceCropTransform,
  computePortraitFraming,
  computePrintSheetLayout,
  computeU2NetLayout,
  computeYuNetInputLayout,
  DEFAULT_BRUSH_RADIUS_PX,
  DEFAULT_FEATHER_PX,
  DEFAULT_SALIENCY_THRESHOLD,
  DEFAULT_UNKNOWN_BAND_PX,
  DOCUMENT_PRESETS,
  EDIFFIQA_BINARY_SIZE_MB,
  EDIFFIQA_DTYPE,
  EDIFFIQA_INPUT_SIZE,
  EDIFFIQA_RUNTIME,
  evaluateIcaoCompliance,
  FULL_AUDIT_PACK_SIZE_MB,
  getBackdropSwatch,
  getDocumentPreset,
  MAX_UPLOAD_BYTES,
  paintTrimapStroke,
  PORTRAIT_PRESETS,
  PRINT_SHEET_HEIGHT_PX,
  PRINT_SHEET_WIDTH_PX,
  renderPrintSheet,
  rgbaToRgbUint8,
  rgbCss,
  selectPrimaryFace,
  summarizeTrimap,
  TRIMAP_BG,
  TRIMAP_FG,
  TRIMAP_UNKNOWN,
  U2NETP_DTYPE,
  U2NETP_INPUT_SIZE,
  U2NETP_RUNTIME,
  U2NETP_SIZE_MB,
  VITMATTE_DTYPE,
  VITMATTE_RUNTIME,
  VITMATTE_SIZE_MB,
  YUNET_DTYPE,
  YUNET_RUNTIME,
  YUNET_SIZE_MB,
} from "./portrait-core.mjs";

export const WORKER_URLS = Object.freeze({
  yunet: new URL("../../models/yunet-face-detection/worker.js", import.meta.url),
  ediffiqa: new URL("../../models/face-image-quality/worker.js", import.meta.url),
  u2netp: new URL("../../models/u-2-netp/worker.js", import.meta.url),
  vitmatte: new URL("../../models/vitmatte-small-distinctions-646/worker.js", import.meta.url),
  trimap: new URL("./trimap-worker.js", import.meta.url),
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

    if (msg.type === "disposed") {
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

  dispose(reason = `${this.label} released from memory`) {
    this.disposeSeq += 1;
    const worker = this.worker;
    this._teardown(worker, makeDisposedError(reason), { sendDispose: true });
    return Promise.resolve();
  }

  terminate() {
    this.disposeSeq += 1;
    const worker = this.worker;
    this._teardown(worker, makeDisposedError(`${this.label} terminated`), { sendDispose: false });
  }
}

// ── WebMCP Tool Registration (2-arg registerTool + AbortController) ──────────

export function registerPortraitWebMcpTools(
  handlers,
  modelContext = globalThis.navigator?.modelContext,
) {
  const registered = [];
  if (!modelContext || typeof modelContext.registerTool !== "function") {
    return { registered, cleanup: () => {} };
  }
  const ac = new AbortController();
  const defs = [
    {
      name: "inspect_portrait_compliance",
      description:
        "Inspect current Portrait Studio framing, YuNet 5-landmark eye-roll angle, ICAO headroom compliance checks, and optional eDifFIQA biometric quality score.",
      inputSchema: { type: "object", properties: {} },
      execute: () => {
        const s = handlers.getState();
        return {
          portraitName: s.portraitName,
          documentPreset: s.docPresetId,
          backdropId: s.backdropId,
          hasFace: Boolean(s.framing?.hasFace),
          hasMatte: Boolean(s.alphaU8),
          detectedRollDeg: s.framing?.detectedRollDeg ?? null,
          residualRollDeg: s.framing?.residualRollDeg ?? null,
          ediffiqaScore: s.ediffiqaScore,
          compliance: s.compliance,
        };
      },
    },
    {
      name: "set_portrait_preset_and_backdrop",
      description:
        "Change Portrait Studio document preset (us-passport, eu-icao, press-badge, icao-bio) and studio backdrop (pure-white, studio-neutral, passport-cream, editorial-slate, alpha).",
      inputSchema: {
        type: "object",
        properties: {
          docPresetId: {
            type: "string",
            enum: DOCUMENT_PRESETS.map((d) => d.id),
          },
          backdropId: {
            type: "string",
            enum: BACKDROP_SWATCHES.map((b) => b.id),
          },
        },
      },
      execute: (args) => handlers.applyPresetAndBackdrop(args || {}),
    },
    {
      name: "export_compliance_report",
      description:
        "Return the OWASP-safe JSON compliance, framing, trimap, and timing report for the active portrait.",
      inputSchema: { type: "object", properties: {} },
      execute: () => ({ report: handlers.exportReport() }),
    },
  ];

  for (const def of defs) {
    try {
      modelContext.registerTool(def, { signal: ac.signal });
      registered.push(def.name);
    } catch {
      // Ignore if host browser rejects duplicate or experimental tool registration.
    }
  }

  return {
    registered,
    cleanup() {
      try {
        ac.abort();
      } catch {
        // Ignore abort cleanup error.
      }
    },
  };
}

// ── Studio UI & Chained Pipeline Controller ──────────────────────────────────

function loadImageElement(src) {
  return new Promise((resolve, reject) => {
    const img = new globalThis.Image();
    img.decoding = "async";
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error(`Unable to decode image: ${src}`));
    img.src = src;
  });
}

function triggerBlobDownload(blob, filename) {
  const doc = globalThis.document;
  const url = URL.createObjectURL(blob);
  const a = doc.createElement("a");
  a.href = url;
  a.download = filename;
  doc.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1500);
}

function canvasToBlob(canvas, type = "image/png", quality) {
  return new Promise((resolve, reject) => {
    canvas.toBlob(
      (blob) => {
        if (blob) resolve(blob);
        else reject(new Error(`Canvas export returned null for ${type}`));
      },
      type,
      quality,
    );
  });
}

export function initPortraitStudio({
  createModelLoader,
  createModelPack,
  initStudioBar,
  hydrateShowCode,
} = {}) {
  const dom = globalThis.document;
  const $ = (id) => dom.getElementById(id);

  const shell = initStudioBar?.() || { isStandalone: false, destroy: () => {} };
  hydrateShowCode?.();

  // DOM References
  const workspaceFrame = $("workspaceFrame");
  const platePresetRow = $("platePresetRow");
  const photoFileInput = $("photoFileInput");
  const processPortraitBtn = $("processPortraitBtn");
  const viewModeGroup = $("viewModeGroup");
  const reticleToggleBtn = $("reticleToggleBtn");
  const loupeToggleBtn = $("loupeToggleBtn");
  const previewSheetBtn = $("previewSheetBtn");
  const stageFormatReadout = $("stageFormatReadout");
  const stageToolReadout = $("stageToolReadout");
  const canvasBox = $("canvasBox");
  const stageCanvas = $("stageCanvas");
  const stageCtx = stageCanvas.getContext("2d");
  const canvasFallbackDesc = $("canvasFallbackDesc");
  const wipeLine = $("wipeLine");
  const cornerBefore = $("cornerBefore");
  const cornerAfter = $("cornerAfter");
  const wipeBar = $("wipeBar");
  const wipeRange = $("wipeRange");
  const wipeOutput = $("wipeOutput");
  const studioStatus = $("studioStatus");
  const pipelineProgress = $("pipelineProgress");
  const plateCredit = $("plateCredit");
  const sheetSummaryMeta = $("sheetSummaryMeta");
  const sheetThumbTrigger = $("sheetThumbTrigger");
  const sheetThumbCanvas = $("sheetThumbCanvas");
  const sheetThumbCtx = sheetThumbCanvas.getContext("2d");
  const exportNote = $("exportNote");
  const exportAlphaPngBtn = $("exportAlphaPngBtn");
  const exportBackdropWebpBtn = $("exportBackdropWebpBtn");
  const copyPngBtn = $("copyPngBtn");
  const exportSheetPngBtn = $("exportSheetPngBtn");
  const docPresetGrid = $("docPresetGrid");
  const complianceSummaryMeta = $("complianceSummaryMeta");
  const autoLevelCheck = $("autoLevelCheck");
  const rollInput = $("rollInput");
  const rollOut = $("rollOut");
  const zoomInput = $("zoomInput");
  const zoomOut = $("zoomOut");
  const complianceList = $("complianceList");
  const enableAuditCheck = $("enableAuditCheck");
  const runAuditBtn = $("runAuditBtn");
  const auditScoreVal = $("auditScoreVal");
  const auditScoreNote = $("auditScoreNote");
  const trimapMeta = $("trimapMeta");
  const brushToolGroup = $("brushToolGroup");
  const brushSizeInput = $("brushSizeInput");
  const brushSizeOut = $("brushSizeOut");
  const unknownBandInput = $("unknownBandInput");
  const unknownBandOut = $("unknownBandOut");
  const featherInput = $("featherInput");
  const featherOut = $("featherOut");
  const undoTrimapBtn = $("undoTrimapBtn");
  const resetTrimapBtn = $("resetTrimapBtn");
  const resolveMatteBtn = $("resolveMatteBtn");
  const backdropGrid = $("backdropGrid");
  const backdropMeta = $("backdropMeta");
  const diagYunet = $("diagYunet");
  const diagAudit = $("diagAudit");
  const diagU2net = $("diagU2net");
  const diagVitmatte = $("diagVitmatte");
  const diagIntegrity = $("diagIntegrity");
  const printSheetDialog = $("printSheetDialog");
  const sheetDialogSub = $("sheetDialogSub");
  const sheetModalCanvas = $("sheetModalCanvas");
  const sheetModalCtx = sheetModalCanvas.getContext("2d");
  const sheetDialogCloseBtn = $("sheetDialogCloseBtn");
  const sheetDialogDoneBtn = $("sheetDialogDoneBtn");
  const sheetDialogDownloadBtn = $("sheetDialogDownloadBtn");

  // Offscreen working canvases (never mounted in DOM)
  const framedCanvas = dom.createElement("canvas");
  const framedCtx = framedCanvas.getContext("2d", { willReadFrequently: true });
  const mattedCanvas = dom.createElement("canvas");
  const mattedCtx = mattedCanvas.getContext("2d");
  const transparentCanvas = dom.createElement("canvas");
  const transparentCtx = transparentCanvas.getContext("2d");
  const trimapCanvas = dom.createElement("canvas");
  const trimapCtx = trimapCanvas.getContext("2d");
  const alphaCanvas = dom.createElement("canvas");
  const alphaCtx = alphaCanvas.getContext("2d");

  // Worker Clients
  const yunetClient = new StageWorkerClient({
    label: "YuNet Face Detector",
    workerUrl: WORKER_URLS.yunet,
    resultTypes: ["result"],
    supportsDispose: true,
  });
  const ediffiqaClient = new StageWorkerClient({
    label: "eDifFIQA Biometric Audit",
    workerUrl: WORKER_URLS.ediffiqa,
    resultTypes: ["quality"],
    supportsDispose: true,
  });
  const u2netClient = new StageWorkerClient({
    label: "U-2-Netp Saliency",
    workerUrl: WORKER_URLS.u2netp,
    resultTypes: ["result"],
    supportsDispose: true,
  });
  const vitmatteClient = new StageWorkerClient({
    label: "ViTMatte-Small",
    workerUrl: WORKER_URLS.vitmatte,
    resultTypes: ["result"],
    supportsDispose: true,
  });
  const trimapClient = new StageWorkerClient({
    label: "Trimap & Composite",
    workerUrl: WORKER_URLS.trimap,
    resultTypes: ["trimap-ready", "composite-ready"],
    supportsDispose: false,
  });

  // Mutable Studio State
  const state = {
    presetId: PORTRAIT_PRESETS[0].id,
    portraitName: PORTRAIT_PRESETS[0].label,
    attribution: PORTRAIT_PRESETS[0].attribution,
    sourceCanvas: null,
    srcW: 0,
    srcH: 0,
    docPresetId: DOCUMENT_PRESETS[0].id,
    backdropId: BACKDROP_SWATCHES[0].id,
    viewMode: "split", // split | matte | trimap | alpha
    wipePct: 38,
    showReticle: true,
    showLoupe: false,
    loupePt: { x: 0.5, y: 0.28 },
    autoLevel: true,
    manualRollDeg: 0,
    zoom: 1.0,
    auditEnabled: false,
    tool: "inspect", // inspect | fg | unknown | bg
    brushRadiusPx: DEFAULT_BRUSH_RADIUS_PX,
    unknownBandPx: DEFAULT_UNKNOWN_BAND_PX,
    featherPx: DEFAULT_FEATHER_PX,
    sceneEpoch: 0,
    compositeEpoch: 0,
    busy: false,
    auditing: false,
    solvingMatte: false,
    // Model readiness
    ready: {
      yunet: false,
      ediffiqa: false,
      u2netp: false,
      vitmatte: false,
    },
    // Derived AI artifacts for active framed crop
    faces: [],
    primaryFace: null,
    framing: null,
    compliance: null,
    ediffiqaScore: null,
    workW: 512,
    workH: 512,
    framedRgba: null,
    saliencyU8: null,
    autoTrimap: null,
    trimap: null,
    trimapUndo: [],
    trimapDirty: false,
    trimapStats: null,
    alphaU8: null,
    hasComposite: false,
    diagnostics: {
      yunetMs: 0,
      ediffiqaMs: 0,
      u2netMs: 0,
      trimapMs: 0,
      vitmatteMs: 0,
      nanCount: 0,
    },
  };

  let studioPack = null;
  let yunetLoader = null;
  let u2netLoader = null;
  let vitmatteLoader = null;
  let ediffiqaLoader = null;
  let pointerMode = null; // "wipe" | "paint" | null
  let lastBrushPt = null;
  let paintScheduled = false;
  let compositePending = false;
  let trimapRebuildTimer = null;

  function setStatus(text, tone = "") {
    studioStatus.textContent = text;
    studioStatus.className = tone ? `status ${tone}` : "status";
  }

  function setProgress(value, max = 100, visible = true) {
    if (!visible) {
      pipelineProgress.hidden = true;
      return;
    }
    pipelineProgress.hidden = false;
    pipelineProgress.max = max;
    if (value == null) {
      pipelineProgress.removeAttribute("value");
    } else {
      pipelineProgress.value = clamp(value, 0, max);
    }
  }

  function formatCoreDownloadLabel() {
    const coreReady = state.ready.yunet && state.ready.u2netp && state.ready.vitmatte;
    const needAudit = state.auditEnabled && !state.ready.ediffiqa;
    if (coreReady && !needAudit) return "Process Portrait";
    if (coreReady && needAudit) {
      return `Download Audit & Process (+${EDIFFIQA_BINARY_SIZE_MB.toFixed(1)} MB)`;
    }
    const mb = state.auditEnabled ? FULL_AUDIT_PACK_SIZE_MB : BASE_PACK_SIZE_MB;
    return `Download & Process Portrait (~${mb.toFixed(1)} MB)`;
  }

  function syncControls() {
    processPortraitBtn.textContent = state.busy
      ? "Processing Portrait…"
      : formatCoreDownloadLabel();
    processPortraitBtn.disabled = state.busy || !state.sourceCanvas;

    runAuditBtn.textContent = state.auditing
      ? "Auditing…"
      : state.ready.ediffiqa
      ? "Run Biometric Audit"
      : `Download & Audit (+${EDIFFIQA_BINARY_SIZE_MB.toFixed(1)} MB)`;
    runAuditBtn.disabled = state.busy || state.auditing || !state.sourceCanvas;

    const hasTrimap = Boolean(state.trimap);
    const hasAlpha = Boolean(state.alphaU8 && state.hasComposite);

    undoTrimapBtn.disabled = state.busy || state.trimapUndo.length === 0;
    resetTrimapBtn.disabled = state.busy || !state.autoTrimap;
    resolveMatteBtn.disabled = state.busy || state.solvingMatte || !state.sourceCanvas;
    resolveMatteBtn.textContent = state.solvingMatte
      ? "Solving Hair Matte…"
      : hasTrimap
      ? (state.trimapDirty ? "Re-Solve Hair Matte *" : "Re-Solve Hair Matte")
      : "Solve Hair Matte";

    exportAlphaPngBtn.disabled = !hasAlpha;
    exportBackdropWebpBtn.disabled = !state.framedRgba;
    copyPngBtn.disabled = !state.framedRgba;
    exportSheetPngBtn.disabled = !state.framedRgba;
    previewSheetBtn.disabled = !state.framedRgba;
    sheetThumbTrigger.disabled = !state.framedRgba;

    exportNote.textContent = hasAlpha
      ? 'ViTMatte hair-strand alpha is active: export lossless transparent PNG, backdrop WebP, clipboard PNG, or a 300 DPI 4×6" contact sheet.'
      : 'Framed portrait is ready for WebP or 4×6" print-sheet export; run Process Portrait to unlock ViTMatte hair-strand transparency and backdrop replacement.';

    // Segmented view modes
    for (const btn of viewModeGroup.querySelectorAll("[data-view]")) {
      const mode = btn.dataset.view;
      btn.setAttribute("aria-pressed", state.viewMode === mode ? "true" : "false");
      if (mode === "trimap") btn.disabled = !hasTrimap;
      else if (mode === "alpha") btn.disabled = !hasAlpha;
      else btn.disabled = false;
    }

    // Brush tool active state
    for (const btn of brushToolGroup.querySelectorAll("[data-tool]")) {
      btn.setAttribute("aria-pressed", state.tool === btn.dataset.tool ? "true" : "false");
    }
    stageCanvas.dataset.toolCursor = state.tool === "inspect" ? "wipe" : "paint";

    reticleToggleBtn.setAttribute("aria-pressed", state.showReticle ? "true" : "false");
    loupeToggleBtn.setAttribute("aria-pressed", state.showLoupe ? "true" : "false");

    const showWipeUi = state.viewMode === "split" && state.tool === "inspect";
    wipeLine.hidden = !showWipeUi;
    wipeBar.hidden = state.viewMode !== "split";
    cornerBefore.hidden = state.viewMode !== "split";
    cornerAfter.hidden = state.viewMode !== "split";
    cornerAfter.textContent = hasAlpha ? getBackdropSwatch(state.backdropId).label : "Framed";

    const doc = getDocumentPreset(state.docPresetId);
    stageFormatReadout.textContent =
      `${doc.label} · ${doc.dimsLabel} · Work ${state.workW}×${state.workH}`;
    stageToolReadout.textContent = state.tool === "inspect"
      ? `View: ${state.viewMode[0].toUpperCase()}${state.viewMode.slice(1)}${
        state.showLoupe ? " + 2.5× Loupe" : ""
      }`
      : `Brush: ${
        state.tool === "fg"
          ? "FG Keep (255)"
          : state.tool === "unknown"
          ? "Unknown Hair (128)"
          : "BG Drop (0)"
      } · ${state.brushRadiusPx} px`;

    // Telemetry diagnostics
    diagYunet.textContent = state.diagnostics.yunetMs
      ? `${state.diagnostics.yunetMs} ms · ${state.faces.length} face${
        state.faces.length === 1 ? "" : "s"
      }`
      : state.ready.yunet
      ? "Ready (0.23 MB)"
      : "Not loaded";
    diagAudit.textContent = Number.isFinite(state.ediffiqaScore)
      ? `${state.ediffiqaScore.toFixed(3)} · ${state.diagnostics.ediffiqaMs} ms`
      : state.ready.ediffiqa
      ? "Ready (7.27 MB)"
      : state.auditEnabled
      ? "Queued (+7.27 MB)"
      : "Optional · Off";
    diagU2net.textContent = state.diagnostics.u2netMs
      ? `${state.diagnostics.u2netMs} ms + ${state.diagnostics.trimapMs} ms EDT`
      : state.ready.u2netp
      ? "Ready (4.57 MB)"
      : "Not loaded";
    diagVitmatte.textContent = state.diagnostics.vitmatteMs
      ? `${state.diagnostics.vitmatteMs} ms · q8 WASM`
      : state.ready.vitmatte
      ? "Ready (27.50 MB)"
      : "Not loaded";
    diagIntegrity.textContent =
      `${state.diagnostics.nanCount} NaN · ${PRINT_SHEET_WIDTH_PX}×${PRINT_SHEET_HEIGHT_PX}`;

    // Sync accessible canvas fallback content (expose-canvas-content-to-browser-features)
    const compText = state.compliance
      ? `${state.compliance.passCount}/${state.compliance.totalChecks} ICAO checks passing`
      : "awaiting YuNet landmark analysis";
    canvasFallbackDesc.textContent =
      `Portrait Studio frame for ${state.portraitName} (${doc.fullName}, ${
        getBackdropSwatch(state.backdropId).label
      } backdrop): ${compText}.`;
  }

  function renderPlateButtons() {
    const frag = dom.createDocumentFragment();
    for (const preset of PORTRAIT_PRESETS) {
      const btn = dom.createElement("button");
      btn.type = "button";
      btn.className = "ps-plate-btn";
      btn.dataset.preset = preset.id;
      btn.setAttribute("aria-pressed", state.presetId === preset.id ? "true" : "false");

      const strong = dom.createElement("strong");
      strong.textContent = preset.label;
      const span = dom.createElement("span");
      span.textContent = preset.subtitle;
      btn.append(strong, span);

      btn.addEventListener("click", () => {
        void loadPresetPortrait(preset);
      });
      frag.append(btn);
    }
    platePresetRow.replaceChildren(frag);
  }

  function renderDocPresetButtons() {
    const frag = dom.createDocumentFragment();
    for (const doc of DOCUMENT_PRESETS) {
      const btn = dom.createElement("button");
      btn.type = "button";
      btn.className = "ps-doc-btn";
      btn.dataset.doc = doc.id;
      btn.setAttribute("aria-pressed", state.docPresetId === doc.id ? "true" : "false");

      const strong = dom.createElement("strong");
      strong.textContent = doc.label;
      const span = dom.createElement("span");
      span.textContent = doc.dimsLabel;
      btn.append(strong, span);

      btn.addEventListener("click", () => {
        if (state.docPresetId === doc.id) return;
        state.docPresetId = doc.id;
        onFramingGeometryChanged(true);
      });
      frag.append(btn);
    }
    docPresetGrid.replaceChildren(frag);
  }

  function renderBackdropButtons() {
    const frag = dom.createDocumentFragment();
    for (const sw of BACKDROP_SWATCHES) {
      const btn = dom.createElement("button");
      btn.type = "button";
      btn.className = "ps-swatch-btn";
      btn.dataset.backdrop = sw.id;
      btn.setAttribute("aria-pressed", state.backdropId === sw.id ? "true" : "false");

      const chip = dom.createElement("span");
      chip.className = sw.kind === "alpha" ? "ps-swatch-chip is-alpha" : "ps-swatch-chip";
      if (sw.kind === "gradient") {
        chip.style.setProperty(
          "--swatch-bg",
          `linear-gradient(180deg, ${rgbCss(sw.topRgb)}, ${rgbCss(sw.bottomRgb)})`,
        );
      } else if (sw.kind === "solid") {
        chip.style.setProperty("--swatch-bg", rgbCss(sw.rgb));
      }

      const labelWrap = dom.createElement("span");
      labelWrap.className = "ps-swatch-label";
      const strong = dom.createElement("strong");
      strong.textContent = sw.label;
      const note = dom.createElement("span");
      note.textContent = sw.note;
      labelWrap.append(strong, note);

      btn.append(chip, labelWrap);
      btn.addEventListener("click", () => {
        if (state.backdropId === sw.id) return;
        state.backdropId = sw.id;
        backdropMeta.textContent = sw.label;
        renderBackdropButtons();
        updateCompliance();
        if (state.alphaU8) {
          void runOffThreadComposite();
        } else {
          refreshPrintSheetPreview();
          scheduleStagePaint();
          syncControls();
        }
      });
      frag.append(btn);
    }
    backdropGrid.replaceChildren(frag);
  }

  function renderComplianceList() {
    const comp = state.compliance;
    if (!comp) {
      complianceSummaryMeta.textContent = "Awaiting YuNet";
      complianceList.replaceChildren();
      return;
    }

    if (comp.overall === "pending") {
      complianceSummaryMeta.textContent = "Awaiting YuNet";
    } else if (comp.overall === "pass") {
      complianceSummaryMeta.textContent = `Pass · ${comp.passCount}/${comp.totalChecks} checks`;
    } else if (comp.overall === "warn") {
      complianceSummaryMeta.textContent =
        `${comp.passCount}/${comp.totalChecks} pass · ${comp.warnCount} warn`;
    } else {
      complianceSummaryMeta.textContent =
        `${comp.passCount}/${comp.totalChecks} pass · ${comp.failCount} alert`;
    }

    const frag = dom.createDocumentFragment();
    for (const item of comp.checks) {
      const li = dom.createElement("li");
      li.className = "ps-check-item";
      li.dataset.status = item.status;

      const icon = dom.createElement("span");
      icon.className = "ps-check-icon";
      icon.setAttribute("aria-hidden", "true");
      icon.textContent = item.status === "pass"
        ? "✓"
        : item.status === "warn"
        ? "!"
        : item.status === "fail"
        ? "×"
        : "·";

      const label = dom.createElement("span");
      label.className = "ps-check-label";
      label.textContent = item.label;

      const val = dom.createElement("span");
      val.className = "ps-check-val";
      val.textContent = item.value;

      const detail = dom.createElement("span");
      detail.className = "ps-check-detail";
      detail.textContent = item.detail;

      li.append(icon, label, val, detail);
      frag.append(li);
    }
    complianceList.replaceChildren(frag);
  }

  function renderAuditReadout() {
    if (!Number.isFinite(state.ediffiqaScore)) {
      auditScoreVal.textContent = state.auditEnabled
        ? "Enabled · Ready to score"
        : "Optional · Off";
      delete auditScoreVal.dataset.tone;
      auditScoreNote.textContent =
        "Scores aligned 112×112 face lighting, sharpness & pose (0..1) on CPU WASM.";
      return;
    }
    const q = classifyBiometricQuality(state.ediffiqaScore);
    auditScoreVal.textContent = `${state.ediffiqaScore.toFixed(3)} · ${q.tier}`;
    auditScoreVal.dataset.tone = q.tone;
    auditScoreNote.textContent = q.note;
  }

  function updateCompliance() {
    state.compliance = evaluateIcaoCompliance(
      state.framing,
      state.docPresetId,
      state.backdropId,
      state.ediffiqaScore,
    );
    renderComplianceList();
    renderAuditReadout();
  }

  function renderFramedPortrait() {
    if (!state.sourceCanvas) return;
    const doc = getDocumentPreset(state.docPresetId);
    state.framing = computePortraitFraming(
      state.primaryFace,
      state.srcW,
      state.srcH,
      doc,
      {
        autoLevel: state.autoLevel,
        manualRollDeg: state.manualRollDeg,
        zoom: state.zoom,
      },
    );

    const w = doc.workWidth;
    const h = doc.workHeight;
    state.workW = w;
    state.workH = h;

    framedCanvas.width = w;
    framedCanvas.height = h;
    stageCanvas.width = w;
    stageCanvas.height = h;

    // Fill edge background cleanly before rotating/scaling portrait so tilted edges never turn black
    framedCtx.save();
    framedCtx.fillStyle = "rgb(245 243 238)";
    framedCtx.fillRect(0, 0, w, h);
    framedCtx.translate(state.framing.targetX, state.framing.targetY);
    framedCtx.rotate(state.framing.angleRad);
    framedCtx.scale(state.framing.scale, state.framing.scale);
    framedCtx.drawImage(
      state.sourceCanvas,
      -state.framing.centerX,
      -state.framing.centerY,
    );
    framedCtx.restore();

    state.framedRgba = framedCtx.getImageData(0, 0, w, h).data;
    updateCompliance();
  }

  function clearMatteArtifacts() {
    state.saliencyU8 = null;
    state.autoTrimap = null;
    state.trimap = null;
    state.trimapUndo = [];
    state.trimapDirty = false;
    state.trimapStats = null;
    state.alphaU8 = null;
    state.hasComposite = false;
    trimapMeta.textContent = "0% Unknown";
    if (state.viewMode === "trimap" || state.viewMode === "alpha") {
      state.viewMode = "split";
    }
  }

  function onFramingGeometryChanged(clearMatte = true) {
    renderDocPresetButtons();
    if (clearMatte) {
      const hadMatte = Boolean(state.alphaU8);
      clearMatteArtifacts();
      if (hadMatte) {
        setStatus(
          "Framing geometry updated — click Process Portrait to re-solve hair matte for this crop.",
        );
      }
    }
    renderFramedPortrait();
    refreshPrintSheetPreview();
    scheduleStagePaint();
    syncControls();
  }

  function drawIcaoReticle(ctx, w, h) {
    const doc = getDocumentPreset(state.docPresetId);
    ctx.save();

    // Subtle eye-line target band (green-tinted studio guide)
    const eyeTop = doc.eyeBandMin * h;
    const eyeBot = doc.eyeBandMax * h;
    ctx.fillStyle = "rgb(21 108 50 / 0.11)";
    ctx.fillRect(0, eyeTop, w, eyeBot - eyeTop);

    // Target eye-line horizontal hairline
    ctx.strokeStyle = "rgb(21 108 50 / 0.85)";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(0, doc.targetEyeY * h);
    ctx.lineTo(w, doc.targetEyeY * h);
    ctx.stroke();

    // Vertical centerline
    ctx.strokeStyle = "rgb(63 53 232 / 0.55)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(w * 0.5, 0);
    ctx.lineTo(w * 0.5, h);
    ctx.stroke();

    // Anatomical head oval zone (crown to chin)
    const headH = doc.targetHeadHeight * h;
    const crownY = doc.targetEyeY * h - headH * 0.46;
    const chinY = doc.targetEyeY * h + headH * 0.54;
    const cx = w * 0.5;
    const cy = (crownY + chinY) * 0.5;
    const rx = headH * 0.35;
    const ry = headH * 0.5;

    ctx.strokeStyle = "rgb(63 53 232 / 0.72)";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.ellipse(cx, cy, rx, ry, 0, 0, Math.PI * 2);
    ctx.stroke();

    // Crown & chin registration ticks
    ctx.strokeStyle = "rgb(138 90 0 / 0.9)";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(cx - 28, crownY);
    ctx.lineTo(cx + 28, crownY);
    ctx.moveTo(cx - 22, chinY);
    ctx.lineTo(cx + 22, chinY);
    ctx.stroke();

    // Compact darkroom guide labels
    ctx.font = '600 11px "SF Mono", ui-monospace, Menlo, monospace';
    ctx.fillStyle = "rgb(25 24 22 / 0.85)";
    ctx.fillRect(8, eyeTop - 16, 78, 15);
    ctx.fillStyle = "rgb(249 248 244)";
    ctx.fillText("EYE LINE", 13, eyeTop - 5);

    // Draw detected YuNet 5 facial landmarks when available
    const lms = state.framing?.projected?.landmarks;
    if (Array.isArray(lms) && lms.length >= 5) {
      // Connect right eye <-> left eye
      ctx.strokeStyle = "rgb(21 108 50)";
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.moveTo(lms[0].x, lms[0].y);
      ctx.lineTo(lms[1].x, lms[1].y);
      ctx.stroke();

      for (let i = 0; i < lms.length; i++) {
        const pt = lms[i];
        ctx.fillStyle = i < 2 ? "rgb(21 108 50)" : "rgb(63 53 232)";
        ctx.strokeStyle = "rgb(255 255 255)";
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.arc(pt.x, pt.y, i < 2 ? 4 : 3.2, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
      }
    }

    ctx.restore();
  }

  function drawLoupeInset(ctx, sourceCanvas, w, h) {
    const size = Math.min(136, Math.round(Math.min(w, h) * 0.3));
    const zoom = 2.5;
    const lx = clamp(state.loupePt.x, 0.05, 0.95) * w;
    const ly = clamp(state.loupePt.y, 0.05, 0.95) * h;

    // Position loupe box in opposite corner from cursor so it never occludes what you inspect
    const boxX = lx > w * 0.5 ? 12 : w - size - 12;
    const boxY = 12;

    const srcSpan = size / zoom;
    const sx = clamp(lx - srcSpan * 0.5, 0, Math.max(0, w - srcSpan));
    const sy = clamp(ly - srcSpan * 0.5, 0, Math.max(0, h - srcSpan));

    ctx.save();
    // Target crosshair on portrait
    ctx.strokeStyle = "rgb(63 53 232)";
    ctx.lineWidth = 1.5;
    ctx.strokeRect(sx, sy, srcSpan, srcSpan);

    // Loupe frame
    ctx.fillStyle = "rgb(25 24 22)";
    ctx.fillRect(boxX - 2, boxY - 2, size + 4, size + 4);
    ctx.drawImage(sourceCanvas, sx, sy, srcSpan, srcSpan, boxX, boxY, size, size);

    ctx.strokeStyle = "rgb(255 255 255)";
    ctx.lineWidth = 1.5;
    ctx.strokeRect(boxX, boxY, size, size);

    // Label tag
    ctx.fillStyle = "rgb(25 24 22 / 0.85)";
    ctx.fillRect(boxX + 4, boxY + size - 18, 72, 14);
    ctx.fillStyle = "rgb(249 248 244)";
    ctx.font = '600 10px "SF Mono", ui-monospace, Menlo, monospace';
    ctx.fillText("2.5× LOUPE", boxX + 8, boxY + size - 8);
    ctx.restore();
  }

  function paintStageCanvas() {
    paintScheduled = false;
    if (!state.framedRgba) return;
    const w = state.workW;
    const h = state.workH;
    const hasComposite = state.hasComposite && state.alphaU8;

    stageCtx.clearRect(0, 0, w, h);

    const activeAfterCanvas = hasComposite ? mattedCanvas : framedCanvas;

    if (state.viewMode === "trimap" && state.trimap) {
      stageCtx.drawImage(trimapCanvas, 0, 0, w, h);
    } else if (state.viewMode === "alpha" && hasComposite) {
      stageCtx.drawImage(alphaCanvas, 0, 0, w, h);
    } else if (state.viewMode === "matte") {
      stageCtx.drawImage(activeAfterCanvas, 0, 0, w, h);
    } else {
      // Split Compare mode
      const splitX = Math.round((state.wipePct / 100) * w);
      stageCtx.drawImage(activeAfterCanvas, 0, 0, w, h);
      if (splitX > 0) {
        stageCtx.save();
        stageCtx.beginPath();
        stageCtx.rect(0, 0, splitX, h);
        stageCtx.clip();
        stageCtx.drawImage(framedCanvas, 0, 0, w, h);
        stageCtx.restore();
      }
      wipeLine.style.insetInlineStart = `${state.wipePct}%`;
    }

    // If user is actively using a Trimap Brush outside Trimap view, overlay translucent trimap
    if (state.tool !== "inspect" && state.trimap && state.viewMode !== "trimap") {
      stageCtx.save();
      stageCtx.globalAlpha = 0.55;
      stageCtx.drawImage(trimapCanvas, 0, 0, w, h);
      stageCtx.restore();
    }

    if (state.showReticle) {
      drawIcaoReticle(stageCtx, w, h);
    }

    if (state.showLoupe) {
      const loupeSrc = state.viewMode === "trimap" && state.trimap
        ? trimapCanvas
        : state.viewMode === "alpha" && hasComposite
        ? alphaCanvas
        : activeAfterCanvas;
      drawLoupeInset(stageCtx, loupeSrc, w, h);
    }
  }

  function scheduleStagePaint() {
    if (paintScheduled) return;
    paintScheduled = true;
    globalThis.requestAnimationFrame(paintStageCanvas);
  }

  function getActiveTileSourceCanvas() {
    return state.hasComposite && state.alphaU8 ? mattedCanvas : framedCanvas;
  }

  function refreshPrintSheetPreview() {
    if (!state.framedRgba) return;
    const doc = getDocumentPreset(state.docPresetId);
    const swatch = getBackdropSwatch(state.backdropId);
    const layout = computePrintSheetLayout(doc);
    sheetSummaryMeta.textContent =
      `${layout.tileCount}-up · 4×6" @ 300 DPI (${layout.sheetW}×${layout.sheetH} px)`;
    sheetDialogSub.textContent =
      `${layout.tileCount} × ${doc.label} tiles (${layout.tileW}×${layout.tileH} px each) on 4×6" photo sheet with precision corner cut guides.`;

    // Render scaled mini contact-sheet preview
    const miniW = sheetThumbCanvas.width;
    const miniH = sheetThumbCanvas.height;
    sheetThumbCtx.save();
    sheetThumbCtx.scale(miniW / layout.sheetW, miniH / layout.sheetH);
    renderPrintSheet(sheetThumbCtx, getActiveTileSourceCanvas(), doc, {
      backdropLabel: swatch.label,
    });
    sheetThumbCtx.restore();

    if (printSheetDialog.open) {
      renderModalSheetPreview();
    }
  }

  function renderModalSheetPreview() {
    if (!state.framedRgba) return;
    const doc = getDocumentPreset(state.docPresetId);
    const swatch = getBackdropSwatch(state.backdropId);
    const mw = sheetModalCanvas.width;
    const mh = sheetModalCanvas.height;
    sheetModalCtx.save();
    sheetModalCtx.setTransform(1, 0, 0, 1, 0, 0);
    sheetModalCtx.scale(mw / PRINT_SHEET_WIDTH_PX, mh / PRINT_SHEET_HEIGHT_PX);
    renderPrintSheet(sheetModalCtx, getActiveTileSourceCanvas(), doc, {
      backdropLabel: swatch.label,
    });
    sheetModalCtx.restore();
  }

  function renderTrimapOverlayCanvas() {
    if (!state.framedRgba || !state.trimap) return;
    const w = state.workW;
    const h = state.workH;
    trimapCanvas.width = w;
    trimapCanvas.height = h;
    const vis = buildTrimapVisualRgba(state.framedRgba, state.trimap, w, h);
    trimapCtx.putImageData(new ImageData(vis, w, h), 0, 0);
    state.trimapStats = summarizeTrimap(state.trimap);
    trimapMeta.textContent =
      `${state.trimapStats.unknownPct}% Hair · ${state.trimapStats.fgPct}% FG`;
  }

  async function runOffThreadComposite() {
    if (!state.framedRgba || !state.alphaU8) return;
    if (compositePending) {
      // Latest state wins on next microtask
      return;
    }
    compositePending = true;
    const myEpoch = ++state.compositeEpoch;
    try {
      const srcCopy = new Uint8ClampedArray(state.framedRgba);
      const alphaCopy = new Uint8Array(state.alphaU8);
      const trimapCopy = state.trimap ? new Uint8Array(state.trimap) : null;
      const transfer = [srcCopy.buffer, alphaCopy.buffer];
      if (trimapCopy) transfer.push(trimapCopy.buffer);

      const res = await trimapClient.request(
        {
          type: "composite",
          width: state.workW,
          height: state.workH,
          sourceRgba: srcCopy,
          alphaU8: alphaCopy,
          trimap: trimapCopy,
          backdropId: state.backdropId,
          featherPx: state.featherPx,
        },
        transfer,
      );
      if (myEpoch !== state.compositeEpoch) return;

      const w = res.width;
      const h = res.height;
      mattedCanvas.width = w;
      mattedCanvas.height = h;
      mattedCtx.putImageData(new ImageData(res.displayRgba, w, h), 0, 0);

      transparentCanvas.width = w;
      transparentCanvas.height = h;
      transparentCtx.putImageData(new ImageData(res.transparentRgba, w, h), 0, 0);

      alphaCanvas.width = w;
      alphaCanvas.height = h;
      alphaCtx.putImageData(new ImageData(res.alphaVisRgba, w, h), 0, 0);

      if (res.trimapVisRgba) {
        trimapCanvas.width = w;
        trimapCanvas.height = h;
        trimapCtx.putImageData(new ImageData(res.trimapVisRgba, w, h), 0, 0);
      }

      state.hasComposite = true;
      refreshPrintSheetPreview();
      scheduleStagePaint();
      syncControls();
    } catch (err) {
      if (!isDisposedError(err)) {
        setStatus(`Compositing error: ${String(err?.message || err)}`, "err");
      }
    } finally {
      compositePending = false;
    }
  }

  async function rebuildTrimapFromCachedSaliency() {
    if (!state.saliencyU8 || !state.framedRgba) return;
    const myEpoch = state.sceneEpoch;
    try {
      const salCopy = new Uint8Array(state.saliencyU8);
      const res = await trimapClient.request(
        {
          type: "rebuild-trimap",
          width: state.workW,
          height: state.workH,
          saliencyU8: salCopy,
          threshold: DEFAULT_SALIENCY_THRESHOLD,
          unknownBandPx: state.unknownBandPx,
          hairCrownBoost: 1.25,
        },
        [salCopy.buffer],
      );
      if (myEpoch !== state.sceneEpoch) return;
      state.autoTrimap = new Uint8Array(res.trimap);
      state.trimap = new Uint8Array(res.trimap);
      state.trimapUndo = [];
      state.trimapDirty = true;
      state.diagnostics.trimapMs = res.ms || 0;
      renderTrimapOverlayCanvas();
      scheduleStagePaint();
      syncControls();
      setStatus(
        `Updated Unknown hair band (${state.unknownBandPx} px, ${state.trimapStats.unknownPct}% Unknown) in ${res.ms} ms. Click Re-Solve Hair Matte to re-run ViTMatte.`,
      );
    } catch (err) {
      if (!isDisposedError(err)) {
        setStatus(`Trimap update failed: ${String(err?.message || err)}`, "err");
      }
    }
  }

  // ── Loading Presets & Local Files ──────────────────────────────────────────

  function setPortraitFromCanvas(canvas, { presetId, portraitName, attribution }) {
    state.sceneEpoch += 1;
    state.presetId = presetId;
    state.portraitName = portraitName;
    state.attribution = attribution;
    state.sourceCanvas = canvas;
    state.srcW = canvas.width;
    state.srcH = canvas.height;
    state.faces = [];
    state.primaryFace = null;
    state.ediffiqaScore = null;
    state.manualRollDeg = 0;
    state.zoom = 1.0;
    rollInput.value = "0";
    rollOut.textContent = "0.0°";
    zoomInput.value = "100";
    zoomOut.textContent = "100%";
    state.diagnostics = {
      yunetMs: 0,
      ediffiqaMs: 0,
      u2netMs: 0,
      trimapMs: 0,
      vitmatteMs: 0,
      nanCount: 0,
    };
    clearMatteArtifacts();

    plateCredit.textContent = `Photo: ${attribution}`;
    renderPlateButtons();
    renderFramedPortrait();
    refreshPrintSheetPreview();
    scheduleStagePaint();
    syncControls();
  }

  async function loadPresetPortrait(preset) {
    setStatus(`Loading ${preset.label}…`);
    try {
      let img;
      try {
        img = await loadImageElement(preset.src);
      } catch {
        img = await loadImageElement(preset.fallbackSrc);
      }
      const off = dom.createElement("canvas");
      off.width = img.naturalWidth || img.width;
      off.height = img.naturalHeight || img.height;
      off.getContext("2d").drawImage(img, 0, 0);
      setPortraitFromCanvas(off, {
        presetId: preset.id,
        portraitName: preset.label,
        attribution: preset.attribution,
      });
      setStatus(
        `${preset.label} (${off.width}×${off.height}) loaded locally. Click ${formatCoreDownloadLabel()} to run eye leveling, trimap synthesis, and ViTMatte hair matting.`,
      );
    } catch (err) {
      setStatus(`Failed to load sample portrait: ${String(err?.message || err)}`, "err");
    }
  }

  async function loadUploadedFile(file) {
    if (!file) return;
    if (file.size > MAX_UPLOAD_BYTES) {
      setStatus("Image exceeds the 25 MB browser safety limit. Choose a smaller portrait.", "err");
      return;
    }
    const isImg = (file.type && file.type.startsWith("image/")) ||
      /\.(png|jpe?g|webp|avif|bmp)$/i.test(file.name || "");
    if (!isImg) {
      setStatus("Please select a valid local image file (PNG, JPEG, WebP, or AVIF).", "err");
      return;
    }
    const url = URL.createObjectURL(file);
    try {
      const img = await loadImageElement(url);
      const off = dom.createElement("canvas");
      off.width = img.naturalWidth || img.width;
      off.height = img.naturalHeight || img.height;
      off.getContext("2d").drawImage(img, 0, 0);
      setPortraitFromCanvas(off, {
        presetId: "",
        portraitName: file.name || "Local Portrait",
        attribution: "Local device photo (zero bytes uploaded)",
      });
      setStatus(
        `Opened ${
          file.name || "local portrait"
        } (${off.width}×${off.height}). Click ${formatCoreDownloadLabel()} to process.`,
      );
    } catch (err) {
      setStatus(`Could not read portrait file: ${String(err?.message || err)}`, "err");
    } finally {
      URL.revokeObjectURL(url);
    }
  }

  // ── Chained Multi-Model Pipeline (YuNet -> optional eDifFIQA -> U-2-Netp -> ViTMatte) ──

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

  async function ensureCoreModelsReady() {
    if (state.ready.yunet && state.ready.u2netp && state.ready.vitmatte) return true;
    if (!studioPack) return false;
    setStatus(
      `Downloading & initialising local CPU WASM models (~${BASE_PACK_SIZE_MB.toFixed(1)} MB)…`,
    );
    setProgress(null, 100, true);
    await waitUntilNotChecking(studioPack);
    if (state.ready.yunet && state.ready.u2netp && state.ready.vitmatte) return true;

    const unsub = studioPack.subscribe?.((snap) => {
      if (!snap || !state.busy) return;
      if (Number.isFinite(snap.overallPct) && snap.overallPct > 0) {
        setProgress(Math.round(snap.overallPct * 0.7), 100, true);
      }
      if (snap.statusText && snap.state === "busy") {
        setStatus(snap.statusText);
      }
    }) || (() => {});
    try {
      await studioPack.triggerPrimaryAction();
    } finally {
      unsub();
    }
    return state.ready.yunet && state.ready.u2netp && state.ready.vitmatte;
  }

  async function ensureAuditModelReady() {
    if (state.ready.ediffiqa) return true;
    if (!ediffiqaLoader) return false;
    setStatus(
      `Downloading optional Stage 1b eDifFIQA biometric audit (+${
        EDIFFIQA_BINARY_SIZE_MB.toFixed(1)
      } MB)…`,
    );
    setProgress(null, 100, true);
    await waitUntilNotChecking(ediffiqaLoader);
    if (state.ready.ediffiqa) return true;
    await ediffiqaLoader.triggerPrimaryAction();
    return state.ready.ediffiqa;
  }

  async function runStage1YuNet(myEpoch) {
    const layout = computeYuNetInputLayout(state.srcW, state.srcH, 640);
    const tmp = dom.createElement("canvas");
    tmp.width = layout.scaledW;
    tmp.height = layout.scaledH;
    tmp.getContext("2d").drawImage(state.sourceCanvas, 0, 0, layout.scaledW, layout.scaledH);
    const rgba = tmp.getContext("2d").getImageData(0, 0, layout.scaledW, layout.scaledH).data;
    const rgbaCopy = new Uint8ClampedArray(rgba);

    const det = await yunetClient.request(
      {
        type: "detect",
        rgba: rgbaCopy,
        scaledW: layout.scaledW,
        scaledH: layout.scaledH,
        padW: layout.padW,
        padH: layout.padH,
        origW: layout.origW,
        origH: layout.origH,
        scaleX: layout.scaleX,
        scaleY: layout.scaleY,
        scoreThreshold: 0.45,
        nmsThreshold: 0.3,
      },
      [rgbaCopy.buffer],
    );
    if (myEpoch !== state.sceneEpoch) return null;

    state.faces = det.faces || [];
    state.primaryFace = selectPrimaryFace(state.faces, state.srcW, state.srcH);
    state.diagnostics.yunetMs = det.ms || 0;
    renderFramedPortrait();
    scheduleStagePaint();
    return state.primaryFace;
  }

  async function runStage1bBiometricAudit(myEpoch) {
    if (!state.primaryFace) return null;
    const xform = computeAlignedFaceCropTransform(state.primaryFace, EDIFFIQA_INPUT_SIZE);
    const cropCanvas = dom.createElement("canvas");
    cropCanvas.width = xform.outputSize;
    cropCanvas.height = xform.outputSize;
    const cctx = cropCanvas.getContext("2d");
    cctx.fillStyle = "rgb(245 243 238)";
    cctx.fillRect(0, 0, xform.outputSize, xform.outputSize);
    cctx.translate(xform.targetX, xform.targetY);
    cctx.rotate(xform.angleRad);
    cctx.scale(xform.scale, xform.scale);
    cctx.drawImage(state.sourceCanvas, -xform.centerX, -xform.centerY);

    const cropData = cctx.getImageData(0, 0, xform.outputSize, xform.outputSize).data;
    const cropCopy = new Uint8ClampedArray(cropData);
    const res = await ediffiqaClient.request(
      { type: "assess", crop: cropCopy },
      [cropCopy.buffer],
    );
    if (myEpoch !== state.sceneEpoch) return null;

    state.ediffiqaScore = Number(res.score);
    state.diagnostics.ediffiqaMs = res.ms || 0;
    updateCompliance();
    syncControls();
    return state.ediffiqaScore;
  }

  async function runStage2U2NetAndTrimap(myEpoch) {
    const layout = computeU2NetLayout(state.workW, state.workH, U2NETP_INPUT_SIZE);
    const letterCanvas = dom.createElement("canvas");
    letterCanvas.width = layout.targetSize;
    letterCanvas.height = layout.targetSize;
    const lctx = letterCanvas.getContext("2d");
    lctx.fillStyle = "rgb(0 0 0)";
    lctx.fillRect(0, 0, layout.targetSize, layout.targetSize);
    lctx.drawImage(framedCanvas, 0, 0, layout.drawW, layout.drawH);

    const letterData = lctx.getImageData(0, 0, layout.targetSize, layout.targetSize).data;
    const letterCopy = new Uint8ClampedArray(letterData);

    const seg = await u2netClient.request(
      {
        type: "segment",
        rgba: letterCopy,
        width: layout.targetSize,
        height: layout.targetSize,
        includeStages: false,
      },
      [letterCopy.buffer],
    );
    if (myEpoch !== state.sceneEpoch) return false;
    state.diagnostics.u2netMs = seg.inferMs || 0;
    state.diagnostics.nanCount += seg.nanCount || 0;

    const mask320 = seg.mask instanceof Float32Array ? seg.mask : new Float32Array(seg.mask);
    const tri = await trimapClient.request(
      {
        type: "build-trimap",
        mask320,
        maskSide: layout.targetSize,
        drawW: layout.drawW,
        drawH: layout.drawH,
        width: state.workW,
        height: state.workH,
        threshold: DEFAULT_SALIENCY_THRESHOLD,
        unknownBandPx: state.unknownBandPx,
        hairCrownBoost: 1.25,
      },
      [mask320.buffer],
    );
    if (myEpoch !== state.sceneEpoch) return false;

    state.saliencyU8 = new Uint8Array(tri.saliencyU8);
    state.autoTrimap = new Uint8Array(tri.trimap);
    state.trimap = new Uint8Array(tri.trimap);
    state.trimapUndo = [];
    state.trimapDirty = false;
    state.diagnostics.trimapMs = tri.ms || 0;
    renderTrimapOverlayCanvas();
    return true;
  }

  async function runStage3ViTMatte(myEpoch) {
    if (!state.framedRgba || !state.trimap) return false;
    const rgb = rgbaToRgbUint8(state.framedRgba, state.workW, state.workH);
    const trimapCopy = new Uint8Array(state.trimap);

    const matte = await vitmatteClient.request(
      {
        type: "matte",
        width: state.workW,
        height: state.workH,
        rgb,
        trimap: trimapCopy,
      },
      [rgb.buffer, trimapCopy.buffer],
    );
    if (myEpoch !== state.sceneEpoch) return false;

    if (matte.cutout && typeof matte.cutout.close === "function") {
      try {
        matte.cutout.close();
      } catch {
        // Ignore ImageBitmap close error.
      }
    }

    state.alphaU8 = new Uint8Array(matte.alpha);
    state.trimapDirty = false;
    state.diagnostics.vitmatteMs = matte.inferMs || 0;
    state.diagnostics.nanCount += matte.nanCount || 0;

    await runOffThreadComposite();
    return true;
  }

  async function runFullPortraitPipeline() {
    if (!state.sourceCanvas || state.busy) return;
    state.busy = true;
    syncControls();
    const myEpoch = state.sceneEpoch;

    try {
      const coreOk = await ensureCoreModelsReady();
      if (!coreOk || myEpoch !== state.sceneEpoch) return;

      if (state.auditEnabled && !state.ready.ediffiqa) {
        await ensureAuditModelReady();
        if (myEpoch !== state.sceneEpoch) return;
      }

      state.diagnostics.nanCount = 0;

      // Stage 1: YuNet 5-landmark face detection & eye-line roll leveling
      setProgress(15, 100, true);
      setStatus("Step 1/3 · Detecting face & 5 landmarks for eye-line leveling (YuNet 0.23 MB)…");
      await runStage1YuNet(myEpoch);
      if (myEpoch !== state.sceneEpoch) return;
      await yieldToMain();

      // Optional Stage 1b: eDifFIQA biometric quality score
      if (
        (state.auditEnabled || state.ready.ediffiqa) && state.primaryFace && state.ready.ediffiqa
      ) {
        setProgress(30, 100, true);
        setStatus("Step 1b · Scoring aligned 112×112 biometric quality (eDifFIQA 7.27 MB)…");
        await runStage1bBiometricAudit(myEpoch);
        if (myEpoch !== state.sceneEpoch) return;
        await yieldToMain();
      }

      // Stage 2: U-2-Netp portrait saliency + off-thread Euclidean Distance Transform trimap
      setProgress(52, 100, true);
      setStatus(
        "Step 2/3 · Computing coarse portrait saliency & Euclidean trimap (U-2-Netp 4.57 MB)…",
      );
      const ok2 = await runStage2U2NetAndTrimap(myEpoch);
      if (!ok2 || myEpoch !== state.sceneEpoch) return;
      await yieldToMain();

      // Stage 3: ViTMatte-Small 4-channel hair-strand alpha matte
      setProgress(78, 100, true);
      setStatus(
        "Step 3/3 · Solving fine hair-strand 8-bit alpha matte (ViTMatte-Small 27.50 MB q8)…",
      );
      const ok3 = await runStage3ViTMatte(myEpoch);
      if (!ok3 || myEpoch !== state.sceneEpoch) return;

      setProgress(100, 100, true);
      const totalMs = Math.round(
        state.diagnostics.yunetMs +
          state.diagnostics.ediffiqaMs +
          state.diagnostics.u2netMs +
          state.diagnostics.trimapMs +
          state.diagnostics.vitmatteMs,
      );
      const faceNote = state.primaryFace
        ? `Eye roll leveled ${state.framing.detectedRollDeg.toFixed(1)}° → ${
          state.framing.residualRollDeg.toFixed(1)
        }°`
        : "No face detected — centered framing applied";
      setStatus(
        `Portrait matted in ${totalMs} ms (${faceNote}; ${
          state.trimapStats?.unknownPct ?? 0
        }% hair-edge band). Drag Split compare, brush trimap strokes, or export 4×6" sheet.`,
        "ok",
      );
    } catch (err) {
      if (!isDisposedError(err)) {
        setStatus(`Portrait processing failed: ${String(err?.message || err)}`, "err");
      }
    } finally {
      state.busy = false;
      setProgress(0, 100, false);
      syncControls();
    }
  }

  async function runStandaloneBiometricAudit() {
    if (!state.sourceCanvas || state.busy || state.auditing) return;
    state.auditing = true;
    state.auditEnabled = true;
    enableAuditCheck.checked = true;
    syncControls();
    const myEpoch = state.sceneEpoch;

    try {
      if (!state.ready.yunet && yunetLoader) {
        setStatus("Downloading YuNet 0.23 MB to align face crop for biometric audit…");
        setProgress(null, 100, true);
        await waitUntilNotChecking(yunetLoader);
        if (!state.ready.yunet) {
          await yunetLoader.triggerPrimaryAction();
        }
      }
      if (!state.ready.yunet || myEpoch !== state.sceneEpoch) return;

      const auditOk = await ensureAuditModelReady();
      if (!auditOk || myEpoch !== state.sceneEpoch) return;

      if (!state.primaryFace) {
        setProgress(45, 100, true);
        setStatus("Detecting facial landmarks with YuNet…");
        await runStage1YuNet(myEpoch);
      }
      if (myEpoch !== state.sceneEpoch) return;

      if (!state.primaryFace) {
        setStatus("No face detected in this photo for eDifFIQA biometric scoring.", "err");
        return;
      }

      setProgress(80, 100, true);
      setStatus("Running Stage 1b eDifFIQA biometric lighting & sharpness audit…");
      const score = await runStage1bBiometricAudit(myEpoch);
      if (myEpoch !== state.sceneEpoch || !Number.isFinite(score)) return;
      const q = classifyBiometricQuality(score);
      setStatus(
        `eDifFIQA biometric audit complete in ${state.diagnostics.ediffiqaMs} ms: ${
          score.toFixed(3)
        } (${q.tier}).`,
        "ok",
      );
    } catch (err) {
      if (!isDisposedError(err)) {
        setStatus(`Biometric audit failed: ${String(err?.message || err)}`, "err");
      }
    } finally {
      state.auditing = false;
      setProgress(0, 100, false);
      syncControls();
    }
  }

  async function runTrimapRefinementSolve() {
    if (!state.sourceCanvas || state.busy || state.solvingMatte) return;
    if (!state.trimap || !state.ready.vitmatte) {
      await runFullPortraitPipeline();
      return;
    }
    state.solvingMatte = true;
    syncControls();
    const myEpoch = state.sceneEpoch;
    try {
      setProgress(60, 100, true);
      setStatus("Re-solving Stage 3 ViTMatte hair-strand alpha from refined trimap…");
      await yieldToMain();
      const ok = await runStage3ViTMatte(myEpoch);
      if (!ok || myEpoch !== state.sceneEpoch) return;
      setStatus(
        `Hair-strand matte re-solved in ${state.diagnostics.vitmatteMs} ms (${state.diagnostics.nanCount} NaN).`,
        "ok",
      );
    } catch (err) {
      if (!isDisposedError(err)) {
        setStatus(`Hair matte re-solve failed: ${String(err?.message || err)}`, "err");
      }
    } finally {
      state.solvingMatte = false;
      setProgress(0, 100, false);
      syncControls();
    }
  }

  // ── Real File, Clipboard & 4x6" Print-Sheet Exports ────────────────────────

  function buildScaledExportCanvas(sourceCanvas) {
    const doc = getDocumentPreset(state.docPresetId);
    const out = dom.createElement("canvas");
    out.width = doc.exportWidth;
    out.height = doc.exportHeight;
    out.getContext("2d").drawImage(sourceCanvas, 0, 0, out.width, out.height);
    return { canvas: out, doc };
  }

  async function exportTransparentPng() {
    if (!state.hasComposite || !state.alphaU8) return;
    try {
      await yieldToMain();
      const { canvas, doc } = buildScaledExportCanvas(transparentCanvas);
      const blob = await canvasToBlob(canvas, "image/png");
      const fname = `portrait-studio-${doc.id}-transparent.png`;
      triggerBlobDownload(blob, fname);
      setStatus(`Exported ${fname} (${doc.exportWidth}×${doc.exportHeight} RGBA PNG).`, "ok");
    } catch (err) {
      setStatus(`Transparent PNG export failed: ${String(err?.message || err)}`, "err");
    }
  }

  async function exportBackdropWebp() {
    if (!state.framedRgba) return;
    try {
      await yieldToMain();
      const { canvas, doc } = buildScaledExportCanvas(getActiveTileSourceCanvas());
      const swatch = getBackdropSwatch(state.backdropId);
      let blob = null;
      let ext = "webp";
      try {
        blob = await canvasToBlob(canvas, "image/webp", 0.94);
        if (blob.type !== "image/webp") ext = "png";
      } catch {
        blob = await canvasToBlob(canvas, "image/png");
        ext = "png";
      }
      const fname = `portrait-studio-${doc.id}-${swatch.id}.${ext}`;
      triggerBlobDownload(blob, fname);
      setStatus(`Exported ${fname} (${doc.exportWidth}×${doc.exportHeight}).`, "ok");
    } catch (err) {
      setStatus(`Backdrop export failed: ${String(err?.message || err)}`, "err");
    }
  }

  async function copyPortraitPngToClipboard() {
    if (!state.framedRgba) return;
    const ClipboardItemCtor = globalThis.ClipboardItem;
    if (
      !navigator.clipboard || typeof navigator.clipboard.write !== "function" ||
      typeof ClipboardItemCtor === "undefined"
    ) {
      setStatus(
        "Clipboard image write is not supported in this browser — use Backdrop WebP or Transparent PNG download.",
        "err",
      );
      return;
    }
    try {
      await yieldToMain();
      const src = state.backdropId === "alpha" && state.hasComposite
        ? transparentCanvas
        : getActiveTileSourceCanvas();
      const { canvas, doc } = buildScaledExportCanvas(src);
      const blob = await canvasToBlob(canvas, "image/png");
      await navigator.clipboard.write([new ClipboardItemCtor({ "image/png": blob })]);
      setStatus(`Copied ${doc.exportWidth}×${doc.exportHeight} portrait PNG to clipboard.`, "ok");
    } catch (err) {
      setStatus(
        `Clipboard copy unavailable (${String(err?.message || err)}) — use file download instead.`,
        "err",
      );
    }
  }

  async function exportPrintSheetPng() {
    if (!state.framedRgba) return;
    try {
      setStatus('Rasterizing 4×6" 300 DPI multi-tile cut-guide sheet (1200×1800 px)…');
      await yieldToMain();
      const doc = getDocumentPreset(state.docPresetId);
      const swatch = getBackdropSwatch(state.backdropId);
      const sheetCanvas = dom.createElement("canvas");
      sheetCanvas.width = PRINT_SHEET_WIDTH_PX;
      sheetCanvas.height = PRINT_SHEET_HEIGHT_PX;
      const sctx = sheetCanvas.getContext("2d");
      const layout = renderPrintSheet(sctx, getActiveTileSourceCanvas(), doc, {
        backdropLabel: swatch.label,
      });
      await yieldToMain();
      const blob = await canvasToBlob(sheetCanvas, "image/png");
      const fname = `portrait-studio-4x6-300dpi-${doc.id}.png`;
      triggerBlobDownload(blob, fname);
      setStatus(
        `Exported ${fname} (${layout.sheetW}×${layout.sheetH} px @ 300 DPI, ${layout.tileCount}-up cut guides).`,
        "ok",
      );
    } catch (err) {
      setStatus(`4×6" print sheet export failed: ${String(err?.message || err)}`, "err");
    }
  }

  // ── Pointer & Keyboard Canvas Interactions (Split Wipe, Hair Brush, 2.5× Loupe) ──

  function pointerToCanvasCoords(e) {
    const rect = stageCanvas.getBoundingClientRect();
    const rx = rect.width > 0 ? clamp((e.clientX - rect.left) / rect.width, 0, 1) : 0.5;
    const ry = rect.height > 0 ? clamp((e.clientY - rect.top) / rect.height, 0, 1) : 0.5;
    return {
      rx,
      ry,
      x: rx * state.workW,
      y: ry * state.workH,
    };
  }

  function activeBrushValue() {
    if (state.tool === "fg") return TRIMAP_FG;
    if (state.tool === "bg") return TRIMAP_BG;
    return TRIMAP_UNKNOWN;
  }

  function applyBrushSegment(p0, p1) {
    if (!state.trimap) return;
    const changed = paintTrimapStroke(
      state.trimap,
      state.workW,
      state.workH,
      p0.x,
      p0.y,
      p1.x,
      p1.y,
      state.brushRadiusPx,
      activeBrushValue(),
    );
    if (changed > 0) {
      state.trimapDirty = true;
      renderTrimapOverlayCanvas();
      scheduleStagePaint();
      syncControls();
    }
  }

  canvasBox.addEventListener("pointerdown", (e) => {
    const pt = pointerToCanvasCoords(e);
    state.loupePt = { x: pt.rx, y: pt.ry };

    if (state.tool !== "inspect") {
      if (!state.trimap) {
        setStatus(
          "Run Process Portrait first to synthesize the editable trimap before brushing.",
          "err",
        );
        return;
      }
      pointerMode = "paint";
      // Save undo snapshot (capped at 20 steps)
      state.trimapUndo.push(new Uint8Array(state.trimap));
      if (state.trimapUndo.length > 20) state.trimapUndo.shift();
      lastBrushPt = pt;
      applyBrushSegment(pt, pt);
      canvasBox.setPointerCapture?.(e.pointerId);
      return;
    }

    if (state.viewMode === "split") {
      pointerMode = "wipe";
      state.wipePct = Math.round(pt.rx * 100);
      wipeRange.value = String(state.wipePct);
      wipeOutput.textContent = `${state.wipePct}%`;
      scheduleStagePaint();
      canvasBox.setPointerCapture?.(e.pointerId);
    } else if (state.showLoupe) {
      scheduleStagePaint();
    }
  });

  canvasBox.addEventListener("pointermove", (e) => {
    const pt = pointerToCanvasCoords(e);
    if (state.showLoupe) {
      state.loupePt = { x: pt.rx, y: pt.ry };
      scheduleStagePaint();
    }
    if (pointerMode === "wipe") {
      state.wipePct = Math.round(pt.rx * 100);
      wipeRange.value = String(state.wipePct);
      wipeOutput.textContent = `${state.wipePct}%`;
      scheduleStagePaint();
    } else if (pointerMode === "paint" && lastBrushPt) {
      applyBrushSegment(lastBrushPt, pt);
      lastBrushPt = pt;
    }
  });

  function endPointerInteraction(e) {
    if (pointerMode && canvasBox.hasPointerCapture?.(e.pointerId)) {
      canvasBox.releasePointerCapture(e.pointerId);
    }
    if (pointerMode === "paint" && state.trimapDirty) {
      setStatus(
        "Trimap stroke painted — click Re-Solve Hair Matte to refine hair alpha with ViTMatte.",
      );
    }
    pointerMode = null;
    lastBrushPt = null;
  }
  canvasBox.addEventListener("pointerup", endPointerInteraction);
  canvasBox.addEventListener("pointercancel", endPointerInteraction);

  stageCanvas.addEventListener("keydown", (e) => {
    if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
      e.preventDefault();
      const delta = e.shiftKey ? 10 : 3;
      if (state.viewMode === "split" && state.tool === "inspect") {
        state.wipePct = clamp(state.wipePct + (e.key === "ArrowRight" ? delta : -delta), 0, 100);
        wipeRange.value = String(state.wipePct);
        wipeOutput.textContent = `${state.wipePct}%`;
        scheduleStagePaint();
      } else {
        state.loupePt.x = clamp(
          state.loupePt.x + (e.key === "ArrowRight" ? 0.04 : -0.04),
          0.05,
          0.95,
        );
        scheduleStagePaint();
      }
    } else if (e.key === "ArrowUp" || e.key === "ArrowDown") {
      e.preventDefault();
      state.loupePt.y = clamp(state.loupePt.y + (e.key === "ArrowDown" ? 0.04 : -0.04), 0.05, 0.95);
      scheduleStagePaint();
    } else if ((e.key === "Enter" || e.key === " ") && state.tool !== "inspect" && state.trimap) {
      e.preventDefault();
      state.trimapUndo.push(new Uint8Array(state.trimap));
      if (state.trimapUndo.length > 20) state.trimapUndo.shift();
      const pt = { x: state.loupePt.x * state.workW, y: state.loupePt.y * state.workH };
      applyBrushSegment(pt, pt);
    }
  });

  // ── UI Control Event Wiring ────────────────────────────────────────────────

  processPortraitBtn.addEventListener("click", () => {
    void runFullPortraitPipeline();
  });

  runAuditBtn.addEventListener("click", () => {
    void runStandaloneBiometricAudit();
  });

  enableAuditCheck.addEventListener("change", () => {
    state.auditEnabled = enableAuditCheck.checked;
    renderAuditReadout();
    syncControls();
  });

  for (const btn of viewModeGroup.querySelectorAll("[data-view]")) {
    btn.addEventListener("click", () => {
      if (btn.disabled) return;
      state.viewMode = btn.dataset.view;
      scheduleStagePaint();
      syncControls();
    });
  }

  for (const btn of brushToolGroup.querySelectorAll("[data-tool]")) {
    btn.addEventListener("click", () => {
      state.tool = btn.dataset.tool;
      if (state.tool !== "inspect" && state.trimap && state.viewMode === "matte") {
        state.viewMode = "trimap";
      }
      scheduleStagePaint();
      syncControls();
    });
  }

  reticleToggleBtn.addEventListener("click", () => {
    state.showReticle = !state.showReticle;
    scheduleStagePaint();
    syncControls();
  });

  loupeToggleBtn.addEventListener("click", () => {
    state.showLoupe = !state.showLoupe;
    scheduleStagePaint();
    syncControls();
  });

  wipeRange.addEventListener("input", () => {
    state.wipePct = Number(wipeRange.value);
    wipeOutput.textContent = `${state.wipePct}%`;
    scheduleStagePaint();
  });

  autoLevelCheck.addEventListener("change", () => {
    state.autoLevel = autoLevelCheck.checked;
    onFramingGeometryChanged(true);
  });

  rollInput.addEventListener("input", () => {
    state.manualRollDeg = Number(rollInput.value);
    rollOut.textContent = `${state.manualRollDeg > 0 ? "+" : ""}${state.manualRollDeg.toFixed(1)}°`;
    onFramingGeometryChanged(true);
  });

  zoomInput.addEventListener("input", () => {
    const pct = Number(zoomInput.value);
    state.zoom = pct / 100;
    zoomOut.textContent = `${pct}%`;
    onFramingGeometryChanged(true);
  });

  brushSizeInput.addEventListener("input", () => {
    state.brushRadiusPx = Number(brushSizeInput.value);
    brushSizeOut.textContent = `${state.brushRadiusPx} px`;
    syncControls();
  });

  unknownBandInput.addEventListener("input", () => {
    state.unknownBandPx = Number(unknownBandInput.value);
    unknownBandOut.textContent = `${state.unknownBandPx} px`;
    if (state.saliencyU8) {
      clearTimeout(trimapRebuildTimer);
      trimapRebuildTimer = setTimeout(() => {
        void rebuildTrimapFromCachedSaliency();
      }, 90);
    }
  });

  featherInput.addEventListener("input", () => {
    state.featherPx = Number(featherInput.value);
    featherOut.textContent = `${state.featherPx} px`;
    if (state.alphaU8) {
      void runOffThreadComposite();
    }
  });

  undoTrimapBtn.addEventListener("click", () => {
    if (!state.trimapUndo.length) return;
    state.trimap = state.trimapUndo.pop();
    state.trimapDirty = true;
    renderTrimapOverlayCanvas();
    scheduleStagePaint();
    syncControls();
    setStatus("Undid last trimap brush stroke.");
  });

  resetTrimapBtn.addEventListener("click", () => {
    if (!state.autoTrimap) return;
    state.trimap = new Uint8Array(state.autoTrimap);
    state.trimapUndo = [];
    state.trimapDirty = true;
    renderTrimapOverlayCanvas();
    scheduleStagePaint();
    syncControls();
    setStatus("Restored automatic U-2-Netp Euclidean trimap.");
  });

  resolveMatteBtn.addEventListener("click", () => {
    void runTrimapRefinementSolve();
  });

  exportAlphaPngBtn.addEventListener("click", () => {
    void exportTransparentPng();
  });
  exportBackdropWebpBtn.addEventListener("click", () => {
    void exportBackdropWebp();
  });
  copyPngBtn.addEventListener("click", () => {
    void copyPortraitPngToClipboard();
  });
  exportSheetPngBtn.addEventListener("click", () => {
    void exportPrintSheetPng();
  });
  sheetDialogDownloadBtn.addEventListener("click", () => {
    void exportPrintSheetPng();
  });

  // Declarative <dialog id="printSheetDialog" closedby="any"> + progressive fallback
  function openSheetModal() {
    renderModalSheetPreview();
    if (!printSheetDialog.open && typeof printSheetDialog.showModal === "function") {
      printSheetDialog.showModal();
    }
  }
  previewSheetBtn.addEventListener("click", openSheetModal);
  sheetThumbTrigger.addEventListener("click", openSheetModal);
  sheetDialogCloseBtn.addEventListener("click", () => {
    if (printSheetDialog.open) printSheetDialog.close();
  });
  sheetDialogDoneBtn.addEventListener("click", () => {
    if (printSheetDialog.open) printSheetDialog.close();
  });
  printSheetDialog.addEventListener("click", (e) => {
    if (e.target === printSheetDialog && printSheetDialog.open) {
      printSheetDialog.close();
    }
  });

  // Local file upload, drag-and-drop (no stopPropagation), paste, and PWA file_handlers
  let dragDepth = 0;
  function clearDropHover() {
    dragDepth = 0;
    delete workspaceFrame.dataset.dropHover;
  }

  photoFileInput.addEventListener("change", () => {
    clearDropHover();
    const file = photoFileInput.files?.[0];
    if (file) void loadUploadedFile(file);
    photoFileInput.value = "";
  });

  workspaceFrame.addEventListener("dragenter", (e) => {
    if (e.dataTransfer?.types?.includes("Files")) {
      e.preventDefault();
      dragDepth += 1;
      workspaceFrame.dataset.dropHover = "true";
    }
  });
  workspaceFrame.addEventListener("dragover", (e) => {
    if (e.dataTransfer?.types?.includes("Files")) {
      e.preventDefault();
    }
  });
  workspaceFrame.addEventListener("dragleave", () => {
    dragDepth = Math.max(0, dragDepth - 1);
    if (dragDepth === 0) clearDropHover();
  });
  workspaceFrame.addEventListener("drop", (e) => {
    e.preventDefault();
    clearDropHover();
    const file = e.dataTransfer?.files?.[0];
    if (file) void loadUploadedFile(file);
  });

  globalThis.addEventListener("paste", (e) => {
    const item = Array.from(e.clipboardData?.items || []).find((it) =>
      it.kind === "file" && it.type.startsWith("image/")
    );
    const file = item?.getAsFile?.();
    if (file) {
      e.preventDefault();
      void loadUploadedFile(file);
    }
  });

  if (globalThis.launchQueue?.setConsumer) {
    globalThis.launchQueue.setConsumer(async (launchParams) => {
      const handle = launchParams?.files?.[0];
      if (!handle) return;
      try {
        const file = await handle.getFile();
        await loadUploadedFile(file);
      } catch (err) {
        setStatus(`Could not open launched portrait: ${String(err?.message || err)}`, "err");
      }
    });
  }

  // ── Shared createModelLoader + createModelPack({ tuckIndividual: true }) ───

  yunetLoader = createModelLoader({
    mount: $("loader-yunet"),
    group: false,
    label: "Stage 1 · YuNet Face & Landmarks",
    model: {
      modelId: "opencv/face_detection_yunet",
      runtime: YUNET_RUNTIME,
      dtype: YUNET_DTYPE,
      sizeMB: YUNET_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => yunetClient.load(onProgress),
    onReady: () => {
      state.ready.yunet = true;
      syncControls();
    },
    onError: (err) => {
      state.ready.yunet = false;
      setStatus(`YuNet load error: ${String(err?.message || err)}`, "err");
      syncControls();
    },
    dispose: () => yunetClient.dispose("YuNet released from memory"),
    onDispose: () => {
      state.ready.yunet = false;
      syncControls();
    },
  });

  u2netLoader = createModelLoader({
    mount: $("loader-u2netp"),
    group: false,
    label: "Stage 2 · U-2-Netp Saliency",
    model: {
      modelId: "BritishWerewolf/U-2-Netp",
      runtime: U2NETP_RUNTIME,
      dtype: U2NETP_DTYPE,
      sizeMB: U2NETP_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => u2netClient.load(onProgress),
    onReady: () => {
      state.ready.u2netp = true;
      syncControls();
    },
    onError: (err) => {
      state.ready.u2netp = false;
      setStatus(`U-2-Netp load error: ${String(err?.message || err)}`, "err");
      syncControls();
    },
    dispose: () => u2netClient.dispose("U-2-Netp released from memory"),
    onDispose: () => {
      state.ready.u2netp = false;
      syncControls();
    },
  });

  vitmatteLoader = createModelLoader({
    mount: $("loader-vitmatte"),
    group: false,
    label: "Stage 3 · ViTMatte-Small Hair Matting",
    model: {
      modelId: "Xenova/vitmatte-small-distinctions-646",
      runtime: VITMATTE_RUNTIME,
      dtype: VITMATTE_DTYPE,
      sizeMB: VITMATTE_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => vitmatteClient.load(onProgress),
    onReady: () => {
      state.ready.vitmatte = true;
      syncControls();
    },
    onError: (err) => {
      state.ready.vitmatte = false;
      setStatus(`ViTMatte load error: ${String(err?.message || err)}`, "err");
      syncControls();
    },
    dispose: () => vitmatteClient.dispose("ViTMatte released from memory"),
    onDispose: () => {
      state.ready.vitmatte = false;
      syncControls();
    },
  });

  // Optional Stage 1b loader (kept outside 32.3 MB core pack via group: false)
  ediffiqaLoader = createModelLoader({
    mount: $("loader-ediffiqa"),
    group: false,
    label: "Stage 1b · eDifFIQA Biometric Audit",
    model: {
      modelId: "opencv/face_image_quality_assessment_ediffiqa",
      runtime: EDIFFIQA_RUNTIME,
      dtype: EDIFFIQA_DTYPE,
      sizeMB: EDIFFIQA_BINARY_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => ediffiqaClient.load(onProgress),
    onReady: () => {
      state.ready.ediffiqa = true;
      syncControls();
    },
    onError: (err) => {
      state.ready.ediffiqa = false;
      setStatus(`eDifFIQA load error: ${String(err?.message || err)}`, "err");
      syncControls();
    },
    dispose: () => ediffiqaClient.dispose("eDifFIQA released from memory"),
    onDispose: () => {
      state.ready.ediffiqa = false;
      syncControls();
    },
  });

  const packMount = dom.querySelector("[data-model-pack]");
  if (packMount && typeof createModelPack === "function") {
    studioPack = createModelPack({
      mount: packMount,
      loaders: [yunetLoader, u2netLoader, vitmatteLoader],
      title: `Portrait Studio Core Engine (~${
        BASE_PACK_SIZE_MB.toFixed(1)
      } MB CPU WASM · 3 Models)`,
      description:
        "Cached privately in your browser for YuNet 5-landmark eye leveling, U-2-Netp portrait saliency, and ViTMatte-Small hair-strand alpha matting.",
      tuckIndividual: true,
    });
  }

  // Register WebMCP tools with clean pagehide cleanup
  const webMcp = registerPortraitWebMcpTools({
    getState: () => state,
    applyPresetAndBackdrop: ({ docPresetId, backdropId }) => {
      if (docPresetId && DOCUMENT_PRESETS.some((d) => d.id === docPresetId)) {
        state.docPresetId = docPresetId;
        onFramingGeometryChanged(true);
      }
      if (backdropId && BACKDROP_SWATCHES.some((b) => b.id === backdropId)) {
        state.backdropId = backdropId;
        backdropMeta.textContent = getBackdropSwatch(backdropId).label;
        renderBackdropButtons();
        updateCompliance();
        if (state.alphaU8) void runOffThreadComposite();
        else {
          refreshPrintSheetPreview();
          scheduleStagePaint();
        }
      }
      syncControls();
      return { ok: true, docPresetId: state.docPresetId, backdropId: state.backdropId };
    },
    exportReport: () =>
      buildComplianceReportJson({
        portraitName: state.portraitName,
        docPresetId: state.docPresetId,
        backdropId: state.backdropId,
        framing: state.framing,
        compliance: state.compliance,
        ediffiqaScore: state.ediffiqaScore,
        trimapStats: state.trimapStats,
        diagnostics: state.diagnostics,
      }),
  });

  globalThis.addEventListener("pagehide", () => {
    clearTimeout(trimapRebuildTimer);
    webMcp.cleanup();
    shell.destroy?.();
    yunetClient.terminate();
    ediffiqaClient.terminate();
    u2netClient.terminate();
    vitmatteClient.terminate();
    trimapClient.terminate();
  });

  // Initial UI render & starter portrait load
  renderPlateButtons();
  renderDocPresetButtons();
  renderBackdropButtons();
  renderAuditReadout();
  syncControls();
  void loadPresetPortrait(PORTRAIT_PRESETS[0]);

  return {
    state,
    runFullPortraitPipeline,
    runStandaloneBiometricAudit,
    runTrimapRefinementSolve,
  };
}
