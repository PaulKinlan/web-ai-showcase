// Street & Dashcam Privacy Blur Controller (/showcases/street-blur/, standalone PWA: plates.webai.show)
// Chains 3 real in-browser ONNX models + an off-main-thread pixel redactor worker:
//   Stage 1: ./rfdetr-worker.js                         — onnx-community/rfdetr_nano-ONNX (Transformers.js 4.3.2 local pin)
//   Stage 2: ./ppocrv6-worker.js                        — PaddlePaddle/PP-OCRv6_small_{det,rec}_onnx (ORT 1.21.0 CPU WASM)
//   Stage 3: ../../models/yunet-face-detection/worker.js — opencv/face_detection_yunet (ORT 1.21.0 CPU WASM)
//   Helper:  ./redactor-worker.js                       — off-thread Mosaic / Gaussian Blur / Solid Bar compositor
//
// Zero DOM access at module top level so Node 22 tests can import WORKER_URLS, StageWorkerClient,
// isDisposedError, yieldToMain, and registerStreetBlurWebMcpTools directly.

import { computePaddedInputSize } from "../../models/yunet-face-detection/yunet-core.mjs";
import {
  buildPrivacyRegions,
  buildRedactionManifestJson,
  clamp,
  getScenePreset,
  MAX_UPLOAD_BYTES,
  PPOCRV6_TOTAL_SIZE_MB,
  REDACTION_MODES,
  REGION_CATEGORIES,
  RFDETR_WASM_DTYPE,
  RFDETR_WASM_SIZE_MB,
  RFDETR_WEBGPU_DTYPE,
  RFDETR_WEBGPU_SIZE_MB,
  SCENE_PRESETS,
  STAGE_HEIGHT,
  STAGE_WIDTH,
  YUNET_SIZE_MB,
} from "./street-core.mjs";
import { renderProceduralStreetScene } from "./procedural-scenes.mjs";

export const WORKER_URLS = Object.freeze({
  rfdetr: new URL("./rfdetr-worker.js", import.meta.url),
  ppocrv6: new URL("./ppocrv6-worker.js", import.meta.url),
  yunet: new URL("../../models/yunet-face-detection/worker.js", import.meta.url),
  redactor: new URL("./redactor-worker.js", import.meta.url),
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
        } catch { /* closing */ }
      }
      try {
        worker.terminate();
      } catch { /* terminated */ }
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

    if (msg.type === "disposed") return;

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
    const worker = this._ensureWorker();
    const next = this._queue.shift();
    this._inFlight = next;
    this._pending.set(next.id, next);
    try {
      worker.postMessage(next.payload, next.transfer || []);
    } catch (err) {
      this._pending.delete(next.id);
      this._inFlight = null;
      next.reject(err instanceof Error ? err : new Error(String(err)));
      this._drainQueue();
    }
  }

  load(onProgress = null, extraPayload = {}) {
    if (typeof onProgress === "function") this.onProgress = onProgress;
    if (this.ready && this.worker) return Promise.resolve(this.readyInfo || { ready: true });
    const worker = this._ensureWorker();
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (!this._loading) {
        this._loading = true;
        try {
          worker.postMessage({ type: "load", ...extraPayload });
        } catch (err) {
          this._loading = false;
          const waiters = this._loadWaiters.splice(0);
          for (const w of waiters) w.reject(err);
        }
      }
    });
  }

  request(payload, transfer = []) {
    this._ensureWorker();
    const id = ++this._id;
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload: { ...payload, id }, transfer, resolve, reject });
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
}

// ── WebMCP Tool Registration (document.modelContext || navigator.modelContext) ─

export function registerStreetBlurWebMcpTools(api, modelContextOverride = null) {
  const mc =
    modelContextOverride ||
    (typeof document !== "undefined" ? document.modelContext : null) ||
    (typeof navigator !== "undefined" ? navigator.modelContext : null);
  if (!mc || typeof mc.registerTool !== "function") {
    return { registered: [], cleanup: () => {} };
  }

  const controller = new AbortController();
  const defs = [
    {
      name: "inspect_street_blur_regions",
      description:
        "Inspect the active Street & Dashcam Privacy Blur scene, loaded model backends, detected plates/signs/vehicles/faces, and active redaction counts.",
      inputSchema: { type: "object", properties: {} },
      annotations: { readOnlyHint: true },
      execute() {
        const s = api.getState();
        return {
          sceneId: s.sceneId,
          sceneName: s.sceneName,
          width: s.width,
          height: s.height,
          rfdetrReady: s.rfdetrReady,
          rfdetrDevice: s.rfdetrDevice,
          rfdetrDtype: s.rfdetrDtype,
          ocrReady: s.ocrReady,
          yunetReady: s.yunetReady,
          totalRegions: s.regions.length,
          redactedRegions: s.regions.filter((r) => r.mode !== "none").length,
          nanCount: s.nanCount,
        };
      },
    },
    {
      name: "set_street_blur_scene_and_mode",
      description:
        "Select a starter street/dashcam scene and optionally apply a global redaction policy (plates-signs, redact-vehicles, or keep-all).",
      inputSchema: {
        type: "object",
        properties: {
          sceneId: { type: "string", enum: SCENE_PRESETS.map((s) => s.id) },
          policy: { type: "string", enum: ["plates-signs", "redact-vehicles", "keep-all"] },
          strength: { type: "number", minimum: 4, maximum: 32 },
        },
      },
      async execute(input = {}) {
        return await api.applySceneAndPolicy(input);
      },
    },
    {
      name: "export_street_blur_manifest",
      description:
        "Return the OWASP-safe, zero-EXIF redaction audit manifest JSON for the currently active scene.",
      inputSchema: {
        type: "object",
        properties: {
          includeOcrText: { type: "boolean" },
        },
      },
      annotations: { readOnlyHint: true },
      execute(input = {}) {
        return api.exportManifestJson(Boolean(input.includeOcrText));
      },
    },
  ];

  const registered = [];
  for (const def of defs) {
    try {
      mc.registerTool(def, { signal: controller.signal });
      registered.push(def.name);
    } catch { /* ignore unsupported runtime */ }
  }
  return { registered, cleanup: () => controller.abort() };
}

// ── Browser Helpers ──────────────────────────────────────────────────────────

async function probeWebGpuAdapter() {
  if (typeof navigator === "undefined" || !("gpu" in navigator)) {
    return { available: false, architecture: "none", shaderF16: false };
  }
  try {
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) return { available: false, architecture: "none", shaderF16: false };
    const info = adapter.info || {};
    const arch = [info.vendor, info.architecture].filter(Boolean).join(" ") || "WebGPU adapter";
    return {
      available: true,
      architecture: arch,
      shaderF16: Boolean(adapter.features && adapter.features.has("shader-f16")),
    };
  } catch {
    return { available: false, architecture: "none", shaderF16: false };
  }
}

function loadImageElement(src, fallbackSrc = null) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.decoding = "async";
    img.onload = () => resolve(img);
    img.onerror = () => {
      if (fallbackSrc && img.src !== fallbackSrc) {
        const fb = new Image();
        fb.crossOrigin = "anonymous";
        fb.decoding = "async";
        fb.onload = () => resolve(fb);
        fb.onerror = () => reject(new Error(`Could not load image ${src}`));
        fb.src = fallbackSrc;
      } else {
        reject(new Error(`Could not load image ${src}`));
      }
    };
    img.src = src;
  });
}

function canvasToBlob(canvas, type = "image/png", quality = 0.92) {
  return new Promise((resolve, reject) => {
    canvas.toBlob(
      (blob) => {
        if (blob) resolve(blob);
        else reject(new Error(`Failed to encode ${type}`));
      },
      type,
      quality,
    );
  });
}

function triggerDownload(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 4000);
}

function overlayColorsForCategory(category) {
  if (category === "plate") return { stroke: "rgb(63, 53, 232)", fill: "rgba(63, 53, 232, 0.9)" };
  if (category === "face" || category === "bystander") {
    return { stroke: "rgb(180, 35, 24)", fill: "rgba(180, 35, 24, 0.9)" };
  }
  if (category === "address" || category === "sign") {
    return { stroke: "rgb(138, 90, 0)", fill: "rgba(138, 90, 0, 0.9)" };
  }
  if (category === "manual") return { stroke: "rgb(15, 23, 42)", fill: "rgba(15, 23, 42, 0.9)" };
  return { stroke: "rgb(21, 108, 50)", fill: "rgba(21, 108, 50, 0.88)" };
}

// ── Main Showcase Controller ─────────────────────────────────────────────────

export async function initStreetBlurStudio({
  createModelLoader,
  createModelPack,
  initStudioBar,
  hydrateShowCode,
}) {
  if (typeof initStudioBar === "function") initStudioBar();
  if (typeof hydrateShowCode === "function") hydrateShowCode();

  const $ = (id) => document.getElementById(id);
  const els = {
    workspace: $("workspaceFrame"),
    scenePresetRow: $("scenePresetRow"),
    photoFileInput: $("photoFileInput"),
    sweepPrimaryBtn: $("sweepPrimaryBtn"),
    toolGroup: $("toolGroup"),
    overlaysToggleBtn: $("overlaysToggleBtn"),
    compareToggleBtn: $("compareToggleBtn"),
    undoManualBtn: $("undoManualBtn"),
    clearManualBtn: $("clearManualBtn"),
    stageCanvas: $("stageCanvas"),
    canvasFallbackDesc: $("canvasFallbackDesc"),
    stageSceneReadout: $("stageSceneReadout"),
    stageRedactReadout: $("stageRedactReadout"),
    studioStatus: $("studioStatus"),
    pipelineProgress: $("pipelineProgress"),
    hwDiagBanner: $("hwDiagBanner"),
    sceneCredit: $("sceneCredit"),
    policyPlatesBtn: $("policyPlatesBtn"),
    policyVehiclesBtn: $("policyVehiclesBtn"),
    policyKeepBtn: $("policyKeepBtn"),
    strengthInput: $("strengthInput"),
    strengthOut: $("strengthOut"),
    paddingInput: $("paddingInput"),
    paddingOut: $("paddingOut"),
    brushStyleGroup: $("brushStyleGroup"),
    regionSummaryBar: $("regionSummaryBar"),
    regionList: $("regionList"),
    regionCountMeta: $("regionCountMeta"),
    exportPngBtn: $("exportPngBtn"),
    exportWebpBtn: $("exportWebpBtn"),
    openManifestDialogBtn: $("openManifestDialogBtn"),
    exportDialog: $("exportDialog"),
    exportDialogSub: $("exportDialogSub"),
    includeOcrSwitchBtn: $("includeOcrSwitchBtn"),
    manifestPreview: $("manifestPreview"),
    dialogDownloadPngBtn: $("dialogDownloadPngBtn"),
    dialogDownloadWebpBtn: $("dialogDownloadWebpBtn"),
    dialogDownloadJsonBtn: $("dialogDownloadJsonBtn"),
    dialogCopyJsonBtn: $("dialogCopyJsonBtn"),
    exportDialogCloseBtn: $("exportDialogCloseBtn"),
    exportDialogDoneBtn: $("exportDialogDoneBtn"),
    diagRfdetr: $("diagRfdetr"),
    diagOcr: $("diagOcr"),
    diagYunet: $("diagYunet"),
    diagIntegrity: $("diagIntegrity"),
    loaderRfdetr: $("loader-rfdetr"),
    loaderPpocrv6: $("loader-ppocrv6"),
    loaderYunet: $("loader-yunet"),
    modelPackMount: document.querySelector("[data-model-pack]"),
  };

  const stageCtx = els.stageCanvas.getContext("2d", { willReadFrequently: true });
  const srcCanvas = document.createElement("canvas");
  srcCanvas.width = STAGE_WIDTH;
  srcCanvas.height = STAGE_HEIGHT;
  const srcCtx = srcCanvas.getContext("2d", { willReadFrequently: true });

  const hw = await probeWebGpuAdapter();
  const initialRfdetrDtype = hw.available ? RFDETR_WEBGPU_DTYPE : RFDETR_WASM_DTYPE;
  const initialRfdetrSizeMB = hw.available ? RFDETR_WEBGPU_SIZE_MB : RFDETR_WASM_SIZE_MB;

  const state = {
    sceneId: SCENE_PRESETS[0].id,
    sceneName: SCENE_PRESETS[0].label,
    sourceKind: "procedural",
    attribution: SCENE_PRESETS[0].attribution,
    sourceUrl: SCENE_PRESETS[0].sourceUrl,
    width: STAGE_WIDTH,
    height: STAGE_HEIGHT,
    srcRgba: null,
    redactedRgba: null,
    regions: [],
    selectedRegionId: null,
    swept: false,
    canvasTool: "inspect", // "inspect" | "brush"
    brushMode: "pixelate", // "pixelate" | "blur" | "bar"
    showOverlays: true,
    compareOriginal: false,
    strength: 14,
    padPx: 4,
    includeOcrInManifest: false,
    dragRect: null, // { x0, y0, x1, y1 } in canvas pixel coords
    manualSeq: 1,
    renderSeq: 0,
    busy: false,
    rfdetrReady: false,
    rfdetrDevice: hw.available ? "webgpu" : "wasm",
    rfdetrDtype: initialRfdetrDtype,
    ocrReady: false,
    yunetReady: false,
    lastRfdetrMs: null,
    lastOcrDetMs: null,
    lastOcrRecMs: null,
    lastYunetMs: null,
    lastRenderMs: null,
    nanCount: 0,
    appliedCount: 0,
    redactedCoveragePct: 0,
  };

  const rfdetrClient = new StageWorkerClient({
    label: "RF-DETR Nano",
    workerUrl: WORKER_URLS.rfdetr,
    resultTypes: ["result"],
    supportsDispose: true,
  });

  const ppocrv6Client = new StageWorkerClient({
    label: "PP-OCRv6 Small",
    workerUrl: WORKER_URLS.ppocrv6,
    resultTypes: ["result"],
    supportsDispose: true,
  });

  const yunetClient = new StageWorkerClient({
    label: "YuNet Face",
    workerUrl: WORKER_URLS.yunet,
    resultTypes: ["result"],
    supportsDispose: true,
  });

  const redactorClient = new StageWorkerClient({
    label: "Pixel Redactor",
    workerUrl: WORKER_URLS.redactor,
    resultTypes: ["redacted"],
    supportsDispose: false,
  });

  // ── Status & Hardware Banner ──────────────────────────────────────────────

  function setStatus(text, { err = false, progress = null } = {}) {
    els.studioStatus.textContent = text;
    els.studioStatus.classList.toggle("err", Boolean(err));
    if (progress == null) {
      els.pipelineProgress.hidden = true;
    } else {
      els.pipelineProgress.hidden = false;
      els.pipelineProgress.value = clamp(Math.round(progress), 0, 100);
    }
  }

  function updateHardwareBanner() {
    const totalMB = (initialRfdetrSizeMB + PPOCRV6_TOTAL_SIZE_MB + YUNET_SIZE_MB).toFixed(1);
    if (hw.available) {
      els.hwDiagBanner.dataset.backend = "webgpu";
      els.hwDiagBanner.textContent =
        `Hardware: WebGPU detected (${hw.architecture}) — Stage 1 RF-DETR Nano selects WebGPU q4 (${RFDETR_WEBGPU_SIZE_MB} MB FP32-act, ~60–160 ms; bypasses WebGPU FP16 logit collapse). Stage 2 PP-OCRv6 Small (${PPOCRV6_TOTAL_SIZE_MB} MB) + Stage 3 YuNet (${YUNET_SIZE_MB} MB) run CPU WASM. Core pack: ~${totalMB} MB.`;
    } else {
      els.hwDiagBanner.dataset.backend = "wasm";
      els.hwDiagBanner.textContent =
        `Hardware: CPU WASM mode (no WebGPU adapter) — Stage 1 RF-DETR Nano runs CPU WASM int8 (${RFDETR_WASM_SIZE_MB} MB, ~770 ms) + Stage 2 PP-OCRv6 Small (${PPOCRV6_TOTAL_SIZE_MB} MB) + Stage 3 YuNet (${YUNET_SIZE_MB} MB). Core pack: ~${totalMB} MB.`;
    }
  }

  function updateSceneCredit() {
    els.sceneCredit.textContent = "";
    const prefix = document.createTextNode("Active plate: ");
    els.sceneCredit.append(prefix);
    const strong = document.createElement("strong");
    strong.textContent = state.sceneName;
    els.sceneCredit.append(strong, document.createTextNode(` — ${state.attribution} `));
    if (state.sourceUrl && state.sourceKind === "asset") {
      const a = document.createElement("a");
      a.href = state.sourceUrl;
      a.target = "_blank";
      a.rel = "noopener noreferrer";
      a.textContent = "Source & license ↗";
      els.sceneCredit.append(a);
    }
  }

  function allThreeReady() {
    return state.rfdetrReady && state.ocrReady && state.yunetReady;
  }

  function updateControls() {
    const totalMB = (initialRfdetrSizeMB + PPOCRV6_TOTAL_SIZE_MB + YUNET_SIZE_MB).toFixed(1);
    if (allThreeReady()) {
      els.sweepPrimaryBtn.textContent = state.swept
        ? "Re-Run Tri-Pass Privacy Sweep"
        : "Run Tri-Pass Privacy Sweep";
    } else {
      els.sweepPrimaryBtn.textContent = `Download & Sweep 3 Models (~${totalMB} MB)`;
    }
    els.sweepPrimaryBtn.disabled = state.busy || !state.srcRgba;

    const manualCount = state.regions.filter((r) => r.category === "manual").length;
    els.undoManualBtn.disabled = state.busy || manualCount === 0;
    els.clearManualBtn.disabled = state.busy || manualCount === 0;

    els.overlaysToggleBtn.setAttribute("aria-pressed", String(state.showOverlays));
    els.compareToggleBtn.setAttribute("aria-pressed", String(state.compareOriginal));
    els.compareToggleBtn.textContent = state.compareOriginal ? "Showing Original" : "Compare Original";

    els.stageCanvas.dataset.tool = state.canvasTool;
    for (const btn of els.toolGroup.querySelectorAll("button[data-tool]")) {
      btn.setAttribute("aria-pressed", String(btn.dataset.tool === state.canvasTool));
    }
    for (const btn of els.brushStyleGroup.querySelectorAll("button[data-brush-mode]")) {
      btn.setAttribute("aria-pressed", String(btn.dataset.brushMode === state.brushMode));
    }

    els.strengthOut.textContent = `${state.strength} px`;
    els.paddingOut.textContent = `${state.padPx} px`;

    // Stage meta & diagnostics
    els.stageSceneReadout.textContent = `${state.sceneName} · ${state.width}×${state.height}`;
    const activeRedacted = state.regions.filter((r) => r.mode !== "none").length;
    if (state.swept || manualCount > 0) {
      els.stageRedactReadout.textContent =
        `${activeRedacted}/${state.regions.length} redacted · ${state.redactedCoveragePct}% masked`;
    } else {
      els.stageRedactReadout.textContent = "Pending tri-pass neural sweep";
    }

    els.diagRfdetr.textContent = state.rfdetrReady
      ? `${state.rfdetrDevice.toUpperCase()} ${state.rfdetrDtype}` +
        (state.lastRfdetrMs != null ? ` · ${state.lastRfdetrMs} ms` : " · Ready")
      : "Not downloaded";
    els.diagOcr.textContent = state.ocrReady
      ? `WASM det+rec` +
        (state.lastOcrDetMs != null ? ` · ${state.lastOcrDetMs}+${state.lastOcrRecMs ?? 0} ms` : " · Ready")
      : "Not downloaded";
    els.diagYunet.textContent = state.yunetReady
      ? `WASM fp32` + (state.lastYunetMs != null ? ` · ${state.lastYunetMs} ms` : " · Ready")
      : "Not downloaded";
    els.diagIntegrity.textContent = `${state.nanCount} NaN · ${state.width}×${state.height}`;

    // Fallback accessible canvas summary
    els.canvasFallbackDesc.textContent =
      `${state.sceneName} (${state.width}×${state.height}): ${state.regions.length} detected/manual regions, ` +
      `${activeRedacted} actively redacted (${state.redactedCoveragePct}% area), ${state.nanCount} NaN.`;
  }

  // ── Canvas Painting & Off-Thread Redaction Recomposition ──────────────────

  function paintStageCanvas() {
    if (!state.srcRgba) return;
    const baseRgba =
      state.compareOriginal || !state.redactedRgba ? state.srcRgba : state.redactedRgba;
    if (els.stageCanvas.width !== state.width || els.stageCanvas.height !== state.height) {
      els.stageCanvas.width = state.width;
      els.stageCanvas.height = state.height;
    }
    stageCtx.putImageData(new ImageData(baseRgba, state.width, state.height), 0, 0);

    // Draw clean solid architectural bounding boxes when Overlays is active and not holding Compare Original
    if (state.showOverlays && !state.compareOriginal) {
      stageCtx.save();
      for (const r of state.regions) {
        const b = r.box;
        const bw = b.x1 - b.x0;
        const bh = b.y1 - b.y0;
        const palette = overlayColorsForCategory(r.category);
        const isSelected = r.id === state.selectedRegionId;
        const isMasked = r.mode !== "none";

        stageCtx.lineWidth = isSelected ? 3.5 : isMasked ? 2.4 : 1.6;
        stageCtx.strokeStyle = palette.stroke;
        stageCtx.strokeRect(b.x0, b.y0, bw, bh);

        // High-contrast compact HUD badge above box
        const shortCatMap = {
          plate: "PLATE",
          face: "FACE",
          address: "ADDR",
          sign: "SIGN",
          manual: "BRUSH",
          bystander: "PERSON",
          vehicle: "VEHICLE",
          road_object: "OBJECT",
        };
        const catShort = shortCatMap[r.category] || r.category.toUpperCase();
        const modeMap = { pixelate: "MOSAIC", blur: "BLUR", bar: "BAR", none: "KEEP" };
        const modeTag = modeMap[r.mode] || "KEEP";
        const badgeText = `${catShort} · ${modeTag}`;
        stageCtx.font = 'bold 11px "SF Mono", Menlo, monospace';
        const tw = Math.ceil(stageCtx.measureText(badgeText).width) + 9;
        const th = 17;
        const lx = clamp(b.x0, 2, Math.max(2, state.width - tw - 2));
        const ly = b.y0 >= th + 4 ? b.y0 - th - 2 : Math.min(state.height - th - 2, b.y1 + 2);
        stageCtx.fillStyle = palette.fill;
        stageCtx.fillRect(lx, ly, tw, th);
        stageCtx.fillStyle = "rgb(255, 255, 255)";
        stageCtx.textAlign = "left";
        stageCtx.textBaseline = "middle";
        stageCtx.fillText(badgeText, lx + 4.5, ly + th / 2);
      }
      stageCtx.restore();
    }

    // Live manual brush drag rectangle preview
    if (state.dragRect) {
      const rx = Math.min(state.dragRect.x0, state.dragRect.x1);
      const ry = Math.min(state.dragRect.y0, state.dragRect.y1);
      const rw = Math.abs(state.dragRect.x1 - state.dragRect.x0);
      const rh = Math.abs(state.dragRect.y1 - state.dragRect.y0);
      stageCtx.save();
      stageCtx.fillStyle = "rgba(63, 53, 232, 0.22)";
      stageCtx.fillRect(rx, ry, rw, rh);
      stageCtx.strokeStyle = "rgb(63, 53, 232)";
      stageCtx.lineWidth = 2.5;
      stageCtx.strokeRect(rx, ry, rw, rh);
      stageCtx.restore();
    }
  }

  async function recompositeRedactions() {
    if (!state.srcRgba) return;
    const seq = ++state.renderSeq;
    const copy = new Uint8ClampedArray(state.srcRgba);
    try {
      const res = await redactorClient.request(
        {
          type: "redact",
          rgba: copy,
          width: state.width,
          height: state.height,
          regions: state.regions,
          options: { strength: state.strength, padPx: state.padPx },
        },
        [copy.buffer],
      );
      if (seq !== state.renderSeq) return;
      state.redactedRgba = new Uint8ClampedArray(res.rgba);
      state.appliedCount = res.appliedCount;
      state.redactedCoveragePct = res.redactedCoveragePct;
      state.lastRenderMs = res.renderMs;
      paintStageCanvas();
      updateControls();
    } catch (err) {
      if (!isDisposedError(err)) {
        setStatus(`Redaction render error: ${err?.message || err}`, { err: true });
      }
    }
  }

  // ── Safe DOM Region Ledger Rendering (createElement + textContent only) ───

  function renderRegionLedger() {
    els.regionSummaryBar.textContent = "";
    els.regionList.textContent = "";

    const counts = { plate: 0, face: 0, address: 0, sign: 0, vehicle: 0, manual: 0 };
    for (const r of state.regions) {
      if (r.category === "bystander") counts.face += 1;
      else if (r.category in counts) counts[r.category] += 1;
    }

    const activeCount = state.regions.filter((r) => r.mode !== "none").length;
    els.regionCountMeta.textContent = `${activeCount} masked / ${state.regions.length} total`;

    const chipSpecs = [
      { cat: "plate", text: `Plates: ${counts.plate}` },
      { cat: "address", text: `Signs/Addr: ${counts.address + counts.sign}` },
      { cat: "face", text: `Faces: ${counts.face}` },
      { cat: "vehicle", text: `Vehicles: ${counts.vehicle}` },
      { cat: "manual", text: `Manual: ${counts.manual}` },
    ];
    for (const cs of chipSpecs) {
      const chip = document.createElement("span");
      chip.className = "sb-stat-chip";
      chip.dataset.cat = cs.cat;
      chip.textContent = cs.text;
      els.regionSummaryBar.append(chip);
    }

    if (state.regions.length === 0) {
      const empty = document.createElement("p");
      empty.className = "sb-region-empty";
      empty.textContent = state.swept
        ? "No plates, text signs, or bystander faces detected above threshold on this image. Switch to Manual Privacy Brush to redact custom zones."
        : "Pending tri-pass neural sweep (zero precomputed regions). Run Download & Sweep 3 Models, or switch to Manual Privacy Brush now.";
      els.regionList.append(empty);
      return;
    }

    for (const reg of state.regions) {
      const card = document.createElement("div");
      card.className = "sb-region-item";
      card.dataset.regionId = reg.id;
      card.dataset.selected = String(reg.id === state.selectedRegionId);

      const head = document.createElement("div");
      head.className = "sb-region-head";

      const title = document.createElement("div");
      title.className = "sb-region-title";
      const tag = document.createElement("span");
      tag.className = "sb-region-tag";
      tag.dataset.cat = reg.category;
      tag.textContent = REGION_CATEGORIES[reg.category]?.label || reg.category;

      const labelEl = document.createElement("strong");
      labelEl.textContent = reg.label;
      title.append(tag, labelEl);

      const scoreEl = document.createElement("span");
      scoreEl.className = "sb-region-score";
      const pct = Math.round((reg.score ?? 1) * 100);
      scoreEl.textContent = reg.stage === "manual" ? "Manual" : `${reg.stage} · ${pct}%`;

      head.append(title, scoreEl);

      const modesRow = document.createElement("div");
      modesRow.className = "sb-region-modes";
      modesRow.setAttribute("role", "group");
      modesRow.setAttribute("aria-label", `Redaction style for ${reg.label}`);
      if (reg.category === "manual") modesRow.dataset.removable = "true";

      for (const m of REDACTION_MODES) {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "sb-mode-btn";
        btn.dataset.mode = m.id;
        btn.setAttribute("aria-pressed", String(reg.mode === m.id));
        btn.textContent = m.short;
        btn.addEventListener("click", () => {
          reg.mode = m.id;
          state.selectedRegionId = reg.id;
          renderRegionLedger();
          void recompositeRedactions();
        });
        modesRow.append(btn);
      }

      if (reg.category === "manual") {
        const del = document.createElement("button");
        del.type = "button";
        del.className = "sb-remove-btn";
        del.setAttribute("aria-label", `Remove ${reg.label}`);
        del.textContent = "Del";
        del.addEventListener("click", () => {
          state.regions = state.regions.filter((x) => x.id !== reg.id);
          if (state.selectedRegionId === reg.id) state.selectedRegionId = null;
          renderRegionLedger();
          void recompositeRedactions();
        });
        modesRow.append(del);
      }

      card.append(head, modesRow);
      els.regionList.append(card);
    }
  }

  // ── Scene Loading (Procedural First-Party & Rights-Cleared Assets + Upload) ─

  function syncSceneButtons() {
    for (const btn of els.scenePresetRow.querySelectorAll("button[data-scene]")) {
      btn.setAttribute("aria-pressed", String(btn.dataset.scene === state.sceneId));
    }
  }

  async function loadScenePreset(sceneId, { autoSweep = false } = {}) {
    const preset = getScenePreset(sceneId);
    state.sceneId = preset.id;
    state.sceneName = preset.label;
    state.sourceKind = preset.kind;
    state.attribution = preset.attribution;
    state.sourceUrl = preset.sourceUrl;
    state.regions = [];
    state.selectedRegionId = null;
    state.swept = false;
    state.compareOriginal = false;
    state.width = STAGE_WIDTH;
    state.height = STAGE_HEIGHT;
    srcCanvas.width = STAGE_WIDTH;
    srcCanvas.height = STAGE_HEIGHT;
    syncSceneButtons();
    updateSceneCredit();

    if (preset.kind === "procedural") {
      renderProceduralStreetScene(srcCanvas, preset.id);
      state.srcRgba = new Uint8ClampedArray(srcCtx.getImageData(0, 0, STAGE_WIDTH, STAGE_HEIGHT).data);
      state.redactedRgba = new Uint8ClampedArray(state.srcRgba);
      paintStageCanvas();
      renderRegionLedger();
      updateControls();
      setStatus(
        `${preset.label} rendered locally (${STAGE_WIDTH}×${STAGE_HEIGHT}, zero people). ` +
          (allThreeReady()
            ? "Click Run Tri-Pass Privacy Sweep to detect plates, vehicles, signs, and faces."
            : "Click Download & Sweep 3 Models to run RF-DETR + PP-OCRv6 + YuNet on-device."),
      );
      if (autoSweep && allThreeReady()) {
        await runTriPassSweep();
      }
      return;
    }

    try {
      setStatus(`Loading ${preset.label}…`);
      const img = await loadImageElement(preset.src, preset.fallbackSrc);
      const scale = Math.min(STAGE_WIDTH / img.naturalWidth, STAGE_HEIGHT / img.naturalHeight, 1);
      const w = Math.max(64, Math.round(img.naturalWidth * scale));
      const h = Math.max(64, Math.round(img.naturalHeight * scale));
      state.width = w;
      state.height = h;
      srcCanvas.width = w;
      srcCanvas.height = h;
      srcCtx.clearRect(0, 0, w, h);
      srcCtx.drawImage(img, 0, 0, w, h);
      state.srcRgba = new Uint8ClampedArray(srcCtx.getImageData(0, 0, w, h).data);
      state.redactedRgba = new Uint8ClampedArray(state.srcRgba);
      paintStageCanvas();
      renderRegionLedger();
      updateControls();
      setStatus(
        `${preset.label} loaded (${w}×${h}). Every pixel stays strictly on your device.`,
      );
      if (autoSweep && allThreeReady()) {
        await runTriPassSweep();
      }
    } catch (err) {
      setStatus(`Failed to load ${preset.label}: ${err?.message || err}`, { err: true });
    }
  }

  async function handleIncomingFile(file) {
    if (!file) return;
    if (!/^image\//i.test(file.type || "") && !/\.(png|jpe?g|webp|avif|gif)$/i.test(file.name || "")) {
      setStatus(`Unsupported file type (${file.name || file.type}). Drop a PNG, JPEG, WebP, or AVIF photo.`, {
        err: true,
      });
      return;
    }
    if (file.size > MAX_UPLOAD_BYTES) {
      setStatus(
        `Photo is too large (${(file.size / 1e6).toFixed(1)} MB > 25 MB limit). Resize it locally and try again.`,
        { err: true },
      );
      return;
    }

    try {
      setStatus(`Decoding ${file.name} locally…`);
      const bmp = await createImageBitmap(file);
      const maxDim = 1280;
      const scale = Math.min(maxDim / Math.max(bmp.width, bmp.height), 1);
      const w = Math.max(64, Math.round(bmp.width * scale));
      const h = Math.max(64, Math.round(bmp.height * scale));
      state.sceneId = "user-upload";
      state.sceneName = file.name || "Uploaded Street Photo";
      state.sourceKind = "user-upload";
      state.attribution = "Local user photo (never uploaded; Canvas re-encode strips all EXIF & GPS tags on export).";
      state.sourceUrl = null;
      state.width = w;
      state.height = h;
      state.regions = [];
      state.selectedRegionId = null;
      state.swept = false;
      state.compareOriginal = false;

      srcCanvas.width = w;
      srcCanvas.height = h;
      srcCtx.clearRect(0, 0, w, h);
      srcCtx.drawImage(bmp, 0, 0, w, h);
      bmp.close();

      state.srcRgba = new Uint8ClampedArray(srcCtx.getImageData(0, 0, w, h).data);
      state.redactedRgba = new Uint8ClampedArray(state.srcRgba);
      syncSceneButtons();
      updateSceneCredit();
      paintStageCanvas();
      renderRegionLedger();
      updateControls();

      setStatus(
        `Loaded ${state.sceneName} (${w}×${h}). EXIF/GPS metadata will be stripped on export.`,
      );
      if (allThreeReady()) {
        await runTriPassSweep();
      }
    } catch (err) {
      setStatus(`Could not decode uploaded photo: ${err?.message || err}`, { err: true });
    }
  }

  // ── Tri-Pass Neural Sweep (RF-DETR Nano + PP-OCRv6 Small + YuNet Face) ────

  async function ensureAllModelsReady() {
    if (!state.rfdetrReady) {
      setStatus("Downloading & initialising Stage 1: RF-DETR Nano…", { progress: 15 });
      await rfdetrLoader.triggerPrimaryAction();
      if (!state.rfdetrReady) return false;
    }
    if (!state.ocrReady) {
      setStatus("Downloading & initialising Stage 2: PP-OCRv6 Small Det+Rec…", { progress: 50 });
      await ppocrv6Loader.triggerPrimaryAction();
      if (!state.ocrReady) return false;
    }
    if (!state.yunetReady) {
      setStatus("Downloading & initialising Stage 3: OpenCV YuNet Face Detector…", { progress: 82 });
      await yunetLoader.triggerPrimaryAction();
      if (!state.yunetReady) return false;
    }
    return true;
  }

  async function runTriPassSweep() {
    if (state.busy || !state.srcRgba) return;
    state.busy = true;
    updateControls();

    try {
      const ok = await ensureAllModelsReady();
      if (!ok) {
        setStatus("Model initialisation did not complete — check Local AI Engine status below.", { err: true });
        return;
      }

      const w = state.width;
      const h = state.height;

      // Pass 1: RF-DETR Nano (vehicles, road signs, bicycles, bystanders)
      setStatus("Pass 1/3 · Running RF-DETR Nano vehicle & street object detection…", { progress: 25 });
      await yieldToMain();
      const rfCopy = new Uint8ClampedArray(state.srcRgba);
      const rfRes = await rfdetrClient.request(
        {
          type: "detect",
          rgba: rfCopy,
          width: w,
          height: h,
          threshold: 0.28,
          preferredDevice: "auto",
        },
        [rfCopy.buffer],
      );
      state.lastRfdetrMs = rfRes.inferMs;
      state.rfdetrDevice = rfRes.device || state.rfdetrDevice;
      state.rfdetrDtype = rfRes.dtype || state.rfdetrDtype;
      state.nanCount += rfRes.nanCount || 0;

      // Pass 2: PP-OCRv6 Small Det + Rec (license plates, street signs, house numbers)
      setStatus("Pass 2/3 · Running PP-OCRv6 Small text & license plate OCR…", { progress: 58 });
      await yieldToMain();
      const ocrBitmap = await createImageBitmap(srcCanvas);
      const ocrRes = await ppocrv6Client.request(
        {
          type: "run",
          bitmap: ocrBitmap,
          opts: { limit: 960, detThresh: 0.2, boxThresh: 0.45, unclipRatio: 1.4, minRecScore: 0.35 },
        },
        [ocrBitmap],
      );
      state.lastOcrDetMs = ocrRes.detMs;
      state.lastOcrRecMs = ocrRes.recMs;
      state.nanCount += ocrRes.nanCount || 0;

      // Pass 3: OpenCV YuNet Face Detector (bystander faces at 640x640 BGR)
      setStatus("Pass 3/3 · Running OpenCV YuNet bystander face sweep…", { progress: 85 });
      await yieldToMain();
      const sizing = computePaddedInputSize(w, h, 640);
      const yCanvas = document.createElement("canvas");
      yCanvas.width = sizing.scaledW;
      yCanvas.height = sizing.scaledH;
      const yCtx = yCanvas.getContext("2d", { willReadFrequently: true });
      yCtx.drawImage(srcCanvas, 0, 0, w, h, 0, 0, sizing.scaledW, sizing.scaledH);
      const yRgba = new Uint8ClampedArray(yCtx.getImageData(0, 0, sizing.scaledW, sizing.scaledH).data);
      const yunetRes = await yunetClient.request(
        {
          type: "detect",
          rgba: yRgba,
          scaledW: sizing.scaledW,
          scaledH: sizing.scaledH,
          padW: sizing.padW,
          padH: sizing.padH,
          origW: sizing.origW,
          origH: sizing.origH,
          scaleX: sizing.scaleX,
          scaleY: sizing.scaleY,
          scoreThreshold: 0.6,
        },
        [yRgba.buffer],
      );
      state.lastYunetMs = Math.round(yunetRes.inferMs ?? yunetRes.ms ?? 0);

      // Fuse all 3 stages while preserving any manual brush zones
      const existingManual = state.regions.filter((r) => r.category === "manual");
      state.regions = buildPrivacyRegions({
        imgW: w,
        imgH: h,
        rfdetrDetections: rfRes.detections || [],
        ocrLines: ocrRes.lines || [],
        yunetFaces: yunetRes.faces || [],
        existingManual,
      });
      state.swept = true;
      state.selectedRegionId = state.regions[0]?.id ?? null;

      await recompositeRedactions();
      renderRegionLedger();
      updateControls();

      const activeMasked = state.regions.filter((r) => r.mode !== "none").length;
      setStatus(
        `Tri-pass sweep complete: ${rfRes.detections.length} RF-DETR object(s) (${rfRes.inferMs} ms, ${state.rfdetrDevice.toUpperCase()} ${state.rfdetrDtype}), ` +
          `${ocrRes.lines.length} PP-OCRv6 text/plate box(es) (${ocrRes.detMs}+${ocrRes.recMs} ms), ` +
          `${yunetRes.faces.length} YuNet face(s) (${state.lastYunetMs} ms) — ${activeMasked} region(s) masked (${state.nanCount} NaN).`,
      );
    } catch (err) {
      if (!isDisposedError(err)) {
        setStatus(`Tri-pass privacy sweep failed: ${err?.message || err}`, { err: true });
      }
    } finally {
      state.busy = false;
      updateControls();
    }
  }

  // ── Quick Policy Presets ──────────────────────────────────────────────────

  function applyRedactionPolicy(policy) {
    for (const r of state.regions) {
      if (policy === "keep-all") {
        r.mode = "none";
      } else if (policy === "redact-vehicles") {
        if (r.category === "vehicle") r.mode = "blur";
        else if (r.category === "plate") r.mode = "pixelate";
        else if (r.category === "face" || r.category === "bystander") r.mode = "blur";
        else if (r.category === "address" || r.category === "sign") r.mode = "blur";
        else if (r.category === "manual") r.mode = state.brushMode;
      } else {
        // Default: plates-signs (keep vehicle body context visible, redact plates, signs, addresses, faces)
        if (r.category === "plate") r.mode = "pixelate";
        else if (r.category === "face" || r.category === "bystander") r.mode = "blur";
        else if (r.category === "address") r.mode = "blur";
        else if (r.category === "sign") {
          r.mode = /^(STOP|YIELD|SLOW|EXIT|ONE WAY|NO PARKING)$/i.test(r.label) ? "none" : "blur";
        } else if (r.category === "vehicle" || r.category === "road_object") {
          r.mode = "none";
        }
      }
    }
    renderRegionLedger();
    void recompositeRedactions();
  }

  // ── Canvas Pointer Interaction (Click Box / Drag Manual Privacy Brush) ────

  function clientToCanvasPoint(ev) {
    const rect = els.stageCanvas.getBoundingClientRect();
    const x = clamp(((ev.clientX - rect.left) / Math.max(1, rect.width)) * state.width, 0, state.width);
    const y = clamp(((ev.clientY - rect.top) / Math.max(1, rect.height)) * state.height, 0, state.height);
    return { x, y };
  }

  function findRegionAtPoint(x, y) {
    // Prefer smallest box when nested (e.g. license plate inside vehicle box)
    let best = null;
    let bestArea = Infinity;
    for (const r of state.regions) {
      const b = r.box;
      if (x >= b.x0 && x <= b.x1 && y >= b.y0 && y <= b.y1) {
        const area = (b.x1 - b.x0) * (b.y1 - b.y0);
        if (area < bestArea) {
          bestArea = area;
          best = r;
        }
      }
    }
    return best;
  }

  const MODE_CYCLE = ["pixelate", "blur", "bar", "none"];

  els.stageCanvas.addEventListener("pointerdown", (ev) => {
    if (!state.srcRgba || ev.button !== 0) return;
    const pt = clientToCanvasPoint(ev);
    if (state.canvasTool === "brush") {
      els.stageCanvas.setPointerCapture?.(ev.pointerId);
      state.dragRect = { x0: pt.x, y0: pt.y, x1: pt.x, y1: pt.y };
      paintStageCanvas();
      return;
    }

    const hit = findRegionAtPoint(pt.x, pt.y);
    if (hit) {
      state.selectedRegionId = hit.id;
      const nextIdx = (MODE_CYCLE.indexOf(hit.mode) + 1) % MODE_CYCLE.length;
      hit.mode = MODE_CYCLE[nextIdx];
      renderRegionLedger();
      void recompositeRedactions();
      setStatus(`Toggled "${hit.label}" to ${hit.mode === "none" ? "Unredacted (Keep)" : hit.mode}.`);
    }
  });

  els.stageCanvas.addEventListener("pointermove", (ev) => {
    if (!state.dragRect) return;
    const pt = clientToCanvasPoint(ev);
    state.dragRect.x1 = pt.x;
    state.dragRect.y1 = pt.y;
    paintStageCanvas();
  });

  function finishManualBrush(ev) {
    if (!state.dragRect) return;
    const r = state.dragRect;
    state.dragRect = null;
    try { els.stageCanvas.releasePointerCapture?.(ev.pointerId); } catch { /* ignore */ }
    const x0 = Math.round(Math.min(r.x0, r.x1));
    const y0 = Math.round(Math.min(r.y0, r.y1));
    const x1 = Math.round(Math.max(r.x0, r.x1));
    const y1 = Math.round(Math.max(r.y0, r.y1));
    if (x1 - x0 < 12 || y1 - y0 < 12) {
      paintStageCanvas();
      return;
    }
    const id = `manual-${state.manualSeq++}`;
    state.regions.unshift({
      id,
      stage: "manual",
      category: "manual",
      label: `Manual zone #${state.manualSeq - 1}`,
      detail: "User-drawn manual privacy region",
      score: 1,
      box: { x0, y0, x1, y1 },
      mode: state.brushMode,
    });
    state.selectedRegionId = id;
    renderRegionLedger();
    void recompositeRedactions();
    setStatus(`Added manual ${state.brushMode} privacy box (${x1 - x0}×${y1 - y0} px).`);
  }

  els.stageCanvas.addEventListener("pointerup", finishManualBrush);
  els.stageCanvas.addEventListener("pointercancel", finishManualBrush);

  els.stageCanvas.addEventListener("keydown", (ev) => {
    if (state.regions.length === 0) return;
    if (ev.key === "ArrowRight" || ev.key === "ArrowDown") {
      ev.preventDefault();
      const idx = state.regions.findIndex((r) => r.id === state.selectedRegionId);
      state.selectedRegionId = state.regions[(idx + 1) % state.regions.length].id;
      paintStageCanvas();
      renderRegionLedger();
    } else if (ev.key === "ArrowLeft" || ev.key === "ArrowUp") {
      ev.preventDefault();
      const idx = state.regions.findIndex((r) => r.id === state.selectedRegionId);
      state.selectedRegionId = state.regions[(idx - 1 + state.regions.length) % state.regions.length].id;
      paintStageCanvas();
      renderRegionLedger();
    } else if (ev.key === "Enter" || ev.key === " ") {
      ev.preventDefault();
      const cur = state.regions.find((r) => r.id === state.selectedRegionId) || state.regions[0];
      if (cur) {
        cur.mode = MODE_CYCLE[(MODE_CYCLE.indexOf(cur.mode) + 1) % MODE_CYCLE.length];
        renderRegionLedger();
        void recompositeRedactions();
      }
    }
  });

  // ── Zero-EXIF Export & Declarative Audit Dialog ───────────────────────────

  function buildCurrentManifestJson(includeOcrText = state.includeOcrInManifest) {
    return buildRedactionManifestJson({
      sceneName: state.sceneName,
      sourceKind: state.sourceKind,
      width: state.width,
      height: state.height,
      strength: state.strength,
      padPx: state.padPx,
      includeOcrText,
      rfdetrMeta: {
        device: state.rfdetrDevice,
        dtype: state.rfdetrDtype,
        inferMs: state.lastRfdetrMs,
      },
      ocrMeta: {
        detMs: state.lastOcrDetMs,
        recMs: state.lastOcrRecMs,
      },
      yunetMeta: {
        inferMs: state.lastYunetMs,
      },
      regions: state.regions,
      nanCount: state.nanCount,
    });
  }

  function refreshExportDialog() {
    const json = buildCurrentManifestJson(state.includeOcrInManifest);
    const activeCount = state.regions.filter((r) => r.mode !== "none").length;
    els.exportDialogSub.textContent =
      `${state.sceneName} · ${state.width}×${state.height} · ${activeCount} masked region(s) · EXIF/GPS stripped`;
    els.includeOcrSwitchBtn.setAttribute("aria-checked", String(state.includeOcrInManifest));
    els.includeOcrSwitchBtn.textContent = state.includeOcrInManifest
      ? "OCR Text: Included"
      : "OCR Text: Omitted (Private)";
    els.manifestPreview.textContent = json;
  }

  async function exportCleanImage(format = "png") {
    if (!state.srcRgba) return;
    await yieldToMain();
    // Clean offscreen canvas re-encode mathematically strips ALL JPEG EXIF, GPS, XMP, and IPTC metadata.
    const cleanCanvas = document.createElement("canvas");
    cleanCanvas.width = state.width;
    cleanCanvas.height = state.height;
    const cctx = cleanCanvas.getContext("2d");
    const rgba = state.redactedRgba || state.srcRgba;
    cctx.putImageData(new ImageData(rgba, state.width, state.height), 0, 0);
    const mime = format === "webp" ? "image/webp" : "image/png";
    const ext = format === "webp" ? "webp" : "png";
    const blob = await canvasToBlob(cleanCanvas, mime, 0.92);
    const safeSlug = state.sceneName.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "") || "street";
    triggerDownload(blob, `${safeSlug}-redacted-no-exif.${ext}`);
    setStatus(
      `Exported zero-EXIF ${ext.toUpperCase()} (${Math.round(blob.size / 1024)} KB) strictly on-device.`,
    );
  }

  function exportManifestDownload() {
    const json = buildCurrentManifestJson(state.includeOcrInManifest);
    const blob = new Blob([json], { type: "application/json; charset=utf-8" });
    const safeSlug = state.sceneName.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "") || "street";
    triggerDownload(blob, `${safeSlug}-redaction-manifest.json`);
    setStatus("Downloaded OWASP-safe redaction audit manifest (.json).");
  }

  // ── UI Event Wiring ───────────────────────────────────────────────────────

  for (const preset of SCENE_PRESETS) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "sb-scene-btn";
    btn.dataset.scene = preset.id;
    btn.setAttribute("aria-pressed", String(preset.id === state.sceneId));
    const title = document.createElement("strong");
    title.textContent = preset.label;
    const sub = document.createElement("span");
    sub.textContent = preset.subtitle;
    btn.append(title, sub);
    btn.addEventListener("click", () => {
      void loadScenePreset(preset.id, { autoSweep: allThreeReady() });
    });
    els.scenePresetRow.append(btn);
  }

  els.sweepPrimaryBtn.addEventListener("click", () => {
    void runTriPassSweep();
  });

  for (const btn of els.toolGroup.querySelectorAll("button[data-tool]")) {
    btn.addEventListener("click", () => {
      state.canvasTool = btn.dataset.tool === "brush" ? "brush" : "inspect";
      updateControls();
    });
  }

  for (const btn of els.brushStyleGroup.querySelectorAll("button[data-brush-mode]")) {
    btn.addEventListener("click", () => {
      state.brushMode = btn.dataset.brushMode || "pixelate";
      updateControls();
    });
  }

  els.overlaysToggleBtn.addEventListener("click", () => {
    state.showOverlays = !state.showOverlays;
    paintStageCanvas();
    updateControls();
  });

  els.compareToggleBtn.addEventListener("click", () => {
    state.compareOriginal = !state.compareOriginal;
    paintStageCanvas();
    updateControls();
  });

  els.undoManualBtn.addEventListener("click", () => {
    const idx = state.regions.findIndex((r) => r.category === "manual");
    if (idx >= 0) {
      state.regions.splice(idx, 1);
      renderRegionLedger();
      void recompositeRedactions();
    }
  });

  els.clearManualBtn.addEventListener("click", () => {
    state.regions = state.regions.filter((r) => r.category !== "manual");
    renderRegionLedger();
    void recompositeRedactions();
  });

  els.policyPlatesBtn.addEventListener("click", () => applyRedactionPolicy("plates-signs"));
  els.policyVehiclesBtn.addEventListener("click", () => applyRedactionPolicy("redact-vehicles"));
  els.policyKeepBtn.addEventListener("click", () => applyRedactionPolicy("keep-all"));

  els.strengthInput.addEventListener("input", () => {
    state.strength = clamp(Number(els.strengthInput.value), 4, 32);
    updateControls();
    void recompositeRedactions();
  });

  els.paddingInput.addEventListener("input", () => {
    state.padPx = clamp(Number(els.paddingInput.value), 0, 16);
    updateControls();
    void recompositeRedactions();
  });

  els.exportPngBtn.addEventListener("click", () => { void exportCleanImage("png"); });
  els.exportWebpBtn.addEventListener("click", () => { void exportCleanImage("webp"); });
  els.dialogDownloadPngBtn.addEventListener("click", () => { void exportCleanImage("png"); });
  els.dialogDownloadWebpBtn.addEventListener("click", () => { void exportCleanImage("webp"); });
  els.dialogDownloadJsonBtn.addEventListener("click", exportManifestDownload);

  els.dialogCopyJsonBtn.addEventListener("click", async () => {
    const json = buildCurrentManifestJson(state.includeOcrInManifest);
    if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
      try {
        await navigator.clipboard.writeText(json);
        setStatus("Copied OWASP-safe redaction manifest JSON to clipboard.");
        return;
      } catch { /* fall through */ }
    }
    setStatus("Clipboard write unavailable — use Download Manifest .json instead.", { err: true });
  });

  els.includeOcrSwitchBtn.addEventListener("click", () => {
    state.includeOcrInManifest = !state.includeOcrInManifest;
    refreshExportDialog();
  });

  // Declarative <dialog closedby="any"> progressive fallback
  els.openManifestDialogBtn.addEventListener("click", () => {
    refreshExportDialog();
    if (!("commandForElement" in HTMLButtonElement.prototype) && !els.exportDialog.open) {
      els.exportDialog.showModal?.();
    }
  });
  els.exportDialogCloseBtn.addEventListener("click", () => {
    if (!("commandForElement" in HTMLButtonElement.prototype) && els.exportDialog.open) {
      els.exportDialog.close();
    }
  });
  els.exportDialogDoneBtn.addEventListener("click", () => {
    if (!("commandForElement" in HTMLButtonElement.prototype) && els.exportDialog.open) {
      els.exportDialog.close();
    }
  });
  els.exportDialog.addEventListener("click", (ev) => {
    if (ev.target === els.exportDialog && els.exportDialog.open) els.exportDialog.close();
  });

  // File input, drag-drop, clipboard paste, and PWA file_handlers launchQueue
  els.photoFileInput.addEventListener("change", () => {
    if (els.photoFileInput.files?.[0]) {
      void handleIncomingFile(els.photoFileInput.files[0]);
      els.photoFileInput.value = "";
    }
  });

  els.workspace.addEventListener("dragover", (ev) => {
    ev.preventDefault();
    els.workspace.dataset.dropHover = "true";
  });
  els.workspace.addEventListener("dragleave", (ev) => {
    if (!els.workspace.contains(ev.relatedTarget)) {
      delete els.workspace.dataset.dropHover;
    }
  });
  els.workspace.addEventListener("drop", (ev) => {
    ev.preventDefault();
    delete els.workspace.dataset.dropHover;
    if (ev.dataTransfer?.files?.[0]) void handleIncomingFile(ev.dataTransfer.files[0]);
  });

  window.addEventListener("paste", (ev) => {
    const file = ev.clipboardData?.files?.[0];
    if (file) void handleIncomingFile(file);
  });

  if (globalThis.launchQueue && typeof globalThis.launchQueue.setConsumer === "function") {
    globalThis.launchQueue.setConsumer(async (launchParams) => {
      const handle = launchParams?.files?.[0];
      if (!handle) return;
      try {
        const file = await handle.getFile();
        if (file) void handleIncomingFile(file);
      } catch { /* ignore unreadable handle */ }
    });
  }

  // ── Shared Model Loaders (Literal Quoted modelIds + Tucked Model Pack) ────

  const rfdetrLoader = createModelLoader({
    mount: els.loaderRfdetr,
    group: false,
    model: {
      modelId: "onnx-community/rfdetr_nano-ONNX",
      runtime: "transformers.js 4.3.2",
      dtype: initialRfdetrDtype,
      sizeMB: initialRfdetrSizeMB,
      requiresWebGPU: false,
    },
    load: async (onProgress) => rfdetrClient.load(onProgress, { preferredDevice: "auto" }),
    onReady: (info) => {
      state.rfdetrReady = true;
      state.rfdetrDevice = info?.device || state.rfdetrDevice;
      state.rfdetrDtype = info?.dtype || state.rfdetrDtype;
      updateControls();
    },
    dispose: async () => rfdetrClient.dispose("RF-DETR Nano released from memory"),
    onDispose: () => {
      state.rfdetrReady = false;
      updateControls();
    },
  });

  const ppocrv6Loader = createModelLoader({
    mount: els.loaderPpocrv6,
    group: false,
    model: {
      modelId: "PaddlePaddle/PP-OCRv6_small_det_onnx",
      runtime: "onnxruntime-web 1.21.0",
      dtype: "fp32",
      sizeMB: PPOCRV6_TOTAL_SIZE_MB,
      requiresWebGPU: false,
    },
    load: async (onProgress) => ppocrv6Client.load(onProgress),
    onReady: () => {
      state.ocrReady = true;
      updateControls();
    },
    dispose: async () => ppocrv6Client.dispose("PP-OCRv6 Small released from memory"),
    onDispose: () => {
      state.ocrReady = false;
      updateControls();
    },
  });

  const yunetLoader = createModelLoader({
    mount: els.loaderYunet,
    group: false,
    model: {
      modelId: "opencv/face_detection_yunet",
      runtime: "onnxruntime-web 1.21.0",
      dtype: "fp32",
      sizeMB: YUNET_SIZE_MB,
      requiresWebGPU: false,
    },
    load: async (onProgress) => yunetClient.load(onProgress),
    onReady: () => {
      state.yunetReady = true;
      updateControls();
    },
    dispose: async () => yunetClient.dispose("YuNet Face Detector released from memory"),
    onDispose: () => {
      state.yunetReady = false;
      updateControls();
    },
  });

  if (typeof createModelPack === "function" && els.modelPackMount) {
    createModelPack({
      mount: els.modelPackMount,
      loaders: [rfdetrLoader, ppocrv6Loader, yunetLoader],
      tuckIndividual: true,
      concurrency: 1,
      title: "Street Blur Tri-Pass Pack (RF-DETR Nano + PP-OCRv6 Small + YuNet)",
    });
  }

  // Register WebMCP imperative tools with pagehide cleanup
  const webMcp = registerStreetBlurWebMcpTools({
    getState: () => state,
    applySceneAndPolicy: async ({ sceneId, policy, strength }) => {
      if (sceneId) await loadScenePreset(sceneId, { autoSweep: false });
      if (Number.isFinite(strength)) {
        state.strength = clamp(Number(strength), 4, 32);
        els.strengthInput.value = String(state.strength);
      }
      if (policy) applyRedactionPolicy(policy);
      return { ok: true, sceneId: state.sceneId, regions: state.regions.length };
    },
    exportManifestJson: (includeOcrText) => buildCurrentManifestJson(includeOcrText),
  });
  window.addEventListener("pagehide", () => webMcp.cleanup(), { once: true });

  // Initial render
  updateHardwareBanner();
  await loadScenePreset(SCENE_PRESETS[0].id, { autoSweep: false });

  // Expose lightweight read-only diagnostic hook for automated Chrome verification
  globalThis.__streetBlurStudio = {
    getState: () => ({
      sceneId: state.sceneId,
      width: state.width,
      height: state.height,
      swept: state.swept,
      rfdetrReady: state.rfdetrReady,
      rfdetrDevice: state.rfdetrDevice,
      rfdetrDtype: state.rfdetrDtype,
      ocrReady: state.ocrReady,
      yunetReady: state.yunetReady,
      lastRfdetrMs: state.lastRfdetrMs,
      lastOcrDetMs: state.lastOcrDetMs,
      lastOcrRecMs: state.lastOcrRecMs,
      lastYunetMs: state.lastYunetMs,
      lastRenderMs: state.lastRenderMs,
      nanCount: state.nanCount,
      appliedCount: state.appliedCount,
      redactedCoveragePct: state.redactedCoveragePct,
      regions: state.regions.map((r) => ({
        id: r.id,
        stage: r.stage,
        category: r.category,
        label: r.label,
        mode: r.mode,
        score: r.score,
        box: r.box,
      })),
    }),
    runSweep: () => runTriPassSweep(),
    loadScene: (id) => loadScenePreset(id, { autoSweep: false }),
    applyPolicy: (p) => applyRedactionPolicy(p),
  };
}
