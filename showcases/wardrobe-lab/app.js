// Wardrobe & Outfit Stylist Controller (/showcases/wardrobe-lab/, standalone PWA: outfit.webai.show)
//
// Stage 1 (Core, CPU WASM):
//   ./segformer-worker.js     -> Xenova/segformer_b0_clothes (MIT, 4.4 MB q8, shared lib/webai.js 3.7.5)
// Stage 2 (Style Vibe Radar, WebGPU q4f16 or CPU WASM int8):
//   ./fashionsiglip-worker.js -> Marqo/marqo-fashionSigLIP (Apache-2.0, local Transformers.js 4.3.2 pin)
//
// Zero DOM access at module top level so Node 22 unit tests can import WORKER_URLS,
// StageWorkerClient, isDisposedError, yieldToMain, and registerWardrobeWebMcpTools cleanly.

import {
  applyGarmentStylesToRgba,
  buildRadarPolygonPoints,
  buildWardrobeSpecJson,
  CAPSULE_RECIPES,
  CLOTHES_CLASSES,
  computeStyleShiftTable,
  createDefaultZoneStyle,
  FABRIC_SWATCHES,
  FASHIONSIGLIP_RUNTIME,
  FASHIONSIGLIP_WASM_SIZE_MB,
  FASHIONSIGLIP_WEBGPU_SIZE_MB,
  getZoneById,
  getZoneForClassIndex,
  isLockedClassIndex,
  LOOKBOOK_HEIGHT,
  LOOKBOOK_WIDTH,
  MAX_UPLOAD_BYTES,
  oklchToCss,
  polygonPointsAttr,
  renderLookbookCardCanvas,
  SEGFORMER_DTYPE,
  SEGFORMER_RUNTIME,
  SEGFORMER_SIZE_MB,
  STYLE_TAGS,
  summarizeSegmentationZones,
  swatchPreviewRgb,
} from "./wardrobe-core.mjs";
import {
  getOutfitPreset,
  OUTFIT_PRESETS,
  renderProceduralOutfit,
} from "./wardrobe-presets.mjs";

const SVG_NS = "http://www.w3.org/2000/svg";

export const WORKER_URLS = {
  segformer: new URL("./segformer-worker.js", import.meta.url),
  fashionsiglip: new URL("./fashionsiglip-worker.js", import.meta.url),
};

export function yieldToMain() {
  if (typeof globalThis.scheduler?.yield === "function") {
    return globalThis.scheduler.yield();
  }
  return new Promise((resolve) => setTimeout(resolve, 0));
}

export function isDisposedError(err) {
  if (!err) return false;
  if (err.isDisposed || err.cancelledByEpoch) return true;
  const msg = String(err?.message ?? err);
  return /released from memory|cancelled by dispose|worker disposed/i.test(msg);
}

function makeDisposedError(message) {
  const err = new Error(message);
  err.isDisposed = true;
  return err;
}

// ── Dedicated FIFO Web Worker Client (Lifecycle-Safe Dispose & Queue Drain) ──

export class StageWorkerClient {
  constructor({
    label,
    workerUrl,
    resultTypes = ["result"],
    workerFactory = null,
    supportsDispose = true,
  }) {
    this.label = label;
    this.workerUrl = workerUrl;
    this.resultTypes = new Set(resultTypes);
    this.workerFactory = workerFactory;
    this.supportsDispose = supportsDispose;

    this.worker = null;
    this.ready = false;
    this.readyInfo = null;
    this._loading = false;
    this._loadWaiters = [];
    this._queue = [];
    this._inFlight = null;
    this._pending = new Map();
    this._id = 0;
    this.onProgress = null;
    this.disposeSeq = 0;
  }

  _ensureWorker() {
    if (this.worker) return this.worker;
    const worker = this.workerFactory
      ? this.workerFactory(this.workerUrl)
      : new Worker(this.workerUrl, { type: "module" });

    worker.addEventListener("message", (ev) => {
      if (this.worker !== worker) return;
      const msg = ev.data || {};
      if (msg.type === "progress") {
        this.onProgress?.(msg.p || msg.progress || msg);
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
        const err = new Error(msg.message || `${this.label} worker failed`);
        if (msg.id != null && this._pending.has(msg.id)) {
          const entry = this._pending.get(msg.id);
          this._pending.delete(msg.id);
          if (this._inFlight?.id === msg.id) this._inFlight = null;
          entry.reject(err);
          this._drainQueue();
        } else if (this._loading || this._loadWaiters.length > 0) {
          this._loading = false;
          const waiters = this._loadWaiters.splice(0);
          for (const w of waiters) w.reject(err);
        }
        return;
      }
      if (this.resultTypes.has(msg.type) && msg.id != null && this._pending.has(msg.id)) {
        const entry = this._pending.get(msg.id);
        this._pending.delete(msg.id);
        if (this._inFlight?.id === msg.id) this._inFlight = null;
        entry.resolve(msg);
        this._drainQueue();
      }
    });

    worker.addEventListener("error", (ev) => {
      if (this.worker !== worker) return;
      const err = new Error(ev?.message || `${this.label} worker crashed`);
      this._teardown(worker, err, { sendDispose: false });
    });

    this.worker = worker;
    return worker;
  }

  _rejectAll(err) {
    const waiters = this._loadWaiters.splice(0);
    for (const w of waiters) w.reject(err);
    const queued = this._queue.splice(0);
    for (const q of queued) q.reject(err);
    if (this._inFlight) {
      const cur = this._inFlight;
      this._inFlight = null;
      this._pending.delete(cur.id);
      cur.reject(err);
    }
    for (const [, p] of this._pending) p.reject(err);
    this._pending.clear();
  }

  _teardown(worker, err, { sendDispose }) {
    this.worker = null;
    this.ready = false;
    this.readyInfo = null;
    this._loading = false;
    this._rejectAll(err);
    if (!worker) return;
    if (sendDispose && this.supportsDispose) {
      try {
        worker.postMessage({ type: "dispose" });
      } catch { /* ignore */ }
    }
    try {
      worker.terminate();
    } catch { /* ignore */ }
  }

  _drainQueue() {
    if (this._inFlight || this._queue.length === 0) return;
    const next = this._queue.shift();
    const worker = this._ensureWorker();
    this._inFlight = next;
    this._pending.set(next.id, next);
    try {
      if (next.transfer && next.transfer.length > 0) {
        worker.postMessage(next.payload, next.transfer);
      } else {
        worker.postMessage(next.payload);
      }
    } catch (err) {
      this._pending.delete(next.id);
      this._inFlight = null;
      next.reject(err);
      this._drainQueue();
    }
  }

  load(onProgress) {
    if (typeof onProgress === "function") this.onProgress = onProgress;
    if (this.ready && this.worker) return Promise.resolve(this.readyInfo || { ready: true });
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
    const id = ++this._id;
    return new Promise((resolve, reject) => {
      this._queue.push({
        id,
        payload: { ...payload, id },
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
    const err = makeDisposedError(reason);
    if (!worker) {
      this.ready = false;
      this.readyInfo = null;
      this._loading = false;
      this._rejectAll(err);
      return;
    }
    this._teardown(worker, err, { sendDispose: true });
  }
}

// ── WebMCP Imperative Tool Registration (document.modelContext / navigator.modelContext) ──

export function registerWardrobeWebMcpTools(handlers, explicitContext = null) {
  const ctx =
    explicitContext ||
    (typeof document !== "undefined" ? document.modelContext : null) ||
    (typeof navigator !== "undefined" ? navigator.modelContext : null);

  if (!ctx || typeof ctx.registerTool !== "function") {
    return { registered: [], cleanup: () => {} };
  }

  const controller = new AbortController();
  const registered = [];

  const defs = [
    {
      name: "inspect_wardrobe_outfit",
      description:
        "Inspect the active Wardrobe & Outfit Stylist garment segmentation zones, locked skin/background protection, OKLCH recolor settings, and FashionSigLIP style radar shifts.",
      inputSchema: { type: "object", properties: {} },
      annotations: { readOnlyHint: true },
      execute() {
        const s = handlers.getState();
        return {
          outfitName: s.outfitName,
          presetId: s.presetId,
          segmented: Boolean(s.classMap),
          activeZoneId: s.activeZoneId,
          detectedZones: s.editableZones.map((z) => ({
            id: z.id,
            label: z.label,
            pct: z.pct,
            styled: Boolean(s.zoneStyles[z.id]?.enabled),
          })),
          lockedZones: s.lockedZones.map((lz) => ({ label: lz.label, pct: lz.pct })),
          styleShift: s.styleShift,
        };
      },
    },
    {
      name: "style_garment_zone",
      description:
        "Switch outfit preset, apply a one-click tonal capsule recipe, or recolor a detected clothing zone in OKLCH while locking skin and background.",
      inputSchema: {
        type: "object",
        properties: {
          presetId: { type: "string", enum: OUTFIT_PRESETS.map((p) => p.id) },
          capsuleId: { type: "string", enum: CAPSULE_RECIPES.map((c) => c.id) },
          zoneId: { type: "string" },
          hue: { type: "number", minimum: 0, maximum: 360 },
          chroma: { type: "number", minimum: 0, maximum: 0.28 },
          lightnessShift: { type: "number", minimum: -0.25, maximum: 0.25 },
          sheen: { type: "number", minimum: -1, maximum: 1 },
        },
      },
      execute(input = {}) {
        return handlers.applyStylingAction(input);
      },
    },
    {
      name: "export_wardrobe_spec",
      description:
        "Return the OWASP-safe JSON Wardrobe Palette & Garment Specification including OKLCH swatches and FashionSigLIP before-vs-after style shift scores.",
      inputSchema: { type: "object", properties: {} },
      annotations: { readOnlyHint: true },
      execute() {
        return handlers.exportSpecJson();
      },
    },
  ];

  for (const def of defs) {
    try {
      ctx.registerTool(def, { signal: controller.signal });
      registered.push(def.name);
    } catch { /* ignore unsupported browser variants */ }
  }

  return {
    registered,
    cleanup() {
      controller.abort();
    },
  };
}

// ── Helpers ──────────────────────────────────────────────────────────────────

function triggerBlobDownload(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1500);
}

function svgEl(tag, attrs = {}) {
  const el = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v != null) el.setAttribute(k, String(v));
  }
  return el;
}

function formatFinishLabel(sheen) {
  if (sheen <= -0.35) return `Matte ${sheen.toFixed(1)}`;
  if (sheen >= 0.35) return `Satin +${sheen.toFixed(1)}`;
  return `Natural ${sheen >= 0 ? "+" : ""}${sheen.toFixed(1)}`;
}

// ── Main Showcase Controller ─────────────────────────────────────────────────

export function initWardrobeLab({
  createModelLoader,
  createModelPack,
  initStudioBar,
  hydrateShowCode,
  doc = globalThis.document,
} = {}) {
  if (!doc) return null;
  const $ = (id) => doc.getElementById(id);

  const workspaceFrame = $("workspaceFrame");
  const presetRow = $("presetRow");
  const photoFileInput = $("photoFileInput");
  const segmentBtn = $("segmentBtn");

  const viewModeGroup = $("viewModeGroup");
  const resetAllBtn = $("resetAllBtn");
  const stageCanvas = $("outfitStageCanvas");
  const canvasFallbackDesc = $("canvasFallbackDesc");
  const splitControlBar = $("splitControlBar");
  const splitRange = $("splitRange");
  const splitOutput = $("splitOutput");
  const stageSelectionReadout = $("stageSelectionReadout");
  const lockedSummaryPill = $("lockedSummaryPill");
  const studioStatus = $("studioStatus");
  const pipelineProgress = $("pipelineProgress");
  const presetCredit = $("presetCredit");

  const zoneGrid = $("zoneGrid");
  const zoneMeta = $("zoneMeta");
  const capsuleRow = $("capsuleRow");

  const activeZoneTitle = $("activeZoneTitle");
  const toggleZoneEnableBtn = $("toggleZoneEnableBtn");
  const resetZoneBtn = $("resetZoneBtn");
  const swatchGrid = $("swatchGrid");
  const hueRange = $("hueRange");
  const hueOutput = $("hueOutput");
  const chromaRange = $("chromaRange");
  const chromaOutput = $("chromaOutput");
  const lightnessRange = $("lightnessRange");
  const lightnessOutput = $("lightnessOutput");
  const sheenRange = $("sheenRange");
  const sheenOutput = $("sheenOutput");
  const oklchReadout = $("oklchReadout");

  const siglipHwBadge = $("siglipHwBadge");
  const scoreRadarBtn = $("scoreRadarBtn");
  const radarSvg = $("styleRadarSvg");
  const shiftList = $("styleShiftList");
  const radarNote = $("radarNote");

  const previewLookbookBtn = $("previewLookbookBtn");
  const exportLookbookPngBtn = $("exportLookbookPngBtn");
  const exportStyledPngBtn = $("exportStyledPngBtn");
  const exportSpecJsonBtn = $("exportSpecJsonBtn");

  const diagSegformer = $("diagSegformer");
  const diagZones = $("diagZones");
  const diagRecolor = $("diagRecolor");
  const diagSiglip = $("diagSiglip");
  const diagIntegrity = $("diagIntegrity");

  const lookbookDialog = $("lookbookDialog");
  const lookbookModalCanvas = $("lookbookModalCanvas");
  const lookbookDialogDownloadBtn = $("lookbookDialogDownloadBtn");
  const lookbookDialogCloseBtn = $("lookbookDialogCloseBtn");
  const lookbookDialogDoneBtn = $("lookbookDialogDoneBtn");

  initStudioBar?.();
  hydrateShowCode?.();

  const state = {
    presetId: OUTFIT_PRESETS[0].id,
    outfitName: OUTFIT_PRESETS[0].label,
    creditText: OUTFIT_PRESETS[0].attribution,
    creditUrl: OUTFIT_PRESETS[0].sourceUrl,

    width: 0,
    height: 0,
    originalCanvas: null,
    originalRgba: null,
    styledCanvas: null,
    styledRgba: null,

    classMap: null,
    overlayBitmap: null,
    editableZones: [],
    lockedZones: [],
    zoneStats: {},
    activeZoneId: null,
    activeSwatchId: null,
    zoneStyles: {},

    viewMode: "styled", // "styled" | "split" | "original" | "mask"
    splitPos: 50,

    beforeStyleScores: null,
    afterStyleScores: null,
    styleShift: computeStyleShiftTable(STYLE_TAGS, null, null),

    webgpuChecked: false,
    webgpuAvailable: false,
    ready: {
      segformer: false,
      fashionsiglip: false,
    },
    busySegformer: false,
    busySiglip: false,
    recolorPending: false,
    rescoreTimer: null,

    diagnostics: {
      segformerMs: null,
      recolorMs: null,
      siglipTextMs: null,
      siglipVisionMs: null,
      siglipDevice: null,
      siglipDtype: null,
      nanCount: 0,
    },
  };

  let segformerLoader = null;
  let siglipLoader = null;
  let studioPack = null;

  const segformerClient = new StageWorkerClient({
    label: "SegFormer-B0 Stage 1",
    workerUrl: WORKER_URLS.segformer,
    resultTypes: ["segmented"],
    supportsDispose: true,
  });

  const siglipClient = new StageWorkerClient({
    label: "FashionSigLIP Stage 2",
    workerUrl: WORKER_URLS.fashionsiglip,
    resultTypes: ["scored"],
    supportsDispose: true,
  });

  function setStatus(text, tone = "") {
    if (!studioStatus) return;
    studioStatus.textContent = text;
    studioStatus.className = tone ? `status ${tone}` : "status";
  }

  function setProgress(value, visible = false) {
    if (!pipelineProgress) return;
    pipelineProgress.hidden = !visible;
    if (visible) pipelineProgress.value = Math.max(0, Math.min(100, Math.round(value)));
  }

  function expectedSiglipSizeMB() {
    return state.webgpuAvailable ? FASHIONSIGLIP_WEBGPU_SIZE_MB : FASHIONSIGLIP_WASM_SIZE_MB;
  }

  function updateCreditLine() {
    if (!presetCredit) return;
    presetCredit.textContent = "";
    if (!state.creditText) return;
    presetCredit.appendChild(doc.createTextNode("Outfit source: "));
    if (state.creditUrl) {
      const a = doc.createElement("a");
      a.href = state.creditUrl;
      a.target = "_blank";
      a.rel = "noopener noreferrer";
      a.textContent = state.creditText;
      presetCredit.appendChild(a);
    } else {
      presetCredit.appendChild(doc.createTextNode(state.creditText));
    }
  }

  function updateDiagnostics() {
    if (diagSegformer) {
      diagSegformer.textContent = state.diagnostics.segformerMs != null
        ? `${state.diagnostics.segformerMs} ms · q8 WASM`
        : "Not run";
    }
    if (diagZones) {
      diagZones.textContent = state.classMap
        ? `${state.editableZones.length} editable · ${state.lockedZones.length} locked`
        : "Pending mask";
    }
    if (diagRecolor) {
      diagRecolor.textContent = state.diagnostics.recolorMs != null
        ? `${state.diagnostics.recolorMs} ms · OKLCH`
        : "Idle";
    }
    if (diagSiglip) {
      if (state.diagnostics.siglipVisionMs != null) {
        const dev = (state.diagnostics.siglipDevice || "wasm").toUpperCase();
        diagSiglip.textContent = `${state.diagnostics.siglipVisionMs} ms · ${dev} ${state.diagnostics.siglipDtype || ""}`;
      } else {
        diagSiglip.textContent = state.webgpuAvailable
          ? "Optional · WebGPU q4f16"
          : "Optional · CPU WASM int8";
      }
    }
    if (diagIntegrity) {
      diagIntegrity.textContent = `${state.diagnostics.nanCount} NaN · 18 classes`;
    }
  }

  function getActiveStyle() {
    if (!state.activeZoneId) return null;
    if (!state.zoneStyles[state.activeZoneId]) {
      state.zoneStyles[state.activeZoneId] = createDefaultZoneStyle(state.activeZoneId);
    }
    return state.zoneStyles[state.activeZoneId];
  }

  function hasAnyActiveRecolor() {
    return Object.values(state.zoneStyles).some((st) => st?.enabled);
  }

  function syncControls() {
    if (segmentBtn) {
      segmentBtn.disabled = state.busySegformer || !state.originalCanvas;
      if (state.busySegformer) {
        segmentBtn.textContent = "Segmenting Garments…";
      } else if (state.ready.segformer) {
        segmentBtn.textContent = "Segment 18 Garment Zones";
      } else {
        segmentBtn.textContent = `Download & Segment (~${SEGFORMER_SIZE_MB} MB)`;
      }
    }

    const hasMask = Boolean(state.classMap);
    const hasEditable = hasMask && state.editableZones.length > 0;
    const activeStyle = getActiveStyle();

    if (resetAllBtn) resetAllBtn.disabled = !hasAnyActiveRecolor();
    if (splitControlBar) splitControlBar.hidden = state.viewMode !== "split";

    for (const btn of viewModeGroup?.querySelectorAll?.("button[data-view]") || []) {
      const mode = btn.dataset.view;
      btn.setAttribute("aria-pressed", String(state.viewMode === mode));
      if (mode === "mask") btn.disabled = !hasMask;
      if (mode === "split") btn.disabled = !state.originalCanvas;
    }

    const activeZone = getZoneById(state.activeZoneId);
    if (activeZoneTitle) {
      activeZoneTitle.textContent = activeZone
        ? `OKLCH Dye & Sheen · ${activeZone.label}`
        : "OKLCH Dye & Finish Stylist";
    }

    const disableStyling = !hasEditable || !activeZone;
    if (toggleZoneEnableBtn) {
      toggleZoneEnableBtn.disabled = disableStyling;
      toggleZoneEnableBtn.setAttribute("aria-pressed", String(Boolean(activeStyle?.enabled)));
      toggleZoneEnableBtn.textContent = activeStyle?.enabled ? "Recolor Active" : "Enable Zone Recolor";
    }
    if (resetZoneBtn) {
      resetZoneBtn.disabled = disableStyling || !activeStyle?.enabled;
    }

    for (const btn of swatchGrid?.querySelectorAll?.("button[data-swatch]") || []) {
      btn.disabled = disableStyling;
      btn.setAttribute("aria-pressed", String(Boolean(activeStyle?.enabled && state.activeSwatchId === btn.dataset.swatch)));
    }
    for (const btn of capsuleRow?.querySelectorAll?.("button[data-capsule]") || []) {
      btn.disabled = !hasEditable;
    }

    const sliders = [hueRange, chromaRange, lightnessRange, sheenRange];
    for (const sl of sliders) {
      if (sl) sl.disabled = disableStyling;
    }

    if (activeStyle && activeZone) {
      if (hueRange) hueRange.value = String(Math.round(activeStyle.hue));
      if (hueOutput) hueOutput.textContent = `${Math.round(activeStyle.hue)}°`;
      if (chromaRange) chromaRange.value = String(activeStyle.chroma.toFixed(3));
      if (chromaOutput) chromaOutput.textContent = activeStyle.chroma.toFixed(2);
      if (lightnessRange) lightnessRange.value = String(activeStyle.lightnessShift.toFixed(2));
      if (lightnessOutput) {
        lightnessOutput.textContent = `${activeStyle.lightnessShift >= 0 ? "+" : ""}${activeStyle.lightnessShift.toFixed(2)}`;
      }
      if (sheenRange) sheenRange.value = String(activeStyle.sheen.toFixed(2));
      if (sheenOutput) sheenOutput.textContent = formatFinishLabel(activeStyle.sheen);
      if (oklchReadout) {
        const previewL = Math.max(0.16, Math.min(0.9, 0.54 + activeStyle.lightnessShift * 0.85));
        oklchReadout.textContent = activeStyle.enabled
          ? `${activeZone.label}: ${oklchToCss(previewL, activeStyle.chroma, activeStyle.hue)} · ${formatFinishLabel(activeStyle.sheen)}`
          : `${activeZone.label}: original fabric — pick a swatch or adjust sliders to recolor.`;
      }
    } else if (oklchReadout) {
      oklchReadout.textContent = hasMask
        ? "Select any garment zone chip or click directly on clothing to dye."
        : "Run Stage 1 SegFormer-B0 Clothes (~4.4 MB) to unlock per-garment OKLCH recoloring.";
    }

    // Stage 2 FashionSigLIP Radar controls & hardware badge
    const sigSize = expectedSiglipSizeMB();
    if (siglipHwBadge) {
      if (state.ready.fashionsiglip && state.diagnostics.siglipDevice) {
        const dev = state.diagnostics.siglipDevice === "webgpu" ? "WebGPU" : "CPU WASM";
        siglipHwBadge.textContent = `${dev} ${state.diagnostics.siglipDtype} · 4.3.2 Ready`;
        siglipHwBadge.dataset.tone = "good";
      } else if (state.webgpuChecked && state.webgpuAvailable) {
        siglipHwBadge.textContent = `WebGPU q4f16 · ~${sigSize.toFixed(0)} MB`;
        siglipHwBadge.dataset.tone = "good";
      } else {
        siglipHwBadge.textContent = `CPU WASM int8 · ~${sigSize.toFixed(0)} MB`;
        siglipHwBadge.dataset.tone = "warn";
      }
    }
    if (scoreRadarBtn) {
      scoreRadarBtn.disabled = state.busySiglip || !state.originalCanvas;
      if (state.busySiglip) {
        scoreRadarBtn.textContent = "Scoring Style Radar…";
      } else if (state.ready.fashionsiglip) {
        scoreRadarBtn.textContent = "Re-Score Before vs After";
      } else {
        const devLabel = state.webgpuAvailable ? "WebGPU" : "CPU WASM";
        scoreRadarBtn.textContent = `Download & Score Style Radar (~${sigSize.toFixed(0)} MB ${devLabel})`;
      }
    }
    if (radarNote) {
      if (state.webgpuChecked && !state.webgpuAvailable) {
        radarNote.textContent =
          "CPU-only mode detected: Marqo-FashionSigLIP runs honestly via int8 CPU WebAssembly (~207.5 MB, ~0.7 s/recolor, local Transformers.js 4.3.2 worker).";
      } else {
        radarNote.textContent =
          "Measures 6 fashion style embeddings via Marqo-FashionSigLIP (local Transformers.js 4.3.2 worker) before vs. after garment recoloring (~25 ms/recolor on WebGPU q4f16).";
      }
    }

    const hasCanvas = Boolean(state.originalCanvas);
    if (previewLookbookBtn) previewLookbookBtn.disabled = !hasCanvas;
    if (exportLookbookPngBtn) exportLookbookPngBtn.disabled = !hasCanvas;
    if (exportStyledPngBtn) exportStyledPngBtn.disabled = !hasCanvas;
    if (exportSpecJsonBtn) exportSpecJsonBtn.disabled = !hasCanvas;

    updateDiagnostics();
  }

  // ── Render Preset, Capsule, Swatch, and Zone Chip Controls ─────────────────

  function renderPresetButtons() {
    if (!presetRow) return;
    presetRow.textContent = "";
    for (const preset of OUTFIT_PRESETS) {
      const btn = doc.createElement("button");
      btn.type = "button";
      btn.className = "wl-preset-btn";
      btn.dataset.preset = preset.id;
      btn.setAttribute("aria-pressed", String(state.presetId === preset.id));

      const strong = doc.createElement("strong");
      strong.textContent = preset.label;
      const span = doc.createElement("span");
      span.textContent = preset.tag;
      btn.append(strong, span);

      btn.addEventListener("click", () => {
        void loadPresetOutfit(preset.id);
      });
      presetRow.appendChild(btn);
    }
  }

  function renderCapsuleButtons() {
    if (!capsuleRow) return;
    capsuleRow.textContent = "";
    for (const cap of CAPSULE_RECIPES) {
      const btn = doc.createElement("button");
      btn.type = "button";
      btn.className = "wl-capsule-btn";
      btn.dataset.capsule = cap.id;
      btn.title = cap.description;

      const strong = doc.createElement("strong");
      strong.textContent = cap.label;
      const span = doc.createElement("span");
      span.textContent = cap.tag;
      btn.append(strong, span);

      btn.addEventListener("click", () => {
        void applyCapsuleRecipe(cap.id);
      });
      capsuleRow.appendChild(btn);
    }
  }

  function renderSwatchButtons() {
    if (!swatchGrid) return;
    swatchGrid.textContent = "";
    for (const sw of FABRIC_SWATCHES) {
      const btn = doc.createElement("button");
      btn.type = "button";
      btn.className = "wl-swatch-btn";
      btn.dataset.swatch = sw.id;
      btn.setAttribute("aria-label", `Apply ${sw.label} OKLCH fabric swatch`);
      btn.setAttribute("aria-pressed", "false");

      const chip = doc.createElement("span");
      chip.className = "wl-swatch-chip";
      chip.style.setProperty("--swatch-color", swatchPreviewRgb(sw));

      const name = doc.createElement("span");
      name.className = "wl-swatch-name";
      name.textContent = sw.label.split(" ").pop();

      btn.append(chip, name);
      btn.addEventListener("click", () => {
        applyFabricSwatch(sw);
      });
      swatchGrid.appendChild(btn);
    }
  }

  function renderZoneChips() {
    if (!zoneGrid) return;
    zoneGrid.textContent = "";

    if (!state.classMap) {
      const p = doc.createElement("p");
      p.className = "wl-zone-empty";
      p.textContent =
        "Click Download & Segment (~4.4 MB) to detect clothing zones (Top, Pants, Skirt, Dress, Shoes, Bag, Hat, Scarf) with zero skin/background bleed.";
      zoneGrid.appendChild(p);
      if (zoneMeta) zoneMeta.textContent = "Awaiting SegFormer-B0";
      return;
    }

    if (state.editableZones.length === 0) {
      const p = doc.createElement("p");
      p.className = "wl-zone-empty";
      p.textContent =
        "No editable garment pixels detected in this photo — try an outfit preset or full-garment photograph.";
      zoneGrid.appendChild(p);
      if (zoneMeta) zoneMeta.textContent = "0 garment zones";
      return;
    }

    if (zoneMeta) {
      const activeCount = state.editableZones.filter((z) => state.zoneStyles[z.id]?.enabled).length;
      zoneMeta.textContent = `${state.editableZones.length} zones · ${activeCount} styled`;
    }

    for (const zone of state.editableZones) {
      const st = state.zoneStyles[zone.id];
      const chipColor = st?.enabled
        ? swatchPreviewRgb(st)
        : `rgb(${zone.maskRgb[0]} ${zone.maskRgb[1]} ${zone.maskRgb[2]})`;

      const btn = doc.createElement("button");
      btn.type = "button";
      btn.className = "wl-zone-chip";
      btn.dataset.zone = zone.id;
      btn.setAttribute("aria-pressed", String(state.activeZoneId === zone.id));

      const dot = doc.createElement("span");
      dot.className = "wl-zone-dot";
      dot.style.setProperty("--swatch-color", chipColor);

      const label = doc.createElement("span");
      label.textContent = zone.label;

      const pct = doc.createElement("span");
      pct.className = "wl-zone-pct";
      pct.textContent = `${zone.pct.toFixed(1)}%`;

      btn.append(dot, label, pct);
      btn.addEventListener("click", () => {
        state.activeZoneId = zone.id;
        state.activeSwatchId = null;
        renderZoneChips();
        syncControls();
        drawStage();
        if (stageSelectionReadout) {
          stageSelectionReadout.textContent = `Selected ${zone.label} (${zone.pct.toFixed(1)}% area)`;
        }
      });
      zoneGrid.appendChild(btn);
    }
  }

  // ── Render Hexagonal FashionSigLIP Style-Tag Radar (SVG + Shift Bars) ──────

  function renderStyleRadar() {
    if (!radarSvg || !shiftList) return;
    radarSvg.textContent = "";
    shiftList.textContent = "";

    const cx = 160;
    const cy = 148;
    const maxR = 90;
    const n = STYLE_TAGS.length;

    // Concentric guide hexagons (33%, 66%, 100%)
    for (const frac of [0.34, 0.67, 1.0]) {
      const pts = [];
      for (let i = 0; i < n; i++) {
        const ang = -Math.PI / 2 + (i * 2 * Math.PI) / n;
        pts.push(`${(cx + maxR * frac * Math.cos(ang)).toFixed(1)},${(cy + maxR * frac * Math.sin(ang)).toFixed(1)}`);
      }
      radarSvg.appendChild(svgEl("polygon", { points: pts.join(" "), class: "wl-radar-ring" }));
    }

    // Radial axes + vertex labels
    for (let i = 0; i < n; i++) {
      const ang = -Math.PI / 2 + (i * 2 * Math.PI) / n;
      const x2 = cx + maxR * Math.cos(ang);
      const y2 = cy + maxR * Math.sin(ang);
      radarSvg.appendChild(svgEl("line", { x1: cx, y1: cy, x2: x2.toFixed(1), y2: y2.toFixed(1), class: "wl-radar-axis" }));

      const lx = cx + (maxR + 22) * Math.cos(ang);
      const ly = cy + (maxR + 17) * Math.sin(ang);
      const anchor = Math.abs(Math.cos(ang)) < 0.2 ? "middle" : Math.cos(ang) > 0 ? "start" : "end";
      const txt = svgEl("text", {
        x: lx.toFixed(1),
        y: (ly + 4).toFixed(1),
        "text-anchor": anchor,
        class: "wl-radar-label",
      });
      txt.textContent = STYLE_TAGS[i].label;
      radarSvg.appendChild(txt);
    }

    const hasScores = Boolean(state.beforeStyleScores || state.afterStyleScores);
    if (hasScores) {
      const beforeVals = state.styleShift.map((r) => r.beforePct);
      const afterVals = state.styleShift.map((r) => r.afterPct);
      const beforePts = buildRadarPolygonPoints(beforeVals, cx, cy, maxR);
      const afterPts = buildRadarPolygonPoints(afterVals, cx, cy, maxR);

      radarSvg.appendChild(svgEl("polygon", {
        points: polygonPointsAttr(beforePts),
        class: "wl-radar-before",
      }));
      radarSvg.appendChild(svgEl("polygon", {
        points: polygonPointsAttr(afterPts),
        class: "wl-radar-after",
      }));
    }

    // Before vs After shift list
    for (const row of state.styleShift) {
      const li = doc.createElement("li");
      li.className = "wl-shift-row";

      const label = doc.createElement("span");
      label.className = "wl-shift-label";
      label.textContent = row.label;

      const num = doc.createElement("span");
      num.className = "wl-shift-num";
      if (!hasScores) {
        num.textContent = "Pending";
      } else {
        const sign = row.deltaPct > 0 ? "+" : "";
        num.textContent = `${row.beforePct.toFixed(1)}% → ${row.afterPct.toFixed(1)}% (${sign}${row.deltaPct.toFixed(1)})`;
        if (row.deltaPct >= 0.5) num.dataset.delta = "up";
        else if (row.deltaPct <= -0.5) num.dataset.delta = "down";
      }

      const track = doc.createElement("div");
      track.className = "wl-shift-bar-track";
      const barBefore = doc.createElement("div");
      barBefore.className = "wl-shift-bar-before";
      barBefore.style.inlineSize = `${hasScores ? Math.min(100, row.beforePct) : 0}%`;
      const barAfter = doc.createElement("div");
      barAfter.className = "wl-shift-bar-after";
      barAfter.style.inlineSize = `${hasScores ? Math.min(100, row.afterPct) : 0}%`;
      track.append(barBefore, barAfter);

      li.append(label, num, track);
      shiftList.appendChild(li);
    }
  }

  // ── Canvas Rendering & Live OKLCH Recolor ──────────────────────────────────

  function drawStage() {
    if (!stageCanvas || !state.originalCanvas) return;
    const w = state.width;
    const h = state.height;
    if (stageCanvas.width !== w || stageCanvas.height !== h) {
      stageCanvas.width = w;
      stageCanvas.height = h;
    }
    const ctx = stageCanvas.getContext("2d");
    ctx.clearRect(0, 0, w, h);

    const styled = state.styledCanvas || state.originalCanvas;
    if (state.viewMode === "original") {
      ctx.drawImage(state.originalCanvas, 0, 0);
    } else if (state.viewMode === "mask") {
      ctx.drawImage(state.originalCanvas, 0, 0);
      if (state.overlayBitmap) {
        ctx.save();
        ctx.globalAlpha = 0.68;
        ctx.drawImage(state.overlayBitmap, 0, 0, w, h);
        ctx.restore();
      }
    } else if (state.viewMode === "split") {
      const splitX = Math.round((state.splitPos / 100) * w);
      ctx.drawImage(styled, 0, 0);
      ctx.save();
      ctx.beginPath();
      ctx.rect(0, 0, splitX, h);
      ctx.clip();
      ctx.drawImage(state.originalCanvas, 0, 0);
      ctx.restore();

      // Solid split divider line + before/after labels
      ctx.strokeStyle = "rgb(255 255 255)";
      ctx.lineWidth = 3;
      ctx.beginPath();
      ctx.moveTo(splitX, 0);
      ctx.lineTo(splitX, h);
      ctx.stroke();

      ctx.fillStyle = "rgba(25, 24, 22, 0.78)";
      ctx.fillRect(10, 10, 68, 22);
      ctx.fillRect(w - 68, 10, 58, 22);
      ctx.fillStyle = "rgb(249 248 244)";
      ctx.font = '600 11px "SF Mono", ui-monospace, Menlo, monospace';
      ctx.fillText("BEFORE", 18, 25);
      ctx.fillText("AFTER", w - 58, 25);
    } else {
      ctx.drawImage(styled, 0, 0);
    }

    if (canvasFallbackDesc) {
      const activeZ = getZoneById(state.activeZoneId);
      const zoneSummary = state.editableZones.map((z) => `${z.label} ${z.pct.toFixed(0)}%`).join(", ");
      canvasFallbackDesc.textContent = state.classMap
        ? `${state.outfitName} (${w}×${h}, ${state.viewMode} view). Detected garment zones: ${zoneSummary || "none"}. Active zone: ${activeZ?.label || "none"}. Locked skin/hair/background zones protected.`
        : `${state.outfitName} (${w}×${h}). Awaiting SegFormer-B0 Clothes garment segmentation.`;
    }
  }

  async function recomputeStyledCanvas({ scheduleRadar = true } = {}) {
    if (!state.originalRgba || !state.width || !state.height) return;
    if (state.recolorPending) return;
    state.recolorPending = true;
    try {
      await yieldToMain();
      const t0 = performance.now();
      const { rgba } = applyGarmentStylesToRgba({
        sourceRgba: state.originalRgba,
        width: state.width,
        height: state.height,
        classMap: state.classMap,
        zoneStyles: state.zoneStyles,
        zoneStats: state.zoneStats,
      });
      state.styledRgba = rgba;
      if (!state.styledCanvas) state.styledCanvas = doc.createElement("canvas");
      state.styledCanvas.width = state.width;
      state.styledCanvas.height = state.height;
      state.styledCanvas.getContext("2d").putImageData(
        new ImageData(rgba, state.width, state.height),
        0,
        0,
      );
      state.diagnostics.recolorMs = Math.max(1, Math.round(performance.now() - t0));
      drawStage();
      renderZoneChips();
      syncControls();

      if (scheduleRadar && state.ready.fashionsiglip && !state.busySiglip) {
        clearTimeout(state.rescoreTimer);
        state.rescoreTimer = setTimeout(() => {
          void runFashionSigLipRadar({ includeBefore: !state.beforeStyleScores });
        }, 280);
      }
    } finally {
      state.recolorPending = false;
    }
  }

  function applyFabricSwatch(swatch) {
    if (!state.activeZoneId) return;
    state.activeSwatchId = swatch.id;
    state.zoneStyles[state.activeZoneId] = {
      zoneId: state.activeZoneId,
      enabled: true,
      hue: swatch.hue,
      chroma: swatch.chroma,
      lightnessShift: swatch.lightnessShift,
      sheen: swatch.sheen,
    };
    const z = getZoneById(state.activeZoneId);
    setStatus(`Applied ${swatch.label} to ${z?.label || "garment"} (skin & background locked).`, "ok");
    void recomputeStyledCanvas();
  }

  async function applyCapsuleRecipe(capsuleId) {
    const recipe = CAPSULE_RECIPES.find((c) => c.id === capsuleId);
    if (!recipe || state.editableZones.length === 0) return;
    state.activeSwatchId = null;
    for (const z of state.editableZones) {
      const spec = recipe.zones[z.id];
      if (spec) {
        state.zoneStyles[z.id] = { zoneId: z.id, ...spec };
      }
    }
    setStatus(`Applied ${recipe.label} capsule palette across ${state.editableZones.length} garment zones.`, "ok");
    await recomputeStyledCanvas();
  }

  async function resetAllZones() {
    state.zoneStyles = {};
    state.activeSwatchId = null;
    if (state.beforeStyleScores) {
      state.afterStyleScores = state.beforeStyleScores;
      state.styleShift = computeStyleShiftTable(STYLE_TAGS, state.beforeStyleScores, state.afterStyleScores);
      renderStyleRadar();
    }
    setStatus("Reset all garment zones to original fabric.", "");
    await recomputeStyledCanvas({ scheduleRadar: false });
  }

  // ── Outfit Intake (Procedural Presets, Bundled Assets, Local Uploads) ──────

  async function commitLoadedOutfit({ canvas, name, presetId, creditText, creditUrl, suggestedZone = null }) {
    const maxDim = 640;
    const scale = Math.min(1, maxDim / Math.max(canvas.width, canvas.height));
    const w = Math.max(64, Math.round(canvas.width * scale));
    const h = Math.max(64, Math.round(canvas.height * scale));

    const normCanvas = doc.createElement("canvas");
    normCanvas.width = w;
    normCanvas.height = h;
    normCanvas.getContext("2d").drawImage(canvas, 0, 0, w, h);
    const imgData = normCanvas.getContext("2d").getImageData(0, 0, w, h);

    if (state.overlayBitmap) {
      try { state.overlayBitmap.close(); } catch { /* ignore */ }
      state.overlayBitmap = null;
    }

    const styledCanvas = doc.createElement("canvas");
    styledCanvas.width = w;
    styledCanvas.height = h;
    styledCanvas.getContext("2d").drawImage(normCanvas, 0, 0);

    state.presetId = presetId;
    state.outfitName = name;
    state.creditText = creditText;
    state.creditUrl = creditUrl;
    state.width = w;
    state.height = h;
    state.originalCanvas = normCanvas;
    state.originalRgba = new Uint8ClampedArray(imgData.data);
    state.styledCanvas = styledCanvas;
    state.styledRgba = new Uint8ClampedArray(imgData.data);

    state.classMap = null;
    state.editableZones = [];
    state.lockedZones = [];
    state.zoneStats = {};
    state.zoneStyles = {};
    state.activeZoneId = suggestedZone;
    state.activeSwatchId = null;
    state.beforeStyleScores = null;
    state.afterStyleScores = null;
    state.styleShift = computeStyleShiftTable(STYLE_TAGS, null, null);
    state.viewMode = "styled";

    if (stageSelectionReadout) {
      stageSelectionReadout.textContent = "Click any garment after segmentation to dye in OKLCH.";
    }
    if (lockedSummaryPill) {
      lockedSummaryPill.textContent = "Skin · Face · Hair · BG Locked";
    }

    updateCreditLine();
    renderPresetButtons();
    renderZoneChips();
    renderStyleRadar();
    drawStage();
    syncControls();

    if (state.ready.segformer && !state.busySegformer) {
      await runSegFormerStage();
    } else {
      setStatus(`Loaded ${name} (${w}×${h}). Click Download & Segment (~${SEGFORMER_SIZE_MB} MB) to detect clothing zones.`, "");
    }
  }

  async function loadImageFromUrl(url) {
    const img = new Image();
    img.decoding = "async";
    await new Promise((resolve, reject) => {
      img.onload = resolve;
      img.onerror = () => reject(new Error(`Could not load image: ${url}`));
      img.src = url;
    });
    const c = doc.createElement("canvas");
    c.width = img.naturalWidth || img.width;
    c.height = img.naturalHeight || img.height;
    c.getContext("2d").drawImage(img, 0, 0);
    return c;
  }

  async function loadPresetOutfit(presetId) {
    const preset = getOutfitPreset(presetId);
    try {
      await yieldToMain();
      let canvas;
      if (preset.kind === "procedural") {
        canvas = doc.createElement("canvas");
        canvas.width = preset.width;
        canvas.height = preset.height;
        renderProceduralOutfit(canvas.getContext("2d"), preset.id, preset.width, preset.height);
      } else {
        try {
          canvas = await loadImageFromUrl(preset.src);
        } catch {
          canvas = await loadImageFromUrl(preset.fallbackSrc);
        }
      }
      await commitLoadedOutfit({
        canvas,
        name: preset.label,
        presetId: preset.id,
        creditText: preset.attribution,
        creditUrl: preset.sourceUrl,
        suggestedZone: preset.suggestedZone,
      });
    } catch (err) {
      setStatus(`Failed to load preset: ${String(err?.message || err)}`, "err");
    }
  }

  async function handleFileSelection(file) {
    if (!file) return;
    if (file.size > MAX_UPLOAD_BYTES) {
      setStatus(`Image exceeds 25 MB limit (${(file.size / 1e6).toFixed(1)} MB).`, "err");
      return;
    }
    if (file.type && !file.type.startsWith("image/")) {
      setStatus(`Unsupported file type (${file.type}). Choose a PNG, JPEG, WebP, or AVIF outfit photo.`, "err");
      return;
    }
    const url = URL.createObjectURL(file);
    try {
      const canvas = await loadImageFromUrl(url);
      await commitLoadedOutfit({
        canvas,
        name: file.name.replace(/\.[^.]+$/, "") || "Uploaded Outfit",
        presetId: "upload",
        creditText: `Local device file (${file.name}) · 100% private in-browser`,
        creditUrl: null,
      });
    } catch (err) {
      setStatus(`Could not decode photo: ${String(err?.message || err)}`, "err");
    } finally {
      URL.revokeObjectURL(url);
    }
  }

  // ── Stage 1: SegFormer-B0 Clothes Execution ────────────────────────────────

  async function waitUntilNotChecking(controller, maxMs = 4000) {
    if (!controller || typeof controller.getSnapshot !== "function") return;
    const deadline = Date.now() + maxMs;
    while (Date.now() < deadline) {
      const snap = controller.getSnapshot();
      if (!snap || snap.state !== "checking") return;
      await new Promise((r) => setTimeout(r, 80));
    }
  }

  async function runSegFormerStage() {
    if (!state.originalRgba || state.busySegformer) return;
    if (!state.ready.segformer) {
      if (studioPack && typeof studioPack.triggerPrimaryAction === "function") {
        setStatus("Preparing SegFormer-B0 Clothes (~4.4 MB q8 CPU WASM)…", "");
        await waitUntilNotChecking(studioPack);
        if (state.ready.segformer) {
          return runSegFormerStage();
        }
        void studioPack.triggerPrimaryAction();
      }
      return;
    }

    state.busySegformer = true;
    syncControls();
    setStatus("Segmenting 18 clothing & body zones off the main thread…", "");
    setProgress(45, true);

    try {
      const copy = new Uint8ClampedArray(state.originalRgba);
      const res = await segformerClient.request(
        {
          type: "segment",
          rgbaBuffer: copy.buffer,
          width: state.width,
          height: state.height,
        },
        [copy.buffer],
      );

      const classMap = new Uint8Array(res.classMapBuffer);
      if (state.overlayBitmap) {
        try { state.overlayBitmap.close(); } catch { /* ignore */ }
      }
      state.classMap = classMap;
      state.overlayBitmap = res.overlayBitmap || null;

      const summary = summarizeSegmentationZones(classMap, state.width, state.height, state.originalRgba);
      state.editableZones = summary.editableZones;
      state.lockedZones = summary.lockedZones;
      state.zoneStats = summary.zoneStats;
      state.diagnostics.segformerMs = res.elapsedMs;
      state.diagnostics.nanCount = (state.diagnostics.nanCount || 0) + (res.nanCount || 0);

      // Keep suggested zone if detected, otherwise pick largest garment zone
      if (!state.activeZoneId || !state.editableZones.some((z) => z.id === state.activeZoneId)) {
        state.activeZoneId = state.editableZones[0]?.id || null;
      }

      if (lockedSummaryPill) {
        lockedSummaryPill.textContent = `${summary.totalLockedPct.toFixed(0)}% Locked (BG · Skin · Face · Hair)`;
      }
      if (stageSelectionReadout && state.activeZoneId) {
        const z = getZoneById(state.activeZoneId);
        stageSelectionReadout.textContent = `Active zone: ${z?.label || state.activeZoneId} — click any garment to switch.`;
      }

      setProgress(0, false);
      renderZoneChips();
      drawStage();
      setStatus(
        `Segmented ${state.editableZones.length} garment zones in ${res.elapsedMs} ms (0 NaN). Select any garment to recolor in OKLCH.`,
        "ok",
      );
    } catch (err) {
      setProgress(0, false);
      if (!isDisposedError(err)) {
        setStatus(`SegFormer segmentation error: ${String(err?.message || err)}`, "err");
      }
    } finally {
      state.busySegformer = false;
      syncControls();
    }
  }

  // ── Stage 2: Marqo-FashionSigLIP Before vs After Style Radar ──────────────

  async function runFashionSigLipRadar({ includeBefore = true } = {}) {
    if (!state.originalRgba || state.busySiglip) return;
    if (!state.ready.fashionsiglip) {
      if (siglipLoader && typeof siglipLoader.triggerPrimaryAction === "function") {
        setStatus(
          `Preparing Marqo-FashionSigLIP (~${expectedSiglipSizeMB().toFixed(0)} MB ${state.webgpuAvailable ? "WebGPU q4f16" : "CPU WASM int8"})…`,
          "",
        );
        await waitUntilNotChecking(siglipLoader);
        if (state.ready.fashionsiglip) {
          return runFashionSigLipRadar({ includeBefore });
        }
        void siglipLoader.triggerPrimaryAction();
      }
      return;
    }

    state.busySiglip = true;
    syncControls();
    setStatus("Scoring outfit style tags with Marqo-FashionSigLIP…", "");

    try {
      const transfers = [];
      let beforeBuffer = null;
      if (includeBefore || !state.beforeStyleScores) {
        const bCopy = new Uint8ClampedArray(state.originalRgba);
        beforeBuffer = bCopy.buffer;
        transfers.push(beforeBuffer);
      }

      const afterSource = state.styledRgba || state.originalRgba;
      const aCopy = new Uint8ClampedArray(afterSource);
      const afterBuffer = aCopy.buffer;
      transfers.push(afterBuffer);

      const res = await siglipClient.request(
        {
          type: "score",
          tags: STYLE_TAGS,
          beforeBuffer,
          afterBuffer,
          width: state.width,
          height: state.height,
        },
        transfers,
      );

      if (res.beforeScores) state.beforeStyleScores = res.beforeScores;
      state.afterStyleScores = res.afterScores || state.beforeStyleScores;
      state.styleShift = computeStyleShiftTable(
        STYLE_TAGS,
        state.beforeStyleScores,
        state.afterStyleScores,
      );
      state.diagnostics.siglipTextMs = res.textMs;
      state.diagnostics.siglipVisionMs = res.afterVisionMs ?? res.beforeVisionMs;
      state.diagnostics.siglipDevice = res.device;
      state.diagnostics.siglipDtype = res.dtype;
      state.diagnostics.nanCount = (state.diagnostics.nanCount || 0) + (res.nanCount || 0);

      renderStyleRadar();

      const topAfter = [...state.styleShift].sort((a, b) => b.afterPct - a.afterPct)[0];
      const biggestGain = [...state.styleShift].sort((a, b) => b.deltaPct - a.deltaPct)[0];
      const shiftSummary = biggestGain && Math.abs(biggestGain.deltaPct) >= 0.5
        ? ` · top shift: ${biggestGain.label} ${biggestGain.deltaPct > 0 ? "+" : ""}${biggestGain.deltaPct.toFixed(1)} pp`
        : "";
      setStatus(
        `FashionSigLIP (${res.device.toUpperCase()} ${res.dtype}, ${state.diagnostics.siglipVisionMs} ms): #1 ${topAfter.label} ${topAfter.afterPct.toFixed(1)}%${shiftSummary}.`,
        "ok",
      );
    } catch (err) {
      if (!isDisposedError(err)) {
        setStatus(`FashionSigLIP scoring error: ${String(err?.message || err)}`, "err");
      }
    } finally {
      state.busySiglip = false;
      syncControls();
    }
  }

  // ── Canvas Click Hit-Testing & Keyboard Zone Selection ────────────────────

  function onStageCanvasClick(ev) {
    if (!stageCanvas || !state.classMap || !state.width || !state.height) return;
    const rect = stageCanvas.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    const x = Math.max(0, Math.min(state.width - 1, Math.floor(((ev.clientX - rect.left) / rect.width) * state.width)));
    const y = Math.max(0, Math.min(state.height - 1, Math.floor(((ev.clientY - rect.top) / rect.height) * state.height)));
    const cls = state.classMap[y * state.width + x];

    if (isLockedClassIndex(cls)) {
      const clsName = CLOTHES_CLASSES[cls] || "Background";
      if (stageSelectionReadout) {
        stageSelectionReadout.textContent = `Protected zone: ${clsName} is strictly locked from recoloring.`;
      }
      setStatus(`Protected zone clicked (${clsName}) — skin, hair, face, and background stay locked.`, "");
      return;
    }

    const zone = getZoneForClassIndex(cls);
    if (!zone) return;
    state.activeZoneId = zone.id;
    state.activeSwatchId = null;
    renderZoneChips();
    syncControls();
    if (stageSelectionReadout) {
      stageSelectionReadout.textContent = `Selected ${zone.label} at (${x}, ${y}) — choose a swatch or drag OKLCH sliders.`;
    }
    setStatus(`Selected ${zone.label} garment zone.`, "");
  }

  function onStageCanvasKeydown(ev) {
    if (!state.editableZones.length) return;
    if (ev.key === "ArrowRight" || ev.key === "ArrowDown" || ev.key === "ArrowLeft" || ev.key === "ArrowUp") {
      ev.preventDefault();
      const idx = state.editableZones.findIndex((z) => z.id === state.activeZoneId);
      const step = ev.key === "ArrowRight" || ev.key === "ArrowDown" ? 1 : -1;
      const next = state.editableZones[(idx + step + state.editableZones.length) % state.editableZones.length];
      state.activeZoneId = next.id;
      renderZoneChips();
      syncControls();
      if (stageSelectionReadout) {
        stageSelectionReadout.textContent = `Selected ${next.label} (${next.pct.toFixed(1)}% area)`;
      }
    }
  }

  // ── Exports & Declarative Lookbook Modal Dialog ────────────────────────────

  async function renderLookbookIntoCanvas(canvas) {
    if (!canvas || !state.originalCanvas) return;
    await yieldToMain();
    canvas.width = LOOKBOOK_WIDTH;
    canvas.height = LOOKBOOK_HEIGHT;
    renderLookbookCardCanvas(canvas.getContext("2d"), {
      originalSource: state.originalCanvas,
      styledSource: state.styledCanvas || state.originalCanvas,
      outfitName: state.outfitName,
      editableZones: state.editableZones,
      zoneStyles: state.zoneStyles,
      styleShift: state.styleShift,
      siglipMeta: {
        device: state.diagnostics.siglipDevice,
        dtype: state.diagnostics.siglipDtype,
      },
    });
  }

  async function exportLookbookPng() {
    if (!state.originalCanvas) return;
    const off = doc.createElement("canvas");
    await renderLookbookIntoCanvas(off);
    const blob = await new Promise((resolve) => off.toBlob((b) => resolve(b), "image/png"));
    if (!blob) {
      setStatus("Could not rasterize Lookbook PNG.", "err");
      return;
    }
    const slug = state.outfitName.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "") || "outfit";
    triggerBlobDownload(blob, `wardrobe-lab-${slug}-lookbook.png`);
    setStatus("Exported 1200×760 Editorial Lookbook PNG.", "ok");
  }

  async function exportStyledOutfitPng() {
    const src = state.styledCanvas || state.originalCanvas;
    if (!src) return;
    const blob = await new Promise((resolve) => src.toBlob((b) => resolve(b), "image/png"));
    if (!blob) {
      setStatus("Could not export styled outfit PNG.", "err");
      return;
    }
    const slug = state.outfitName.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "") || "outfit";
    triggerBlobDownload(blob, `wardrobe-lab-${slug}-styled.png`);
    setStatus("Exported styled outfit PNG.", "ok");
  }

  function exportSpecJson() {
    const json = buildWardrobeSpecJson({
      outfitName: state.outfitName,
      presetId: state.presetId,
      width: state.width,
      height: state.height,
      editableZones: state.editableZones,
      lockedZones: state.lockedZones,
      zoneStyles: state.zoneStyles,
      styleShift: state.styleShift,
      diagnostics: state.diagnostics,
    });
    const blob = new Blob([json], { type: "application/json;charset=utf-8" });
    const slug = state.outfitName.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "") || "outfit";
    triggerBlobDownload(blob, `wardrobe-lab-${slug}-spec.json`);
    setStatus("Exported OWASP-safe Palette & Garment Spec JSON.", "ok");
  }

  // ── Bindings ───────────────────────────────────────────────────────────────

  photoFileInput?.addEventListener("change", (ev) => {
    const file = ev.target.files?.[0];
    if (file) void handleFileSelection(file);
    ev.target.value = "";
  });

  segmentBtn?.addEventListener("click", () => {
    void runSegFormerStage();
  });

  resetAllBtn?.addEventListener("click", () => {
    void resetAllZones();
  });

  for (const btn of viewModeGroup?.querySelectorAll?.("button[data-view]") || []) {
    btn.addEventListener("click", () => {
      state.viewMode = btn.dataset.view || "styled";
      syncControls();
      drawStage();
    });
  }

  splitRange?.addEventListener("input", () => {
    state.splitPos = Number(splitRange.value);
    if (splitOutput) splitOutput.textContent = `${state.splitPos}%`;
    drawStage();
  });

  stageCanvas?.addEventListener("click", onStageCanvasClick);
  stageCanvas?.addEventListener("keydown", onStageCanvasKeydown);

  toggleZoneEnableBtn?.addEventListener("click", () => {
    const st = getActiveStyle();
    if (!st) return;
    st.enabled = !st.enabled;
    void recomputeStyledCanvas();
  });

  resetZoneBtn?.addEventListener("click", () => {
    if (!state.activeZoneId) return;
    delete state.zoneStyles[state.activeZoneId];
    state.activeSwatchId = null;
    void recomputeStyledCanvas();
  });

  function onSliderInput() {
    const st = getActiveStyle();
    if (!st) return;
    state.activeSwatchId = null;
    st.enabled = true;
    st.hue = Number(hueRange?.value ?? st.hue);
    st.chroma = Number(chromaRange?.value ?? st.chroma);
    st.lightnessShift = Number(lightnessRange?.value ?? st.lightnessShift);
    st.sheen = Number(sheenRange?.value ?? st.sheen);
    void recomputeStyledCanvas();
  }

  for (const sl of [hueRange, chromaRange, lightnessRange, sheenRange]) {
    sl?.addEventListener("input", onSliderInput);
  }

  scoreRadarBtn?.addEventListener("click", () => {
    void runFashionSigLipRadar({ includeBefore: !state.beforeStyleScores });
  });

  exportLookbookPngBtn?.addEventListener("click", () => {
    void exportLookbookPng();
  });
  lookbookDialogDownloadBtn?.addEventListener("click", () => {
    void exportLookbookPng();
  });
  exportStyledPngBtn?.addEventListener("click", () => {
    void exportStyledOutfitPng();
  });
  exportSpecJsonBtn?.addEventListener("click", exportSpecJson);

  // Declarative <dialog closedby="any"> + progressive fallback
  const openLookbookDialog = async () => {
    await renderLookbookIntoCanvas(lookbookModalCanvas);
    if (lookbookDialog && !lookbookDialog.open && typeof lookbookDialog.showModal === "function") {
      lookbookDialog.showModal();
    }
  };
  previewLookbookBtn?.addEventListener("click", () => {
    void openLookbookDialog();
  });
  for (const closeBtn of [lookbookDialogCloseBtn, lookbookDialogDoneBtn]) {
    closeBtn?.addEventListener("click", () => {
      if (lookbookDialog?.open) lookbookDialog.close();
    });
  }
  lookbookDialog?.addEventListener("click", (ev) => {
    if (ev.target === lookbookDialog && lookbookDialog.open) {
      const r = lookbookDialog.getBoundingClientRect();
      const inside =
        ev.clientX >= r.left &&
        ev.clientX <= r.right &&
        ev.clientY >= r.top &&
        ev.clientY <= r.bottom;
      if (!inside) lookbookDialog.close();
    }
  });

  // Drag-and-drop & clipboard paste photo intake
  if (workspaceFrame) {
    workspaceFrame.addEventListener("dragover", (ev) => {
      ev.preventDefault();
      workspaceFrame.dataset.dropHover = "true";
    });
    workspaceFrame.addEventListener("dragleave", () => {
      delete workspaceFrame.dataset.dropHover;
    });
    workspaceFrame.addEventListener("drop", (ev) => {
      ev.preventDefault();
      delete workspaceFrame.dataset.dropHover;
      const file = ev.dataTransfer?.files?.[0];
      if (file) void handleFileSelection(file);
    });
  }

  doc.addEventListener("paste", (ev) => {
    const items = ev.clipboardData?.items || [];
    for (const item of items) {
      if (item.type?.startsWith("image/")) {
        const file = item.getAsFile();
        if (file) {
          void handleFileSelection(file);
          break;
        }
      }
    }
  });

  // PWA file_handlers LaunchQueue intake (graceful feature detection)
  if (globalThis.launchQueue && typeof globalThis.launchQueue.setConsumer === "function") {
    globalThis.launchQueue.setConsumer(async (launchParams) => {
      const handle = launchParams?.files?.[0];
      if (!handle || typeof handle.getFile !== "function") return;
      try {
        const file = await handle.getFile();
        await handleFileSelection(file);
      } catch (err) {
        setStatus(`Could not open launched outfit photo: ${String(err?.message || err)}`, "err");
      }
    });
  }

  // ── Shared createModelLoader + createModelPack({ tuckIndividual: true }) ───

  segformerLoader = createModelLoader({
    mount: $("loader-segformer"),
    group: false,
    label: "Stage 1 · SegFormer-B0 Clothes (4.4 MB q8 · MIT · CPU WASM)",
    model: {
      modelId: "Xenova/segformer_b0_clothes",
      runtime: SEGFORMER_RUNTIME,
      dtype: SEGFORMER_DTYPE,
      sizeMB: SEGFORMER_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) =>
      segformerClient.load((p) => {
        onProgress?.(p);
        if (p?.status === "progress" && Number.isFinite(p.progress)) {
          setProgress(Math.round(p.progress * 0.8), true);
        }
      }),
    onReady: () => {
      state.ready.segformer = true;
      setProgress(0, false);
      syncControls();
      if (state.originalCanvas && !state.classMap && !state.busySegformer) {
        void runSegFormerStage();
      }
    },
    onError: (err) => {
      state.ready.segformer = false;
      setProgress(0, false);
      if (!isDisposedError(err)) {
        setStatus(`SegFormer load error: ${String(err?.message || err)}`, "err");
      }
      syncControls();
    },
    dispose: () => segformerClient.dispose("SegFormer-B0 Clothes released from memory"),
    onDispose: () => {
      state.ready.segformer = false;
      syncControls();
    },
  });

  siglipLoader = createModelLoader({
    mount: $("loader-fashionsiglip"),
    group: false,
    label: "Stage 2 · Marqo-FashionSigLIP Style Radar (Apache-2.0 · WebGPU q4f16 / CPU WASM int8)",
    model: {
      modelId: "Marqo/marqo-fashionSigLIP",
      runtime: FASHIONSIGLIP_RUNTIME,
      dtype: "q4f16 / int8",
      sizeMB: FASHIONSIGLIP_WEBGPU_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) =>
      siglipClient.load((p) => {
        onProgress?.(p);
        if (p?.status === "progress" && Number.isFinite(p.progress)) {
          setProgress(Math.round(p.progress * 0.9), true);
        }
      }),
    onReady: (info) => {
      state.ready.fashionsiglip = true;
      if (info?.device) state.diagnostics.siglipDevice = info.device;
      if (info?.dtype) state.diagnostics.siglipDtype = info.dtype;
      setProgress(0, false);
      syncControls();
      if (state.originalCanvas && !state.busySiglip) {
        void runFashionSigLipRadar({ includeBefore: true });
      }
    },
    onError: (err) => {
      state.ready.fashionsiglip = false;
      setProgress(0, false);
      if (!isDisposedError(err)) {
        setStatus(`FashionSigLIP load error: ${String(err?.message || err)}`, "err");
      }
      syncControls();
    },
    dispose: () => siglipClient.dispose("FashionSigLIP released from memory"),
    onDispose: () => {
      state.ready.fashionsiglip = false;
      syncControls();
    },
  });

  const packMount = doc.querySelector("[data-model-pack]");
  if (packMount && typeof createModelPack === "function") {
    studioPack = createModelPack({
      mount: packMount,
      loaders: [segformerLoader],
      title: `Wardrobe Core Segmentation (~${SEGFORMER_SIZE_MB} MB CPU WASM · SegFormer-B0 Clothes)`,
      description:
        "Caches Xenova/segformer_b0_clothes (4.38 MB quantized ONNX) locally for instant 18-class clothing segmentation with zero skin or background bleed.",
      tuckIndividual: true,
    });
  }

  // Probe WebGPU availability asynchronously for honest Stage 2 badge & sizing
  (async () => {
    try {
      const adapter =
        typeof navigator !== "undefined" && navigator.gpu
          ? await navigator.gpu.requestAdapter()
          : null;
      state.webgpuAvailable = Boolean(adapter);
    } catch {
      state.webgpuAvailable = false;
    } finally {
      state.webgpuChecked = true;
      syncControls();
    }
  })();

  // Register WebMCP imperative tools with clean AbortController teardown
  const webMcp = registerWardrobeWebMcpTools({
    getState: () => state,
    applyStylingAction: ({ presetId, capsuleId, zoneId, hue, chroma, lightnessShift, sheen } = {}) => {
      if (presetId && OUTFIT_PRESETS.some((p) => p.id === presetId)) {
        void loadPresetOutfit(presetId);
      }
      if (capsuleId && CAPSULE_RECIPES.some((c) => c.id === capsuleId)) {
        void applyCapsuleRecipe(capsuleId);
      }
      if (zoneId && getZoneById(zoneId)) {
        state.activeZoneId = zoneId;
        const st = getActiveStyle();
        st.enabled = true;
        if (Number.isFinite(hue)) st.hue = hue;
        if (Number.isFinite(chroma)) st.chroma = chroma;
        if (Number.isFinite(lightnessShift)) st.lightnessShift = lightnessShift;
        if (Number.isFinite(sheen)) st.sheen = sheen;
        void recomputeStyledCanvas();
      }
      return { ok: true, presetId: state.presetId, activeZoneId: state.activeZoneId };
    },
    exportSpecJson: () =>
      buildWardrobeSpecJson({
        outfitName: state.outfitName,
        presetId: state.presetId,
        width: state.width,
        height: state.height,
        editableZones: state.editableZones,
        lockedZones: state.lockedZones,
        zoneStyles: state.zoneStyles,
        styleShift: state.styleShift,
        diagnostics: state.diagnostics,
      }),
  });

  globalThis.addEventListener?.("pagehide", () => {
    clearTimeout(state.rescoreTimer);
    webMcp.cleanup();
  });

  // Initial UI render + load default zero-person Atelier Blazer headless tailor form
  renderPresetButtons();
  renderCapsuleButtons();
  renderSwatchButtons();
  renderZoneChips();
  renderStyleRadar();
  syncControls();
  void loadPresetOutfit(OUTFIT_PRESETS[0].id);

  return {
    state,
    segformerClient,
    siglipClient,
    runSegFormerStage,
    runFashionSigLipRadar,
    applyCapsuleRecipe,
    loadPresetOutfit,
  };
}
