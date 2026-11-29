// Room & Scene Material Studio — Interactive Studio Controller, Worker Client,
// Procedural Living Room Fallback, Split-Wipe Renderer, Exports & WebMCP Tools.
// Safe DOM construction only, zero raw hex, off-main-thread 3-model CPU WASM inference (~64.55 MB).

import {
  applyRoomMaterials,
  buildGuardMask,
  buildMaskOverlayRgba,
  buildMaterialSpecJson,
  chooseInitialSurface,
  clamp,
  colorForSurfaceClass,
  computeAmbienceDeltas,
  DEFAULT_AMBIENCE_STYLES,
  DFINE_LICENSE,
  DFINE_MODEL_ID,
  DFINE_SIZE_MB,
  formatSurfaceName,
  isDefaultGuardedObject,
  MAX_WORKING_EDGE,
  MODEL_DTYPE,
  PAINT_SWATCHES,
  parseAmbienceQueries,
  parseCssColorToRgb,
  pickSurfaceAtPixel,
  rgbaToRgb,
  rgbCss,
  rgbToColorInputValue,
  SCENE_PRESETS,
  SEGFORMER_LICENSE,
  SEGFORMER_MODEL_ID,
  SEGFORMER_SIZE_MB,
  TINYCLIP_LICENSE,
  TINYCLIP_MODEL_ID,
  TINYCLIP_SIZE_MB,
  TOTAL_PACK_SIZE_MB,
} from "./room-math.js";

export const WORKER_URL = new URL("./worker.js", import.meta.url);

export async function yieldToMain() {
  if (typeof globalThis.scheduler?.yield === "function") {
    await globalThis.scheduler.yield();
  } else {
    await new Promise((resolve) => setTimeout(resolve, 0));
  }
}

/**
 * Pure Canvas 2D procedural architectural living room fallback (zero network dependency).
 * Renders warm plaster walls, hardwood floor planks, sunlit window, sofa, rug, pendant lamp,
 * and framed gallery print so every tool works even fully offline or on fallback.
 */
export function renderProceduralLivingRoom(ctx, width = 960, height = 640) {
  const w = Math.max(320, Math.round(width));
  const h = Math.max(240, Math.round(height));
  const horizonY = Math.round(h * 0.67);

  // Back plaster wall with subtle sunlit gradient
  const wallGrad = ctx.createLinearGradient(0, 0, w, horizonY);
  wallGrad.addColorStop(0, "rgb(232 224 210)");
  wallGrad.addColorStop(0.6, "rgb(220 212 198)");
  wallGrad.addColorStop(1, "rgb(198 189 175)");
  ctx.fillStyle = wallGrad;
  ctx.fillRect(0, 0, w, horizonY);

  // Ceiling plane
  const ceilGrad = ctx.createLinearGradient(0, 0, 0, h * 0.13);
  ceilGrad.addColorStop(0, "rgb(244 240 233)");
  ceilGrad.addColorStop(1, "rgb(228 223 214)");
  ctx.fillStyle = ceilGrad;
  ctx.fillRect(0, 0, w, Math.round(h * 0.13));

  // Baseboard trim
  ctx.fillStyle = "rgb(242 238 231)";
  ctx.fillRect(0, horizonY - 12, w, 12);

  // Hardwood floor with plank lines
  const floorGrad = ctx.createLinearGradient(0, horizonY, 0, h);
  floorGrad.addColorStop(0, "rgb(166 130 96)");
  floorGrad.addColorStop(1, "rgb(134 98 68)");
  ctx.fillStyle = floorGrad;
  ctx.fillRect(0, horizonY, w, h - horizonY);

  ctx.strokeStyle = "rgb(108 78 52 / 0.38)";
  ctx.lineWidth = 1.5;
  for (let i = 1; i <= 7; i++) {
    const y = horizonY + Math.round(((h - horizonY) * i) / 7);
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(w, y);
    ctx.stroke();
  }

  // Tall architectural window on right with daylight glow & sky
  const winX = Math.round(w * 0.68);
  const winY = Math.round(h * 0.18);
  const winW = Math.round(w * 0.22);
  const winH = Math.round(h * 0.44);
  const skyGrad = ctx.createLinearGradient(winX, winY, winX, winY + winH);
  skyGrad.addColorStop(0, "rgb(172 204 228)");
  skyGrad.addColorStop(1, "rgb(228 238 242)");
  ctx.fillStyle = skyGrad;
  ctx.fillRect(winX, winY, winW, winH);
  ctx.strokeStyle = "rgb(244 241 236)";
  ctx.lineWidth = 8;
  ctx.strokeRect(winX, winY, winW, winH);
  ctx.lineWidth = 4;
  ctx.beginPath();
  ctx.moveTo(winX + winW * 0.5, winY);
  ctx.lineTo(winX + winW * 0.5, winY + winH);
  ctx.moveTo(winX, winY + winH * 0.52);
  ctx.lineTo(winX + winW, winY + winH * 0.52);
  ctx.stroke();

  // Soft curtain drape beside window
  ctx.fillStyle = "rgb(176 164 148)";
  ctx.fillRect(winX - 42, winY - 12, 46, winH + 54);
  ctx.fillStyle = "rgb(154 142 126 / 0.5)";
  ctx.fillRect(winX - 30, winY - 12, 10, winH + 54);
  ctx.fillRect(winX - 12, winY - 12, 8, winH + 54);

  // Framed architectural artwork on main wall
  const artX = Math.round(w * 0.24);
  const artY = Math.round(h * 0.2);
  const artW = Math.round(w * 0.2);
  const artH = Math.round(h * 0.24);
  ctx.fillStyle = "rgb(56 48 42)";
  ctx.fillRect(artX - 8, artY - 8, artW + 16, artH + 16);
  ctx.fillStyle = "rgb(245 241 234)";
  ctx.fillRect(artX, artY, artW, artH);
  ctx.fillStyle = "rgb(186 112 86)";
  ctx.beginPath();
  ctx.arc(artX + artW * 0.5, artY + artH * 0.48, Math.min(artW, artH) * 0.26, 0, Math.PI * 2);
  ctx.fill();
  ctx.fillStyle = "rgb(58 76 106)";
  ctx.fillRect(artX + artW * 0.2, artY + artH * 0.64, artW * 0.6, artH * 0.18);

  // Woven area rug on floor
  ctx.fillStyle = "rgb(212 204 190)";
  ctx.beginPath();
  ctx.moveTo(w * 0.14, h * 0.77);
  ctx.lineTo(w * 0.76, h * 0.77);
  ctx.lineTo(w * 0.84, h * 0.96);
  ctx.lineTo(w * 0.08, h * 0.96);
  ctx.closePath();
  ctx.fill();

  // Mid-century sofa
  const sofaX = Math.round(w * 0.13);
  const sofaY = Math.round(h * 0.5);
  const sofaW = Math.round(w * 0.44);
  const sofaH = Math.round(h * 0.26);
  ctx.fillStyle = "rgb(94 114 104)";
  ctx.fillRect(sofaX, sofaY, sofaW, sofaH * 0.72);
  ctx.fillStyle = "rgb(108 130 119)";
  ctx.fillRect(sofaX + 18, sofaY + sofaH * 0.36, sofaW - 36, sofaH * 0.48);
  ctx.fillStyle = "rgb(78 96 86)";
  ctx.fillRect(sofaX - 10, sofaY + sofaH * 0.25, 28, sofaH * 0.58);
  ctx.fillRect(sofaX + sofaW - 18, sofaY + sofaH * 0.25, 28, sofaH * 0.58);
  // Sofa legs
  ctx.fillStyle = "rgb(92 64 42)";
  ctx.fillRect(sofaX + 14, sofaY + sofaH * 0.83, 10, 26);
  ctx.fillRect(sofaX + sofaW - 24, sofaY + sofaH * 0.83, 10, 26);

  // Accent cushions
  ctx.fillStyle = "rgb(218 196 164)";
  ctx.fillRect(sofaX + 32, sofaY + sofaH * 0.18, 54, 48);
  ctx.fillStyle = "rgb(184 116 92)";
  ctx.fillRect(sofaX + sofaW - 88, sofaY + sofaH * 0.2, 52, 46);

  // Pendant lamp hanging from ceiling
  const lampX = Math.round(w * 0.55);
  ctx.strokeStyle = "rgb(62 60 58)";
  ctx.lineWidth = 3;
  ctx.beginPath();
  ctx.moveTo(lampX, 0);
  ctx.lineTo(lampX, h * 0.26);
  ctx.stroke();
  ctx.fillStyle = "rgb(236 226 206)";
  ctx.beginPath();
  ctx.arc(lampX, h * 0.28, 30, Math.PI, 0);
  ctx.closePath();
  ctx.fill();

  // Floor planter on right
  const potX = Math.round(w * 0.8);
  const potY = Math.round(h * 0.67);
  ctx.fillStyle = "rgb(192 126 94)";
  ctx.fillRect(potX - 24, potY, 48, 56);
  ctx.fillStyle = "rgb(66 112 72)";
  ctx.beginPath();
  ctx.ellipse(potX - 18, potY - 22, 16, 36, -0.35, 0, Math.PI * 2);
  ctx.ellipse(potX + 18, potY - 26, 15, 38, 0.35, 0, Math.PI * 2);
  ctx.ellipse(potX, potY - 38, 16, 42, 0, 0, Math.PI * 2);
  ctx.fill();
}

/**
 * Multi-stage Web Worker RPC client with per-stage epoch guards and clean disposal.
 * Exported so `test/room-studio.test.mjs` exercises lifecycle, progress routing, and cancellation.
 */
export class RoomWorkerClient {
  constructor(workerFactory = () => new Worker(WORKER_URL, { type: "module" })) {
    this._workerFactory = workerFactory;
    this._worker = null;
    this._seq = 0;
    this._pendingLoads = new Map();
    this._pendingOps = new Map();
    this._progressHandlers = new Map();
  }

  _ensureWorker() {
    if (this._worker) return this._worker;
    const worker = this._workerFactory();
    worker.addEventListener("message", (event) => this._onMessage(event.data || {}));
    worker.addEventListener("error", (event) => {
      const msg = String(event?.message || "Room Studio worker error");
      this._rejectAll(new Error(msg));
      this._terminateWorker();
    });
    this._worker = worker;
    return worker;
  }

  _onMessage(msg) {
    if (msg.type === "progress") {
      const fn = this._progressHandlers.get(msg.stage);
      if (fn) fn(msg.p);
      return;
    }
    if (msg.type === "ready" && msg.loadId != null) {
      const entry = this._pendingLoads.get(msg.loadId);
      if (entry) {
        this._pendingLoads.delete(msg.loadId);
        entry.resolve(msg);
      }
      return;
    }
    if (msg.type === "result" && msg.id != null) {
      const entry = this._pendingOps.get(msg.id);
      if (entry) {
        this._pendingOps.delete(msg.id);
        entry.resolve(msg);
      }
      return;
    }
    if (msg.type === "disposed" && msg.id != null) {
      const entry = this._pendingOps.get(msg.id);
      if (entry) {
        this._pendingOps.delete(msg.id);
        entry.resolve(msg);
      }
      return;
    }
    if (msg.type === "error") {
      const err = new Error(String(msg.message || "Worker execution failed"));
      if (msg.loadId != null && this._pendingLoads.has(msg.loadId)) {
        const entry = this._pendingLoads.get(msg.loadId);
        this._pendingLoads.delete(msg.loadId);
        entry.reject(err);
        return;
      }
      if (msg.id != null && this._pendingOps.has(msg.id)) {
        const entry = this._pendingOps.get(msg.id);
        this._pendingOps.delete(msg.id);
        entry.reject(err);
        return;
      }
    }
  }

  _rejectAll(err) {
    for (const entry of this._pendingLoads.values()) entry.reject(err);
    this._pendingLoads.clear();
    for (const entry of this._pendingOps.values()) entry.reject(err);
    this._pendingOps.clear();
  }

  _terminateWorker() {
    if (!this._worker) return;
    try {
      this._worker.terminate?.();
    } catch { /* ignore */ }
    this._worker = null;
  }

  loadStage(stage, onProgress) {
    const worker = this._ensureWorker();
    const loadId = ++this._seq;
    if (typeof onProgress === "function") this._progressHandlers.set(stage, onProgress);
    return new Promise((resolve, reject) => {
      this._pendingLoads.set(loadId, { stage, resolve, reject });
      worker.postMessage({ type: "load-stage", stage, loadId });
    });
  }

  segment(rgb, width, height) {
    const worker = this._ensureWorker();
    const id = ++this._seq;
    const copy = new Uint8ClampedArray(rgb);
    return new Promise((resolve, reject) => {
      this._pendingOps.set(id, { stage: "segformer", resolve, reject });
      worker.postMessage(
        { type: "segment", stage: "segformer", id, rgb: copy.buffer, width, height },
        [copy.buffer],
      );
    });
  }

  detect(rgb, width, height, threshold = 0.18) {
    const worker = this._ensureWorker();
    const id = ++this._seq;
    const copy = new Uint8ClampedArray(rgb);
    return new Promise((resolve, reject) => {
      this._pendingOps.set(id, { stage: "dfine", resolve, reject });
      worker.postMessage(
        { type: "detect", stage: "dfine", id, rgb: copy.buffer, width, height, threshold },
        [copy.buffer],
      );
    });
  }

  scoreAmbience(rgb, width, height, labels, slot = "after") {
    const worker = this._ensureWorker();
    const id = ++this._seq;
    const copy = new Uint8ClampedArray(rgb);
    return new Promise((resolve, reject) => {
      this._pendingOps.set(id, { stage: "tinyclip", resolve, reject });
      worker.postMessage(
        {
          type: "score-ambience",
          stage: "tinyclip",
          id,
          rgb: copy.buffer,
          width,
          height,
          labels,
          slot,
        },
        [copy.buffer],
      );
    });
  }

  async disposeStage(stage, reason = `${stage} released from memory`) {
    this._progressHandlers.delete(stage);
    const err = new Error(reason);
    err.disposed = true;
    for (const [k, entry] of [...this._pendingLoads.entries()]) {
      if (entry.stage === stage) {
        this._pendingLoads.delete(k);
        entry.reject(err);
      }
    }
    for (const [k, entry] of [...this._pendingOps.entries()]) {
      if (entry.stage === stage) {
        this._pendingOps.delete(k);
        entry.reject(err);
      }
    }
    if (!this._worker) return;
    const id = ++this._seq;
    await new Promise((resolve) => {
      const timer = setTimeout(() => {
        this._pendingOps.delete(id);
        resolve();
      }, 1500);
      this._pendingOps.set(id, {
        stage,
        resolve: () => {
          clearTimeout(timer);
          resolve();
        },
        reject: () => {
          clearTimeout(timer);
          resolve();
        },
      });
      this._worker.postMessage({ type: "dispose-stage", stage, id });
    });
  }

  terminate() {
    const err = new Error("Room Studio worker terminated");
    err.disposed = true;
    this._rejectAll(err);
    this._progressHandlers.clear();
    this._terminateWorker();
  }
}

/** Register read-only and studio-editing WebMCP tools with AbortController cleanup. */
export function registerRoomStudioWebMcpTools(
  {
    getState,
    applyMaterial,
    exportSpec,
  },
  context = typeof document !== "undefined"
    ? (document.modelContext || globalThis.navigator?.modelContext)
    : globalThis.navigator?.modelContext,
) {
  if (!context || typeof context.registerTool !== "function") {
    return { registered: [], cleanup: () => {} };
  }
  const ac = new AbortController();
  const registered = [];

  const defs = [
    {
      name: "inspect_room_surfaces",
      description:
        "Inspect detected ADE20K architectural surfaces (% area), D-FINE protected objects, and TinyCLIP ambience scores.",
      inputSchema: { type: "object", properties: {}, additionalProperties: false },
      annotations: { readOnlyHint: true },
      execute: async () => {
        const s = getState();
        return {
          sceneName: s.sceneName,
          dimensions: { width: s.width, height: s.height },
          surfaces: (s.classes || []).slice(0, 12).map((c) => ({
            id: c.id,
            label: c.label,
            coveragePct: Number((c.coverage * 100).toFixed(1)),
          })),
          protectedObjects: (s.detections || [])
            .filter((d) => d.score >= s.guardThreshold && s.enabledGuardIds.has(d.id))
            .map((d) => ({ label: d.label, score: Number(d.score.toFixed(2)) })),
          ambienceDeltas: s.ambienceDeltas || [],
        };
      },
    },
    {
      name: "apply_surface_material",
      description: "Apply a luminance-preserving paint swatch to a detected room surface by name.",
      inputSchema: {
        type: "object",
        properties: {
          surface: {
            type: "string",
            description: "ADE20K surface label, e.g. wall, floor, curtain",
          },
          swatchId: {
            type: "string",
            description: "Swatch id such as sage-plaster, nordic-slate, warm-sand",
          },
          opacity: { type: "number", minimum: 0, maximum: 1 },
        },
        required: ["surface", "swatchId"],
        additionalProperties: false,
      },
      execute: async (input) => applyMaterial(input),
    },
    {
      name: "export_material_spec",
      description: "Return the current OWASP-safe Room Material Specification JSON.",
      inputSchema: { type: "object", properties: {}, additionalProperties: false },
      annotations: { readOnlyHint: true },
      execute: async () => ({ spec: exportSpec() }),
    },
  ];

  for (const def of defs) {
    try {
      context.registerTool(def, { signal: ac.signal });
      registered.push(def.name);
    } catch { /* ignore unsupported browser flags */ }
  }

  return {
    registered,
    cleanup: () => ac.abort(),
  };
}

export function initRoomStudio({
  createModelLoader,
  createModelPack,
  initStudioBar = null,
  hydrateShowCode = null,
} = {}) {
  const shell = initStudioBar ? initStudioBar() : { isStandalone: false };
  if (typeof hydrateShowCode === "function") hydrateShowCode();

  const $ = (id) => document.getElementById(id);
  const scenePresetRow = $("scenePresetRow");
  const photoFileInput = $("photoFileInput");
  const analyzeRoomBtn = $("analyzeRoomBtn");
  const resetEditsBtn = $("resetEditsBtn");
  const viewModeGroup = $("viewModeGroup");
  const guardToggleBtn = $("guardToggleBtn");
  const exportPngBtn = $("exportPngBtn");
  const exportJsonBtn = $("exportJsonBtn");
  const stageFrame = $("stageFrame");
  const stageCanvas = $("stageCanvas");
  const wipeLine = $("wipeLine");
  const cornerBefore = $("cornerBefore");
  const cornerAfter = $("cornerAfter");
  const wipeBar = $("wipeBar");
  const wipeRange = $("wipeRange");
  const wipeOutput = $("wipeOutput");
  const studioStatus = $("studioStatus");
  const sceneCredit = $("sceneCredit");

  const surfaceMeta = $("surfaceMeta");
  const surfaceEmpty = $("surfaceEmpty");
  const surfaceList = $("surfaceList");
  const clearSurfaceBtn = $("clearSurfaceBtn");
  const swatchGrid = $("swatchGrid");
  const customTintInput = $("customTintInput");
  const opacityInput = $("opacityInput");
  const opacityOut = $("opacityOut");
  const lightnessInput = $("lightnessInput");
  const lightnessOut = $("lightnessOut");
  const saturationInput = $("saturationInput");
  const saturationOut = $("saturationOut");
  const warmthInput = $("warmthInput");
  const warmthOut = $("warmthOut");
  const contrastInput = $("contrastInput");
  const contrastOut = $("contrastOut");

  const guardMeta = $("guardMeta");
  const guardEmpty = $("guardEmpty");
  const guardList = $("guardList");
  const guardPadInput = $("guardPadInput");
  const guardPadOut = $("guardPadOut");
  const guardThreshInput = $("guardThreshInput");
  const guardThreshOut = $("guardThreshOut");

  const ambienceMeta = $("ambienceMeta");
  const ambienceInput = $("ambienceInput");
  const rescoreAmbienceBtn = $("rescoreAmbienceBtn");
  const ambienceEmpty = $("ambienceEmpty");
  const ambienceList = $("ambienceList");

  const diagSeg = $("diagSeg");
  const diagDfine = $("diagDfine");
  const diagClip = $("diagClip");
  const diagNan = $("diagNan");

  const ctx = stageCanvas.getContext("2d", { willReadFrequently: true });
  const workerClient = new RoomWorkerClient();

  const state = {
    presetId: SCENE_PRESETS[0].id,
    sceneName: SCENE_PRESETS[0].label,
    attribution: SCENE_PRESETS[0].attribution,
    sourceUrl: SCENE_PRESETS[0].sourceUrl,
    license: SCENE_PRESETS[0].license,
    licenseUrl: SCENE_PRESETS[0].licenseUrl,
    width: 0,
    height: 0,
    sourceRgba: null,
    editedRgba: null,
    maskRgba: null,
    labelIds: null,
    classes: [],
    selectedClassId: null,
    surfaceEdits: new Map(),
    detections: [],
    enabledGuardIds: new Set(),
    guardMask: null,
    guardEnabled: true,
    guardPaddingPx: 4,
    guardThreshold: 0.28,
    warmth: 0,
    contrast: 0,
    viewMode: "split",
    wipePct: 52,
    ambienceQueries: [...DEFAULT_AMBIENCE_STYLES],
    beforeAmbience: [],
    afterAmbience: [],
    ambienceDeltas: [],
    ready: { segformer: false, dfine: false, tinyclip: false },
    analyzing: false,
    scoringAmbience: false,
    pendingAutoAnalyze: false,
    sceneEpoch: 0,
    cursorX: 0.5,
    cursorY: 0.5,
    showCursor: false,
    diagnostics: {
      segformerMs: 0,
      dfineMs: 0,
      tinyclipBeforeMs: 0,
      tinyclipAfterMs: 0,
      nanCount: 0,
      pixelsModified: 0,
      pixelsGuarded: 0,
    },
  };

  let renderScheduled = false;
  let studioPack = null;

  function setStatus(text, tone = "") {
    studioStatus.textContent = text;
    studioStatus.classList.toggle("err", tone === "err");
  }

  function updateCredit() {
    sceneCredit.replaceChildren();
    const prefix = document.createTextNode(`Scene: ${state.sceneName} · ${state.attribution}`);
    sceneCredit.append(prefix);
    if (state.sourceUrl) {
      const sep = document.createTextNode(" · ");
      const link = document.createElement("a");
      link.href = state.sourceUrl;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      link.textContent = state.license || "Source";
      sceneCredit.append(sep, link);
    }
  }

  function updateDiagnostics() {
    const d = state.diagnostics;
    diagSeg.textContent = state.classes.length
      ? `${state.classes.length} surfaces · ${d.segformerMs} ms`
      : state.ready.segformer
      ? "Ready"
      : "Not loaded";
    const activeGuards = state.detections.filter(
      (det) => det.score >= state.guardThreshold && state.enabledGuardIds.has(det.id),
    ).length;
    diagDfine.textContent = state.detections.length
      ? `${activeGuards}/${state.detections.length} guarded · ${d.dfineMs} ms`
      : state.ready.dfine
      ? "Ready"
      : "Not loaded";
    diagClip.textContent = state.beforeAmbience.length
      ? `${d.tinyclipBeforeMs} ms / ${d.tinyclipAfterMs || d.tinyclipBeforeMs} ms`
      : state.ready.tinyclip
      ? "Ready"
      : "Not loaded";
    diagNan.textContent = `${d.nanCount} NaN · ${state.width || 0}×${state.height || 0}`;
  }

  function syncControls() {
    const hasImage = Boolean(state.sourceRgba && state.width > 0 && state.height > 0);
    const hasEdits = state.surfaceEdits.size > 0 || state.warmth !== 0 || state.contrast !== 0;
    const allReady = state.ready.segformer && state.ready.dfine && state.ready.tinyclip;

    analyzeRoomBtn.disabled = !hasImage || state.analyzing;
    analyzeRoomBtn.textContent = state.analyzing
      ? "Analyzing Room…"
      : allReady
      ? "Analyze Room"
      : "Download & Analyze (64.5 MB)";

    resetEditsBtn.disabled = !hasEdits;
    exportPngBtn.disabled = !hasImage;
    exportJsonBtn.disabled = !hasImage;
    clearSurfaceBtn.disabled = state.selectedClassId == null ||
      !state.surfaceEdits.has(state.selectedClassId);
    rescoreAmbienceBtn.disabled = !hasImage || !state.ready.tinyclip || state.scoringAmbience ||
      state.analyzing;
    guardToggleBtn.setAttribute("aria-pressed", String(state.guardEnabled));

    for (const btn of viewModeGroup.querySelectorAll("button[data-view]")) {
      const mode = btn.dataset.view;
      btn.setAttribute("aria-pressed", String(state.viewMode === mode));
      if (mode === "masks") btn.disabled = !state.labelIds;
    }

    const showWipe = state.viewMode === "split" && hasImage;
    wipeLine.hidden = !showWipe;
    cornerBefore.hidden = !showWipe;
    cornerAfter.hidden = !showWipe;
    wipeBar.hidden = !showWipe;

    updateDiagnostics();
  }

  function rebuildGuardMask() {
    if (!state.width || !state.height) {
      state.guardMask = null;
      return;
    }
    state.guardMask = buildGuardMask(state.width, state.height, state.detections, {
      enabledIds: state.enabledGuardIds,
      paddingPx: state.guardPaddingPx,
      threshold: state.guardThreshold,
    });
  }

  function recomputeEditedPixels() {
    if (!state.sourceRgba || !state.width || !state.height) return;
    const res = applyRoomMaterials(state.sourceRgba, state.width, state.height, {
      labelIds: state.labelIds,
      surfaceEdits: state.surfaceEdits,
      guardMask: state.guardMask,
      guardEnabled: state.guardEnabled,
      warmth: state.warmth,
      contrast: state.contrast,
    });
    state.editedRgba = res.editedRgba;
    state.diagnostics.pixelsModified = res.pixelsModified;
    state.diagnostics.pixelsGuarded = res.pixelsGuarded;
    if (state.labelIds) {
      state.maskRgba = buildMaskOverlayRgba(
        state.sourceRgba,
        state.labelIds,
        state.width,
        state.height,
        state.selectedClassId,
      );
    }
  }

  function drawGuardBoxes() {
    if (!state.guardEnabled || !state.detections.length) return;
    if (state.viewMode === "original") return;
    const active = state.detections.filter(
      (d) => d.score >= state.guardThreshold && state.enabledGuardIds.has(d.id),
    );
    if (!active.length) return;

    ctx.save();
    ctx.lineWidth = Math.max(1.5, Math.round(state.width / 460));
    ctx.font = `600 ${Math.max(11, Math.round(state.width / 62))}px system-ui, sans-serif`;

    for (const det of active) {
      const pad = state.guardPaddingPx;
      const x = Math.max(1, det.box.xmin - pad);
      const y = Math.max(1, det.box.ymin - pad);
      const bw = Math.min(state.width - x - 1, det.box.xmax - det.box.xmin + pad * 2);
      const bh = Math.min(state.height - y - 1, det.box.ymax - det.box.ymin + pad * 2);
      if (bw <= 4 || bh <= 4) continue;

      ctx.strokeStyle = "rgb(249 248 244 / 0.92)";
      ctx.strokeRect(x, y, bw, bh);
      ctx.strokeStyle = "rgb(63 53 232 / 0.9)";
      ctx.strokeRect(x + 1, y + 1, Math.max(2, bw - 2), Math.max(2, bh - 2));

      const labelText = `${det.label} ${Math.round(det.score * 100)}%`;
      const tw = ctx.measureText(labelText).width;
      const lh = Math.max(17, Math.round(state.width / 44));
      const ly = y >= lh + 3 ? y - lh - 2 : y + 2;
      ctx.fillStyle = "rgb(25 24 22 / 0.82)";
      ctx.fillRect(x, ly, tw + 10, lh);
      ctx.fillStyle = "rgb(249 248 244)";
      ctx.fillText(labelText, x + 5, ly + lh - 4);
    }
    ctx.restore();
  }

  function paintCanvas() {
    if (!state.sourceRgba || !state.width || !state.height) return;
    const w = state.width;
    const h = state.height;
    if (stageCanvas.width !== w || stageCanvas.height !== h) {
      stageCanvas.width = w;
      stageCanvas.height = h;
    }

    const beforeImg = new ImageData(state.sourceRgba, w, h);
    const afterBuf = state.editedRgba || state.sourceRgba;
    const afterImg = new ImageData(afterBuf, w, h);

    if (state.viewMode === "original") {
      ctx.putImageData(beforeImg, 0, 0);
    } else if (state.viewMode === "edited") {
      ctx.putImageData(afterImg, 0, 0);
    } else if (state.viewMode === "masks" && state.maskRgba) {
      ctx.putImageData(new ImageData(state.maskRgba, w, h), 0, 0);
    } else {
      // Split compare: left = Original, right = Edited
      const splitX = Math.round((clamp(state.wipePct, 0, 100) / 100) * w);
      const composite = new Uint8ClampedArray(w * h * 4);
      for (let y = 0; y < h; y++) {
        const row = y * w * 4;
        const cut = splitX * 4;
        if (cut > 0) composite.set(state.sourceRgba.subarray(row, row + cut), row);
        if (cut < w * 4) composite.set(afterBuf.subarray(row + cut, row + w * 4), row + cut);
      }
      ctx.putImageData(new ImageData(composite, w, h), 0, 0);
      wipeLine.style.insetInlineStart = `${clamp(state.wipePct, 0, 100)}%`;
    }

    drawGuardBoxes();

    if (state.showCursor) {
      const cx = Math.round(state.cursorX * (w - 1));
      const cy = Math.round(state.cursorY * (h - 1));
      ctx.save();
      ctx.strokeStyle = "rgb(249 248 244)";
      ctx.lineWidth = 3;
      ctx.beginPath();
      ctx.arc(cx, cy, 10, 0, Math.PI * 2);
      ctx.stroke();
      ctx.strokeStyle = "rgb(63 53 232)";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.arc(cx, cy, 10, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();
    }
  }

  function scheduleCompositeAndPaint() {
    if (renderScheduled) return;
    renderScheduled = true;
    requestAnimationFrame(() => {
      renderScheduled = false;
      recomputeEditedPixels();
      paintCanvas();
      syncControls();
    });
  }

  function renderSurfaceList() {
    surfaceList.replaceChildren();
    if (!state.classes.length) {
      surfaceEmpty.hidden = false;
      surfaceMeta.textContent = "Run Analyze Room to segment";
      return;
    }
    surfaceEmpty.hidden = true;
    const top = state.classes.slice(0, 12);
    surfaceMeta.textContent = `${state.classes.length} detected`;

    for (const cls of top) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "rs-surface-btn";
      btn.dataset.classId = String(cls.id);
      btn.setAttribute("aria-pressed", String(state.selectedClassId === cls.id));

      const topRow = document.createElement("span");
      topRow.className = "rs-surface-top";

      const nameWrap = document.createElement("span");
      nameWrap.className = "rs-surface-name";
      const dot = document.createElement("span");
      dot.className = "rs-surface-dot";
      const edit = state.surfaceEdits.get(cls.id);
      dot.style.setProperty(
        "--dot-rgb",
        rgbCss(edit ? edit.rgb : colorForSurfaceClass(cls.id)),
      );
      const nameText = document.createTextNode(formatSurfaceName(cls.label));
      nameWrap.append(dot, nameText);

      const pct = document.createElement("span");
      pct.className = "rs-surface-pct";
      pct.textContent = `${(cls.coverage * 100).toFixed(1)}%`;

      topRow.append(nameWrap, pct);

      const bar = document.createElement("span");
      bar.className = "rs-surface-bar";
      const fill = document.createElement("span");
      fill.style.inlineSize = `${Math.max(4, Math.min(100, cls.coverage * 100))}%`;
      bar.append(fill);

      btn.append(topRow, bar);
      btn.addEventListener("click", () => selectSurface(cls.id));
      surfaceList.append(btn);
    }
  }

  function syncMaterialSlidersForSelection() {
    const edit = state.selectedClassId != null
      ? state.surfaceEdits.get(state.selectedClassId)
      : null;
    const activeSwatchId = edit?.swatchId || "";
    for (const btn of swatchGrid.querySelectorAll("button[data-swatch-id]")) {
      btn.setAttribute("aria-pressed", String(btn.dataset.swatchId === activeSwatchId));
    }
    const opacityVal = Math.round((edit?.opacity ?? 0.8) * 100);
    const lightVal = Math.round((edit?.lightness ?? 0) * 100);
    const satVal = Math.round((edit?.saturation ?? 1) * 100);
    opacityInput.value = String(opacityVal);
    opacityOut.textContent = `${opacityVal}%`;
    lightnessInput.value = String(lightVal);
    lightnessOut.textContent = `${lightVal > 0 ? "+" : ""}${lightVal}%`;
    saturationInput.value = String(satVal);
    saturationOut.textContent = `${satVal}%`;
    if (edit?.rgb) {
      customTintInput.value = rgbToColorInputValue(edit.rgb);
    }
  }

  function selectSurface(classId) {
    state.selectedClassId = classId;
    renderSurfaceList();
    syncMaterialSlidersForSelection();
    scheduleCompositeAndPaint();
    const cls = state.classes.find((c) => c.id === classId);
    if (cls) {
      setStatus(
        `Selected ${formatSurfaceName(cls.label)} (${
          (cls.coverage * 100).toFixed(1)
        }% of scene). Choose a paint swatch or adjust lighting.`,
      );
    }
  }

  function applySwatchToSelectedSurface(swatch) {
    if (state.selectedClassId == null) {
      if (state.classes.length) {
        const initial = chooseInitialSurface(state.classes);
        state.selectedClassId = initial?.id ?? null;
      } else {
        setStatus(
          "Run Analyze Room first so paints lock onto detected walls, floors, and fabrics.",
        );
        return { ok: false, reason: "no-surfaces" };
      }
    }
    if (state.selectedClassId == null) return { ok: false, reason: "no-surfaces" };
    const existing = state.surfaceEdits.get(state.selectedClassId);
    state.surfaceEdits.set(state.selectedClassId, {
      swatchId: swatch.id,
      name: swatch.name,
      finish: swatch.finish,
      rgb: [...swatch.rgb],
      opacity: existing?.opacity ?? swatch.defaultOpacity ?? 0.8,
      lightness: swatch.lightness ?? existing?.lightness ?? 0,
      saturation: existing?.saturation ?? 1,
    });
    renderSurfaceList();
    syncMaterialSlidersForSelection();
    scheduleCompositeAndPaint();
    const cls = state.classes.find((c) => c.id === state.selectedClassId);
    setStatus(
      `Applied ${swatch.name} (${swatch.finish}) to ${
        formatSurfaceName(cls?.label || "surface")
      }. Drag the wipe divider to compare.`,
    );
    return { ok: true, surface: cls?.label || "", swatch: swatch.name };
  }

  function renderGuardList() {
    guardList.replaceChildren();
    const visible = state.detections.filter((d) => d.score >= state.guardThreshold);
    if (!visible.length) {
      guardEmpty.hidden = false;
      guardEmpty.textContent = state.detections.length
        ? "No detections above current confidence threshold."
        : "Run Analyze Room to detect furniture, lamps, art, and decor to protect from paint spill.";
      guardMeta.textContent = "0 protected";
      return;
    }
    guardEmpty.hidden = true;
    const activeCount = visible.filter((d) => state.enabledGuardIds.has(d.id)).length;
    guardMeta.textContent = `${activeCount} of ${visible.length} protected`;

    for (const det of visible.slice(0, 18)) {
      const row = document.createElement("label");
      row.className = "rs-guard-item";

      const left = document.createElement("span");
      left.className = "rs-guard-left";
      const cb = document.createElement("input");
      cb.type = "checkbox";
      cb.checked = state.enabledGuardIds.has(det.id);
      cb.setAttribute("aria-label", `Protect ${det.label} (${Math.round(det.score * 100)}%)`);
      cb.addEventListener("change", () => {
        if (cb.checked) state.enabledGuardIds.add(det.id);
        else state.enabledGuardIds.delete(det.id);
        rebuildGuardMask();
        renderGuardList();
        scheduleCompositeAndPaint();
      });
      const text = document.createTextNode(det.label);
      left.append(cb, text);

      const score = document.createElement("span");
      score.className = "rs-guard-score";
      score.textContent = `${Math.round(det.score * 100)}%`;

      row.append(left, score);
      guardList.append(row);
    }
  }

  function renderAmbienceList() {
    ambienceList.replaceChildren();
    const deltas = computeAmbienceDeltas(state.beforeAmbience, state.afterAmbience);
    state.ambienceDeltas = deltas;
    if (!deltas.length) {
      ambienceEmpty.hidden = false;
      ambienceMeta.textContent = "Awaiting analysis";
      return;
    }
    ambienceEmpty.hidden = true;
    const top = deltas[0];
    ambienceMeta.textContent = `Top: ${top.label} (${top.afterPct.toFixed(1)}%)`;

    for (const row of deltas) {
      const wrap = document.createElement("div");
      wrap.className = "rs-amb-row";

      const head = document.createElement("div");
      head.className = "rs-amb-head";
      const name = document.createElement("span");
      name.className = "rs-amb-name";
      name.textContent = row.label;

      const vals = document.createElement("span");
      vals.className = "rs-amb-vals";
      vals.append(document.createTextNode(`${row.afterPct.toFixed(1)}%`));
      const deltaEl = document.createElement("span");
      deltaEl.className = `rs-amb-delta ${
        row.direction === "up" ? "is-up" : row.direction === "down" ? "is-down" : ""
      }`;
      const sign = row.deltaPct > 0 ? "+" : "";
      deltaEl.textContent = `${sign}${row.deltaPct.toFixed(1)}%`;
      vals.append(deltaEl);

      head.append(name, vals);

      const track = document.createElement("div");
      track.className = "rs-amb-track";
      const afterBar = document.createElement("div");
      afterBar.className = "rs-amb-bar-after";
      afterBar.style.inlineSize = `${Math.max(1, Math.min(100, row.afterPct))}%`;
      const beforeMark = document.createElement("div");
      beforeMark.className = "rs-amb-bar-before";
      beforeMark.style.insetInlineStart = `${Math.max(0, Math.min(99, row.beforePct))}%`;
      track.append(afterBar, beforeMark);

      wrap.append(head, track);
      ambienceList.append(wrap);
    }
  }

  function renderPresetButtons() {
    scenePresetRow.replaceChildren();
    for (const preset of SCENE_PRESETS) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "rs-preset-btn";
      btn.dataset.presetId = preset.id;
      btn.setAttribute("aria-pressed", String(state.presetId === preset.id));
      const strong = document.createElement("strong");
      strong.textContent = preset.label;
      const sub = document.createElement("span");
      sub.textContent = preset.subtitle;
      btn.append(strong, sub);
      btn.addEventListener("click", () => {
        void loadPresetScene(preset);
      });
      scenePresetRow.append(btn);
    }
  }

  function renderSwatchButtons() {
    swatchGrid.replaceChildren();
    for (const swatch of PAINT_SWATCHES) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "rs-swatch-btn";
      btn.dataset.swatchId = swatch.id;
      btn.setAttribute("aria-pressed", "false");

      const chip = document.createElement("span");
      chip.className = "rs-swatch-chip";
      chip.style.setProperty("--swatch-rgb", rgbCss(swatch.rgb));

      const label = document.createElement("span");
      label.className = "rs-swatch-label";
      const strong = document.createElement("strong");
      strong.textContent = swatch.name;
      const finish = document.createElement("span");
      finish.textContent = swatch.finish;
      label.append(strong, finish);

      btn.append(chip, label);
      btn.addEventListener("click", () => applySwatchToSelectedSurface(swatch));
      swatchGrid.append(btn);
    }
  }

  function setWorkingPixelsFromCanvas(sourceCanvas, meta) {
    const scale = Math.min(1, MAX_WORKING_EDGE / Math.max(sourceCanvas.width, sourceCanvas.height));
    const w = Math.max(64, Math.round(sourceCanvas.width * scale));
    const h = Math.max(64, Math.round(sourceCanvas.height * scale));
    const off = document.createElement("canvas");
    off.width = w;
    off.height = h;
    const octx = off.getContext("2d", { willReadFrequently: true });
    octx.drawImage(sourceCanvas, 0, 0, w, h);
    const imgData = octx.getImageData(0, 0, w, h);

    state.sceneEpoch += 1;
    state.width = w;
    state.height = h;
    state.sourceRgba = new Uint8ClampedArray(imgData.data);
    state.editedRgba = new Uint8ClampedArray(imgData.data);
    state.maskRgba = null;
    state.labelIds = null;
    state.classes = [];
    state.selectedClassId = null;
    state.surfaceEdits.clear();
    state.detections = [];
    state.enabledGuardIds.clear();
    state.guardMask = null;
    state.beforeAmbience = [];
    state.afterAmbience = [];
    state.ambienceDeltas = [];
    state.warmth = 0;
    state.contrast = 0;
    warmthInput.value = "0";
    warmthOut.textContent = "0";
    contrastInput.value = "0";
    contrastOut.textContent = "0%";
    state.sceneName = meta.sceneName;
    state.attribution = meta.attribution;
    state.sourceUrl = meta.sourceUrl || "";
    state.license = meta.license || "";
    state.licenseUrl = meta.licenseUrl || "";

    renderPresetButtons();
    renderSurfaceList();
    renderGuardList();
    renderAmbienceList();
    syncMaterialSlidersForSelection();
    updateCredit();
    paintCanvas();
    syncControls();
  }

  function loadImageElement(src) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.decoding = "async";
      img.onload = () => resolve(img);
      img.onerror = () => reject(new Error(`Could not load scene image (${src}).`));
      img.src = src;
    });
  }

  async function loadPresetScene(preset) {
    state.presetId = preset.id;
    renderPresetButtons();
    setStatus(`Loading ${preset.label}…`);

    if (preset.kind === "procedural") {
      const off = document.createElement("canvas");
      off.width = 768;
      off.height = 512;
      renderProceduralLivingRoom(off.getContext("2d"), 768, 512);
      setWorkingPixelsFromCanvas(off, {
        sceneName: preset.label,
        attribution: preset.attribution,
        license: preset.license,
      });
      setStatus(
        "Modern Living Room ready. Click Analyze Room to segment walls, guard furniture, and score ambience.",
      );
      return;
    }

    try {
      let img;
      try {
        img = await loadImageElement(preset.src);
      } catch {
        img = await loadImageElement(preset.fallbackSrc);
      }
      const off = document.createElement("canvas");
      off.width = img.naturalWidth || img.width;
      off.height = img.naturalHeight || img.height;
      off.getContext("2d").drawImage(img, 0, 0);
      setWorkingPixelsFromCanvas(off, {
        sceneName: preset.label,
        attribution: preset.attribution,
        sourceUrl: preset.sourceUrl,
        license: preset.license,
        licenseUrl: preset.licenseUrl,
      });
      setStatus(
        `${preset.label} ready (${state.width}×${state.height}). Click Analyze Room to detect surfaces, furniture guards, and ambience.`,
      );
    } catch (err) {
      // Fallback honestly to procedural living room while surfacing the image error visibly
      const off = document.createElement("canvas");
      off.width = 768;
      off.height = 512;
      renderProceduralLivingRoom(off.getContext("2d"), 768, 512);
      setWorkingPixelsFromCanvas(off, {
        sceneName: "Modern Living Room (Fallback)",
        attribution: "Procedural local fallback",
        license: "CC0 1.0",
      });
      setStatus(`${String(err?.message || err)} Loaded procedural living room instead.`, "err");
    }
  }

  async function loadUploadedFile(file) {
    if (!file) return;
    if (!file.type || !file.type.startsWith("image/")) {
      setStatus("Please select a valid local image file (PNG, JPEG, WebP, or AVIF).", "err");
      return;
    }
    const url = URL.createObjectURL(file);
    try {
      const img = await loadImageElement(url);
      const off = document.createElement("canvas");
      off.width = img.naturalWidth || img.width;
      off.height = img.naturalHeight || img.height;
      off.getContext("2d").drawImage(img, 0, 0);
      state.presetId = "";
      setWorkingPixelsFromCanvas(off, {
        sceneName: file.name || "Uploaded Room Photo",
        attribution: "Local device photo (never uploaded)",
      });
      setStatus(
        `Loaded ${
          file.name || "local photo"
        } (${state.width}×${state.height}) locally. Click Analyze Room to segment surfaces.`,
      );
    } catch (err) {
      setStatus(`Failed to read image: ${String(err?.message || err)}`, "err");
    } finally {
      URL.revokeObjectURL(url);
    }
  }

  async function runFullRoomAnalysis() {
    if (!state.sourceRgba || state.analyzing) return;
    const allReady = state.ready.segformer && state.ready.dfine && state.ready.tinyclip;
    if (!allReady) {
      if (studioPack) {
        state.pendingAutoAnalyze = true;
        setStatus("Downloading & initialising local room models (~64.5 MB CPU WASM)…");
        syncControls();
        await studioPack.triggerPrimaryAction();
        if (!(state.ready.segformer && state.ready.dfine && state.ready.tinyclip)) {
          state.pendingAutoAnalyze = false;
          syncControls();
          return;
        }
        state.pendingAutoAnalyze = false;
      } else {
        setStatus("Load the local models below before running room analysis.", "err");
        return;
      }
    }

    const myEpoch = state.sceneEpoch;
    state.analyzing = true;
    state.diagnostics.nanCount = 0;
    syncControls();

    try {
      const rgb = rgbaToRgb(state.sourceRgba);

      setStatus("Step 1/3 · Segmenting room surfaces (SegFormer-B2 ADE20K)…");
      const seg = await workerClient.segment(rgb, state.width, state.height);
      if (myEpoch !== state.sceneEpoch) return;
      state.labelIds = new Uint8Array(seg.labelIds);
      state.classes = seg.classes || [];
      state.diagnostics.segformerMs = seg.ms || 0;
      state.diagnostics.nanCount += seg.nanCount || 0;
      const initialSurface = chooseInitialSurface(state.classes);
      state.selectedClassId = initialSurface?.id ?? null;
      renderSurfaceList();
      syncMaterialSlidersForSelection();
      recomputeEditedPixels();
      paintCanvas();
      await yieldToMain();

      setStatus("Step 2/3 · Detecting furniture & decor guard boxes (D-FINE Small Obj365)…");
      const det = await workerClient.detect(rgb, state.width, state.height, 0.16);
      if (myEpoch !== state.sceneEpoch) return;
      state.detections = det.detections || [];
      state.enabledGuardIds.clear();
      for (const item of state.detections) {
        if (isDefaultGuardedObject(item.label)) state.enabledGuardIds.add(item.id);
      }
      if (state.enabledGuardIds.size === 0) {
        for (const item of state.detections.slice(0, 6)) state.enabledGuardIds.add(item.id);
      }
      state.diagnostics.dfineMs = det.ms || 0;
      state.diagnostics.nanCount += det.nanCount || 0;
      rebuildGuardMask();
      renderGuardList();
      recomputeEditedPixels();
      paintCanvas();
      await yieldToMain();

      setStatus("Step 3/3 · Scoring baseline interior ambience (TinyCLIP ViT-8M/16)…");
      state.ambienceQueries = parseAmbienceQueries(ambienceInput.value, DEFAULT_AMBIENCE_STYLES);
      const clipBefore = await workerClient.scoreAmbience(
        rgb,
        state.width,
        state.height,
        state.ambienceQueries,
        "before",
      );
      if (myEpoch !== state.sceneEpoch) return;
      state.beforeAmbience = clipBefore.scores || [];
      state.afterAmbience = [...state.beforeAmbience];
      state.diagnostics.tinyclipBeforeMs = clipBefore.ms || 0;
      state.diagnostics.tinyclipAfterMs = clipBefore.ms || 0;
      state.diagnostics.nanCount += clipBefore.nanCount || 0;
      renderAmbienceList();

      const selName = initialSurface ? formatSurfaceName(initialSurface.label) : "a surface";
      setStatus(
        `Room analyzed in ${
          state.diagnostics.segformerMs + state.diagnostics.dfineMs +
          state.diagnostics.tinyclipBeforeMs
        } ms — ${state.classes.length} surfaces, ${state.detections.length} objects detected. Pick a paint swatch for ${selName} or click directly on the photo.`,
      );
    } catch (err) {
      if (!err?.disposed) {
        setStatus(`Room analysis failed: ${String(err?.message || err)}`, "err");
      }
    } finally {
      state.analyzing = false;
      syncControls();
    }
  }

  async function rescoreAfterAmbience() {
    if (!state.sourceRgba || !state.ready.tinyclip || state.scoringAmbience) return;
    const myEpoch = state.sceneEpoch;
    state.scoringAmbience = true;
    syncControls();
    try {
      recomputeEditedPixels();
      const queries = parseAmbienceQueries(ambienceInput.value, DEFAULT_AMBIENCE_STYLES);
      const queriesChanged = queries.length !== state.ambienceQueries.length ||
        queries.some((q, i) => q !== state.ambienceQueries[i]);
      state.ambienceQueries = queries;

      if (!state.beforeAmbience.length || queriesChanged) {
        setStatus("Scoring original room ambience (TinyCLIP)…");
        const beforeRgb = rgbaToRgb(state.sourceRgba);
        const beforeRes = await workerClient.scoreAmbience(
          beforeRgb,
          state.width,
          state.height,
          queries,
          "before",
        );
        if (myEpoch !== state.sceneEpoch) return;
        state.beforeAmbience = beforeRes.scores || [];
        state.diagnostics.tinyclipBeforeMs = beforeRes.ms || 0;
        state.diagnostics.nanCount += beforeRes.nanCount || 0;
      }

      setStatus("Scoring edited room ambience (TinyCLIP)…");
      const afterRgb = rgbaToRgb(state.editedRgba || state.sourceRgba);
      const afterRes = await workerClient.scoreAmbience(
        afterRgb,
        state.width,
        state.height,
        queries,
        "after",
      );
      if (myEpoch !== state.sceneEpoch) return;
      state.afterAmbience = afterRes.scores || [];
      state.diagnostics.tinyclipAfterMs = afterRes.ms || 0;
      state.diagnostics.nanCount += afterRes.nanCount || 0;
      renderAmbienceList();
      const biggest = [...state.ambienceDeltas].sort(
        (a, b) => Math.abs(b.deltaPct) - Math.abs(a.deltaPct),
      )[0];
      if (biggest) {
        const sign = biggest.deltaPct > 0 ? "+" : "";
        setStatus(
          `Ambience re-scored (${afterRes.ms} ms): "${biggest.label}" shifted ${sign}${
            biggest.deltaPct.toFixed(1)
          }% (${biggest.beforePct.toFixed(1)}% → ${biggest.afterPct.toFixed(1)}%).`,
        );
      } else {
        setStatus(`Ambience re-scored in ${afterRes.ms} ms.`);
      }
    } catch (err) {
      if (!err?.disposed) {
        setStatus(`Ambience scoring failed: ${String(err?.message || err)}`, "err");
      }
    } finally {
      state.scoringAmbience = false;
      syncControls();
    }
  }

  function exportBeforeAfterPng() {
    if (!state.sourceRgba || !state.width || !state.height) return;
    recomputeEditedPixels();
    const w = state.width;
    const h = state.height;
    const out = document.createElement("canvas");
    if (state.viewMode === "split") {
      out.width = w * 2 + 12;
      out.height = h;
      const octx = out.getContext("2d");
      octx.fillStyle = "rgb(249 248 244)";
      octx.fillRect(0, 0, out.width, out.height);
      octx.putImageData(new ImageData(state.sourceRgba, w, h), 0, 0);
      octx.putImageData(new ImageData(state.editedRgba || state.sourceRgba, w, h), w + 12, 0);
    } else {
      out.width = w;
      out.height = h;
      out.getContext("2d").putImageData(
        new ImageData(state.editedRgba || state.sourceRgba, w, h),
        0,
        0,
      );
    }
    out.toBlob((blob) => {
      if (!blob) {
        setStatus("Could not encode PNG export.", "err");
        return;
      }
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = state.viewMode === "split"
        ? "room-studio-before-after.png"
        : "room-studio-edited.png";
      a.click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
      setStatus(`Exported ${a.download} (${Math.round(blob.size / 1024)} KB) locally.`);
    }, "image/png");
  }

  function getCurrentMaterialSpecJson() {
    return buildMaterialSpecJson({
      sceneName: state.sceneName,
      width: state.width,
      height: state.height,
      warmth: state.warmth,
      contrast: state.contrast,
      guardEnabled: state.guardEnabled,
      guardPaddingPx: state.guardPaddingPx,
      guardThreshold: state.guardThreshold,
      classes: state.classes,
      surfaceEdits: state.surfaceEdits,
      detections: state.detections,
      enabledGuardIds: state.enabledGuardIds,
      ambienceDeltas: state.ambienceDeltas,
      diagnostics: state.diagnostics,
    });
  }

  function exportMaterialSpec() {
    const jsonText = getCurrentMaterialSpecJson();
    const blob = new Blob([jsonText], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "room-material-spec.json";
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    setStatus(`Exported room-material-spec.json (${blob.size} bytes) locally.`);
  }

  // ── Canvas Pointer (Split-Wipe Drag + Click-to-Pick Surface) & Keyboard ───
  let draggingWipe = false;

  function canvasCoordsFromEvent(e) {
    const rect = stageCanvas.getBoundingClientRect();
    const nx = clamp((e.clientX - rect.left) / Math.max(1, rect.width), 0, 1);
    const ny = clamp((e.clientY - rect.top) / Math.max(1, rect.height), 0, 1);
    return {
      nx,
      ny,
      px: Math.round(nx * (state.width - 1)),
      py: Math.round(ny * (state.height - 1)),
    };
  }

  stageCanvas.addEventListener("pointerdown", (e) => {
    if (!state.width || !state.height || e.button !== 0) return;
    const { nx, px, py } = canvasCoordsFromEvent(e);
    const wipeNorm = state.wipePct / 100;
    if (state.viewMode === "split" && Math.abs(nx - wipeNorm) < 0.065) {
      draggingWipe = true;
      stageCanvas.setPointerCapture?.(e.pointerId);
      return;
    }
    if (state.labelIds) {
      const picked = pickSurfaceAtPixel(
        state.labelIds,
        state.width,
        state.height,
        px,
        py,
        state.classes,
      );
      if (picked) selectSurface(picked.id);
    } else if (state.viewMode === "split") {
      state.wipePct = Math.round(nx * 100);
      wipeRange.value = String(state.wipePct);
      wipeOutput.textContent = `${state.wipePct}%`;
      paintCanvas();
    }
  });

  stageCanvas.addEventListener("pointermove", (e) => {
    if (!draggingWipe) return;
    const { nx } = canvasCoordsFromEvent(e);
    state.wipePct = Math.round(nx * 100);
    wipeRange.value = String(state.wipePct);
    wipeOutput.textContent = `${state.wipePct}%`;
    paintCanvas();
  });

  const endWipeDrag = () => {
    draggingWipe = false;
  };
  stageCanvas.addEventListener("pointerup", endWipeDrag);
  stageCanvas.addEventListener("pointercancel", endWipeDrag);

  stageCanvas.addEventListener("keydown", (e) => {
    if (!state.width || !state.height) return;
    const step = e.shiftKey ? 0.08 : 0.03;
    if (e.key === "ArrowLeft") {
      e.preventDefault();
      state.showCursor = true;
      state.cursorX = clamp(state.cursorX - step, 0, 1);
      paintCanvas();
    } else if (e.key === "ArrowRight") {
      e.preventDefault();
      state.showCursor = true;
      state.cursorX = clamp(state.cursorX + step, 0, 1);
      paintCanvas();
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      state.showCursor = true;
      state.cursorY = clamp(state.cursorY - step, 0, 1);
      paintCanvas();
    } else if (e.key === "ArrowDown") {
      e.preventDefault();
      state.showCursor = true;
      state.cursorY = clamp(state.cursorY + step, 0, 1);
      paintCanvas();
    } else if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      if (state.labelIds) {
        const px = Math.round(state.cursorX * (state.width - 1));
        const py = Math.round(state.cursorY * (state.height - 1));
        const picked = pickSurfaceAtPixel(
          state.labelIds,
          state.width,
          state.height,
          px,
          py,
          state.classes,
        );
        if (picked) selectSurface(picked.id);
      }
    }
  });

  stageCanvas.addEventListener("blur", () => {
    if (state.showCursor) {
      state.showCursor = false;
      paintCanvas();
    }
  });

  // ── UI Event Wiring ────────────────────────────────────────────────────────
  photoFileInput.addEventListener("change", () => {
    const file = photoFileInput.files?.[0];
    if (file) void loadUploadedFile(file);
    photoFileInput.value = "";
  });

  stageFrame.addEventListener("dragover", (e) => {
    e.preventDefault();
    stageFrame.classList.add("is-drop-active");
  });
  stageFrame.addEventListener("dragleave", () => {
    stageFrame.classList.remove("is-drop-active");
  });
  stageFrame.addEventListener("drop", (e) => {
    e.preventDefault();
    stageFrame.classList.remove("is-drop-active");
    const file = e.dataTransfer?.files?.[0];
    if (file) void loadUploadedFile(file);
  });

  window.addEventListener("paste", (e) => {
    const items = e.clipboardData?.items || [];
    for (const item of items) {
      if (item.type?.startsWith("image/")) {
        const file = item.getAsFile?.();
        if (file) {
          e.preventDefault();
          void loadUploadedFile(file);
          return;
        }
      }
    }
  });

  analyzeRoomBtn.addEventListener("click", () => {
    void runFullRoomAnalysis();
  });

  resetEditsBtn.addEventListener("click", () => {
    state.surfaceEdits.clear();
    state.warmth = 0;
    state.contrast = 0;
    warmthInput.value = "0";
    warmthOut.textContent = "0";
    contrastInput.value = "0";
    contrastOut.textContent = "0%";
    if (state.beforeAmbience.length) {
      state.afterAmbience = [...state.beforeAmbience];
      renderAmbienceList();
    }
    renderSurfaceList();
    syncMaterialSlidersForSelection();
    scheduleCompositeAndPaint();
    setStatus("Reset all surface paints and lighting adjustments.");
  });

  for (const btn of viewModeGroup.querySelectorAll("button[data-view]")) {
    btn.addEventListener("click", () => {
      state.viewMode = btn.dataset.view;
      paintCanvas();
      syncControls();
    });
  }

  guardToggleBtn.addEventListener("click", () => {
    state.guardEnabled = !state.guardEnabled;
    scheduleCompositeAndPaint();
  });

  wipeRange.addEventListener("input", () => {
    state.wipePct = Number(wipeRange.value);
    wipeOutput.textContent = `${state.wipePct}%`;
    paintCanvas();
  });

  clearSurfaceBtn.addEventListener("click", () => {
    if (state.selectedClassId == null) return;
    state.surfaceEdits.delete(state.selectedClassId);
    renderSurfaceList();
    syncMaterialSlidersForSelection();
    scheduleCompositeAndPaint();
    setStatus("Cleared material override for selected surface.");
  });

  customTintInput.addEventListener("input", () => {
    const rgb = parseCssColorToRgb(customTintInput.value);
    if (!rgb) return;
    applySwatchToSelectedSurface({
      id: "custom-tint",
      name: "Custom Tint",
      finish: "Custom",
      rgb,
      defaultOpacity: Number(opacityInput.value) / 100 || 0.8,
      lightness: Number(lightnessInput.value) / 100 || 0,
    });
  });

  const updateSelectedSurfaceParam = (key, value) => {
    if (state.selectedClassId == null) return;
    const edit = state.surfaceEdits.get(state.selectedClassId);
    if (!edit) return;
    edit[key] = value;
    scheduleCompositeAndPaint();
  };

  opacityInput.addEventListener("input", () => {
    const v = Number(opacityInput.value);
    opacityOut.textContent = `${v}%`;
    updateSelectedSurfaceParam("opacity", v / 100);
  });

  lightnessInput.addEventListener("input", () => {
    const v = Number(lightnessInput.value);
    lightnessOut.textContent = `${v > 0 ? "+" : ""}${v}%`;
    updateSelectedSurfaceParam("lightness", v / 100);
  });

  saturationInput.addEventListener("input", () => {
    const v = Number(saturationInput.value);
    saturationOut.textContent = `${v}%`;
    updateSelectedSurfaceParam("saturation", v / 100);
  });

  warmthInput.addEventListener("input", () => {
    state.warmth = Number(warmthInput.value);
    warmthOut.textContent = `${state.warmth > 0 ? "+" : ""}${state.warmth}`;
    scheduleCompositeAndPaint();
  });

  contrastInput.addEventListener("input", () => {
    state.contrast = Number(contrastInput.value);
    contrastOut.textContent = `${state.contrast > 0 ? "+" : ""}${state.contrast}%`;
    scheduleCompositeAndPaint();
  });

  guardPadInput.addEventListener("input", () => {
    state.guardPaddingPx = Number(guardPadInput.value);
    guardPadOut.textContent = `${state.guardPaddingPx} px`;
    rebuildGuardMask();
    scheduleCompositeAndPaint();
  });

  guardThreshInput.addEventListener("input", () => {
    state.guardThreshold = Number(guardThreshInput.value) / 100;
    guardThreshOut.textContent = `${Math.round(state.guardThreshold * 100)}%`;
    rebuildGuardMask();
    renderGuardList();
    scheduleCompositeAndPaint();
  });

  rescoreAmbienceBtn.addEventListener("click", () => {
    void rescoreAfterAmbience();
  });

  exportPngBtn.addEventListener("click", exportBeforeAfterPng);
  exportJsonBtn.addEventListener("click", exportMaterialSpec);

  // ── Shared createModelLoader + createModelPack (tuckIndividual: true) ──────
  const segformerLoader = createModelLoader({
    mount: $("loader-segformer"),
    group: false,
    label: "Stage 1 · SegFormer-B2 Surfaces",
    model: {
      modelId: "Xenova/segformer-b2-finetuned-ade-512-512",
      runtime: "transformers.js",
      dtype: MODEL_DTYPE,
      sizeMB: SEGFORMER_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => workerClient.loadStage("segformer", onProgress),
    onReady: () => {
      state.ready.segformer = true;
      syncControls();
    },
    onError: (err) => {
      state.ready.segformer = false;
      setStatus(`SegFormer-B2 load error: ${String(err?.message || err)}`, "err");
      syncControls();
    },
    dispose: () => workerClient.disposeStage("segformer", "SegFormer-B2 released from memory"),
    onDispose: () => {
      state.ready.segformer = false;
      syncControls();
    },
  });

  const dfineLoader = createModelLoader({
    mount: $("loader-dfine"),
    group: false,
    label: "Stage 2 · D-FINE Furniture Guard",
    model: {
      modelId: "onnx-community/dfine_s_obj365-ONNX",
      runtime: "transformers.js",
      dtype: MODEL_DTYPE,
      sizeMB: DFINE_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => workerClient.loadStage("dfine", onProgress),
    onReady: () => {
      state.ready.dfine = true;
      syncControls();
    },
    onError: (err) => {
      state.ready.dfine = false;
      setStatus(`D-FINE load error: ${String(err?.message || err)}`, "err");
      syncControls();
    },
    dispose: () => workerClient.disposeStage("dfine", "D-FINE Small Obj365 released from memory"),
    onDispose: () => {
      state.ready.dfine = false;
      syncControls();
    },
  });

  const tinyclipLoader = createModelLoader({
    mount: $("loader-tinyclip"),
    group: false,
    label: "Stage 3 · TinyCLIP Ambience",
    model: {
      modelId: "onnx-community/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M-ONNX",
      runtime: "transformers.js",
      dtype: MODEL_DTYPE,
      sizeMB: TINYCLIP_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => workerClient.loadStage("tinyclip", onProgress),
    onReady: () => {
      state.ready.tinyclip = true;
      syncControls();
    },
    onError: (err) => {
      state.ready.tinyclip = false;
      setStatus(`TinyCLIP load error: ${String(err?.message || err)}`, "err");
      syncControls();
    },
    dispose: () => workerClient.disposeStage("tinyclip", "TinyCLIP ViT-8M/16 released from memory"),
    onDispose: () => {
      state.ready.tinyclip = false;
      syncControls();
    },
  });

  const packMount = document.querySelector("[data-model-pack]");
  if (packMount && typeof createModelPack === "function") {
    studioPack = createModelPack({
      mount: packMount,
      loaders: [segformerLoader, dfineLoader, tinyclipLoader],
      title: `Local Room Studio Engine (~${TOTAL_PACK_SIZE_MB} MB CPU WASM · 3 Models)`,
      description:
        "Cached privately in your browser for SegFormer-B2 surface masks, D-FINE furniture guard boxes, and TinyCLIP ambience scoring.",
      tuckIndividual: true,
    });
  }

  // Register WebMCP tools with clean pagehide teardown
  const webMcp = registerRoomStudioWebMcpTools({
    getState: () => state,
    applyMaterial: ({ surface, swatchId, opacity }) => {
      const target = String(surface || "").trim().toLowerCase();
      const cls = state.classes.find((c) => c.label.toLowerCase() === target);
      const swatch = PAINT_SWATCHES.find((s) => s.id === swatchId);
      if (!cls) return { ok: false, error: `Surface "${surface}" not currently segmented.` };
      if (!swatch) return { ok: false, error: `Unknown swatch "${swatchId}".` };
      state.selectedClassId = cls.id;
      const customSwatch = typeof opacity === "number"
        ? { ...swatch, defaultOpacity: clamp(opacity, 0, 1) }
        : swatch;
      return applySwatchToSelectedSurface(customSwatch);
    },
    exportSpec: getCurrentMaterialSpecJson,
  });

  window.addEventListener("pagehide", () => {
    webMcp.cleanup();
    shell.destroy?.();
    workerClient.terminate();
  });

  // Initial UI render & default scene load
  ambienceInput.value = DEFAULT_AMBIENCE_STYLES.join(", ");
  customTintInput.value = rgbToColorInputValue(PAINT_SWATCHES[2].rgb);
  renderPresetButtons();
  renderSwatchButtons();
  renderSurfaceList();
  renderGuardList();
  renderAmbienceList();
  syncControls();
  void loadPresetScene(SCENE_PRESETS[0]);

  return {
    state,
    workerClient,
    runFullRoomAnalysis,
    rescoreAfterAmbience,
    applySwatchToSelectedSurface,
    exportMaterialSpec,
    models: {
      segformer: { id: SEGFORMER_MODEL_ID, sizeMB: SEGFORMER_SIZE_MB, license: SEGFORMER_LICENSE },
      dfine: { id: DFINE_MODEL_ID, sizeMB: DFINE_SIZE_MB, license: DFINE_LICENSE },
      tinyclip: { id: TINYCLIP_MODEL_ID, sizeMB: TINYCLIP_SIZE_MB, license: TINYCLIP_LICENSE },
    },
  };
}
