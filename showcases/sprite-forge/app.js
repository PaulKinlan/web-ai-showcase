// Sprite Forge Controller (/showcases/sprite-forge/, standalone PWA: sprites.webai.show)
// Chains 2 core CPU-WASM workers (~84.87 MB) + optional Stage 3 multilingual caption worker (+118.31 MB):
//   Stage 1: ./sprite-worker.js   (ihor-umanets/pixelsprite-canvas-v2, 80.30 MB, onnxruntime-web 1.21.0)
//   Stage 2: ../../models/u-2-netp/worker.js (BritishWerewolf/U-2-Netp, 4.57 MB, onnxruntime-web 1.21.0)
//   Stage 3: ../../models/distilbert-base-multilingual-cased-ner-hrl/embed-worker.js
//            (Xenova/paraphrase-multilingual-MiniLM-L12-v2, 118.31 MB q8, Transformers.js 3.7.5)
//
// Zero DOM access at module top level so Node 22 unit tests can import WORKER_URLS,
// StageWorkerClient, isDisposedError, yieldToMain, and registerSpriteForgeWebMcpTools cleanly.

import {
  buildCssBoxShadowArt,
  buildFaviconIcoBytes,
  buildPresetSilhouetteMask,
  buildTelemetryReportJson,
  CARTRIDGE_SLOTS,
  clamp,
  computeSpriteSheetLayout,
  computeU2NetLayout,
  CORE_PACK_SIZE_MB,
  countSpriteStats,
  decodeBase64Float32,
  DEFAULT_PARAMS,
  extractSilhouetteFromSaliency,
  extractUniqueColors,
  flipHorizontalPixels,
  floodFillPixels,
  getHardwarePalette,
  getPhotoPreset,
  HARDWARE_PALETTES,
  MAX_UPLOAD_BYTES,
  MINILM_DTYPE,
  MINILM_RUNTIME,
  MINILM_SIZE_MB,
  paintMaskBit,
  paintPixel,
  PHOTO_PRESETS,
  PIXELSPRITE_DTYPE,
  PIXELSPRITE_RUNTIME,
  PIXELSPRITE_SIZE_MB,
  PIXELSPRITE_URLS,
  quantizeRgbaToPalette,
  renderSpriteSheet,
  resizeMaskNearest,
  rgbCss,
  SILHOUETTE_PRESETS,
  SUPPORTED_SIZES,
  U2NETP_DTYPE,
  U2NETP_INPUT_SIZE,
  U2NETP_RUNTIME,
  U2NETP_SIZE_MB,
} from "./sprite-core.mjs";

export const WORKER_URLS = Object.freeze({
  pixelsprite: new URL("./sprite-worker.js", import.meta.url),
  u2netp: new URL("../../models/u-2-netp/worker.js", import.meta.url),
  minilm: new URL("../../models/distilbert-base-multilingual-cased-ner-hrl/embed-worker.js", import.meta.url),
});

function makeDisposedError(message) {
  const err = new Error(message || "Model released from memory");
  err.code = "DISPOSED";
  err.isDisposed = true;
  return err;
}

function makeCancelledError(message) {
  const err = new Error(message || "Generation cancelled");
  err.code = "CANCELLED";
  err.isCancelled = true;
  return err;
}

export function isDisposedError(err) {
  return Boolean(
    err &&
      (err.isDisposed === true ||
        err.code === "DISPOSED" ||
        err.isCancelled === true ||
        err.code === "CANCELLED" ||
        err.cancelledByEpoch === true),
  );
}

export function yieldToMain() {
  if (globalThis.scheduler && typeof globalThis.scheduler.yield === "function") {
    return globalThis.scheduler.yield();
  }
  return new Promise((resolve) => setTimeout(resolve, 0));
}

// ── Lifecycle-Safe FIFO Stage Worker Client (with Streaming Progress Support) ──

export class StageWorkerClient {
  constructor({
    label,
    workerUrl,
    workerFactory = null,
    resultTypes = ["result"],
    streamTypes = ["pixelProgress"],
    supportsDispose = true,
  }) {
    this.label = label;
    this.workerUrl = workerUrl;
    this._workerFactory = workerFactory;
    this._resultTypes = new Set(resultTypes);
    this._streamTypes = new Set(streamTypes);
    this._supportsDispose = Boolean(supportsDispose);

    this.worker = null;
    this.ready = false;
    this.readyInfo = null;
    this.disposeSeq = 0;
    this.onProgress = null;
    this.onStream = null;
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
      if (typeof this.onProgress === "function") this.onProgress(msg.p || msg);
      return;
    }

    if (this._streamTypes.has(msg.type)) {
      if (typeof this.onStream === "function") this.onStream(msg);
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

    if (msg.type === "cancelled") {
      const err = makeCancelledError(`${this.label} run cancelled`);
      if (msg.id != null && this._pending.has(msg.id)) {
        const entry = this._pending.get(msg.id);
        this._pending.delete(msg.id);
        if (this._inFlight === entry) this._inFlight = null;
        entry.reject(err);
        this._drainQueue();
      }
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
    if (this._inFlight || this._queue.length === 0 || !this.worker) return;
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

  cancel() {
    if (this.worker) {
      try {
        this.worker.postMessage({ type: "cancel" });
      } catch {
        // Ignore.
      }
    }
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

export function registerSpriteForgeWebMcpTools(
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
      name: "inspect_sprite_forge_state",
      description:
        "Inspect active Sprite Forge mode, caption, canvas dimensions, seed, hardware palette quantization, pixel statistics, and worker timings.",
      inputSchema: { type: "object", properties: {} },
      execute: () => handlers.getSnapshot(),
    },
    {
      name: "set_sprite_palette_and_size",
      description:
        "Switch Sprite Forge hardware palette (native, gameboy, pico8, nes, cga, ink1bit), dithering mode (none, bayer2x2), or canvas size (16, 24, 32).",
      inputSchema: {
        type: "object",
        properties: {
          paletteId: { type: "string", enum: HARDWARE_PALETTES.map((p) => p.id) },
          ditherMode: { type: "string", enum: ["none", "bayer2x2"] },
          size: { type: "integer", enum: [...SUPPORTED_SIZES] },
        },
      },
      execute: (args) => handlers.applySettings(args || {}),
    },
    {
      name: "export_sprite_css_and_report",
      description:
        "Return the single-element CSS box-shadow pixel-art markup and OWASP-safe telemetry JSON for the active sprite.",
      inputSchema: { type: "object", properties: {} },
      execute: () => handlers.exportCssAndReport(),
    },
  ];

  for (const def of defs) {
    try {
      modelContext.registerTool(def, { signal: ac.signal });
      registered.push(def.name);
    } catch {
      // Ignore duplicate or unsupported experimental tool registration.
    }
  }

  return {
    registered,
    cleanup() {
      try {
        ac.abort();
      } catch {
        // Ignore abort errors.
      }
    },
  };
}

// ── Canvas & File Helpers ────────────────────────────────────────────────────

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

function canvasToBlob(canvas, type = "image/png") {
  return new Promise((resolve, reject) => {
    canvas.toBlob(
      (blob) => {
        if (blob) resolve(blob);
        else reject(new Error(`Canvas export returned null for ${type}`));
      },
      type,
    );
  });
}

function renderRgbaToCanvas(canvas, rgba, size) {
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);
  if (!rgba || rgba.length !== size * size * 4) return;
  const stepX = w / size;
  const stepY = h / size;
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const off = (y * size + x) * 4;
      if (rgba[off + 3] < 128) continue;
      ctx.fillStyle = `rgb(${rgba[off]} ${rgba[off + 1]} ${rgba[off + 2]})`;
      ctx.fillRect(
        Math.floor(x * stepX),
        Math.floor(y * stepY),
        Math.ceil(stepX),
        Math.ceil(stepY),
      );
    }
  }
}

// ── Main Studio Controller ───────────────────────────────────────────────────

export function initSpriteForge({
  createModelLoader,
  createModelPack,
  deleteOpfsEntries,
  initStudioBar,
  hydrateShowCode,
} = {}) {
  const dom = globalThis.document;
  const $ = (id) => dom.getElementById(id);

  const shell = initStudioBar?.() || { isStandalone: false, destroy: () => {} };
  hydrateShowCode?.();

  // DOM References
  const workspaceFrame = $("workspaceFrame");
  const workflowModeGroup = $("workflowModeGroup");
  const promptInput = $("promptInput");
  const promptSourceBadge = $("promptSourceBadge");
  const promptPresetRow = $("promptPresetRow");
  const forgeBtn = $("forgeBtn");
  const cancelBtn = $("cancelBtn");
  const sizeModeGroup = $("sizeModeGroup");
  const gridToggleBtn = $("gridToggleBtn");
  const mirrorToggleBtn = $("mirrorToggleBtn");
  const previewSheetBtn = $("previewSheetBtn");
  const stageMetaLeft = $("stageMetaLeft");
  const stageMetaRight = $("stageMetaRight");
  const canvasShell = $("canvasShell");
  const spriteCanvas = $("spriteCanvas");
  const canvasFallbackDesc = $("canvasFallbackDesc");
  const preview1x = $("preview1x");
  const preview2x = $("preview2x");
  const preview4x = $("preview4x");
  const cartridgeSlotGrid = $("cartridgeSlotGrid");
  const forgeVariantsBtn = $("forgeVariantsBtn");
  const studioStatus = $("studioStatus");
  const forgeProgress = $("forgeProgress");
  const creditLine = $("creditLine");
  const exportMeta = $("exportMeta");
  const sheetThumbTrigger = $("sheetThumbTrigger");
  const sheetThumbCanvas = $("sheetThumbCanvas");
  const pngScaleSelect = $("pngScaleSelect");
  const exportPngBtn = $("exportPngBtn");
  const exportSheetBtn = $("exportSheetBtn");
  const exportCssBtn = $("exportCssBtn");
  const exportFaviconBtn = $("exportFaviconBtn");

  // Inspector cards & controls
  const silhouetteCard = $("silhouetteCard");
  const silhouetteMeta = $("silhouetteMeta");
  const silhouettePresetGrid = $("silhouettePresetGrid");
  const maskPaintBtn = $("maskPaintBtn");
  const maskEraseBtn = $("maskEraseBtn");
  const invertMaskBtn = $("invertMaskBtn");
  const clearMaskBtn = $("clearMaskBtn");

  const photoCard = $("photoCard");
  const photoMeta = $("photoMeta");
  const photoPresetGrid = $("photoPresetGrid");
  const photoThumbCanvas = $("photoThumbCanvas");
  const photoFileInput = $("photoFileInput");
  const extractSilhouetteBtn = $("extractSilhouetteBtn");
  const saliencySlider = $("saliencySlider");
  const saliencyOut = $("saliencyOut");

  const samplerMeta = $("samplerMeta");
  const seedInput = $("seedInput");
  const rollSeedBtn = $("rollSeedBtn");
  const gColourInput = $("gColourInput");
  const gColourOut = $("gColourOut");
  const gShapeInput = $("gShapeInput");
  const gShapeOut = $("gShapeOut");
  const tempInput = $("tempInput");
  const tempOut = $("tempOut");
  const fastPassCheck = $("fastPassCheck");

  const paletteMeta = $("paletteMeta");
  const palettePresetGrid = $("palettePresetGrid");
  const ditherModeGroup = $("ditherModeGroup");
  const activeInkDot = $("activeInkDot");
  const activeInkText = $("activeInkText");
  const swatchGrid = $("swatchGrid");

  const historyMeta = $("historyMeta");
  const pixelToolGroup = $("pixelToolGroup");
  const undoBtn = $("undoBtn");
  const redoBtn = $("redoBtn");
  const flipHBtn = $("flipHBtn");
  const clearCanvasBtn = $("clearCanvasBtn");

  // Diagnostics cells
  const diagPixelSprite = $("diagPixelSprite");
  const diagU2net = $("diagU2net");
  const diagMinilm = $("diagMinilm");
  const diagSprite = $("diagSprite");
  const diagIntegrity = $("diagIntegrity");

  // Dialogs
  const sheetDialog = $("sheetDialog");
  const sheetDialogSub = $("sheetDialogSub");
  const sheetModalCanvas = $("sheetModalCanvas");
  const sheetDialogCloseBtn = $("sheetDialogCloseBtn");
  const sheetDialogDoneBtn = $("sheetDialogDoneBtn");
  const sheetDialogDownloadBtn = $("sheetDialogDownloadBtn");

  const cssExportDialog = $("cssExportDialog");
  const cssExportCode = $("cssExportCode");
  const copyCssBtn = $("copyCssBtn");
  const downloadCssBtn = $("downloadCssBtn");
  const cssDialogCloseBtn = $("cssDialogCloseBtn");
  const cssDialogDoneBtn = $("cssDialogDoneBtn");

  // Worker clients
  const spriteClient = new StageWorkerClient({
    label: "PixelSprite",
    workerUrl: WORKER_URLS.pixelsprite,
    resultTypes: ["result"],
    streamTypes: ["pixelProgress"],
    supportsDispose: true,
  });
  const u2netClient = new StageWorkerClient({
    label: "U-2-Netp",
    workerUrl: WORKER_URLS.u2netp,
    resultTypes: ["result"],
    streamTypes: [],
    supportsDispose: true,
  });
  const minilmClient = new StageWorkerClient({
    label: "MiniLM-L12",
    workerUrl: WORKER_URLS.minilm,
    resultTypes: ["result"],
    streamTypes: [],
    supportsDispose: true,
  });

  // Application state
  const state = {
    mode: "text", // "text" | "silhouette" | "photo"
    size: DEFAULT_PARAMS.size,
    seed: DEFAULT_PARAMS.seed,
    gShape: DEFAULT_PARAMS.gShape,
    gColour: DEFAULT_PARAMS.gColour,
    temperature: DEFAULT_PARAMS.temperature,
    fastSinglePass: DEFAULT_PARAMS.fastSinglePass,
    paletteId: DEFAULT_PARAMS.paletteId,
    ditherMode: DEFAULT_PARAMS.ditherMode,
    showGrid: true,
    mirrorX: false,
    tool: "pencil", // "pencil" | "eraser" | "bucket" | "eyedropper"
    maskBrushBit: 1, // 1 = paint silhouette, 0 = erase silhouette
    activeColor: [63, 53, 232, 255],
    cursorX: 8,
    cursorY: 8,
    busy: false,
    extracting: false,
    streamingRow: 0,
    runEpoch: 0,

    // Active pixel & silhouette buffers
    rawRgba: new Uint8ClampedArray(DEFAULT_PARAMS.size * DEFAULT_PARAMS.size * 4),
    displayRgba: new Uint8ClampedArray(DEFAULT_PARAMS.size * DEFAULT_PARAMS.size * 4),
    silhouetteMask: buildPresetSilhouetteMask("heart", DEFAULT_PARAMS.size),
    silhouettePresetId: "heart",
    undoStack: [],
    redoStack: [],

    // 4-slot Cartridge Reel
    slots: Array.from({ length: CARTRIDGE_SLOTS }, () => null),
    activeSlot: 0,

    // Presets & live MiniLM embedding cache
    presetList: [],
    presetVectors: new Map(),
    customVectors: new Map(),

    // Photo -> U-2-Netp state
    photoPresetId: PHOTO_PRESETS[0].id,
    photoCanvas: null,
    photoAttribution: PHOTO_PRESETS[0].attribution,
    photoSaliency320: null,
    photoLayout: null,
    saliencyThreshold: DEFAULT_PARAMS.saliencyThreshold,

    // Model readiness & telemetry
    ready: { pixelsprite: false, u2netp: false, minilm: false },
    diagnostics: {
      pixelSpriteMs: 0,
      u2netMs: 0,
      minilmMs: 0,
      nanCount: 0,
      maskViolations: 0,
      storageSource: "OPFS",
    },
  };

  let spriteLoader = null;
  let u2netLoader = null;
  let minilmLoader = null;
  let corePack = null;
  let rafPaint = 0;
  let isPointerPainting = false;

  // ── Status & Progress Helpers ──────────────────────────────────────────────

  function setStatus(text, tone = "") {
    studioStatus.textContent = text;
    studioStatus.className = tone ? `status ${tone}` : "status";
  }

  function setProgress(value, max = 100, visible = false) {
    forgeProgress.hidden = !visible;
    if (!visible) return;
    forgeProgress.max = max;
    if (value == null) forgeProgress.removeAttribute("value");
    else forgeProgress.value = value;
  }

  function updateCreditLine() {
    const base =
      "Model weights: ihor-umanets/pixelsprite-canvas-v2 (CC BY-NC 4.0 non-commercial · © 2026 Ihor Umanets) · Inference, presets, U-2-Netp & MiniLM: Apache-2.0.";
    if (state.mode === "photo" && state.photoAttribution) {
      creditLine.textContent = `Photo: ${state.photoAttribution} · ${base}`;
    } else {
      creditLine.textContent = base;
    }
  }

  // ── Quantization, Slot Management & Undo History ───────────────────────────

  function refreshQuantizedSprite() {
    state.displayRgba = quantizeRgbaToPalette(
      state.rawRgba,
      state.size,
      state.paletteId,
      state.ditherMode,
    );
    if (state.slots[state.activeSlot]) {
      state.slots[state.activeSlot] = {
        ...state.slots[state.activeSlot],
        rawRgba: new Uint8ClampedArray(state.rawRgba),
        size: state.size,
      };
    }
  }

  function pushUndoSnapshot() {
    state.undoStack.push({
      size: state.size,
      rawRgba: new Uint8ClampedArray(state.rawRgba),
      mask: new Uint8Array(state.silhouetteMask),
    });
    if (state.undoStack.length > 25) state.undoStack.shift();
    state.redoStack = [];
  }

  function saveCurrentToSlot(slotIdx, meta = {}) {
    state.slots[slotIdx] = {
      rawRgba: new Uint8ClampedArray(state.rawRgba),
      size: state.size,
      seed: meta.seed ?? state.seed,
      prompt: meta.prompt ?? promptInput.value.trim(),
      mode: meta.mode ?? state.mode,
    };
    state.activeSlot = slotIdx;
    renderCartridgeSlots();
    refreshSheetThumb();
  }

  function selectCartridgeSlot(idx) {
    const slot = state.slots[idx];
    if (!slot) return;
    state.activeSlot = idx;
    if (slot.size !== state.size) {
      state.size = slot.size;
      state.silhouetteMask = resizeMaskNearest(state.silhouetteMask, state.silhouetteMask.length === 256 ? 16 : Math.round(Math.sqrt(state.silhouetteMask.length)), slot.size);
      state.cursorX = clamp(state.cursorX, 0, state.size - 1);
      state.cursorY = clamp(state.cursorY, 0, state.size - 1);
    }
    state.rawRgba = new Uint8ClampedArray(slot.rawRgba);
    refreshQuantizedSprite();
    renderCartridgeSlots();
    renderSwatches();
    schedulePaint();
    syncControls();
  }

  // ── Canvas Rendering (Main Pixel Grid, 1x/2x/4x Previews & Sheet Thumb) ────

  function paintStageNow() {
    rafPaint = 0;
    const ctx = spriteCanvas.getContext("2d");
    const W = spriteCanvas.width;
    const H = spriteCanvas.height;
    const sz = state.size;
    const cell = W / sz;

    // 1. Crisp two-tone checkerboard backdrop
    const halfCell = Math.max(6, Math.floor(cell / 2));
    for (let y = 0; y < H; y += halfCell) {
      for (let x = 0; x < W; x += halfCell) {
        const even = (((x / halfCell) | 0) + ((y / halfCell) | 0)) % 2 === 0;
        ctx.fillStyle = even ? "rgb(245 243 238)" : "rgb(232 228 220)";
        ctx.fillRect(x, y, Math.min(halfCell, W - x), Math.min(halfCell, H - y));
      }
    }

    // 2. If in silhouette or photo mode, render silhouette guide under pixels
    const showSilOverlay = state.mode === "silhouette" || state.mode === "photo";
    if (showSilOverlay && state.silhouetteMask.length === sz * sz) {
      for (let y = 0; y < sz; y++) {
        for (let x = 0; x < sz; x++) {
          if (!state.silhouetteMask[y * sz + x]) continue;
          ctx.fillStyle = "rgb(63 53 232 / 0.22)";
          ctx.fillRect(
            Math.floor(x * cell),
            Math.floor(y * cell),
            Math.ceil(cell),
            Math.ceil(cell),
          );
        }
      }
    }

    // 3. Draw quantized pixel art sprite crisp nearest-neighbor
    const rgba = state.displayRgba;
    for (let y = 0; y < sz; y++) {
      for (let x = 0; x < sz; x++) {
        const off = (y * sz + x) * 4;
        if (rgba[off + 3] < 128) continue;
        ctx.fillStyle = `rgb(${rgba[off]} ${rgba[off + 1]} ${rgba[off + 2]})`;
        ctx.fillRect(
          Math.floor(x * cell),
          Math.floor(y * cell),
          Math.ceil(cell),
          Math.ceil(cell),
        );
      }
    }

    // 4. Silhouette outline border in silhouette/photo mode so mask boundary stays crystal clear
    if (showSilOverlay && state.silhouetteMask.length === sz * sz) {
      ctx.strokeStyle = "rgb(63 53 232 / 0.75)";
      ctx.lineWidth = 1.5;
      for (let y = 0; y < sz; y++) {
        for (let x = 0; x < sz; x++) {
          if (!state.silhouetteMask[y * sz + x]) continue;
          const x0 = Math.floor(x * cell);
          const y0 = Math.floor(y * cell);
          const x1 = Math.floor((x + 1) * cell);
          const y1 = Math.floor((y + 1) * cell);
          if (y === 0 || !state.silhouetteMask[(y - 1) * sz + x]) {
            ctx.beginPath(); ctx.moveTo(x0, y0 + 0.5); ctx.lineTo(x1, y0 + 0.5); ctx.stroke();
          }
          if (y === sz - 1 || !state.silhouetteMask[(y + 1) * sz + x]) {
            ctx.beginPath(); ctx.moveTo(x0, y1 - 0.5); ctx.lineTo(x1, y1 - 0.5); ctx.stroke();
          }
          if (x === 0 || !state.silhouetteMask[y * sz + (x - 1)]) {
            ctx.beginPath(); ctx.moveTo(x0 + 0.5, y0); ctx.lineTo(x0 + 0.5, y1); ctx.stroke();
          }
          if (x === sz - 1 || !state.silhouetteMask[y * sz + (x + 1)]) {
            ctx.beginPath(); ctx.moveTo(x1 - 0.5, y0); ctx.lineTo(x1 - 0.5, y1); ctx.stroke();
          }
        }
      }
    }

    // 5. Crisp 1px pixel grid overlay + center Mirror-X axis line
    if (state.showGrid) {
      ctx.strokeStyle = "rgb(25 24 22 / 0.14)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      for (let i = 1; i < sz; i++) {
        const pos = Math.round(i * cell) + 0.5;
        ctx.moveTo(pos, 0);
        ctx.lineTo(pos, H);
        ctx.moveTo(0, pos);
        ctx.lineTo(W, pos);
      }
      ctx.stroke();
    }

    if (state.mirrorX) {
      ctx.strokeStyle = "rgb(63 53 232 / 0.72)";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(W / 2, 0);
      ctx.lineTo(W / 2, H);
      ctx.stroke();
    }

    // 6. Live streaming scanline highlight while autoregressive transformer draws row-by-row
    if (state.busy && state.streamingRow > 0 && state.streamingRow < sz) {
      const sy = Math.floor(state.streamingRow * cell);
      ctx.fillStyle = "rgb(63 53 232 / 0.16)";
      ctx.fillRect(0, sy, W, Math.ceil(cell));
      ctx.strokeStyle = "rgb(63 53 232)";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(0, sy + 1);
      ctx.lineTo(W, sy + 1);
      ctx.stroke();
    }

    // 7. Keyboard / active pixel cursor ring
    const cx = Math.floor(state.cursorX * cell);
    const cy = Math.floor(state.cursorY * cell);
    const cw = Math.ceil(cell);
    ctx.strokeStyle = "rgb(255 255 255 / 0.9)";
    ctx.lineWidth = 3;
    ctx.strokeRect(cx + 1.5, cy + 1.5, cw - 3, cw - 3);
    ctx.strokeStyle = "rgb(63 53 232)";
    ctx.lineWidth = 1.5;
    ctx.strokeRect(cx + 1.5, cy + 1.5, cw - 3, cw - 3);

    // 8. Sync 1x / 2x / 4x actual-size hardware preview canvases
    preview1x.width = sz;
    preview1x.height = sz;
    preview2x.width = sz * 2;
    preview2x.height = sz * 2;
    preview4x.width = Math.min(64, sz * 4);
    preview4x.height = Math.min(64, sz * 4);
    renderRgbaToCanvas(preview1x, rgba, sz);
    renderRgbaToCanvas(preview2x, rgba, sz);
    renderRgbaToCanvas(preview4x, rgba, sz);

    // 9. Update stage metadata & accessible canvas fallback
    const stats = countSpriteStats(rgba, sz);
    const pal = getHardwarePalette(state.paletteId);
    stageMetaLeft.textContent = `${sz}×${sz} · ${pal.label} · Cursor (${state.cursorX}, ${state.cursorY})`;
    stageMetaRight.textContent = state.busy && state.streamingRow > 0
      ? `Streaming row ${state.streamingRow}/${sz}…`
      : state.mode === "silhouette"
        ? `Mask: ${state.maskBrushBit ? "Paint" : "Erase"} · ${stats.filledPixels} px`
        : `Tool: ${state.tool[0].toUpperCase() + state.tool.slice(1)} · ${stats.filledPixels} px`;
    canvasFallbackDesc.textContent =
      `${sz} by ${sz} pixel sprite canvas (${pal.label} palette, ${stats.filledPixels} filled pixels, ${stats.uniqueColors} colors, cursor at column ${state.cursorX} row ${state.cursorY}).`;
    exportMeta.textContent = `${stats.filledPixels} filled px · ${stats.uniqueColors} colors`;
    diagSprite.textContent = `${sz}×${sz} · ${stats.filledPixels} px (${stats.uniqueColors} col)`;
  }

  function schedulePaint() {
    if (!rafPaint) rafPaint = globalThis.requestAnimationFrame(paintStageNow);
  }

  function getExportSlotEntries() {
    const filledSlots = state.slots
      .filter((s) => s && s.rawRgba && countSpriteStats(s.rawRgba, s.size).filledPixels > 0)
      .map((s) => ({
        size: s.size,
        seed: s.seed,
        rgba: quantizeRgbaToPalette(s.rawRgba, s.size, state.paletteId, state.ditherMode),
      }));
    if (filledSlots.length > 0) return filledSlots;
    const curStats = countSpriteStats(state.displayRgba, state.size);
    if (curStats.filledPixels > 0) {
      return [{ size: state.size, seed: state.seed, rgba: state.displayRgba }];
    }
    return [];
  }

  function refreshSheetThumb() {
    const entries = getExportSlotEntries();
    const ctx = sheetThumbCanvas.getContext("2d");
    if (entries.length === 0) {
      ctx.fillStyle = "rgb(242 239 232)";
      ctx.fillRect(0, 0, sheetThumbCanvas.width, sheetThumbCanvas.height);
      ctx.fillStyle = "rgb(87 83 78)";
      ctx.font = "10px monospace";
      ctx.fillText("FORGE SPRITE", 18, 46);
      return;
    }
    const off = dom.createElement("canvas");
    const layout = computeSpriteSheetLayout(entries.length, entries[0].size);
    off.width = layout.sheetW;
    off.height = layout.sheetH;
    renderSpriteSheet(off.getContext("2d"), entries, {
      paletteLabel: getHardwarePalette(state.paletteId).label,
      swatches: extractUniqueColors(state.displayRgba, 16),
    });
    ctx.clearRect(0, 0, sheetThumbCanvas.width, sheetThumbCanvas.height);
    ctx.drawImage(off, 0, 0, sheetThumbCanvas.width, sheetThumbCanvas.height);
  }

  function renderModalSheetPreview() {
    const entries = getExportSlotEntries();
    const fallbackEntries = entries.length > 0
      ? entries
      : [{ size: state.size, seed: state.seed, rgba: state.displayRgba }];
    const layout = computeSpriteSheetLayout(fallbackEntries.length, fallbackEntries[0].size);
    sheetModalCanvas.width = layout.sheetW;
    sheetModalCanvas.height = layout.sheetH;
    renderSpriteSheet(sheetModalCanvas.getContext("2d"), fallbackEntries, {
      paletteLabel: getHardwarePalette(state.paletteId).label,
      swatches: extractUniqueColors(state.displayRgba, 16),
    });
    sheetDialogSub.textContent =
      `${layout.sheetW}×${layout.sheetH} px lossless PNG · ${fallbackEntries.length} slot(s) across ${layout.scales.join("× / ")}× scales.`;
  }

  // ── UI Builders (100% Safe DOM Construction) ────────────────────────────────

  function renderPromptPresets() {
    const cur = promptInput.value.trim().toLowerCase();
    const frag = dom.createDocumentFragment();
    for (const text of state.presetList) {
      const btn = dom.createElement("button");
      btn.type = "button";
      btn.className = "sf-preset-chip";
      btn.textContent = text;
      btn.setAttribute("aria-pressed", text.toLowerCase() === cur ? "true" : "false");
      btn.addEventListener("click", () => {
        promptInput.value = text;
        syncPromptSourceBadge();
        renderPromptPresets();
      });
      frag.append(btn);
    }
    promptPresetRow.replaceChildren(frag);
  }

  function syncPromptSourceBadge() {
    const raw = promptInput.value.trim();
    const lower = raw.toLowerCase();
    if (!raw) {
      promptSourceBadge.textContent = "Unconditional";
      promptSourceBadge.dataset.tone = "";
      diagMinilm.textContent = "Null cond";
      return;
    }
    if (state.presetVectors.has(lower)) {
      promptSourceBadge.textContent = "Preset 384-d";
      promptSourceBadge.dataset.tone = "accent";
      diagMinilm.textContent = "Preset 384-d";
      return;
    }
    if (state.customVectors.has(lower)) {
      promptSourceBadge.textContent = "MiniLM Cached";
      promptSourceBadge.dataset.tone = "accent";
      diagMinilm.textContent = state.diagnostics.minilmMs ? `${state.diagnostics.minilmMs} ms` : "Cached 384-d";
      return;
    }
    promptSourceBadge.textContent = state.ready.minilm ? "MiniLM Live" : "Custom (+118 MB)";
    promptSourceBadge.dataset.tone = state.ready.minilm ? "accent" : "warn";
    diagMinilm.textContent = state.ready.minilm ? "Ready (q8)" : "On demand (+118 MB)";
  }

  function renderSilhouettePresets() {
    const frag = dom.createDocumentFragment();
    for (const p of SILHOUETTE_PRESETS) {
      const btn = dom.createElement("button");
      btn.type = "button";
      btn.className = "sf-sil-btn";
      btn.textContent = p.label;
      btn.setAttribute("aria-pressed", state.silhouettePresetId === p.id ? "true" : "false");
      btn.addEventListener("click", () => {
        pushUndoSnapshot();
        state.silhouettePresetId = p.id;
        state.silhouetteMask = buildPresetSilhouetteMask(p.id, state.size);
        state.rawRgba = new Uint8ClampedArray(state.size * state.size * 4);
        refreshQuantizedSprite();
        promptInput.value = p.suggestedPrompt;
        syncPromptSourceBadge();
        renderPromptPresets();
        renderSilhouettePresets();
        schedulePaint();
        syncControls();
        const cnt = state.silhouetteMask.reduce((a, b) => a + b, 0);
        setStatus(`Loaded ${p.label} silhouette (${cnt} masked pixels). Edit mask bits or click Colorize Silhouette.`);
      });
      frag.append(btn);
    }
    silhouettePresetGrid.replaceChildren(frag);
  }

  function renderPhotoPresets() {
    const frag = dom.createDocumentFragment();
    for (const p of PHOTO_PRESETS) {
      const btn = dom.createElement("button");
      btn.type = "button";
      btn.className = "sf-photo-btn";
      btn.textContent = p.label;
      btn.setAttribute("aria-pressed", state.photoPresetId === p.id ? "true" : "false");
      btn.addEventListener("click", () => {
        void loadPhotoPreset(p);
      });
      frag.append(btn);
    }
    photoPresetGrid.replaceChildren(frag);
  }

  function renderPaletteButtons() {
    const frag = dom.createDocumentFragment();
    for (const p of HARDWARE_PALETTES) {
      const btn = dom.createElement("button");
      btn.type = "button";
      btn.className = "sf-pal-btn";
      btn.setAttribute("aria-pressed", state.paletteId === p.id ? "true" : "false");

      const top = dom.createElement("div");
      top.className = "sf-pal-top";
      const strong = dom.createElement("strong");
      strong.textContent = p.shortLabel;
      const cnt = dom.createElement("span");
      cnt.textContent = p.countLabel;
      top.append(strong, cnt);

      const strip = dom.createElement("div");
      strip.className = "sf-pal-strip";
      strip.setAttribute("aria-hidden", "true");
      const previewCols = p.colors
        ? p.colors.slice(0, Math.min(8, p.colors.length))
        : [
            [41, 173, 255],
            [63, 53, 232],
            [255, 0, 77],
            [255, 163, 0],
            [0, 228, 54],
            [255, 241, 232],
          ];
      for (const rgb of previewCols) {
        const bar = dom.createElement("span");
        bar.className = "sf-pal-bar";
        bar.style.backgroundColor = rgbCss(rgb);
        strip.append(bar);
      }

      btn.append(top, strip);
      btn.addEventListener("click", () => {
        state.paletteId = p.id;
        paletteMeta.textContent = p.label;
        refreshQuantizedSprite();
        renderPaletteButtons();
        renderSwatches();
        renderCartridgeSlots();
        refreshSheetThumb();
        schedulePaint();
        syncControls();
      });
      frag.append(btn);
    }
    palettePresetGrid.replaceChildren(frag);
  }

  function renderSwatches() {
    const pal = getHardwarePalette(state.paletteId);
    let list;
    if (pal.colors && pal.colors.length <= 20) {
      list = pal.colors.map((rgb) => ({ rgb }));
    } else {
      const fromSprite = extractUniqueColors(state.displayRgba, 16);
      list = fromSprite.length > 0
        ? fromSprite
        : [
            { rgb: [63, 53, 232] },
            { rgb: [41, 173, 255] },
            { rgb: [0, 228, 54] },
            { rgb: [255, 236, 39] },
            { rgb: [255, 163, 0] },
            { rgb: [255, 0, 77] },
            { rgb: [25, 24, 22] },
            { rgb: [249, 248, 244] },
          ];
    }

    const activeStr = rgbCss(state.activeColor);
    activeInkDot.style.backgroundColor = activeStr;
    activeInkText.textContent = activeStr;

    const frag = dom.createDocumentFragment();
    for (const item of list) {
      const cssColor = rgbCss(item.rgb);
      const btn = dom.createElement("button");
      btn.type = "button";
      btn.className = "sf-swatch-btn";
      btn.setAttribute("aria-label", `Select ink color ${cssColor}`);
      btn.setAttribute("aria-pressed", cssColor === activeStr ? "true" : "false");

      const core = dom.createElement("span");
      core.className = "sf-swatch-core";
      core.style.backgroundColor = cssColor;
      core.setAttribute("aria-hidden", "true");
      btn.append(core);

      btn.addEventListener("click", () => {
        state.activeColor = [item.rgb[0], item.rgb[1], item.rgb[2], 255];
        if (state.tool === "eraser" || state.tool === "eyedropper") state.tool = "pencil";
        renderSwatches();
        syncControls();
      });
      frag.append(btn);
    }
    swatchGrid.replaceChildren(frag);
  }

  function renderCartridgeSlots() {
    const frag = dom.createDocumentFragment();
    for (let i = 0; i < CARTRIDGE_SLOTS; i++) {
      const slot = state.slots[i];
      const btn = dom.createElement("button");
      btn.type = "button";
      btn.className = "sf-slot-btn";
      btn.setAttribute("aria-pressed", state.activeSlot === i ? "true" : "false");
      btn.setAttribute(
        "aria-label",
        slot ? `Cartridge Slot ${i + 1}, seed ${slot.seed}, ${slot.size} by ${slot.size}` : `Empty Cartridge Slot ${i + 1}`,
      );

      const thumb = dom.createElement("canvas");
      thumb.className = "sf-slot-thumb";
      thumb.width = 48;
      thumb.height = 48;
      thumb.setAttribute("aria-hidden", "true");
      if (slot) {
        const q = quantizeRgbaToPalette(slot.rawRgba, slot.size, state.paletteId, state.ditherMode);
        renderRgbaToCanvas(thumb, q, slot.size);
      }

      const cap = dom.createElement("span");
      cap.className = "sf-slot-label";
      cap.textContent = slot ? `Slot ${i + 1} · #${slot.seed}` : `Slot ${i + 1} · Empty`;

      btn.append(thumb, cap);
      btn.addEventListener("click", () => selectCartridgeSlot(i));
      frag.append(btn);
    }
    cartridgeSlotGrid.replaceChildren(frag);
  }

  function syncControls() {
    const stats = countSpriteStats(state.displayRgba, state.size);
    const hasPixels = stats.filledPixels > 0;
    const silPixels = state.silhouetteMask.reduce((a, b) => a + b, 0);

    // Mode buttons & conditional cards
    for (const btn of workflowModeGroup.querySelectorAll("[data-mode]")) {
      btn.setAttribute("aria-pressed", btn.dataset.mode === state.mode ? "true" : "false");
    }
    silhouetteCard.hidden = state.mode !== "silhouette";
    photoCard.hidden = state.mode !== "photo";
    silhouetteMeta.textContent = `${silPixels} masked px · outline locked`;

    // Size & Dither segmented buttons
    for (const btn of sizeModeGroup.querySelectorAll("[data-size]")) {
      btn.setAttribute("aria-pressed", Number(btn.dataset.size) === state.size ? "true" : "false");
      btn.disabled = state.busy;
    }
    for (const btn of ditherModeGroup.querySelectorAll("[data-dither]")) {
      btn.setAttribute("aria-pressed", btn.dataset.dither === state.ditherMode ? "true" : "false");
    }
    for (const btn of pixelToolGroup.querySelectorAll("[data-tool]")) {
      btn.setAttribute("aria-pressed", btn.dataset.tool === state.tool ? "true" : "false");
    }

    gridToggleBtn.setAttribute("aria-pressed", state.showGrid ? "true" : "false");
    mirrorToggleBtn.setAttribute("aria-pressed", state.mirrorX ? "true" : "false");
    maskPaintBtn.setAttribute("aria-pressed", state.maskBrushBit === 1 ? "true" : "false");
    maskEraseBtn.setAttribute("aria-pressed", state.maskBrushBit === 0 ? "true" : "false");

    // Primary CTA label adapts honestly to model readiness & mode
    const needsCustomMiniLm =
      promptInput.value.trim().length > 0 &&
      !state.presetVectors.has(promptInput.value.trim().toLowerCase()) &&
      !state.customVectors.has(promptInput.value.trim().toLowerCase()) &&
      !state.ready.minilm;

    if (state.busy) {
      forgeBtn.textContent = "Forging Sprite…";
      forgeBtn.disabled = true;
      cancelBtn.hidden = false;
    } else {
      forgeBtn.disabled = false;
      cancelBtn.hidden = true;
      if (state.mode === "silhouette") {
        forgeBtn.textContent = state.ready.pixelsprite
          ? "Colorize Silhouette"
          : `Download & Colorize (~${PIXELSPRITE_SIZE_MB.toFixed(1)} MB)`;
      } else if (state.mode === "photo") {
        const mb = state.ready.pixelsprite && state.ready.u2netp
          ? 0
          : (!state.ready.pixelsprite ? PIXELSPRITE_SIZE_MB : 0) + (!state.ready.u2netp ? U2NETP_SIZE_MB : 0);
        forgeBtn.textContent = mb > 0
          ? `Download & Pixelize Photo (~${mb.toFixed(1)} MB)`
          : "Extract & Colorize Photo";
      } else if (needsCustomMiniLm && !state.ready.pixelsprite) {
        forgeBtn.textContent = `Download & Forge (~${(PIXELSPRITE_SIZE_MB + MINILM_SIZE_MB).toFixed(0)} MB)`;
      } else if (!state.ready.pixelsprite) {
        forgeBtn.textContent = `Download & Forge Sprite (~${PIXELSPRITE_SIZE_MB.toFixed(1)} MB)`;
      } else if (needsCustomMiniLm) {
        forgeBtn.textContent = `Download MiniLM (+${MINILM_SIZE_MB.toFixed(0)} MB) & Forge`;
      } else {
        forgeBtn.textContent = "Forge Sprite";
      }
    }

    forgeVariantsBtn.disabled = state.busy;
    extractSilhouetteBtn.disabled = state.busy || state.extracting || !state.photoCanvas;
    extractSilhouetteBtn.textContent = state.extracting
      ? "Extracting…"
      : state.ready.u2netp
        ? "Extract Silhouette"
        : `Extract (${U2NETP_SIZE_MB.toFixed(1)} MB)`;

    undoBtn.disabled = state.undoStack.length === 0 || state.busy;
    redoBtn.disabled = state.redoStack.length === 0 || state.busy;
    historyMeta.textContent = `Undo ${state.undoStack.length} · Redo ${state.redoStack.length}`;

    exportPngBtn.disabled = !hasPixels;
    exportSheetBtn.disabled = !hasPixels;
    exportCssBtn.disabled = !hasPixels;
    exportFaviconBtn.disabled = !hasPixels;

    const batchLabel = state.fastSinglePass || !promptInput.value.trim() ? "Single-Pass · B=1" : "Split CFG · B=2";
    samplerMeta.textContent = batchLabel;

    diagPixelSprite.textContent = state.diagnostics.pixelSpriteMs > 0
      ? `${state.diagnostics.pixelSpriteMs} ms (${state.size}×${state.size})`
      : state.ready.pixelsprite
        ? "Ready (WASM)"
        : "Not run";
    diagU2net.textContent = state.diagnostics.u2netMs > 0
      ? `${state.diagnostics.u2netMs} ms`
      : state.ready.u2netp
        ? "Ready (WASM)"
        : "Standby";
    diagIntegrity.textContent = `${state.diagnostics.nanCount} NaN · ${state.diagnostics.storageSource}`;
    updateCreditLine();
  }

  // ── Loader Readiness & Model Execution Pipelines ───────────────────────────

  function waitUntilNotChecking(controller, timeoutMs = 4500) {
    const snap = controller?.getSnapshot?.();
    if (!snap || snap.state !== "checking") return Promise.resolve(snap);
    return new Promise((resolve) => {
      let done = false;
      let unsub = () => {};
      const finish = (s) => {
        if (done) return;
        done = true;
        clearTimeout(timer);
        unsub();
        resolve(s);
      };
      const timer = setTimeout(() => finish(controller?.getSnapshot?.()), timeoutMs);
      unsub = controller.subscribe?.((next) => {
        if (next && next.state !== "checking") finish(next);
      }) || (() => {});
    });
  }

  async function ensureLoaderReady(loader, readyKey, label) {
    if (state.ready[readyKey]) return true;
    if (!loader) return false;
    setStatus(`Downloading & initialising ${label}…`);
    setProgress(null, 100, true);
    await waitUntilNotChecking(loader);
    if (state.ready[readyKey]) return true;
    await loader.triggerPrimaryAction();
    return Boolean(state.ready[readyKey]);
  }

  async function resolveCaptionVector(captionText) {
    const trimmed = String(captionText || "").trim();
    if (!trimmed) return null;
    const key = trimmed.toLowerCase();
    if (state.presetVectors.has(key)) {
      return state.presetVectors.get(key);
    }
    if (state.customVectors.has(key)) {
      return state.customVectors.get(key);
    }
    const ok = await ensureLoaderReady(
      minilmLoader,
      "minilm",
      `optional Stage 3 MiniLM-L12-v2 (${MINILM_SIZE_MB.toFixed(1)} MB q8)`,
    );
    if (!ok) {
      throw new Error("MiniLM-L12-v2 text encoder could not be initialized for custom caption.");
    }
    setStatus(`Encoding custom caption "${trimmed}" with MiniLM-L12-v2…`);
    const res = await minilmClient.request({ type: "embedBatch", texts: [trimmed] });
    const vecArr = res.vectors?.[0];
    if (!vecArr || vecArr.length !== 384) {
      throw new Error(`Unexpected MiniLM embedding dimension (${vecArr?.length ?? 0}).`);
    }
    const vec = Float32Array.from(vecArr);
    state.customVectors.set(key, vec);
    state.diagnostics.minilmMs = res.ms || 0;
    state.diagnostics.nanCount += res.nanCount || 0;
    syncPromptSourceBadge();
    return vec;
  }

  async function runPhotoSilhouetteExtraction() {
    if (!state.photoCanvas || state.extracting) return false;
    state.extracting = true;
    syncControls();
    try {
      const ok = await ensureLoaderReady(
        u2netLoader,
        "u2netp",
        `Stage 2 U-2-Netp (${U2NETP_SIZE_MB.toFixed(2)} MB fp32)`,
      );
      if (!ok) return false;
      setProgress(35, 100, true);
      setStatus("Running Stage 2 U-2-Netp foreground saliency extraction…");
      await yieldToMain();

      const layout = computeU2NetLayout(state.photoCanvas.width, state.photoCanvas.height, U2NETP_INPUT_SIZE);
      const letter = dom.createElement("canvas");
      letter.width = layout.targetSize;
      letter.height = layout.targetSize;
      const lctx = letter.getContext("2d");
      lctx.fillStyle = "rgb(0 0 0)";
      lctx.fillRect(0, 0, layout.targetSize, layout.targetSize);
      lctx.drawImage(state.photoCanvas, 0, 0, layout.drawW, layout.drawH);

      const rgbaCopy = new Uint8ClampedArray(
        lctx.getImageData(0, 0, layout.targetSize, layout.targetSize).data,
      );
      const seg = await u2netClient.request(
        {
          type: "segment",
          rgba: rgbaCopy,
          width: layout.targetSize,
          height: layout.targetSize,
          includeStages: false,
        },
        [rgbaCopy.buffer],
      );
      state.photoSaliency320 = seg.mask instanceof Float32Array ? seg.mask : new Float32Array(seg.mask);
      state.photoLayout = layout;
      state.diagnostics.u2netMs = seg.inferMs || 0;
      state.diagnostics.nanCount += seg.nanCount || 0;

      applyPhotoSaliencyThreshold();
      const cnt = state.silhouetteMask.reduce((a, b) => a + b, 0);
      setStatus(
        `Extracted ${state.size}×${state.size} silhouette (${cnt} masked pixels) via U-2-Netp in ${state.diagnostics.u2netMs} ms. Adjust Mask Cut or click Colorize.`,
        "ok",
      );
      return true;
    } catch (err) {
      if (!isDisposedError(err)) {
        setStatus(`U-2-Netp extraction failed: ${String(err?.message || err)}`, "err");
      }
      return false;
    } finally {
      state.extracting = false;
      setProgress(0, 100, false);
      syncControls();
    }
  }

  function applyPhotoSaliencyThreshold() {
    if (!state.photoSaliency320 || !state.photoLayout) return;
    const res = extractSilhouetteFromSaliency(
      state.photoSaliency320,
      {
        drawW: state.photoLayout.drawW,
        drawH: state.photoLayout.drawH,
        maskSide: state.photoLayout.targetSize,
      },
      state.size,
      state.saliencyThreshold,
    );
    state.silhouetteMask = res.mask;
    photoMeta.textContent = `${res.filledPixels} px (${res.coveragePct}%)`;
    schedulePaint();
    syncControls();
  }

  async function runForge({ variants = 1 } = {}) {
    if (state.busy) return;
    state.busy = true;
    state.streamingRow = 0;
    const myEpoch = ++state.runEpoch;
    syncControls();

    try {
      // In Photo mode, ensure a silhouette has been extracted first
      if (state.mode === "photo" && !state.photoSaliency320) {
        const extOk = await runPhotoSilhouetteExtraction();
        if (!extOk || myEpoch !== state.runEpoch) return;
      }

      const useMask = state.mode === "silhouette" || state.mode === "photo";
      if (useMask && state.silhouetteMask.reduce((a, b) => a + b, 0) === 0) {
        setStatus(
          "Silhouette mask is empty — pick a starter silhouette, paint mask pixels, or extract a photo silhouette first.",
          "err",
        );
        return;
      }

      const psOk = await ensureLoaderReady(
        spriteLoader,
        "pixelsprite",
        `Stage 1 PixelSprite Canvas v2 (${PIXELSPRITE_SIZE_MB.toFixed(1)} MB)`,
      );
      if (!psOk || myEpoch !== state.runEpoch) return;

      const caption = promptInput.value.trim();
      const textVec = await resolveCaptionVector(caption);
      if (myEpoch !== state.runEpoch) return;

      pushUndoSnapshot();
      setProgress(0, state.size * variants, true);
      setStatus(
        variants > 1
          ? `Forging ${variants} ${state.size}×${state.size} variants on CPU WASM…`
          : useMask
            ? `Auto-colorizing ${state.size}×${state.size} silhouette on CPU WASM…`
            : `Forging ${state.size}×${state.size} sprite for "${caption || "unconditional"}"…`,
      );
      await yieldToMain();

      const maskCopy = useMask ? new Uint8Array(state.silhouetteMask) : null;
      const vecCopy = textVec ? new Float32Array(textVec) : null;
      const transfer = [];
      if (maskCopy) transfer.push(maskCopy.buffer);
      if (vecCopy) transfer.push(vecCopy.buffer);

      spriteClient.onStream = (ev) => {
        if (myEpoch !== state.runEpoch || ev.type !== "pixelProgress") return;
        state.streamingRow = ev.row;
        state.rawRgba = new Uint8ClampedArray(ev.rgba);
        refreshQuantizedSprite();
        setProgress(ev.slotIndex * state.size + ev.row, state.size * variants, true);
        schedulePaint();
      };

      const res = await spriteClient.request(
        {
          type: "generate",
          variants,
          size: state.size,
          seed: state.seed,
          textVector: vecCopy,
          mask: maskCopy,
          gShape: state.gShape,
          gColour: state.gColour,
          temperature: state.temperature,
          topP: DEFAULT_PARAMS.topP,
          fastSinglePass: state.fastSinglePass,
        },
        transfer,
      );
      if (myEpoch !== state.runEpoch) return;

      state.diagnostics.pixelSpriteMs = res.ms || 0;
      state.diagnostics.nanCount += res.nanCount || 0;
      state.diagnostics.maskViolations = res.maskViolations || 0;
      if (res.storageSource) state.diagnostics.storageSource = res.storageSource;

      if (variants > 1 && Array.isArray(res.sprites) && res.sprites.length > 0) {
        for (let i = 0; i < Math.min(CARTRIDGE_SLOTS, res.sprites.length); i++) {
          const sp = res.sprites[i];
          state.slots[i] = {
            rawRgba: new Uint8ClampedArray(sp.rgba),
            size: sp.size,
            seed: sp.seed,
            prompt: caption,
            mode: state.mode,
          };
        }
        state.activeSlot = 0;
        state.rawRgba = new Uint8ClampedArray(res.sprites[0].rgba);
        refreshQuantizedSprite();
        renderCartridgeSlots();
      } else if (res.sprites?.[0]) {
        const sp = res.sprites[0];
        state.rawRgba = new Uint8ClampedArray(sp.rgba);
        refreshQuantizedSprite();
        saveCurrentToSlot(state.activeSlot, { seed: sp.seed, prompt: caption, mode: state.mode });
      }

      renderSwatches();
      refreshSheetThumb();
      schedulePaint();

      const stats = countSpriteStats(state.displayRgba, state.size);
      const outlineNote = useMask ? ` · ${res.maskViolations} outline violations` : "";
      setStatus(
        `Forged ${variants > 1 ? `${variants} variants` : `${state.size}×${state.size} sprite`} in ${res.ms} ms (${stats.filledPixels} px, ${stats.uniqueColors} colors, ${res.nanCount} NaN${outlineNote}).`,
        "ok",
      );
    } catch (err) {
      if (err?.isCancelled || err?.code === "CANCELLED") {
        setStatus("Sprite generation stopped cleanly.");
      } else if (!isDisposedError(err)) {
        setStatus(`Sprite generation failed: ${String(err?.message || err)}`, "err");
      }
    } finally {
      spriteClient.onStream = null;
      state.busy = false;
      state.streamingRow = 0;
      setProgress(0, 100, false);
      schedulePaint();
      syncControls();
    }
  }

  // ── Photo Loading (Rights-Cleared Presets, Upload, Drag-Drop, Paste, PWA Launch) ──

  async function loadPhotoPreset(preset) {
    state.photoPresetId = preset.id;
    renderPhotoPresets();
    try {
      let img;
      try {
        img = await loadImageElement(preset.src);
      } catch {
        img = await loadImageElement(preset.fallbackSrc);
      }
      setPhotoSource(img, preset.attribution, preset.label);
    } catch (err) {
      setStatus(`Could not load sample photo: ${String(err?.message || err)}`, "err");
    }
  }

  function setPhotoSource(img, attribution, label) {
    const off = dom.createElement("canvas");
    off.width = img.naturalWidth || img.width;
    off.height = img.naturalHeight || img.height;
    off.getContext("2d").drawImage(img, 0, 0);
    state.photoCanvas = off;
    state.photoAttribution = attribution;
    state.photoSaliency320 = null;
    state.photoLayout = null;

    // Render crisp square cover preview on photoThumbCanvas
    const tctx = photoThumbCanvas.getContext("2d");
    const side = Math.min(off.width, off.height);
    const sx = (off.width - side) / 2;
    const sy = (off.height - side) / 2;
    tctx.clearRect(0, 0, photoThumbCanvas.width, photoThumbCanvas.height);
    tctx.drawImage(off, sx, sy, side, side, 0, 0, photoThumbCanvas.width, photoThumbCanvas.height);
    photoMeta.textContent = `${off.width}×${off.height} ready`;
    updateCreditLine();
    syncControls();
    if (state.mode === "photo") {
      setStatus(`Loaded ${label} (${off.width}×${off.height}). Click Extract Silhouette or Download & Pixelize Photo.`);
    }
  }

  async function loadUploadedPhoto(file) {
    if (!file) return;
    if (file.size > MAX_UPLOAD_BYTES) {
      setStatus("Image exceeds the 20 MB browser safety limit. Choose a smaller photo.", "err");
      return;
    }
    const isImg =
      (file.type && file.type.startsWith("image/")) ||
      /\.(png|jpe?g|webp|avif|bmp)$/i.test(file.name || "");
    if (!isImg) {
      setStatus("Please choose a valid local image (PNG, JPEG, WebP, or AVIF).", "err");
      return;
    }
    const url = URL.createObjectURL(file);
    try {
      const img = await loadImageElement(url);
      state.mode = "photo";
      state.photoPresetId = "";
      renderPhotoPresets();
      setPhotoSource(img, "Local device photo (zero bytes uploaded)", file.name || "Local Photo");
    } catch (err) {
      setStatus(`Could not decode photo: ${String(err?.message || err)}`, "err");
    } finally {
      URL.revokeObjectURL(url);
    }
  }

  // ── Direct Pixel-Grid Manipulation (Pointer & Keyboard) ────────────────────

  function eventToPixelCoords(e) {
    const rect = spriteCanvas.getBoundingClientRect();
    const rx = rect.width > 0 ? clamp((e.clientX - rect.left) / rect.width, 0, 0.9999) : 0;
    const ry = rect.height > 0 ? clamp((e.clientY - rect.top) / rect.height, 0, 0.9999) : 0;
    return {
      x: Math.floor(rx * state.size),
      y: Math.floor(ry * state.size),
    };
  }

  function applyPixelEditAt(x, y, { isStart = false } = {}) {
    state.cursorX = clamp(x, 0, state.size - 1);
    state.cursorY = clamp(y, 0, state.size - 1);

    if (state.mode === "silhouette") {
      if (isStart) pushUndoSnapshot();
      paintMaskBit(state.silhouetteMask, state.size, state.cursorX, state.cursorY, state.maskBrushBit, {
        mirrorX: state.mirrorX,
      });
      schedulePaint();
      syncControls();
      return;
    }

    if (state.tool === "eyedropper") {
      const off = (state.cursorY * state.size + state.cursorX) * 4;
      if (state.displayRgba[off + 3] >= 128) {
        state.activeColor = [
          state.displayRgba[off],
          state.displayRgba[off + 1],
          state.displayRgba[off + 2],
          255,
        ];
        state.tool = "pencil";
        renderSwatches();
        syncControls();
        setStatus(`Picked ink color ${rgbCss(state.activeColor)}.`);
      }
      schedulePaint();
      return;
    }

    if (isStart) pushUndoSnapshot();
    if (state.tool === "bucket") {
      floodFillPixels(state.rawRgba, state.size, state.cursorX, state.cursorY, state.activeColor);
    } else if (state.tool === "eraser") {
      paintPixel(state.rawRgba, state.size, state.cursorX, state.cursorY, [0, 0, 0, 0], {
        mirrorX: state.mirrorX,
      });
    } else {
      paintPixel(state.rawRgba, state.size, state.cursorX, state.cursorY, state.activeColor, {
        mirrorX: state.mirrorX,
      });
    }
    refreshQuantizedSprite();
    if (!state.slots[state.activeSlot]) {
      saveCurrentToSlot(state.activeSlot, { seed: state.seed, prompt: promptInput.value.trim() });
    } else {
      renderCartridgeSlots();
      refreshSheetThumb();
    }
    renderSwatches();
    schedulePaint();
    syncControls();
  }

  spriteCanvas.addEventListener("pointerdown", (e) => {
    if (state.busy) return;
    isPointerPainting = true;
    const pt = eventToPixelCoords(e);
    applyPixelEditAt(pt.x, pt.y, { isStart: true });
    spriteCanvas.setPointerCapture?.(e.pointerId);
  });

  spriteCanvas.addEventListener("pointermove", (e) => {
    if (!isPointerPainting || state.busy || state.tool === "bucket" || state.tool === "eyedropper") return;
    const pt = eventToPixelCoords(e);
    applyPixelEditAt(pt.x, pt.y, { isStart: false });
  });

  const endPointerPaint = (e) => {
    if (isPointerPainting && spriteCanvas.hasPointerCapture?.(e.pointerId)) {
      spriteCanvas.releasePointerCapture(e.pointerId);
    }
    isPointerPainting = false;
  };
  spriteCanvas.addEventListener("pointerup", endPointerPaint);
  spriteCanvas.addEventListener("pointercancel", endPointerPaint);

  spriteCanvas.addEventListener("keydown", (e) => {
    if (state.busy) return;
    if (e.key === "ArrowLeft") {
      e.preventDefault();
      state.cursorX = (state.cursorX - 1 + state.size) % state.size;
      schedulePaint();
    } else if (e.key === "ArrowRight") {
      e.preventDefault();
      state.cursorX = (state.cursorX + 1) % state.size;
      schedulePaint();
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      state.cursorY = (state.cursorY - 1 + state.size) % state.size;
      schedulePaint();
    } else if (e.key === "ArrowDown") {
      e.preventDefault();
      state.cursorY = (state.cursorY + 1) % state.size;
      schedulePaint();
    } else if (e.key === " " || e.key === "Enter") {
      e.preventDefault();
      applyPixelEditAt(state.cursorX, state.cursorY, { isStart: true });
    } else if (e.key === "e" || e.key === "E") {
      e.preventDefault();
      pushUndoSnapshot();
      if (state.mode === "silhouette") {
        paintMaskBit(state.silhouetteMask, state.size, state.cursorX, state.cursorY, 0, {
          mirrorX: state.mirrorX,
        });
      } else {
        paintPixel(state.rawRgba, state.size, state.cursorX, state.cursorY, [0, 0, 0, 0], {
          mirrorX: state.mirrorX,
        });
        refreshQuantizedSprite();
        renderCartridgeSlots();
        refreshSheetThumb();
      }
      schedulePaint();
      syncControls();
    } else if (e.key === "m" || e.key === "M") {
      e.preventDefault();
      state.mirrorX = !state.mirrorX;
      schedulePaint();
      syncControls();
    } else if (e.key === "z" || e.key === "Z") {
      e.preventDefault();
      performUndo();
    }
  });

  function performUndo() {
    if (state.undoStack.length === 0) return;
    state.redoStack.push({
      size: state.size,
      rawRgba: new Uint8ClampedArray(state.rawRgba),
      mask: new Uint8Array(state.silhouetteMask),
    });
    const prev = state.undoStack.pop();
    state.size = prev.size;
    state.rawRgba = prev.rawRgba;
    state.silhouetteMask = prev.mask;
    refreshQuantizedSprite();
    renderCartridgeSlots();
    renderSwatches();
    refreshSheetThumb();
    schedulePaint();
    syncControls();
  }

  function performRedo() {
    if (state.redoStack.length === 0) return;
    state.undoStack.push({
      size: state.size,
      rawRgba: new Uint8ClampedArray(state.rawRgba),
      mask: new Uint8Array(state.silhouetteMask),
    });
    const next = state.redoStack.pop();
    state.size = next.size;
    state.rawRgba = next.rawRgba;
    state.silhouetteMask = next.mask;
    refreshQuantizedSprite();
    renderCartridgeSlots();
    renderSwatches();
    refreshSheetThumb();
    schedulePaint();
    syncControls();
  }

  // ── Real File & Clipboard Exports (PNG, Sprite Sheet, CSS, Binary .ICO) ───

  async function exportTransparentPng() {
    const scale = clamp(Number(pngScaleSelect.value) || 8, 1, 16);
    await yieldToMain();
    const out = dom.createElement("canvas");
    out.width = state.size * scale;
    out.height = state.size * scale;
    renderRgbaToCanvas(out, state.displayRgba, state.size);
    const blob = await canvasToBlob(out, "image/png");
    const fname = `sprite-forge-${state.size}x${state.size}-${state.paletteId}-${scale}x.png`;
    triggerBlobDownload(blob, fname);
    setStatus(`Exported ${fname} (${out.width}×${out.height} lossless RGBA PNG).`, "ok");
  }

  async function exportSpriteSheetPng() {
    const entries = getExportSlotEntries();
    if (entries.length === 0) return;
    await yieldToMain();
    const layout = computeSpriteSheetLayout(entries.length, entries[0].size);
    const out = dom.createElement("canvas");
    out.width = layout.sheetW;
    out.height = layout.sheetH;
    renderSpriteSheet(out.getContext("2d"), entries, {
      paletteLabel: getHardwarePalette(state.paletteId).label,
      swatches: extractUniqueColors(state.displayRgba, 16),
    });
    const blob = await canvasToBlob(out, "image/png");
    const fname = `sprite-forge-sheet-${entries[0].size}px-${state.paletteId}.png`;
    triggerBlobDownload(blob, fname);
    setStatus(`Exported ${fname} (${layout.sheetW}×${layout.sheetH} multi-scale PNG sheet).`, "ok");
  }

  async function exportFaviconIco() {
    await yieldToMain();
    const frames = [];
    for (const dim of [16, 32]) {
      const c = dom.createElement("canvas");
      c.width = dim;
      c.height = dim;
      renderRgbaToCanvas(c, state.displayRgba, state.size);
      const blob = await canvasToBlob(c, "image/png");
      const bytes = new Uint8Array(await blob.arrayBuffer());
      frames.push({ size: dim, bytes });
    }
    const icoBytes = buildFaviconIcoBytes(frames);
    const blob = new Blob([icoBytes], { type: "image/x-icon" });
    const fname = `sprite-forge-favicon-${state.paletteId}.ico`;
    triggerBlobDownload(blob, fname);
    setStatus(`Exported ${fname} (${icoBytes.byteLength} B binary ICO containing 16×16 + 32×32 PNG frames).`, "ok");
  }

  function refreshCssDialogCode() {
    const cssText = buildCssBoxShadowArt(state.displayRgba, state.size, 8, "sprite-forge-art");
    cssExportCode.textContent = cssText;
    return cssText;
  }

  // ── UI Event Wiring ────────────────────────────────────────────────────────

  for (const btn of workflowModeGroup.querySelectorAll("[data-mode]")) {
    btn.addEventListener("click", () => {
      state.mode = btn.dataset.mode;
      if (state.mode === "photo" && !state.photoCanvas) {
        void loadPhotoPreset(PHOTO_PRESETS[0]);
      }
      schedulePaint();
      syncControls();
    });
  }

  for (const btn of sizeModeGroup.querySelectorAll("[data-size]")) {
    btn.addEventListener("click", () => {
      const nextSize = Number(btn.dataset.size);
      if (!SUPPORTED_SIZES.includes(nextSize) || nextSize === state.size) return;
      pushUndoSnapshot();
      const prevSize = state.size;
      state.size = nextSize;
      state.silhouetteMask = resizeMaskNearest(state.silhouetteMask, prevSize, nextSize);
      state.rawRgba = new Uint8ClampedArray(nextSize * nextSize * 4);
      state.cursorX = clamp(state.cursorX, 0, nextSize - 1);
      state.cursorY = clamp(state.cursorY, 0, nextSize - 1);
      if (state.photoSaliency320) applyPhotoSaliencyThreshold();
      refreshQuantizedSprite();
      refreshSheetThumb();
      schedulePaint();
      syncControls();
      setStatus(`Switched canvas to ${nextSize}×${nextSize}. Click Forge Sprite to generate at ${nextSize}×${nextSize}.`);
    });
  }

  promptInput.addEventListener("input", () => {
    syncPromptSourceBadge();
    renderPromptPresets();
    syncControls();
  });

  forgeBtn.addEventListener("click", () => void runForge({ variants: 1 }));
  forgeVariantsBtn.addEventListener("click", () => void runForge({ variants: CARTRIDGE_SLOTS }));
  cancelBtn.addEventListener("click", () => spriteClient.cancel());

  gridToggleBtn.addEventListener("click", () => {
    state.showGrid = !state.showGrid;
    schedulePaint();
    syncControls();
  });
  mirrorToggleBtn.addEventListener("click", () => {
    state.mirrorX = !state.mirrorX;
    schedulePaint();
    syncControls();
  });

  maskPaintBtn.addEventListener("click", () => {
    state.maskBrushBit = 1;
    syncControls();
  });
  maskEraseBtn.addEventListener("click", () => {
    state.maskBrushBit = 0;
    syncControls();
  });
  invertMaskBtn.addEventListener("click", () => {
    pushUndoSnapshot();
    for (let i = 0; i < state.silhouetteMask.length; i++) {
      state.silhouetteMask[i] = state.silhouetteMask[i] ? 0 : 1;
    }
    schedulePaint();
    syncControls();
  });
  clearMaskBtn.addEventListener("click", () => {
    pushUndoSnapshot();
    state.silhouetteMask.fill(0);
    schedulePaint();
    syncControls();
  });

  extractSilhouetteBtn.addEventListener("click", () => void runPhotoSilhouetteExtraction());
  saliencySlider.addEventListener("input", () => {
    state.saliencyThreshold = Number(saliencySlider.value) / 100;
    saliencyOut.textContent = state.saliencyThreshold.toFixed(2);
    applyPhotoSaliencyThreshold();
  });

  seedInput.addEventListener("change", () => {
    state.seed = clamp(Math.floor(Number(seedInput.value) || 0), 0, 999999);
    seedInput.value = String(state.seed);
  });
  rollSeedBtn.addEventListener("click", () => {
    state.seed = Math.floor(Math.random() * 99999);
    seedInput.value = String(state.seed);
  });

  gColourInput.addEventListener("input", () => {
    state.gColour = Number(gColourInput.value) / 10;
    gColourOut.textContent = state.gColour.toFixed(1);
  });
  gShapeInput.addEventListener("input", () => {
    state.gShape = Number(gShapeInput.value) / 10;
    gShapeOut.textContent = state.gShape.toFixed(1);
  });
  tempInput.addEventListener("input", () => {
    state.temperature = Number(tempInput.value) / 100;
    tempOut.textContent = state.temperature.toFixed(2);
  });
  fastPassCheck.addEventListener("change", () => {
    state.fastSinglePass = fastPassCheck.checked;
    syncControls();
  });

  for (const btn of ditherModeGroup.querySelectorAll("[data-dither]")) {
    btn.addEventListener("click", () => {
      state.ditherMode = btn.dataset.dither;
      refreshQuantizedSprite();
      renderCartridgeSlots();
      refreshSheetThumb();
      schedulePaint();
      syncControls();
    });
  }

  for (const btn of pixelToolGroup.querySelectorAll("[data-tool]")) {
    btn.addEventListener("click", () => {
      state.tool = btn.dataset.tool;
      schedulePaint();
      syncControls();
    });
  }

  undoBtn.addEventListener("click", performUndo);
  redoBtn.addEventListener("click", performRedo);
  flipHBtn.addEventListener("click", () => {
    pushUndoSnapshot();
    state.rawRgba = flipHorizontalPixels(state.rawRgba, state.size);
    refreshQuantizedSprite();
    renderCartridgeSlots();
    refreshSheetThumb();
    schedulePaint();
    syncControls();
  });
  clearCanvasBtn.addEventListener("click", () => {
    pushUndoSnapshot();
    state.rawRgba = new Uint8ClampedArray(state.size * state.size * 4);
    refreshQuantizedSprite();
    renderCartridgeSlots();
    refreshSheetThumb();
    schedulePaint();
    syncControls();
    setStatus("Cleared pixel canvas.");
  });

  exportPngBtn.addEventListener("click", () => void exportTransparentPng());
  exportSheetBtn.addEventListener("click", () => void exportSpriteSheetPng());
  sheetDialogDownloadBtn.addEventListener("click", () => void exportSpriteSheetPng());
  exportFaviconBtn.addEventListener("click", () => void exportFaviconIco());

  // Declarative dialogs (<dialog closedby="any">) + progressive fallbacks
  const openSheetModal = () => {
    renderModalSheetPreview();
    if (!sheetDialog.open && typeof sheetDialog.showModal === "function") sheetDialog.showModal();
  };
  previewSheetBtn.addEventListener("click", openSheetModal);
  sheetThumbTrigger.addEventListener("click", openSheetModal);
  sheetDialogCloseBtn.addEventListener("click", () => { if (sheetDialog.open) sheetDialog.close(); });
  sheetDialogDoneBtn.addEventListener("click", () => { if (sheetDialog.open) sheetDialog.close(); });
  sheetDialog.addEventListener("click", (e) => { if (e.target === sheetDialog && sheetDialog.open) sheetDialog.close(); });

  const openCssModal = () => {
    refreshCssDialogCode();
    if (!cssExportDialog.open && typeof cssExportDialog.showModal === "function") cssExportDialog.showModal();
  };
  exportCssBtn.addEventListener("click", openCssModal);
  cssDialogCloseBtn.addEventListener("click", () => { if (cssExportDialog.open) cssExportDialog.close(); });
  cssDialogDoneBtn.addEventListener("click", () => { if (cssExportDialog.open) cssExportDialog.close(); });
  cssExportDialog.addEventListener("click", (e) => { if (e.target === cssExportDialog && cssExportDialog.open) cssExportDialog.close(); });

  copyCssBtn.addEventListener("click", async () => {
    const cssText = refreshCssDialogCode();
    if (!navigator.clipboard?.writeText) {
      setStatus("Clipboard text write unavailable — use Download .css instead.", "err");
      return;
    }
    try {
      await navigator.clipboard.writeText(cssText);
      setStatus("Copied single-element CSS pixel art to clipboard.", "ok");
    } catch (err) {
      setStatus(`Clipboard copy failed (${String(err?.message || err)}) — use Download .css.`, "err");
    }
  });
  downloadCssBtn.addEventListener("click", () => {
    const cssText = refreshCssDialogCode();
    const blob = new Blob([cssText], { type: "text/css;charset=utf-8" });
    triggerBlobDownload(blob, `sprite-forge-${state.size}x${state.size}-${state.paletteId}.css`);
    setStatus("Downloaded single-element CSS pixel-art stylesheet.", "ok");
  });

  // File Upload, Drag-and-Drop, Paste & PWA file_handlers
  let dragDepth = 0;
  const clearDropHover = () => {
    dragDepth = 0;
    delete workspaceFrame.dataset.dropHover;
  };
  photoFileInput.addEventListener("change", () => {
    clearDropHover();
    const file = photoFileInput.files?.[0];
    if (file) void loadUploadedPhoto(file);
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
    if (e.dataTransfer?.types?.includes("Files")) e.preventDefault();
  });
  workspaceFrame.addEventListener("dragleave", () => {
    dragDepth = Math.max(0, dragDepth - 1);
    if (dragDepth === 0) clearDropHover();
  });
  workspaceFrame.addEventListener("drop", (e) => {
    e.preventDefault();
    clearDropHover();
    const file = e.dataTransfer?.files?.[0];
    if (file) void loadUploadedPhoto(file);
  });
  globalThis.addEventListener("paste", (e) => {
    const item = Array.from(e.clipboardData?.items || []).find(
      (it) => it.kind === "file" && it.type.startsWith("image/"),
    );
    const file = item?.getAsFile?.();
    if (file) {
      e.preventDefault();
      void loadUploadedPhoto(file);
    }
  });
  if (globalThis.launchQueue?.setConsumer) {
    globalThis.launchQueue.setConsumer(async (launchParams) => {
      const handle = launchParams?.files?.[0];
      if (!handle) return;
      try {
        const file = await handle.getFile();
        await loadUploadedPhoto(file);
      } catch (err) {
        setStatus(`Could not open launched image: ${String(err?.message || err)}`, "err");
      }
    });
  }

  // ── Shared createModelLoader + createModelPack({ tuckIndividual: true }) ───

  spriteLoader = createModelLoader({
    mount: $("loader-pixelsprite"),
    group: false,
    label: "Stage 1 · PixelSprite Canvas v2",
    model: {
      modelId: "ihor-umanets/pixelsprite-canvas-v2",
      runtime: PIXELSPRITE_RUNTIME,
      dtype: PIXELSPRITE_DTYPE,
      sizeMB: PIXELSPRITE_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => spriteClient.load(onProgress),
    onReady: (info) => {
      state.ready.pixelsprite = true;
      if (info?.storageSource) state.diagnostics.storageSource = info.storageSource;
      if (!state.busy && countSpriteStats(state.displayRgba, state.size).filledPixels === 0) {
        setStatus(
          `PixelSprite Canvas v2 ready locally from ${state.diagnostics.storageSource} (CPU WASM). Click Forge Sprite to generate.`,
          "ok",
        );
      }
      syncControls();
    },
    onError: (err) => {
      state.ready.pixelsprite = false;
      setStatus(`PixelSprite load error: ${String(err?.message || err)}`, "err");
      syncControls();
    },
    dispose: async (_inst, reason) => {
      await spriteClient.dispose(reason || "PixelSprite released from memory");
      if (
        typeof deleteOpfsEntries === "function" &&
        (reason === "Cached model cleared" || reason === "Model update requested")
      ) {
        await deleteOpfsEntries(Object.values(PIXELSPRITE_URLS)).catch(() => {});
      }
    },
    onDispose: () => {
      state.ready.pixelsprite = false;
      syncControls();
    },
  });

  u2netLoader = createModelLoader({
    mount: $("loader-u2netp"),
    group: false,
    label: "Stage 2 · U-2-Netp Silhouette",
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

  minilmLoader = createModelLoader({
    mount: $("loader-minilm"),
    group: false,
    label: "Stage 3 · MiniLM-L12 Custom Captions",
    model: {
      modelId: "Xenova/paraphrase-multilingual-MiniLM-L12-v2",
      runtime: MINILM_RUNTIME,
      dtype: MINILM_DTYPE,
      sizeMB: MINILM_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => minilmClient.load(onProgress),
    onReady: () => {
      state.ready.minilm = true;
      syncPromptSourceBadge();
      syncControls();
    },
    onError: (err) => {
      state.ready.minilm = false;
      setStatus(`MiniLM-L12 load error: ${String(err?.message || err)}`, "err");
      syncControls();
    },
    dispose: () => minilmClient.dispose("MiniLM-L12 released from memory"),
    onDispose: () => {
      state.ready.minilm = false;
      syncPromptSourceBadge();
      syncControls();
    },
  });

  const packMount = dom.querySelector("[data-model-pack]");
  if (packMount && typeof createModelPack === "function") {
    corePack = createModelPack({
      mount: packMount,
      loaders: [spriteLoader, u2netLoader],
      title: `Sprite Forge Core Cartridge Engine (~${CORE_PACK_SIZE_MB.toFixed(1)} MB CPU WASM · 2 Models)`,
      description:
        "Cached privately in OPFS / browser storage for PixelSprite Canvas v2 sprite generation + silhouette colorization and U-2-Netp photo silhouette extraction.",
      tuckIndividual: true,
    });
  }

  // Register WebMCP tools
  const webMcp = registerSpriteForgeWebMcpTools({
    getSnapshot: () => ({
      mode: state.mode,
      prompt: promptInput.value.trim(),
      size: state.size,
      seed: state.seed,
      paletteId: state.paletteId,
      ditherMode: state.ditherMode,
      stats: countSpriteStats(state.displayRgba, state.size),
      ready: { ...state.ready },
      diagnostics: { ...state.diagnostics },
    }),
    applySettings: ({ paletteId, ditherMode, size }) => {
      if (paletteId && HARDWARE_PALETTES.some((p) => p.id === paletteId)) {
        state.paletteId = paletteId;
        paletteMeta.textContent = getHardwarePalette(paletteId).label;
        renderPaletteButtons();
      }
      if (ditherMode === "none" || ditherMode === "bayer2x2") {
        state.ditherMode = ditherMode;
      }
      if (SUPPORTED_SIZES.includes(size) && size !== state.size) {
        state.silhouetteMask = resizeMaskNearest(state.silhouetteMask, state.size, size);
        state.size = size;
        state.rawRgba = new Uint8ClampedArray(size * size * 4);
      }
      refreshQuantizedSprite();
      renderSwatches();
      renderCartridgeSlots();
      refreshSheetThumb();
      schedulePaint();
      syncControls();
      return { ok: true, paletteId: state.paletteId, ditherMode: state.ditherMode, size: state.size };
    },
    exportCssAndReport: () => ({
      css: buildCssBoxShadowArt(state.displayRgba, state.size, 8, "sprite-forge-art"),
      report: buildTelemetryReportJson({
        mode: state.mode,
        prompt: promptInput.value.trim(),
        size: state.size,
        seed: state.seed,
        paletteId: state.paletteId,
        ditherMode: state.ditherMode,
        stats: countSpriteStats(state.displayRgba, state.size),
        diagnostics: state.diagnostics,
      }),
    }),
  });

  globalThis.addEventListener("pagehide", () => {
    if (rafPaint) globalThis.cancelAnimationFrame(rafPaint);
    webMcp.cleanup();
    shell.destroy?.();
    spriteClient.terminate();
    u2netClient.terminate();
    minilmClient.terminate();
  });

  // Load bundled Apache-2.0 384-d MiniLM preset vectors
  async function loadPresetVectors() {
    try {
      const res = await fetch(new URL("./presets.json", import.meta.url));
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      const items = Array.isArray(data.items) ? data.items : [];
      state.presetList = [];
      state.presetVectors.clear();
      for (const it of items) {
        if (typeof it.text === "string" && typeof it.vector === "string") {
          state.presetList.push(it.text);
          state.presetVectors.set(it.text.toLowerCase(), decodeBase64Float32(it.vector));
        }
      }
      renderPromptPresets();
      syncPromptSourceBadge();
      syncControls();
    } catch (err) {
      setStatus(`Could not load starter prompt vectors: ${String(err?.message || err)}`, "err");
    }
  }

  // Initial render
  renderSilhouettePresets();
  renderPhotoPresets();
  renderPaletteButtons();
  renderSwatches();
  renderCartridgeSlots();
  refreshSheetThumb();
  syncControls();
  schedulePaint();
  void loadPresetVectors();

  return {
    state,
    corePack,
    runForge,
    runPhotoSilhouetteExtraction,
  };
}
