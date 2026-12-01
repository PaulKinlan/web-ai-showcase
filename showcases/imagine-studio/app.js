// Imagine Studio Controller (/showcases/imagine-studio/, standalone PWA: imagine.webai.show)
// Orchestrates three off-main-thread ONNX Runtime Web 1.21.0 workers:
//   Stage 1A: ./worker-tessera.js (cfahlgren1/tessera-small-onnx, 117.13 MB int8, CC BY-NC 4.0)
//   Stage 1B: ./worker-minit2i.js (cfahlgren1/MiniT2I-B-16-MF-compact-webgpu-int8, 313.95 MB int8, MIT)
//   Stage 2:  ../../models/u-2-netp/worker.js (BritishWerewolf/U-2-Netp, 4.57 MB fp32, Apache-2.0)
//
// Zero DOM access at module top level so Node 22 unit tests can import WORKER_URLS,
// StageWorkerClient, isDisposedError, yieldToMain, and registerImagineStudioWebMcpTools cleanly.

import {
  applyU2NetCutout,
  buildCrispPixelSvg,
  buildFaviconIcoBytes,
  buildGenerationRecipeJson,
  clamp,
  composePrompt,
  computeContactSheetLayout,
  CORE_PACK_SIZE_MB,
  countRgbaStats,
  DEFAULT_PARAMS,
  getPresetById,
  MAX_UPLOAD_BYTES,
  MINIT2I_DTYPE,
  MINIT2I_RUNTIME,
  MINIT2I_SIZE,
  MINIT2I_SIZE_MB,
  MINIT2I_URLS,
  NEGATIVE_CHIPS,
  PROMPT_PRESETS,
  resizeRgbaNearest,
  slugifyFilename,
  STYLE_CHIPS,
  TESSERA_DTYPE,
  TESSERA_GRID,
  TESSERA_RUNTIME,
  TESSERA_SIZE_MB,
  TESSERA_URLS,
  U2NETP_DTYPE,
  U2NETP_INPUT_SIZE,
  U2NETP_RUNTIME,
  U2NETP_SIZE_MB,
  VARIATION_COUNT,
} from "./imagine-core.mjs";

export const WORKER_URLS = Object.freeze({
  tessera: new URL("./worker-tessera.js", import.meta.url),
  minit2i: new URL("./worker-minit2i.js", import.meta.url),
  u2netp: new URL("../../models/u-2-netp/worker.js", import.meta.url),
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

// ── Lifecycle-Safe FIFO Stage Worker Client (with Streaming Step/Tile Events) ─

export class StageWorkerClient {
  constructor({
    label,
    workerUrl,
    workerFactory = null,
    resultTypes = ["result"],
    streamTypes = ["step", "tile"],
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

// ── Imperative WebMCP Tool Registration (2-arg registerTool + AbortController) ─

export function registerImagineStudioWebMcpTools(handlers, modelContextOverride = null) {
  const ctx =
    modelContextOverride ||
    (typeof document !== "undefined" ? document.modelContext : null) ||
    (typeof navigator !== "undefined" ? navigator.modelContext : null);
  if (!ctx || typeof ctx.registerTool !== "function") {
    return { registered: [], cleanup: () => {} };
  }
  const controller = new AbortController();
  const registered = [];
  const defs = [
    {
      name: "inspect_imagine_studio",
      description:
        "Inspect Imagine Studio active engine (tessera or minit2i), composed prompt, seed, sampler settings, 4-up variation slots, cutout state, and model readiness.",
      inputSchema: { type: "object", properties: {} },
      annotations: { readOnlyHint: true },
      execute() {
        return handlers.getSnapshot();
      },
    },
    {
      name: "configure_imagine_prompt",
      description:
        "Configure Imagine Studio engine, prompt text, style or negative chips, seed, steps, or CFG guidance scale.",
      inputSchema: {
        type: "object",
        properties: {
          engine: { type: "string", enum: ["tessera", "minit2i"], description: "Synthesis model engine." },
          prompt: { type: "string", description: "Base visual or emoji prompt." },
          seed: { type: "number", description: "Deterministic generation seed (0-999999)." },
          steps: { type: "number", description: "Tessera denoising steps (6-24)." },
          guidance: { type: "number", description: "Tessera CFG guidance scale (1.0-6.0)." },
        },
      },
      execute(input) {
        return handlers.configure(input || {});
      },
    },
    {
      name: "export_imagine_recipe",
      description: "Return the reproducible webai.imagine-studio-recipe.v1 JSON for the currently selected visual.",
      inputSchema: { type: "object", properties: {} },
      annotations: { readOnlyHint: true },
      execute() {
        return handlers.exportRecipe();
      },
    },
  ];
  for (const def of defs) {
    try {
      ctx.registerTool(def, { signal: controller.signal });
      registered.push(def.name);
    } catch {
      // Ignore partial host WebMCP support.
    }
  }
  return {
    registered,
    cleanup() {
      controller.abort();
    },
  };
}

// ── Main Browser Studio Controller ───────────────────────────────────────────

function canvasToBlob(canvas, type = "image/png", quality) {
  return new Promise((resolve, reject) => {
    canvas.toBlob(
      (blob) => {
        if (blob) resolve(blob);
        else reject(new Error(`Could not encode ${type} image`));
      },
      type,
      quality,
    );
  });
}

function loadImageElement(src) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.decoding = "async";
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error("Could not decode image"));
    img.src = src;
  });
}

function triggerBlobDownload(blob, filename, dom = document) {
  const url = URL.createObjectURL(blob);
  const a = dom.createElement("a");
  a.href = url;
  a.download = filename;
  dom.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1500);
}

export function initImagineStudio({
  createModelLoader,
  createModelPack,
  deleteOpfsEntries,
  initStudioBar,
  hydrateShowCode,
  doc = typeof document !== "undefined" ? document : null,
} = {}) {
  const dom = doc;
  if (!dom) return null;
  const $ = (id) => dom.getElementById(id);

  const shell = typeof initStudioBar === "function" ? initStudioBar({ rootPrefix: "../../" }) : {};
  if (typeof hydrateShowCode === "function") hydrateShowCode();

  // DOM References
  const workspaceFrame = $("workspaceFrame");
  const capBanner = $("capBanner");
  const engineGroup = $("engineGroup");
  const promptInput = $("promptInput");
  const tokenBadge = $("tokenBadge");
  const generateBtn = $("generateBtn");
  const generate4UpBtn = $("generate4UpBtn");
  const cancelBtn = $("cancelBtn");
  const presetRail = $("presetRail");
  const backdropGroup = $("backdropGroup");
  const gridToggleBtn = $("gridToggleBtn");
  const quickCutoutBtn = $("quickCutoutBtn");
  const openExportBtn = $("openExportBtn");
  const stageMetaLeft = $("stageMetaLeft");
  const stageMetaRight = $("stageMetaRight");
  const stageCanvas = $("stageCanvas");
  const canvasFallbackDesc = $("canvasFallbackDesc");
  const previewSlack = $("previewSlack");
  const previewDiscord = $("previewDiscord");
  const previewFavicon = $("previewFavicon");
  const contactSheetGrid = $("contactSheetGrid");
  const contactMeta = $("contactMeta");
  const studioStatus = $("studioStatus");
  const runProgress = $("runProgress");
  const styleChipGrid = $("styleChipGrid");
  const negativeChipGrid = $("negativeChipGrid");
  const chipsMeta = $("chipsMeta");
  const composedPromptPreview = $("composedPromptPreview");
  const samplerMeta = $("samplerMeta");
  const seedInput = $("seedInput");
  const seedLockBtn = $("seedLockBtn");
  const rollSeedBtn = $("rollSeedBtn");
  const tesseraSamplerGroup = $("tesseraSamplerGroup");
  const miniT2ISamplerGroup = $("miniT2ISamplerGroup");
  const stepsInput = $("stepsInput");
  const stepsOut = $("stepsOut");
  const guidanceInput = $("guidanceInput");
  const guidanceOut = $("guidanceOut");
  const tempInput = $("tempInput");
  const tempOut = $("tempOut");
  const renderModeGroup = $("renderModeGroup");
  const noiseScaleInput = $("noiseScaleInput");
  const noiseScaleOut = $("noiseScaleOut");
  const cutoutMeta = $("cutoutMeta");
  const applyCutoutBtn = $("applyCutoutBtn");
  const restoreRawBtn = $("restoreRawBtn");
  const imageFileInput = $("imageFileInput");
  const cutoutThresholdInput = $("cutoutThresholdInput");
  const cutoutThresholdOut = $("cutoutThresholdOut");
  const outlinePxInput = $("outlinePxInput");
  const outlinePxOut = $("outlinePxOut");

  const diagTessera = $("diagTessera");
  const diagMiniT2i = $("diagMiniT2i");
  const diagU2net = $("diagU2net");
  const diagActive = $("diagActive");
  const diagIntegrity = $("diagIntegrity");

  const exportDialog = $("exportDialog");
  const exportDialogCloseBtn = $("exportDialogCloseBtn");
  const exportDialogDoneBtn = $("exportDialogDoneBtn");
  const exportPreviewCanvas = $("exportPreviewCanvas");
  const exportPreviewMeta = $("exportPreviewMeta");
  const exportSizeSelect = $("exportSizeSelect");
  const downloadPngBtn = $("downloadPngBtn");
  const downloadWebpBtn = $("downloadWebpBtn");
  const downloadIcoBtn = $("downloadIcoBtn");
  const downloadSvgBtn = $("downloadSvgBtn");
  const downloadSheetBtn = $("downloadSheetBtn");
  const downloadRecipeBtn = $("downloadRecipeBtn");
  const copyRecipeBtn = $("copyRecipeBtn");
  const recipePreviewCode = $("recipePreviewCode");

  // Studio State
  const state = {
    engine: DEFAULT_PARAMS.engine,
    presetId: PROMPT_PRESETS[0].id,
    styleIds: new Set(),
    negativeIds: new Set(["no-text", "clean-backdrop"]),
    seed: DEFAULT_PARAMS.seed,
    seedLocked: false,
    steps: DEFAULT_PARAMS.steps,
    guidance: DEFAULT_PARAMS.guidance,
    choiceTemperature: DEFAULT_PARAMS.choiceTemperature,
    noiseScale: DEFAULT_PARAMS.noiseScale,
    renderMode: DEFAULT_PARAMS.renderMode,
    backdrop: DEFAULT_PARAMS.backdrop,
    showGrid: false,
    exportSize: DEFAULT_PARAMS.exportSize,
    cutoutThreshold: DEFAULT_PARAMS.cutoutThreshold,
    outlinePx: DEFAULT_PARAMS.outlinePx,
    hasWebGpu: null,
    busy: false,
    busyLabel: "",
    streamingText: "",
    activeSlot: 0,
    slots: [null, null, null, null],
    ready: { tessera: false, minit2i: false, u2netp: false },
    diagnostics: {
      tesseraMs: null,
      tesseraDevice: null,
      tesseraSelfTest: null,
      minit2iMs: null,
      minit2iDevice: null,
      u2netMs: null,
      nanCount: 0,
      storageSource: "OPFS",
    },
    htmlInCanvasSupported:
      typeof globalThis.HTMLCanvasElement !== "undefined" &&
      "requestPaint" in globalThis.HTMLCanvasElement.prototype,
  };

  let rafPaint = 0;
  let tesseraLoader = null;
  let minit2iLoader = null;
  let u2netLoader = null;
  let corePack = null;

  const tesseraClient = new StageWorkerClient({
    label: "Tessera-small",
    workerUrl: WORKER_URLS.tessera,
    resultTypes: ["result"],
    streamTypes: ["step"],
  });

  const minit2iClient = new StageWorkerClient({
    label: "MiniT2I-B-16-MF",
    workerUrl: WORKER_URLS.minit2i,
    resultTypes: ["result"],
    streamTypes: ["tile"],
  });

  const u2netClient = new StageWorkerClient({
    label: "U-2-Netp",
    workerUrl: WORKER_URLS.u2netp,
    resultTypes: ["result"],
    streamTypes: [],
  });

  // ── Status & Progress Helpers ──────────────────────────────────────────────

  function setStatus(message, tone = "") {
    studioStatus.textContent = message;
    studioStatus.className = tone ? `status ${tone}` : "status";
  }

  function setProgress(value, visible = true) {
    if (!visible) {
      runProgress.hidden = true;
      runProgress.value = 0;
      return;
    }
    runProgress.hidden = false;
    runProgress.value = clamp(Math.round(value), 0, 100);
  }

  function getActiveSlot() {
    return state.slots[state.activeSlot] || null;
  }

  function getActiveRgba(slot = getActiveSlot()) {
    if (!slot) return null;
    return slot.cutoutRgba || slot.rawRgba;
  }

  function getEffectivePrompt() {
    return composePrompt({
      basePrompt: promptInput.value.trim(),
      styleIds: [...state.styleIds],
      negativeIds: [...state.negativeIds],
      engine: state.engine,
    });
  }

  // ── Render Offscreen Source RGBA onto Target Canvas ────────────────────────

  function drawRgbaToCanvas(
    targetCanvas,
    rgba,
    srcW,
    srcH,
    { pixelated = false, backdrop = "none", showGrid = false, showEmptyHint = false } = {},
  ) {
    const ctx = targetCanvas.getContext("2d");
    const W = targetCanvas.width;
    const H = targetCanvas.height;
    ctx.clearRect(0, 0, W, H);

    if (backdrop === "checker") {
      const cell = Math.max(10, Math.round(W / 24));
      for (let y = 0; y < H; y += cell) {
        for (let x = 0; x < W; x += cell) {
          const even = (((x / cell) | 0) + ((y / cell) | 0)) % 2 === 0;
          ctx.fillStyle = even ? "rgb(245 243 238)" : "rgb(230 225 216)";
          ctx.fillRect(x, y, Math.min(cell, W - x), Math.min(cell, H - y));
        }
      }
    } else if (backdrop === "light") {
      ctx.fillStyle = "rgb(255 255 255)";
      ctx.fillRect(0, 0, W, H);
    } else if (backdrop === "dark") {
      ctx.fillStyle = "rgb(25 24 22)";
      ctx.fillRect(0, 0, W, H);
    }

    if (rgba && srcW > 0 && srcH > 0) {
      const off = dom.createElement("canvas");
      off.width = srcW;
      off.height = srcH;
      off.getContext("2d").putImageData(new ImageData(new Uint8ClampedArray(rgba), srcW, srcH), 0, 0);
      ctx.imageSmoothingEnabled = !pixelated;
      if (!pixelated) ctx.imageSmoothingQuality = "high";
      ctx.drawImage(off, 0, 0, W, H);
    } else if (showEmptyHint) {
      ctx.fillStyle = "rgb(87 83 78)";
      ctx.font = "500 15px system-ui, sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      const label =
        state.engine === "tessera"
          ? state.ready.tessera
            ? "Click Paint to generate 16×16 emojis"
            : "Click Download & Paint Emoji to generate"
          : state.ready.minit2i
            ? "Click Imagine 512×512 to generate"
            : "Click Download & Imagine to generate";
      ctx.fillText(label, W / 2, H / 2 - 12);
      ctx.font = "12px ui-monospace, monospace";
      ctx.fillText("100% on-device WebGPU / CPU WASM · 0 server uploads", W / 2, H / 2 + 14);
      ctx.textAlign = "start";
      ctx.textBaseline = "alphabetic";
    }

    if (showGrid && srcW > 0 && srcW <= 32) {
      const step = W / srcW;
      ctx.strokeStyle = "rgb(25 24 22 / 0.16)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      for (let i = 1; i < srcW; i++) {
        const p = Math.round(i * step) + 0.5;
        ctx.moveTo(p, 0);
        ctx.lineTo(p, H);
        ctx.moveTo(0, p);
        ctx.lineTo(W, p);
      }
      ctx.stroke();
    }
  }

  function paintStageNow() {
    rafPaint = 0;
    const slot = getActiveSlot();
    const rgba = getActiveRgba(slot);
    const isPixel = Boolean(slot && slot.width <= 32 && state.renderMode !== "smooth");

    stageCanvas.classList.toggle("is-pixelated", isPixel);
    previewSlack.classList.toggle("is-pixelated", isPixel);
    previewDiscord.classList.toggle("is-pixelated", isPixel);
    previewFavicon.classList.toggle("is-pixelated", isPixel);

    drawRgbaToCanvas(stageCanvas, rgba, slot?.width || 0, slot?.height || 0, {
      pixelated: isPixel,
      backdrop: state.backdrop,
      showGrid: state.showGrid && Boolean(slot && slot.width <= 32),
      showEmptyHint: true,
    });

    drawRgbaToCanvas(previewSlack, rgba, slot?.width || 0, slot?.height || 0, {
      pixelated: isPixel,
      backdrop: "none",
    });
    drawRgbaToCanvas(previewDiscord, rgba, slot?.width || 0, slot?.height || 0, {
      pixelated: isPixel,
      backdrop: "none",
    });
    drawRgbaToCanvas(previewFavicon, rgba, slot?.width || 0, slot?.height || 0, {
      pixelated: isPixel,
      backdrop: "none",
    });

    if (slot && rgba) {
      const stats = countRgbaStats(rgba);
      const engineName =
        slot.engine === "tessera"
          ? "Tessera 16×16"
          : slot.engine === "minit2i"
            ? "MiniT2I 512×512"
            : `Local ${slot.width}×${slot.height}`;
      const finishLabel = slot.cutoutRgba
        ? `Cutout (${state.outlinePx}px rim)`
        : slot.engine === "tessera"
          ? state.renderMode === "vector"
            ? "Vector SVG"
            : state.renderMode === "smooth"
              ? "Smooth"
              : "Crisp Pixel"
          : "Full Frame";
      stageMetaLeft.textContent = `${engineName} · ${finishLabel} · Seed ${slot.seed}`;
      stageMetaRight.textContent = state.streamingText
        ? state.streamingText
        : `${stats.coveragePct}% opaque · ${state.diagnostics.nanCount} NaN`;
      canvasFallbackDesc.textContent =
        `${engineName} visual for prompt "${slot.prompt || promptInput.value.trim()}", seed ${slot.seed}, ${finishLabel}, ${stats.coveragePct}% foreground coverage, ${state.diagnostics.nanCount} NaN values.`;
      diagActive.textContent = `${slot.width}×${slot.height} · ${finishLabel}`;
    } else {
      stageMetaLeft.textContent =
        state.engine === "tessera"
          ? `Tessera 16×16 → ${state.exportSize}×${state.exportSize} crisp · Seed ${state.seed}`
          : `MiniT2I 512×512 · 4-Step Mean-Flow · Seed ${state.seed}`;
      stageMetaRight.textContent = state.streamingText || `${state.diagnostics.nanCount} NaN · Ready`;
      canvasFallbackDesc.textContent =
        `Imagine Studio canvas awaiting generation with ${state.engine === "tessera" ? "Tessera-small ONNX" : "MiniT2I-B-16-MF Compact"}.`;
      diagActive.textContent = "No output yet";
    }

    diagIntegrity.textContent = `${state.diagnostics.nanCount} NaN · ${state.diagnostics.storageSource}`;
  }

  function schedulePaint() {
    if (!rafPaint) rafPaint = globalThis.requestAnimationFrame(paintStageNow);
  }

  // ── Render Presets, Style/Negative Chips & 4-Up Contact Sheet ──────────────

  function renderPresetRail() {
    const frag = dom.createDocumentFragment();
    for (const preset of PROMPT_PRESETS) {
      const btn = dom.createElement("button");
      btn.type = "button";
      btn.className = "im-preset-chip";
      btn.dataset.preset = preset.id;
      btn.setAttribute("aria-pressed", state.presetId === preset.id ? "true" : "false");
      btn.textContent = preset.label;
      btn.addEventListener("click", () => {
        state.presetId = preset.id;
        promptInput.value =
          state.engine === "minit2i" ? preset.miniT2IPrompt : preset.tesseraPrompt;
        if (!state.seedLocked) {
          state.seed = preset.seed;
          seedInput.value = String(preset.seed);
        }
        renderPresetRail();
        syncPromptMeta();
        schedulePaint();
      });
      frag.append(btn);
    }
    presetRail.replaceChildren(frag);
  }

  function renderChips() {
    const styleFrag = dom.createDocumentFragment();
    for (const chip of STYLE_CHIPS) {
      const btn = dom.createElement("button");
      btn.type = "button";
      btn.className = "im-chip-btn";
      btn.dataset.styleChip = chip.id;
      btn.setAttribute("aria-pressed", state.styleIds.has(chip.id) ? "true" : "false");
      btn.textContent = chip.label;
      btn.addEventListener("click", () => {
        if (state.styleIds.has(chip.id)) state.styleIds.delete(chip.id);
        else state.styleIds.add(chip.id);
        renderChips();
        syncPromptMeta();
      });
      styleFrag.append(btn);
    }
    styleChipGrid.replaceChildren(styleFrag);

    const negFrag = dom.createDocumentFragment();
    for (const chip of NEGATIVE_CHIPS) {
      const btn = dom.createElement("button");
      btn.type = "button";
      btn.className = "im-chip-btn is-negative";
      btn.dataset.negChip = chip.id;
      btn.setAttribute("aria-pressed", state.negativeIds.has(chip.id) ? "true" : "false");
      btn.textContent = chip.label;
      btn.addEventListener("click", () => {
        if (state.negativeIds.has(chip.id)) state.negativeIds.delete(chip.id);
        else state.negativeIds.add(chip.id);
        renderChips();
        syncPromptMeta();
      });
      negFrag.append(btn);
    }
    negativeChipGrid.replaceChildren(negFrag);

    const activeCount = state.styleIds.size + (state.engine === "minit2i" ? state.negativeIds.size : 0);
    chipsMeta.textContent = `${activeCount} active`;
  }

  function renderContactSheet() {
    const frag = dom.createDocumentFragment();
    let populated = 0;

    for (let i = 0; i < VARIATION_COUNT; i++) {
      const slot = state.slots[i];
      if (slot) populated++;

      const btn = dom.createElement("button");
      btn.type = "button";
      btn.className = "im-slot-btn";
      btn.dataset.slot = String(i);
      btn.setAttribute("aria-pressed", state.activeSlot === i ? "true" : "false");
      btn.setAttribute(
        "aria-label",
        slot
          ? `Select variation ${i + 1}, seed ${slot.seed}, ${slot.engine}`
          : `Empty variation slot ${i + 1}`,
      );

      const mini = dom.createElement("canvas");
      mini.className = "im-slot-canvas";
      mini.width = 128;
      mini.height = 128;
      mini.setAttribute("aria-hidden", "true");
      if (slot) {
        const rgba = getActiveRgba(slot);
        const isPixel = slot.width <= 32 && state.renderMode !== "smooth";
        mini.classList.toggle("is-pixelated", isPixel);
        drawRgbaToCanvas(mini, rgba, slot.width, slot.height, { pixelated: isPixel, backdrop: "none" });
      } else {
        const mctx = mini.getContext("2d");
        mctx.fillStyle = "rgb(133 126 116)";
        mctx.font = "600 13px ui-monospace, monospace";
        mctx.textAlign = "center";
        mctx.textBaseline = "middle";
        mctx.fillText(`#${i + 1}`, 64, 64);
      }

      const cap = dom.createElement("span");
      cap.className = "im-slot-label";
      cap.textContent = slot ? `#${i + 1} · s${slot.seed}` : `Slot ${i + 1}`;

      btn.append(mini, cap);
      btn.addEventListener("click", () => {
        state.activeSlot = i;
        renderContactSheet();
        schedulePaint();
        syncControls();
      });
      frag.append(btn);
    }

    contactSheetGrid.replaceChildren(frag);
    contactMeta.textContent =
      populated > 0
        ? `${populated}/${VARIATION_COUNT} variations ready · Active #${state.activeSlot + 1}`
        : "Select any slot to inspect or export";
  }

  function syncPromptMeta() {
    const composed = getEffectivePrompt();
    const wordEst = composed ? composed.split(/\s+/).filter(Boolean).length : 0;
    const isMini = state.engine === "minit2i";
    tokenBadge.textContent = isMini ? `T5 · ~${wordEst}w / 256t` : `CLIP · ~${wordEst}w / 24t`;
    tokenBadge.dataset.tone = composed.length > 0 ? "accent" : "";
    composedPromptPreview.textContent = composed
      ? `Effective prompt: ${composed}`
      : "Effective prompt: (enter a subject above)";
    const activeCount = state.styleIds.size + (isMini ? state.negativeIds.size : 0);
    chipsMeta.textContent = `${activeCount} active`;
  }

  function syncControls() {
    const isMini = state.engine === "minit2i";
    const slot = getActiveSlot();
    const hasOutput = Boolean(slot && slot.rawRgba);

    for (const btn of engineGroup.querySelectorAll("button[data-engine]")) {
      btn.setAttribute("aria-pressed", btn.dataset.engine === state.engine ? "true" : "false");
      btn.disabled = state.busy;
    }
    for (const btn of backdropGroup.querySelectorAll("button[data-backdrop]")) {
      btn.setAttribute("aria-pressed", btn.dataset.backdrop === state.backdrop ? "true" : "false");
    }
    for (const btn of renderModeGroup.querySelectorAll("button[data-render]")) {
      btn.setAttribute("aria-pressed", btn.dataset.render === state.renderMode ? "true" : "false");
    }

    tesseraSamplerGroup.hidden = isMini;
    miniT2ISamplerGroup.hidden = !isMini;
    gridToggleBtn.setAttribute("aria-pressed", state.showGrid ? "true" : "false");
    seedLockBtn.setAttribute("aria-pressed", state.seedLocked ? "true" : "false");
    seedLockBtn.textContent = state.seedLocked ? "Seed Locked" : "Lock Seed";
    rollSeedBtn.disabled = state.busy || state.seedLocked;

    stepsOut.textContent = String(state.steps);
    guidanceOut.textContent = state.guidance.toFixed(1);
    tempOut.textContent = state.choiceTemperature.toFixed(1);
    noiseScaleOut.textContent = state.noiseScale.toFixed(2);
    cutoutThresholdOut.textContent = state.cutoutThreshold.toFixed(2);
    outlinePxOut.textContent = `${state.outlinePx} px`;

    samplerMeta.textContent = isMini
      ? `Mean-Flow 4 steps · CFG 12 · σ ${state.noiseScale.toFixed(2)}`
      : `Masked Diffusion · ${state.steps} steps · CFG ${state.guidance.toFixed(1)}`;

    if (state.busy) {
      generateBtn.disabled = true;
      generate4UpBtn.disabled = true;
      generateBtn.textContent = state.busyLabel || "Generating…";
      cancelBtn.hidden = false;
    } else {
      generateBtn.disabled = false;
      generate4UpBtn.disabled = false;
      cancelBtn.hidden = true;
      if (isMini) {
        generateBtn.textContent = state.ready.minit2i
          ? "Imagine 512×512"
          : `Download & Imagine (~${MINIT2I_SIZE_MB.toFixed(0)} MB)`;
        generate4UpBtn.textContent = "4-Up Sheet";
      } else {
        const defaultCount = state.hasWebGpu === false ? 1 : 4;
        generateBtn.textContent = state.ready.tessera
          ? defaultCount === 4
            ? "Paint 4 Emojis"
            : "Paint Emoji (CPU)"
          : `Download & Paint Emoji (~${TESSERA_SIZE_MB.toFixed(1)} MB)`;
        generate4UpBtn.textContent = "4-Up Sheet";
      }
    }

    quickCutoutBtn.disabled = state.busy || !hasOutput;
    applyCutoutBtn.disabled = state.busy || !hasOutput;
    applyCutoutBtn.textContent = state.ready.u2netp
      ? "1-Click Cutout"
      : `Cutout (~${U2NETP_SIZE_MB} MB)`;
    restoreRawBtn.disabled = state.busy || !slot?.cutoutRgba;
    openExportBtn.disabled = state.busy || !hasOutput;

    cutoutMeta.textContent = slot?.cutoutRgba
      ? `Cutout active · ${state.outlinePx}px rim`
      : state.ready.u2netp
        ? "U-2-Netp ready"
        : `${U2NETP_SIZE_MB} MB CPU WASM`;
  }

  // ── Core Generation Pipelines (Tessera 16x16 + MiniT2I 512x512) ────────────

  async function ensureTesseraReady() {
    if (state.ready.tessera && tesseraClient.ready) return;
    if (tesseraLoader) {
      await tesseraLoader.triggerPrimaryAction();
    } else {
      await tesseraClient.load();
    }
    if (!state.ready.tessera) {
      throw new Error("Tessera-small ONNX did not finish loading.");
    }
  }

  async function ensureMiniT2IReady() {
    if (state.ready.minit2i && minit2iClient.ready) return;
    if (minit2iLoader) {
      await minit2iLoader.triggerPrimaryAction();
    } else {
      await minit2iClient.load();
    }
    if (!state.ready.minit2i) {
      throw new Error("MiniT2I-B-16-MF did not finish loading.");
    }
  }

  async function ensureU2NetReady() {
    if (state.ready.u2netp && u2netClient.ready) return;
    if (u2netLoader) {
      await u2netLoader.triggerPrimaryAction();
    } else {
      await u2netClient.load();
    }
    if (!state.ready.u2netp) {
      throw new Error("U-2-Netp did not finish loading.");
    }
  }

  async function runGeneration({ forceFourUp = false } = {}) {
    if (state.busy) return;
    const composed = getEffectivePrompt();
    if (!composed) {
      setStatus("Enter a prompt or pick one of the presets before generating.", "err");
      promptInput.focus();
      return;
    }

    const runEngine = state.engine;
    const count =
      runEngine === "minit2i"
        ? forceFourUp
          ? 4
          : 1
        : forceFourUp
          ? 4
          : state.hasWebGpu === false
            ? 1
            : 4;

    state.busy = true;
    state.busyLabel = runEngine === "minit2i" ? "Loading MiniT2I…" : "Loading Tessera…";
    state.streamingText = "Preparing model…";
    setProgress(4, true);
    syncControls();

    try {
      if (runEngine === "tessera") {
        setStatus(
          state.ready.tessera
            ? `Painting ${count} emoji variation${count > 1 ? "s" : ""} for "${composed}"…`
            : `Downloading Tessera-small ONNX (~${TESSERA_SIZE_MB.toFixed(1)} MB) into OPFS…`,
        );
        await ensureTesseraReady();
        state.busyLabel = `Painting ${count}…`;
        syncControls();

        tesseraClient.onStream = (ev) => {
          if (ev.type !== "step" || !Array.isArray(ev.sprites)) return;
          const pct = Math.round((ev.step / Math.max(ev.totalSteps, 1)) * 100);
          setProgress(pct, true);
          state.streamingText = `Step ${ev.step}/${ev.totalSteps}…`;
          for (let i = 0; i < ev.sprites.length && i < VARIATION_COUNT; i++) {
            const s = ev.sprites[i];
            state.slots[i] = {
              engine: "tessera",
              prompt: composed,
              basePrompt: promptInput.value.trim(),
              seed: s.seed,
              width: s.width,
              height: s.height,
              rawRgba: new Uint8ClampedArray(s.rgba),
              cutoutRgba: null,
              saliency320: null,
            };
          }
          if (state.activeSlot >= ev.sprites.length) state.activeSlot = 0;
          renderContactSheet();
          schedulePaint();
        };

        const res = await tesseraClient.request({
          type: "generate",
          prompt: composed,
          count,
          seed: state.seed,
          steps: state.steps,
          guidance: state.guidance,
          choiceTemperature: state.choiceTemperature,
        });
        tesseraClient.onStream = null;

        for (let i = 0; i < res.sprites.length && i < VARIATION_COUNT; i++) {
          const s = res.sprites[i];
          state.slots[i] = {
            engine: "tessera",
            prompt: composed,
            basePrompt: promptInput.value.trim(),
            seed: s.seed,
            width: s.width,
            height: s.height,
            rawRgba: new Uint8ClampedArray(s.rgba),
            cutoutRgba: null,
            saliency320: null,
            filledPixels: s.filledPixels,
            uniqueColors: s.uniqueColors,
          };
        }
        state.activeSlot = 0;
        state.diagnostics.tesseraMs = res.inferMs;
        state.diagnostics.tesseraDevice = res.device;
        state.diagnostics.tesseraSelfTest = res.selfTest || state.diagnostics.tesseraSelfTest;
        state.diagnostics.nanCount = res.nanCount || 0;
        if (res.storageSource) state.diagnostics.storageSource = res.storageSource;
        diagTessera.textContent = `${res.inferMs} ms · ${res.device.toUpperCase()} (${count}×)`;
        setStatus(
          `Painted ${res.sprites.length} crisp 16×16 emoji${res.sprites.length > 1 ? "s" : ""} in ${(res.inferMs / 1000).toFixed(2)} s on ${res.device.toUpperCase()} (0 NaN). Click any variation or Export….`,
          "ok",
        );
      } else {
        setStatus(
          state.ready.minit2i
            ? `Generating ${count} × 512×512 visual${count > 1 ? "s" : ""} via MiniT2I-B-16-MF…`
            : `Downloading MiniT2I-B-16-MF Compact (~${MINIT2I_SIZE_MB.toFixed(1)} MB) into OPFS…`,
        );
        await ensureMiniT2IReady();
        state.busyLabel = count > 1 ? "Painting 4-Up…" : "Painting 512²…";
        syncControls();

        minit2iClient.onStream = (ev) => {
          if (ev.type !== "tile" || !ev.rgba) return;
          const pct = Math.round(((ev.index + 1) / Math.max(ev.total, 1)) * 100);
          setProgress(pct, true);
          state.streamingText = `Tile ${ev.index + 1}/${ev.total} (${ev.runMs} ms)…`;
          state.slots[ev.index] = {
            engine: "minit2i",
            prompt: composed,
            basePrompt: promptInput.value.trim(),
            seed: ev.seed,
            width: ev.width,
            height: ev.height,
            rawRgba: new Uint8ClampedArray(ev.rgba),
            cutoutRgba: null,
            saliency320: null,
          };
          state.activeSlot = ev.index;
          renderContactSheet();
          schedulePaint();
        };

        const res = await minit2iClient.request({
          type: "generate",
          prompt: composed,
          count,
          seed: state.seed,
          noiseScale: state.noiseScale,
        });
        minit2iClient.onStream = null;

        for (let i = 0; i < res.sprites.length && i < VARIATION_COUNT; i++) {
          const s = res.sprites[i];
          const targetIdx = count === 1 ? state.activeSlot : i;
          state.slots[targetIdx] = {
            engine: "minit2i",
            prompt: composed,
            basePrompt: promptInput.value.trim(),
            seed: s.seed,
            width: s.width,
            height: s.height,
            rawRgba: new Uint8ClampedArray(s.rgba),
            cutoutRgba: null,
            saliency320: null,
            runMs: s.runMs,
          };
        }
        if (count > 1) state.activeSlot = 0;
        state.diagnostics.minit2iMs = res.inferMs;
        state.diagnostics.minit2iDevice = res.device;
        state.diagnostics.nanCount = res.nanCount || 0;
        if (res.storageSource) state.diagnostics.storageSource = res.storageSource;
        diagMiniT2i.textContent = `${res.inferMs} ms · ${res.device.toUpperCase()} (${count}×)`;
        setStatus(
          `Generated ${res.sprites.length} × 512×512 visual${res.sprites.length > 1 ? "s" : ""} in ${(res.inferMs / 1000).toFixed(2)} s on ${res.device.toUpperCase()} (0 NaN). Try 1-Click Cutout for a transparent die-cut sticker.`,
          "ok",
        );
      }
    } catch (err) {
      tesseraClient.onStream = null;
      minit2iClient.onStream = null;
      if (isDisposedError(err)) {
        setStatus("Generation stopped cleanly.", "");
      } else {
        setStatus(`Generation failed: ${String(err?.message || err)}`, "err");
      }
    } finally {
      state.busy = false;
      state.busyLabel = "";
      state.streamingText = "";
      setProgress(0, false);
      renderContactSheet();
      schedulePaint();
      syncControls();
    }
  }

  // ── Stage 2: 1-Click U-2-Netp Transparent Sticker Cutout ───────────────────

  function reapplySlotCutout(slot) {
    if (!slot || !slot.saliency320 || !slot.rawRgba) return;
    const matted = applyU2NetCutout(slot.rawRgba, slot.width, slot.height, slot.saliency320, {
      maskSide: U2NETP_INPUT_SIZE,
      threshold: state.cutoutThreshold,
      feather: 0.08,
      outlinePx: state.outlinePx,
      outlineRgb: [255, 255, 255],
    });
    slot.cutoutRgba = matted.rgba;
    slot.cutoutRatio = matted.foregroundRatio;
  }

  async function runStickerCutout() {
    const slot = getActiveSlot();
    if (state.busy || !slot || !slot.rawRgba) return;

    state.busy = true;
    state.busyLabel = "Running U-2-Netp…";
    state.streamingText = "Extracting sticker mask…";
    setProgress(25, true);
    syncControls();

    try {
      setStatus(
        state.ready.u2netp
          ? "Extracting transparent sticker cutout with U-2-Netp…"
          : `Downloading U-2-Netp (${U2NETP_SIZE_MB} MB CPU WASM) for transparent sticker cutout…`,
      );
      await ensureU2NetReady();

      // Prepare 320x320 RGB input canvas for U-2-Netp
      const inCanvas = dom.createElement("canvas");
      inCanvas.width = U2NETP_INPUT_SIZE;
      inCanvas.height = U2NETP_INPUT_SIZE;
      const inCtx = inCanvas.getContext("2d", { willReadFrequently: true });
      inCtx.fillStyle = "rgb(255 255 255)";
      inCtx.fillRect(0, 0, U2NETP_INPUT_SIZE, U2NETP_INPUT_SIZE);
      const srcCanvas = dom.createElement("canvas");
      srcCanvas.width = slot.width;
      srcCanvas.height = slot.height;
      srcCanvas
        .getContext("2d")
        .putImageData(new ImageData(new Uint8ClampedArray(slot.rawRgba), slot.width, slot.height), 0, 0);
      inCtx.imageSmoothingEnabled = slot.width > 32;
      inCtx.drawImage(srcCanvas, 0, 0, U2NETP_INPUT_SIZE, U2NETP_INPUT_SIZE);
      const rgba320 = inCtx.getImageData(0, 0, U2NETP_INPUT_SIZE, U2NETP_INPUT_SIZE).data;
      const transferBuf = new Uint8ClampedArray(rgba320);

      setProgress(65, true);
      const res = await u2netClient.request(
        {
          type: "segment",
          rgba: transferBuf,
          width: U2NETP_INPUT_SIZE,
          height: U2NETP_INPUT_SIZE,
          includeStages: false,
        },
        [transferBuf.buffer],
      );

      if (res.nanCount > 0) {
        throw new Error(`U-2-Netp returned ${res.nanCount} NaN saliency values.`);
      }

      slot.saliency320 = res.mask instanceof Float32Array ? res.mask : new Float32Array(res.mask);
      reapplySlotCutout(slot);
      state.diagnostics.u2netMs = res.inferMs;
      state.diagnostics.nanCount = Math.max(state.diagnostics.nanCount, res.nanCount || 0);
      diagU2net.textContent = `${res.inferMs} ms · CPU WASM`;
      setStatus(
        `Transparent sticker cutout applied in ${res.inferMs} ms (U-2-Netp, ${Math.round((slot.cutoutRatio || 0) * 100)}% foreground, ${state.outlinePx}px die-cut rim, 0 NaN).`,
        "ok",
      );
    } catch (err) {
      if (!isDisposedError(err)) {
        setStatus(`Sticker cutout failed: ${String(err?.message || err)}`, "err");
      }
    } finally {
      state.busy = false;
      state.busyLabel = "";
      state.streamingText = "";
      setProgress(0, false);
      renderContactSheet();
      schedulePaint();
      syncControls();
    }
  }

  // ── Local Image Upload / Drag-Drop / Paste / PWA file_handlers ─────────────

  async function loadLocalImageFile(file) {
    if (!file) return;
    if (file.size > MAX_UPLOAD_BYTES) {
      setStatus("Image exceeds the 20 MB browser safety limit. Choose a smaller image.", "err");
      return;
    }
    const isImg =
      (file.type && file.type.startsWith("image/")) ||
      /\.(png|jpe?g|webp|avif|bmp)$/i.test(file.name || "");
    if (!isImg) {
      setStatus("Please pick a valid local image file (PNG, JPEG, WebP, or AVIF).", "err");
      return;
    }
    const url = URL.createObjectURL(file);
    try {
      const img = await loadImageElement(url);
      const side = MINIT2I_SIZE;
      const off = dom.createElement("canvas");
      off.width = side;
      off.height = side;
      const ctx = off.getContext("2d", { willReadFrequently: true });
      const nw = img.naturalWidth || img.width;
      const nh = img.naturalHeight || img.height;
      const scale = Math.min(side / nw, side / nh);
      const dw = Math.round(nw * scale);
      const dh = Math.round(nh * scale);
      ctx.drawImage(img, Math.round((side - dw) / 2), Math.round((side - dh) / 2), dw, dh);
      const rgba = ctx.getImageData(0, 0, side, side).data;
      state.slots[state.activeSlot] = {
        engine: "upload",
        prompt: file.name || "local-image",
        basePrompt: file.name || "local-image",
        seed: state.seed,
        width: side,
        height: side,
        rawRgba: new Uint8ClampedArray(rgba),
        cutoutRgba: null,
        saliency320: null,
      };
      renderContactSheet();
      schedulePaint();
      syncControls();
      setStatus(
        `Loaded local image "${file.name}" (${nw}×${nh}, zero bytes uploaded). Click 1-Click Cutout or Export….`,
        "ok",
      );
    } catch (err) {
      setStatus(`Could not decode local image: ${String(err?.message || err)}`, "err");
    } finally {
      URL.revokeObjectURL(url);
    }
  }

  // ── Multi-Format Export Modal (.png, .webp, .ico, .svg, 4-Up Sheet, .json) ─

  function buildExportCanvas(slot, targetSize) {
    const rgba = getActiveRgba(slot);
    const out = dom.createElement("canvas");
    out.width = targetSize;
    out.height = targetSize;
    const isPixel = slot.width <= 32 && state.renderMode !== "smooth";
    if (isPixel && targetSize % slot.width === 0) {
      const scaled = resizeRgbaNearest(rgba, slot.width, slot.height, targetSize, targetSize);
      out.getContext("2d").putImageData(new ImageData(scaled, targetSize, targetSize), 0, 0);
    } else {
      drawRgbaToCanvas(out, rgba, slot.width, slot.height, { pixelated: isPixel, backdrop: "none" });
    }
    return out;
  }

  function buildCurrentRecipeString() {
    const slot = getActiveSlot();
    const populatedCount = state.slots.filter(Boolean).length;
    const activeEngine = slot?.engine === "minit2i" || slot?.engine === "tessera" ? slot.engine : state.engine;
    const inferMs = activeEngine === "minit2i" ? state.diagnostics.minit2iMs : state.diagnostics.tesseraMs;
    const device = activeEngine === "minit2i" ? state.diagnostics.minit2iDevice : state.diagnostics.tesseraDevice;
    return buildGenerationRecipeJson({
      engine: activeEngine,
      basePrompt: slot?.basePrompt || promptInput.value.trim(),
      composedPrompt: slot?.prompt || getEffectivePrompt(),
      styleIds: [...state.styleIds],
      negativeIds: [...state.negativeIds],
      seed: slot?.seed ?? state.seed,
      steps: state.steps,
      guidance: state.guidance,
      choiceTemperature: state.choiceTemperature,
      noiseScale: state.noiseScale,
      renderMode: state.renderMode,
      exportSize: state.exportSize,
      cutoutApplied: Boolean(slot?.cutoutRgba),
      cutoutThreshold: state.cutoutThreshold,
      outlinePx: state.outlinePx,
      slotIndex: state.activeSlot,
      slotCount: Math.max(populatedCount, 1),
      diagnostics: {
        device: device || (state.hasWebGpu ? "webgpu" : "wasm"),
        inferMs,
        cutoutMs: state.diagnostics.u2netMs,
        nanCount: state.diagnostics.nanCount,
        storageSource: state.diagnostics.storageSource,
      },
    });
  }

  function refreshExportDialog() {
    const slot = getActiveSlot();
    if (!slot) return;
    const rgba = getActiveRgba(slot);
    const isPixel = slot.width <= 32 && state.renderMode !== "smooth";
    exportPreviewCanvas.classList.toggle("is-pixelated", isPixel);
    drawRgbaToCanvas(exportPreviewCanvas, rgba, slot.width, slot.height, {
      pixelated: isPixel,
      backdrop: "none",
    });
    const filledCount = state.slots.filter(Boolean).length;
    exportPreviewMeta.textContent = `${state.exportSize}×${state.exportSize} · ${slot.cutoutRgba || slot.engine === "tessera" ? "RGBA transparent" : "RGB opaque"}`;
    downloadSvgBtn.disabled = slot.width > 32;
    downloadSheetBtn.disabled = filledCount < 2;
    recipePreviewCode.textContent = buildCurrentRecipeString();
  }

  // ── Event Wiring ───────────────────────────────────────────────────────────

  engineGroup.addEventListener("click", (e) => {
    const btn = e.target.closest("button[data-engine]");
    if (!btn || state.busy) return;
    const nextEngine = btn.dataset.engine;
    if (nextEngine === state.engine) return;
    const prevPreset = getPresetById(state.presetId);
    const curText = promptInput.value.trim();
    const matchesPrevPreset =
      curText === prevPreset.tesseraPrompt || curText === prevPreset.miniT2IPrompt;
    state.engine = nextEngine;
    if (matchesPrevPreset) {
      promptInput.value =
        nextEngine === "minit2i" ? prevPreset.miniT2IPrompt : prevPreset.tesseraPrompt;
    }
    syncPromptMeta();
    syncControls();
    schedulePaint();
  });

  promptInput.addEventListener("input", () => {
    syncPromptMeta();
  });
  promptInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !state.busy) {
      e.preventDefault();
      void runGeneration({ forceFourUp: false });
    }
  });

  generateBtn.addEventListener("click", () => void runGeneration({ forceFourUp: false }));
  generate4UpBtn.addEventListener("click", () => void runGeneration({ forceFourUp: true }));
  cancelBtn.addEventListener("click", () => {
    tesseraClient.cancel();
    minit2iClient.cancel();
    setStatus("Stopping active generation…");
  });

  backdropGroup.addEventListener("click", (e) => {
    const btn = e.target.closest("button[data-backdrop]");
    if (!btn) return;
    state.backdrop = btn.dataset.backdrop;
    syncControls();
    schedulePaint();
  });

  gridToggleBtn.addEventListener("click", () => {
    state.showGrid = !state.showGrid;
    syncControls();
    schedulePaint();
  });

  seedInput.addEventListener("change", () => {
    state.seed = clamp(Math.round(Number(seedInput.value)), 0, 999999);
    seedInput.value = String(state.seed);
    schedulePaint();
  });

  seedLockBtn.addEventListener("click", () => {
    state.seedLocked = !state.seedLocked;
    syncControls();
  });

  rollSeedBtn.addEventListener("click", () => {
    if (state.seedLocked) return;
    state.seed = Math.floor(Math.random() * 999999);
    seedInput.value = String(state.seed);
    schedulePaint();
  });

  stepsInput.addEventListener("input", () => {
    state.steps = clamp(Math.round(Number(stepsInput.value)), 6, 24);
    syncControls();
  });

  guidanceInput.addEventListener("input", () => {
    state.guidance = clamp(Number(guidanceInput.value) / 10, 1.0, 6.0);
    syncControls();
  });

  tempInput.addEventListener("input", () => {
    state.choiceTemperature = clamp(Number(tempInput.value) / 10, 0.5, 3.0);
    syncControls();
  });

  noiseScaleInput.addEventListener("input", () => {
    state.noiseScale = clamp(Number(noiseScaleInput.value) / 100, 1.5, 2.5);
    syncControls();
  });

  renderModeGroup.addEventListener("click", (e) => {
    const btn = e.target.closest("button[data-render]");
    if (!btn) return;
    state.renderMode = btn.dataset.render;
    syncControls();
    renderContactSheet();
    schedulePaint();
  });

  quickCutoutBtn.addEventListener("click", () => void runStickerCutout());
  applyCutoutBtn.addEventListener("click", () => void runStickerCutout());

  restoreRawBtn.addEventListener("click", () => {
    const slot = getActiveSlot();
    if (!slot || !slot.cutoutRgba) return;
    slot.cutoutRgba = null;
    renderContactSheet();
    schedulePaint();
    syncControls();
    setStatus("Restored original full-frame output.");
  });

  cutoutThresholdInput.addEventListener("input", () => {
    state.cutoutThreshold = clamp(Number(cutoutThresholdInput.value) / 100, 0.2, 0.8);
    const slot = getActiveSlot();
    if (slot?.saliency320 && slot.cutoutRgba) {
      reapplySlotCutout(slot);
      renderContactSheet();
      schedulePaint();
    }
    syncControls();
  });

  outlinePxInput.addEventListener("input", () => {
    state.outlinePx = clamp(Math.round(Number(outlinePxInput.value)), 0, 16);
    const slot = getActiveSlot();
    if (slot?.saliency320 && slot.cutoutRgba) {
      reapplySlotCutout(slot);
      renderContactSheet();
      schedulePaint();
    }
    syncControls();
  });

  // Declarative Export Modal + Progressive Invoker Fallback
  openExportBtn.addEventListener("click", () => {
    if (!getActiveSlot()) return;
    refreshExportDialog();
    if (!exportDialog.open && typeof exportDialog.showModal === "function") {
      exportDialog.showModal();
    }
  });
  exportDialogCloseBtn.addEventListener("click", () => {
    if (exportDialog.open) exportDialog.close();
  });
  exportDialogDoneBtn.addEventListener("click", () => {
    if (exportDialog.open) exportDialog.close();
  });
  exportDialog.addEventListener("click", (e) => {
    if (e.target === exportDialog && exportDialog.open) exportDialog.close();
  });
  exportSizeSelect.addEventListener("change", () => {
    state.exportSize = clamp(Number(exportSizeSelect.value), 128, 512);
    refreshExportDialog();
  });

  downloadPngBtn.addEventListener("click", async () => {
    const slot = getActiveSlot();
    if (!slot) return;
    await yieldToMain();
    const outCanvas = buildExportCanvas(slot, state.exportSize);
    const blob = await canvasToBlob(outCanvas, "image/png");
    const slug = slugifyFilename(slot.basePrompt || promptInput.value);
    triggerBlobDownload(blob, `${slug}-${state.exportSize}px-s${slot.seed}.png`, dom);
    setStatus(`Exported ${state.exportSize}×${state.exportSize} .png (${(blob.size / 1024).toFixed(1)} KB).`, "ok");
  });

  downloadWebpBtn.addEventListener("click", async () => {
    const slot = getActiveSlot();
    if (!slot) return;
    await yieldToMain();
    const outCanvas = buildExportCanvas(slot, state.exportSize);
    const blob = await canvasToBlob(outCanvas, "image/webp", 0.92);
    const slug = slugifyFilename(slot.basePrompt || promptInput.value);
    triggerBlobDownload(blob, `${slug}-${state.exportSize}px-s${slot.seed}.webp`, dom);
    setStatus(`Exported ${state.exportSize}×${state.exportSize} .webp (${(blob.size / 1024).toFixed(1)} KB).`, "ok");
  });

  downloadIcoBtn.addEventListener("click", async () => {
    const slot = getActiveSlot();
    if (!slot) return;
    await yieldToMain();
    const frames = [];
    for (const sz of [16, 32, 48]) {
      const c = buildExportCanvas(slot, sz);
      const blob = await canvasToBlob(c, "image/png");
      frames.push({ size: sz, bytes: new Uint8Array(await blob.arrayBuffer()) });
      await yieldToMain();
    }
    const ico = buildFaviconIcoBytes(frames);
    const slug = slugifyFilename(slot.basePrompt || promptInput.value);
    triggerBlobDownload(new Blob([ico], { type: "image/x-icon" }), `${slug}-favicon.ico`, dom);
    setStatus(`Exported multi-size 16+32+48 px favicon .ico (${(ico.byteLength / 1024).toFixed(1)} KB).`, "ok");
  });

  downloadSvgBtn.addEventListener("click", () => {
    const slot = getActiveSlot();
    if (!slot || slot.width > 32) return;
    const rgba = getActiveRgba(slot);
    const svg = buildCrispPixelSvg(rgba, slot.width, slot.height, {
      scale: Math.max(1, Math.round(state.exportSize / slot.width)),
      title: slot.basePrompt || "Imagine Studio Emoji",
    });
    const slug = slugifyFilename(slot.basePrompt || promptInput.value);
    triggerBlobDownload(new Blob([svg], { type: "image/svg+xml;charset=utf-8" }), `${slug}-pixel-decal.svg`, dom);
    setStatus("Exported run-length vectorized crisp pixel .svg decal.", "ok");
  });

  downloadSheetBtn.addEventListener("click", async () => {
    const filled = state.slots.filter(Boolean);
    if (filled.length < 2) return;
    await yieldToMain();
    const layout = computeContactSheetLayout(filled.length, 256);
    const sheet = dom.createElement("canvas");
    sheet.width = layout.width;
    sheet.height = layout.height;
    const ctx = sheet.getContext("2d");
    ctx.fillStyle = "rgb(249 248 244)";
    ctx.fillRect(0, 0, layout.width, layout.height);
    ctx.fillStyle = "rgb(25 24 22)";
    ctx.font = "600 15px Georgia, serif";
    ctx.fillText(`Imagine Studio · ${filled[0].basePrompt || promptInput.value.trim()}`, 20, 28);

    for (let i = 0; i < filled.length; i++) {
      const slot = filled[i];
      const box = layout.slots[i];
      const tile = buildExportCanvas(slot, box.size);
      ctx.fillStyle = "rgb(242 239 232)";
      ctx.fillRect(box.x, box.y, box.size, box.size);
      ctx.drawImage(tile, box.x, box.y, box.size, box.size);
      ctx.strokeStyle = "rgb(226 221 211)";
      ctx.strokeRect(box.x + 0.5, box.y + 0.5, box.size - 1, box.size - 1);
      await yieldToMain();
    }

    const blob = await canvasToBlob(sheet, "image/png");
    const slug = slugifyFilename(filled[0].basePrompt || promptInput.value);
    triggerBlobDownload(blob, `${slug}-4up-contact-sheet.png`, dom);
    setStatus(`Exported ${filled.length}-up contact sheet .png (${(blob.size / 1024).toFixed(1)} KB).`, "ok");
  });

  downloadRecipeBtn.addEventListener("click", () => {
    const jsonText = buildCurrentRecipeString();
    const slot = getActiveSlot();
    const slug = slugifyFilename(slot?.basePrompt || promptInput.value);
    triggerBlobDownload(new Blob([jsonText], { type: "application/json;charset=utf-8" }), `${slug}-recipe.json`, dom);
    setStatus("Downloaded reproducible Imagine Studio recipe .json.", "ok");
  });

  copyRecipeBtn.addEventListener("click", async () => {
    const jsonText = buildCurrentRecipeString();
    if (!navigator.clipboard?.writeText) {
      setStatus("Clipboard text write unavailable — use Recipe .json download instead.", "err");
      return;
    }
    try {
      await navigator.clipboard.writeText(jsonText);
      setStatus("Copied reproducible generation recipe JSON to clipboard.", "ok");
    } catch (err) {
      setStatus(`Clipboard copy failed (${String(err?.message || err)}) — use Recipe .json.`, "err");
    }
  });

  // Upload / Drag-Drop / Paste / PWA file_handlers
  let dragDepth = 0;
  const clearDropHover = () => {
    dragDepth = 0;
    delete workspaceFrame.dataset.dropHover;
  };
  imageFileInput.addEventListener("change", () => {
    clearDropHover();
    const file = imageFileInput.files?.[0];
    if (file) void loadLocalImageFile(file);
    imageFileInput.value = "";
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
    if (file) void loadLocalImageFile(file);
  });
  globalThis.addEventListener("paste", (e) => {
    const item = Array.from(e.clipboardData?.items || []).find(
      (it) => it.kind === "file" && it.type.startsWith("image/"),
    );
    const file = item?.getAsFile?.();
    if (file) {
      e.preventDefault();
      void loadLocalImageFile(file);
    }
  });
  if (globalThis.launchQueue?.setConsumer) {
    globalThis.launchQueue.setConsumer(async (launchParams) => {
      const handle = launchParams?.files?.[0];
      if (!handle) return;
      try {
        const file = await handle.getFile();
        await loadLocalImageFile(file);
      } catch (err) {
        setStatus(`Could not open launched image: ${String(err?.message || err)}`, "err");
      }
    });
  }

  // ── Shared createModelLoader + createModelPack({ tuckIndividual: true }) ───

  tesseraLoader = createModelLoader({
    mount: $("loader-tessera"),
    group: false,
    label: "Stage 1A · Tessera-small ONNX",
    model: {
      modelId: "cfahlgren1/tessera-small-onnx",
      runtime: TESSERA_RUNTIME,
      dtype: TESSERA_DTYPE,
      sizeMB: TESSERA_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => tesseraClient.load(onProgress),
    onReady: (info) => {
      state.ready.tessera = true;
      if (info?.device) state.diagnostics.tesseraDevice = info.device;
      if (info?.storageSource) state.diagnostics.storageSource = info.storageSource;
      if (info?.selfTest) state.diagnostics.tesseraSelfTest = info.selfTest;
      if (!state.busy && !getActiveSlot()) {
        setStatus(
          `Tessera-small ONNX ready locally on ${(info?.device || "wasm").toUpperCase()} (${state.diagnostics.storageSource}). Click Paint to generate emojis.`,
          "ok",
        );
      }
      syncControls();
      schedulePaint();
    },
    onError: (err) => {
      state.ready.tessera = false;
      setStatus(`Tessera load error: ${String(err?.message || err)}`, "err");
      syncControls();
    },
    dispose: async (_inst, reason) => {
      await tesseraClient.dispose(reason || "Tessera released from memory");
      if (
        typeof deleteOpfsEntries === "function" &&
        (reason === "Cached model cleared" || reason === "Model update requested")
      ) {
        await deleteOpfsEntries(TESSERA_URLS).catch(() => {});
      }
    },
    onDispose: () => {
      state.ready.tessera = false;
      syncControls();
    },
  });

  u2netLoader = createModelLoader({
    mount: $("loader-u2netp"),
    group: false,
    label: "Stage 2 · U-2-Netp Cutout",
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

  minit2iLoader = createModelLoader({
    mount: $("loader-minit2i"),
    group: false,
    label: "Stage 1B · MiniT2I-B-16-MF Compact",
    model: {
      modelId: "cfahlgren1/MiniT2I-B-16-MF-compact-webgpu-int8",
      runtime: MINIT2I_RUNTIME,
      dtype: MINIT2I_DTYPE,
      sizeMB: MINIT2I_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => minit2iClient.load(onProgress),
    onReady: (info) => {
      state.ready.minit2i = true;
      if (info?.device) state.diagnostics.minit2iDevice = info.device;
      if (info?.storageSource) state.diagnostics.storageSource = info.storageSource;
      if (!state.busy && state.engine === "minit2i" && !getActiveSlot()) {
        setStatus(
          `MiniT2I-B-16-MF ready locally on ${(info?.device || "webgpu").toUpperCase()} (${state.diagnostics.storageSource}). Click Imagine 512×512.`,
          "ok",
        );
      }
      syncControls();
      schedulePaint();
    },
    onError: (err) => {
      state.ready.minit2i = false;
      setStatus(`MiniT2I load error: ${String(err?.message || err)}`, "err");
      syncControls();
    },
    dispose: async (_inst, reason) => {
      await minit2iClient.dispose(reason || "MiniT2I released from memory");
      if (
        typeof deleteOpfsEntries === "function" &&
        (reason === "Cached model cleared" || reason === "Model update requested")
      ) {
        await deleteOpfsEntries(MINIT2I_URLS).catch(() => {});
      }
    },
    onDispose: () => {
      state.ready.minit2i = false;
      syncControls();
    },
  });

  const packMount = dom.querySelector("[data-model-pack]");
  if (packMount && typeof createModelPack === "function") {
    corePack = createModelPack({
      mount: packMount,
      loaders: [tesseraLoader, u2netLoader],
      title: `Imagine Studio Core Emoji & Cutout Pack (~${CORE_PACK_SIZE_MB.toFixed(1)} MB · 2 Models)`,
      description:
        "OPFS-cached Tessera-small ONNX (117.13 MB, CC BY-NC 4.0) for 16×16 Slack-moji diffusion + U-2-Netp (4.57 MB, Apache-2.0) for 1-click transparent sticker cutout.",
      tuckIndividual: true,
    });
  }

  // Probe WebGPU adapter asynchronously to update honest hardware notice without stalling paint
  (async () => {
    let ok = false;
    try {
      if (globalThis.navigator?.gpu?.requestAdapter) {
        const adapter = await globalThis.navigator.gpu.requestAdapter();
        ok = Boolean(adapter);
      }
    } catch {
      ok = false;
    }
    state.hasWebGpu = ok;
    capBanner.hidden = ok;
    syncControls();
  })();

  // Register WebMCP imperative tools
  const webMcp = registerImagineStudioWebMcpTools({
    getSnapshot: () => ({
      engine: state.engine,
      basePrompt: promptInput.value.trim(),
      composedPrompt: getEffectivePrompt(),
      styleIds: [...state.styleIds],
      negativeIds: [...state.negativeIds],
      seed: state.seed,
      seedLocked: state.seedLocked,
      steps: state.steps,
      guidance: state.guidance,
      choiceTemperature: state.choiceTemperature,
      noiseScale: state.noiseScale,
      activeSlot: state.activeSlot,
      populatedSlots: state.slots.filter(Boolean).length,
      cutoutApplied: Boolean(getActiveSlot()?.cutoutRgba),
      ready: { ...state.ready },
      diagnostics: { ...state.diagnostics },
    }),
    configure: ({ engine, prompt, seed, steps, guidance } = {}) => {
      if (engine === "tessera" || engine === "minit2i") state.engine = engine;
      if (typeof prompt === "string" && prompt.trim()) promptInput.value = prompt.trim();
      if (Number.isFinite(seed)) {
        state.seed = clamp(Math.round(seed), 0, 999999);
        seedInput.value = String(state.seed);
      }
      if (Number.isFinite(steps)) {
        state.steps = clamp(Math.round(steps), 6, 24);
        stepsInput.value = String(state.steps);
      }
      if (Number.isFinite(guidance)) {
        state.guidance = clamp(guidance, 1.0, 6.0);
        guidanceInput.value = String(Math.round(state.guidance * 10));
      }
      syncPromptMeta();
      syncControls();
      schedulePaint();
      return { ok: true, engine: state.engine, prompt: getEffectivePrompt(), seed: state.seed };
    },
    exportRecipe: () => buildCurrentRecipeString(),
  });

  globalThis.addEventListener("pagehide", () => {
    if (rafPaint) globalThis.cancelAnimationFrame(rafPaint);
    webMcp.cleanup();
    shell.destroy?.();
    tesseraClient.terminate();
    minit2iClient.terminate();
    u2netClient.terminate();
  });

  // Initial render
  renderPresetRail();
  renderChips();
  renderContactSheet();
  syncPromptMeta();
  syncControls();
  schedulePaint();

  return {
    state,
    corePack,
    tesseraLoader,
    minit2iLoader,
    u2netLoader,
    runGeneration,
    runStickerCutout,
  };
}
