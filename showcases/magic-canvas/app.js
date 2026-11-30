// Magic Canvas Studio Controller (/showcases/magic-canvas/, standalone PWA: erase.webai.show)
// Chains TWO existing local model workers with ZERO duplicate weights or CDN version pins:
//   Stage 1: ../../models/sam2-segmentation/worker.js    (onnx-community/sam2.1-hiera-tiny-ONNX, ~90 MB fp16)
//   Stage 2: ../../models/lama-image-inpainting/worker.js (Carve/LaMa-ONNX, 208 MB fp32)
//
// Zero DOM access at module top level so Node unit tests can import StageWorkerClient,
// createCamGuard, CameraCaptureController, wirePasteImage, encodeCanvasBlob, isDisposedError,
// registerMagicCanvasWebMcpTools, and WORKER_URLS cleanly.

import {
  buildMaskTintRgba,
  buildWhiteOnBlackMaskRgba,
  canRedo,
  canUndo,
  clampNumber,
  combineMasks,
  compositeInpaintedRegion,
  computeMaskCoverage,
  computeWorkingDimensions,
  createHistoryState,
  dilateMask,
  EXPORT_FORMATS,
  formatByteSize,
  formatMagicCanvasJson,
  getSamplePlateById,
  LAMA_DTYPE,
  LAMA_MODEL_ID,
  LAMA_SIZE_MB,
  MAX_UPLOAD_BYTES,
  MAX_WORKING_SIDE,
  normalizeBoxCoords,
  paintBrushSegment,
  projectClientToImage,
  pushHistoryState,
  resampleMaskNearest,
  SAM2_DTYPE,
  SAM2_MODEL_ID,
  SAM2_SIZE_MB,
  SAMPLE_PLATES,
  stepRedo,
  stepUndo,
  TOTAL_PACK_SIZE_MB,
  validateImageDimensions,
} from "./canvas-core.mjs";

export const WORKER_URLS = Object.freeze({
  stage1: new URL("../../models/sam2-segmentation/worker.js", import.meta.url),
  stage2: new URL("../../models/lama-image-inpainting/worker.js", import.meta.url),
});

export function closeBitmapSafe(bmp) {
  if (bmp && typeof bmp.close === "function") {
    try {
      bmp.close();
    } catch {
      // Ignore already-closed bitmaps.
    }
  }
}

export function closeMessageBitmaps(msg) {
  if (!msg || typeof msg !== "object") return;
  closeBitmapSafe(msg.resultBmp);
  closeBitmapSafe(msg.fillBmp);
  closeBitmapSafe(msg.imageBmp);
  closeBitmapSafe(msg.maskBmp);
  if (Array.isArray(msg.overlays)) {
    for (const bmp of msg.overlays) closeBitmapSafe(bmp);
  }
}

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
    supportsDispose = false,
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
      if (this.worker !== worker) {
        closeMessageBitmaps(e.data);
        return;
      }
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
    this._inFlight = null;
    const waiters = this._loadWaiters;
    this._loadWaiters = [];
    for (const w of waiters) w.reject(err);
    const pending = [...this._pending.values()];
    this._pending.clear();
    for (const p of pending) {
      closeMessageBitmaps(p.payload);
      p.reject(err);
    }
    const queued = this._queue;
    this._queue = [];
    for (const q of queued) {
      closeMessageBitmaps(q.payload);
      q.reject(err);
    }
  }

  _pumpQueue() {
    while (this._inFlight == null && this._queue.length > 0) {
      const job = this._queue.shift();
      if (!this.worker || !this.ready || job.worker !== this.worker) {
        closeMessageBitmaps(job.payload);
        job.reject(makeDisposedError(`${this.label} was released before job started`));
        continue;
      }
      this._inFlight = job.id;
      this._pending.set(job.id, job);
      try {
        job.worker.postMessage(job.payload, job.transfer || []);
        return;
      } catch (err) {
        this._pending.delete(job.id);
        closeMessageBitmaps(job.payload);
        if (this._inFlight === job.id) this._inFlight = null;
        job.reject(err instanceof Error ? err : new Error(String(err)));
      }
    }
  }

  _onMessage(msg, worker) {
    if (!msg || typeof msg !== "object" || this.worker !== worker) {
      closeMessageBitmaps(msg);
      return;
    }
    if (msg.type === "progress") {
      if (this._loading) this.onProgress?.(msg.p);
      return;
    }
    if (msg.type === "ready") {
      this.ready = true;
      this._loading = false;
      this.readyInfo = { ...msg, device: msg.device || "wasm" };
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      for (const w of waiters) w.resolve(this.readyInfo);
      this._pumpQueue();
      return;
    }
    if (this._resultTypes.has(msg.type)) {
      if (msg.id == null) {
        closeMessageBitmaps(msg);
        return;
      }
      const job = this._pending.get(msg.id);
      if (!job) {
        closeMessageBitmaps(msg);
        return;
      }
      this._pending.delete(msg.id);
      if (this._inFlight === msg.id) this._inFlight = null;
      job.resolve(msg);
      this._pumpQueue();
      return;
    }
    if (msg.type === "error") {
      const err = new Error(msg.message || `${this.label} worker error`);
      if (msg.id != null && this._pending.has(msg.id)) {
        const job = this._pending.get(msg.id);
        this._pending.delete(msg.id);
        if (this._inFlight === msg.id) this._inFlight = null;
        job.reject(err);
        this._pumpQueue();
      } else if (!this.ready || this._loadWaiters.length > 0) {
        this.disposeSeq += 1;
        this._teardown(worker, err, { sendDispose: false });
      } else if (this._inFlight != null && this._pending.has(this._inFlight)) {
        const job = this._pending.get(this._inFlight);
        this._pending.delete(this._inFlight);
        this._inFlight = null;
        job.reject(err);
        this._pumpQueue();
      }
    }
  }

  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) {
      return Promise.resolve(this.readyInfo || { device: "wasm" });
    }
    const worker = this._ensureWorker();
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (this._loadWaiters.length === 1 && !this._loading) {
        this._loading = true;
        try {
          worker.postMessage({ type: "load" });
        } catch (err) {
          this.disposeSeq += 1;
          this._teardown(worker, err instanceof Error ? err : new Error(String(err)), {
            sendDispose: false,
          });
        }
      }
    });
  }

  request(type, payload = {}, transfer = []) {
    if (!this.worker || !this.ready) {
      closeMessageBitmaps(payload);
      return Promise.reject(makeDisposedError(`${this.label} is not initialised yet.`));
    }
    const worker = this.worker;
    const id = ++this._id;
    const msg = { ...payload, type, id };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, worker, payload: msg, transfer, resolve, reject });
      this._pumpQueue();
    });
  }

  dispose(reason = "Model released from memory") {
    this.disposeSeq += 1;
    const w = this.worker;
    this._teardown(w, makeDisposedError(reason), { sendDispose: this._supportsDispose });
  }
}

// ── User-Initiated Camera Capture Guard (createCamGuard) ─────────────────────

function stopStreamTracks(stream) {
  if (!stream || typeof stream.getTracks !== "function") return;
  for (const track of stream.getTracks()) {
    try {
      track.stop();
    } catch {
      // Ignore already-stopped tracks.
    }
  }
}

export class CameraCaptureController {
  constructor({ getUserMedia = null } = {}) {
    this._getUserMedia = getUserMedia;
    this.stream = null;
    this.facingMode = "environment";
    this.active = false;
    this._startGen = 0;
  }

  _resolveGetUserMedia() {
    if (typeof this._getUserMedia === "function") return this._getUserMedia;
    const md = typeof navigator !== "undefined" ? navigator.mediaDevices : null;
    if (md && typeof md.getUserMedia === "function") {
      return (constraints) => md.getUserMedia(constraints);
    }
    return null;
  }

  async start({ facingMode = this.facingMode } = {}) {
    this.facingMode = facingMode === "user" ? "user" : "environment";
    this.stop();
    const gen = ++this._startGen;
    const gum = this._resolveGetUserMedia();
    if (!gum) {
      const err = new Error(
        "Camera capture is unavailable in this browser or context (requires HTTPS/localhost).",
      );
      err.code = "UNSUPPORTED";
      throw err;
    }

    let stream;
    try {
      stream = await gum({
        video: {
          facingMode: { ideal: this.facingMode },
          width: { ideal: 1280 },
          height: { ideal: 960 },
        },
        audio: false,
      });
    } catch (err) {
      if (err?.name === "OverconstrainedError" || err?.name === "ConstraintNotSatisfiedError") {
        if (gen !== this._startGen) return null;
        stream = await gum({ video: true, audio: false });
      } else {
        throw err;
      }
    }

    if (gen !== this._startGen) {
      stopStreamTracks(stream);
      return null;
    }

    this.stream = stream;
    this.active = true;
    return stream;
  }

  stop() {
    this._startGen += 1;
    const current = this.stream;
    this.stream = null;
    this.active = false;
    stopStreamTracks(current);
  }

  abort() {
    this.stop();
  }

  static classifyError(err) {
    if (err?.code === "UNSUPPORTED") {
      return {
        state: "unsupported",
        message: "Camera API unavailable here. Upload, paste, or pick a sample plate instead.",
      };
    }
    switch (err?.name) {
      case "NotAllowedError":
      case "PermissionDeniedError":
      case "SecurityError":
        return {
          state: "denied",
          message:
            "Camera permission was denied. Allow camera access in your browser bar and click Enable Camera to retry.",
        };
      case "NotFoundError":
      case "DevicesNotFoundError":
        return {
          state: "unavailable",
          message: "No camera was detected on this device. Upload or paste a photo instead.",
        };
      case "NotReadableError":
      case "TrackStartError":
      case "AbortError":
        return {
          state: "busy",
          message: "Camera is in use by another app or tab. Close it and click Retry.",
        };
      default:
        return {
          state: "error",
          message: String(err?.message || "Could not start the camera."),
        };
    }
  }
}

export function createCamGuard(options = {}) {
  return new CameraCaptureController(options);
}

// ── Clipboard Image Paste Helper ─────────────────────────────────────────────

export function wirePasteImage(
  onFiles,
  {
    isBusy = () => false,
    multiple = false,
    win = typeof window !== "undefined" ? window : null,
    doc = typeof document !== "undefined" ? document : null,
  } = {},
) {
  const target = win && typeof win.addEventListener === "function" ? win : doc;
  if (!target || typeof target.addEventListener !== "function") return () => {};
  const onPaste = (e) => {
    if (e.defaultPrevented || isBusy()) return;
    const active = doc?.activeElement;
    if (
      active &&
      (active.tagName === "INPUT" ||
        active.tagName === "TEXTAREA" ||
        active.tagName === "SELECT" ||
        active.isContentEditable) &&
      active.type !== "file"
    ) {
      return;
    }
    const cd = e.clipboardData;
    if (!cd) return;
    const files = [];
    if (cd.items && cd.items.length) {
      for (const item of cd.items) {
        if (item.kind === "file" && String(item.type || "").startsWith("image/")) {
          const f = item.getAsFile?.();
          if (f) files.push(f);
        }
      }
    }
    if (!files.length && cd.files && cd.files.length) {
      for (const f of cd.files) {
        if (!f.type || f.type.startsWith("image/")) files.push(f);
      }
    }
    if (!files.length) return;
    e.preventDefault();
    onFiles?.(multiple ? files : files.slice(0, 1));
  };
  target.addEventListener("paste", onPaste);
  return () => target.removeEventListener?.("paste", onPaste);
}

// ── Canvas Blob Encoder ──────────────────────────────────────────────────────

export function encodeCanvasBlob(canvas, { mime = "image/png", quality } = {}) {
  return new Promise((resolve, reject) => {
    if (!canvas || typeof canvas.toBlob !== "function") {
      reject(new Error("Canvas export is unavailable."));
      return;
    }
    canvas.toBlob(
      (blob) => {
        if (!blob) {
          reject(new Error(`Failed to encode image as ${mime}.`));
          return;
        }
        const actualMime = blob.type || mime;
        resolve({
          blob,
          requestedMime: mime,
          actualMime,
          supported: actualMime === mime,
          bytes: blob.size,
        });
      },
      mime,
      quality,
    );
  });
}

// ── WebMCP (2-arg registerTool(def, { signal })) ─────────────────────────────

export function registerMagicCanvasWebMcpTools(
  handlers,
  { doc = globalThis.document, nav = globalThis.navigator } = {},
) {
  const modelContext = nav?.modelContext || doc?.modelContext;
  const controller = new AbortController();
  const registered = [];

  if (!modelContext || typeof modelContext.registerTool !== "function") {
    return { supported: false, registered, controller, cleanup: () => controller.abort() };
  }

  const tools = [
    {
      name: "magic_canvas_select_sample",
      description:
        "Switch Magic Canvas to one of the bundled sample plates (sample-river, sample-cats, sample-room).",
      inputSchema: {
        type: "object",
        properties: { sampleId: { type: "string" } },
        required: ["sampleId"],
      },
      execute: async (input = {}) => handlers.selectSample(input.sampleId),
    },
    {
      name: "magic_canvas_segment_point",
      description:
        "Run SAM 2.1 promptable segmentation at normalized coordinates [0,1] with Keep (1) or Exclude (0) label.",
      inputSchema: {
        type: "object",
        properties: {
          x: { type: "number" },
          y: { type: "number" },
          label: { type: "number", enum: [0, 1] },
        },
        required: ["x", "y"],
      },
      execute: async (input = {}) => handlers.segmentPoint(input),
    },
    {
      name: "magic_canvas_erase_selection",
      description:
        "Run Carve/LaMa-ONNX generative inpainting to erase the active mask and push a non-destructive Undo/Redo snapshot.",
      inputSchema: { type: "object", properties: {} },
      execute: async () => handlers.eraseSelection(),
    },
    {
      name: "magic_canvas_get_diagnostics",
      description:
        "Inspect current working dimensions, mask coverage, SAM 2.1 IoU scores, LaMa timing, and Undo/Redo history depth.",
      inputSchema: { type: "object", properties: {} },
      annotations: { readOnlyHint: true },
      execute: () => handlers.getDiagnostics(),
    },
  ];

  for (const def of tools) {
    modelContext.registerTool(def, { signal: controller.signal });
    registered.push(def.name);
  }

  return {
    supported: true,
    registered,
    controller,
    cleanup: () => {
      controller.abort();
      if (typeof modelContext.unregisterTool === "function") {
        for (const name of registered) {
          try {
            modelContext.unregisterTool(name);
          } catch {
            // Ignore unregister errors after AbortSignal cleanup.
          }
        }
      }
    },
  };
}

// ── DOM Utilities ────────────────────────────────────────────────────────────

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v == null || v === false) continue;
    if (k === "class") node.className = v;
    else if (k === "textContent") node.textContent = v;
    else node.setAttribute(k, v === true ? "" : String(v));
  }
  for (const child of children.flat()) {
    if (child == null) continue;
    node.append(typeof child === "string" ? document.createTextNode(child) : child);
  }
  return node;
}

function hasFileTransfer(e) {
  const types = e?.dataTransfer?.types;
  if (!types) return false;
  return Array.from(types).includes("Files");
}

function decodeImageUrl(url) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error("Could not decode image file."));
    img.src = url;
  });
}

// ── Main Studio Initialiser ──────────────────────────────────────────────────

export function initMagicCanvas({ createModelLoader, createModelPack, initStudioBar = null }) {
  const $ = (id) => document.getElementById(id);

  const shell = initStudioBar ? initStudioBar() : { isStandalone: false };
  if (shell?.isStandalone) {
    const back = $("studioBack");
    if (back) back.href = "https://webai.show/showcases/";
  }

  const sampleStripEl = $("sampleStrip");
  const uploadDropLabel = $("uploadDrop");
  const uploadLabelText = $("uploadLabelText");
  const imageFileInput = $("imageFileInput");
  const cameraOpenBtn = $("cameraOpenBtn");

  const workspaceFrame = $("workspaceFrame");
  const viewportBox = $("viewportBox");
  const stageCanvas = $("stageCanvas");
  const wipeDivider = $("wipeDivider");
  const badgeBefore = $("badgeBefore");
  const badgeAfter = $("badgeAfter");
  const wipeBar = $("wipeBar");
  const wipeRange = $("wipeRange");
  const wipeOutput = $("wipeOutput");
  const stageCaption = $("stageCaption");

  const viewTabsEl = $("viewTabs");
  const undoBtn = $("undoBtn");
  const redoBtn = $("redoBtn");
  const resetHistoryBtn = $("resetHistoryBtn");

  const toolGroupEl = $("toolGroup");
  const clearMaskBtn = $("clearMaskBtn");
  const clearPointsBtn = $("clearPointsBtn");
  const candidateRowEl = $("candidateRow");
  const candidateMetaEl = $("candidateMeta");

  const brushSizeInput = $("brushSizeInput");
  const brushSizeOut = $("brushSizeOut");
  const dilationInput = $("dilationInput");
  const dilationOut = $("dilationOut");

  const eraseBtn = $("eraseBtn");
  const reEmbedBtn = $("reEmbedBtn");

  const copyImageBtn = $("copyImageBtn");
  const exportPngBtn = $("exportPngBtn");
  const exportWebpBtn = $("exportWebpBtn");
  const exportJsonBtn = $("exportJsonBtn");
  const exportReadout = $("exportReadout");

  const statusEl = $("studioStatus");
  const studioProgressEl = $("studioProgress");
  const imageMetaPill = $("imageMetaPill");
  const maskLayerSamEl = $("maskLayerSam");
  const maskLayerBrushEl = $("maskLayerBrush");
  const maskLayerDilationEl = $("maskLayerDilation");
  const brushPreviewDot = $("brushPreviewDot");
  const diagEncodeEl = $("diagEncode");
  const diagMaskEl = $("diagMask");
  const diagLamaEl = $("diagLama");
  const diagHistoryEl = $("diagHistory");

  const cameraDialog = $("cameraDialog");
  const cameraCloseBtn = $("cameraCloseBtn");
  const cameraVideo = $("cameraVideo");
  const cameraAlert = $("cameraAlert");
  const cameraStatus = $("cameraStatus");
  const cameraStartBtn = $("cameraStartBtn");
  const cameraFlipBtn = $("cameraFlipBtn");
  const cameraSnapBtn = $("cameraSnapBtn");
  const cameraStopBtn = $("cameraStopBtn");

  const STAGE_LABELS = {
    stage1: "Stage 1 (SAM 2.1 Segmentation)",
    stage2: "Stage 2 (LaMa Inpainting)",
  };

  let s1ReleasedAt = -Infinity;
  let s2ReleasedAt = -Infinity;

  const clients = {
    stage1: new StageWorkerClient({
      label: "Stage 1 SAM 2.1",
      workerUrl: WORKER_URLS.stage1,
      resultTypes: ["embedded", "result"],
      supportsDispose: false,
    }),
    stage2: new StageWorkerClient({
      label: "Stage 2 LaMa",
      workerUrl: WORKER_URLS.stage2,
      resultTypes: ["result"],
      supportsDispose: false,
    }),
  };

  const camGuard = createCamGuard();
  const pendingDownloads = new Set();

  const state = {
    sampleId: SAMPLE_PLATES[0].id,
    sourceLabel: SAMPLE_PLATES[0].label,
    sourceAttribution: SAMPLE_PLATES[0].attribution,
    isCustomSource: false,
    naturalWidth: 0,
    naturalHeight: 0,
    width: 0,
    height: 0,

    originalRgba: null,
    currentRgba: null,
    history: createHistoryState(null),

    samMask: null,
    brushMask: null,
    finalMask: null,
    maskCoverage: { count: 0, total: 0, fraction: 0, pct: 0 },

    samResult: null,
    chosenCandidate: 0,
    points: [],
    box: null,
    samMetrics: null,
    lamaMetrics: null,
    lastFillBmp: null,

    tool: "point-keep",
    viewMode: "edit",
    wipePct: 50,
    brushSize: 32,
    dilationPx: 4,

    kbdCursor: { x: 0.5, y: 0.5, visible: false },

    hasInputError: false,
    inputErrorMsg: null,
    readingFile: false,
    packing: false,
    pendingEraseAfterLoad: false,

    uploadSeq: 0,
    sourceSeq: 0,
    canvasVersion: 0,
    embeddedVersion: -1,
    embedSeq: 0,
    segSeq: 0,
    eraseSeq: 0,

    busy: { embed: false, segment: false, erase: false },
    ready: { stage1: false, stage2: false },
    stageSnap: { stage1: null, stage2: null },
    exportEstimate: null,
    exportTimer: null,
    exportSeq: 0,
    renderPending: false,
  };

  const loaders = {};
  let studioPack = null;

  // Offscreen working canvases for clean compositing & export
  const workCanvas = document.createElement("canvas");
  const origCanvas = document.createElement("canvas");
  const tintCanvas = document.createElement("canvas");
  let workCtx = workCanvas.getContext("2d");
  let origCtx = origCanvas.getContext("2d");
  let tintCtx = tintCanvas.getContext("2d");

  function syncBackingCanvases() {
    const w = state.width;
    const h = state.height;
    if (!w || !h) return;
    if (workCanvas.width !== w || workCanvas.height !== h) {
      workCanvas.width = w;
      workCanvas.height = h;
      origCanvas.width = w;
      origCanvas.height = h;
      tintCanvas.width = w;
      tintCanvas.height = h;
      workCtx = workCanvas.getContext("2d");
      origCtx = origCanvas.getContext("2d");
      tintCtx = tintCanvas.getContext("2d");
    }
    if (state.originalRgba) {
      origCtx.putImageData(new ImageData(state.originalRgba, w, h), 0, 0);
    }
    if (state.currentRgba) {
      workCtx.putImageData(new ImageData(state.currentRgba, w, h), 0, 0);
    }
  }

  function anyBusy() {
    return state.busy.embed || state.busy.segment || state.busy.erase;
  }

  function setStudioProgress(ratio, indeterminate = false) {
    if (!studioProgressEl) return;
    if (ratio == null && !indeterminate) {
      studioProgressEl.hidden = true;
      studioProgressEl.value = 0;
      return;
    }
    studioProgressEl.hidden = false;
    if (indeterminate) {
      studioProgressEl.removeAttribute("value");
    } else {
      studioProgressEl.max = 100;
      studioProgressEl.value = Math.max(1, Math.min(100, Math.round(ratio * 100)));
    }
  }

  function isStageTransferring(stageId) {
    const st = state.stageSnap[stageId]?.state;
    return st === "downloading" || st === "initialising";
  }

  function isAnyTransferring() {
    return state.packing || isStageTransferring("stage1") || isStageTransferring("stage2");
  }

  async function waitUntilSettled(target) {
    if (!target || target.getSnapshot?.().state !== "checking") return;
    await new Promise((resolve) => {
      const timer = setTimeout(() => {
        unsub?.();
        resolve();
      }, 3000);
      const unsub = target.subscribe?.((s) => {
        if (s.state !== "checking") {
          clearTimeout(timer);
          unsub?.();
          resolve();
        }
      });
    });
  }

  function revokePendingDownloads() {
    for (const url of pendingDownloads) {
      URL.revokeObjectURL(url);
    }
    pendingDownloads.clear();
  }

  function triggerBlobDownload(filename, content, mime) {
    const blob = content instanceof Blob ? content : new Blob([content], { type: mime });
    const url = URL.createObjectURL(blob);
    pendingDownloads.add(url);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    a.click();
    setTimeout(() => {
      if (pendingDownloads.has(url)) {
        pendingDownloads.delete(url);
        URL.revokeObjectURL(url);
      }
    }, 30_000);
  }

  function setStatus(text, tone = "neutral") {
    if (state.hasInputError && tone !== "err") {
      statusEl.textContent = state.inputErrorMsg || "Invalid input.";
      statusEl.classList.toggle("ok", false);
      statusEl.classList.toggle("err", true);
      return;
    }
    statusEl.textContent = text;
    statusEl.classList.toggle("ok", tone === "ok");
    statusEl.classList.toggle("err", tone === "err");
  }

  function handleInputError(err) {
    state.hasInputError = true;
    state.inputErrorMsg = String(err?.message || err || "Invalid image or mask input.");
    setStatus(state.inputErrorMsg, "err");
    syncControls();
  }

  function clearInputError() {
    state.hasInputError = false;
    state.inputErrorMsg = null;
    if (statusEl.classList.contains("err")) {
      setStatus(
        "Ready — click or box an object for SAM 2.1, or switch to Brush (+) to paint a mask.",
        "neutral",
      );
    }
    syncControls();
  }

  function readThemeRgb() {
    if (typeof getComputedStyle !== "function" || !document.documentElement) {
      return {
        accent: [63, 53, 232],
        accentHex: "rgb(63 53 232)",
        bad: "rgb(180 35 24)",
        warn: "rgb(138 90 0)",
        raised: "rgb(255 255 255)",
      };
    }
    const cs = getComputedStyle(document.documentElement);
    const accentStr = cs.getPropertyValue("--accent").trim() || "rgb(63 53 232)";
    const badStr = cs.getPropertyValue("--bad").trim() || "rgb(180 35 24)";
    const warnStr = cs.getPropertyValue("--warn").trim() || "rgb(138 90 0)";
    const raisedStr = cs.getPropertyValue("--bg-raised").trim() || "rgb(255 255 255)";
    return { accent: [63, 53, 232], accentStr, badStr, warnStr, raisedStr };
  }

  function rebuildFinalMask() {
    if (!state.width || !state.height) return;
    const combined = combineMasks(state.samMask, state.brushMask, state.width, state.height);
    state.finalMask = dilateMask(combined, state.width, state.height, state.dilationPx);
    state.maskCoverage = computeMaskCoverage(state.finalMask);
    if (state.finalMask && tintCtx) {
      const tintRgba = buildMaskTintRgba(state.finalMask, state.width, state.height);
      tintCtx.putImageData(new ImageData(tintRgba, state.width, state.height), 0, 0);
    }
    updateDiagnostics();
    scheduleRender();
    syncControls();
  }

  function clearSelectionMasks({ keepBrush = false } = {}) {
    if (state.samResult?.overlays) {
      for (const bmp of state.samResult.overlays) closeBitmapSafe(bmp);
    }
    state.samResult = null;
    state.samMask = state.width && state.height ? new Uint8Array(state.width * state.height) : null;
    if (!keepBrush) {
      state.brushMask = state.width && state.height
        ? new Int8Array(state.width * state.height)
        : null;
    }
    state.points = [];
    state.box = null;
    state.chosenCandidate = 0;
    rebuildFinalMask();
    renderCandidates();
  }

  // ── Canvas Rendering (60 fps RequestAnimationFrame) ────────────────────────

  function renderCanvasNow() {
    state.renderPending = false;
    const w = state.width;
    const h = state.height;
    if (!w || !h || !state.currentRgba) return;

    if (stageCanvas.width !== w || stageCanvas.height !== h) {
      stageCanvas.width = w;
      stageCanvas.height = h;
    }
    const ctx = stageCanvas.getContext("2d");
    const theme = readThemeRgb();

    const showWipe = state.viewMode === "wipe" && canUndo(state.history);
    const showFill = state.viewMode === "fill" && Boolean(state.lastFillBmp);

    stageCanvas.dataset.mode = showWipe ? "wipe" : state.tool;
    viewportBox.style.setProperty("--wipe-pct", `${state.wipePct}%`);
    wipeDivider.hidden = !showWipe;
    badgeBefore.hidden = !showWipe;
    badgeAfter.hidden = !showWipe;
    wipeBar.hidden = !canUndo(state.history);
    wipeRange.value = String(state.wipePct);
    wipeOutput.textContent = `${state.wipePct}%`;

    ctx.clearRect(0, 0, w, h);

    if (showWipe) {
      const splitX = Math.round((state.wipePct / 100) * w);
      if (splitX > 0) {
        ctx.save();
        ctx.beginPath();
        ctx.rect(0, 0, splitX, h);
        ctx.clip();
        ctx.drawImage(origCanvas, 0, 0, w, h);
        ctx.restore();
      }
      if (splitX < w) {
        ctx.save();
        ctx.beginPath();
        ctx.rect(splitX, 0, w - splitX, h);
        ctx.clip();
        ctx.drawImage(workCanvas, 0, 0, w, h);
        ctx.restore();
      }
      return;
    }

    if (showFill && state.lastFillBmp) {
      ctx.drawImage(state.lastFillBmp, 0, 0, w, h);
      return;
    }

    // Edit Mode: base working image + live dilated mask tint + box/point prompts
    ctx.drawImage(workCanvas, 0, 0, w, h);
    if (state.maskCoverage.count > 0) {
      ctx.drawImage(tintCanvas, 0, 0, w, h);
    }

    if (state.box && state.box.length === 4) {
      const [x1, y1, x2, y2] = state.box;
      const bx = x1 * w;
      const by = y1 * h;
      const bw = (x2 - x1) * w;
      const bh = (y2 - y1) * h;
      ctx.save();
      ctx.lineWidth = Math.max(2, w / 260);
      ctx.strokeStyle = theme.warnStr;
      ctx.setLineDash([Math.max(6, w / 90), Math.max(4, w / 130)]);
      ctx.strokeRect(bx, by, bw, bh);
      ctx.restore();
    }

    for (const p of state.points) {
      const px = p.x * w;
      const py = p.y * h;
      const rad = Math.max(6, w / 92);
      ctx.save();
      ctx.beginPath();
      ctx.arc(px, py, rad, 0, Math.PI * 2);
      ctx.fillStyle = p.label === 0 ? theme.badStr : theme.raisedStr;
      ctx.fill();
      ctx.lineWidth = Math.max(2.2, w / 260);
      ctx.strokeStyle = p.label === 0 ? theme.raisedStr : theme.accentStr;
      ctx.stroke();

      // Crisp + / - glyph inside point marker (accessible beyond color alone)
      ctx.strokeStyle = p.label === 0 ? theme.raisedStr : theme.accentStr;
      ctx.lineWidth = Math.max(1.8, rad * 0.28);
      const arm = rad * 0.48;
      ctx.beginPath();
      ctx.moveTo(px - arm, py);
      ctx.lineTo(px + arm, py);
      if (p.label !== 0) {
        ctx.moveTo(px, py - arm);
        ctx.lineTo(px, py + arm);
      }
      ctx.stroke();
      ctx.restore();
    }

    if (state.kbdCursor.visible) {
      const kx = state.kbdCursor.x * w;
      const ky = state.kbdCursor.y * h;
      ctx.save();
      ctx.strokeStyle = theme.accentStr;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(kx - 12, ky);
      ctx.lineTo(kx + 12, ky);
      ctx.moveTo(kx, ky - 12);
      ctx.lineTo(kx, ky + 12);
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(kx, ky, 7, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();
    }
  }

  function scheduleRender() {
    if (state.renderPending) return;
    state.renderPending = true;
    requestAnimationFrame(renderCanvasNow);
  }

  // ── Diagnostics, Candidates, Controls & Export Estimate ────────────────────

  function updateDiagnostics() {
    if (state.samMetrics?.encodeMs != null) {
      diagEncodeEl.textContent = `${state.samMetrics.encodeMs} ms · ${
        state.samMetrics.embeddingLevels || 3
      } pyr`;
      diagEncodeEl.className = "good";
    } else if (state.ready.stage1) {
      diagEncodeEl.textContent = state.busy.embed ? "Encoding…" : "Ready (0 ms cached)";
      diagEncodeEl.className = "";
    } else {
      diagEncodeEl.textContent = "Awaiting SAM 2.1";
      diagEncodeEl.className = "";
    }

    if (state.maskCoverage.count > 0) {
      const bestIou = state.samResult?.scores?.[state.chosenCandidate];
      const iouText = Number.isFinite(bestIou) ? ` · IoU ${bestIou.toFixed(2)}` : "";
      diagMaskEl.textContent = `${state.maskCoverage.pct}% (+${state.dilationPx}px)${iouText}`;
      diagMaskEl.className = "good";
    } else {
      diagMaskEl.textContent = "No mask yet";
      diagMaskEl.className = "";
    }

    if (state.lamaMetrics?.infMs != null) {
      diagLamaEl.textContent = `${state.lamaMetrics.infMs} ms · 512² FFT`;
      diagLamaEl.className = "good";
    } else if (state.ready.stage2) {
      diagLamaEl.textContent = state.busy.erase ? "Inpainting…" : "Ready (WASM)";
      diagLamaEl.className = "";
    } else {
      diagLamaEl.textContent = "Awaiting LaMa";
      diagLamaEl.className = "";
    }

    const totalSteps = state.history.entries.length;
    const curStep = state.history.index;
    diagHistoryEl.textContent = totalSteps > 1 ? `Step ${curStep} / ${totalSteps - 1}` : "Original";

    if (maskLayerSamEl) {
      if (state.samResult?.scores?.length) {
        const score = state.samResult.scores[state.chosenCandidate] ?? 0;
        maskLayerSamEl.textContent = `Mask ${state.chosenCandidate + 1} · IoU ${score.toFixed(2)}`;
      } else if (state.ready.stage1) {
        maskLayerSamEl.textContent = "Ready · Click or box";
      } else {
        maskLayerSamEl.textContent = "Not loaded";
      }
    }
    if (maskLayerBrushEl) {
      let brushPainted = 0;
      let brushErased = 0;
      if (state.brushMask) {
        for (let i = 0; i < state.brushMask.length; i++) {
          if (state.brushMask[i] > 0) brushPainted++;
          else if (state.brushMask[i] < 0) brushErased++;
        }
      }
      if (brushPainted || brushErased) {
        maskLayerBrushEl.textContent = brushPainted && brushErased
          ? "Paint + Erase active"
          : brushPainted
          ? "Paint override active"
          : "Erase trim active";
      } else {
        maskLayerBrushEl.textContent = "Clean";
      }
    }
    if (maskLayerDilationEl) {
      maskLayerDilationEl.textContent = state.maskCoverage.count > 0
        ? `+${state.dilationPx} px · ${state.maskCoverage.pct}% plate`
        : `+${state.dilationPx} px edge`;
    }
  }

  function renderCandidates() {
    const res = state.samResult;
    if (!res || !res.scores?.length) {
      candidateMetaEl.textContent = "Click or box to generate 3 masks";
      candidateRowEl.replaceChildren(
        el("p", {
          class: "mc-empty-msg",
          textContent:
            "SAM 2.1 predicts three ranked masks (part, object, region) on your first click.",
        }),
      );
      return;
    }

    candidateMetaEl.textContent = `${res.ms} ms · obj ${
      res.objScore != null ? res.objScore.toFixed(2) : "–"
    }`;
    candidateRowEl.replaceChildren(
      ...res.scores.map((score, idx) => {
        const areaPct = state.width && state.height
          ? Math.round((res.areas[idx] / Math.max(1, res.width * res.height)) * 1000) / 10
          : 0;
        const btn = el(
          "button",
          {
            type: "button",
            class: "mc-cand-btn",
            "data-candidate": String(idx),
            "aria-pressed": String(idx === state.chosenCandidate),
          },
          el("span", { textContent: `Mask ${idx + 1}` }),
          el("span", { textContent: `IoU ${score.toFixed(2)} · ${areaPct}%` }),
        );
        btn.addEventListener("click", () => {
          selectSamCandidate(idx);
        });
        return btn;
      }),
    );
  }

  function selectSamCandidate(idx) {
    if (!state.samResult?.masks?.[idx]) return;
    state.chosenCandidate = idx;
    const plane = state.samResult.masks[idx];
    state.samMask = resampleMaskNearest(
      plane,
      state.samResult.width,
      state.samResult.height,
      state.width,
      state.height,
    );
    state.viewMode = "edit";
    rebuildFinalMask();
    renderCandidates();
  }

  function scheduleExportSizeEstimate() {
    clearTimeout(state.exportTimer);
    state.exportTimer = setTimeout(() => {
      void refreshExportEstimate();
    }, 120);
  }

  async function refreshExportEstimate() {
    if (!state.width || !state.height || !state.currentRgba) {
      exportReadout.textContent = "—";
      return;
    }
    const seq = ++state.exportSeq;
    try {
      const [png, webp] = await Promise.all([
        encodeCanvasBlob(workCanvas, { mime: "image/png" }),
        encodeCanvasBlob(workCanvas, { mime: "image/webp", quality: 0.9 }),
      ]);
      if (seq !== state.exportSeq) return;
      state.exportEstimate = {
        width: state.width,
        height: state.height,
        pngBytes: png.bytes,
        webpBytes: webp.bytes,
        webpSupported: webp.supported,
      };
      exportReadout.textContent = `${state.width}×${state.height} · PNG ${
        formatByteSize(png.bytes)
      } · WebP ${formatByteSize(webp.bytes)}`;
    } catch {
      if (seq !== state.exportSeq) return;
      exportReadout.textContent = `${state.width}×${state.height}`;
    }
  }

  function syncControls() {
    const hasImage = Boolean(state.currentRgba && state.width > 0 && state.height > 0);
    const busyNow = anyBusy() || state.readingFile;

    imageFileInput.disabled = busyNow;
    uploadDropLabel.setAttribute("aria-disabled", busyNow ? "true" : "false");

    const hasHistory = canUndo(state.history);
    undoBtn.disabled = !hasHistory || busyNow;
    redoBtn.disabled = !canRedo(state.history) || busyNow;
    resetHistoryBtn.disabled = !hasHistory || busyNow;

    for (const btn of viewTabsEl.querySelectorAll("button[data-view]")) {
      const mode = btn.dataset.view;
      const unavailable = (mode === "wipe" && !hasHistory) ||
        (mode === "fill" && !state.lastFillBmp);
      btn.disabled = unavailable;
      btn.setAttribute("aria-pressed", String(state.viewMode === mode));
    }

    for (const btn of toolGroupEl.querySelectorAll("button[data-tool]")) {
      btn.setAttribute("aria-pressed", String(btn.dataset.tool === state.tool));
    }

    for (const btn of sampleStripEl.querySelectorAll("button[data-sample]")) {
      btn.setAttribute(
        "aria-pressed",
        String(!state.isCustomSource && btn.dataset.sample === state.sampleId),
      );
      btn.disabled = busyNow;
    }

    clearMaskBtn.disabled = !hasImage || busyNow ||
      (state.maskCoverage.count === 0 && state.points.length === 0 && !state.box);
    clearPointsBtn.disabled = !hasImage || busyNow || (state.points.length === 0 && !state.box);

    const transferring = isAnyTransferring();
    if (transferring) {
      eraseBtn.disabled = true;
      eraseBtn.textContent = "Downloading models…";
    } else if (state.ready.stage2) {
      eraseBtn.disabled = !hasImage || busyNow || state.hasInputError;
      eraseBtn.textContent = "Erase Selection";
    } else if (state.maskCoverage.count > 0) {
      eraseBtn.disabled = !hasImage || busyNow;
      eraseBtn.textContent = `Download LaMa & Erase (~${LAMA_SIZE_MB} MB)`;
    } else if (!state.ready.stage1) {
      eraseBtn.disabled = !hasImage || busyNow;
      eraseBtn.textContent = `Download & Enable AI (~${TOTAL_PACK_SIZE_MB} MB)`;
    } else {
      eraseBtn.disabled = !hasImage || busyNow;
      eraseBtn.textContent = `Download LaMa Fill (~${LAMA_SIZE_MB} MB)`;
    }

    if (transferring) {
      reEmbedBtn.disabled = true;
      reEmbedBtn.textContent = "Downloading…";
    } else if (state.ready.stage1) {
      reEmbedBtn.disabled = !hasImage || busyNow;
      reEmbedBtn.textContent = "Continue Editing Result";
    } else {
      reEmbedBtn.disabled = !hasImage || busyNow;
      reEmbedBtn.textContent = `Download Smart Select (~${SAM2_SIZE_MB} MB)`;
    }

    copyImageBtn.disabled = !hasImage || busyNow;
    exportPngBtn.disabled = !hasImage || busyNow;
    exportWebpBtn.disabled = !hasImage || busyNow;
    exportJsonBtn.disabled = !hasImage || busyNow;

    brushSizeOut.textContent = `${state.brushSize} px`;
    dilationOut.textContent = `${state.dilationPx} px`;
    if (brushPreviewDot) {
      const scaled = Math.max(8, Math.min(28, Math.round(state.brushSize * 0.32)));
      brushPreviewDot.style.setProperty("--brush-dot-px", `${scaled}px`);
    }
  }

  // ── Image Loading (Samples, Upload, Drop, Paste, Camera) ───────────────────

  function commitLoadedRgba({
    rgba,
    naturalWidth,
    naturalHeight,
    width,
    height,
    sampleId = null,
    label = "Custom image",
    attribution = "Local only (0 bytes uploaded)",
    isCustom = true,
  }) {
    state.sourceSeq += 1;
    state.embedSeq += 1;
    state.segSeq += 1;
    state.eraseSeq += 1;
    state.canvasVersion += 1;
    state.embeddedVersion = -1;

    state.sampleId = sampleId;
    state.sourceLabel = label;
    state.sourceAttribution = attribution;
    state.isCustomSource = isCustom;
    state.naturalWidth = naturalWidth;
    state.naturalHeight = naturalHeight;
    state.width = width;
    state.height = height;

    state.originalRgba = new Uint8ClampedArray(rgba);
    state.currentRgba = new Uint8ClampedArray(rgba);
    state.history = createHistoryState({
      rgba: new Uint8ClampedArray(rgba),
      label: "Original image",
      maskAreaPct: 0,
      infMs: null,
    });
    state.samMetrics = null;
    state.lamaMetrics = null;
    closeBitmapSafe(state.lastFillBmp);
    state.lastFillBmp = null;

    state.viewMode = "edit";
    state.wipePct = 50;
    syncBackingCanvases();
    clearSelectionMasks();

    imageMetaPill.textContent = `${width}×${height} · Local only`;
    stageCaption.textContent =
      `${label} (${naturalWidth}×${naturalHeight} → ${width}×${height}) · ${attribution}`;

    updateDiagnostics();
    scheduleRender();
    scheduleExportSizeEstimate();
    syncControls();
  }

  async function selectSample(sampleId) {
    const plate = getSamplePlateById(sampleId);
    const seq = ++state.sourceSeq;
    clearInputError();
    try {
      const img = await decodeImageUrl(plate.relSrc);
      if (seq !== state.sourceSeq) return null;
      const nat = validateImageDimensions(img.naturalWidth, img.naturalHeight);
      const dims = computeWorkingDimensions(nat.width, nat.height, MAX_WORKING_SIDE);
      const tmp = document.createElement("canvas");
      tmp.width = dims.width;
      tmp.height = dims.height;
      const tctx = tmp.getContext("2d", { willReadFrequently: true });
      tctx.fillStyle = "rgb(255 255 255)";
      tctx.fillRect(0, 0, dims.width, dims.height);
      tctx.drawImage(img, 0, 0, dims.width, dims.height);
      const rgba = new Uint8ClampedArray(tctx.getImageData(0, 0, dims.width, dims.height).data);

      uploadLabelText.textContent = "Open Photo";
      commitLoadedRgba({
        rgba,
        naturalWidth: nat.width,
        naturalHeight: nat.height,
        width: dims.width,
        height: dims.height,
        sampleId: plate.id,
        label: plate.label,
        attribution: plate.attribution,
        isCustom: false,
      });
      setStatus(
        state.ready.stage1
          ? `Loaded "${plate.label}" — preparing smart selection…`
          : `Loaded "${plate.label}" — click Download & Enable AI (~${TOTAL_PACK_SIZE_MB} MB), or start painting a mask now.`,
      );
      if (state.ready.stage1 && !state.packing) {
        void ensureEmbedded();
      }
      return { id: plate.id, width: dims.width, height: dims.height };
    } catch (err) {
      if (seq === state.sourceSeq) handleInputError(err);
      return null;
    }
  }

  async function handleFiles(files, sourceTag = "Uploaded image") {
    const list = Array.from(files || []);
    if (!list.length) return;
    const file = list[0];
    if (file.type && !file.type.startsWith("image/")) {
      handleInputError(new Error(`Unsupported file type (${file.type}). Please choose an image.`));
      return;
    }
    if (file.size > MAX_UPLOAD_BYTES) {
      handleInputError(
        new Error(`"${file.name}" exceeds ${Math.round(MAX_UPLOAD_BYTES / 1e6)} MB limit.`),
      );
      return;
    }

    const myUpload = ++state.uploadSeq;
    state.readingFile = true;
    syncControls();
    setStatus(`Reading "${file.name || sourceTag}" locally…`);
    const objUrl = URL.createObjectURL(file);

    try {
      const img = await decodeImageUrl(objUrl);
      if (myUpload !== state.uploadSeq) return;
      const nat = validateImageDimensions(img.naturalWidth, img.naturalHeight);
      const dims = computeWorkingDimensions(nat.width, nat.height, MAX_WORKING_SIDE);
      const tmp = document.createElement("canvas");
      tmp.width = dims.width;
      tmp.height = dims.height;
      const tctx = tmp.getContext("2d", { willReadFrequently: true });
      tctx.fillStyle = "rgb(255 255 255)";
      tctx.fillRect(0, 0, dims.width, dims.height);
      tctx.drawImage(img, 0, 0, dims.width, dims.height);
      const rgba = new Uint8ClampedArray(tctx.getImageData(0, 0, dims.width, dims.height).data);

      clearInputError();
      uploadLabelText.textContent = file.name || sourceTag;
      commitLoadedRgba({
        rgba,
        naturalWidth: nat.width,
        naturalHeight: nat.height,
        width: dims.width,
        height: dims.height,
        sampleId: null,
        label: file.name || sourceTag,
        attribution: `${sourceTag} (100% local — never uploaded)`,
        isCustom: true,
      });
      setStatus(
        state.ready.stage1
          ? `Loaded "${file.name || sourceTag}" — encoding Hiera image embeddings…`
          : `Loaded "${
            file.name || sourceTag
          }" (${dims.width}×${dims.height}). Load SAM 2.1 + LaMa or brush a mask.`,
        "ok",
      );
      if (state.ready.stage1 && !state.packing) {
        void ensureEmbedded();
      }
    } catch (err) {
      if (myUpload === state.uploadSeq) handleInputError(err);
    } finally {
      URL.revokeObjectURL(objUrl);
      if (myUpload === state.uploadSeq) {
        state.readingFile = false;
        syncControls();
      }
    }
  }

  // ── SAM 2.1 Embedding & Prompt Segmentation ────────────────────────────────

  async function ensureEmbedded({ force = false } = {}) {
    if (!state.ready.stage1 || !state.currentRgba || state.hasInputError || state.readingFile) {
      return false;
    }
    if (!force && state.embeddedVersion === state.canvasVersion) return true;

    const myEmbedSeq = ++state.embedSeq;
    const targetCanvasVer = state.canvasVersion;
    const d1 = clients.stage1.disposeSeq;
    const isStale = () =>
      myEmbedSeq !== state.embedSeq ||
      targetCanvasVer !== state.canvasVersion ||
      d1 !== clients.stage1.disposeSeq;

    state.busy.embed = true;
    updateDiagnostics();
    syncControls();
    setStatus("Stage 1 (SAM 2.1): computing Hiera multi-scale image embeddings…");

    try {
      const dataUrl = workCanvas.toDataURL("image/png");
      const res = await clients.stage1.request("embed", { image: dataUrl });
      if (isStale()) return false;
      state.embeddedVersion = targetCanvasVer;
      state.samMetrics = {
        ...(state.samMetrics || {}),
        device: res.device || "wasm",
        encodeMs: Number(res.ms) || 0,
        embeddingLevels: Number(res.embeddingLevels) || 3,
      };
      updateDiagnostics();
      setStatus(
        `SAM 2.1 encoded in ${state.samMetrics.encodeMs} ms — click an object or drag a box to select.`,
        "ok",
      );
      return true;
    } catch (err) {
      if (isStale() || isDisposedError(err)) return false;
      setStatus(`SAM 2.1 encode failed: ${String(err?.message || err)}`, "err");
      return false;
    } finally {
      if (myEmbedSeq === state.embedSeq) {
        state.busy.embed = false;
        updateDiagnostics();
        syncControls();
      }
    }
  }

  async function runSegmentPrompt() {
    if (!state.ready.stage1 || !state.currentRgba || (!state.points.length && !state.box)) {
      return null;
    }
    clearInputError();

    const ok = await ensureEmbedded();
    if (!ok) return null;

    const mySegSeq = ++state.segSeq;
    const targetCanvasVer = state.canvasVersion;
    const d1 = clients.stage1.disposeSeq;
    const isStale = () =>
      mySegSeq !== state.segSeq ||
      targetCanvasVer !== state.canvasVersion ||
      d1 !== clients.stage1.disposeSeq;

    state.busy.segment = true;
    syncControls();
    setStatus("Stage 1 (SAM 2.1): decoding prompt into 3 candidate masks…");

    try {
      const res = await clients.stage1.request("segment", {
        points: state.points.map((p) => ({ x: p.x, y: p.y, label: p.label })),
        box: state.box ? [...state.box] : null,
      });
      if (isStale()) {
        closeMessageBitmaps(res);
        return null;
      }

      if (state.samResult?.overlays) {
        for (const bmp of state.samResult.overlays) closeBitmapSafe(bmp);
      }
      state.samResult = res;
      state.samMetrics = {
        ...(state.samMetrics || {}),
        device: res.device || "wasm",
        segmentMs: Number(res.ms) || 0,
        scores: Array.from(res.scores || []),
        chosenCandidate: Number(res.bestIndex) || 0,
      };
      selectSamCandidate(Number(res.bestIndex) || 0);
      setStatus(
        `SAM 2.1 decoded 3 candidates in ${state.samMetrics.segmentMs} ms (best IoU ${
          (res.scores?.[state.chosenCandidate] ?? 0).toFixed(2)
        }). Refine or click Erase Selected Object.`,
        "ok",
      );
      return res;
    } catch (err) {
      if (isStale() || isDisposedError(err)) return null;
      setStatus(`SAM 2.1 segmentation failed: ${String(err?.message || err)}`, "err");
      return null;
    } finally {
      if (mySegSeq === state.segSeq) {
        state.busy.segment = false;
        updateDiagnostics();
        syncControls();
      }
    }
  }

  // ── Stage 2 LaMa Generative Inpainting ─────────────────────────────────────

  async function runErase() {
    if (!state.currentRgba || !state.width || !state.height) return null;
    if (!state.ready.stage2) {
      handleInputError(
        new Error("Load the inpainting model in Engine & Local Models below before erasing."),
      );
      return null;
    }
    if (!state.finalMask || state.maskCoverage.count === 0) {
      handleInputError(
        new Error("Select an object with SAM 2.1 or paint a mask first before erasing."),
      );
      return null;
    }

    clearInputError();
    const myEraseSeq = ++state.eraseSeq;
    const mySourceSeq = state.sourceSeq;
    const myCanvasVer = state.canvasVersion;
    const d2 = clients.stage2.disposeSeq;
    const isStale = () =>
      myEraseSeq !== state.eraseSeq ||
      mySourceSeq !== state.sourceSeq ||
      myCanvasVer !== state.canvasVersion ||
      d2 !== clients.stage2.disposeSeq;

    state.busy.erase = true;
    updateDiagnostics();
    syncControls();
    setStatus("Stage 2 (LaMa): synthesizing Fourier-convolution fill off-main-thread…");

    const w = state.width;
    const h = state.height;
    const activeMask = new Uint8Array(state.finalMask);
    const activeMaskPct = state.maskCoverage.pct;

    let imageBmp = null;
    let maskBmp = null;

    try {
      const maskCanvas = document.createElement("canvas");
      maskCanvas.width = w;
      maskCanvas.height = h;
      const mctx = maskCanvas.getContext("2d");
      mctx.putImageData(new ImageData(buildWhiteOnBlackMaskRgba(activeMask, w, h), w, h), 0, 0);

      imageBmp = await createImageBitmap(workCanvas);
      maskBmp = await createImageBitmap(maskCanvas);
      if (isStale()) {
        closeBitmapSafe(imageBmp);
        closeBitmapSafe(maskBmp);
        return null;
      }

      const transferBmps = [imageBmp, maskBmp];
      imageBmp = null;
      maskBmp = null;

      const res = await clients.stage2.request(
        "run",
        {
          imageBmp: transferBmps[0],
          maskBmp: transferBmps[1],
          opts: { maxSide: Math.max(w, h) },
        },
        transferBmps,
      );

      if (isStale()) {
        closeMessageBitmaps(res);
        return null;
      }

      // Read LaMa result into RGBA and composite cleanly inside the dilated mask with 2px feather
      const resCanvas = document.createElement("canvas");
      resCanvas.width = w;
      resCanvas.height = h;
      const rctx = resCanvas.getContext("2d", { willReadFrequently: true });
      rctx.drawImage(res.resultBmp, 0, 0, w, h);
      closeBitmapSafe(res.resultBmp);

      const lamaRgba = new Uint8ClampedArray(rctx.getImageData(0, 0, w, h).data);
      await yieldToMain();
      if (isStale()) {
        closeBitmapSafe(res.fillBmp);
        return null;
      }

      const nextRgba = compositeInpaintedRegion({
        baseRgba: state.currentRgba,
        lamaRgba,
        mask: activeMask,
        width: w,
        height: h,
        featherPx: 2,
      });

      closeBitmapSafe(state.lastFillBmp);
      state.lastFillBmp = res.fillBmp || null;

      state.currentRgba = nextRgba;
      state.canvasVersion += 1;
      state.lamaMetrics = {
        device: res.device || "wasm",
        infMs: Number(res.infMs) || Number(res.ms) || 0,
        ms: Number(res.ms) || 0,
        holeFraction: Number(res.holeFraction) || activeMaskPct / 100,
      };
      state.history = pushHistoryState(state.history, {
        rgba: new Uint8ClampedArray(nextRgba),
        label: `Erase (${activeMaskPct}% area)`,
        maskAreaPct: activeMaskPct,
        infMs: state.lamaMetrics.infMs,
      });

      syncBackingCanvases();
      clearSelectionMasks();
      state.viewMode = "wipe";
      state.wipePct = 50;

      updateDiagnostics();
      scheduleRender();
      scheduleExportSizeEstimate();
      setStatus(
        `Erased ${activeMaskPct}% region with LaMa in ${state.lamaMetrics.infMs} ms. Drag the wipe slider or switch to Edit Mask to erase another object.`,
        "ok",
      );
      return state.lamaMetrics;
    } catch (err) {
      closeBitmapSafe(imageBmp);
      closeBitmapSafe(maskBmp);
      if (isStale() || isDisposedError(err)) return null;
      setStatus(`Stage 2 (LaMa) failed: ${String(err?.message || err)}`, "err");
      return null;
    } finally {
      if (myEraseSeq === state.eraseSeq) {
        state.busy.erase = false;
        updateDiagnostics();
        syncControls();
      }
    }
  }

  function applyHistoryEntry(nextHistory, announce) {
    if (!nextHistory || !nextHistory.entries[nextHistory.index]) return;
    state.history = nextHistory;
    state.currentRgba = new Uint8ClampedArray(nextHistory.entries[nextHistory.index].rgba);
    state.canvasVersion += 1;
    syncBackingCanvases();
    clearSelectionMasks();
    if (!canUndo(state.history) && state.viewMode === "wipe") {
      state.viewMode = "edit";
    }
    updateDiagnostics();
    scheduleRender();
    scheduleExportSizeEstimate();
    syncControls();
    setStatus(announce);
  }

  // ── Loader & Pack Lifecycle (Sibling Release Tracking) ─────────────────────

  function formatSiblingReleaseMessage(releasedId) {
    const releaseTimes = { stage1: s1ReleasedAt, stage2: s2ReleasedAt };
    const remaining = Object.entries(STAGE_LABELS)
      .filter(([id]) => {
        if (id === releasedId) return false;
        const siblingLoader = loaders[id];
        const snap = siblingLoader?.getSnapshot?.();
        if (snap) {
          return (
            !snap.isReleased &&
            snap.state !== "released" &&
            snap.operation !== "releasing" &&
            snap.operation !== "clearing" &&
            Boolean(snap.isReady) &&
            !(performance.now() - releaseTimes[id] < 2000 && !snap.isReady)
          );
        }
        return Boolean(state.ready[id]);
      })
      .map(([, label]) => label);
    if (!remaining.length) {
      return "All loaded models released from memory. Weights stay cached locally.";
    }
    return `${STAGE_LABELS[releasedId]} released from memory. ${remaining.join(" & ")} ${
      remaining.length === 1 ? "remains" : "remain"
    } ready.`;
  }

  function onStageReady(stageId) {
    state.ready[stageId] = true;
    updateDiagnostics();
    syncControls();
    if (
      stageId === "stage1" &&
      !state.packing &&
      !state.hasInputError &&
      !state.readingFile &&
      !anyBusy() &&
      state.currentRgba &&
      state.embeddedVersion !== state.canvasVersion
    ) {
      void ensureEmbedded();
    }
    if (
      stageId === "stage2" &&
      state.pendingEraseAfterLoad &&
      !state.packing &&
      !state.hasInputError &&
      !state.readingFile &&
      !anyBusy()
    ) {
      state.pendingEraseAfterLoad = false;
      if (state.maskCoverage.count > 0) {
        void runErase();
      }
    }
  }

  function onStageDispose(stageId) {
    const now = performance.now();
    if (stageId === "stage1") s1ReleasedAt = now;
    if (stageId === "stage2") s2ReleasedAt = now;

    state.ready[stageId] = false;
    if (stageId === "stage1") {
      state.embedSeq += 1;
      state.segSeq += 1;
      state.embeddedVersion = -1;
      state.busy.embed = false;
      state.busy.segment = false;
    } else if (stageId === "stage2") {
      state.eraseSeq += 1;
      state.busy.erase = false;
    }
    if (!state.hasInputError) {
      setStatus(formatSiblingReleaseMessage(stageId), "neutral");
    }
    updateDiagnostics();
    syncControls();
  }

  function onStageError(stageId, err) {
    state.ready[stageId] = false;
    if (stageId === "stage1") {
      state.busy.embed = false;
      state.busy.segment = false;
    } else if (stageId === "stage2") {
      state.busy.erase = false;
    }
    updateDiagnostics();
    syncControls();
    setStatus(`${STAGE_LABELS[stageId] || stageId} failed: ${String(err?.message || err)}`, "err");
  }

  loaders.stage1 = createModelLoader({
    mount: $("loader-stage1"),
    group: false,
    label: "Stage 1 · SAM 2.1 Segmentation",
    model: {
      modelId: "onnx-community/sam2.1-hiera-tiny-ONNX",
      runtime: "transformers.js",
      dtype: SAM2_DTYPE,
      sizeMB: SAM2_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => clients.stage1.load(onProgress),
    onReady: () => onStageReady("stage1"),
    onError: (err) => onStageError("stage1", err),
    dispose: () => clients.stage1.dispose("Stage 1 SAM 2.1 released from memory"),
    onDispose: () => onStageDispose("stage1"),
  });

  loaders.stage2 = createModelLoader({
    mount: $("loader-stage2"),
    group: false,
    label: "Stage 2 · LaMa Inpainting",
    model: {
      modelId: "Carve/LaMa-ONNX",
      runtime: "onnxruntime-web",
      dtype: LAMA_DTYPE,
      sizeMB: LAMA_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => clients.stage2.load(onProgress),
    onReady: () => onStageReady("stage2"),
    onError: (err) => onStageError("stage2", err),
    dispose: () => clients.stage2.dispose("Stage 2 LaMa released from memory"),
    onDispose: () => onStageDispose("stage2"),
  });

  for (const [id, ldr] of Object.entries(loaders)) {
    ldr.subscribe((snap) => {
      state.stageSnap[id] = snap;
      state.ready[id] = Boolean(snap?.isReady);
      const isTransfer = snap?.state === "downloading" || snap?.state === "initialising";
      if (isTransfer && !state.packing) {
        const pct = Number.isFinite(snap?.progress?.percent) ? snap.progress.percent : null;
        setStudioProgress(pct != null ? pct / 100 : 0, pct == null);
        const label = id === "stage1" ? "SAM 2.1" : "LaMa Inpainting";
        setStatus(
          pct != null ? `Downloading ${label} (${pct}%)…` : `Initialising ${label} locally…`,
        );
      } else if (!isAnyTransferring()) {
        setStudioProgress(null);
      }
      syncControls();
    });
  }

  const packMount = document.querySelector("[data-model-pack]");
  if (packMount && typeof createModelPack === "function") {
    studioPack = createModelPack({
      mount: packMount,
      loaders: [loaders.stage1, loaders.stage2],
      title: `Local Vision Models (~${TOTAL_PACK_SIZE_MB} MB · SAM 2.1 + LaMa)`,
      description:
        "Downloads and initialises smart selection (~90 MB) and generative inpainting (208 MB) locally in shared browser storage.",
      tuckIndividual: true,
    });
    let packTeardownSeen = false;
    studioPack.subscribe((packSnap) => {
      const wasPacking = state.packing;
      const isBusy = packSnap.state === "busy";
      if (isBusy) {
        const anyTeardown = Boolean(
          packSnap.loaders?.some((l) => l.operation === "releasing" || l.operation === "clearing"),
        );
        if (anyTeardown) packTeardownSeen = true;
        if (!anyTeardown) {
          const pct = Number.isFinite(packSnap?.progress?.percent)
            ? packSnap.progress.percent
            : null;
          setStudioProgress(
            pct != null ? pct / 100 : 0,
            Boolean(packSnap?.progress?.indeterminate) || pct == null,
          );
          if (pct != null) {
            setStatus(`Downloading & initialising SAM 2.1 + LaMa (${pct}%)…`);
          } else if (packSnap.statusText) {
            setStatus(packSnap.statusText);
          }
        }
      }
      state.packing = isBusy;
      syncControls();
      if (wasPacking && !state.packing) {
        setStudioProgress(null);
        const wasTeardown = packTeardownSeen;
        packTeardownSeen = false;
        if (wasTeardown) return;
        queueMicrotask(() => {
          if (state.packing || state.hasInputError || state.readingFile || anyBusy()) return;
          if (state.pendingEraseAfterLoad && state.ready.stage2 && state.maskCoverage.count > 0) {
            state.pendingEraseAfterLoad = false;
            void runErase();
            return;
          }
          if (
            state.ready.stage1 && state.currentRgba && state.embeddedVersion !== state.canvasVersion
          ) {
            void ensureEmbedded();
          }
        });
      }
    });
  }

  // ── Canvas Pointer (Coalesced Brush / Box / Point / Wipe) & Keyboard ───────

  let dragSession = null;

  stageCanvas.addEventListener("contextmenu", (e) => e.preventDefault());

  stageCanvas.addEventListener("pointerdown", (e) => {
    if (!state.width || !state.height || anyBusy() || state.readingFile) return;
    if (e.button !== 0 && e.button !== 2) return;
    clearInputError();

    const rect = stageCanvas.getBoundingClientRect();
    const pt = projectClientToImage(e.clientX, e.clientY, rect, state.width, state.height);

    if (state.viewMode === "wipe" && canUndo(state.history)) {
      dragSession = { kind: "wipe" };
      stageCanvas.setPointerCapture?.(e.pointerId);
      state.wipePct = Math.round(pt.nx * 100);
      scheduleRender();
      return;
    }

    if (state.viewMode !== "edit") {
      state.viewMode = "edit";
      syncControls();
    }

    if (state.tool === "brush" || state.tool === "erase") {
      const val = state.tool === "brush" ? 1 : -1;
      if (!state.brushMask) state.brushMask = new Int8Array(state.width * state.height);
      dragSession = { kind: "stroke", val, lastX: pt.x, lastY: pt.y };
      stageCanvas.setPointerCapture?.(e.pointerId);
      paintBrushSegment(
        state.brushMask,
        state.width,
        state.height,
        pt.x,
        pt.y,
        pt.x,
        pt.y,
        state.brushSize,
        val,
      );
      rebuildFinalMask();
      return;
    }

    if (state.tool === "box") {
      dragSession = { kind: "box", startNx: pt.nx, startNy: pt.ny };
      stageCanvas.setPointerCapture?.(e.pointerId);
      state.box = [pt.nx, pt.ny, pt.nx, pt.ny];
      scheduleRender();
      return;
    }

    // Point prompt (+ Keep or - Exclude; right click always forces Exclude)
    if (!state.ready.stage1) {
      setStatus(
        `Click Download Smart Select (~${SAM2_SIZE_MB} MB) or Download & Enable AI (~${TOTAL_PACK_SIZE_MB} MB), or switch to Paint now.`,
      );
      return;
    }
    const label = e.button === 2 || state.tool === "point-exclude" ? 0 : 1;
    state.points.push({ x: pt.nx, y: pt.ny, label });
    scheduleRender();
    void runSegmentPrompt();
  });

  stageCanvas.addEventListener("pointermove", (e) => {
    if (!dragSession) return;
    const rect = stageCanvas.getBoundingClientRect();
    if (dragSession.kind === "wipe") {
      const pt = projectClientToImage(e.clientX, e.clientY, rect, state.width, state.height);
      state.wipePct = Math.round(pt.nx * 100);
      scheduleRender();
      return;
    }
    if (dragSession.kind === "box") {
      const pt = projectClientToImage(e.clientX, e.clientY, rect, state.width, state.height);
      state.box = normalizeBoxCoords(dragSession.startNx, dragSession.startNy, pt.nx, pt.ny);
      scheduleRender();
      return;
    }
    if (dragSession.kind === "stroke") {
      const events = typeof e.getCoalescedEvents === "function" ? e.getCoalescedEvents() : [e];
      const list = events.length ? events : [e];
      for (const ce of list) {
        const pt = projectClientToImage(ce.clientX, ce.clientY, rect, state.width, state.height);
        paintBrushSegment(
          state.brushMask,
          state.width,
          state.height,
          dragSession.lastX,
          dragSession.lastY,
          pt.x,
          pt.y,
          state.brushSize,
          dragSession.val,
        );
        dragSession.lastX = pt.x;
        dragSession.lastY = pt.y;
      }
      rebuildFinalMask();
    }
  });

  const endDrag = (e) => {
    if (!dragSession) return;
    const finished = dragSession;
    dragSession = null;
    try {
      stageCanvas.releasePointerCapture?.(e.pointerId);
    } catch {
      // Ignore if pointer capture already released.
    }
    if (finished.kind === "box") {
      const [x1, y1, x2, y2] = state.box || [0, 0, 0, 0];
      if (Math.abs(x2 - x1) < 0.015 || Math.abs(y2 - y1) < 0.015) {
        state.box = null;
        scheduleRender();
        return;
      }
      if (!state.ready.stage1) {
        state.box = null;
        scheduleRender();
        setStatus("Load the selection model in Engine & Local Models below to use Box Select.");
        return;
      }
      void runSegmentPrompt();
    }
  };
  stageCanvas.addEventListener("pointerup", endDrag);
  stageCanvas.addEventListener("pointercancel", endDrag);

  stageCanvas.addEventListener("keydown", (e) => {
    if (!state.width || !state.height) return;
    if (state.viewMode === "wipe" && canUndo(state.history)) {
      const step = e.shiftKey ? 10 : 2;
      if (e.key === "ArrowLeft") {
        e.preventDefault();
        state.wipePct = clampNumber(state.wipePct - step, 0, 100, 50);
        scheduleRender();
        return;
      }
      if (e.key === "ArrowRight") {
        e.preventDefault();
        state.wipePct = clampNumber(state.wipePct + step, 0, 100, 50);
        scheduleRender();
        return;
      }
    }

    const kStep = e.shiftKey ? 0.08 : 0.03;
    if (e.key === "ArrowLeft") {
      e.preventDefault();
      state.kbdCursor.visible = true;
      state.kbdCursor.x = clampNumber(state.kbdCursor.x - kStep, 0, 1, 0.5);
      scheduleRender();
    } else if (e.key === "ArrowRight") {
      e.preventDefault();
      state.kbdCursor.visible = true;
      state.kbdCursor.x = clampNumber(state.kbdCursor.x + kStep, 0, 1, 0.5);
      scheduleRender();
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      state.kbdCursor.visible = true;
      state.kbdCursor.y = clampNumber(state.kbdCursor.y - kStep, 0, 1, 0.5);
      scheduleRender();
    } else if (e.key === "ArrowDown") {
      e.preventDefault();
      state.kbdCursor.visible = true;
      state.kbdCursor.y = clampNumber(state.kbdCursor.y + kStep, 0, 1, 0.5);
      scheduleRender();
    } else if (e.key === "Enter" && state.ready.stage1 && !anyBusy()) {
      e.preventDefault();
      state.kbdCursor.visible = true;
      const label = state.tool === "point-exclude" ? 0 : 1;
      state.points.push({ x: state.kbdCursor.x, y: state.kbdCursor.y, label });
      scheduleRender();
      void runSegmentPrompt();
    }
  });

  // ── UI Bindings ────────────────────────────────────────────────────────────

  sampleStripEl.replaceChildren(
    ...SAMPLE_PLATES.map((plate) => {
      const img = el("img", {
        src: plate.relSrc,
        alt: plate.alt,
        width: "54",
        height: "40",
        loading: "lazy",
        decoding: "async",
      });
      const btn = el(
        "button",
        {
          type: "button",
          class: "mc-sample-btn",
          "data-sample": plate.id,
          "aria-pressed": String(plate.id === state.sampleId),
        },
        img,
        el(
          "span",
          { class: "mc-sample-info" },
          el("strong", { textContent: plate.label }),
          el("span", { textContent: plate.subtitle }),
        ),
      );
      btn.addEventListener("click", () => {
        if (!anyBusy() && !state.readingFile) void selectSample(plate.id);
      });
      return btn;
    }),
  );

  for (const btn of viewTabsEl.querySelectorAll("button[data-view]")) {
    btn.addEventListener("click", () => {
      const mode = btn.dataset.view || "edit";
      if (mode === "wipe" && !canUndo(state.history)) return;
      if (mode === "fill" && !state.lastFillBmp) return;
      state.viewMode = mode;
      scheduleRender();
      syncControls();
    });
  }

  for (const btn of toolGroupEl.querySelectorAll("button[data-tool]")) {
    btn.addEventListener("click", () => {
      state.tool = btn.dataset.tool || "point-keep";
      if (state.viewMode === "wipe") state.viewMode = "edit";
      scheduleRender();
      syncControls();
    });
  }

  wipeRange.addEventListener("input", () => {
    state.wipePct = clampNumber(wipeRange.value, 0, 100, 50);
    if (canUndo(state.history)) state.viewMode = "wipe";
    scheduleRender();
    syncControls();
  });

  brushSizeInput.addEventListener("input", () => {
    state.brushSize = clampNumber(brushSizeInput.value, 8, 96, 32);
    syncControls();
  });

  dilationInput.addEventListener("input", () => {
    state.dilationPx = clampNumber(dilationInput.value, 0, 16, 4);
    rebuildFinalMask();
  });

  clearMaskBtn.addEventListener("click", () => {
    clearInputError();
    clearSelectionMasks({ keepBrush: false });
    setStatus("Mask and prompts cleared.");
  });

  clearPointsBtn.addEventListener("click", () => {
    clearInputError();
    clearSelectionMasks({ keepBrush: true });
    setStatus("SAM 2.1 points and box cleared; brush strokes preserved.");
  });

  undoBtn.addEventListener("click", () => {
    if (!canUndo(state.history) || anyBusy()) return;
    applyHistoryEntry(stepUndo(state.history), "Undid last erasure step.");
  });

  redoBtn.addEventListener("click", () => {
    if (!canRedo(state.history) || anyBusy()) return;
    applyHistoryEntry(stepRedo(state.history), "Redid erasure step.");
  });

  resetHistoryBtn.addEventListener("click", () => {
    if (!canUndo(state.history) || anyBusy()) return;
    applyHistoryEntry(
      { entries: state.history.entries, index: 0 },
      "Reset canvas to original image.",
    );
  });

  eraseBtn.addEventListener("click", async () => {
    if (state.ready.stage2) {
      void runErase();
      return;
    }
    if (state.maskCoverage.count > 0 && loaders.stage2?.triggerPrimaryAction) {
      state.pendingEraseAfterLoad = true;
      await waitUntilSettled(loaders.stage2);
      if (state.ready.stage2) {
        state.pendingEraseAfterLoad = false;
        void runErase();
        return;
      }
      setStatus(`Downloading LaMa Inpainting (~${LAMA_SIZE_MB} MB, cached for offline reuse)…`);
      setStudioProgress(0, true);
      await loaders.stage2.triggerPrimaryAction();
      return;
    }
    if (!state.ready.stage1 && studioPack?.triggerPrimaryAction) {
      await waitUntilSettled(studioPack);
      if (state.ready.stage2) {
        void runErase();
        return;
      }
      setStatus(
        `Downloading SAM 2.1 + LaMa (~${TOTAL_PACK_SIZE_MB} MB, cached for offline reuse)…`,
      );
      setStudioProgress(0, true);
      await studioPack.triggerPrimaryAction();
      return;
    }
    if (loaders.stage2?.triggerPrimaryAction) {
      await waitUntilSettled(loaders.stage2);
      if (state.ready.stage2) {
        void runErase();
        return;
      }
      setStatus(`Downloading LaMa Inpainting (~${LAMA_SIZE_MB} MB, cached for offline reuse)…`);
      setStudioProgress(0, true);
      await loaders.stage2.triggerPrimaryAction();
    }
  });

  reEmbedBtn.addEventListener("click", async () => {
    if (state.ready.stage1) {
      void ensureEmbedded({ force: true });
      return;
    }
    if (loaders.stage1?.triggerPrimaryAction) {
      await waitUntilSettled(loaders.stage1);
      if (state.ready.stage1) {
        void ensureEmbedded({ force: true });
        return;
      }
      setStatus(
        `Downloading SAM 2.1 Smart Select (~${SAM2_SIZE_MB} MB, cached for offline reuse)…`,
      );
      setStudioProgress(0, true);
      await loaders.stage1.triggerPrimaryAction();
    }
  });

  // ── Exports & Clipboard Copy ───────────────────────────────────────────────

  exportPngBtn.addEventListener("click", async () => {
    if (!state.currentRgba || anyBusy()) return;
    try {
      const encoded = await encodeCanvasBlob(workCanvas, { mime: "image/png" });
      triggerBlobDownload(
        `magic-canvas-${state.sampleId || "edited"}.png`,
        encoded.blob,
        "image/png",
      );
      setStatus(`Exported PNG (${formatByteSize(encoded.bytes)}).`, "ok");
    } catch (err) {
      setStatus(`PNG export failed: ${String(err?.message || err)}`, "err");
    }
  });

  exportWebpBtn.addEventListener("click", async () => {
    if (!state.currentRgba || anyBusy()) return;
    try {
      const encoded = await encodeCanvasBlob(workCanvas, { mime: "image/webp", quality: 0.9 });
      const ext = encoded.supported ? "webp" : "png";
      triggerBlobDownload(
        `magic-canvas-${state.sampleId || "edited"}.${ext}`,
        encoded.blob,
        encoded.actualMime,
      );
      setStatus(
        encoded.supported
          ? `Exported WebP (${formatByteSize(encoded.bytes)}).`
          : `WebP unavailable; exported fallback PNG (${formatByteSize(encoded.bytes)}).`,
        "ok",
      );
    } catch (err) {
      setStatus(`WebP export failed: ${String(err?.message || err)}`, "err");
    }
  });

  copyImageBtn.addEventListener("click", async () => {
    if (!state.currentRgba || anyBusy()) return;
    if (!navigator.clipboard?.write || typeof ClipboardItem === "undefined") {
      setStatus("Clipboard image copy is unavailable in this browser context.", "err");
      return;
    }
    try {
      const encoded = await encodeCanvasBlob(workCanvas, { mime: "image/png" });
      await navigator.clipboard.write([new ClipboardItem({ "image/png": encoded.blob })]);
      setStatus(`Copied ${state.width}×${state.height} PNG to clipboard.`, "ok");
    } catch (err) {
      setStatus(`Clipboard copy failed: ${String(err?.message || err)}`, "err");
    }
  });

  exportJsonBtn.addEventListener("click", () => {
    if (!state.currentRgba) return;
    const json = formatMagicCanvasJson({
      sourceId: state.sampleId || "custom",
      sourceLabel: state.sourceLabel,
      sourceAttribution: state.sourceAttribution,
      naturalWidth: state.naturalWidth,
      naturalHeight: state.naturalHeight,
      workingWidth: state.width,
      workingHeight: state.height,
      samMetrics: state.samMetrics,
      lamaMetrics: state.lamaMetrics,
      maskConfig: {
        dilationPx: state.dilationPx,
        brushSizePx: state.brushSize,
        areaPct: state.maskCoverage.pct,
        pointsCount: state.points.length,
        hasBox: Boolean(state.box),
      },
      historySummary: {
        stepIndex: state.history.index,
        totalSteps: state.history.entries.length,
      },
      exportInfo: state.exportEstimate
        ? {
          format: "png/webp",
          bytes: state.exportEstimate.pngBytes,
          webpBytes: state.exportEstimate.webpBytes,
        }
        : null,
    });
    triggerBlobDownload(
      `magic-canvas-${state.sampleId || "edited"}-metadata.json`,
      json,
      "application/json;charset=utf-8",
    );
    setStatus("Exported Magic Canvas metadata JSON (with upstreamModel provenance).", "ok");
  });

  // ── Upload, Drag-Drop (no stopPropagation + capture cleanup), Paste, LaunchQueue ──

  let dragDepth = 0;
  function clearDropHover() {
    dragDepth = 0;
    delete workspaceFrame.dataset.dropHover;
    uploadDropLabel.classList.remove("drag");
  }

  imageFileInput.addEventListener("change", () => {
    clearDropHover();
    clearInputError();
    const files = Array.from(imageFileInput.files || []);
    imageFileInput.value = "";
    if (files.length) void handleFiles(files, "Uploaded image");
  });

  window.addEventListener("dragenter", (e) => {
    if (!hasFileTransfer(e)) return;
    dragDepth += 1;
    workspaceFrame.dataset.dropHover = "true";
    uploadDropLabel.classList.add("drag");
  });
  window.addEventListener("dragover", (e) => {
    if (!hasFileTransfer(e)) return;
    e.preventDefault();
    workspaceFrame.dataset.dropHover = "true";
  });
  window.addEventListener("dragleave", () => {
    dragDepth = Math.max(0, dragDepth - 1);
    if (dragDepth === 0) clearDropHover();
  });
  window.addEventListener("dragend", clearDropHover, { capture: true });
  window.addEventListener("drop", clearDropHover, { capture: true });
  window.addEventListener("drop", (e) => {
    clearDropHover();
    const files = e.dataTransfer?.files;
    if (!files || !files.length) return;
    e.preventDefault();
    clearInputError();
    void handleFiles(files, "Dropped image");
  });

  const cleanupPaste = wirePasteImage(
    (files) => {
      clearInputError();
      void handleFiles(files, "Pasted image");
    },
    { isBusy: () => anyBusy() || state.readingFile },
  );

  // Keyboard Undo / Redo shortcuts
  const onKeyDown = (e) => {
    if (!(e.metaKey || e.ctrlKey) || e.altKey) return;
    const active = document.activeElement;
    if (active && (active.tagName === "INPUT" || active.tagName === "TEXTAREA")) return;
    if (e.key.toLowerCase() === "z") {
      if (e.shiftKey && canRedo(state.history) && !anyBusy()) {
        e.preventDefault();
        applyHistoryEntry(stepRedo(state.history), "Redid erasure step.");
      } else if (!e.shiftKey && canUndo(state.history) && !anyBusy()) {
        e.preventDefault();
        applyHistoryEntry(stepUndo(state.history), "Undid last erasure step.");
      }
    } else if (e.key.toLowerCase() === "y" && canRedo(state.history) && !anyBusy()) {
      e.preventDefault();
      applyHistoryEntry(stepRedo(state.history), "Redid erasure step.");
    }
  };
  window.addEventListener("keydown", onKeyDown);

  if (typeof window !== "undefined" && window.launchQueue?.setConsumer) {
    window.launchQueue.setConsumer(async (launchParams) => {
      const handles = Array.from(launchParams?.files || []);
      if (!handles.length) return;
      try {
        const files = await Promise.all(handles.map((h) => h.getFile()));
        await handleFiles(files, "Opened file");
      } catch (err) {
        handleInputError(err);
      }
    });
  }

  // ── User-Initiated Local Camera Modal (<dialog closedby="any">) ─────────────

  function setCameraError(msg) {
    cameraAlert.textContent = msg || "";
    cameraAlert.hidden = !msg;
  }

  function syncCameraButtons() {
    cameraSnapBtn.disabled = !camGuard.active;
    cameraStopBtn.disabled = !camGuard.active;
    cameraFlipBtn.disabled = !camGuard.active;
    cameraStartBtn.textContent = camGuard.active ? "Restart Camera" : "Enable Camera";
  }

  let cameraPreviewSeq = 0;

  function stopCameraPreview() {
    cameraPreviewSeq += 1;
    camGuard.stop();
    if (cameraVideo.srcObject) cameraVideo.srcObject = null;
    syncCameraButtons();
  }

  async function startCameraPreview() {
    const reqSeq = ++cameraPreviewSeq;
    let stream = null;
    setCameraError("");
    cameraStatus.textContent = "Requesting camera access (stays 100% local in your browser)…";
    try {
      stream = await camGuard.start();
      if (!stream) return;
      if (reqSeq !== cameraPreviewSeq || !cameraDialog.open) {
        stopStreamTracks(stream);
        if (camGuard.stream === stream) camGuard.stop();
        if (cameraVideo.srcObject === stream) cameraVideo.srcObject = null;
        syncCameraButtons();
        return;
      }
      cameraVideo.srcObject = stream;
      await cameraVideo.play().catch(() => {});
      if (
        reqSeq !== cameraPreviewSeq || !camGuard.active || camGuard.stream !== stream ||
        !cameraDialog.open
      ) {
        stopStreamTracks(stream);
        if (camGuard.stream === stream) camGuard.stop();
        if (cameraVideo.srcObject === stream) cameraVideo.srcObject = null;
        syncCameraButtons();
        return;
      }
      cameraStatus.textContent = `Camera live (${
        camGuard.facingMode === "environment" ? "rear" : "front"
      }). Frame your photo and click Capture Photo.`;
      syncCameraButtons();
    } catch (err) {
      if (stream) {
        stopStreamTracks(stream);
        if (camGuard.stream === stream) camGuard.stop();
        if (cameraVideo.srcObject === stream) cameraVideo.srcObject = null;
      }
      if (reqSeq !== cameraPreviewSeq || !cameraDialog.open) {
        syncCameraButtons();
        return;
      }
      stopCameraPreview();
      setCameraError(CameraCaptureController.classifyError(err).message);
      cameraStatus.textContent = "Camera inactive.";
      syncCameraButtons();
    }
  }

  cameraOpenBtn.addEventListener("click", () => {
    setCameraError("");
    cameraStatus.textContent = "Review the privacy note above, then click Enable Camera to start.";
    syncCameraButtons();
    if (typeof cameraDialog.showModal === "function") cameraDialog.showModal();
    else cameraDialog.setAttribute("open", "");
  });

  cameraStartBtn.addEventListener("click", () => void startCameraPreview());
  cameraFlipBtn.addEventListener("click", () => {
    camGuard.facingMode = camGuard.facingMode === "environment" ? "user" : "environment";
    void startCameraPreview();
  });
  cameraStopBtn.addEventListener("click", () => {
    stopCameraPreview();
    cameraStatus.textContent = "Camera stopped. All media tracks released.";
  });
  cameraSnapBtn.addEventListener("click", () => {
    if (!camGuard.active) return;
    const vw = cameraVideo.videoWidth;
    const vh = cameraVideo.videoHeight;
    if (!vw || !vh) {
      setCameraError("Camera frame is not ready yet. Wait a moment and try again.");
      return;
    }
    const dims = computeWorkingDimensions(vw, vh, MAX_WORKING_SIDE);
    const tmp = document.createElement("canvas");
    tmp.width = dims.width;
    tmp.height = dims.height;
    const tctx = tmp.getContext("2d", { willReadFrequently: true });
    tctx.fillStyle = "rgb(255 255 255)";
    tctx.fillRect(0, 0, dims.width, dims.height);
    tctx.drawImage(cameraVideo, 0, 0, dims.width, dims.height);
    const rgba = new Uint8ClampedArray(tctx.getImageData(0, 0, dims.width, dims.height).data);
    stopCameraPreview();
    cameraDialog.close?.();
    cameraDialog.removeAttribute("open");
    clearInputError();
    commitLoadedRgba({
      rgba,
      naturalWidth: vw,
      naturalHeight: vh,
      width: dims.width,
      height: dims.height,
      sampleId: null,
      label: "Camera Snapshot",
      attribution: "Camera capture (100% local — never uploaded)",
      isCustom: true,
    });
    setStatus("Captured photo locally. Click or box an object to segment.", "ok");
    if (state.ready.stage1 && !state.packing) void ensureEmbedded();
  });
  cameraCloseBtn.addEventListener("click", () => {
    stopCameraPreview();
    cameraDialog.close?.();
    cameraDialog.removeAttribute("open");
  });
  cameraDialog.addEventListener("close", stopCameraPreview);

  const webMcp = registerMagicCanvasWebMcpTools({
    selectSample,
    segmentPoint: async ({ x, y, label = 1 }) => {
      if (!state.ready.stage1) return { ok: false, error: "Stage 1 SAM 2.1 not loaded" };
      state.points.push({
        x: clampNumber(x, 0, 1, 0.5),
        y: clampNumber(y, 0, 1, 0.5),
        label: label === 0 ? 0 : 1,
      });
      const res = await runSegmentPrompt();
      return {
        ok: Boolean(res),
        scores: res?.scores || [],
        bestIndex: res?.bestIndex ?? 0,
        maskAreaPct: state.maskCoverage.pct,
      };
    },
    eraseSelection: async () => {
      const res = await runErase();
      return { ok: Boolean(res), lamaMetrics: res, historySteps: state.history.entries.length };
    },
    getDiagnostics: () => ({
      width: state.width,
      height: state.height,
      maskAreaPct: state.maskCoverage.pct,
      dilationPx: state.dilationPx,
      samMetrics: state.samMetrics,
      lamaMetrics: state.lamaMetrics,
      historyIndex: state.history.index,
      historyLength: state.history.entries.length,
    }),
  });

  window.addEventListener("pagehide", () => {
    clearTimeout(state.exportTimer);
    stopCameraPreview();
    cleanupPaste();
    webMcp.cleanup();
    window.removeEventListener("keydown", onKeyDown);
    clients.stage1.dispose("Page unloading");
    clients.stage2.dispose("Page unloading");
    closeBitmapSafe(state.lastFillBmp);
    if (state.samResult?.overlays) {
      for (const bmp of state.samResult.overlays) closeBitmapSafe(bmp);
    }
    revokePendingDownloads();
  });

  // Boot initial sample plate cleanly
  void selectSample(SAMPLE_PLATES[0].id);

  return {
    state,
    clients,
    loaders,
    studioPack,
    selectSample,
    handleFiles,
    ensureEmbedded,
    runSegmentPrompt,
    selectSamCandidate,
    runErase,
    clearInputError,
  };
}
