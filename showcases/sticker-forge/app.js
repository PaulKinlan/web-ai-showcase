// Sticker Forge Studio Controller (/showcases/sticker-forge/, standalone PWA: stickers.webai.show)
// Chains TWO existing local WebAssembly vision workers strictly off the main thread:
//   Stage 1: ../../models/rtdetr-v2-r18vd/worker.js (onnx-community/rtdetr_v2_r18vd-ONNX, ~21 MB q8)
//   Stage 2: ../../models/sam-vit-base/worker.js     (Xenova/sam-vit-base, 105.99 MB q8)
//
// Zero DOM access at module top level so Node unit tests can import StageWorkerClient,
// createCamGuard, CameraCaptureController, wirePasteImage, encodeCanvasBlob, isDisposedError,
// registerStickerForgeWebMcpTools, and WORKER_URLS cleanly.

import {
  BOARD_THEMES,
  buildStickerSvg,
  canRedoBoard,
  canUndoBoard,
  clampNumber,
  compositeDieCutSticker,
  computeWorkingDimensions,
  createBoardHistory,
  createStickerItem,
  filterAndRankProposals,
  formatByteSize,
  formatStickerRecipeJson,
  getBoardThemeById,
  getSamplePlateById,
  getVinylThemeById,
  hitTestProposal,
  hitTestSticker,
  MASK_LAYER_LABELS,
  MAX_UPLOAD_BYTES,
  MAX_WORKING_SIDE,
  normalizeStickerZOrder,
  projectClientToImage,
  pushBoardHistory,
  reorderSticker,
  RTDETR_DTYPE,
  RTDETR_SIZE_MB,
  SAM_DTYPE,
  SAM_SIZE_MB,
  SAMPLE_PLATES,
  stepRedoBoard,
  stepUndoBoard,
  TOTAL_PACK_SIZE_MB,
  updateStickerTransform,
  validateImageDimensions,
  VINYL_THEMES,
} from "./sticker-core.mjs";

export const WORKER_URLS = Object.freeze({
  stage1: new URL("../../models/rtdetr-v2-r18vd/worker.js", import.meta.url),
  stage2: new URL("../../models/sam-vit-base/worker.js", import.meta.url),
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
    const worker = this.worker;
    this._teardown(worker, makeDisposedError(reason), { sendDispose: true });
  }
}

// ── Camera Track Cleanup & Abort Guard ───────────────────────────────────────

export function stopStreamTracks(stream) {
  if (!stream || typeof stream.getTracks !== "function") return;
  for (const track of stream.getTracks()) {
    try {
      track.stop();
    } catch {
      // Track already ended.
    }
  }
}

export class CameraCaptureController {
  constructor({ getUserMedia = null, facingMode = "environment" } = {}) {
    this._getUserMedia = getUserMedia ||
      ((constraints) => navigator.mediaDevices.getUserMedia(constraints));
    this.facingMode = facingMode;
    this.stream = null;
    this.active = false;
    this._seq = 0;
  }

  static classifyError(err) {
    const name = err?.name || "";
    if (
      name === "NotAllowedError" || name === "PermissionDeniedError" || name === "SecurityError"
    ) {
      return {
        state: "denied",
        message:
          "Camera permission was denied. Allow camera access in your browser site settings, or upload/drop any photo instead.",
      };
    }
    if (
      name === "NotFoundError" ||
      name === "DevicesNotFoundError" ||
      name === "OverconstrainedError"
    ) {
      return {
        state: "unavailable",
        message: "No local camera device was found. Use a sample photo or upload a local file.",
      };
    }
    if (name === "NotReadableError" || name === "TrackStartError" || name === "AbortError") {
      return {
        state: "busy",
        message: "Your camera is currently busy in another app or tab.",
      };
    }
    return {
      state: "error",
      message: `Could not access camera: ${String(err?.message || err || "unknown error")}`,
    };
  }

  async start({ facingMode = this.facingMode } = {}) {
    if (
      !this._getUserMedia &&
      (typeof navigator === "undefined" || !navigator.mediaDevices?.getUserMedia)
    ) {
      throw new Error("Camera capture is unavailable in this browser context.");
    }
    this.facingMode = facingMode;
    const seq = ++this._seq;
    this.stop({ keepSeq: true });
    let stream = null;
    try {
      stream = await this._getUserMedia({
        video: {
          facingMode: { ideal: facingMode },
          width: { ideal: 1280 },
          height: { ideal: 960 },
        },
        audio: false,
      });
    } catch (err) {
      throw err;
    }
    if (seq !== this._seq) {
      stopStreamTracks(stream);
      return null;
    }
    this.stream = stream;
    this.active = true;
    return stream;
  }

  stop({ keepSeq = false } = {}) {
    if (!keepSeq) this._seq += 1;
    const prev = this.stream;
    this.stream = null;
    this.active = false;
    if (prev) stopStreamTracks(prev);
  }
}

export function createCamGuard(opts = {}) {
  return new CameraCaptureController(opts);
}

// ── Clipboard Paste & Blob Encoding Helpers ──────────────────────────────────

export function wirePasteImage(
  onFiles,
  { win = globalThis.window, doc = globalThis.document, isBusy = () => false } = {},
) {
  if (!win || typeof win.addEventListener !== "function") return () => {};
  const handler = (e) => {
    if (!e || e.defaultPrevented || isBusy()) return;
    const active = doc?.activeElement;
    if (active) {
      const tag = String(active.tagName || "").toUpperCase();
      if (tag === "TEXTAREA" || active.isContentEditable) return;
      if (tag === "INPUT") {
        const type = String(active.type || "text").toLowerCase();
        if (
          type !== "button" && type !== "submit" && type !== "reset" && type !== "checkbox" &&
          type !== "range"
        ) {
          return;
        }
      }
    }
    const dt = e.clipboardData;
    const files = Array.from(dt?.files || []).filter((f) => !f.type || f.type.startsWith("image/"));
    if (!files.length && dt?.items) {
      for (const item of dt.items) {
        if (item.kind === "file" && (!item.type || item.type.startsWith("image/"))) {
          const f = item.getAsFile?.();
          if (f) files.push(f);
        }
      }
    }
    if (!files.length) return;
    e.preventDefault();
    onFiles(files);
  };
  win.addEventListener("paste", handler);
  return () => win.removeEventListener("paste", handler);
}

export async function encodeCanvasBlob(canvas, { mime = "image/png", quality = 0.92 } = {}) {
  if (!canvas || typeof canvas.toBlob !== "function") {
    throw new Error("Canvas export is unavailable.");
  }
  const blob = await new Promise((resolve, reject) => {
    canvas.toBlob(
      (b) => {
        if (b) resolve(b);
        else reject(new Error(`Failed to encode ${mime}`));
      },
      mime,
      quality,
    );
  });
  const actualMime = blob.type || mime;
  return {
    blob,
    actualMime,
    supported: actualMime === mime,
    bytes: blob.size,
  };
}

// ── WebMCP Read-Only & Studio Tool Registration ──────────────────────────────

export function registerStickerForgeWebMcpTools(
  handlers,
  { doc = globalThis.document, nav = globalThis.navigator } = {},
) {
  const controller = new AbortController();
  const registered = [];
  const mc = nav?.modelContext;
  if (!mc || typeof mc.registerTool !== "function") {
    return { controller, registered, cleanup: () => controller.abort() };
  }

  const defs = [
    {
      name: "sticker_forge_select_sample",
      description: "Load one of the curated zero-person sample plates into Sticker Forge.",
      inputSchema: {
        type: "object",
        properties: {
          sampleId: { type: "string", enum: SAMPLE_PLATES.map((p) => p.id) },
        },
        required: ["sampleId"],
      },
      execute: (args) => handlers.selectSample(args?.sampleId),
    },
    {
      name: "sticker_forge_segment_point",
      description:
        "Prompt SAM ViT-Base at normalized (x, y) in [0, 1] to extract a die-cut sticker.",
      inputSchema: {
        type: "object",
        properties: {
          x: { type: "number" },
          y: { type: "number" },
          label: { type: "integer" },
        },
        required: ["x", "y"],
      },
      execute: (args) => handlers.segmentPoint(args),
    },
    {
      name: "sticker_forge_stamp_sticker",
      description: "Stamp the currently extracted die-cut sticker onto the collage board.",
      inputSchema: { type: "object", properties: {} },
      execute: () => handlers.stampSticker(),
    },
    {
      name: "sticker_forge_get_diagnostics",
      description:
        "Read current RT-DETRv2 proposals, SAM ViT-Base IoU scores, contour vertices, and board items.",
      inputSchema: { type: "object", properties: {} },
      execute: () => handlers.getDiagnostics(),
    },
  ];

  for (const def of defs) {
    try {
      mc.registerTool(def, { signal: controller.signal });
      registered.push(def.name);
    } catch {
      // Ignore duplicate registration or unsupported tool context.
    }
  }

  return {
    controller,
    registered,
    cleanup: () => {
      controller.abort();
      if (typeof mc.unregisterTool === "function") {
        for (const name of registered) {
          try {
            mc.unregisterTool(name);
          } catch {
            // Ignore cleanup errors.
          }
        }
      }
    },
  };
}

// ── DOM Helper (zero innerHTML) ──────────────────────────────────────────────

function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (v == null || v === false) continue;
    if (k === "class") node.className = v;
    else if (k === "textContent") node.textContent = String(v);
    else if (k === "style" && typeof v === "string") node.style.cssText = v;
    else node.setAttribute(k, v === true ? "" : String(v));
  }
  for (const child of children) {
    if (child == null) continue;
    node.append(child.nodeType ? child : document.createTextNode(String(child)));
  }
  return node;
}

function hasFileTransfer(e) {
  const types = e?.dataTransfer?.types;
  return Boolean(types && Array.from(types).includes("Files"));
}

// ── Main Studio Boot ─────────────────────────────────────────────────────────

export function initStickerForge({
  createModelLoader,
  createModelPack,
  initStudioBar,
} = {}) {
  const $ = (id) => document.getElementById(id);

  if (typeof initStudioBar === "function") {
    initStudioBar({ doc: document });
  }

  const sampleStripEl = $("sampleStrip");
  const sampleCreditEl = $("sampleCredit");
  const imageFileInput = $("imageFileInput");
  const uploadDropLabel = $("uploadDrop");
  const cameraOpenBtn = $("cameraOpenBtn");
  const studioStatusEl = $("studioStatus");
  const imageMetaPill = $("imageMetaPill");
  const forgeProgressEl = $("forgeProgress");

  const diagDetectEl = $("diagDetect");
  const diagSamEl = $("diagSam");
  const diagContourEl = $("diagContour");
  const diagBoardEl = $("diagBoard");

  const workspaceFrame = $("workspaceFrame");
  const workbenchCanvas = $("workbenchCanvas");
  const stageCaptionEl = $("stageCaption");
  const proposalStripEl = $("proposalStrip");
  const proposalThresholdInput = $("proposalThresholdInput");
  const proposalThresholdOut = $("proposalThresholdOut");
  const rescanBtn = $("rescanBtn");

  const toolGroupEl = $("toolGroup");
  const undoPointBtn = $("undoPointBtn");
  const clearPointsBtn = $("clearPointsBtn");
  const candidateRowEl = $("candidateRow");
  const candidateMetaEl = $("candidateMeta");

  const borderThicknessInput = $("borderThicknessInput");
  const borderThicknessOut = $("borderThicknessOut");
  const vinylThemeRowEl = $("vinylThemeRow");
  const glossyToggle = $("glossyToggle");
  const shadowToggle = $("shadowToggle");

  const previewCanvas = $("previewCanvas");
  const previewMetaEl = $("previewMeta");
  const stampStickerBtn = $("stampStickerBtn");
  const downloadStickerPngBtn = $("downloadStickerPngBtn");
  const downloadStickerSvgBtn = $("downloadStickerSvgBtn");

  const boardCanvas = $("boardCanvas");
  const boardLiveEl = $("boardLive");
  const boardThemeSelect = $("boardThemeSelect");
  const stickerSheetStripEl = $("stickerSheetStrip");
  const captionTextInput = $("captionTextInput");
  const stampCaptionBtn = $("stampCaptionBtn");

  const bringForwardBtn = $("bringForwardBtn");
  const sendBackBtn = $("sendBackBtn");
  const duplicateStickerBtn = $("duplicateStickerBtn");
  const deleteStickerBtn = $("deleteStickerBtn");
  const boardUndoBtn = $("boardUndoBtn");
  const boardRedoBtn = $("boardRedoBtn");
  const clearBoardBtn = $("clearBoardBtn");

  const stickerScaleInput = $("stickerScaleInput");
  const stickerScaleOut = $("stickerScaleOut");
  const stickerRotateInput = $("stickerRotateInput");
  const stickerRotateOut = $("stickerRotateOut");

  const exportSheetPngBtn = $("exportSheetPngBtn");
  const copyBoardBtn = $("copyBoardBtn");
  const exportRecipeJsonBtn = $("exportRecipeJsonBtn");

  const cameraDialog = $("cameraDialog");
  const cameraVideo = $("cameraVideo");
  const cameraAlert = $("cameraAlert");
  const cameraStatus = $("cameraStatus");
  const cameraStartBtn = $("cameraStartBtn");
  const cameraFlipBtn = $("cameraFlipBtn");
  const cameraSnapBtn = $("cameraSnapBtn");
  const cameraStopBtn = $("cameraStopBtn");
  const cameraCloseBtn = $("cameraCloseBtn");

  const STAGE_LABELS = {
    stage1: "Stage 1 (RT-DETRv2)",
    stage2: "Stage 2 (SAM ViT-Base)",
  };
  let s1ReleasedAt = -Infinity;
  let s2ReleasedAt = -Infinity;

  const clients = {
    stage1: new StageWorkerClient({
      label: STAGE_LABELS.stage1,
      workerUrl: WORKER_URLS.stage1,
      resultTypes: ["result"],
      supportsDispose: false,
    }),
    stage2: new StageWorkerClient({
      label: STAGE_LABELS.stage2,
      workerUrl: WORKER_URLS.stage2,
      resultTypes: ["embedded", "result"],
      supportsDispose: true,
    }),
  };

  const camGuard = createCamGuard({ facingMode: "environment" });
  const pendingDownloads = new Set();

  const state = {
    sampleId: SAMPLE_PLATES[0].id,
    sourceLabel: SAMPLE_PLATES[0].label,
    sourceAttribution: SAMPLE_PLATES[0].attribution,
    sourceMeta: SAMPLE_PLATES[0],
    naturalWidth: 0,
    naturalHeight: 0,
    width: 0,
    height: 0,
    sourceRgba: null,
    imageKey: "",

    rawDetections: [],
    proposals: [],
    selectedProposalId: null,
    proposalThreshold: 0.35,
    rtdetrMetrics: null,

    points: [],
    samResult: null,
    chosenCandidate: 2,
    samMetrics: null,
    embeddedKey: "",

    tool: "point-include",
    borderPx: 10,
    vinylThemeId: "warm-paper",
    glossySheen: true,
    shadowElevation: true,
    cutSticker: null,

    boardTheme: "kraft",
    boardItems: [],
    boardHistory: createBoardHistory([]),
    selectedBoardId: null,
    boardRenderMap: new Map(), // id -> offscreen canvas for cutout or caption badge
    boardCounter: 0,

    kbdCursor: { x: 0.5, y: 0.5, visible: false },
    hasInputError: false,
    inputErrorMsg: null,
    readingFile: false,
    packing: false,

    sourceSeq: 0,
    uploadSeq: 0,
    detectSeq: 0,
    embedSeq: 0,
    segSeq: 0,

    busy: { detect: false, embed: false, segment: false },
    ready: { stage1: false, stage2: false },
    stageSnap: { stage1: null, stage2: null },
    renderPending: false,
    boardPending: false,
  };

  const loaders = {};
  let studioPack = null;

  const sourceCanvas = document.createElement("canvas");
  let sourceCtx = sourceCanvas.getContext("2d", { willReadFrequently: true });
  const cutCanvas = document.createElement("canvas");
  let cutCtx = cutCanvas.getContext("2d");

  const BOARD_W = 1200;
  const BOARD_H = 900;

  function anyBusy() {
    return state.busy.detect || state.busy.embed || state.busy.segment;
  }

  function setForgeProgress(ratio, indeterminate = false) {
    if (!forgeProgressEl) return;
    if (ratio == null && !indeterminate) {
      forgeProgressEl.hidden = true;
      forgeProgressEl.value = 0;
      return;
    }
    forgeProgressEl.hidden = false;
    if (indeterminate) {
      forgeProgressEl.removeAttribute("value");
    } else {
      forgeProgressEl.max = 100;
      forgeProgressEl.value = Math.max(1, Math.min(100, Math.round(ratio * 100)));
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
    for (const url of pendingDownloads) URL.revokeObjectURL(url);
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
      studioStatusEl.textContent = state.inputErrorMsg || "Invalid input.";
      studioStatusEl.classList.toggle("ok", false);
      studioStatusEl.classList.toggle("err", true);
      return;
    }
    studioStatusEl.textContent = text;
    studioStatusEl.classList.toggle("ok", tone === "ok");
    studioStatusEl.classList.toggle("err", tone === "err");
  }

  function handleInputError(err) {
    state.hasInputError = true;
    state.inputErrorMsg = String(err?.message || err || "Invalid image input.");
    setStatus(state.inputErrorMsg, "err");
    syncControls();
  }

  function clearInputError() {
    state.hasInputError = false;
    state.inputErrorMsg = null;
    if (studioStatusEl.classList.contains("err")) {
      setStatus(
        "Ready — click an RT-DETRv2 proposal box or tap anywhere on the photo to cut a sticker.",
        "neutral",
      );
    }
    syncControls();
  }

  function announceBoard(msg) {
    if (boardLiveEl) boardLiveEl.textContent = msg;
  }

  function readThemeColors() {
    if (typeof getComputedStyle !== "function" || !document.documentElement) {
      return {
        accent: "rgb(63 53 232)",
        good: "rgb(21 108 50)",
        bad: "rgb(180 35 24)",
        warn: "rgb(138 90 0)",
        raised: "rgb(255 255 255)",
        ink: "rgb(25 24 22)",
      };
    }
    const cs = getComputedStyle(document.documentElement);
    return {
      accent: cs.getPropertyValue("--accent").trim() || "rgb(63 53 232)",
      good: cs.getPropertyValue("--good").trim() || "rgb(21 108 50)",
      bad: cs.getPropertyValue("--bad").trim() || "rgb(180 35 24)",
      warn: cs.getPropertyValue("--warn").trim() || "rgb(138 90 0)",
      raised: cs.getPropertyValue("--bg-raised").trim() || "rgb(255 255 255)",
      ink: cs.getPropertyValue("--color").trim() || "rgb(25 24 22)",
    };
  }

  // ── Attribution & Diagnostics Sync ─────────────────────────────────────────

  function renderSampleCredit() {
    const meta = state.sourceMeta;
    if (!meta || !state.sampleId) {
      sampleCreditEl.textContent = state.sourceAttribution || "Local image — 0 bytes uploaded.";
      return;
    }
    const link = el("a", {
      href: meta.sourceUrl,
      target: "_blank",
      rel: "noopener noreferrer",
      textContent: "source ↗",
    });
    const allCredits = el("a", {
      href: "../../image-credits/",
      textContent: "all image credits",
    });
    sampleCreditEl.replaceChildren(
      document.createTextNode(`${meta.attribution} `),
      link,
      document.createTextNode(" · "),
      allCredits,
    );
  }

  function updateDiagnostics() {
    if (state.busy.detect) {
      diagDetectEl.textContent = "Scanning objects…";
    } else if (state.rtdetrMetrics) {
      diagDetectEl.textContent =
        `${state.proposals.length} shown (${state.rtdetrMetrics.ms} ms · ${state.rtdetrMetrics.device})`;
    } else if (state.ready.stage1) {
      diagDetectEl.textContent = "Ready to scan";
    } else {
      diagDetectEl.textContent = "Awaiting RT-DETRv2";
    }

    if (state.busy.embed) {
      diagSamEl.textContent = "Encoding ViT-B/16…";
    } else if (state.busy.segment) {
      diagSamEl.textContent = "Decoding 3 masks…";
    } else if (state.samMetrics?.segmentMs != null) {
      const score = state.samMetrics.scores?.[state.chosenCandidate] ?? 0;
      diagSamEl.textContent = `IoU ${score.toFixed(2)} (${state.samMetrics.segmentMs} ms)`;
    } else if (state.embeddedKey === state.imageKey && state.samMetrics?.encodeMs != null) {
      diagSamEl.textContent = `Embedded (${state.samMetrics.encodeMs} ms)`;
    } else if (state.ready.stage2) {
      diagSamEl.textContent = "Ready to embed";
    } else {
      diagSamEl.textContent = "Awaiting SAM ViT-B";
    }

    if (state.cutSticker) {
      diagContourEl.textContent =
        `${state.cutSticker.width}×${state.cutSticker.height} · ${state.cutSticker.contour.vertexCount} pts`;
    } else {
      diagContourEl.textContent = "No cutout yet";
    }

    diagBoardEl.textContent = `${state.boardItems.length} sticker${
      state.boardItems.length === 1 ? "" : "s"
    }`;

    if (state.width && state.height) {
      imageMetaPill.textContent =
        `${state.sourceLabel} · ${state.width}×${state.height} · Local only`;
    }
  }

  function getSelectedBoardItem() {
    return state.boardItems.find((it) => it.id === state.selectedBoardId) || null;
  }

  function syncControls() {
    const hasImage = Boolean(state.sourceRgba && state.width && state.height);
    const hasCut = Boolean(state.cutSticker);
    const busy = anyBusy();
    const transferring = isAnyTransferring();
    const sel = getSelectedBoardItem();

    for (const btn of sampleStripEl.querySelectorAll("button[data-sample]")) {
      btn.setAttribute("aria-pressed", String(btn.dataset.sample === state.sampleId));
      btn.disabled = busy || state.readingFile;
    }

    if (transferring) {
      rescanBtn.disabled = true;
      rescanBtn.textContent = "Downloading models…";
      rescanBtn.classList.remove("secondary");
    } else if (state.ready.stage1) {
      rescanBtn.disabled = !hasImage || busy || state.readingFile;
      rescanBtn.textContent = state.rtdetrMetrics ? "Re-Detect Objects" : "Detect Objects";
      rescanBtn.classList.toggle("secondary", Boolean(state.rtdetrMetrics));
    } else {
      const s1State = state.stageSnap.stage1?.state;
      rescanBtn.disabled = !hasImage || busy || state.readingFile;
      rescanBtn.textContent = s1State === "released"
        ? "Load & Detect"
        : `Download & Detect (~${TOTAL_PACK_SIZE_MB} MB)`;
      rescanBtn.classList.remove("secondary");
    }
    undoPointBtn.disabled = state.points.length === 0 || busy;
    clearPointsBtn.disabled = (state.points.length === 0 && !state.samResult) || busy;

    for (const btn of toolGroupEl.querySelectorAll("button[data-tool]")) {
      btn.setAttribute("aria-pressed", String(btn.dataset.tool === state.tool));
    }

    for (const btn of vinylThemeRowEl.querySelectorAll("button[data-vinyl]")) {
      btn.setAttribute("aria-pressed", String(btn.dataset.vinyl === state.vinylThemeId));
    }

    borderThicknessOut.textContent = `${state.borderPx} px`;
    proposalThresholdOut.textContent = state.proposalThreshold.toFixed(2);

    if (hasCut) {
      stampStickerBtn.disabled = busy;
      stampStickerBtn.textContent = "Add to Sheet →";
    } else if (transferring) {
      stampStickerBtn.disabled = true;
      stampStickerBtn.textContent = "Downloading models…";
    } else if (!state.ready.stage2) {
      stampStickerBtn.disabled = !hasImage || busy || state.readingFile;
      stampStickerBtn.textContent = !state.ready.stage1
        ? `Download & Cut (~${TOTAL_PACK_SIZE_MB} MB)`
        : `Download Cutout AI (~${Math.round(SAM_SIZE_MB)} MB)`;
    } else {
      stampStickerBtn.disabled = true;
      stampStickerBtn.textContent = "Click Subject to Cut";
    }
    downloadStickerPngBtn.disabled = !hasCut || busy;
    downloadStickerSvgBtn.disabled = !hasCut || busy;

    bringForwardBtn.disabled = !sel;
    sendBackBtn.disabled = !sel;
    duplicateStickerBtn.disabled = !sel;
    deleteStickerBtn.disabled = !sel;
    stickerScaleInput.disabled = !sel;
    stickerRotateInput.disabled = !sel;
    if (sel) {
      stickerScaleInput.value = String(Math.round(sel.scale * 100));
      stickerScaleOut.textContent = `${Math.round(sel.scale * 100)}%`;
      stickerRotateInput.value = String(Math.round(sel.rotationDeg));
      stickerRotateOut.textContent = `${Math.round(sel.rotationDeg)}°`;
    } else {
      stickerScaleOut.textContent = "100%";
      stickerRotateOut.textContent = "0°";
    }

    boardUndoBtn.disabled = !canUndoBoard(state.boardHistory);
    boardRedoBtn.disabled = !canRedoBoard(state.boardHistory);
    clearBoardBtn.disabled = state.boardItems.length === 0;

    const hasBoardContent = state.boardItems.length > 0;
    exportSheetPngBtn.disabled = !hasBoardContent;
    copyBoardBtn.disabled = !hasBoardContent;
    exportRecipeJsonBtn.disabled = !hasImage;
  }

  // ── Proposal & Candidate Mask Chips ────────────────────────────────────────

  function renderProposals() {
    if (!state.proposals.length) {
      proposalStripEl.replaceChildren(
        el("span", {
          class: "sf-meta-hint",
          textContent: state.ready.stage1
            ? "No boxes above sensitivity threshold — lower slider or click image directly."
            : `Click Download & Detect (~${TOTAL_PACK_SIZE_MB} MB) above to discover clickable objects.`,
        }),
      );
      return;
    }

    proposalStripEl.replaceChildren(
      ...state.proposals.map((prop, idx) => {
        const btn = el(
          "button",
          {
            type: "button",
            class: "sf-proposal-btn",
            "data-prop-id": prop.id,
            "aria-pressed": String(prop.id === state.selectedProposalId),
          },
          el("span", { textContent: `${idx + 1}. ${prop.label}` }),
          el("span", {
            class: "sf-proposal-score",
            textContent: `${Math.round(prop.score * 100)}%`,
          }),
        );
        btn.addEventListener("click", () => {
          void activateProposal(prop);
        });
        return btn;
      }),
    );
  }

  function renderCandidates() {
    if (!state.samResult || !Array.isArray(state.samResult.scores)) {
      candidateMetaEl.textContent = state.ready.stage2
        ? "Click an object or point to cut out"
        : `Click Download & Detect (~${TOTAL_PACK_SIZE_MB} MB) to enable cutouts`;
      candidateRowEl.replaceChildren(
        ...MASK_LAYER_LABELS.map((lbl, idx) =>
          el(
            "button",
            {
              type: "button",
              class: "sf-cand-btn",
              disabled: true,
              "aria-pressed": String(idx === state.chosenCandidate),
            },
            el("strong", { textContent: lbl }),
            el("span", { textContent: "IoU —" }),
          )
        ),
      );
      return;
    }

    const totalPx = Math.max(1, (state.samResult.width || 1) * (state.samResult.height || 1));
    candidateMetaEl.textContent = `Active: ${
      MASK_LAYER_LABELS[state.chosenCandidate] || "Mask"
    } · ${state.samResult.ms} ms`;

    candidateRowEl.replaceChildren(
      ...state.samResult.scores.map((score, idx) => {
        const areaPct = (((state.samResult.areas?.[idx] || 0) / totalPx) * 100).toFixed(1);
        const btn = el(
          "button",
          {
            type: "button",
            class: "sf-cand-btn",
            "aria-pressed": String(idx === state.chosenCandidate),
          },
          el("strong", { textContent: MASK_LAYER_LABELS[idx] || `Mask ${idx + 1}` }),
          el("span", { textContent: `IoU ${Number(score).toFixed(2)} · ${areaPct}%` }),
        );
        btn.addEventListener("click", () => {
          state.chosenCandidate = idx;
          renderCandidates();
          void rebuildStickerCutout();
        });
        return btn;
      }),
    );
  }

  // ── Die-Cut Sticker Compositor & Preview ───────────────────────────────────

  async function rebuildStickerCutout() {
    const mask = state.samResult?.masks?.[state.chosenCandidate];
    if (!mask || !state.sourceRgba || !state.width || !state.height) {
      state.cutSticker = null;
      previewCanvas.width = 160;
      previewCanvas.height = 120;
      previewCanvas.getContext("2d").clearRect(0, 0, 160, 120);
      previewMetaEl.textContent = "Segment an object to preview its die-cut vinyl border.";
      updateDiagnostics();
      scheduleWorkbenchRender();
      syncControls();
      return;
    }

    await yieldToMain();
    const sticker = compositeDieCutSticker({
      sourceRgba: state.sourceRgba,
      mask,
      width: state.width,
      height: state.height,
      borderPx: state.borderPx,
      themeId: state.vinylThemeId,
      glossySheen: state.glossySheen,
    });

    if (!sticker) {
      state.cutSticker = null;
      previewMetaEl.textContent = "Mask was empty — click inside the subject (+1 Include).";
      updateDiagnostics();
      scheduleWorkbenchRender();
      syncControls();
      return;
    }

    state.cutSticker = sticker;
    cutCanvas.width = sticker.width;
    cutCanvas.height = sticker.height;
    cutCtx = cutCanvas.getContext("2d");
    cutCtx.putImageData(new ImageData(sticker.rgba, sticker.width, sticker.height), 0, 0);

    paintStickerCanvas(previewCanvas, cutCanvas, {
      width: sticker.width,
      height: sticker.height,
      shadowElevation: state.shadowElevation,
    });

    const theme = getVinylThemeById(state.vinylThemeId);
    previewMetaEl.textContent =
      `${sticker.width}×${sticker.height} px · ${theme.label} (${state.borderPx} px) · ${sticker.contour.vertexCount} vector contour pts`;
    updateDiagnostics();
    scheduleWorkbenchRender();
    syncControls();
  }

  function paintStickerCanvas(
    targetCanvas,
    sourceStickerCanvas,
    { width, height, shadowElevation },
  ) {
    if (shadowElevation) {
      const blur = Math.max(4, Math.round(Math.min(width, height) * 0.04));
      const offsetY = 4;
      const pad = blur + offsetY + 2;
      targetCanvas.width = width + pad * 2;
      targetCanvas.height = height + pad * 2;
      const ctx = targetCanvas.getContext("2d");
      ctx.clearRect(0, 0, targetCanvas.width, targetCanvas.height);
      ctx.save();
      ctx.shadowColor = "rgb(25 24 22 / 0.28)";
      ctx.shadowBlur = blur;
      ctx.shadowOffsetY = offsetY;
      ctx.drawImage(sourceStickerCanvas, pad, pad);
      ctx.restore();
    } else {
      targetCanvas.width = width;
      targetCanvas.height = height;
      const ctx = targetCanvas.getContext("2d");
      ctx.clearRect(0, 0, width, height);
      ctx.drawImage(sourceStickerCanvas, 0, 0);
    }
  }

  // ── Canvas Rendering: Workbench + Collage Board ────────────────────────────

  function renderWorkbenchNow() {
    state.renderPending = false;
    const w = state.width;
    const h = state.height;
    if (!w || !h || !state.sourceRgba) return;

    if (workbenchCanvas.width !== w || workbenchCanvas.height !== h) {
      workbenchCanvas.width = w;
      workbenchCanvas.height = h;
    }
    const ctx = workbenchCanvas.getContext("2d");
    const theme = readThemeColors();

    ctx.clearRect(0, 0, w, h);
    ctx.drawImage(sourceCanvas, 0, 0, w, h);

    // Subtle dim outside mask + crisp SAM overlay when segmented
    const overlayBmp = state.samResult?.overlays?.[state.chosenCandidate];
    if (overlayBmp) {
      ctx.drawImage(overlayBmp, 0, 0, w, h);
    }

    // Draw live Marching Squares vector die-cut contour in source-image space
    if (state.cutSticker && state.cutSticker.contour?.loops?.length) {
      const { minX, minY } = state.cutSticker.bounds;
      ctx.save();
      ctx.translate(minX, minY);
      ctx.lineWidth = Math.max(2.2, w / 260);
      ctx.strokeStyle = theme.raised;
      ctx.setLineDash([Math.max(5, w / 110), Math.max(3, w / 160)]);
      for (const loop of state.cutSticker.contour.loops) {
        if (loop.length < 2) continue;
        ctx.beginPath();
        ctx.moveTo(loop[0][0], loop[0][1]);
        for (let i = 1; i < loop.length; i++) ctx.lineTo(loop[i][0], loop[i][1]);
        ctx.closePath();
        ctx.stroke();
      }
      ctx.restore();
    }

    // Draw clickable RT-DETRv2 object proposal boxes
    state.proposals.forEach((prop, idx) => {
      const { xmin, ymin, xmax, ymax } = prop.box;
      const bw = Math.max(2, xmax - xmin);
      const bh = Math.max(2, ymax - ymin);
      const isActive = prop.id === state.selectedProposalId;
      ctx.save();
      ctx.lineWidth = isActive ? Math.max(3, w / 210) : Math.max(1.8, w / 340);
      ctx.strokeStyle = isActive ? theme.good : theme.warn;
      if (!isActive) ctx.setLineDash([6, 4]);
      ctx.strokeRect(xmin, ymin, bw, bh);

      const tagText = `${idx + 1}. ${prop.label} ${Math.round(prop.score * 100)}%`;
      const fontSize = Math.max(12, Math.round(w / 46));
      ctx.font = `600 ${fontSize}px sans-serif`;
      const tw = ctx.measureText(tagText).width;
      const padX = 7;
      const pillH = fontSize + 8;
      const pillY = ymin > pillH + 2 ? ymin - pillH - 2 : ymin + 2;
      const pillX = Math.min(xmin, Math.max(2, w - tw - padX * 2 - 4));
      ctx.fillStyle = isActive ? theme.good : theme.ink;
      ctx.fillRect(pillX, pillY, tw + padX * 2, pillH);
      ctx.fillStyle = theme.raised;
      ctx.fillText(tagText, pillX + padX, pillY + fontSize);
      ctx.restore();
    });

    // Draw SAM +1 / -1 point markers
    for (const pt of state.points) {
      const px = pt.x * w;
      const py = pt.y * h;
      const rad = Math.max(6, w / 86);
      ctx.save();
      ctx.beginPath();
      ctx.arc(px, py, rad, 0, Math.PI * 2);
      ctx.fillStyle = pt.label === 0 ? theme.bad : theme.raised;
      ctx.fill();
      ctx.lineWidth = Math.max(2.2, w / 260);
      ctx.strokeStyle = pt.label === 0 ? theme.raised : theme.accent;
      ctx.stroke();

      ctx.strokeStyle = pt.label === 0 ? theme.raised : theme.accent;
      ctx.lineWidth = Math.max(1.8, rad * 0.28);
      const arm = rad * 0.48;
      ctx.beginPath();
      ctx.moveTo(px - arm, py);
      ctx.lineTo(px + arm, py);
      if (pt.label !== 0) {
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
      ctx.strokeStyle = theme.accent;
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

  function scheduleWorkbenchRender() {
    if (state.renderPending) return;
    state.renderPending = true;
    requestAnimationFrame(renderWorkbenchNow);
  }

  function renderBoardToCanvas(targetCanvas, { includeSelection = true } = {}) {
    if (targetCanvas.width !== BOARD_W || targetCanvas.height !== BOARD_H) {
      targetCanvas.width = BOARD_W;
      targetCanvas.height = BOARD_H;
    }
    const ctx = targetCanvas.getContext("2d");
    const theme = getBoardThemeById(state.boardTheme);
    const uiColors = readThemeColors();

    ctx.clearRect(0, 0, BOARD_W, BOARD_H);
    ctx.fillStyle = theme.bgCss;
    ctx.fillRect(0, 0, BOARD_W, BOARD_H);

    // Subtle editorial dot matrix across postcard/print sheet
    ctx.fillStyle = theme.dotCss;
    for (let y = 30; y < BOARD_H; y += 32) {
      for (let x = 30; x < BOARD_W; x += 32) {
        ctx.beginPath();
        ctx.arc(x, y, 1.5, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    // Postcard border hairline
    ctx.strokeStyle = theme.frameCss;
    ctx.lineWidth = 2;
    ctx.strokeRect(18, 18, BOARD_W - 36, BOARD_H - 36);

    const ordered = normalizeStickerZOrder(state.boardItems);
    for (const item of ordered) {
      const sprite = state.boardRenderMap.get(item.id);
      if (!sprite) continue;

      const cx = item.x * BOARD_W;
      const cy = item.y * BOARD_H;
      const drawW = item.width * item.scale;
      const drawH = item.height * item.scale;

      ctx.save();
      ctx.translate(cx, cy);
      ctx.rotate((item.rotationDeg * Math.PI) / 180);

      if (item.shadowElevation) {
        ctx.save();
        ctx.shadowColor = "rgb(15 14 12 / 0.30)";
        ctx.shadowBlur = 16;
        ctx.shadowOffsetX = 0;
        ctx.shadowOffsetY = 8;
        ctx.drawImage(sprite, -drawW * 0.5, -drawH * 0.5, drawW, drawH);
        ctx.restore();
      } else {
        ctx.drawImage(sprite, -drawW * 0.5, -drawH * 0.5, drawW, drawH);
      }

      if (includeSelection && item.id === state.selectedBoardId) {
        ctx.strokeStyle = uiColors.accent;
        ctx.lineWidth = 2.5;
        ctx.setLineDash([7, 5]);
        ctx.strokeRect(-drawW * 0.5 - 4, -drawH * 0.5 - 4, drawW + 8, drawH + 8);
        ctx.setLineDash([]);
        ctx.fillStyle = uiColors.accent;
        ctx.beginPath();
        ctx.arc(drawW * 0.5 + 4, drawH * 0.5 + 4, 8, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.restore();
    }

    if (!ordered.length) {
      ctx.save();
      ctx.fillStyle = theme.captionCss;
      ctx.textAlign = "center";
      ctx.font = 'italic 28px Georgia, "Times New Roman", serif';
      ctx.fillText("Your Die-Cut Vinyl Sticker Sheet", BOARD_W * 0.5, BOARD_H * 0.46);
      ctx.font = "18px sans-serif";
      ctx.fillText(
        "Cut out a sticker on the mat and click Add to Sheet →",
        BOARD_W * 0.5,
        BOARD_H * 0.53,
      );
      ctx.restore();
    }
  }

  function renderBoardNow() {
    state.boardPending = false;
    renderBoardToCanvas(boardCanvas, { includeSelection: true });
  }

  function scheduleBoardRender() {
    if (state.boardPending) return;
    state.boardPending = true;
    requestAnimationFrame(renderBoardNow);
  }

  // ── Image Loading & Committing ─────────────────────────────────────────────

  function commitLoadedRgba({
    rgba,
    naturalWidth,
    naturalHeight,
    width,
    height,
    sampleId,
    label,
    attribution,
    sourceMeta = null,
  }) {
    state.sourceSeq += 1;
    state.sampleId = sampleId;
    state.sourceLabel = label;
    state.sourceAttribution = attribution;
    state.sourceMeta = sourceMeta;
    state.naturalWidth = naturalWidth;
    state.naturalHeight = naturalHeight;
    state.width = width;
    state.height = height;
    state.sourceRgba = rgba;
    state.imageKey = `sf-${state.sourceSeq}-${width}x${height}`;

    sourceCanvas.width = width;
    sourceCanvas.height = height;
    sourceCtx = sourceCanvas.getContext("2d", { willReadFrequently: true });
    sourceCtx.putImageData(new ImageData(rgba, width, height), 0, 0);

    state.rawDetections = [];
    state.proposals = [];
    state.selectedProposalId = null;
    state.rtdetrMetrics = null;
    state.points = [];
    state.embeddedKey = "";
    state.samMetrics = null;
    if (state.samResult?.overlays) {
      for (const bmp of state.samResult.overlays) closeBitmapSafe(bmp);
    }
    state.samResult = null;
    state.cutSticker = null;

    renderSampleCredit();
    renderProposals();
    renderCandidates();
    void rebuildStickerCutout();
    stageCaptionEl.textContent =
      `${label} (${naturalWidth}×${naturalHeight} → ${width}×${height} working grid)`;
    updateDiagnostics();
    scheduleWorkbenchRender();
    scheduleBoardRender();
    syncControls();
  }

  async function selectSample(sampleId) {
    const plate = getSamplePlateById(sampleId);
    const mySource = state.sourceSeq + 1;
    clearInputError();
    try {
      const res = await fetch(plate.relSrc);
      if (!res.ok) throw new Error(`Sample image HTTP ${res.status}`);
      const blob = await res.blob();
      const bmp = await createImageBitmap(blob);
      try {
        const dims = computeWorkingDimensions(bmp.width, bmp.height, MAX_WORKING_SIDE);
        const tmp = document.createElement("canvas");
        tmp.width = dims.width;
        tmp.height = dims.height;
        const tctx = tmp.getContext("2d", { willReadFrequently: true });
        tctx.fillStyle = "rgb(255 255 255)";
        tctx.fillRect(0, 0, dims.width, dims.height);
        tctx.drawImage(bmp, 0, 0, dims.width, dims.height);
        const rgba = new Uint8ClampedArray(tctx.getImageData(0, 0, dims.width, dims.height).data);
        if (state.sourceSeq + 1 !== mySource && state.sourceRgba) return;
        commitLoadedRgba({
          rgba,
          naturalWidth: bmp.width,
          naturalHeight: bmp.height,
          width: dims.width,
          height: dims.height,
          sampleId: plate.id,
          label: plate.label,
          attribution: plate.attribution,
          sourceMeta: plate,
        });
      } finally {
        bmp.close();
      }

      if (!state.packing) {
        if (state.ready.stage1) void runProposalScan();
        if (state.ready.stage2) void ensureSamEmbedded();
      }
    } catch (err) {
      handleInputError(err);
    }
  }

  async function handleFiles(files, verb = "Loaded image") {
    const file = Array.from(files || []).find((f) => f);
    if (!file) return;
    if (file.type && !file.type.startsWith("image/")) {
      handleInputError(new Error(`Unsupported file type "${file.type}". Please choose an image.`));
      return;
    }
    if (file.size > MAX_UPLOAD_BYTES) {
      handleInputError(
        new Error(
          `Image (${formatByteSize(file.size)}) exceeds the ${
            formatByteSize(MAX_UPLOAD_BYTES)
          } local limit.`,
        ),
      );
      return;
    }
    const myUpload = ++state.uploadSeq;
    state.readingFile = true;
    syncControls();
    const objUrl = URL.createObjectURL(file);
    try {
      const img = await new Promise((resolve, reject) => {
        const elImg = new Image();
        elImg.onload = () => resolve(elImg);
        elImg.onerror = () => reject(new Error("Could not decode image file."));
        elImg.src = objUrl;
      });
      if (myUpload !== state.uploadSeq) return;
      validateImageDimensions(img.naturalWidth, img.naturalHeight);
      const dims = computeWorkingDimensions(img.naturalWidth, img.naturalHeight, MAX_WORKING_SIDE);
      const tmp = document.createElement("canvas");
      tmp.width = dims.width;
      tmp.height = dims.height;
      const tctx = tmp.getContext("2d", { willReadFrequently: true });
      tctx.fillStyle = "rgb(255 255 255)";
      tctx.fillRect(0, 0, dims.width, dims.height);
      tctx.drawImage(img, 0, 0, dims.width, dims.height);
      const rgba = new Uint8ClampedArray(tctx.getImageData(0, 0, dims.width, dims.height).data);

      commitLoadedRgba({
        rgba,
        naturalWidth: img.naturalWidth,
        naturalHeight: img.naturalHeight,
        width: dims.width,
        height: dims.height,
        sampleId: null,
        label: file.name || "Custom image",
        attribution: `${verb}: ${file.name || "local file"} (0 bytes uploaded)`,
        sourceMeta: null,
      });
      setStatus(`${verb} (${dims.width}×${dims.height}).`, "ok");

      if (!state.packing) {
        if (state.ready.stage1) void runProposalScan();
        if (state.ready.stage2) void ensureSamEmbedded();
      }
    } catch (err) {
      handleInputError(err);
    } finally {
      URL.revokeObjectURL(objUrl);
      if (myUpload === state.uploadSeq) {
        state.readingFile = false;
        syncControls();
      }
    }
  }

  // ── Stage 1: RT-DETRv2 Automatic Object Proposals ──────────────────────────

  async function runProposalScan({ force = false } = {}) {
    if (!state.ready.stage1 || !state.sourceRgba || state.hasInputError || state.readingFile) {
      return null;
    }
    if (!force && state.busy.detect) {
      return null;
    }
    const mySeq = ++state.detectSeq;
    const myKey = state.imageKey;
    const d1 = clients.stage1.disposeSeq;
    const isStale = () =>
      mySeq !== state.detectSeq || myKey !== state.imageKey || d1 !== clients.stage1.disposeSeq;

    state.busy.detect = true;
    updateDiagnostics();
    syncControls();
    setStatus("Stage 1 (RT-DETRv2): scanning photo for clickable object proposals…");

    try {
      const dataUrl = sourceCanvas.toDataURL("image/png");
      const res = await clients.stage1.request("run", { image: dataUrl });
      if (isStale()) return null;

      state.rawDetections = Array.isArray(res.detections) ? res.detections : [];
      state.rtdetrMetrics = {
        device: res.device || "wasm",
        ms: Number(res.ms) || 0,
        totalRaw: state.rawDetections.length,
      };
      state.proposals = filterAndRankProposals(
        state.rawDetections,
        state.proposalThreshold,
        state.width,
        state.height,
      );
      renderProposals();
      updateDiagnostics();
      scheduleWorkbenchRender();

      if (state.proposals.length > 0) {
        setStatus(
          `RT-DETRv2 found ${state.proposals.length} object proposal${
            state.proposals.length === 1 ? "" : "s"
          } in ${state.rtdetrMetrics.ms} ms — click any box or tap to cut.`,
          "ok",
        );
        // Auto-segment top proposal if Stage 2 is ready and user hasn't clicked manually yet.
        if (state.ready.stage2 && !state.points.length && !state.packing) {
          void activateProposal(state.proposals[0]);
        }
      } else {
        setStatus(
          `RT-DETRv2 scanned in ${state.rtdetrMetrics.ms} ms (0 boxes ≥ ${
            state.proposalThreshold.toFixed(2)
          }). Click anywhere on the photo to prompt SAM.`,
          "neutral",
        );
      }
      return state.proposals;
    } catch (err) {
      if (isStale() || isDisposedError(err)) return null;
      setStatus(`Stage 1 (RT-DETRv2) scan failed: ${String(err?.message || err)}`, "err");
      return null;
    } finally {
      if (mySeq === state.detectSeq) {
        state.busy.detect = false;
        updateDiagnostics();
        syncControls();
      }
    }
  }

  // ── Stage 2: SAM ViT-Base Embeddings + Point Segmentation ──────────────────

  async function ensureSamEmbedded() {
    if (!state.ready.stage2 || !state.sourceRgba || state.hasInputError || state.readingFile) {
      return false;
    }
    if (state.embeddedKey === state.imageKey) return true;

    const mySeq = ++state.embedSeq;
    const myKey = state.imageKey;
    const d2 = clients.stage2.disposeSeq;
    const isStale = () =>
      mySeq !== state.embedSeq || myKey !== state.imageKey || d2 !== clients.stage2.disposeSeq;

    state.busy.embed = true;
    updateDiagnostics();
    syncControls();
    setStatus("Stage 2 (SAM ViT-Base): encoding ViT-B/16 image embeddings…");

    try {
      const rgbaCopy = new Uint8ClampedArray(state.sourceRgba);
      const res = await clients.stage2.request(
        "embed",
        {
          imageKey: myKey,
          rgba: rgbaCopy,
          width: state.width,
          height: state.height,
        },
        [rgbaCopy.buffer],
      );
      if (isStale()) return false;

      state.embeddedKey = myKey;
      state.samMetrics = {
        ...(state.samMetrics || {}),
        device: res.device || "wasm",
        encodeMs: Number(res.ms) || 0,
        embeddingDims: res.embeddingDims || [1, 256, 64, 64],
      };
      updateDiagnostics();
      setStatus(
        `SAM ViT-Base encoded in ${state.samMetrics.encodeMs} ms — clicks now decode in milliseconds.`,
        "ok",
      );
      return true;
    } catch (err) {
      if (isStale() || isDisposedError(err)) return false;
      setStatus(`Stage 2 (SAM ViT-Base) encode failed: ${String(err?.message || err)}`, "err");
      return false;
    } finally {
      if (mySeq === state.embedSeq) {
        state.busy.embed = false;
        updateDiagnostics();
        syncControls();
      }
    }
  }

  async function runSamSegment() {
    if (!state.ready.stage2 || !state.sourceRgba || !state.points.length) return null;
    clearInputError();

    const embedded = await ensureSamEmbedded();
    if (!embedded) return null;

    const mySeq = ++state.segSeq;
    const myKey = state.imageKey;
    const d2 = clients.stage2.disposeSeq;
    const isStale = () =>
      mySeq !== state.segSeq || myKey !== state.imageKey || d2 !== clients.stage2.disposeSeq;

    state.busy.segment = true;
    updateDiagnostics();
    syncControls();
    setStatus("Stage 2 (SAM ViT-Base): decoding Sub-part / Part / Whole masks…");

    try {
      const res = await clients.stage2.request("segment", {
        points: state.points.map((p) => ({ x: p.x, y: p.y, label: p.label })),
        overlayRgb: [63, 53, 232],
      });
      if (isStale()) {
        closeMessageBitmaps(res);
        return null;
      }

      if (state.samResult?.overlays) {
        for (const bmp of state.samResult.overlays) closeBitmapSafe(bmp);
      }
      state.samResult = res;
      state.chosenCandidate = Number.isInteger(res.bestIndex) ? res.bestIndex : 2;
      state.samMetrics = {
        ...(state.samMetrics || {}),
        device: res.device || "wasm",
        segmentMs: Number(res.ms) || 0,
        scores: Array.from(res.scores || []),
        chosenCandidate: state.chosenCandidate,
      };
      renderCandidates();
      await rebuildStickerCutout();
      setStatus(
        `Cutout ready (${MASK_LAYER_LABELS[state.chosenCandidate] || "Mask"}, IoU ${
          (res.scores?.[state.chosenCandidate] ?? 0).toFixed(2)
        }) in ${state.samMetrics.segmentMs} ms — Add to Board or refine with Include/Exclude clicks.`,
        "ok",
      );
      return res;
    } catch (err) {
      if (isStale() || isDisposedError(err)) return null;
      setStatus(`SAM segmentation failed: ${String(err?.message || err)}`, "err");
      return null;
    } finally {
      if (mySeq === state.segSeq) {
        state.busy.segment = false;
        updateDiagnostics();
        syncControls();
      }
    }
  }

  async function activateProposal(prop) {
    if (!prop) return null;
    state.selectedProposalId = prop.id;
    state.points = [{ ...prop.centerPoint }];
    renderProposals();
    scheduleWorkbenchRender();
    if (!state.ready.stage2) {
      setStatus(
        `Selected "${prop.label}" (${
          Math.round(prop.score * 100)
        }%). Load the local cutout model in Engine & Local Models below to create a sticker.`,
      );
      syncControls();
      return null;
    }
    return runSamSegment();
  }

  // ── Stamping Stickers & Captions onto Tactile Collage Board ────────────────

  function renderSheetStrip() {
    if (!stickerSheetStripEl) return;
    if (!state.boardItems.length) {
      stickerSheetStripEl.replaceChildren(
        el("span", {
          class: "sf-sheet-empty",
          textContent:
            "Sticker sheet is empty — stamp a die-cut sticker or caption badge to build your sheet.",
        }),
      );
      return;
    }
    const ordered = normalizeStickerZOrder(state.boardItems);
    stickerSheetStripEl.replaceChildren(
      ...ordered.map((item, idx) => {
        const sprite = state.boardRenderMap.get(item.id);
        const thumbWrap = el("span", { class: "sf-sheet-thumb-box", "aria-hidden": "true" });
        if (sprite && typeof sprite.toDataURL === "function") {
          thumbWrap.append(
            el("img", {
              src: sprite.toDataURL("image/png"),
              alt: "",
              class: "sf-sheet-thumb-img",
            }),
          );
        }
        const btn = el(
          "button",
          {
            type: "button",
            class: "sf-sheet-chip",
            "aria-pressed": String(item.id === state.selectedBoardId),
            title: `Select layer ${idx + 1}: ${item.label}`,
          },
          thumbWrap,
          el(
            "span",
            { class: "sf-sheet-chip-text" },
            el("strong", { textContent: item.label }),
            el("span", {
              textContent: `${Math.round(item.scale * 100)}% · ${Math.round(item.rotationDeg)}°`,
            }),
          ),
        );
        btn.addEventListener("click", () => {
          state.selectedBoardId = item.id;
          renderSheetStrip();
          scheduleBoardRender();
          syncControls();
          announceBoard(`Selected ${item.label} on sticker sheet.`);
        });
        return btn;
      }),
    );
  }

  function commitBoardMutation(nextItems, nextSelectedId, announceText) {
    const normalized = normalizeStickerZOrder(nextItems);
    state.boardItems = normalized;
    state.boardHistory = pushBoardHistory(state.boardHistory, normalized);
    state.selectedBoardId = nextSelectedId;
    renderSheetStrip();
    updateDiagnostics();
    scheduleBoardRender();
    syncControls();
    if (announceText) announceBoard(announceText);
  }

  function stampCurrentSticker() {
    if (!state.cutSticker) return null;
    const sticker = state.cutSticker;
    const id = `stk-${++state.boardCounter}`;
    const sprite = document.createElement("canvas");
    sprite.width = sticker.width;
    sprite.height = sticker.height;
    sprite.getContext("2d").putImageData(
      new ImageData(new Uint8ClampedArray(sticker.rgba), sticker.width, sticker.height),
      0,
      0,
    );
    state.boardRenderMap.set(id, sprite);

    // Fit sensibly on 1200x900 board with subtle playful tilt variation
    const targetMax = 340;
    const baseScale = Math.min(1, targetMax / Math.max(sticker.width, sticker.height));
    const idx = state.boardItems.length;
    const offsets = [
      [0.34, 0.48, -6],
      [0.64, 0.48, 5],
      [0.50, 0.54, -2],
      [0.42, 0.38, 8],
    ];
    const [ox, oy, rot] = offsets[idx % offsets.length];
    const activeProp = state.proposals.find((p) => p.id === state.selectedProposalId);
    const label = activeProp ? activeProp.label : `${state.sourceLabel} cutout`;

    const item = createStickerItem({
      id,
      kind: "cutout",
      label,
      width: sticker.width,
      height: sticker.height,
      x: ox,
      y: oy,
      scale: baseScale,
      rotationDeg: rot,
      zIndex: state.boardItems.length + 1,
      borderPx: sticker.borderPx,
      themeId: sticker.themeId,
      glossySheen: sticker.glossySheen,
      shadowElevation: state.shadowElevation,
      contourPathD: sticker.contour.pathD,
      vertexCount: sticker.contour.vertexCount,
    });

    commitBoardMutation(
      [...state.boardItems, item],
      id,
      `Stamped "${label}" vinyl sticker onto collage board.`,
    );
    setStatus(`Stamped "${label}" onto the collage board. Drag, scale, or rotate it!`, "ok");
    return item;
  }

  function stampCaptionSticker() {
    const raw = (captionTextInput.value || "").trim() || "LOCAL WEB AI";
    const text = raw.slice(0, 32);
    const theme = getVinylThemeById(
      state.vinylThemeId === "transparent" ? "indigo" : state.vinylThemeId,
    );
    const id = `cap-${++state.boardCounter}`;

    const sprite = document.createElement("canvas");
    const tmpCtx = sprite.getContext("2d");
    tmpCtx.font = "700 34px Georgia, serif";
    const tw = Math.ceil(tmpCtx.measureText(text).width);
    const sw = Math.max(180, tw + 64);
    const sh = 86;
    sprite.width = sw;
    sprite.height = sh;

    const sctx = sprite.getContext("2d");
    const r = 24;
    sctx.beginPath();
    sctx.roundRect(4, 4, sw - 8, sh - 8, r);
    sctx.fillStyle = theme.fillCss;
    sctx.fill();
    sctx.lineWidth = 4;
    sctx.strokeStyle = theme.strokeCss;
    sctx.stroke();

    sctx.fillStyle = theme.textCss;
    sctx.font = "700 34px Georgia, serif";
    sctx.textAlign = "center";
    sctx.textBaseline = "middle";
    sctx.fillText(text, sw / 2, sh / 2 + 1);

    state.boardRenderMap.set(id, sprite);
    const item = createStickerItem({
      id,
      kind: "caption",
      label: `Caption: ${text}`,
      text,
      width: sw,
      height: sh,
      x: 0.5,
      y: 0.82,
      scale: 1,
      rotationDeg: -3,
      zIndex: state.boardItems.length + 1,
      borderPx: 8,
      themeId: theme.id,
      glossySheen: false,
      shadowElevation: state.shadowElevation,
      contourPathD: `M 4 4 L ${sw - 4} 4 L ${sw - 4} ${sh - 4} L 4 ${sh - 4} Z`,
      vertexCount: 4,
    });

    commitBoardMutation(
      [...state.boardItems, item],
      id,
      `Stamped caption sticker "${text}" onto board.`,
    );
    setStatus(`Stamped caption sticker "${text}".`, "ok");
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
    if (state.hasInputError || state.readingFile || !state.sourceRgba) return;
    if (stageId === "stage1" && !state.rtdetrMetrics && !state.busy.detect) {
      void runProposalScan();
    } else if (
      stageId === "stage2" &&
      !state.packing &&
      state.embeddedKey !== state.imageKey &&
      !state.busy.embed
    ) {
      void ensureSamEmbedded().then((ok) => {
        if (ok && state.proposals.length && !state.points.length) {
          void activateProposal(state.proposals[0]);
        }
      });
    }
  }

  function onStageDispose(stageId) {
    const now = performance.now();
    if (stageId === "stage1") s1ReleasedAt = now;
    if (stageId === "stage2") s2ReleasedAt = now;

    state.ready[stageId] = false;
    if (stageId === "stage1") {
      state.detectSeq += 1;
      state.busy.detect = false;
    } else if (stageId === "stage2") {
      state.embedSeq += 1;
      state.segSeq += 1;
      state.embeddedKey = "";
      state.busy.embed = false;
      state.busy.segment = false;
    }
    if (!state.hasInputError) {
      setStatus(formatSiblingReleaseMessage(stageId), "neutral");
    }
    updateDiagnostics();
    syncControls();
  }

  function onStageError(stageId, err) {
    state.ready[stageId] = false;
    if (stageId === "stage1") state.busy.detect = false;
    else {
      state.busy.embed = false;
      state.busy.segment = false;
    }
    updateDiagnostics();
    syncControls();
    setStatus(`${STAGE_LABELS[stageId] || stageId} failed: ${String(err?.message || err)}`, "err");
  }

  loaders.stage1 = createModelLoader({
    mount: $("loader-stage1"),
    group: false,
    label: "Stage 1 · RT-DETRv2 Proposals",
    model: {
      modelId: "onnx-community/rtdetr_v2_r18vd-ONNX",
      runtime: "transformers.js",
      dtype: RTDETR_DTYPE,
      sizeMB: RTDETR_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => clients.stage1.load(onProgress),
    onReady: () => onStageReady("stage1"),
    onError: (err) => onStageError("stage1", err),
    dispose: () => clients.stage1.dispose("Stage 1 RT-DETRv2 released from memory"),
    onDispose: () => onStageDispose("stage1"),
  });

  loaders.stage2 = createModelLoader({
    mount: $("loader-stage2"),
    group: false,
    label: "Stage 2 · SAM ViT-Base Cutout",
    model: {
      modelId: "Xenova/sam-vit-base",
      runtime: "transformers.js",
      dtype: SAM_DTYPE,
      sizeMB: SAM_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => clients.stage2.load(onProgress),
    onReady: () => onStageReady("stage2"),
    onError: (err) => onStageError("stage2", err),
    dispose: () => clients.stage2.dispose("Stage 2 SAM ViT-Base released from memory"),
    onDispose: () => onStageDispose("stage2"),
  });

  for (const [id, ldr] of Object.entries(loaders)) {
    ldr.subscribe((snap) => {
      state.stageSnap[id] = snap;
      state.ready[id] = Boolean(snap?.isReady);
      const isTransfer = snap?.state === "downloading" || snap?.state === "initialising";
      if (isTransfer && !state.packing) {
        const pct = Number.isFinite(snap?.progress?.percent) ? snap.progress.percent : null;
        setForgeProgress(pct != null ? pct / 100 : 0, pct == null);
        const label = id === "stage1" ? "RT-DETRv2" : "SAM ViT-Base";
        setStatus(
          pct != null ? `Downloading ${label} (${pct}%)…` : `Initialising ${label} locally…`,
        );
      } else if (!isAnyTransferring()) {
        setForgeProgress(null);
      }
      syncControls();
    });
  }

  const packMount = document.querySelector("[data-model-pack]");
  if (packMount && typeof createModelPack === "function") {
    studioPack = createModelPack({
      mount: packMount,
      loaders: [loaders.stage1, loaders.stage2],
      title: `Local Vision Models (~${TOTAL_PACK_SIZE_MB} MB · RT-DETRv2 + SAM ViT-Base)`,
      description:
        "Downloads and initialises object detection (~21 MB) and cutout segmentation (105.99 MB) locally in shared browser storage.",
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
          setForgeProgress(
            pct != null ? pct / 100 : 0,
            Boolean(packSnap?.progress?.indeterminate) || pct == null,
          );
          if (pct != null) {
            setStatus(`Downloading & initialising local vision models (${pct}%)…`);
          } else if (packSnap.statusText) {
            setStatus(packSnap.statusText);
          }
        }
      }
      state.packing = isBusy;
      syncControls();
      if (wasPacking && !state.packing) {
        setForgeProgress(null);
        const wasTeardown = packTeardownSeen;
        packTeardownSeen = false;
        if (wasTeardown) return;
        queueMicrotask(() => {
          if (state.packing || state.hasInputError || state.readingFile || !state.sourceRgba) {
            return;
          }
          if (state.ready.stage1 && !state.rtdetrMetrics && !state.busy.detect) {
            void runProposalScan();
          }
          if (state.ready.stage2 && state.embeddedKey !== state.imageKey && !state.busy.embed) {
            void ensureSamEmbedded().then((ok) => {
              if (ok && state.proposals.length && !state.points.length) {
                void activateProposal(state.proposals[0]);
              }
            });
          }
        });
      }
    });
  }

  // ── Workbench Canvas Pointer & Keyboard Interaction ────────────────────────

  workbenchCanvas.addEventListener("contextmenu", (e) => e.preventDefault());

  workbenchCanvas.addEventListener("pointerdown", (e) => {
    if (!state.width || !state.height || anyBusy() || state.readingFile) return;
    if (e.button !== 0 && e.button !== 2) return;
    clearInputError();

    const rect = workbenchCanvas.getBoundingClientRect();
    const pt = projectClientToImage(e.clientX, e.clientY, rect, state.width, state.height);

    // If clicking an object proposal with left click when no points exist yet (or switching boxes)
    if (e.button === 0 && state.tool === "point-include" && state.points.length <= 1) {
      const hitProp = hitTestProposal(state.proposals, pt.nx, pt.ny);
      if (hitProp && hitProp.id !== state.selectedProposalId) {
        void activateProposal(hitProp);
        return;
      }
    }

    if (!state.ready.stage2) {
      setStatus(
        `Click Download & Detect (~${TOTAL_PACK_SIZE_MB} MB) above to enable click-to-cut segmentation.`,
      );
      return;
    }

    const label = e.button === 2 || state.tool === "point-exclude" ? 0 : 1;
    state.points.push({ x: pt.nx, y: pt.ny, label });
    scheduleWorkbenchRender();
    syncControls();
    void runSamSegment();
  });

  workbenchCanvas.addEventListener("keydown", (e) => {
    if (!state.width || !state.height) return;
    const step = e.shiftKey ? 0.08 : 0.03;
    if (e.key === "ArrowLeft") {
      e.preventDefault();
      state.kbdCursor.visible = true;
      state.kbdCursor.x = clampNumber(state.kbdCursor.x - step, 0, 1, 0.5);
      scheduleWorkbenchRender();
    } else if (e.key === "ArrowRight") {
      e.preventDefault();
      state.kbdCursor.visible = true;
      state.kbdCursor.x = clampNumber(state.kbdCursor.x + step, 0, 1, 0.5);
      scheduleWorkbenchRender();
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      state.kbdCursor.visible = true;
      state.kbdCursor.y = clampNumber(state.kbdCursor.y - step, 0, 1, 0.5);
      scheduleWorkbenchRender();
    } else if (e.key === "ArrowDown") {
      e.preventDefault();
      state.kbdCursor.visible = true;
      state.kbdCursor.y = clampNumber(state.kbdCursor.y + step, 0, 1, 0.5);
      scheduleWorkbenchRender();
    } else if (e.key === "Enter" && state.ready.stage2 && !anyBusy()) {
      e.preventDefault();
      state.kbdCursor.visible = true;
      const label = state.tool === "point-exclude" ? 0 : 1;
      state.points.push({ x: state.kbdCursor.x, y: state.kbdCursor.y, label });
      scheduleWorkbenchRender();
      void runSamSegment();
    }
  });

  // ── Collage Board Pointer & Keyboard Interaction ───────────────────────────

  let boardDrag = null;

  boardCanvas.addEventListener("pointerdown", (e) => {
    if (e.button !== 0 || !state.boardItems.length) return;
    const rect = boardCanvas.getBoundingClientRect();
    const pt = projectClientToImage(e.clientX, e.clientY, rect, BOARD_W, BOARD_H);
    const hit = hitTestSticker(state.boardItems, pt.x, pt.y, BOARD_W, BOARD_H);
    if (!hit) {
      state.selectedBoardId = null;
      renderSheetStrip();
      scheduleBoardRender();
      syncControls();
      return;
    }
    state.selectedBoardId = hit.id;
    renderSheetStrip();
    boardDrag = {
      id: hit.id,
      offsetX: hit.x - pt.nx,
      offsetY: hit.y - pt.ny,
      moved: false,
    };
    boardCanvas.dataset.dragging = "true";
    boardCanvas.setPointerCapture?.(e.pointerId);
    scheduleBoardRender();
    syncControls();
  });

  boardCanvas.addEventListener("pointermove", (e) => {
    if (!boardDrag) return;
    const rect = boardCanvas.getBoundingClientRect();
    const pt = projectClientToImage(e.clientX, e.clientY, rect, BOARD_W, BOARD_H);
    boardDrag.moved = true;
    state.boardItems = updateStickerTransform(state.boardItems, boardDrag.id, {
      x: pt.nx + boardDrag.offsetX,
      y: pt.ny + boardDrag.offsetY,
    });
    scheduleBoardRender();
  });

  const endBoardDrag = (e) => {
    if (!boardDrag) return;
    const finished = boardDrag;
    boardDrag = null;
    delete boardCanvas.dataset.dragging;
    try {
      boardCanvas.releasePointerCapture?.(e.pointerId);
    } catch {
      // Ignore if pointer capture already released.
    }
    if (finished.moved) {
      commitBoardMutation(
        state.boardItems,
        finished.id,
        `Moved ${getSelectedBoardItem()?.label || "sticker"} on board.`,
      );
    }
  };
  boardCanvas.addEventListener("pointerup", endBoardDrag);
  boardCanvas.addEventListener("pointercancel", endBoardDrag);

  boardCanvas.addEventListener("keydown", (e) => {
    const sel = getSelectedBoardItem();
    if (!sel) return;
    const moveStep = e.shiftKey ? 0.04 : 0.012;
    if (e.key === "ArrowLeft") {
      e.preventDefault();
      commitBoardMutation(
        updateStickerTransform(state.boardItems, sel.id, { x: sel.x - moveStep }),
        sel.id,
        `Nudged ${sel.label} left.`,
      );
    } else if (e.key === "ArrowRight") {
      e.preventDefault();
      commitBoardMutation(
        updateStickerTransform(state.boardItems, sel.id, { x: sel.x + moveStep }),
        sel.id,
        `Nudged ${sel.label} right.`,
      );
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      commitBoardMutation(
        updateStickerTransform(state.boardItems, sel.id, { y: sel.y - moveStep }),
        sel.id,
        `Nudged ${sel.label} up.`,
      );
    } else if (e.key === "ArrowDown") {
      e.preventDefault();
      commitBoardMutation(
        updateStickerTransform(state.boardItems, sel.id, { y: sel.y + moveStep }),
        sel.id,
        `Nudged ${sel.label} down.`,
      );
    } else if (e.key === "[" || e.key === "]") {
      e.preventDefault();
      const delta = e.key === "[" ? -6 : 6;
      commitBoardMutation(
        updateStickerTransform(state.boardItems, sel.id, {
          rotationDeg: sel.rotationDeg + delta,
        }),
        sel.id,
        `Rotated ${sel.label} to ${Math.round(sel.rotationDeg + delta)}°.`,
      );
    } else if (e.key === "=" || e.key === "+" || e.key === "-") {
      e.preventDefault();
      const delta = e.key === "-" ? -0.1 : 0.1;
      commitBoardMutation(
        updateStickerTransform(state.boardItems, sel.id, { scale: sel.scale + delta }),
        sel.id,
        `Scaled ${sel.label}.`,
      );
    } else if (e.key === "Delete" || e.key === "Backspace") {
      e.preventDefault();
      const remaining = state.boardItems.filter((it) => it.id !== sel.id);
      commitBoardMutation(
        remaining,
        remaining[remaining.length - 1]?.id || null,
        `Removed ${sel.label}.`,
      );
    }
  });

  // ── UI Bindings ────────────────────────────────────────────────────────────

  sampleStripEl.replaceChildren(
    ...SAMPLE_PLATES.map((plate) => {
      const img = el("img", {
        src: plate.relSrc,
        alt: plate.alt,
        title: plate.attribution,
        width: "52",
        height: "40",
        loading: "lazy",
        decoding: "async",
      });
      const btn = el(
        "button",
        {
          type: "button",
          class: "sf-sample-btn",
          "data-sample": plate.id,
          "aria-pressed": String(plate.id === state.sampleId),
        },
        img,
        el(
          "span",
          { class: "sf-sample-info" },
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

  vinylThemeRowEl.replaceChildren(
    ...VINYL_THEMES.map((t) => {
      const swatchStyle = t.id === "transparent"
        ? "background: transparent;"
        : `background: ${t.fillCss};`;
      const btn = el(
        "button",
        {
          type: "button",
          class: "sf-chip-btn",
          "data-vinyl": t.id,
          "aria-pressed": String(t.id === state.vinylThemeId),
        },
        el("span", { class: "sf-swatch", style: swatchStyle, "aria-hidden": "true" }),
        el("span", { textContent: t.label }),
      );
      btn.addEventListener("click", () => {
        state.vinylThemeId = t.id;
        syncControls();
        void rebuildStickerCutout();
      });
      return btn;
    }),
  );

  boardThemeSelect.replaceChildren(
    ...BOARD_THEMES.map((bt) => el("option", { value: bt.id, textContent: bt.label })),
  );
  boardThemeSelect.value = state.boardTheme;
  boardThemeSelect.addEventListener("change", () => {
    state.boardTheme = getBoardThemeById(boardThemeSelect.value).id;
    scheduleBoardRender();
    announceBoard(`Board theme changed to ${getBoardThemeById(state.boardTheme).label}.`);
  });

  proposalThresholdInput.addEventListener("input", () => {
    state.proposalThreshold = clampNumber(proposalThresholdInput.value, 0.15, 0.9, 0.35);
    state.proposals = filterAndRankProposals(
      state.rawDetections,
      state.proposalThreshold,
      state.width,
      state.height,
    );
    renderProposals();
    updateDiagnostics();
    scheduleWorkbenchRender();
    syncControls();
  });

  rescanBtn.addEventListener("click", async () => {
    if (state.ready.stage1) {
      void runProposalScan({ force: true });
      return;
    }
    if (studioPack?.triggerPrimaryAction) {
      await waitUntilSettled(studioPack);
      if (state.ready.stage1) {
        void runProposalScan({ force: true });
        return;
      }
      setStatus(
        `Downloading local vision models (~${TOTAL_PACK_SIZE_MB} MB, cached for offline reuse)…`,
      );
      setForgeProgress(0, true);
      await studioPack.triggerPrimaryAction();
      return;
    }
    if (loaders.stage1?.triggerPrimaryAction) {
      await waitUntilSettled(loaders.stage1);
      setStatus(`Downloading RT-DETRv2 (~${RTDETR_SIZE_MB} MB, cached for offline reuse)…`);
      setForgeProgress(0, true);
      await loaders.stage1.triggerPrimaryAction();
    }
  });

  for (const btn of toolGroupEl.querySelectorAll("button[data-tool]")) {
    btn.addEventListener("click", () => {
      state.tool = btn.dataset.tool || "point-include";
      syncControls();
    });
  }

  undoPointBtn.addEventListener("click", () => {
    if (!state.points.length || anyBusy()) return;
    state.points.pop();
    scheduleWorkbenchRender();
    if (state.points.length && state.ready.stage2) {
      void runSamSegment();
    } else {
      if (state.samResult?.overlays) {
        for (const bmp of state.samResult.overlays) closeBitmapSafe(bmp);
      }
      state.samResult = null;
      renderCandidates();
      void rebuildStickerCutout();
    }
  });

  clearPointsBtn.addEventListener("click", () => {
    if (anyBusy()) return;
    state.points = [];
    state.selectedProposalId = null;
    if (state.samResult?.overlays) {
      for (const bmp of state.samResult.overlays) closeBitmapSafe(bmp);
    }
    state.samResult = null;
    renderProposals();
    renderCandidates();
    void rebuildStickerCutout();
  });

  borderThicknessInput.addEventListener("input", () => {
    state.borderPx = clampNumber(borderThicknessInput.value, 0, 24, 10);
    syncControls();
    void rebuildStickerCutout();
  });

  glossyToggle.addEventListener("click", () => {
    state.glossySheen = !state.glossySheen;
    glossyToggle.setAttribute("aria-checked", String(state.glossySheen));
    void rebuildStickerCutout();
  });

  shadowToggle.addEventListener("click", () => {
    state.shadowElevation = !state.shadowElevation;
    shadowToggle.setAttribute("aria-checked", String(state.shadowElevation));
    void rebuildStickerCutout();
  });

  stampStickerBtn.addEventListener("click", async () => {
    if (state.cutSticker) {
      stampCurrentSticker();
      return;
    }
    if (!state.ready.stage2) {
      if (!state.ready.stage1 && studioPack?.triggerPrimaryAction) {
        await waitUntilSettled(studioPack);
        if (state.cutSticker) {
          stampCurrentSticker();
          return;
        }
        setStatus(
          `Downloading local vision models (~${TOTAL_PACK_SIZE_MB} MB, cached for offline reuse)…`,
        );
        setForgeProgress(0, true);
        await studioPack.triggerPrimaryAction();
        return;
      }
      if (loaders.stage2?.triggerPrimaryAction) {
        await waitUntilSettled(loaders.stage2);
        if (state.cutSticker) {
          stampCurrentSticker();
          return;
        }
        setStatus(
          `Downloading SAM ViT-Base (~${Math.round(SAM_SIZE_MB)} MB, cached for offline reuse)…`,
        );
        setForgeProgress(0, true);
        await loaders.stage2.triggerPrimaryAction();
      }
    }
  });

  stampCaptionBtn.addEventListener("click", () => {
    stampCaptionSticker();
  });

  stickerScaleInput.addEventListener("input", () => {
    const sel = getSelectedBoardItem();
    if (!sel) return;
    const nextScale = clampNumber(Number(stickerScaleInput.value) / 100, 0.25, 2.2, 1);
    state.boardItems = updateStickerTransform(state.boardItems, sel.id, { scale: nextScale });
    stickerScaleOut.textContent = `${Math.round(nextScale * 100)}%`;
    scheduleBoardRender();
  });
  stickerScaleInput.addEventListener("change", () => {
    const sel = getSelectedBoardItem();
    if (sel) commitBoardMutation(state.boardItems, sel.id, `Scaled ${sel.label}.`);
  });

  stickerRotateInput.addEventListener("input", () => {
    const sel = getSelectedBoardItem();
    if (!sel) return;
    const nextRot = clampNumber(stickerRotateInput.value, -180, 180, 0);
    state.boardItems = updateStickerTransform(state.boardItems, sel.id, { rotationDeg: nextRot });
    stickerRotateOut.textContent = `${Math.round(nextRot)}°`;
    scheduleBoardRender();
  });
  stickerRotateInput.addEventListener("change", () => {
    const sel = getSelectedBoardItem();
    if (sel) commitBoardMutation(state.boardItems, sel.id, `Rotated ${sel.label}.`);
  });

  bringForwardBtn.addEventListener("click", () => {
    const sel = getSelectedBoardItem();
    if (!sel) return;
    commitBoardMutation(
      reorderSticker(state.boardItems, sel.id, "forward"),
      sel.id,
      `Brought ${sel.label} forward.`,
    );
  });

  sendBackBtn.addEventListener("click", () => {
    const sel = getSelectedBoardItem();
    if (!sel) return;
    commitBoardMutation(
      reorderSticker(state.boardItems, sel.id, "backward"),
      sel.id,
      `Sent ${sel.label} backward.`,
    );
  });

  duplicateStickerBtn.addEventListener("click", () => {
    const sel = getSelectedBoardItem();
    if (!sel) return;
    const sprite = state.boardRenderMap.get(sel.id);
    const id = `dup-${++state.boardCounter}`;
    if (sprite) state.boardRenderMap.set(id, sprite);
    const copy = createStickerItem({
      ...sel,
      id,
      x: sel.x + 0.05,
      y: sel.y + 0.05,
      zIndex: state.boardItems.length + 1,
    });
    commitBoardMutation([...state.boardItems, copy], id, `Duplicated ${sel.label}.`);
  });

  deleteStickerBtn.addEventListener("click", () => {
    const sel = getSelectedBoardItem();
    if (!sel) return;
    const remaining = state.boardItems.filter((it) => it.id !== sel.id);
    commitBoardMutation(
      remaining,
      remaining[remaining.length - 1]?.id || null,
      `Deleted ${sel.label}.`,
    );
  });

  boardUndoBtn.addEventListener("click", () => {
    if (!canUndoBoard(state.boardHistory)) return;
    state.boardHistory = stepUndoBoard(state.boardHistory);
    state.boardItems = state.boardHistory.entries[state.boardHistory.index].map((it) => ({
      ...it,
    }));
    if (state.selectedBoardId && !state.boardItems.some((it) => it.id === state.selectedBoardId)) {
      state.selectedBoardId = state.boardItems[state.boardItems.length - 1]?.id || null;
    }
    renderSheetStrip();
    updateDiagnostics();
    scheduleBoardRender();
    syncControls();
    announceBoard("Undid board change.");
  });

  boardRedoBtn.addEventListener("click", () => {
    if (!canRedoBoard(state.boardHistory)) return;
    state.boardHistory = stepRedoBoard(state.boardHistory);
    state.boardItems = state.boardHistory.entries[state.boardHistory.index].map((it) => ({
      ...it,
    }));
    if (state.selectedBoardId && !state.boardItems.some((it) => it.id === state.selectedBoardId)) {
      state.selectedBoardId = state.boardItems[state.boardItems.length - 1]?.id || null;
    }
    renderSheetStrip();
    updateDiagnostics();
    scheduleBoardRender();
    syncControls();
    announceBoard("Redid board change.");
  });

  clearBoardBtn.addEventListener("click", () => {
    if (!state.boardItems.length) return;
    commitBoardMutation([], null, "Cleared all stickers from board.");
  });

  // ── Exports: Individual PNG, Vector SVG, Print Sheet PNG, Clipboard, JSON ──

  downloadStickerPngBtn.addEventListener("click", async () => {
    if (!state.cutSticker) return;
    try {
      const exportCanvas = document.createElement("canvas");
      paintStickerCanvas(exportCanvas, cutCanvas, {
        width: state.cutSticker.width,
        height: state.cutSticker.height,
        shadowElevation: state.shadowElevation,
      });
      const encoded = await encodeCanvasBlob(exportCanvas, { mime: "image/png" });
      triggerBlobDownload(
        `sticker-forge-${state.sampleId || "cutout"}.png`,
        encoded.blob,
        "image/png",
      );
      setStatus(`Downloaded transparent sticker PNG (${formatByteSize(encoded.bytes)}).`, "ok");
    } catch (err) {
      setStatus(`Sticker PNG export failed: ${String(err?.message || err)}`, "err");
    }
  });

  downloadStickerSvgBtn.addEventListener("click", () => {
    if (!state.cutSticker) return;
    const activeProp = state.proposals.find((p) => p.id === state.selectedProposalId);
    const svgMarkup = buildStickerSvg({
      width: state.cutSticker.width,
      height: state.cutSticker.height,
      contourPathD: state.cutSticker.contour.pathD,
      imageDataUrl: cutCanvas.toDataURL("image/png"),
      themeId: state.cutSticker.themeId,
      borderPx: state.cutSticker.borderPx,
      glossySheen: state.cutSticker.glossySheen,
      label: activeProp ? activeProp.label : state.sourceLabel,
    });
    triggerBlobDownload(
      `sticker-forge-${state.sampleId || "cutout"}.svg`,
      svgMarkup,
      "image/svg+xml;charset=utf-8",
    );
    setStatus(
      `Downloaded vector die-cut SVG (${state.cutSticker.contour.vertexCount} Marching Squares contour vertices).`,
      "ok",
    );
  });

  exportSheetPngBtn.addEventListener("click", async () => {
    if (!state.boardItems.length) return;
    try {
      const exportCanvas = document.createElement("canvas");
      renderBoardToCanvas(exportCanvas, { includeSelection: false });
      const encoded = await encodeCanvasBlob(exportCanvas, { mime: "image/png" });
      triggerBlobDownload(
        `sticker-forge-sheet-${state.boardItems.length}up.png`,
        encoded.blob,
        "image/png",
      );
      setStatus(
        `Downloaded ${BOARD_W}×${BOARD_H} Print Sheet PNG (${formatByteSize(encoded.bytes)}).`,
        "ok",
      );
    } catch (err) {
      setStatus(`Print Sheet export failed: ${String(err?.message || err)}`, "err");
    }
  });

  copyBoardBtn.addEventListener("click", async () => {
    if (!state.boardItems.length) return;
    if (!navigator.clipboard?.write || typeof ClipboardItem === "undefined") {
      setStatus("Clipboard image copy is unavailable in this browser context.", "err");
      return;
    }
    try {
      const exportCanvas = document.createElement("canvas");
      renderBoardToCanvas(exportCanvas, { includeSelection: false });
      const encoded = await encodeCanvasBlob(exportCanvas, { mime: "image/png" });
      await navigator.clipboard.write([new ClipboardItem({ "image/png": encoded.blob })]);
      setStatus(`Copied ${BOARD_W}×${BOARD_H} Print Sheet PNG to clipboard.`, "ok");
    } catch (err) {
      setStatus(`Clipboard copy failed: ${String(err?.message || err)}`, "err");
    }
  });

  exportRecipeJsonBtn.addEventListener("click", () => {
    if (!state.sourceRgba) return;
    const json = formatStickerRecipeJson({
      sourceId: state.sampleId || "custom",
      sourceLabel: state.sourceLabel,
      sourceAttribution: state.sourceAttribution,
      imageWidth: state.width,
      imageHeight: state.height,
      boardTheme: state.boardTheme,
      rtdetrMetrics: state.rtdetrMetrics,
      samMetrics: state.samMetrics,
      stickers: state.boardItems,
    });
    triggerBlobDownload(
      `sticker-forge-${state.sampleId || "recipe"}.json`,
      json,
      "application/json;charset=utf-8",
    );
    setStatus("Downloaded Sticker Forge recipe JSON (with upstreamModels provenance).", "ok");
  });

  // ── Upload, Drag-Drop (no stopPropagation), Paste, LaunchQueue ──────────────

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
      }). Frame your object and click Capture Photo.`;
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
      sourceMeta: null,
    });
    setStatus("Captured photo locally. Scanning for object proposals…", "ok");
    if (!state.packing) {
      if (state.ready.stage1) void runProposalScan();
      if (state.ready.stage2) void ensureSamEmbedded();
    }
  });
  cameraCloseBtn.addEventListener("click", () => {
    stopCameraPreview();
    cameraDialog.close?.();
    cameraDialog.removeAttribute("open");
  });
  cameraDialog.addEventListener("close", stopCameraPreview);

  const webMcp = registerStickerForgeWebMcpTools({
    selectSample,
    segmentPoint: async ({ x, y, label = 1 }) => {
      if (!state.ready.stage2) return { ok: false, error: "Stage 2 SAM ViT-Base not loaded" };
      state.points.push({
        x: clampNumber(x, 0, 1, 0.5),
        y: clampNumber(y, 0, 1, 0.5),
        label: label === 0 ? 0 : 1,
      });
      const res = await runSamSegment();
      return {
        ok: Boolean(res),
        scores: res?.scores || [],
        bestIndex: res?.bestIndex ?? 0,
        contourVertices: state.cutSticker?.contour?.vertexCount ?? 0,
      };
    },
    stampSticker: () => {
      const item = stampCurrentSticker();
      return { ok: Boolean(item), stickerId: item?.id || null, total: state.boardItems.length };
    },
    getDiagnostics: () => ({
      width: state.width,
      height: state.height,
      proposals: state.proposals.map((p) => ({ label: p.label, score: p.score })),
      samMetrics: state.samMetrics,
      contourVertices: state.cutSticker?.contour?.vertexCount ?? 0,
      boardCount: state.boardItems.length,
    }),
  });

  window.addEventListener("pagehide", () => {
    stopCameraPreview();
    cleanupPaste();
    webMcp.cleanup();
    clients.stage1.dispose("Page unloading");
    clients.stage2.dispose("Page unloading");
    if (state.samResult?.overlays) {
      for (const bmp of state.samResult.overlays) closeBitmapSafe(bmp);
    }
    revokePendingDownloads();
  });

  // Boot initial curated zero-person sample plate
  renderSheetStrip();
  void selectSample(SAMPLE_PLATES[0].id);

  return {
    state,
    clients,
    loaders,
    studioPack,
    selectSample,
    handleFiles,
    runProposalScan,
    ensureSamEmbedded,
    runSamSegment,
    activateProposal,
    stampCurrentSticker,
    stampCaptionSticker,
    clearInputError,
  };
}
