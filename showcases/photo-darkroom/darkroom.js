// Interactive 4-stage local restoration studio controller for /showcases/photo-darkroom/
// ("Photo Darkroom & Restoration Lab").
//
// Chains FOUR existing built ONNX workers with ZERO weight duplication (shared Cache Storage):
//   Stage 1: ../../models/iat-low-light-enhancement/worker.js    ("Pezhgorski/IAT-ONNX", ~1 MB, Apache-2.0)
//   Stage 2: ../../models/microdehaze-image-dehazing/worker.js   ("Vive-k-kumar/micro-dehaze-net", ~4 MB, MIT)
//   Stage 3: ../../models/uvdoc-document-dewarping/worker.js     ("PaddlePaddle/UVDoc_onnx", ~30 MB, Apache-2.0)
//   Stage 4: ../../models/real-esrgan-super-resolution/worker.js ("SceneWorks/real-esrgan-onnx", ~67 MB, BSD-3-Clause)
//
// Zero DOM access at module top-level so Node unit tests can import FifoStageClient,
// CameraCaptureController, loadUploadedImage, encodeCanvasBlob, and exportCanvasWithSnapshot cleanly.

import {
  ALL_STAGES_SIZE_MB,
  buildDegradedSourceRgba,
  captureExportSnapshot,
  clampNumber,
  compositeCachedRecipe,
  computeLoupeViewport,
  computeOpticalDelta,
  computeWorkingDimensions,
  createDefaultRecipe,
  DARKROOM_PRESETS,
  EXPORT_FORMATS,
  FAST_PACK_SIZE_MB,
  formatByteSize,
  formatDarkroomRecipeJson,
  getPresetById,
  INSPECT_LAYERS,
  MAX_WORKING_SIDE,
  planRecipeExecution,
  projectClientToImage,
  RESTORATION_STAGES,
  STAGE_BY_ID,
  STAGE_IDS,
  validateImageDimensions,
} from "./darkroom-core.mjs";

export const STAGE_WORKER_URLS = Object.freeze({
  iat: new URL("../../models/iat-low-light-enhancement/worker.js", import.meta.url),
  dehaze: new URL("../../models/microdehaze-image-dehazing/worker.js", import.meta.url),
  uvdoc: new URL("../../models/uvdoc-document-dewarping/worker.js", import.meta.url),
  esrgan: new URL("../../models/real-esrgan-super-resolution/worker.js", import.meta.url),
});

const BITMAP_RESULT_FIELDS = Object.freeze([
  "enhancedBmp",
  "gainBmp",
  "dehazedBmp",
  "hazeBmp",
  "flatBmp",
  "esrBmp",
  "bicBmp",
  "deltaBmp",
  "bitmap",
]);

export function closeBitmapSafe(bmp) {
  if (bmp && typeof bmp.close === "function") {
    try {
      bmp.close();
    } catch { /* ignore */ }
  }
}

export function closeResultBitmaps(msg) {
  if (!msg || typeof msg !== "object") return;
  for (const key of BITMAP_RESULT_FIELDS) {
    if (msg[key]) closeBitmapSafe(msg[key]);
  }
}

function createDisposedError(message) {
  const err = new Error(message);
  err.code = "DISPOSED";
  return err;
}

export function isDisposedError(err) {
  return Boolean(err && err.code === "DISPOSED");
}

// ── Hardened FIFO-Serialized Stage Worker Client ────────────────────────────────────────────────

export class FifoStageClient {
  constructor({
    stageId,
    workerUrl,
    label = stageId,
    modelId = "",
    workerFactory = null,
  }) {
    this.stageId = stageId;
    this.workerUrl = workerUrl;
    this.label = label;
    this.modelId = modelId;
    this._workerFactory = workerFactory;

    this.worker = null;
    this.ready = false;
    this.device = "wasm";
    this.onProgress = null;
    this.disposeSeq = 0;

    this._loading = false;
    this._loadWaiters = [];
    this._pending = new Map();
    this._running = false;
    this._runQueue = [];
    this._id = 0;
  }

  _ensureWorker() {
    if (this.worker) return this.worker;
    const worker = this._workerFactory
      ? this._workerFactory(this.workerUrl)
      : new Worker(this.workerUrl, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._terminateWorker(worker);
      this._rejectAll(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) {
        closeResultBitmaps(e.data);
        return;
      }
      this._onMessage(e.data, worker);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || `${this.label} worker crashed or failed to start`));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error(`${this.label} worker sent an unreadable message`));
    });

    this.worker = worker;
    return worker;
  }

  _terminateWorker(worker) {
    if (this.worker === worker) {
      this.worker = null;
    }
    this.ready = false;
    this._loading = false;
    if (!worker) return;
    try {
      worker.terminate();
    } catch { /* ignore */ }
  }

  _rejectAll(err) {
    this._running = false;

    const waiters = this._loadWaiters;
    this._loadWaiters = [];
    for (const w of waiters) w.reject(err);

    const pending = [...this._pending.values()];
    this._pending.clear();
    for (const p of pending) p.reject(err);

    const queued = this._runQueue;
    this._runQueue = [];
    for (const q of queued) {
      closeBitmapSafe(q.bitmap);
      q.reject(err);
    }
  }

  _drainRunQueue() {
    while (!this._running && this._runQueue.length > 0) {
      const next = this._runQueue.shift();
      if (this.worker !== next.worker || !this.ready) {
        closeBitmapSafe(next.bitmap);
        next.reject(createDisposedError(`${this.label} was released before this stage started.`));
        continue;
      }
      this._running = true;
      const id = ++this._id;
      this._pending.set(id, { resolve: next.resolve, reject: next.reject });
      const transfer = next.bitmap ? [next.bitmap] : [];
      try {
        next.worker.postMessage(
          { type: "run", id, bitmap: next.bitmap, opts: next.opts },
          transfer,
        );
      } catch (err) {
        this._pending.delete(id);
        this._running = false;
        closeBitmapSafe(next.bitmap);
        next.reject(err instanceof Error ? err : new Error(String(err)));
      }
    }
  }

  _onMessage(msg, worker) {
    if (!msg) return;
    if (msg.type === "progress") {
      // Loading-only progress forwarding: never leak stray progress once ready or disposed
      if (this._loading) {
        this.onProgress?.(msg.p);
      }
    } else if (msg.type === "ready") {
      this.ready = true;
      this._loading = false;
      this.device = msg.device || "wasm";
      const info = {
        stageId: this.stageId,
        device: this.device,
      };
      info.modelId = this.modelId;
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      for (const w of waiters) w.resolve(info);
      this._drainRunQueue();
    } else if (msg.type === "result") {
      const p = msg.id != null ? this._pending.get(msg.id) : null;
      if (!p) {
        closeResultBitmaps(msg);
        return;
      }
      this._pending.delete(msg.id);
      this._running = false;
      p.resolve(msg);
      this._drainRunQueue();
    } else if (msg.type === "error") {
      const err = new Error(msg.message || `${this.label} inference failed`);
      if (msg.id != null && this._pending.has(msg.id)) {
        const p = this._pending.get(msg.id);
        this._pending.delete(msg.id);
        this._running = false;
        p.reject(err);
        this._drainRunQueue();
      } else {
        // Load-phase or unattributed worker error: terminate & null so Retry spawns a clean worker
        this._terminateWorker(worker);
        this._rejectAll(err);
      }
    }
  }

  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) {
      const info = {
        stageId: this.stageId,
        device: this.device,
      };
      info.modelId = this.modelId;
      return Promise.resolve(info);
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
          this._terminateWorker(worker);
          this._rejectAll(err instanceof Error ? err : new Error(String(err)));
        }
      }
    });
  }

  run(bitmap, opts = {}) {
    if (!this.worker || !this.ready) {
      closeBitmapSafe(bitmap);
      return Promise.reject(new Error(`${this.label} is not initialised yet.`));
    }
    const worker = this.worker;
    return new Promise((resolve, reject) => {
      this._runQueue.push({ worker, bitmap, opts, resolve, reject });
      this._drainRunQueue();
    });
  }

  async dispose(reason = `${this.label} released from memory`) {
    this.disposeSeq += 1;
    const w = this.worker;
    this._terminateWorker(w);
    this._rejectAll(createDisposedError(reason));
  }
}

// ── User-Initiated Camera Capture Controller (with _startGen Abort Guard) ───────────────────────

function stopStreamTracks(stream) {
  if (!stream || typeof stream.getTracks !== "function") return;
  for (const track of stream.getTracks()) {
    try {
      track.stop();
    } catch { /* ignore */ }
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

    // Abort guard: if stop()/abort()/pagehide ran while getUserMedia was pending, stop late tracks immediately!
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
        message:
          "Camera API unavailable here. Upload a local photo, paste from clipboard, or pick a curated sample instead.",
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
          message:
            "No camera was detected on this device. You can upload a photo or paste one from your clipboard.",
        };
      case "NotReadableError":
      case "TrackStartError":
      case "AbortError":
        return {
          state: "busy",
          message:
            "Camera is in use by another app or tab. Close the other camera stream and click Retry.",
        };
      default:
        return {
          state: "error",
          message: String(err?.message || "Could not start the camera."),
        };
    }
  }
}

// ── Uploaded Image Loader (0×0 Guard + Opaque White-Flattening) ─────────────────────────────────

function readFileAsDataUrl(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result || ""));
    reader.onerror = () => reject(new Error("Could not read the selected image file."));
    reader.readAsDataURL(file);
  });
}

function decodeImageUrl(url) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.decoding = "async";
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error("The selected file could not be decoded as an image."));
    img.src = url;
  });
}

/**
 * Decode an uploaded or pasted image File/Blob, reject 0×0 images, flatten transparent PNGs onto
 * opaque white rgb(255 255 255), and scale down cleanly to MAX_WORKING_SIDE while keeping aspect ratio.
 */
export async function loadUploadedImage(
  file,
  {
    maxSide = MAX_WORKING_SIDE,
    readDataUrl = readFileAsDataUrl,
    decodeImage = decodeImageUrl,
    createCanvas = () => document.createElement("canvas"),
  } = {},
) {
  if (!file) throw new Error("No image file provided.");
  const dataUrl = await readDataUrl(file);
  const img = await decodeImage(dataUrl);
  const nat = validateImageDimensions(
    img.naturalWidth ?? img.width,
    img.naturalHeight ?? img.height,
  );
  const dims = computeWorkingDimensions(nat.width, nat.height, maxSide);
  const canvas = createCanvas();
  canvas.width = dims.width;
  canvas.height = dims.height;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.fillStyle = "rgb(255 255 255)";
  ctx.fillRect(0, 0, dims.width, dims.height);
  ctx.drawImage(img, 0, 0, dims.width, dims.height);

  const rgba = typeof ctx.getImageData === "function"
    ? new Uint8ClampedArray(ctx.getImageData(0, 0, dims.width, dims.height).data)
    : null;

  return {
    label: String(file.name || "Uploaded photo"),
    naturalWidth: nat.width,
    naturalHeight: nat.height,
    width: dims.width,
    height: dims.height,
    rgba,
    canvas,
  };
}

// ── Production Export Encoders (PNG / WebP / AVIF + Immutable Snapshot Delivery) ────────────────

export async function encodeCanvasBlob(canvas, { mime = "image/webp", quality = 0.88 } = {}) {
  const q = mime === "image/png" ? undefined : clampNumber(quality, 0.5, 1, 0.88);
  let blob = null;

  if (typeof OffscreenCanvas !== "undefined" && canvas instanceof OffscreenCanvas) {
    blob = await canvas.convertToBlob({ type: mime, quality: q });
  } else if (typeof OffscreenCanvas !== "undefined" && canvas?.width > 0 && canvas?.height > 0) {
    try {
      const off = new OffscreenCanvas(canvas.width, canvas.height);
      const octx = off.getContext("2d");
      octx.drawImage(canvas, 0, 0);
      blob = await off.convertToBlob({ type: mime, quality: q });
    } catch {
      blob = null;
    }
  }

  if (!blob && typeof canvas?.toBlob === "function") {
    blob = await new Promise((resolve) => {
      canvas.toBlob((b) => resolve(b), mime, q);
    });
  }

  if (!blob) {
    throw new Error(`Browser could not encode ${mime}.`);
  }

  const supported = blob.type === mime || (mime === "image/png" && blob.type === "image/png");
  return {
    blob,
    requestedMime: mime,
    actualMime: blob.type || mime,
    supported,
    bytes: blob.size,
  };
}

const activeDownloadUrls = new Map();

function deliverBlobDownload(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.append(a);
  a.click();
  a.remove();
  const timerId = setTimeout(() => {
    activeDownloadUrls.delete(url);
    URL.revokeObjectURL(url);
  }, 3000);
  activeDownloadUrls.set(url, timerId);
}

function revokeAllDownloadUrls() {
  for (const [url, timerId] of activeDownloadUrls) {
    clearTimeout(timerId);
    URL.revokeObjectURL(url);
  }
  activeDownloadUrls.clear();
}

export async function exportCanvasWithSnapshot(
  canvas,
  snapshotMeta,
  {
    encode = (c, opts) => encodeCanvasBlob(c, opts),
    deliver = deliverBlobDownload,
  } = {},
) {
  const snap = captureExportSnapshot(snapshotMeta);
  const encoded = await encode(canvas, {
    mime: snap.mime,
    quality: snap.lossy ? snap.quality / 100 : undefined,
  });
  const ext = encoded.actualMime === "image/png"
    ? "png"
    : encoded.actualMime === "image/webp"
    ? "webp"
    : encoded.actualMime === "image/avif"
    ? "avif"
    : snap.ext;
  const filename = `photo-darkroom-${snap.sourceId}.${ext}`;
  deliver(encoded.blob, filename);
  return {
    ...snap,
    filename,
    actualMime: encoded.actualMime,
    supported: encoded.supported,
    bytes: encoded.bytes,
  };
}

/**
 * Drive a mounted lib/model-loader.js `.model-loader` root element cleanly to settlement
 * across all lifecycle states (`checking`, `download-required`, `partial`, `check-timeout`,
 * `released`, `error` -> single Retry, `downloading`/`initialising` -> `ready`/`unsupported`).
 * Guarantees bounded settlement with zero hangs on mid-wait Release or error retries.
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
          const afterClick = root.dataset?.state || "";
          if (afterClick !== "error") {
            handleState(false);
          }
          return;
        }
        finish("error");
        return;
      }

      if (cur === "released") {
        // Mid-wait Release resolves cleanly instead of hanging state.packing = true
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

// ── Canvas & Bitmap Helpers ─────────────────────────────────────────────────────────────────────

function rgbaToCanvas(rgba, width, height) {
  const c = document.createElement("canvas");
  c.width = width;
  c.height = height;
  const ctx = c.getContext("2d", { willReadFrequently: true });
  ctx.putImageData(new ImageData(new Uint8ClampedArray(rgba), width, height), 0, 0);
  return c;
}

function bitmapToRgba(bmp) {
  const w = bmp.width;
  const h = bmp.height;
  const c = typeof OffscreenCanvas !== "undefined"
    ? new OffscreenCanvas(w, h)
    : document.createElement("canvas");
  c.width = w;
  c.height = h;
  const ctx = c.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(bmp, 0, 0, w, h);
  const data = new Uint8ClampedArray(ctx.getImageData(0, 0, w, h).data);
  return { rgba: data, width: w, height: h };
}

async function rgbaToImageBitmap(rgba, width, height) {
  const imgData = new ImageData(new Uint8ClampedArray(rgba), width, height);
  return createImageBitmap(imgData);
}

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
    accentInk: pick("--accent-ink", "rgb(255 255 255)"),
    good: pick("--good", "rgb(21 108 50)"),
    bad: pick("--bad", "rgb(180 35 24)"),
    warn: pick("--warn", "rgb(138 90 0)"),
  };
}

// ── Main Darkroom Studio Controller ─────────────────────────────────────────────────────────────

export function initPhotoDarkroom({ createModelLoader, initStudioBar = null }) {
  if (
    typeof location !== "undefined" &&
    new URLSearchParams(location.search).get("standalone") === "1"
  ) {
    document.documentElement.dataset.hostMode = "standalone";
  }
  const studioBar = typeof initStudioBar === "function" ? initStudioBar() : null;
  const $ = (id) => document.getElementById(id);

  const stageFrame = $("stageFrame");
  const viewportBox = $("viewportBox");
  const darkroomCanvas = $("darkroomCanvas");
  const darkroomCtx = darkroomCanvas.getContext("2d", { willReadFrequently: true });
  const wipeDivider = $("wipeDivider");
  const wipeRange = $("wipeRange");
  const wipeOut = $("wipeOut");
  const beforeBadge = $("beforeBadge");
  const afterBadge = $("afterBadge");

  const loupeOverlay = $("loupeOverlay");
  const loupeCanvas = $("loupeCanvas");
  const loupeCtx = loupeCanvas.getContext("2d", { willReadFrequently: true });
  const loupeHud = $("loupeHud");
  const loupeToggleBtn = $("loupeToggleBtn");
  const inspectLayerBar = $("inspectLayerBar");

  const presetStrip = $("presetStrip");
  const sourceCaption = $("sourceCaption");
  const fileInput = $("fileInput");
  const fileLabel = $("fileLabel");
  const cameraOpenBtn = $("cameraOpenBtn");

  const fastPackBtn = $("fastPackBtn");
  const allPackBtn = $("allPackBtn");
  const runPipelineBtn = $("runPipelineBtn");
  const resetRecipeBtn = $("resetRecipeBtn");
  const darkroomStatus = $("darkroomStatus");
  const darkroomProgress = $("darkroomProgress");

  const simLowLightBtn = $("simLowLightBtn");
  const simHazeBtn = $("simHazeBtn");
  const simCurlBtn = $("simCurlBtn");
  const recipeList = $("recipeList");

  const histBeforeCanvas = $("histBeforeCanvas");
  const histAfterCanvas = $("histAfterCanvas");
  const waterfallHost = $("waterfallHost");
  const mSharpness = $("mSharpness");
  const mLuma = $("mLuma");
  const mContrast = $("mContrast");
  const mResolution = $("mResolution");

  const formatBar = $("formatBar");
  const qualityRow = $("qualityRow");
  const qualityInput = $("qualityInput");
  const qualityOut = $("qualityOut");
  const exportSizeReadout = $("exportSizeReadout");
  const downloadExportBtn = $("downloadExportBtn");
  const copyImageBtn = $("copyImageBtn");
  const exportRecipeBtn = $("exportRecipeBtn");
  const exportStatus = $("exportStatus");

  const cameraDialog = $("cameraDialog");
  const cameraVideo = $("cameraVideo");
  const cameraStartBtn = $("cameraStartBtn");
  const cameraFlipBtn = $("cameraFlipBtn");
  const cameraSnapBtn = $("cameraSnapBtn");
  const cameraStopBtn = $("cameraStopBtn");
  const cameraCloseBtn = $("cameraCloseBtn");
  const cameraAlert = $("cameraAlert");
  const cameraStatus = $("cameraStatus");

  // Four hardened FIFO stage clients (reusing exact existing built workers)
  const clients = {
    iat: new FifoStageClient({
      stageId: "iat",
      workerUrl: STAGE_WORKER_URLS.iat,
      label: "IAT Low-Light (Stage 1)",
      modelId: "Pezhgorski/IAT-ONNX",
    }),
    dehaze: new FifoStageClient({
      stageId: "dehaze",
      workerUrl: STAGE_WORKER_URLS.dehaze,
      label: "MicroDehazeNet (Stage 2)",
      modelId: "Vive-k-kumar/micro-dehaze-net",
    }),
    uvdoc: new FifoStageClient({
      stageId: "uvdoc",
      workerUrl: STAGE_WORKER_URLS.uvdoc,
      label: "UVDoc Dewarp (Stage 3)",
      modelId: "PaddlePaddle/UVDoc_onnx",
    }),
    esrgan: new FifoStageClient({
      stageId: "esrgan",
      workerUrl: STAGE_WORKER_URLS.esrgan,
      label: "Real-ESRGAN 4× (Stage 4)",
      modelId: "SceneWorks/real-esrgan-onnx",
    }),
  };

  const camera = new CameraCaptureController();

  const state = {
    sourceId: DARKROOM_PRESETS[0].id,
    sourceLabel: DARKROOM_PRESETS[0].label,
    sourceAttribution: DARKROOM_PRESETS[0].attribution,
    isCustomSource: false,
    naturalWidth: DARKROOM_PRESETS[0].width,
    naturalHeight: DARKROOM_PRESETS[0].height,

    cleanRgba: null,
    cleanWidth: 0,
    cleanHeight: 0,
    sourceVersion: 0,

    sim: { ...DARKROOM_PRESETS[0].defaultSim },
    degradedRgba: null,
    degradedCanvas: null,
    inputKey: "init",

    recipe: createDefaultRecipe(DARKROOM_PRESETS[0]),
    stageCache: {},
    timingsMs: {},
    readyStages: { iat: false, dehaze: false, uvdoc: false, esrgan: false },

    restoredRgba: null,
    restoredWidth: 0,
    restoredHeight: 0,
    restoredCanvas: null,
    opticalDelta: null,

    wipePct: 50,
    loupeEnabled: false,
    loupeNx: 0.56,
    loupeNy: 0.46,
    inspectLayer: "restored",

    exportFormat: "webp",
    exportQuality: 88,
    exportEstimate: null,

    busy: false,
    packing: false,
    runSeq: 0,
    sourceLoadSeq: 0,
    exportSeq: 0,
    autoRanInitialFastPack: false,
    rafId: 0,
    exportTimerId: 0,
  };

  const stageUi = new Map();

  function setStatus(text, tone = "neutral") {
    darkroomStatus.textContent = text;
    darkroomStatus.classList.toggle("ok", tone === "ok");
    darkroomStatus.classList.toggle("err", tone === "err");
  }

  function setInlineProgress(ratio, indeterminate = false) {
    if (!darkroomProgress) return;
    if (ratio == null) {
      darkroomProgress.hidden = true;
      darkroomProgress.value = 0;
      return;
    }
    darkroomProgress.hidden = false;
    if (indeterminate) {
      darkroomProgress.removeAttribute("value");
    } else {
      darkroomProgress.value = Math.max(0, Math.min(100, Math.round(ratio * 100)));
    }
  }

  function setExportStatus(text, tone = "neutral") {
    exportStatus.textContent = text;
    exportStatus.classList.toggle("ok", tone === "ok");
    exportStatus.classList.toggle("err", tone === "err");
  }

  function computeInputKey() {
    const s = state.sim;
    return `${state.sourceId}#${state.sourceVersion}|L${s.lowLight ? 1 : 0}H${s.haze ? 1 : 0}C${
      s.curl ? 1 : 0
    }`;
  }

  function getLoadedCount(ids = STAGE_IDS) {
    return ids.filter((id) => state.readyStages[id]).length;
  }

  const stageLoaders = {};
  const stageLoaderSnaps = {};

  function anyStageBusyOrLoading() {
    if (state.busy) return true;
    for (const id of STAGE_IDS) {
      const snapState = stageLoaderSnaps[id]?.state;
      if (snapState === "downloading" || snapState === "initialising") return true;
      const mount = $(`loader-${id}`);
      const ds = mount?.querySelector(".model-loader")?.dataset?.state;
      if (ds === "downloading" || ds === "initialising") return true;
    }
    return false;
  }

  function waitForSettledCheck(controller, timeoutMs = 3000) {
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

  function getEnabledMissingStages() {
    return STAGE_IDS.filter((id) => state.recipe[id]?.enabled && !state.readyStages[id]);
  }

  function sumStagesMB(ids) {
    return ids.reduce((acc, id) => acc + (STAGE_BY_ID[id]?.sizeMB || 0), 0);
  }

  // ── UI Sync Helpers ────────────────────────────────────────────────────────

  function syncPackAndActionButtons() {
    const fastLoaded = getLoadedCount(["iat", "dehaze"]);
    const allLoaded = getLoadedCount(STAGE_IDS);
    const loadingAny = state.packing || STAGE_IDS.some((id) => {
      const s = stageLoaderSnaps[id]?.state;
      return s === "downloading" || s === "initialising";
    });

    if (fastPackBtn) {
      if (fastLoaded === 2) {
        fastPackBtn.textContent = `Fast Pack Ready (${FAST_PACK_SIZE_MB} MB)`;
        fastPackBtn.hidden = true;
      } else {
        fastPackBtn.hidden = false;
        fastPackBtn.textContent = loadingAny
          ? "Downloading Fast Pack…"
          : `Download Fast Pack (${FAST_PACK_SIZE_MB} MB)`;
        fastPackBtn.disabled = state.busy || loadingAny;
      }
    }

    if (allPackBtn) {
      if (allLoaded === 4) {
        allPackBtn.hidden = true;
      } else {
        const remainingMB = sumStagesMB(STAGE_IDS.filter((id) => !state.readyStages[id]));
        allPackBtn.hidden = false;
        allPackBtn.textContent = loadingAny
          ? "Loading Models…"
          : `All 4 Models (~${remainingMB || ALL_STAGES_SIZE_MB} MB)`;
        allPackBtn.disabled = state.busy || loadingAny;
      }
    }

    const plan = planRecipeExecution({
      recipe: state.recipe,
      readyStages: state.readyStages,
      stageCache: state.stageCache,
      inputKey: state.inputKey,
    });
    const enabledReadyCount = STAGE_IDS.filter(
      (id) => state.recipe[id]?.enabled && state.readyStages[id],
    ).length;
    const missingEnabled = getEnabledMissingStages();
    const missingMB = sumStagesMB(missingEnabled);

    runPipelineBtn.disabled = state.busy || loadingAny;
    if (state.busy) {
      runPipelineBtn.textContent = "Restoring…";
    } else if (loadingAny) {
      runPipelineBtn.textContent = "Downloading…";
    } else if (missingEnabled.length > 0) {
      runPipelineBtn.textContent = `Download & Restore (~${missingMB} MB)`;
    } else if (plan.stagesToRun.length > 0) {
      runPipelineBtn.textContent = `Restore (${plan.stagesToRun.length} Active Stage${
        plan.stagesToRun.length === 1 ? "" : "s"
      })`;
    } else if (enabledReadyCount > 0) {
      runPipelineBtn.textContent = "Re-Run Active Stages";
    } else {
      runPipelineBtn.textContent = `Download & Restore (${FAST_PACK_SIZE_MB} MB)`;
    }

    fileInput.disabled = state.busy;
    fileLabel.setAttribute("aria-disabled", state.busy ? "true" : "false");
    cameraOpenBtn.disabled = state.busy;
    for (const btn of presetStrip.querySelectorAll("button[data-preset]")) {
      btn.disabled = state.busy;
    }

    const canExport = Boolean(state.restoredCanvas) && !state.busy;
    downloadExportBtn.disabled = !canExport;
    exportRecipeBtn.disabled = !canExport;
    const clipboardSupported = Boolean(
      typeof navigator !== "undefined" &&
        navigator.clipboard?.write &&
        typeof ClipboardItem !== "undefined",
    );
    copyImageBtn.disabled = !canExport || !clipboardSupported;
    if (!clipboardSupported) {
      copyImageBtn.title = "Image clipboard copy is not supported in this browser";
    }

    for (const [id, ui] of stageUi.entries()) {
      const cfg = state.recipe[id];
      const ready = state.readyStages[id];
      const cached = state.stageCache[id];
      const step = plan.steps.find((s) => s.id === id);

      ui.toggleBtn.setAttribute("aria-checked", cfg.enabled ? "true" : "false");
      ui.toggleBtn.classList.toggle("active", cfg.enabled);
      ui.toggleBtn.textContent = cfg.enabled ? "ON" : "OFF";
      ui.toggleBtn.disabled = state.busy;

      ui.blendInput.value = String(cfg.blend);
      ui.blendInput.disabled = state.busy || !cfg.enabled;
      ui.blendOut.textContent = `${cfg.blend}%`;

      ui.card.dataset.ready = ready ? "true" : "false";
      ui.card.dataset.enabled = cfg.enabled ? "true" : "false";

      if (!ready) {
        ui.badge.textContent = `${STAGE_BY_ID[id].sizeMB} MB`;
        ui.badge.className = "stage-pill";
      } else if (step?.action === "reuse" && cached) {
        ui.badge.textContent = `Cached · ${cached.ms} ms`;
        ui.badge.className = "stage-pill is-ready";
      } else if (cfg.enabled) {
        ui.badge.textContent = "Ready";
        ui.badge.className = "stage-pill is-ready";
      } else {
        ui.badge.textContent = "Ready · Off";
        ui.badge.className = "stage-pill";
      }
    }

    syncInspectLayerButtons();
  }

  function syncSimButtons() {
    const pairs = [
      [simLowLightBtn, state.sim.lowLight],
      [simHazeBtn, state.sim.haze],
      [simCurlBtn, state.sim.curl],
    ];
    for (const [btn, active] of pairs) {
      btn.setAttribute("aria-pressed", active ? "true" : "false");
      btn.classList.toggle("active", active);
      btn.disabled = state.busy;
    }
  }

  function getInspectLayerCanvas() {
    if (state.inspectLayer === "iat-gain" && state.stageCache.iat?.auxCanvas) {
      return { canvas: state.stageCache.iat.auxCanvas, label: "IAT Illumination Gain" };
    }
    if (state.inspectLayer === "dehaze-map" && state.stageCache.dehaze?.auxCanvas) {
      return { canvas: state.stageCache.dehaze.auxCanvas, label: "MicroDehaze Map" };
    }
    if (state.inspectLayer === "esrgan-delta" && state.stageCache.esrgan?.auxCanvas) {
      return { canvas: state.stageCache.esrgan.auxCanvas, label: "Real-ESRGAN 4× Detail" };
    }
    return {
      canvas: state.restoredCanvas || state.degradedCanvas,
      label: state.restoredCanvas ? "Restored" : "Original",
    };
  }

  function syncInspectLayerButtons() {
    const availability = {
      restored: true,
      "iat-gain": Boolean(state.stageCache.iat?.auxCanvas),
      "dehaze-map": Boolean(state.stageCache.dehaze?.auxCanvas),
      "esrgan-delta": Boolean(state.stageCache.esrgan?.auxCanvas),
    };
    if (!availability[state.inspectLayer]) {
      state.inspectLayer = "restored";
    }
    const hasAux = availability["iat-gain"] || availability["dehaze-map"] ||
      availability["esrgan-delta"];
    inspectLayerBar.hidden = !hasAux;
    for (const btn of inspectLayerBar.querySelectorAll("button[data-layer]")) {
      const id = btn.dataset.layer;
      const avail = Boolean(availability[id]);
      const active = state.inspectLayer === id;
      btn.hidden = !avail;
      btn.disabled = !avail;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-pressed", active ? "true" : "false");
    }
  }

  // ── Canvas Rendering (60 fps Split-Wipe + 4× Pixel-Magnifying Loupe) ───────

  function scheduleRender() {
    if (state.rafId) return;
    state.rafId = requestAnimationFrame(() => {
      state.rafId = 0;
      renderDarkroomViewport();
    });
  }

  function renderDarkroomViewport() {
    const beforeCanvas = state.degradedCanvas;
    if (!beforeCanvas) return;

    const afterInfo = getInspectLayerCanvas();
    const afterCanvas = afterInfo.canvas || beforeCanvas;
    // Maintain stable working display dimensions (zero CLS shrink when 512px stages finish,
    // while expanding cleanly when 4x Real-ESRGAN outputs higher resolution)
    const w = Math.max(afterCanvas.width, beforeCanvas.width);
    const h = Math.max(1, Math.round(w * (afterCanvas.height / Math.max(1, afterCanvas.width))));

    if (darkroomCanvas.width !== w || darkroomCanvas.height !== h) {
      darkroomCanvas.width = w;
      darkroomCanvas.height = h;
    }

    const splitRatio = clampNumber(state.wipePct, 0, 100, 50) / 100;
    const splitX = Math.round(w * splitRatio);

    darkroomCtx.clearRect(0, 0, w, h);

    // Left of wipe: Before (original / degraded input)
    if (splitX > 0) {
      darkroomCtx.save();
      darkroomCtx.beginPath();
      darkroomCtx.rect(0, 0, splitX, h);
      darkroomCtx.clip();
      darkroomCtx.imageSmoothingQuality = "high";
      darkroomCtx.drawImage(beforeCanvas, 0, 0, w, h);
      darkroomCtx.restore();
    }

    // Right of wipe: After (restored chain or inspection map)
    if (splitX < w) {
      darkroomCtx.save();
      darkroomCtx.beginPath();
      darkroomCtx.rect(splitX, 0, w - splitX, h);
      darkroomCtx.clip();
      darkroomCtx.imageSmoothingQuality = "high";
      darkroomCtx.drawImage(afterCanvas, 0, 0, w, h);
      darkroomCtx.restore();
    }

    // Crisp hairline divider painted onto backing canvas
    const palette = readThemePalette();
    darkroomCtx.save();
    darkroomCtx.fillStyle = palette.bgRaised;
    darkroomCtx.fillRect(Math.max(0, splitX - 2), 0, 4, h);
    darkroomCtx.fillStyle = palette.accent;
    darkroomCtx.fillRect(Math.max(0, splitX - 1), 0, 2, h);
    darkroomCtx.restore();

    // Sync accessible DOM divider overlay & corner labels
    wipeDivider.style.setProperty("--wipe-pct", `${(splitRatio * 100).toFixed(2)}%`);
    wipeRange.value = String(Math.round(splitRatio * 100));
    wipeOut.textContent = `${Math.round(splitRatio * 100)}%`;

    const simTags = [];
    if (state.sim.lowLight) simTags.push("Low-Light");
    if (state.sim.haze) simTags.push("Haze");
    if (state.sim.curl) simTags.push("Curl");
    beforeBadge.textContent = simTags.length ? `Before (${simTags.join(" + ")})` : "Before";
    afterBadge.textContent = afterInfo.label;

    renderLoupe(beforeCanvas, afterCanvas, w, h, palette);
  }

  function renderLoupe(beforeCanvas, afterCanvas, w, h, palette) {
    loupeOverlay.hidden = !state.loupeEnabled;
    if (!state.loupeEnabled) return;

    const diameter = 156;
    const geom = computeLoupeViewport({
      nx: state.loupeNx,
      ny: state.loupeNy,
      imgWidth: w,
      imgHeight: h,
      loupeDiameter: diameter,
      zoom: 4,
    });

    // Keep loupe smoothly positioned inside the canvas box without overflowing viewport edges
    const boxW = viewportBox.clientWidth || 1;
    const boxH = viewportBox.clientHeight || 1;
    const halfD = diameter * 0.5;
    const px = clampNumber(
      geom.nx * boxW,
      halfD + 4,
      Math.max(halfD + 4, boxW - halfD - 4),
      boxW * 0.5,
    );
    const py = clampNumber(
      geom.ny * boxH,
      halfD + 4,
      Math.max(halfD + 4, boxH - halfD - 4),
      boxH * 0.5,
    );
    loupeOverlay.style.left = `${px}px`;
    loupeOverlay.style.top = `${py}px`;
    loupeHud.dataset.place = geom.placeHudTop ? "top" : "bottom";
    loupeHud.textContent = `4× Loupe · (${geom.centerPxX}, ${geom.centerPxY}) · Before | After`;

    if (loupeCanvas.width !== diameter || loupeCanvas.height !== diameter) {
      loupeCanvas.width = diameter;
      loupeCanvas.height = diameter;
    }

    const half = Math.floor(diameter / 2);
    loupeCtx.clearRect(0, 0, diameter, diameter);
    loupeCtx.imageSmoothingEnabled = false; // Crisp pixel-accurate 4× magnification (Squoosh style)

    const bScaleX = beforeCanvas.width / w;
    const bScaleY = beforeCanvas.height / h;
    const aScaleX = afterCanvas.width / w;
    const aScaleY = afterCanvas.height / h;

    // Left half of 4× loupe: Before pixels
    loupeCtx.save();
    loupeCtx.beginPath();
    loupeCtx.rect(0, 0, half, diameter);
    loupeCtx.clip();
    loupeCtx.drawImage(
      beforeCanvas,
      geom.sx * bScaleX,
      geom.sy * bScaleY,
      geom.sw * bScaleX,
      geom.sh * bScaleY,
      0,
      0,
      diameter,
      diameter,
    );
    loupeCtx.restore();

    // Right half of 4× loupe: After pixels
    loupeCtx.save();
    loupeCtx.beginPath();
    loupeCtx.rect(half, 0, diameter - half, diameter);
    loupeCtx.clip();
    loupeCtx.drawImage(
      afterCanvas,
      geom.sx * aScaleX,
      geom.sy * aScaleY,
      geom.sw * aScaleX,
      geom.sh * aScaleY,
      0,
      0,
      diameter,
      diameter,
    );
    loupeCtx.restore();

    // Center hairline + crosshair inside loupe
    loupeCtx.fillStyle = palette.bgRaised;
    loupeCtx.fillRect(half - 1, 0, 3, diameter);
    loupeCtx.fillStyle = palette.accent;
    loupeCtx.fillRect(half, 0, 1, diameter);
  }

  // ── Optical Diagnostics: RGB+Luminance Histograms & Stage Waterfall ────────

  function drawHistogramCanvas(canvas, hist) {
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    const palette = readThemePalette();

    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = palette.bgSecondary;
    ctx.fillRect(0, 0, w, h);

    // Subtle quartile guide lines
    ctx.strokeStyle = palette.border;
    ctx.lineWidth = 1;
    for (let q = 1; q <= 3; q++) {
      const gx = Math.round((w * q) / 4) + 0.5;
      ctx.beginPath();
      ctx.moveTo(gx, 0);
      ctx.lineTo(gx, h);
      ctx.stroke();
    }

    if (!hist) return;

    const padBottom = 4;
    const usableH = h - 10;
    const stepX = w / Math.max(1, hist.bins - 1);

    const drawCurve = (arr, maxVal, strokeColor, fillAlpha, lineWidth) => {
      ctx.save();
      ctx.beginPath();
      ctx.moveTo(0, h - padBottom);
      for (let i = 0; i < hist.bins; i++) {
        // Mild sqrt compression makes shadows & highlights both legible simultaneously
        const norm = Math.sqrt(arr[i] / Math.max(1, maxVal));
        const x = i * stepX;
        const y = h - padBottom - norm * usableH;
        ctx.lineTo(x, y);
      }
      ctx.lineTo(w, h - padBottom);
      ctx.closePath();
      ctx.globalAlpha = fillAlpha;
      ctx.fillStyle = strokeColor;
      ctx.fill();

      ctx.beginPath();
      for (let i = 0; i < hist.bins; i++) {
        const norm = Math.sqrt(arr[i] / Math.max(1, maxVal));
        const x = i * stepX;
        const y = h - padBottom - norm * usableH;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.globalAlpha = 0.92;
      ctx.strokeStyle = strokeColor;
      ctx.lineWidth = lineWidth;
      ctx.stroke();
      ctx.restore();
    };

    // Theme-reactive semantic tokens: R = --bad, G = --good, B = --accent, Luma = --color
    drawCurve(hist.r, hist.maxChannel, palette.bad, 0.14, 1.25);
    drawCurve(hist.g, hist.maxChannel, palette.good, 0.14, 1.25);
    drawCurve(hist.b, hist.maxChannel, palette.accent, 0.14, 1.25);
    drawCurve(hist.luma, hist.maxLuma, palette.color, 0.12, 1.8);
  }

  function renderWaterfall() {
    waterfallHost.replaceChildren();
    const totalMs = STAGE_IDS.reduce((acc, id) => {
      const t = state.timingsMs[id];
      return acc + (Number.isFinite(t) && t > 0 ? t : 0);
    }, 0);
    const maxScale = Math.max(1, totalMs);

    for (const stage of RESTORATION_STAGES) {
      const ms = state.timingsMs[stage.id];
      const cfg = state.recipe[stage.id];
      const row = document.createElement("div");
      row.className = "wf-row";

      const name = document.createElement("span");
      name.className = "wf-name";
      name.textContent = `${stage.order}. ${stage.shortLabel}`;

      const track = document.createElement("div");
      track.className = "wf-track";

      const bar = document.createElement("div");
      bar.className = "wf-bar";
      if (Number.isFinite(ms) && ms > 0 && cfg.enabled) {
        bar.style.inlineSize = `${Math.max(4, Math.round((ms / maxScale) * 100))}%`;
        bar.classList.add("is-active");
      } else {
        bar.style.inlineSize = "0%";
      }
      track.append(bar);

      const val = document.createElement("span");
      val.className = "wf-val";
      if (Number.isFinite(ms) && ms > 0) {
        val.textContent = cfg.enabled ? `${ms} ms` : `${ms} ms (off)`;
      } else if (!state.readyStages[stage.id]) {
        val.textContent = "unloaded";
      } else if (!cfg.enabled) {
        val.textContent = "bypassed";
      } else {
        val.textContent = "pending";
      }

      row.append(name, track, val);
      waterfallHost.append(row);
    }

    const sumRow = document.createElement("div");
    sumRow.className = "wf-row wf-total";
    const sumLabel = document.createElement("span");
    sumLabel.className = "wf-name";
    sumLabel.textContent = "Total neural";
    const sumVal = document.createElement("span");
    sumVal.className = "wf-val";
    sumVal.textContent = totalMs > 0 ? `${totalMs} ms` : "—";
    sumRow.append(sumLabel, sumVal);
    waterfallHost.append(sumRow);
  }

  function updateOpticalDiagnostics() {
    if (!state.degradedRgba || !state.restoredRgba) return;
    const delta = computeOpticalDelta(
      state.degradedRgba,
      state.cleanWidth,
      state.cleanHeight,
      state.restoredRgba,
      state.restoredWidth,
      state.restoredHeight,
      64,
    );
    state.opticalDelta = delta;

    drawHistogramCanvas(histBeforeCanvas, delta.before.histogram);
    drawHistogramCanvas(histAfterCanvas, delta.after.histogram);

    const bSharp = Math.round(delta.before.sharpness);
    const aSharp = Math.round(delta.after.sharpness);
    const sSign = delta.sharpnessDeltaPct >= 0 ? "+" : "";
    mSharpness.textContent = `${bSharp} → ${aSharp} (${sSign}${
      Math.round(delta.sharpnessDeltaPct)
    }%)`;

    const bLuma = Math.round(delta.before.meanLuma * 100);
    const aLuma = Math.round(delta.after.meanLuma * 100);
    mLuma.textContent = `${bLuma}% → ${aLuma}%`;

    mContrast.textContent = `${delta.before.rmsContrast.toFixed(2)} → ${
      delta.after.rmsContrast.toFixed(2)
    }`;
    mResolution.textContent = `${state.restoredWidth}×${state.restoredHeight} px`;

    renderWaterfall();
  }

  // ── Live Export Byte-Size Estimation ───────────────────────────────────────

  function scheduleExportSizeEstimate() {
    clearTimeout(state.exportTimerId);
    state.exportTimerId = setTimeout(() => {
      void refreshExportSizeEstimate();
    }, 120);
  }

  async function refreshExportSizeEstimate() {
    if (!state.restoredCanvas) {
      exportSizeReadout.textContent = "—";
      state.exportEstimate = null;
      return;
    }
    const seq = ++state.exportSeq;
    const fmt = EXPORT_FORMATS.find((f) => f.id === state.exportFormat) || EXPORT_FORMATS[0];
    const quality = fmt.lossy ? state.exportQuality / 100 : undefined;
    exportSizeReadout.textContent = "Estimating…";

    try {
      const encoded = await encodeCanvasBlob(state.restoredCanvas, { mime: fmt.mime, quality });
      if (seq !== state.exportSeq) return;
      state.exportEstimate = {
        formatId: fmt.id,
        mime: fmt.mime,
        actualMime: encoded.actualMime,
        supported: encoded.supported,
        lossy: fmt.lossy,
        quality: state.exportQuality,
        bytes: encoded.bytes,
      };
      if (!encoded.supported) {
        exportSizeReadout.textContent = `${fmt.label} unsupported here (browser fell back to ${
          encoded.actualMime.replace("image/", "").toUpperCase()
        } · ${formatByteSize(encoded.bytes)})`;
      } else if (fmt.lossy) {
        exportSizeReadout.textContent = `${fmt.label} @ ${state.exportQuality}% · ${
          formatByteSize(encoded.bytes)
        } (${state.restoredWidth}×${state.restoredHeight})`;
      } else {
        exportSizeReadout.textContent = `${fmt.label} lossless · ${
          formatByteSize(encoded.bytes)
        } (${state.restoredWidth}×${state.restoredHeight})`;
      }
    } catch (err) {
      if (seq !== state.exportSeq) return;
      exportSizeReadout.textContent = `Estimate unavailable: ${String(err?.message || err)}`;
    }
  }

  // ── Non-Destructive Local Re-Composite & Incremental Stage Pipeline ────────

  function recompositeFromCache() {
    if (!state.degradedRgba) return;
    const comp = compositeCachedRecipe({
      sourceRgba: state.degradedRgba,
      sourceWidth: state.cleanWidth,
      sourceHeight: state.cleanHeight,
      recipe: state.recipe,
      stageCache: state.stageCache,
      inputKey: state.inputKey,
    });
    state.restoredRgba = comp.rgba;
    state.restoredWidth = comp.width;
    state.restoredHeight = comp.height;
    state.restoredCanvas = rgbaToCanvas(comp.rgba, comp.width, comp.height);

    scheduleRender();
    updateOpticalDiagnostics();
    scheduleExportSizeEstimate();
    syncPackAndActionButtons();
    return comp;
  }

  function rebuildDegradedSource() {
    if (!state.cleanRgba) return;
    state.inputKey = computeInputKey();
    state.degradedRgba = buildDegradedSourceRgba(
      state.cleanRgba,
      state.cleanWidth,
      state.cleanHeight,
      state.sim,
    );
    state.degradedCanvas = rgbaToCanvas(state.degradedRgba, state.cleanWidth, state.cleanHeight);
    // Clear cached stage outputs because source pixels changed
    state.stageCache = {};
    state.timingsMs = {};
    recompositeFromCache();
  }

  async function runRestorationPipeline({ forceRecompute = false } = {}) {
    if (!state.degradedRgba || state.busy) return;

    const myRunSeq = ++state.runSeq;
    const disposeSnapshot = Object.fromEntries(
      STAGE_IDS.map((id) => [id, clients[id].disposeSeq]),
    );

    if (forceRecompute) {
      state.stageCache = {};
      state.timingsMs = {};
    }

    const plan = planRecipeExecution({
      recipe: state.recipe,
      readyStages: state.readyStages,
      stageCache: state.stageCache,
      inputKey: state.inputKey,
    });

    if (plan.stagesToRun.length === 0) {
      recompositeFromCache();
      if (plan.stagesReused.length > 0) {
        setStatus(
          `0 ms instant re-composite from cached stages (${
            plan.stagesReused.map((id) => STAGE_BY_ID[id].shortLabel).join(" → ")
          }).`,
          "ok",
        );
      } else if (plan.stagesMissingModel.length > 0) {
        const names = plan.stagesMissingModel.map((id) => STAGE_BY_ID[id].shortLabel).join(", ");
        setStatus(`Download or load ${names} below to run those stages locally.`, "neutral");
      } else {
        setStatus("Enable at least one loaded restoration stage in the recipe deck.", "neutral");
      }
      return;
    }

    state.busy = true;
    syncSimButtons();
    syncPackAndActionButtons();

    let curRgba = new Uint8ClampedArray(state.degradedRgba);
    let curW = state.cleanWidth;
    let curH = state.cleanHeight;
    let upstreamSig = state.inputKey;
    const executedLabels = [];
    const reusedLabels = [];

    try {
      for (const id of STAGE_IDS) {
        if (myRunSeq !== state.runSeq) return;
        const cfg = state.recipe[id];
        if (!cfg?.enabled) continue;
        const blend = Math.round(clampNumber(cfg.blend, 0, 100, 100));
        const stageMeta = STAGE_BY_ID[id];

        // Reuse cached stage if input signature is unchanged and model wasn't released
        const existing = state.stageCache[id];
        if (existing && existing.inputSig === upstreamSig && existing.wetRgba) {
          reusedLabels.push(stageMeta.shortLabel);
          const comp = compositeCachedRecipe({
            sourceRgba: state.degradedRgba,
            sourceWidth: state.cleanWidth,
            sourceHeight: state.cleanHeight,
            recipe: {
              ...state.recipe,
              // Only compose up to this stage for feeding downstream
              ...Object.fromEntries(
                STAGE_IDS.slice(STAGE_IDS.indexOf(id) + 1).map((
                  later,
                ) => [later, { enabled: false, blend: 0 }]),
              ),
            },
            stageCache: state.stageCache,
            inputKey: state.inputKey,
          });
          curRgba = comp.rgba;
          curW = comp.width;
          curH = comp.height;
          if (blend > 0) upstreamSig = `${upstreamSig}|${id}@${blend}`;
          continue;
        }

        if (!state.readyStages[id]) continue;

        setStatus(`Running ${stageMeta.title} (${stageMeta.modelName}) locally in Web Worker…`);
        const inputBmp = await rgbaToImageBitmap(curRgba, curW, curH);
        const opts = id === "esrgan" ? { maxIn: stageMeta.maxIn } : { maxSide: stageMeta.maxSide };

        let res;
        try {
          res = await clients[id].run(inputBmp, opts);
        } catch (err) {
          if (isDisposedError(err) || clients[id].disposeSeq !== disposeSnapshot[id]) {
            // Mid-run Release is a user-initiated lifecycle action — NEVER flash .status.err!
            setStatus(
              `${stageMeta.modelName} was released from memory mid-run. Loaded stages remain ready.`,
              "neutral",
            );
            return;
          }
          throw err;
        }

        const stageIdx = STAGE_IDS.indexOf(id);
        const upstreamDisposed = STAGE_IDS.slice(0, stageIdx + 1).some(
          (sid) => state.recipe[sid]?.enabled && clients[sid].disposeSeq !== disposeSnapshot[sid],
        );
        if (myRunSeq !== state.runSeq || upstreamDisposed) {
          closeResultBitmaps(res);
          if (upstreamDisposed && myRunSeq === state.runSeq) {
            setStatus(
              "An active stage was released from memory mid-run. Remaining loaded stages stay ready.",
              "neutral",
            );
          }
          return;
        }

        let mainBmp = null;
        let auxBmp = null;
        if (id === "iat") {
          mainBmp = res.enhancedBmp;
          auxBmp = res.gainBmp || null;
        } else if (id === "dehaze") {
          mainBmp = res.dehazedBmp;
          auxBmp = res.hazeBmp || null;
        } else if (id === "uvdoc") {
          mainBmp = res.flatBmp;
        } else if (id === "esrgan") {
          mainBmp = res.esrBmp;
          auxBmp = res.deltaBmp || null;
          closeBitmapSafe(res.bicBmp);
        }

        if (!mainBmp) {
          closeResultBitmaps(res);
          throw new Error(`${stageMeta.modelName} returned no output image.`);
        }

        const wet = bitmapToRgba(mainBmp);
        closeBitmapSafe(mainBmp);

        let auxCanvas = null;
        if (auxBmp) {
          const aux = bitmapToRgba(auxBmp);
          auxCanvas = rgbaToCanvas(aux.rgba, aux.width, aux.height);
          closeBitmapSafe(auxBmp);
        }

        const stageMs = Math.max(1, Math.round(Number(res.ms) || Number(res.infMs) || 1));
        state.stageCache[id] = {
          inputSig: upstreamSig,
          wetRgba: wet.rgba,
          wetWidth: wet.width,
          wetHeight: wet.height,
          auxCanvas,
          ms: stageMs,
          infMs: Number(res.infMs) || stageMs,
        };
        state.timingsMs[id] = stageMs;
        executedLabels.push(`${stageMeta.shortLabel} ${stageMs} ms`);

        // Immediately paint incremental stage progress using ONLY stages <= id so cached
        // downstream stage outputs can never feed back into an earlier worker!
        const prefixRecipe = Object.fromEntries(
          STAGE_IDS.map((sid, sIdx) => [
            sid,
            sIdx <= stageIdx ? state.recipe[sid] : { enabled: false, blend: 0 },
          ]),
        );
        const partial = compositeCachedRecipe({
          sourceRgba: state.degradedRgba,
          sourceWidth: state.cleanWidth,
          sourceHeight: state.cleanHeight,
          recipe: prefixRecipe,
          stageCache: state.stageCache,
          inputKey: state.inputKey,
        });
        curRgba = partial.rgba;
        curW = partial.width;
        curH = partial.height;
        state.restoredRgba = curRgba;
        state.restoredWidth = curW;
        state.restoredHeight = curH;
        state.restoredCanvas = rgbaToCanvas(curRgba, curW, curH);
        scheduleRender();
        updateOpticalDiagnostics();

        if (blend > 0) upstreamSig = `${upstreamSig}|${id}@${blend}`;
      }

      const anyDisposedMidRun = STAGE_IDS.some(
        (sid) => state.recipe[sid]?.enabled && clients[sid].disposeSeq !== disposeSnapshot[sid],
      );
      if (myRunSeq !== state.runSeq || anyDisposedMidRun) return;
      recompositeFromCache();

      const parts = [];
      if (executedLabels.length) parts.push(`Ran ${executedLabels.join(" → ")}`);
      if (reusedLabels.length) parts.push(`reused ${reusedLabels.join(", ")}`);
      setStatus(
        `Restoration complete: ${
          parts.join(" · ")
        }. Drag the wipe or enable the 4× Loupe to inspect.`,
        "ok",
      );
    } catch (err) {
      if (myRunSeq !== state.runSeq) return;
      if (isDisposedError(err)) {
        setStatus("Model released from memory.", "neutral");
        return;
      }
      setStatus(`Restoration failed: ${String(err?.message || err)}`, "err");
    } finally {
      if (myRunSeq === state.runSeq) {
        state.busy = false;
        syncSimButtons();
        syncPackAndActionButtons();
      }
    }
  }

  // ── Preset & Custom Image Loading ──────────────────────────────────────────

  async function selectPreset(presetId, { autoRunIfReady = true } = {}) {
    const preset = getPresetById(presetId);
    const seq = ++state.sourceLoadSeq;

    try {
      const img = await decodeImageUrl(preset.relSrc);
      if (seq !== state.sourceLoadSeq || state.busy) return;
      const nat = validateImageDimensions(img.naturalWidth, img.naturalHeight);
      const dims = computeWorkingDimensions(nat.width, nat.height, MAX_WORKING_SIDE);
      const c = document.createElement("canvas");
      c.width = dims.width;
      c.height = dims.height;
      const ctx = c.getContext("2d", { willReadFrequently: true });
      ctx.fillStyle = "rgb(255 255 255)";
      ctx.fillRect(0, 0, dims.width, dims.height);
      ctx.drawImage(img, 0, 0, dims.width, dims.height);

      for (const btn of presetStrip.querySelectorAll("button[data-preset]")) {
        const active = btn.dataset.preset === preset.id;
        btn.classList.toggle("active", active);
        btn.setAttribute("aria-pressed", active ? "true" : "false");
      }

      state.sourceId = preset.id;
      state.sourceLabel = preset.label;
      state.sourceAttribution = preset.attribution;
      state.isCustomSource = false;
      state.naturalWidth = nat.width;
      state.naturalHeight = nat.height;
      state.cleanWidth = dims.width;
      state.cleanHeight = dims.height;
      state.cleanRgba = new Uint8ClampedArray(ctx.getImageData(0, 0, dims.width, dims.height).data);
      state.sourceVersion += 1;
      state.sim = { ...preset.defaultSim };

      // Keep recipe tuned to the preset while respecting already-loaded stages
      state.recipe = createDefaultRecipe(preset);
      sourceCaption.textContent =
        `${preset.label} (${nat.width}×${nat.height} → working ${dims.width}×${dims.height}) · ${preset.attribution}`;

      syncSimButtons();
      rebuildDegradedSource();

      if (autoRunIfReady && getLoadedCount(STAGE_IDS) > 0) {
        const hasRunnable = STAGE_IDS.some((id) =>
          state.recipe[id].enabled && state.readyStages[id]
        );
        if (hasRunnable) {
          void runRestorationPipeline();
        }
      }
    } catch (err) {
      if (seq !== state.sourceLoadSeq) return;
      setStatus(`Failed to load sample photo: ${String(err?.message || err)}`, "err");
    }
  }

  function applyCustomImage(loaded, sourceTag = "Custom photo") {
    for (const btn of presetStrip.querySelectorAll("button[data-preset]")) {
      btn.classList.remove("active");
      btn.setAttribute("aria-pressed", "false");
    }
    state.sourceId = loaded.label || "custom-photo";
    state.sourceLabel = loaded.label || sourceTag;
    state.sourceAttribution = `${sourceTag} (100% local in browser — never uploaded)`;
    state.isCustomSource = true;
    state.naturalWidth = loaded.naturalWidth;
    state.naturalHeight = loaded.naturalHeight;
    state.cleanWidth = loaded.width;
    state.cleanHeight = loaded.height;
    state.cleanRgba = loaded.rgba;
    state.sourceVersion += 1;
    // Turn off synthetic preview degradations automatically for real user photos!
    state.sim = { lowLight: false, haze: false, curl: false };

    sourceCaption.textContent =
      `${state.sourceLabel} (${loaded.naturalWidth}×${loaded.naturalHeight} → working ${loaded.width}×${loaded.height}) · Local only`;
    syncSimButtons();
    rebuildDegradedSource();

    const hasRunnable = STAGE_IDS.some((id) => state.recipe[id].enabled && state.readyStages[id]);
    if (hasRunnable) {
      void runRestorationPipeline();
    } else {
      setStatus(
        "Photo loaded locally. Click Download Fast Pack (5 MB) or load a stage below to restore it.",
        "ok",
      );
    }
  }

  async function handleIncomingFile(file, sourceTag = "Uploaded photo") {
    if (!file || state.busy) return;
    if (file.type && !file.type.startsWith("image/")) {
      setStatus(
        `Unsupported file type (${file.type}). Please drop or select a PNG, JPEG, or WebP image.`,
        "err",
      );
      return;
    }
    const seq = ++state.sourceLoadSeq;
    try {
      const loaded = await loadUploadedImage(file, { maxSide: MAX_WORKING_SIDE });
      if (seq !== state.sourceLoadSeq || state.busy) return;
      applyCustomImage(loaded, sourceTag);
    } catch (err) {
      if (seq !== state.sourceLoadSeq) return;
      setStatus(`Could not open image: ${String(err?.message || err)}`, "err");
    }
  }

  // ── 1-Click Starter Packs (Drives Mounted createModelLoader Instances) ─────

  function updateDownloadProgressBanner() {
    const activeIds = STAGE_IDS.filter((id) => {
      const s = stageLoaderSnaps[id]?.state;
      return s === "downloading" || s === "initialising";
    });
    if (!activeIds.length) {
      setInlineProgress(null);
      return;
    }
    let weightedDone = 0;
    let totalW = 0;
    let anyDeterminate = false;
    for (const id of activeIds) {
      const w = STAGE_BY_ID[id]?.sizeMB || 1;
      totalW += w;
      const r = stageLoaderSnaps[id]?.progress?.ratio;
      if (Number.isFinite(r)) {
        anyDeterminate = true;
        weightedDone += w * Math.max(0, Math.min(1, r));
      }
    }
    const ratio = anyDeterminate && totalW > 0 ? weightedDone / totalW : null;
    setInlineProgress(ratio ?? 0, ratio == null);
    const names = activeIds.map((id) => STAGE_BY_ID[id]?.shortLabel || id).join(" + ");
    const pct = ratio != null ? ` (${Math.min(99, Math.round(ratio * 100))}%)` : "";
    setStatus(`Downloading & initialising ${names} locally${pct}…`);
  }

  async function triggerLoaderDownload(stageId) {
    if (state.readyStages[stageId]) return "ready";
    const ldr = stageLoaders[stageId];
    if (ldr?.triggerPrimaryAction) {
      await waitForSettledCheck(ldr);
      if (state.readyStages[stageId]) return "ready";
      const res = await ldr.triggerPrimaryAction();
      return state.readyStages[stageId] || res ? "ready" : "error";
    }
    const mount = $(`loader-${stageId}`);
    const root = mount?.querySelector(".model-loader");
    return driveLoaderElement(root);
  }

  async function downloadPack(stageIds, label) {
    if (state.packing) return;
    state.packing = true;
    syncPackAndActionButtons();
    setInlineProgress(0, true);
    setStatus(`Starting ${label} download (cached locally for offline reuse)…`);
    try {
      const results = await Promise.allSettled(stageIds.map((id) => triggerLoaderDownload(id)));
      const readyNow = stageIds.filter((id) => state.readyStages[id]);
      const failedCount = results.filter((r) =>
        r.status === "rejected" || r.value === "error"
      ).length;

      if (readyNow.length > 0 && state.degradedRgba && !state.busy) {
        if (stageIds.includes("iat")) state.recipe.iat.enabled = true;
        if (stageIds.includes("dehaze")) state.recipe.dehaze.enabled = true;
        setInlineProgress(null);
        syncPackAndActionButtons();
        await runRestorationPipeline();
      } else if (failedCount > 0) {
        setInlineProgress(null);
        const modelsDisclosure = $("modelsDisclosure");
        if (modelsDisclosure) modelsDisclosure.open = true;
        setStatus(
          `One or more models in ${label} could not load. Expand Engine & Local Models below to retry.`,
          "err",
        );
      }
    } finally {
      state.packing = false;
      updateDownloadProgressBanner();
      syncPackAndActionButtons();
    }
  }

  // ── Build Preset Strip, Recipe Deck, Inspect Layers, Export Format Bar ─────

  for (const preset of DARKROOM_PRESETS) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "preset-btn";
    btn.dataset.preset = preset.id;
    btn.setAttribute("aria-pressed", preset.id === state.sourceId ? "true" : "false");
    if (preset.id === state.sourceId) btn.classList.add("active");

    const img = document.createElement("img");
    img.src = preset.relSrc;
    img.alt = `${preset.label} sample photo`;
    img.loading = "lazy";
    img.decoding = "async";

    const info = document.createElement("span");
    info.className = "preset-info";
    const strong = document.createElement("strong");
    strong.textContent = preset.label;
    const sub = document.createElement("span");
    sub.textContent = preset.subtitle;
    info.append(strong, sub);

    btn.append(img, info);
    btn.addEventListener("click", () => {
      if (!state.busy) void selectPreset(preset.id);
    });
    presetStrip.append(btn);
  }

  for (const layer of INSPECT_LAYERS) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "secondary chip-btn";
    btn.dataset.layer = layer.id;
    btn.textContent = layer.label;
    btn.setAttribute("aria-pressed", layer.id === state.inspectLayer ? "true" : "false");
    btn.addEventListener("click", () => {
      state.inspectLayer = layer.id;
      syncInspectLayerButtons();
      scheduleRender();
    });
    inspectLayerBar.append(btn);
  }

  for (const stage of RESTORATION_STAGES) {
    const card = document.createElement("div");
    card.className = "recipe-card";
    card.dataset.stage = stage.id;

    const head = document.createElement("div");
    head.className = "recipe-head";

    const meta = document.createElement("div");
    meta.className = "recipe-meta";
    const title = document.createElement("strong");
    title.textContent = stage.title.replace(/^Stage \d+\s*·\s*/, "");
    const sub = document.createElement("span");
    sub.textContent = stage.modelName;
    meta.append(title, sub);

    const badge = document.createElement("span");
    badge.className = "stage-pill";
    badge.textContent = `${stage.sizeMB} MB`;

    const toggleBtn = document.createElement("button");
    toggleBtn.type = "button";
    toggleBtn.className = "secondary stage-switch";
    toggleBtn.setAttribute("role", "switch");
    toggleBtn.setAttribute("aria-label", `Toggle ${stage.title}`);
    toggleBtn.setAttribute("aria-checked", state.recipe[stage.id].enabled ? "true" : "false");
    toggleBtn.textContent = state.recipe[stage.id].enabled ? "ON" : "OFF";

    head.append(meta, badge, toggleBtn);

    const blendRow = document.createElement("div");
    blendRow.className = "blend-row";
    const blendLabel = document.createElement("label");
    const blendId = `blend-${stage.id}`;
    blendLabel.setAttribute("for", blendId);
    blendLabel.textContent = "Strength";

    const blendInput = document.createElement("input");
    blendInput.type = "range";
    blendInput.id = blendId;
    blendInput.min = "0";
    blendInput.max = "100";
    blendInput.step = "5";
    blendInput.value = String(state.recipe[stage.id].blend);
    blendInput.setAttribute("aria-label", `${stage.shortLabel} wet/dry blend percentage`);

    const blendOut = document.createElement("output");
    blendOut.setAttribute("for", blendId);
    blendOut.textContent = `${state.recipe[stage.id].blend}%`;

    blendRow.append(blendLabel, blendInput, blendOut);
    card.append(head, blendRow);
    recipeList.append(card);

    stageUi.set(stage.id, { card, badge, toggleBtn, blendInput, blendOut });

    toggleBtn.addEventListener("click", () => {
      if (state.busy) return;
      state.recipe[stage.id].enabled = !state.recipe[stage.id].enabled;
      const plan = planRecipeExecution({
        recipe: state.recipe,
        readyStages: state.readyStages,
        stageCache: state.stageCache,
        inputKey: state.inputKey,
      });
      if (state.recipe[stage.id].enabled && !state.readyStages[stage.id]) {
        recompositeFromCache();
        setStatus(
          `${stage.modelName} (${stage.sizeMB} MB) enabled — click Download & Restore above to run it locally.`,
          "neutral",
        );
      } else if (plan.stagesToRun.length > 0) {
        void runRestorationPipeline();
      } else {
        recompositeFromCache();
        setStatus(
          `0 ms live recipe update (${stage.shortLabel} ${
            state.recipe[stage.id].enabled ? "ON" : "OFF"
          }).`,
          "ok",
        );
      }
    });

    blendInput.addEventListener("input", () => {
      state.recipe[stage.id].blend = clampNumber(blendInput.value, 0, 100, 100);
      blendOut.textContent = `${state.recipe[stage.id].blend}%`;
      recompositeFromCache();
    });

    blendInput.addEventListener("change", () => {
      // If a downstream enabled ready stage depends on this upstream stage's blend, refresh only downstream!
      const plan = planRecipeExecution({
        recipe: state.recipe,
        readyStages: state.readyStages,
        stageCache: state.stageCache,
        inputKey: state.inputKey,
      });
      if (plan.stagesToRun.length > 0 && !state.busy) {
        void runRestorationPipeline();
      }
    });
  }

  for (const fmt of EXPORT_FORMATS) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "secondary chip-btn";
    btn.dataset.format = fmt.id;
    btn.textContent = fmt.label;
    btn.setAttribute("aria-pressed", fmt.id === state.exportFormat ? "true" : "false");
    if (fmt.id === state.exportFormat) btn.classList.add("active");
    btn.addEventListener("click", () => {
      state.exportFormat = fmt.id;
      for (const b of formatBar.querySelectorAll("button[data-format]")) {
        const active = b.dataset.format === fmt.id;
        b.classList.toggle("active", active);
        b.setAttribute("aria-pressed", active ? "true" : "false");
      }
      qualityRow.hidden = !fmt.lossy;
      scheduleExportSizeEstimate();
    });
    formatBar.append(btn);
  }

  // ── Mount All 4 Shared createModelLoader Slots (Exact Literal modelId!) ────

  function onStageReady(id, info) {
    state.readyStages[id] = true;
    syncPackAndActionButtons();
    const stageMeta = STAGE_BY_ID[id];
    setStatus(
      `${stageMeta.title} (${stageMeta.modelName}) ready on ${info.device.toUpperCase()}.`,
      "ok",
    );

    // Auto-run once on returning cached visit (or when an enabled stage finishes loading),
    // suppressed while downloadPack() is orchestrating a multi-stage pack so Stage 1 doesn't
    // steal state.busy while Stage 2 is still finishing!
    if (
      !state.packing &&
      state.degradedRgba &&
      !state.busy &&
      state.recipe[id]?.enabled &&
      !state.stageCache[id]
    ) {
      // If Fast Pack is auto-initializing from cache, wait a tick to batch IAT + MicroDehaze cleanly
      if (!state.autoRanInitialFastPack && (id === "iat" || id === "dehaze")) {
        state.autoRanInitialFastPack = true;
        setTimeout(() => {
          if (!state.packing && !state.busy && state.degradedRgba) void runRestorationPipeline();
        }, 60);
      } else {
        void runRestorationPipeline();
      }
    }
  }

  function onStageDispose(id) {
    state.readyStages[id] = false;
    delete state.stageCache[id];
    delete state.timingsMs[id];
    recompositeFromCache();
    syncPackAndActionButtons();
    // Neutral calm message — NEVER flash .status.err on user-initiated Release!
    setStatus(
      `${STAGE_BY_ID[id].modelName} released from memory. Weights stay cached on disk.`,
      "neutral",
    );
  }

  stageLoaders.iat = createModelLoader({
    mount: $("loader-iat"),
    group: false,
    model: {
      modelId: "Pezhgorski/IAT-ONNX",
      runtime: "onnxruntime-web",
      dtype: "fp32",
      sizeMB: 1,
      requiresWebGPU: false,
    },
    load: (onProgress) => clients.iat.load(onProgress),
    onReady: (info) => onStageReady("iat", info),
    dispose: () => clients.iat.dispose("IAT Low-Light released from memory"),
    onDispose: () => onStageDispose("iat"),
  });

  stageLoaders.dehaze = createModelLoader({
    mount: $("loader-dehaze"),
    group: false,
    model: {
      modelId: "Vive-k-kumar/micro-dehaze-net",
      runtime: "onnxruntime-web",
      dtype: "fp32",
      sizeMB: 4,
      requiresWebGPU: false,
    },
    load: (onProgress) => clients.dehaze.load(onProgress),
    onReady: (info) => onStageReady("dehaze", info),
    dispose: () => clients.dehaze.dispose("MicroDehazeNet released from memory"),
    onDispose: () => onStageDispose("dehaze"),
  });

  stageLoaders.uvdoc = createModelLoader({
    mount: $("loader-uvdoc"),
    group: false,
    model: {
      modelId: "PaddlePaddle/UVDoc_onnx",
      runtime: "onnxruntime-web",
      dtype: "fp32",
      sizeMB: 30,
      requiresWebGPU: false,
    },
    load: (onProgress) => clients.uvdoc.load(onProgress),
    onReady: (info) => onStageReady("uvdoc", info),
    dispose: () => clients.uvdoc.dispose("UVDoc released from memory"),
    onDispose: () => onStageDispose("uvdoc"),
  });

  stageLoaders.esrgan = createModelLoader({
    mount: $("loader-esrgan"),
    group: false,
    model: {
      modelId: "SceneWorks/real-esrgan-onnx",
      runtime: "onnxruntime-web",
      dtype: "fp32",
      sizeMB: 67,
      requiresWebGPU: false,
    },
    load: (onProgress) => clients.esrgan.load(onProgress),
    onReady: (info) => onStageReady("esrgan", info),
    dispose: () => clients.esrgan.dispose("Real-ESRGAN released from memory"),
    onDispose: () => onStageDispose("esrgan"),
  });

  for (const id of STAGE_IDS) {
    stageLoaders[id]?.subscribe?.((snap) => {
      stageLoaderSnaps[id] = snap;
      updateDownloadProgressBanner();
      syncPackAndActionButtons();
    });
  }

  // ── Pointer & Keyboard Darkroom Viewport Interactions ──────────────────────

  let dragMode = null; // "wipe" | "loupe" | null

  function updateFromPointer(e, mode) {
    const rect = darkroomCanvas.getBoundingClientRect();
    if (!rect.width || !rect.height || !darkroomCanvas.width || !darkroomCanvas.height) return;
    const pt = projectClientToImage(
      e.clientX,
      e.clientY,
      rect,
      darkroomCanvas.width,
      darkroomCanvas.height,
    );
    if (mode === "wipe") {
      state.wipePct = Math.round(pt.nx * 100);
    } else if (mode === "loupe") {
      state.loupeNx = pt.nx;
      state.loupeNy = pt.ny;
    }
    scheduleRender();
  }

  darkroomCanvas.addEventListener("pointerdown", (e) => {
    if (e.button !== 0 && e.pointerType === "mouse") return;
    const rect = darkroomCanvas.getBoundingClientRect();
    const pt = projectClientToImage(
      e.clientX,
      e.clientY,
      rect,
      darkroomCanvas.width || 1,
      darkroomCanvas.height || 1,
    );
    const nearWipe = Math.abs(pt.nx * 100 - state.wipePct) <= 6;
    dragMode = state.loupeEnabled && !nearWipe ? "loupe" : "wipe";
    darkroomCanvas.setPointerCapture?.(e.pointerId);
    updateFromPointer(e, dragMode);
  });

  darkroomCanvas.addEventListener("pointermove", (e) => {
    if (dragMode) {
      updateFromPointer(e, dragMode);
    } else if (state.loupeEnabled && e.pointerType === "mouse") {
      updateFromPointer(e, "loupe");
    }
  });

  const endDrag = () => {
    dragMode = null;
  };
  darkroomCanvas.addEventListener("pointerup", endDrag);
  darkroomCanvas.addEventListener("pointercancel", endDrag);

  wipeRange.addEventListener("input", () => {
    state.wipePct = clampNumber(wipeRange.value, 0, 100, 50);
    scheduleRender();
  });

  darkroomCanvas.addEventListener("keydown", (e) => {
    const step = e.shiftKey ? 10 : 2;
    const loupeStep = e.shiftKey ? 0.08 : 0.03;
    if (e.key === "ArrowLeft") {
      e.preventDefault();
      if (e.altKey && state.loupeEnabled) {
        state.loupeNx = clampNumber(state.loupeNx - loupeStep, 0, 1, 0.5);
      } else state.wipePct = clampNumber(state.wipePct - step, 0, 100, 50);
      scheduleRender();
    } else if (e.key === "ArrowRight") {
      e.preventDefault();
      if (e.altKey && state.loupeEnabled) {
        state.loupeNx = clampNumber(state.loupeNx + loupeStep, 0, 1, 0.5);
      } else state.wipePct = clampNumber(state.wipePct + step, 0, 100, 50);
      scheduleRender();
    } else if (e.key === "ArrowUp" && state.loupeEnabled) {
      e.preventDefault();
      state.loupeNy = clampNumber(state.loupeNy - loupeStep, 0, 1, 0.5);
      scheduleRender();
    } else if (e.key === "ArrowDown" && state.loupeEnabled) {
      e.preventDefault();
      state.loupeNy = clampNumber(state.loupeNy + loupeStep, 0, 1, 0.5);
      scheduleRender();
    } else if (e.key === "Home") {
      e.preventDefault();
      state.wipePct = 0;
      scheduleRender();
    } else if (e.key === "End") {
      e.preventDefault();
      state.wipePct = 100;
      scheduleRender();
    } else if (e.key.toLowerCase() === "l") {
      e.preventDefault();
      loupeToggleBtn.click();
    }
  });

  loupeToggleBtn.addEventListener("click", () => {
    state.loupeEnabled = !state.loupeEnabled;
    loupeToggleBtn.setAttribute("aria-pressed", state.loupeEnabled ? "true" : "false");
    loupeToggleBtn.classList.toggle("active", state.loupeEnabled);
    loupeToggleBtn.textContent = state.loupeEnabled ? "4× Loupe: ON" : "4× Loupe: OFF";
    scheduleRender();
  });

  // ── Action Bar, Preview Degradation Toggles, Upload, Drop, Paste ───────────

  if (fastPackBtn) {
    fastPackBtn.addEventListener("click", () => {
      void downloadPack(
        ["iat", "dehaze"],
        `Fast Pack (IAT + MicroDehaze · ${FAST_PACK_SIZE_MB} MB)`,
      );
    });
  }
  if (allPackBtn) {
    allPackBtn.addEventListener("click", () => {
      void downloadPack(STAGE_IDS, `All 4 Restoration Stages (~${ALL_STAGES_SIZE_MB} MB)`);
    });
  }
  runPipelineBtn.addEventListener("click", () => {
    const missingEnabled = getEnabledMissingStages();
    if (missingEnabled.length > 0) {
      const names = missingEnabled.map((id) => STAGE_BY_ID[id]?.shortLabel || id).join(" + ");
      const mb = sumStagesMB(missingEnabled);
      void downloadPack(missingEnabled, `${names} (~${mb} MB)`);
      return;
    }
    const enabledReady = STAGE_IDS.filter((id) =>
      state.recipe[id]?.enabled && state.readyStages[id]
    );
    if (enabledReady.length === 0) {
      state.recipe.iat.enabled = true;
      state.recipe.dehaze.enabled = true;
      syncPackAndActionButtons();
      void downloadPack(
        ["iat", "dehaze"],
        `Fast Pack (IAT + MicroDehaze · ${FAST_PACK_SIZE_MB} MB)`,
      );
      return;
    }
    const plan = planRecipeExecution({
      recipe: state.recipe,
      readyStages: state.readyStages,
      stageCache: state.stageCache,
      inputKey: state.inputKey,
    });
    void runRestorationPipeline({ forceRecompute: plan.stagesToRun.length === 0 });
  });
  resetRecipeBtn.addEventListener("click", () => {
    if (state.busy) return;
    const preset = state.isCustomSource ? null : getPresetById(state.sourceId);
    state.recipe = createDefaultRecipe(preset);
    state.inspectLayer = "restored";
    state.wipePct = 50;
    recompositeFromCache();
    setStatus("Recipe reset to default blend weights.", "neutral");
  });

  function wireSimToggle(btn, key) {
    btn.addEventListener("click", () => {
      if (state.busy) return;
      state.sim[key] = !state.sim[key];
      syncSimButtons();
      rebuildDegradedSource();
      const hasRunnable = STAGE_IDS.some((id) => state.recipe[id].enabled && state.readyStages[id]);
      if (hasRunnable) {
        void runRestorationPipeline();
      }
    });
  }
  wireSimToggle(simLowLightBtn, "lowLight");
  wireSimToggle(simHazeBtn, "haze");
  wireSimToggle(simCurlBtn, "curl");

  fileInput.addEventListener("change", () => {
    const file = fileInput.files?.[0];
    fileInput.value = "";
    if (file) void handleIncomingFile(file, "Uploaded photo");
  });

  // Drag-and-drop onto canvas frame or page
  let dragDepth = 0;
  const setDropHover = (on) => {
    stageFrame.dataset.dropHover = on ? "true" : "false";
  };
  document.addEventListener("dragenter", (e) => {
    if (e.dataTransfer?.types?.includes("Files")) {
      dragDepth += 1;
      setDropHover(true);
    }
  });
  document.addEventListener("dragover", (e) => {
    if (e.dataTransfer?.types?.includes("Files")) {
      e.preventDefault();
    }
  });
  document.addEventListener("dragleave", () => {
    dragDepth = Math.max(0, dragDepth - 1);
    if (dragDepth === 0) setDropHover(false);
  });
  document.addEventListener("drop", (e) => {
    dragDepth = 0;
    setDropHover(false);
    const file = e.dataTransfer?.files?.[0];
    if (file) {
      e.preventDefault();
      void handleIncomingFile(file, "Dropped photo");
    }
  });

  // Ctrl/Cmd+V Clipboard Image Paste
  document.addEventListener("paste", (e) => {
    if (state.busy) return;
    const items = e.clipboardData?.items;
    if (!items) return;
    for (const item of items) {
      if (item.type && item.type.startsWith("image/")) {
        const file = item.getAsFile();
        if (file) {
          e.preventDefault();
          void handleIncomingFile(file, "Pasted image");
          return;
        }
      }
    }
  });

  // ── User-Initiated Camera Modal (<dialog closedby="any">) ──────────────────

  function setCameraError(msg) {
    cameraAlert.textContent = msg || "";
    cameraAlert.hidden = !msg;
  }

  function syncCameraButtons() {
    cameraSnapBtn.disabled = !camera.active;
    cameraStopBtn.disabled = !camera.active;
    cameraFlipBtn.disabled = !camera.active;
    cameraStartBtn.textContent = camera.active ? "Restart Camera" : "Enable Camera";
  }

  let cameraPreviewSeq = 0;

  function stopCameraPreview() {
    cameraPreviewSeq += 1;
    camera.stop();
    if (cameraVideo.srcObject) {
      cameraVideo.srcObject = null;
    }
    syncCameraButtons();
  }

  async function startCameraPreview() {
    const reqSeq = ++cameraPreviewSeq;
    let stream = null;
    setCameraError("");
    cameraStatus.textContent = "Requesting camera access (stays 100% local in your browser)…";
    try {
      stream = await camera.start();
      if (!stream) return; // Aborted mid-request by modal close / stop / pagehide
      if (reqSeq !== cameraPreviewSeq || !cameraDialog.open) {
        stopStreamTracks(stream);
        if (camera.stream === stream) camera.stop();
        if (cameraVideo.srcObject === stream) cameraVideo.srcObject = null;
        syncCameraButtons();
        return;
      }
      cameraVideo.srcObject = stream;
      await cameraVideo.play().catch(() => {});
      if (
        reqSeq !== cameraPreviewSeq || !camera.active || camera.stream !== stream ||
        !cameraDialog.open
      ) {
        stopStreamTracks(stream);
        if (camera.stream === stream) camera.stop();
        if (cameraVideo.srcObject === stream) cameraVideo.srcObject = null;
        syncCameraButtons();
        return;
      }
      cameraStatus.textContent = `Camera live (${
        camera.facingMode === "environment" ? "rear" : "front"
      }). Frame your photo and click Capture Photo.`;
      syncCameraButtons();
    } catch (err) {
      if (stream) {
        stopStreamTracks(stream);
        if (camera.stream === stream) camera.stop();
        if (cameraVideo.srcObject === stream) cameraVideo.srcObject = null;
      }
      if (reqSeq !== cameraPreviewSeq || !cameraDialog.open) {
        syncCameraButtons();
        return;
      }
      stopCameraPreview();
      const classified = CameraCaptureController.classifyError(err);
      setCameraError(classified.message);
      cameraStatus.textContent = "Camera inactive.";
      syncCameraButtons();
    }
  }

  cameraOpenBtn.addEventListener("click", () => {
    setCameraError("");
    cameraStatus.textContent = "Review the privacy note above, then click Enable Camera to start.";
    syncCameraButtons();
    if (typeof cameraDialog.showModal === "function") {
      cameraDialog.showModal();
    } else {
      cameraDialog.setAttribute("open", "");
    }
  });

  cameraStartBtn.addEventListener("click", () => {
    void startCameraPreview();
  });

  cameraFlipBtn.addEventListener("click", () => {
    camera.facingMode = camera.facingMode === "environment" ? "user" : "environment";
    void startCameraPreview();
  });

  cameraStopBtn.addEventListener("click", () => {
    stopCameraPreview();
    cameraStatus.textContent = "Camera stopped. All media tracks released.";
  });

  cameraSnapBtn.addEventListener("click", () => {
    if (!camera.active) return;
    const vw = cameraVideo.videoWidth;
    const vh = cameraVideo.videoHeight;
    if (!vw || !vh) {
      setCameraError("Camera frame is not ready yet. Wait a moment and try Capture Photo again.");
      return;
    }
    const dims = computeWorkingDimensions(vw, vh, MAX_WORKING_SIDE);
    const c = document.createElement("canvas");
    c.width = dims.width;
    c.height = dims.height;
    const ctx = c.getContext("2d", { willReadFrequently: true });
    ctx.fillStyle = "rgb(255 255 255)";
    ctx.fillRect(0, 0, dims.width, dims.height);
    ctx.drawImage(cameraVideo, 0, 0, dims.width, dims.height);
    const rgba = new Uint8ClampedArray(ctx.getImageData(0, 0, dims.width, dims.height).data);
    stopCameraPreview();
    cameraDialog.close?.();
    cameraDialog.removeAttribute("open");
    applyCustomImage(
      {
        label: "camera-snapshot",
        naturalWidth: vw,
        naturalHeight: vh,
        width: dims.width,
        height: dims.height,
        rgba,
      },
      "Camera capture",
    );
  });

  cameraCloseBtn.addEventListener("click", () => {
    stopCameraPreview();
    cameraDialog.close?.();
    cameraDialog.removeAttribute("open");
  });

  cameraDialog.addEventListener("close", () => {
    stopCameraPreview();
  });

  // ── Export Deck Events ─────────────────────────────────────────────────────

  qualityInput.addEventListener("input", () => {
    state.exportQuality = clampNumber(qualityInput.value, 50, 100, 88);
    qualityOut.textContent = `${state.exportQuality}%`;
    scheduleExportSizeEstimate();
  });

  downloadExportBtn.addEventListener("click", async () => {
    if (!state.restoredCanvas || state.busy) return;
    setExportStatus("Encoding image locally…");
    try {
      const res = await exportCanvasWithSnapshot(state.restoredCanvas, {
        sourceId: state.sourceId,
        sourceLabel: state.sourceLabel,
        formatId: state.exportFormat,
        quality: state.exportQuality,
        width: state.restoredWidth,
        height: state.restoredHeight,
        recipe: state.recipe,
      });
      setExportStatus(
        `Saved ${res.filename} (${formatByteSize(res.bytes)} · ${res.width}×${res.height}).`,
        "ok",
      );
    } catch (err) {
      setExportStatus(`Export failed: ${String(err?.message || err)}`, "err");
    }
  });

  copyImageBtn.addEventListener("click", async () => {
    if (!state.restoredCanvas || state.busy) return;
    if (!navigator.clipboard?.write || typeof ClipboardItem === "undefined") {
      setExportStatus("Clipboard image copy is not supported in this browser.", "err");
      return;
    }
    setExportStatus("Copying PNG to clipboard…");
    try {
      const encoded = await encodeCanvasBlob(state.restoredCanvas, { mime: "image/png" });
      await navigator.clipboard.write([new ClipboardItem({ "image/png": encoded.blob })]);
      setExportStatus(
        `Copied ${state.restoredWidth}×${state.restoredHeight} PNG (${
          formatByteSize(encoded.bytes)
        }) to clipboard.`,
        "ok",
      );
    } catch (err) {
      setExportStatus(`Clipboard copy failed: ${String(err?.message || err)}`, "err");
    }
  });

  exportRecipeBtn.addEventListener("click", () => {
    const json = formatDarkroomRecipeJson({
      sourceId: state.sourceId,
      sourceLabel: state.sourceLabel,
      sourceAttribution: state.sourceAttribution,
      naturalWidth: state.naturalWidth,
      naturalHeight: state.naturalHeight,
      outputWidth: state.restoredWidth,
      outputHeight: state.restoredHeight,
      simulations: state.sim,
      recipe: state.recipe,
      timingsMs: state.timingsMs,
      readyStages: state.readyStages,
      opticalDelta: state.opticalDelta,
      exportInfo: state.exportEstimate,
    });
    const blob = new Blob([json], { type: "application/json;charset=utf-8" });
    deliverBlobDownload(
      blob,
      `photo-darkroom-${captureExportSnapshot({ sourceId: state.sourceId }).sourceId}-recipe.json`,
    );
    setExportStatus("Exported non-destructive darkroom recipe JSON.", "ok");
  });

  // React to light/dark theme switches so canvas divider + RGB histograms stay high-contrast
  const darkMq = typeof window !== "undefined" && window.matchMedia
    ? window.matchMedia("(prefers-color-scheme: dark)")
    : null;
  darkMq?.addEventListener?.("change", () => {
    scheduleRender();
    if (state.opticalDelta) {
      drawHistogramCanvas(histBeforeCanvas, state.opticalDelta.before.histogram);
      drawHistogramCanvas(histAfterCanvas, state.opticalDelta.after.histogram);
    }
  });

  // Resize observer keeps loupe positioning exact across desktop/mobile layout shifts
  if (typeof ResizeObserver !== "undefined") {
    const ro = new ResizeObserver(() => {
      if (state.loupeEnabled) scheduleRender();
    });
    ro.observe(viewportBox);
  }

  // Deterministic teardown on pagehide: stop camera tracks, revoke blob URLs, dispose all 4 workers
  window.addEventListener("pagehide", () => {
    if (state.rafId) cancelAnimationFrame(state.rafId);
    clearTimeout(state.exportTimerId);
    studioBar?.destroy?.();
    stopCameraPreview();
    revokeAllDownloadUrls();
    void Promise.allSettled(STAGE_IDS.map((id) => clients[id].dispose("Page unloaded")));
  });

  // Initial paint: load default curated preset immediately above the fold (auto-runs if cached models already ready)
  syncSimButtons();
  syncPackAndActionButtons();
  void selectPreset(DARKROOM_PRESETS[0].id, { autoRunIfReady: true });

  return {
    state,
    clients,
    camera,
    selectPreset,
    runRestorationPipeline,
    downloadPack,
    anyStageBusyOrLoading,
  };
}
