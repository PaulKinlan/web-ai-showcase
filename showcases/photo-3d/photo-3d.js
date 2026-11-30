// Photo 3D Studio controller for /showcases/photo-3d/ — 3D photo flythrough, RGBD point cloud & object
// cutout studio chaining TWO existing audited on-device workers with zero weight duplication:
//   Stage 1 (required, ~105.3 MB): ../../models/depth-anything-v3-small/worker.js
//            onnx-community/depth-anything-v3-small · onnxruntime-web 1.21.0 CPU WASM fp32 + external data
//            → predicted_depth + confidence + intrinsics + extrinsics per photo
//   Stage 2 (optional, ~20.6–31.1 MB): ../../models/edgetam-segmentation/worker.js
//            onnx-community/EdgeTAM-ONNX · Transformers.js 4.3.0 local pin (WebGPU fp16 / WASM fp16+fp32)
//            → click-prompted foreground masks (3 ambiguity candidates + IoU scores)
//
// Zero DOM access at module top level, so Node unit tests can import StageWorkerClient, createCamGuard,
// driveLoaderElement and the helpers below without a browser.

import {
  applyFocusPlaneDof,
  boxBlurRgba,
  buildCutoutRgba,
  buildPointCloud,
  captureExportSnapshot,
  cinemaWobble,
  clamp,
  clientToNormalized,
  cloudCacheKey,
  colorizeDepthView,
  computeBoundedSize,
  computeDa3Grid,
  computeMaskBounds,
  computePercentiles,
  DA3_DETAIL_RES,
  DA3_FAST_RES,
  DA3_SIZE_MB,
  DEFAULT_VIEW_STATE,
  depthToNearness,
  dimRgba,
  EDGETAM_WASM_MB,
  encodePngGray,
  exportStem,
  formatBytes,
  formatHashState,
  getColormapLut,
  getPresetById,
  isSnapshotCurrent,
  normalizeField,
  parallaxShiftFromOrbit,
  parallaxWarp,
  parseHashState,
  parsePlyHeader,
  PRESETS,
  quantizeNearness,
  readIntrinsics,
  renderCutoutScene,
  renderPointCloud,
  resampleFieldBilinear,
  resampleMaskNearest,
  rgbaToRgb,
  serializePlyAscii,
  serializePlyBinary,
  validateImageDimensions,
  VIEW_MODES,
  warpSourceCoord,
  WORK_MAX_SIDE,
} from "./photo-3d-core.mjs";

export const WORKER_URLS = Object.freeze({
  da3: new URL("../../models/depth-anything-v3-small/worker.js", import.meta.url),
  edgetam: new URL("../../models/edgetam-segmentation/worker.js", import.meta.url),
});

// ── Disposal errors (user-initiated Release must never surface as a red error) ──────────────────

function createDisposedError(message) {
  const err = new Error(message);
  err.code = "DISPOSED";
  err.isDisposed = true;
  return err;
}

export function isDisposedError(err) {
  return Boolean(err && (err.isDisposed === true || err.code === "DISPOSED"));
}

// ── FIFO-serialised stage worker client (≤ 1 in-flight request, coalesced load) ──────────────────

export class StageWorkerClient {
  constructor({ label, workerUrl, workerFactory = null, resultTypes = ["result"] }) {
    this.label = label;
    this.workerUrl = workerUrl;
    this._workerFactory = workerFactory;
    this._resultTypes = new Set(resultTypes);
    this.worker = null;
    this.ready = false;
    this.readyInfo = null;
    this.disposeSeq = 0;
    this.onProgress = null;
    this._loading = false;
    this._loadWaiters = [];
    this._pending = new Map();
    this._queue = [];
    this._running = false;
    this._id = 0;
  }

  _ensureWorker() {
    if (this.worker) return this.worker;
    const worker = this._workerFactory
      ? this._workerFactory(this.workerUrl)
      : new Worker(this.workerUrl, { type: "module" });
    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._terminate(worker);
      this._rejectAll(err);
    };
    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return; // stale worker after dispose — drop silently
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

  _terminate(worker) {
    if (this.worker === worker) this.worker = null;
    this.ready = false;
    this.readyInfo = null;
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
    const queued = this._queue;
    this._queue = [];
    for (const q of queued) q.reject(err);
  }

  _drain() {
    while (!this._running && this._queue.length) {
      const next = this._queue.shift();
      if (next.worker !== this.worker || !this.ready) {
        next.reject(createDisposedError(`${this.label} was released before this request started.`));
        continue;
      }
      const id = ++this._id;
      this._running = true;
      this._pending.set(id, next);
      try {
        next.worker.postMessage({ ...next.payload, type: next.type, id }, next.transfer || []);
      } catch (err) {
        this._pending.delete(id);
        this._running = false;
        next.reject(err instanceof Error ? err : new Error(String(err)));
      }
    }
  }

  _onMessage(msg, worker) {
    if (!msg || typeof msg !== "object") return;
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
      this._drain();
      return;
    }
    if (this._resultTypes.has(msg.type)) {
      const p = msg.id != null ? this._pending.get(msg.id) : null;
      if (!p) return;
      this._pending.delete(msg.id);
      this._running = false;
      p.resolve(msg);
      this._drain();
      return;
    }
    if (msg.type === "error") {
      const err = new Error(msg.message || `${this.label} failed`);
      if (msg.id != null && this._pending.has(msg.id)) {
        const p = this._pending.get(msg.id);
        this._pending.delete(msg.id);
        this._running = false;
        p.reject(err);
        this._drain();
      } else {
        // Load-phase / unattributed error: tear the worker down so Retry spawns a clean one.
        this._terminate(worker);
        this._rejectAll(err);
      }
    }
  }

  load(onProgress, payload = {}) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) return Promise.resolve(this.readyInfo);
    const worker = this._ensureWorker();
    const shouldPost = !this._loading;
    this._loading = true;
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (!shouldPost) return;
      try {
        worker.postMessage({ ...payload, type: "load" });
      } catch (err) {
        this._terminate(worker);
        this._rejectAll(err instanceof Error ? err : new Error(String(err)));
      }
    });
  }

  request(type, payload = {}, transfer = []) {
    if (!this.worker || !this.ready) {
      return Promise.reject(createDisposedError(`${this.label} is not loaded.`));
    }
    const worker = this.worker;
    return new Promise((resolve, reject) => {
      this._queue.push({ worker, type, payload, transfer, resolve, reject });
      this._drain();
    });
  }

  dispose(reason = `${this.label} released from memory`) {
    this.disposeSeq += 1;
    const w = this.worker;
    this._terminate(w);
    this._rejectAll(createDisposedError(reason));
  }
}

// ── Camera guard: aborts late getUserMedia streams, catches play() rejection, stops on pagehide ─

export function createCamGuard({
  getUserMedia = typeof navigator !== "undefined" && navigator.mediaDevices?.getUserMedia
    ? (constraints) => navigator.mediaDevices.getUserMedia(constraints)
    : null,
  win = typeof window !== "undefined" ? window : null,
} = {}) {
  let startGen = 0;
  let activeStream = null;
  let activeVideo = null;

  const stopTracks = (stream) => {
    if (!stream || typeof stream.getTracks !== "function") return;
    for (const t of stream.getTracks()) {
      try {
        t.stop();
      } catch { /* ignore */ }
    }
  };

  const detachVideo = (videoEl, stream) => {
    if (!videoEl) return;
    if (stream && videoEl.srcObject !== stream) return;
    try {
      videoEl.pause?.();
      videoEl.srcObject = null;
    } catch { /* ignore */ }
  };

  function stop() {
    startGen += 1;
    const prev = activeStream;
    activeStream = null;
    stopTracks(prev);
    detachVideo(activeVideo, null);
    activeVideo = null;
  }

  const onPageHide = () => stop();
  win?.addEventListener?.("pagehide", onPageHide);

  async function start(
    videoEl,
    constraints = {
      video: { facingMode: "environment", width: { ideal: 1280 }, height: { ideal: 960 } },
      audio: false,
    },
  ) {
    if (typeof getUserMedia !== "function") {
      const err = new Error(
        "Camera access (navigator.mediaDevices.getUserMedia) is unavailable here — it needs HTTPS or localhost.",
      );
      err.code = "UNSUPPORTED";
      throw err;
    }
    stop();
    const myGen = ++startGen;
    let stream;
    try {
      stream = await getUserMedia(constraints);
    } catch (err) {
      if (myGen !== startGen) return { aborted: true, stream: null };
      if (err?.name === "OverconstrainedError" || err?.name === "ConstraintNotSatisfiedError") {
        try {
          stream = await getUserMedia({ video: true, audio: false });
        } catch (fallbackErr) {
          if (myGen !== startGen) return { aborted: true, stream: null };
          throw fallbackErr;
        }
      } else {
        throw err;
      }
    }
    if (myGen !== startGen) {
      stopTracks(stream);
      return { aborted: true, stream: null };
    }
    activeStream = stream;
    activeVideo = videoEl || null;
    if (videoEl) {
      try {
        videoEl.srcObject = stream;
        await videoEl.play?.();
      } catch (err) {
        stopTracks(stream);
        if (activeStream === stream) activeStream = null;
        detachVideo(videoEl, stream);
        if (activeVideo === videoEl) activeVideo = null;
        if (myGen !== startGen) return { aborted: true, stream: null };
        throw err;
      }
      if (myGen !== startGen) {
        stopTracks(stream);
        detachVideo(videoEl, stream);
        return { aborted: true, stream: null };
      }
    }
    return { aborted: false, stream };
  }

  function destroy() {
    stop();
    win?.removeEventListener?.("pagehide", onPageHide);
  }

  return {
    start,
    stop,
    destroy,
    get isActive() {
      return activeStream != null;
    },
    get startGen() {
      return startGen;
    },
  };
}

export function classifyCameraError(err) {
  if (err?.code === "UNSUPPORTED") {
    return "Camera unavailable here (needs HTTPS or localhost). Upload, paste or pick a sample instead.";
  }
  switch (err?.name) {
    case "NotAllowedError":
    case "SecurityError":
      return "Camera permission was denied. Allow camera access in the address bar, then press Enable Camera again.";
    case "NotFoundError":
      return "No camera was found on this device. Upload or paste a photo instead.";
    case "NotReadableError":
    case "AbortError":
      return "The camera is busy in another app or tab. Close it and press Enable Camera again.";
    default:
      return `Could not start the camera: ${String(err?.message || err)}`;
  }
}

// ── Drive a mounted createModelLoader card from a one-click pack button ─────────────────────────

/**
 * Click the loader's primary action (Download / Retry / Re-download) and resolve when it settles on a
 * terminal state: "ready" | "unsupported" | "error" | "released" | other. Never hangs on mid-wait Release.
 */
export function driveLoaderElement(root, { ObserverImpl = globalThis.MutationObserver } = {}) {
  if (!root) return Promise.resolve("missing");
  const initial = root.dataset?.state || "";
  if (initial === "ready" || initial === "unsupported") return Promise.resolve(initial);
  return new Promise((resolve) => {
    let settled = false;
    let clicked = false;
    let sawActive = initial === "downloading" || initial === "initialising";
    let obs = null;
    const finish = (v) => {
      if (settled) return;
      settled = true;
      try {
        obs?.disconnect?.();
      } catch { /* ignore */ }
      resolve(v);
    };
    const clickPrimary = () => {
      const btn = root.querySelector(".loader-actions button:not(.secondary):not([disabled])") ||
        root.querySelector(".loader-actions button:not([disabled])");
      if (!btn) return false;
      clicked = true;
      btn.click();
      return true;
    };
    const handle = () => {
      if (settled) return;
      const cur = root.dataset?.state || "";
      if (cur === "ready" || cur === "unsupported") return finish(cur);
      if (cur === "downloading" || cur === "initialising" || cur === "checking") {
        if (cur !== "checking") sawActive = true;
        return undefined;
      }
      if (
        cur === "error" || cur === "released" || cur === "check-timeout" ||
        cur === "download-required" || cur === "partial" || cur === "update"
      ) {
        if (sawActive || clicked) return finish(cur);
        if (!clickPrimary()) return finish(cur);
        if ((root.dataset?.state || "") !== cur) handle();
        return undefined;
      }
      return finish(cur || "unknown");
    };
    if (typeof ObserverImpl === "function") {
      obs = new ObserverImpl(() => handle());
      obs.observe(root, { attributes: true, attributeFilter: ["data-state"] });
    }
    handle();
  });
}

// ── Browser helpers ─────────────────────────────────────────────────────────────────────────────

export function yieldToMain() {
  if (typeof globalThis.scheduler?.yield === "function") return globalThis.scheduler.yield();
  return new Promise((r) => setTimeout(r, 0));
}

/** zlib (RFC 1950) deflate via the native CompressionStream — exactly what PNG IDAT needs. */
export async function deflateZlib(bytes) {
  const stream = new Blob([bytes]).stream().pipeThrough(new CompressionStream("deflate"));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

function makeCanvas(w, h) {
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  return c;
}

function readRgba(canvas) {
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  return new Uint8ClampedArray(ctx.getImageData(0, 0, canvas.width, canvas.height).data);
}

function rgbaToCanvas(rgba, w, h) {
  const c = makeCanvas(w, h);
  c.getContext("2d").putImageData(new ImageData(new Uint8ClampedArray(rgba), w, h), 0, 0);
  return c;
}

function canvasToBlob(canvas, type = "image/png", quality) {
  return new Promise((resolve, reject) => {
    canvas.toBlob(
      (b) => (b ? resolve(b) : reject(new Error("Canvas encoding failed."))),
      type,
      quality,
    );
  });
}

/** Decode an image File/Blob (EXIF-oriented) into an opaque, white-flattened canvas bounded to maxSide. */
export async function decodeImageFile(file, maxSide = WORK_MAX_SIDE) {
  if (!file) throw new Error("No image file was provided.");
  if (file.type && !file.type.startsWith("image/")) {
    throw new Error(
      `Unsupported file type (${file.type}). Choose a PNG, JPEG, WebP or AVIF image.`,
    );
  }
  let source = null;
  let url = null;
  try {
    if (typeof createImageBitmap === "function") {
      try {
        source = await createImageBitmap(file, { imageOrientation: "from-image" });
      } catch {
        source = null;
      }
    }
    if (!source) {
      url = URL.createObjectURL(file);
      source = await decodeImageUrl(url);
    }
    const natW = source.naturalWidth || source.width;
    const natH = source.naturalHeight || source.height;
    validateImageDimensions(natW, natH);
    return drawBounded(source, natW, natH, maxSide);
  } finally {
    if (source && typeof source.close === "function") source.close();
    if (url) URL.revokeObjectURL(url);
  }
}

export function decodeImageUrl(url) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.decoding = "async";
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error("The image could not be decoded."));
    img.src = url;
  });
}

function drawBounded(source, natW, natH, maxSide) {
  const dims = computeBoundedSize(natW, natH, maxSide);
  const c = makeCanvas(dims.width, dims.height);
  const ctx = c.getContext("2d", { willReadFrequently: true });
  ctx.fillStyle = "rgb(255 255 255)";
  ctx.fillRect(0, 0, dims.width, dims.height);
  ctx.drawImage(source, 0, 0, dims.width, dims.height);
  return { canvas: c, naturalWidth: natW, naturalHeight: natH };
}

function cssColorToRgb(value, fallback = [242, 239, 232]) {
  const m = /rgba?\(\s*([\d.]+)[\s,]+([\d.]+)[\s,]+([\d.]+)/i.exec(String(value || ""));
  return m ? [Number(m[1]), Number(m[2]), Number(m[3])] : fallback;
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

// ── Main studio controller ──────────────────────────────────────────────────────────────────────

export function initPhoto3dStudio({ createModelLoader, initStudioBar = null }) {
  const $ = (id) => document.getElementById(id);

  if (
    typeof location !== "undefined" &&
    new URLSearchParams(location.search).get("standalone") === "1"
  ) {
    document.documentElement.dataset.hostMode = "standalone";
  }

  const shell = initStudioBar ? initStudioBar() : { isStandalone: false };
  if (shell?.isStandalone) {
    const back = $("studioBack");
    if (back) back.href = "https://webai.show/showcases/";
  }

  const stageFrame = $("stageFrame");
  const canvas = $("stageCanvas");
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  const stageHint = $("stageHint");
  const stageHud = $("stageHud");
  const studioStatus = $("studioStatus");
  const studioProgress = $("studioProgress");
  const packStatus = $("packStatus");
  const startBtn = $("startStudioBtn");
  const cutoutPackBtn = $("cutoutPackBtn");
  const presetStrip = $("presetStrip");
  const sourceCaption = $("sourceCaption");
  const fileInput = $("fileInput");
  const fileLabel = $("fileLabel");
  const modeBar = $("modeBar");
  const exportStatus = $("exportStatus");
  const cutoutStatus = $("cutoutStatus");
  const candidateBar = $("candidateBar");

  const reducedMotion = typeof matchMedia === "function" &&
    matchMedia("(prefers-reduced-motion: reduce)").matches;

  const initialHash = parseHashState(location.hash);
  const hashHadWobble = /(?:^|[#&])wobble=/.test(location.hash);
  const state = {
    view: {
      ...initialHash,
      wobble: hashHadWobble ? initialHash.wobble : initialHash.wobble && !reducedMotion,
    },
    source: null,
    sourceVersion: 0,
    depth: null,
    depthVersion: 0,
    mask: null,
    maskVersion: 0,
    prompts: [],
    pickLabel: 1,
    ready: { da3: false, edgetam: false },
    stage: { da3: "checking", edgetam: "checking" },
    stageInfo: { da3: null, edgetam: null },
    busy: { depth: false, mask: false, export: false },
    depthSeq: 0,
    maskSeq: 0,
    sourceSeq: 0,
    embeddedKey: null,
    wantCutoutAfterLoad: false,
    cloudCache: { key: "", cloud: null },
    depthViewCache: { key: "", rgba: null },
    dofCache: { key: "", rgba: null },
    frame: null,
    zbuf: null,
    fgAlpha: null,
    frameMsEma: 0,
    dragging: false,
    lastStatusTone: "neutral",
    disposeReason: { da3: "", edgetam: "" },
  };
  const blobUrls = new Set();

  const da3 = new StageWorkerClient({
    label: "Depth Anything V3 Small",
    workerUrl: WORKER_URLS.da3,
    resultTypes: ["result"],
  });
  const edgetam = new StageWorkerClient({
    label: "Meta EdgeTAM",
    workerUrl: WORKER_URLS.edgetam,
    resultTypes: ["result", "embedded"],
  });

  // ── Status helpers (errors are sticky per stage; never overwritten by .ok) ───────────────────
  function setStatus(text, tone = "neutral") {
    studioStatus.textContent = text;
    studioStatus.classList.toggle("ok", tone === "ok");
    studioStatus.classList.toggle("err", tone === "err");
    state.lastStatusTone = tone;
  }
  function setInlineProgress(ratio, indeterminate = false) {
    if (!studioProgress) return;
    if (ratio == null) {
      studioProgress.hidden = true;
      studioProgress.value = 0;
      return;
    }
    studioProgress.hidden = false;
    if (indeterminate) {
      studioProgress.removeAttribute("value");
    } else {
      studioProgress.value = Math.max(0, Math.min(100, Math.round(ratio * 100)));
    }
  }
  function setExportStatus(text, tone = "neutral") {
    exportStatus.textContent = text;
    exportStatus.classList.toggle("ok", tone === "ok");
    exportStatus.classList.toggle("err", tone === "err");
  }
  function setCutoutStatus(text, tone = "neutral") {
    cutoutStatus.textContent = text;
    cutoutStatus.classList.toggle("ok", tone === "ok");
    cutoutStatus.classList.toggle("err", tone === "err");
  }

  const STAGE_LABEL = { da3: "Depth Anything V3", edgetam: "EdgeTAM cutout" };
  function describeStage(id) {
    const s = state.stage[id];
    const info = state.stageInfo[id];
    switch (s) {
      case "ready":
        return `${STAGE_LABEL[id]}: ready on ${(info?.device || "wasm").toUpperCase()}`;
      case "downloading":
        return `${STAGE_LABEL[id]}: downloading…`;
      case "initialising":
        return `${STAGE_LABEL[id]}: initialising…`;
      case "checking":
        return `${STAGE_LABEL[id]}: checking local cache…`;
      case "error":
        return `${STAGE_LABEL[id]}: failed — use Retry in Engine & Local Models`;
      case "released":
        return `${STAGE_LABEL[id]}: released (files stay cached)`;
      case "unsupported":
        return `${STAGE_LABEL[id]}: unsupported on this device`;
      default:
        return `${STAGE_LABEL[id]}: not downloaded`;
    }
  }
  function syncPackUi() {
    const s1 = state.stage.da3;
    const s2 = state.stage.edgetam;
    const active1 = s1 === "downloading" || s1 === "initialising";
    const active2 = s2 === "downloading" || s2 === "initialising";
    startBtn.disabled = active1 || state.busy.depth;
    startBtn.textContent = s1 === "ready"
      ? (state.busy.depth ? "Estimating 3D depth…" : "Re-estimate 3D depth")
      : active1
      ? `Downloading (~${Math.round(DA3_SIZE_MB)} MB)…`
      : s1 === "error"
      ? `Retry 3D Studio (~${Math.round(DA3_SIZE_MB)} MB)`
      : `Start 3D Studio (~${Math.round(DA3_SIZE_MB)} MB)`;
    cutoutPackBtn.disabled = active2 || state.busy.mask;
    cutoutPackBtn.textContent = s2 === "ready"
      ? (state.busy.mask ? "Cutting out subject…" : "Auto-pick Subject Cutout")
      : active2
      ? `Downloading EdgeTAM (+~${Math.round(EDGETAM_WASM_MB)} MB)…`
      : s2 === "error"
      ? "Retry EdgeTAM Cutout Pack"
      : `Add EdgeTAM Cutout Pack (+~${Math.round(EDGETAM_WASM_MB)} MB)`;
    packStatus.textContent = `${describeStage("da3")} · ${describeStage("edgetam")}`;
    const anyErr = s1 === "error" || s2 === "error";
    packStatus.classList.toggle("err", anyErr);
    packStatus.classList.toggle("ok", !anyErr && s1 === "ready");
    syncActionButtons();
  }

  function observeLoader(id, mountEl) {
    const root = mountEl?.querySelector(".model-loader");
    if (!root) return;
    const update = () => {
      state.stage[id] = root.dataset.state || "checking";
      syncPackUi();
    };
    new MutationObserver(update).observe(root, {
      attributes: true,
      attributeFilter: ["data-state"],
    });
    update();
  }

  // ── Source preparation ───────────────────────────────────────────────────────────────────────
  function renderMaxSide() {
    return (globalThis.innerWidth || 1024) < 600 ? 480 : 640;
  }

  function prepareSource(workCanvas, meta) {
    const workW = workCanvas.width;
    const workH = workCanvas.height;
    const workRgba = readRgba(workCanvas);
    const rs = computeBoundedSize(workW, workH, renderMaxSide());
    const rc = makeCanvas(rs.width, rs.height);
    const rctx = rc.getContext("2d", { willReadFrequently: true });
    rctx.imageSmoothingQuality = "high";
    rctx.drawImage(workCanvas, 0, 0, rs.width, rs.height);
    const grid = computeDa3Grid(workW, workH, state.view.res);
    const gc = makeCanvas(grid.width, grid.height);
    const gctx = gc.getContext("2d", { willReadFrequently: true });
    gctx.imageSmoothingQuality = "high";
    gctx.drawImage(workCanvas, 0, 0, grid.width, grid.height);

    state.sourceVersion += 1;
    state.source = {
      ...meta,
      workCanvas,
      workW,
      workH,
      workRgba,
      renderW: rs.width,
      renderH: rs.height,
      renderRgba: readRgba(rc),
      gridW: grid.width,
      gridH: grid.height,
      gridRgba: readRgba(gc),
      version: state.sourceVersion,
    };
    state.depth = null;
    state.mask = null;
    state.prompts = [];
    state.maskSeq += 1;
    state.busy.mask = false;
    state.maskVersion += 1;
    state.embeddedKey = null;
    state.cloudCache = { key: "", cloud: null };
    state.depthViewCache = { key: "", rgba: null };
    state.dofCache = { key: "", rgba: null };
    canvas.width = rs.width;
    canvas.height = rs.height;
    canvas.setAttribute("aria-label", stageAriaLabel());
    state.frame = ctx.createImageData(rs.width, rs.height);
    state.zbuf = new Float32Array(rs.width * rs.height);
    state.fgAlpha = new Uint8Array(rs.width * rs.height);
    sourceCaption.textContent =
      `${meta.label} · ${meta.naturalWidth}×${meta.naturalHeight} → working ${workW}×${workH} · DA3 grid ${grid.width}×${grid.height} · ${meta.attribution}`;
    if (state.stage.edgetam !== "error") {
      setCutoutStatus(
        state.ready.edgetam
          ? "Tap any object on the stage (or press Auto-pick subject) to cut it out."
          : "Add the EdgeTAM pack, then tap any object on the stage to float it out in 3D.",
      );
    }
    syncPresetButtons();
    renderCandidates();
    updateDiagnostics();
    syncActionButtons();
    syncHash();
    scheduleRender();
    if (state.ready.da3) {
      void runDepth();
    } else {
      setStatus(
        `${meta.label} loaded locally. Press “Start 3D Studio (~105 MB)” to estimate depth on-device.`,
      );
    }
  }

  function rebuildDepthGrid() {
    const src = state.source;
    if (!src) return;
    const grid = computeDa3Grid(src.workW, src.workH, state.view.res);
    const gc = makeCanvas(grid.width, grid.height);
    const gctx = gc.getContext("2d", { willReadFrequently: true });
    gctx.imageSmoothingQuality = "high";
    gctx.drawImage(src.workCanvas, 0, 0, grid.width, grid.height);
    src.gridW = grid.width;
    src.gridH = grid.height;
    src.gridRgba = readRgba(gc);
    if (state.mask?.plane && state.mask.sourceVersion === src.version) {
      state.mask.gridMask = resampleMaskNearest(
        state.mask.plane,
        state.mask.w,
        state.mask.h,
        grid.width,
        grid.height,
      );
    }
    state.depth = null;
    state.depthVersion += 1;
    state.cloudCache = { key: "", cloud: null };
    state.depthViewCache = { key: "", rgba: null };
    state.dofCache = { key: "", rgba: null };
    sourceCaption.textContent =
      `${src.label} · ${src.naturalWidth}×${src.naturalHeight} → working ${src.workW}×${src.workH} · DA3 grid ${grid.width}×${grid.height} · ${src.attribution}`;
    updateDiagnostics();
    syncActionButtons();
    scheduleRender();
    if (state.ready.da3) void runDepth();
  }

  async function selectPreset(id) {
    const preset = getPresetById(id) || PRESETS[0];
    const seq = ++state.sourceSeq;
    try {
      const img = await decodeImageUrl(new URL(`../../${preset.path}`, import.meta.url).href);
      if (seq !== state.sourceSeq) return;
      const drawn = drawBounded(img, img.naturalWidth, img.naturalHeight, WORK_MAX_SIDE);
      state.view.preset = preset.id;
      prepareSource(drawn.canvas, {
        id: preset.id,
        label: preset.label,
        attribution: preset.attribution,
        isCustom: false,
        subject: preset.subject,
        naturalWidth: drawn.naturalWidth,
        naturalHeight: drawn.naturalHeight,
      });
    } catch (err) {
      if (seq !== state.sourceSeq) return;
      setStatus(`Could not load the sample photo: ${String(err?.message || err)}`, "err");
    }
  }

  async function handleIncomingFile(file, tag = "Your photo") {
    if (!file) return;
    const seq = ++state.sourceSeq;
    try {
      const drawn = await decodeImageFile(file, WORK_MAX_SIDE);
      if (seq !== state.sourceSeq) return;
      state.view.preset = null;
      prepareSource(drawn.canvas, {
        id: "custom",
        label: file.name ? file.name.replace(/\.[a-z0-9]+$/i, "").slice(0, 48) || tag : tag,
        attribution: `${tag} — processed 100% locally, never uploaded`,
        isCustom: true,
        subject: { x: 0.5, y: 0.5 },
        naturalWidth: drawn.naturalWidth,
        naturalHeight: drawn.naturalHeight,
      });
    } catch (err) {
      if (seq !== state.sourceSeq) return;
      setStatus(`Could not open that image: ${String(err?.message || err)}`, "err");
    }
  }

  // ── Stage 1: Depth Anything V3 ───────────────────────────────────────────────────────────────
  async function runDepth() {
    const src = state.source;
    if (!src || !state.ready.da3) return;
    const mySeq = ++state.depthSeq;
    const disposeAt = da3.disposeSeq;
    state.busy.depth = true;
    syncActionButtons();
    setStatus(
      `Estimating depth, confidence and camera intrinsics for ${src.label} with Depth Anything V3 Small (${src.gridW}×${src.gridH}) in a Web Worker…`,
    );
    try {
      const view = new Uint8ClampedArray(src.gridRgba);
      const res = await da3.request(
        "infer",
        { views: [{ rgba: view }], width: src.gridW, height: src.gridH, palette: "turbo" },
        [view.buffer],
      );
      if (mySeq !== state.depthSeq || src !== state.source || disposeAt !== da3.disposeSeq) return;
      const v = res.views?.[0];
      if (!v?.depth?.length) throw new Error("Depth Anything V3 returned no depth map.");
      await yieldToMain();
      if (mySeq !== state.depthSeq || src !== state.source) return;
      const [p02, p50, p98] = computePercentiles(v.depth, [0.02, 0.5, 0.98]);
      const nearGrid = depthToNearness(v.depth, { lo: p02, hi: p98 });
      const confNormGrid = normalizeField(v.confidence);
      const nearRender = resampleFieldBilinear(
        nearGrid,
        src.gridW,
        src.gridH,
        src.renderW,
        src.renderH,
      );
      const confRender = resampleFieldBilinear(
        confNormGrid,
        src.gridW,
        src.gridH,
        src.renderW,
        src.renderH,
      );
      await yieldToMain();
      if (mySeq !== state.depthSeq || src !== state.source) return;
      const depthRender = resampleFieldBilinear(
        v.depth,
        src.gridW,
        src.gridH,
        src.renderW,
        src.renderH,
      );
      const softRender = boxBlurRgba(
        src.renderRgba,
        src.renderW,
        src.renderH,
        Math.max(4, Math.round(src.renderW / 80)),
      );
      const backdrop = dimRgba(
        boxBlurRgba(
          src.renderRgba,
          src.renderW,
          src.renderH,
          Math.max(3, Math.round(src.renderW / 110)),
        ),
        0.72,
      );
      const [c02, c98] = computePercentiles(v.confidence, [0.02, 0.98]);
      state.depth = {
        sourceVersion: src.version,
        w: src.gridW,
        h: src.gridH,
        depth: v.depth,
        confidence: v.confidence,
        intrinsics: v.intrinsics,
        intr: readIntrinsics(v.intrinsics, src.gridW, src.gridH),
        nearGrid,
        nearRender,
        confRender,
        depthRender,
        softRender,
        backdrop,
        stats: { p02, p50, p98, c02, c98, nan: res.nanCount || 0 },
        timing: { prep: res.prepMs, infer: res.inferMs, post: res.postMs, total: res.ms },
        outputShapes: res.outputShapes,
        device: res.device,
      };
      state.depthVersion += 1;
      state.cloudCache = { key: "", cloud: null };
      state.depthViewCache = { key: "", rgba: null };
      state.dofCache = { key: "", rgba: null };
      updateDiagnostics();
      scheduleRender();
      setStatus(
        `Depth ready in ${Math.round(res.ms)} ms (${Math.round(res.inferMs)} ms inference, ${
          String(res.device || "wasm").toUpperCase()
        }). Drag to orbit, scroll or pinch to zoom, tap the subject to cut it out.`,
        "ok",
      );
      if (state.wantCutoutAfterLoad && state.ready.edgetam) {
        state.wantCutoutAfterLoad = false;
        void autoPickSubject();
      }
    } catch (err) {
      if (mySeq !== state.depthSeq) return;
      if (isDisposedError(err) || disposeAt !== da3.disposeSeq) {
        setStatus(
          "Depth Anything V3 was released mid-run. Load it again to continue — the photo stays here.",
        );
        return;
      }
      setStatus(`Depth estimation failed: ${String(err?.message || err)}`, "err");
    } finally {
      if (mySeq === state.depthSeq) {
        state.busy.depth = false;
        syncActionButtons();
      }
    }
  }

  // ── Stage 2: EdgeTAM cutout ──────────────────────────────────────────────────────────────────
  async function runSegmentation() {
    const src = state.source;
    if (!src) return;
    if (!state.ready.edgetam) {
      state.wantCutoutAfterLoad = true;
      setCutoutStatus(
        "Add the EdgeTAM Cutout Pack (top of the page) to isolate the subject you tapped.",
      );
      cutoutPackBtn.focus({ preventScroll: true });
      return;
    }
    if (!state.prompts.length) return;
    const mySeq = ++state.maskSeq;
    const disposeAt = edgetam.disposeSeq;
    state.busy.mask = true;
    syncActionButtons();
    setCutoutStatus(
      `Segmenting with Meta EdgeTAM (${state.prompts.length} point${
        state.prompts.length > 1 ? "s" : ""
      })…`,
    );
    try {
      const key = `p3d-${src.version}`;
      let embedMs = 0;
      if (state.embeddedKey !== key) {
        const rgb = rgbaToRgb(src.workRgba, src.workW, src.workH);
        const emb = await edgetam.request("embed", {
          imageKey: key,
          rgb,
          width: src.workW,
          height: src.workH,
        }, [rgb.buffer]);
        if (mySeq !== state.maskSeq || src !== state.source || disposeAt !== edgetam.disposeSeq) {
          return;
        }
        state.embeddedKey = emb.imageKey || key;
        embedMs = emb.ms || 0;
      }
      const res = await edgetam.request("segment", {
        points: state.prompts.map((p) => ({ x: p.x, y: p.y, label: p.label })),
        box: null,
        includeOverlays: false,
      });
      if (mySeq !== state.maskSeq || src !== state.source || disposeAt !== edgetam.disposeSeq) {
        return;
      }
      const planes = res.masks || [];
      if (!planes.length) throw new Error("EdgeTAM returned no mask candidates.");
      state.mask = {
        sourceVersion: src.version,
        w: res.width,
        h: res.height,
        planes,
        scores: res.scores || [],
        areas: res.areas || [],
        selected: res.bestIndex || 0,
        embedMs,
        decodeMs: res.ms || 0,
        device: res.device,
        dtypeLabel: res.dtypeLabel,
      };
      applyMaskSelection();
      if (state.view.mode !== "cutout") setMode("cutout");
    } catch (err) {
      if (mySeq !== state.maskSeq) return;
      if (isDisposedError(err) || disposeAt !== edgetam.disposeSeq) {
        state.embeddedKey = null;
        setCutoutStatus("EdgeTAM was released mid-run. Load it again to keep cutting out objects.");
        return;
      }
      setCutoutStatus(`EdgeTAM segmentation failed: ${String(err?.message || err)}`, "err");
    } finally {
      if (mySeq === state.maskSeq) {
        state.busy.mask = false;
        syncActionButtons();
      }
    }
  }

  function applyMaskSelection() {
    const m = state.mask;
    const src = state.source;
    if (!m || !src) return;
    const plane = m.planes[m.selected] || m.planes[0];
    m.plane = plane;
    m.renderMask = resampleMaskNearest(plane, m.w, m.h, src.renderW, src.renderH);
    m.gridMask = resampleMaskNearest(plane, m.w, m.h, src.gridW, src.gridH);
    m.bounds = computeMaskBounds(plane, m.w, m.h);
    state.maskVersion += 1;
    state.cloudCache = { key: "", cloud: null };
    renderCandidates();
    updateDiagnostics();
    syncActionButtons();
    scheduleRender();
    const score = Number(m.scores[m.selected]);
    if (m.bounds.empty) {
      setCutoutStatus("EdgeTAM found nothing at that point — tap directly on the subject.", "err");
    } else {
      setCutoutStatus(
        `Cutout ready: ${(m.bounds.coverage * 100).toFixed(1)}% of the frame · IoU ${
          Number.isFinite(score) ? score.toFixed(3) : "—"
        } · decode ${Math.round(m.decodeMs)} ms${
          m.embedMs ? ` (+${Math.round(m.embedMs)} ms embed)` : ""
        } on ${String(m.device || "wasm").toUpperCase()}.`,
        "ok",
      );
    }
  }

  const CANDIDATE_LABELS = ["Sub-part", "Object", "Whole"];
  function renderCandidates() {
    candidateBar.replaceChildren();
    const m = state.mask;
    if (!m) return;
    m.planes.forEach((_, i) => {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "secondary chip-btn";
      const s = Number(m.scores[i]);
      b.textContent = `${CANDIDATE_LABELS[i] || `Mask ${i + 1}`} · ${
        Number.isFinite(s) ? s.toFixed(2) : "—"
      }`;
      b.setAttribute("aria-pressed", i === m.selected ? "true" : "false");
      b.addEventListener("click", () => {
        if (!state.mask || state.busy.export) return;
        state.mask.selected = i;
        applyMaskSelection();
      });
      candidateBar.append(b);
    });
  }

  function addPrompt(nx, ny) {
    if (!state.source) return;
    state.prompts.push({
      x: clamp(nx, 0, 1, 0.5),
      y: clamp(ny, 0, 1, 0.5),
      label: state.pickLabel,
    });
    void runSegmentation();
  }

  async function autoPickSubject() {
    const src = state.source;
    if (!src) return;
    const s = src.subject || { x: 0.5, y: 0.5 };
    state.prompts = [{ x: s.x, y: s.y, label: 1 }];
    await runSegmentation();
  }

  // ── Rendering ────────────────────────────────────────────────────────────────────────────────
  let rafId = 0;
  let lastFrameAt = 0;
  const t0 = performance.now();

  function wobbleActive() {
    return Boolean(
      state.view.wobble && state.depth && state.view.mode !== "depth" && !state.dragging &&
        document.visibilityState !== "hidden",
    );
  }

  function scheduleRender() {
    if (rafId) return;
    rafId = requestAnimationFrame(frame);
  }

  function frame(now) {
    rafId = 0;
    if (wobbleActive() && now - lastFrameAt < 30) {
      scheduleRender();
      return;
    }
    lastFrameAt = now;
    const tStart = performance.now();
    renderNow(now);
    const dt = performance.now() - tStart;
    state.frameMsEma = state.frameMsEma ? state.frameMsEma * 0.9 + dt * 0.1 : dt;
    if (wobbleActive()) scheduleRender();
  }

  function currentOrbit(now = performance.now()) {
    let yaw = state.view.yaw;
    let pitch = state.view.pitch;
    if (wobbleActive()) {
      const w = cinemaWobble((now - t0) / 1000);
      yaw += w.yaw;
      pitch += w.pitch;
    }
    return { yaw, pitch };
  }

  function cloudKey() {
    return cloudCacheKey({
      depthVersion: state.depthVersion,
      maskVersion: state.maskVersion,
      density: state.view.density,
      conf: state.view.conf,
      relief: state.view.relief,
      pop: state.view.pop,
      mode: state.view.mode,
    });
  }

  function getCloud() {
    const d = state.depth;
    const src = state.source;
    if (!d || !src) return null;
    const key = cloudKey();
    if (state.cloudCache.key === key && state.cloudCache.cloud) return state.cloudCache.cloud;
    const m = state.mask && state.mask.sourceVersion === src.version ? state.mask : null;
    const cloud = buildPointCloud({
      depth: d.depth,
      confidence: d.confidence,
      rgba: src.gridRgba,
      width: d.w,
      height: d.h,
      intrinsics: d.intrinsics,
      step: state.view.density,
      confCut: state.view.conf / 100,
      relief: state.view.relief,
      mask: m?.gridMask || null,
      maskWidth: m ? d.w : 0,
      maskHeight: m ? d.h : 0,
      pop: m ? state.view.pop : 0,
      isolate: Boolean(m && state.view.mode === "cutout"),
    });
    state.cloudCache = { key, cloud };
    return cloud;
  }

  function renderNow(now) {
    const src = state.source;
    if (!src || !state.frame) return;
    const out = state.frame;
    const mode = state.view.mode;
    const d = state.depth && state.depth.sourceVersion === src.version ? state.depth : null;
    const W = src.renderW;
    const H = src.renderH;
    if (!d) {
      out.data.set(src.renderRgba);
      ctx.putImageData(out, 0, 0);
      stageHint.hidden = !state.busy.depth;
      if (state.busy.depth) {
        stageHint.textContent = "Estimating depth, confidence & camera intrinsics on-device…";
      }
      stageHud.textContent = state.busy.depth ? "Estimating depth…" : "2D plate · awaiting depth";
      return;
    }
    const { yaw, pitch } = currentOrbit(now);
    const zoom = state.view.zoom;
    const m = state.mask && state.mask.sourceVersion === src.version && state.mask.renderMask &&
        !state.mask.bounds?.empty
      ? state.mask
      : null;
    if (mode === "parallax" || (mode === "cutout" && !m)) {
      let parallaxSrc = src.renderRgba;
      if (state.view.dof > 0.005 && d.softRender) {
        const dofKey = `${state.depthVersion}|${state.view.focus.toFixed(2)}|${
          state.view.dof.toFixed(2)
        }`;
        if (state.dofCache.key !== dofKey || !state.dofCache.rgba) {
          state.dofCache = {
            key: dofKey,
            rgba: applyFocusPlaneDof({
              sharp: src.renderRgba,
              blurred: d.softRender,
              nearness: d.nearRender,
              width: W,
              height: H,
              focus: state.view.focus,
              strength: state.view.dof,
            }),
          };
        }
        parallaxSrc = state.dofCache.rgba;
      }
      const { shiftX, shiftY } = parallaxShiftFromOrbit(yaw, pitch, W, H, state.view.relief);
      parallaxWarp({
        src: parallaxSrc,
        nearness: d.nearRender,
        width: W,
        height: H,
        out: out.data,
        shiftX,
        shiftY,
        focus: state.view.focus,
        zoom,
      });
    } else if (mode === "cutout") {
      const { shiftX, shiftY } = parallaxShiftFromOrbit(yaw, pitch, W, H, state.view.relief);
      renderCutoutScene({
        src: src.renderRgba,
        backdrop: d.backdrop,
        nearness: d.nearRender,
        mask: m.renderMask,
        width: W,
        height: H,
        out: out.data,
        shiftX,
        shiftY,
        focus: state.view.focus,
        zoom,
        pop: state.view.pop,
        fgAlpha: state.fgAlpha,
      });
    } else if (mode === "cloud") {
      const bg = cssColorToRgb(getComputedStyle(canvas).backgroundColor);
      renderPointCloud({
        cloud: getCloud(),
        out,
        yaw,
        pitch,
        zoom,
        pointSize: state.view.size,
        background: bg,
        zbuf: state.zbuf,
      });
    } else if (mode === "depth") {
      const key = `${state.depthVersion}|${state.view.palette}|${state.view.overlay}`;
      if (state.depthViewCache.key !== key) {
        state.depthViewCache = {
          key,
          rgba: colorizeDepthView({
            nearness: d.nearRender,
            confidence: d.confRender,
            width: W,
            height: H,
            palette: state.view.palette,
            overlay: state.view.overlay / 100,
          }),
        };
      }
      out.data.set(state.depthViewCache.rgba);
    }
    ctx.putImageData(out, 0, 0);
    stageHint.hidden = !(mode === "cutout" && !m);
    if (mode === "cutout" && !m) {
      stageHint.textContent = state.ready.edgetam
        ? "Tap the subject (or press Enter) to cut it out with EdgeTAM."
        : "Add the EdgeTAM Cutout Pack above, then tap the subject.";
    }
    const dofTag = mode === "parallax" && state.view.dof > 0.005
      ? ` · DoF ${Math.round(state.view.dof * 100)}%`
      : "";
    stageHud.textContent = `${VIEW_MODES.find((x) => x.id === mode)?.label || mode} · yaw ${
      Math.round(yaw)
    }° · pitch ${Math.round(pitch)}° · ${zoom.toFixed(2)}×${dofTag}`;
  }

  // ── Mode + controls ──────────────────────────────────────────────────────────────────────────
  const modeButtons = new Map();
  for (const m of VIEW_MODES) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "secondary mode-btn";
    b.dataset.mode = m.id;
    b.title = m.hint;
    b.textContent = m.label;
    b.addEventListener("click", () => setMode(m.id));
    modeButtons.set(m.id, b);
    modeBar.append(b);
  }

  function setMode(mode) {
    state.view.mode = mode;
    for (const [id, b] of modeButtons) {
      b.setAttribute("aria-pressed", id === mode ? "true" : "false");
    }
    for (const panel of document.querySelectorAll("[data-mode-panel]")) {
      const modes = panel.dataset.modePanel.split(" ");
      panel.hidden = !modes.includes(mode);
    }
    canvas.setAttribute("aria-label", stageAriaLabel());
    if (
      mode === "cutout" && !state.mask && state.depth && state.ready.edgetam && !state.busy.mask
    ) {
      setCutoutStatus("Tap the subject on the stage (or press Enter) to cut it out.");
    }
    syncHash();
    scheduleRender();
  }

  function stageAriaLabel() {
    const label = state.source?.label || "photo";
    const mode = VIEW_MODES.find((x) => x.id === state.view.mode)?.label || "";
    return `Interactive 3D stage showing ${label} in ${mode} mode. Drag or use Arrow keys to orbit, plus and minus to zoom, 0 to reset, 1 to 4 to switch modes, W to toggle wobble, Enter to cut out the subject.`;
  }

  const rangeBindings = [
    ["reliefRange", "relief", (v) => `${v.toFixed(2)}×`, 0.01],
    ["focusRange", "focus", (v) => `${Math.round(v * 100)}%`, 0.01],
    ["dofRange", "dof", (v) => (v <= 0.005 ? "Sharp" : `${Math.round(v * 100)}%`), 0.01],
    ["zoomRange", "zoom", (v) => `${v.toFixed(2)}×`, 0.01],
    ["densityRange", "density", (v) => `1 / ${v}`, 1],
    ["confRange", "conf", (v) => `${v}%`, 1],
    ["sizeRange", "size", (v) => `${v.toFixed(1)} px`, 0.1],
    ["overlayRange", "overlay", (v) => `${v}%`, 1],
    ["popRange", "pop", (v) => `${v.toFixed(2)}`, 0.01],
  ];
  const outputs = new Map();
  for (const [inputId, key, fmt, step] of rangeBindings) {
    const input = $(inputId);
    const out = $(`${inputId}Out`);
    outputs.set(key, { input, out, fmt, step });
    input.addEventListener("input", () => {
      const v = Number(input.value);
      state.view[key] = step >= 1 ? Math.round(v) : v;
      out.textContent = fmt(state.view[key]);
      syncHash();
      scheduleRender();
      if (key === "density" || key === "conf") updateDiagnostics();
    });
  }
  function syncControls() {
    for (const [key, { input, out, fmt }] of outputs) {
      input.value = String(state.view[key]);
      out.textContent = fmt(Number(state.view[key]));
    }
    $("paletteSelect").value = state.view.palette;
    $("resSelect").value = String(state.view.res);
    const wb = $("wobbleBtn");
    wb.setAttribute("aria-pressed", state.view.wobble ? "true" : "false");
    wb.textContent = state.view.wobble ? "Cinema wobble: on" : "Cinema wobble: off";
    for (const [id, b] of modeButtons) {
      b.setAttribute("aria-pressed", id === state.view.mode ? "true" : "false");
    }
  }

  function drawLegend() {
    const lc = $("legendCanvas");
    if (!lc) return;
    const lut = getColormapLut(state.view.palette);
    const img = new ImageData(256, 1);
    for (let i = 0; i < 256; i++) {
      img.data[i * 4] = lut[i * 3];
      img.data[i * 4 + 1] = lut[i * 3 + 1];
      img.data[i * 4 + 2] = lut[i * 3 + 2];
      img.data[i * 4 + 3] = 255;
    }
    lc.getContext("2d").putImageData(img, 0, 0);
  }

  $("paletteSelect").addEventListener("change", (e) => {
    state.view.palette = e.target.value === "viridis" ? "viridis" : "turbo";
    drawLegend();
    syncHash();
    scheduleRender();
  });
  $("resSelect").addEventListener("change", (e) => {
    state.view.res = Number(e.target.value) === DA3_DETAIL_RES ? DA3_DETAIL_RES : DA3_FAST_RES;
    syncHash();
    rebuildDepthGrid();
  });
  $("wobbleBtn").addEventListener("click", () => {
    state.view.wobble = !state.view.wobble;
    syncControls();
    syncHash();
    scheduleRender();
  });
  $("resetViewBtn").addEventListener("click", resetView);
  function resetView() {
    state.view.yaw = 0;
    state.view.pitch = 0;
    state.view.zoom = 1;
    syncControls();
    syncHash();
    scheduleRender();
  }
  for (const btn of document.querySelectorAll("[data-pick-label]")) {
    btn.addEventListener("click", () => {
      state.pickLabel = btn.dataset.pickLabel === "0" ? 0 : 1;
      for (const b of document.querySelectorAll("[data-pick-label]")) {
        b.setAttribute("aria-pressed", b === btn ? "true" : "false");
      }
    });
  }
  $("autoPickBtn").addEventListener("click", () => {
    if (!state.ready.edgetam) {
      state.wantCutoutAfterLoad = true;
      void startCutoutPack();
      return;
    }
    void autoPickSubject();
  });
  $("clearPointsBtn").addEventListener("click", () => {
    state.maskSeq += 1;
    state.prompts = [];
    state.mask = null;
    state.maskVersion += 1;
    state.busy.mask = false;
    state.cloudCache = { key: "", cloud: null };
    renderCandidates();
    syncActionButtons();
    updateDiagnostics();
    setCutoutStatus("Points cleared. Tap the subject to start a new cutout.");
    scheduleRender();
  });

  // ── Hash state (bookmarkable camera rig) ─────────────────────────────────────────────────────
  let hashTimer = 0;
  let lastHash = "";
  function syncHash() {
    clearTimeout(hashTimer);
    hashTimer = setTimeout(() => {
      const next = formatHashState({
        ...state.view,
        preset: state.source && !state.source.isCustom ? state.source.id : null,
      });
      if (next !== location.hash) {
        lastHash = next;
        history.replaceState(null, "", next);
      }
    }, 250);
  }
  window.addEventListener("hashchange", () => {
    if (location.hash === lastHash) return;
    const next = parseHashState(location.hash);
    const presetChanged = next.preset && next.preset !== state.view.preset &&
      /(?:^|[#&])preset=/.test(location.hash);
    const resChanged = next.res !== state.view.res;
    Object.assign(state.view, next);
    syncControls();
    drawLegend();
    setMode(state.view.mode);
    if (presetChanged) void selectPreset(next.preset);
    else if (resChanged) rebuildDepthGrid();
  });
  $("copyLinkBtn").addEventListener("click", async () => {
    const href = location.origin + location.pathname +
      formatHashState({
        ...state.view,
        preset: state.source && !state.source.isCustom ? state.source.id : null,
      });
    try {
      await navigator.clipboard.writeText(href);
      setExportStatus("Bookmark link with the current camera rig copied to the clipboard.", "ok");
    } catch (err) {
      setExportStatus(`Could not copy the link: ${String(err?.message || err)}`, "err");
    }
  });

  // ── Pointer / keyboard orbit + tap-to-cut ────────────────────────────────────────────────────
  const pointers = new Map();
  let press = null;
  let pinch = null;

  canvas.addEventListener("pointerdown", (e) => {
    if (e.button !== 0 && e.pointerType === "mouse") return;
    canvas.setPointerCapture?.(e.pointerId);
    pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    if (pointers.size === 2) {
      const [a, b] = [...pointers.values()];
      pinch = { dist: Math.hypot(a.x - b.x, a.y - b.y), zoom: state.view.zoom };
      press = null;
      return;
    }
    press = {
      x: e.clientX,
      y: e.clientY,
      yaw: state.view.yaw,
      pitch: state.view.pitch,
      moved: false,
    };
  });
  canvas.addEventListener("pointermove", (e) => {
    if (!pointers.has(e.pointerId)) return;
    pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    if (pinch && pointers.size >= 2) {
      const [a, b] = [...pointers.values()];
      const dist = Math.hypot(a.x - b.x, a.y - b.y);
      state.view.zoom = clamp(pinch.zoom * (dist / Math.max(1, pinch.dist)), 0.5, 3, 1);
      syncControls();
      scheduleRender();
      return;
    }
    if (!press) return;
    const dx = e.clientX - press.x;
    const dy = e.clientY - press.y;
    if (!press.moved && Math.hypot(dx, dy) < 5) return;
    press.moved = true;
    state.dragging = true;
    const rect = canvas.getBoundingClientRect();
    const k = 140 / Math.max(240, rect.width);
    state.view.yaw = clamp(press.yaw + dx * k, -75, 75, 0);
    state.view.pitch = clamp(press.pitch - dy * k, -60, 60, 0);
    scheduleRender();
  });
  const endPointer = (e) => {
    if (!pointers.has(e.pointerId)) return;
    pointers.delete(e.pointerId);
    if (pinch) {
      if (pointers.size < 2) {
        pinch = null;
        syncHash();
      }
      return;
    }
    const p = press;
    press = null;
    state.dragging = false;
    if (p && !p.moved && e.type === "pointerup") {
      handleTap(e.clientX, e.clientY);
    } else if (p?.moved) {
      syncControls();
      syncHash();
    }
    scheduleRender();
  };
  canvas.addEventListener("pointerup", endPointer);
  canvas.addEventListener("pointercancel", endPointer);
  canvas.addEventListener(
    "wheel",
    (e) => {
      if (!state.depth) return;
      e.preventDefault();
      state.view.zoom = clamp(state.view.zoom * Math.exp(-e.deltaY * 0.0012), 0.5, 3, 1);
      syncControls();
      syncHash();
      scheduleRender();
    },
    { passive: false },
  );

  function handleTap(clientX, clientY) {
    const src = state.source;
    if (!src || !state.depth) return;
    if (state.view.mode === "cloud") {
      setCutoutStatus(
        "Switch to Parallax, Depth or Cutout mode to tap-select a subject (Point Cloud taps only orbit).",
      );
      return;
    }
    const n = clientToNormalized(
      clientX,
      clientY,
      canvas.getBoundingClientRect(),
      src.renderW,
      src.renderH,
    );
    if (!n.inside) return;
    let sx = n.x;
    let sy = n.y;
    if (state.view.mode !== "depth") {
      const { yaw, pitch } = currentOrbit();
      const { shiftX, shiftY } = parallaxShiftFromOrbit(
        yaw,
        pitch,
        src.renderW,
        src.renderH,
        state.view.relief,
      );
      const q = warpSourceCoord(n.x * src.renderW, n.y * src.renderH, {
        nearness: state.depth.nearRender,
        width: src.renderW,
        height: src.renderH,
        shiftX,
        shiftY,
        focus: state.view.focus,
        zoom: state.view.zoom,
      });
      sx = q.x / src.renderW;
      sy = q.y / src.renderH;
    }
    addPrompt(sx, sy);
  }

  canvas.addEventListener("keydown", (e) => {
    const step = e.shiftKey ? 10 : 3;
    let handled = true;
    switch (e.key) {
      case "ArrowLeft":
        state.view.yaw = clamp(state.view.yaw - step, -75, 75, 0);
        break;
      case "ArrowRight":
        state.view.yaw = clamp(state.view.yaw + step, -75, 75, 0);
        break;
      case "ArrowUp":
        state.view.pitch = clamp(state.view.pitch + step, -60, 60, 0);
        break;
      case "ArrowDown":
        state.view.pitch = clamp(state.view.pitch - step, -60, 60, 0);
        break;
      case "+":
      case "=":
        state.view.zoom = clamp(state.view.zoom * 1.1, 0.5, 3, 1);
        break;
      case "-":
      case "_":
        state.view.zoom = clamp(state.view.zoom / 1.1, 0.5, 3, 1);
        break;
      case "0":
      case "Home":
        resetView();
        return e.preventDefault();
      case "1":
      case "2":
      case "3":
      case "4":
        setMode(VIEW_MODES[Number(e.key) - 1].id);
        return e.preventDefault();
      case "w":
      case "W":
        state.view.wobble = !state.view.wobble;
        break;
      case "Enter":
      case " ":
        if (state.ready.edgetam) void autoPickSubject();
        else {
          state.wantCutoutAfterLoad = true;
          setCutoutStatus("Add the EdgeTAM Cutout Pack to cut out the subject.");
        }
        break;
      default:
        handled = false;
    }
    if (!handled) return;
    e.preventDefault();
    syncControls();
    syncHash();
    scheduleRender();
  });

  // ── Exports (busy-gated + snapshot-stamped) ──────────────────────────────────────────────────
  function syncActionButtons() {
    const hasDepth = Boolean(
      state.depth && state.source && state.depth.sourceVersion === state.source.version,
    );
    const busy = state.busy.depth || state.busy.mask || state.busy.export;
    const hasMask = Boolean(
      state.mask?.plane && !state.mask.bounds?.empty &&
        state.mask.sourceVersion === state.source?.version,
    );
    const plyBtn = $("plyBtn");
    plyBtn.disabled = !hasDepth || busy;
    plyBtn.classList.toggle("secondary", !hasDepth);
    $("depth16Btn").disabled = !hasDepth || busy;
    $("depth8Btn").disabled = !hasDepth || busy;
    $("snapshotBtn").disabled = !hasDepth || busy;
    $("cutoutDownloadBtn").disabled = !hasMask || busy;
    $("cutoutCopyBtn").disabled = !hasMask || busy;
    $("autoPickBtn").disabled = !hasDepth || state.busy.mask;
    const clearBtn = $("clearPointsBtn");
    const hasPointsOrMask = Boolean(state.prompts.length || state.mask);
    clearBtn.disabled = !hasPointsOrMask;
    clearBtn.hidden = !hasPointsOrMask;
    const lockInputs = state.busy.depth;
    fileInput.disabled = lockInputs;
    fileLabel.setAttribute("aria-disabled", lockInputs ? "true" : "false");
    for (const b of presetStrip.querySelectorAll("button")) b.disabled = lockInputs;
    $("cameraOpenBtn").disabled = lockInputs;
  }

  function snapshotState() {
    return {
      sourceVersion: state.sourceVersion,
      depthVersion: state.depthVersion,
      maskVersion: state.maskVersion,
    };
  }

  function downloadBlob(blob, filename) {
    const url = URL.createObjectURL(blob);
    blobUrls.add(url);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.append(a);
    a.click();
    a.remove();
    setTimeout(() => {
      URL.revokeObjectURL(url);
      blobUrls.delete(url);
    }, 30000);
  }

  async function runExport(label, fn) {
    if (state.busy.export || state.busy.depth || state.busy.mask) return;
    const snap = captureExportSnapshot(snapshotState());
    state.busy.export = true;
    syncActionButtons();
    setExportStatus(`Preparing ${label}…`);
    try {
      const result = await fn(snap);
      if (!isSnapshotCurrent(snap, snapshotState())) {
        setExportStatus(
          `${label} cancelled — the photo, depth or cutout changed while exporting. Try again.`,
        );
        return;
      }
      if (result?.blob) downloadBlob(result.blob, result.filename);
      setExportStatus(result?.message || `${label} saved.`, "ok");
    } catch (err) {
      setExportStatus(`${label} failed: ${String(err?.message || err)}`, "err");
    } finally {
      state.busy.export = false;
      syncActionButtons();
    }
  }

  $("plyBtn").addEventListener("click", () =>
    runExport("PLY point cloud", async () => {
      const cloud = getCloud();
      if (!cloud?.count) {
        throw new Error("The point cloud is empty — lower the confidence threshold.");
      }
      await yieldToMain();
      const format = $("plyFormat").value === "ascii" ? "ascii" : "binary";
      const comment =
        `source: ${state.source.label}; grid ${cloud.width}x${cloud.height}; step ${cloud.step}`;
      const bytes = format === "ascii"
        ? new TextEncoder().encode(serializePlyAscii(cloud, { comment }))
        : serializePlyBinary(cloud, { comment });
      const header = parsePlyHeader(bytes);
      if (header.vertexCount !== cloud.count) {
        throw new Error("PLY self-check failed (vertex count mismatch).");
      }
      if (format === "binary" && bytes.length !== header.headerBytes + cloud.count * 15) {
        throw new Error("PLY self-check failed (binary payload length mismatch).");
      }
      return {
        blob: new Blob([bytes], { type: "application/octet-stream" }),
        filename: `${exportStem(state.source.label)}.ply`,
        message: `Saved ${cloud.count.toLocaleString()}-vertex ${
          format === "ascii" ? "ASCII" : "binary little-endian"
        } PLY (${formatBytes(bytes.length)}) — opens in Blender, MeshLab or Three.js PLYLoader.`,
      };
    }));

  async function exportDepthPng(bitDepth) {
    const d = state.depth;
    const src = state.source;
    const up = resampleFieldBilinear(d.nearGrid, d.w, d.h, src.workW, src.workH);
    await yieldToMain();
    const png = await encodePngGray({
      values: quantizeNearness(up, bitDepth),
      width: src.workW,
      height: src.workH,
      bitDepth,
      deflate: deflateZlib,
      text: {
        Software: "webai.show Photo 3D Studio",
        Description:
          `Normalised inverse depth (near = white) from Depth Anything V3 Small ${d.w}x${d.h}, bilinear upsampled; depth p02 ${
            d.stats.p02.toFixed(4)
          } p98 ${d.stats.p98.toFixed(4)}`,
      },
    });
    return {
      blob: new Blob([png], { type: "image/png" }),
      filename: `${exportStem(src.label)}-depth-${bitDepth}bit.png`,
      message: `Saved ${bitDepth}-bit grayscale depth PNG ${src.workW}×${src.workH} (${
        formatBytes(png.length)
      }, near = white).`,
    };
  }
  $("depth16Btn").addEventListener(
    "click",
    () => runExport("16-bit depth PNG", () => exportDepthPng(16)),
  );
  $("depth8Btn").addEventListener(
    "click",
    () => runExport("8-bit depth PNG", () => exportDepthPng(8)),
  );

  $("snapshotBtn").addEventListener("click", () =>
    runExport("3D snapshot PNG", async () => {
      renderNow(performance.now());
      const blob = await canvasToBlob(canvas, "image/png");
      return {
        blob,
        filename: `${exportStem(state.source.label)}-${state.view.mode}.png`,
        message: `Saved the rendered ${
          VIEW_MODES.find((m) => m.id === state.view.mode)?.label
        } frame (${canvas.width}×${canvas.height}, ${formatBytes(blob.size)}).`,
      };
    }));

  function cutoutBlob() {
    const src = state.source;
    const m = state.mask;
    const plane = m.w === src.workW && m.h === src.workH
      ? m.plane
      : resampleMaskNearest(m.plane, m.w, m.h, src.workW, src.workH);
    const cut = buildCutoutRgba(src.workRgba, plane, src.workW, src.workH, { crop: true, pad: 8 });
    return {
      promise: canvasToBlob(rgbaToCanvas(cut.rgba, cut.width, cut.height), "image/png"),
      cut,
    };
  }
  $("cutoutDownloadBtn").addEventListener("click", () =>
    runExport("Cutout PNG", async () => {
      const { promise, cut } = cutoutBlob();
      const blob = await promise;
      return {
        blob,
        filename: `${exportStem(state.source.label)}-cutout.png`,
        message: `Saved transparent cutout PNG ${cut.width}×${cut.height} (${
          formatBytes(blob.size)
        }).`,
      };
    }));
  $("cutoutCopyBtn").addEventListener("click", () =>
    runExport("Cutout copy", async () => {
      if (typeof ClipboardItem === "undefined" || !navigator.clipboard?.write) {
        throw new Error(
          "Image clipboard writes are unsupported here — use Download Cutout PNG instead.",
        );
      }
      const { promise, cut } = cutoutBlob();
      await navigator.clipboard.write([new ClipboardItem({ "image/png": promise })]);
      return {
        message: `Copied transparent cutout PNG ${cut.width}×${cut.height} to the clipboard.`,
      };
    }));

  // ── Diagnostics ──────────────────────────────────────────────────────────────────────────────
  function setText(id, text) {
    const el = $(id);
    if (el) el.textContent = text;
  }
  function updateDiagnostics() {
    const d = state.depth;
    if (d) {
      setText(
        "dTiming",
        `${Math.round(d.timing.total)} ms (prep ${Math.round(d.timing.prep)} · infer ${
          Math.round(d.timing.infer)
        } · post ${Math.round(d.timing.post)})`,
      );
      setText("dGrid", `${d.w}×${d.h} · [${(d.outputShapes?.predicted_depth || []).join(", ")}]`);
      setText(
        "dIntr",
        `fx ${d.intr.fx.toFixed(1)} · fy ${d.intr.fy.toFixed(1)} · cx ${
          d.intr.cx.toFixed(1)
        } · cy ${d.intr.cy.toFixed(1)}${d.intr.fromModel ? "" : " (fallback)"}`,
      );
      setText(
        "dFov",
        `${d.intr.hfovDeg.toFixed(1)}° H × ${d.intr.vfovDeg.toFixed(1)}° V · ≈${
          Math.round(d.intr.focal35mm)
        } mm (35 mm eq.)`,
      );
      setText(
        "dDepth",
        `p02 ${d.stats.p02.toFixed(3)} · median ${d.stats.p50.toFixed(3)} · p98 ${
          d.stats.p98.toFixed(3)
        }`,
      );
      setText("dConf", `p02 ${d.stats.c02.toFixed(3)} · p98 ${d.stats.c98.toFixed(3)}`);
      const cloud = getCloud();
      if (cloud) {
        setText(
          "dCloud",
          `${cloud.count.toLocaleString()} points kept · ${cloud.prunedConf.toLocaleString()} low-confidence + ${cloud.prunedFar.toLocaleString()} far pruned`,
        );
      }
    } else {
      for (const id of ["dTiming", "dGrid", "dIntr", "dFov", "dDepth", "dConf", "dCloud"]) {
        setText(id, "—");
      }
    }
    const m = state.mask;
    if (m) {
      setText(
        "dMask",
        m.bounds?.empty
          ? "empty"
          : `${
            (m.bounds.coverage * 100).toFixed(1)
          }% coverage · ${m.bounds.width}×${m.bounds.height} px box · ${m.dtypeLabel || ""}`,
      );
    } else {
      setText("dMask", "—");
    }
    setText(
      "dStages",
      `DA3 ${state.stageInfo.da3?.device?.toUpperCase() || "—"} · EdgeTAM ${
        state.stageInfo.edgetam
          ? `${String(state.stageInfo.edgetam.device || "").toUpperCase()} ${
            state.stageInfo.edgetam.dtypeLabel || ""
          }`
          : "—"
      }`,
    );
  }
  const frameTimer = setInterval(() => {
    if (state.frameMsEma) {
      setText(
        "dFrame",
        `${
          state.frameMsEma.toFixed(1)
        } ms / frame (software renderer, ${canvas.width}×${canvas.height})`,
      );
    }
  }, 1000);

  // ── Inputs: presets, upload, drop, paste, launchQueue, camera ───────────────────────────────
  for (const p of PRESETS) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "preset-btn";
    b.dataset.preset = p.id;
    b.setAttribute("aria-pressed", "false");
    const img = document.createElement("img");
    img.src = new URL(`../../${p.thumb}`, import.meta.url).href;
    img.alt = p.alt;
    img.loading = "lazy";
    img.decoding = "async";
    img.width = 96;
    img.height = 72;
    const span = document.createElement("span");
    span.textContent = p.label;
    b.append(img, span);
    b.addEventListener("click", () => void selectPreset(p.id));
    presetStrip.append(b);
  }
  function syncPresetButtons() {
    for (const b of presetStrip.querySelectorAll("button[data-preset]")) {
      b.setAttribute(
        "aria-pressed",
        state.source && !state.source.isCustom && state.source.id === b.dataset.preset
          ? "true"
          : "false",
      );
    }
  }

  fileInput.addEventListener("change", () => {
    const f = fileInput.files?.[0];
    if (f) void handleIncomingFile(f, "Uploaded photo");
    fileInput.value = "";
  });
  stageFrame.addEventListener("dragover", (e) => {
    if (!e.dataTransfer?.types?.includes("Files")) return;
    e.preventDefault();
    stageFrame.dataset.dropHover = "true";
  });
  stageFrame.addEventListener("dragleave", () => {
    delete stageFrame.dataset.dropHover;
  });
  stageFrame.addEventListener("drop", (e) => {
    e.preventDefault();
    delete stageFrame.dataset.dropHover;
    if (state.busy.depth) return;
    const f = [...(e.dataTransfer?.files || [])].find((x) => x.type.startsWith("image/"));
    if (f) void handleIncomingFile(f, "Dropped photo");
    else setStatus("That drop did not contain an image file.", "err");
  });
  window.addEventListener("paste", (e) => {
    if (e.defaultPrevented || state.busy.depth) return;
    const item = [...(e.clipboardData?.items || [])].find((i) => i.type.startsWith("image/"));
    if (!item) return;
    const f = item.getAsFile();
    if (f) {
      e.preventDefault();
      void handleIncomingFile(f, "Pasted photo");
    }
  });
  if ("launchQueue" in window && typeof window.launchQueue?.setConsumer === "function") {
    window.launchQueue.setConsumer(async (params) => {
      const handle = params?.files?.[0];
      if (!handle) return;
      try {
        void handleIncomingFile(await handle.getFile(), "Opened photo");
      } catch (err) {
        setStatus(`Could not open the launched file: ${String(err?.message || err)}`, "err");
      }
    });
  }

  const cameraDialog = $("cameraDialog");
  const cameraVideo = $("cameraVideo");
  const cameraAlert = $("cameraAlert");
  const camGuard = createCamGuard();
  let facing = "environment";
  function camUi(active) {
    $("cameraSnapBtn").disabled = !active;
    $("cameraFlipBtn").disabled = !active;
    $("cameraStopBtn").disabled = !active;
  }
  async function startCamera() {
    cameraAlert.hidden = true;
    $("cameraStatus").textContent = "Requesting camera…";
    try {
      const res = await camGuard.start(cameraVideo, {
        video: { facingMode: { ideal: facing }, width: { ideal: 1280 }, height: { ideal: 960 } },
        audio: false,
      });
      if (res.aborted) return;
      camUi(true);
      $("cameraStatus").textContent = "Camera live — frames stay in this tab.";
    } catch (err) {
      camUi(false);
      cameraAlert.hidden = false;
      cameraAlert.textContent = classifyCameraError(err);
      $("cameraStatus").textContent = "";
    }
  }
  function stopCamera() {
    camGuard.stop();
    camUi(false);
    $("cameraStatus").textContent = "Camera stopped.";
  }
  $("cameraOpenBtn").addEventListener("click", () => {
    cameraAlert.hidden = true;
    $("cameraStatus").textContent = "Your camera is only used after you press Enable Camera.";
    camUi(false);
    cameraDialog.showModal();
  });
  $("cameraStartBtn").addEventListener("click", () => void startCamera());
  $("cameraFlipBtn").addEventListener("click", () => {
    facing = facing === "environment" ? "user" : "environment";
    void startCamera();
  });
  $("cameraStopBtn").addEventListener("click", stopCamera);
  $("cameraSnapBtn").addEventListener("click", () => {
    const vw = cameraVideo.videoWidth;
    const vh = cameraVideo.videoHeight;
    if (!vw || !vh) {
      cameraAlert.hidden = false;
      cameraAlert.textContent =
        "The camera has not produced a frame yet — wait a moment and try again.";
      return;
    }
    const drawn = drawBounded(cameraVideo, vw, vh, WORK_MAX_SIDE);
    stopCamera();
    cameraDialog.close();
    state.view.preset = null;
    prepareSource(drawn.canvas, {
      id: "camera",
      label: "Camera snapshot",
      attribution: "Camera snapshot — captured and processed 100% locally",
      isCustom: true,
      subject: { x: 0.5, y: 0.5 },
      naturalWidth: vw,
      naturalHeight: vh,
    });
  });
  $("cameraCloseBtn").addEventListener("click", () => cameraDialog.close());
  cameraDialog.addEventListener("close", () => {
    camGuard.stop();
    camUi(false);
  });

  // ── Pack buttons + shared createModelLoader slots ───────────────────────────────────────────
  const da3Loader = createModelLoader({
    mount: $("loader-da3"),
    group: false,
    model: {
      modelId: "onnx-community/depth-anything-v3-small",
      runtime: "onnxruntime-web",
      dtype: "fp32",
      sizeMB: DA3_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => da3.load(onProgress),
    onReady: (info) => {
      state.ready.da3 = true;
      state.stageInfo.da3 = info;
      setInlineProgress(null);
      updateDiagnostics();
      syncPackUi();
      if (state.source && !state.depth && !state.busy.depth) void runDepth();
    },
    onError: (err) => {
      state.ready.da3 = false;
      setInlineProgress(null);
      setStatus(`Depth Anything V3 failed to load: ${String(err?.message || err)}`, "err");
    },
    dispose: (_inst, reason) => {
      state.disposeReason.da3 = String(reason || "");
      da3.dispose("Depth Anything V3 released from memory");
    },
    onDispose: () => {
      state.ready.da3 = false;
      state.stageInfo.da3 = null;
      state.depthSeq += 1;
      state.busy.depth = false;
      setInlineProgress(null);
      syncPackUi();
      updateDiagnostics();
      if (/released|cleared/i.test(state.disposeReason.da3) && state.lastStatusTone !== "err") {
        setStatus(
          "Depth Anything V3 released from memory — the current 3D scene stays explorable; weights stay cached on disk.",
        );
      }
    },
  });

  const edgetamLoader = createModelLoader({
    mount: $("loader-edgetam"),
    group: false,
    model: {
      modelId: "onnx-community/EdgeTAM-ONNX",
      runtime: "transformers.js",
      dtype: "fp16-or-fp16-fp32",
      sizeMB: EDGETAM_WASM_MB,
    },
    load: (onProgress) => edgetam.load(onProgress, { backend: "auto", loadId: Date.now() }),
    onReady: (info) => {
      state.ready.edgetam = true;
      state.stageInfo.edgetam = info;
      state.embeddedKey = null;
      setInlineProgress(null);
      updateDiagnostics();
      syncPackUi();
      setCutoutStatus(
        `EdgeTAM ready on ${String(info.device || "wasm").toUpperCase()} (${
          info.dtypeLabel || ""
        }). Tap the subject to cut it out.`,
      );
      if (state.wantCutoutAfterLoad && state.depth && !state.busy.mask) {
        state.wantCutoutAfterLoad = false;
        void autoPickSubject();
      }
    },
    onError: (err) => {
      state.ready.edgetam = false;
      setInlineProgress(null);
      setCutoutStatus(`EdgeTAM failed to load: ${String(err?.message || err)}`, "err");
    },
    dispose: (_inst, reason) => {
      state.disposeReason.edgetam = String(reason || "");
      edgetam.dispose("EdgeTAM released from memory");
    },
    onDispose: () => {
      state.ready.edgetam = false;
      state.stageInfo.edgetam = null;
      state.embeddedKey = null;
      state.maskSeq += 1;
      state.busy.mask = false;
      setInlineProgress(null);
      syncPackUi();
      updateDiagnostics();
      if (/released|cleared/i.test(state.disposeReason.edgetam)) {
        setCutoutStatus(
          "EdgeTAM released from memory — the current cutout stays; load it again to cut out new subjects.",
        );
      }
    },
  });

  function syncLoaderProgress(id, snap) {
    if (!snap) return;
    state.stage[id] = snap.state || state.stage[id];
    const isActive = snap.state === "downloading" || snap.state === "initialising";
    if (isActive) {
      const ratio = snap.progress?.ratio;
      const hasRatio = Number.isFinite(ratio);
      setInlineProgress(hasRatio ? ratio : 0, !hasRatio || Boolean(snap.progress?.indeterminate));
      const pct = hasRatio ? ` (${Math.min(99, Math.round(ratio * 100))}%)` : "";
      if (id === "da3") {
        setStatus(`Downloading & initialising Depth Anything V3 Small (~${DA3_SIZE_MB} MB)${pct}…`);
      } else {
        setStatus(
          `Downloading & initialising Meta EdgeTAM (+~${Math.round(EDGETAM_WASM_MB)} MB)${pct}…`,
        );
        setCutoutStatus(`Downloading Meta EdgeTAM${pct}…`);
      }
    } else {
      const da3Busy = state.stage.da3 === "downloading" || state.stage.da3 === "initialising";
      const etBusy = state.stage.edgetam === "downloading" ||
        state.stage.edgetam === "initialising";
      if (!da3Busy && !etBusy) setInlineProgress(null);
    }
    syncPackUi();
  }

  da3Loader?.subscribe?.((snap) => syncLoaderProgress("da3", snap));
  edgetamLoader?.subscribe?.((snap) => syncLoaderProgress("edgetam", snap));

  async function startStudio() {
    if (state.ready.da3) {
      if (state.source && !state.busy.depth) void runDepth();
      return;
    }
    if (da3Loader?.triggerPrimaryAction) {
      await waitForSettledCheck(da3Loader);
      if (state.ready.da3) {
        if (state.source && !state.busy.depth) void runDepth();
        return;
      }
      setStatus(
        `Starting Depth Anything V3 Small (~${DA3_SIZE_MB} MB, cached locally for offline reuse)…`,
      );
      setInlineProgress(0, true);
      await da3Loader.triggerPrimaryAction();
      return;
    }
    const root = $("loader-da3")?.querySelector(".model-loader");
    const outcome = await driveLoaderElement(root);
    if (outcome === "error") {
      setStatus(
        "Depth Anything V3 could not load — expand Engine & Local Models below to retry.",
        "err",
      );
    }
  }

  async function startCutoutPack() {
    if (state.ready.edgetam) {
      if (state.depth && !state.busy.mask) {
        void autoPickSubject();
      } else if (!state.ready.da3) {
        state.wantCutoutAfterLoad = true;
        void startStudio();
      }
      return;
    }
    state.wantCutoutAfterLoad = true;
    if (edgetamLoader?.triggerPrimaryAction) {
      await waitForSettledCheck(edgetamLoader);
      if (state.ready.edgetam) {
        if (state.depth && !state.busy.mask) void autoPickSubject();
        return;
      }
      setStatus(
        `Starting Meta EdgeTAM Cutout Pack (+~${Math.round(EDGETAM_WASM_MB)} MB, cached locally)…`,
      );
      setCutoutStatus(`Downloading Meta EdgeTAM (+~${Math.round(EDGETAM_WASM_MB)} MB)…`);
      setInlineProgress(0, true);
      await edgetamLoader.triggerPrimaryAction();
      return;
    }
    const root = $("loader-edgetam")?.querySelector(".model-loader");
    const outcome = await driveLoaderElement(root);
    if (outcome === "error") {
      setCutoutStatus(
        "EdgeTAM could not load — expand Engine & Local Models below to retry.",
        "err",
      );
    }
  }

  startBtn.addEventListener("click", () => void startStudio());
  cutoutPackBtn.addEventListener("click", () => void startCutoutPack());

  observeLoader("da3", $("loader-da3"));
  observeLoader("edgetam", $("loader-edgetam"));

  // ── Teardown ─────────────────────────────────────────────────────────────────────────────────
  window.addEventListener("pagehide", () => {
    camGuard.stop();
    clearInterval(frameTimer);
    if (rafId) cancelAnimationFrame(rafId);
    rafId = 0;
    for (const u of blobUrls) URL.revokeObjectURL(u);
    blobUrls.clear();
    da3.dispose("Page hidden");
    edgetam.dispose("Page hidden");
  });
  window.addEventListener("pageshow", (e) => {
    // Workers were terminated on pagehide; a bfcache restore must re-initialise cleanly.
    if (e.persisted) location.reload();
  });
  document.addEventListener("visibilitychange", () => {
    if (document.visibilityState === "visible") scheduleRender();
  });

  // ── Boot ─────────────────────────────────────────────────────────────────────────────────────
  syncControls();
  drawLegend();
  setMode(state.view.mode);
  syncPackUi();
  void selectPreset(state.view.preset || DEFAULT_VIEW_STATE.preset);

  return { state, da3, edgetam, selectPreset, runDepth, autoPickSubject, setMode };
}
