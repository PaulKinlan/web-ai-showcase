// Smart Photo Vault & Visual Search controller for /showcases/photo-vault/
// Chains THREE real on-device Web Workers:
//   Stage 1 (~66.0 MB): ./mobileclip-worker.js (Xenova/mobileclip_s0, vision fp16 + text q8, Transformers.js 3.7.5)
//   Stage 2 (~21.9 MB): ../../models/dinov3-vits16/worker.js (Meta DINOv3 ViT-S/16, Transformers.js 4.3.0 local pin)
//   Stage 3 (~11.3 MB): ../../models/dfine-small-obj365/worker.js (D-FINE Small Obj365 365-class detector, Transformers.js 3.7.5)
//
// Zero DOM access at module top level so Node unit tests can import StageWorkerClient, createCamGuard,
// driveLoaderElement, isDisposedError, and WORKER_URLS directly. Zero HTML string injection, zero raw hex.

import {
  aggregateVaultTags,
  clamp,
  CLIP_LOGIT_SCALE,
  CLIP_SIZE_MB,
  clusterNearDuplicates,
  computeBoundedDimensions,
  computeContactSheetLayout,
  DEFAULT_DUP_THRESHOLD,
  DFINE_DTYPE,
  DFINE_FLOOR,
  DFINE_SIZE_MB,
  DINOV3_DTYPE,
  DINOV3_WASM_MB,
  flattenRgbaToWhiteRgb,
  formatVaultCatalogCsv,
  formatVaultIndexJson,
  getTopNeighbors,
  layoutConstellationNodes,
  normalizeDetections,
  QUERY_PRESETS,
  rankByTextQuery,
  rankByVisualSimilarity,
  resolveRepoUrl,
  sanitizeFileToken,
  STARTER_PHOTOS,
  TOTAL_PACK_MB,
  validateImageDimensions,
  WORK_MAX_EDGE,
} from "./photo-vault-core.mjs";

export const WORKER_URLS = Object.freeze({
  clip: new URL("./mobileclip-worker.js", import.meta.url),
  dino: new URL("../../models/dinov3-vits16/worker.js", import.meta.url),
  dfine: new URL("../../models/dfine-small-obj365/worker.js", import.meta.url),
});

function createDisposedError(message) {
  const err = new Error(message);
  err.code = "DISPOSED";
  err.isDisposed = true;
  return err;
}

export function isDisposedError(err) {
  return Boolean(err && (err.isDisposed === true || err.code === "DISPOSED"));
}

// ── FIFO-serialised stage worker client ──────────────────────────────────────────────────────────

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
      if (this.worker !== worker) return;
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
    if (w) {
      try {
        w.postMessage({ type: "dispose" });
      } catch { /* ignore */ }
    }
    this._terminate(w);
    this._rejectAll(createDisposedError(reason));
  }
}

// ── Camera guard: aborts late getUserMedia streams, catches play() rejection, stops on pagehide ──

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
        "Camera access (navigator.mediaDevices.getUserMedia) is unavailable — needs HTTPS or localhost.",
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
  };
}

export function classifyCameraError(err) {
  const name = err?.name || "";
  if (err?.code === "UNSUPPORTED") {
    return "Camera API unavailable here — needs HTTPS or localhost. Add photos, drop files, or paste instead.";
  }
  if (name === "NotAllowedError" || name === "PermissionDeniedError") {
    return "Camera permission was denied. Allow access in your browser site settings or add local photos instead.";
  }
  if (name === "NotFoundError" || name === "DevicesNotFoundError") {
    return "No camera device was detected. Add local photos, paste, or drop files instead.";
  }
  if (name === "NotReadableError" || name === "TrackStartError") {
    return "The camera is already in use by another app or tab. Close it there and retry.";
  }
  return `Could not start camera: ${String(err?.message || err)}`;
}

// ── Drive a mounted createModelLoader card cleanly ───────────────────────────────────────────────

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
        cur === "error" ||
        cur === "released" ||
        cur === "check-timeout" ||
        cur === "download-required" ||
        cur === "partial" ||
        cur === "update"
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

function waitForSettledCheck(controller, { timeoutMs = 4000 } = {}) {
  if (!controller || typeof controller.getSnapshot !== "function") return Promise.resolve(null);
  const initial = controller.getSnapshot();
  if (!initial || initial.state !== "checking") return Promise.resolve(initial);
  if (typeof controller.subscribe !== "function") return Promise.resolve(initial);
  return new Promise((resolve) => {
    let settled = false;
    let unsub = () => {};
    let timer = null;
    const finish = (snap) => {
      if (settled) return;
      settled = true;
      if (timer != null) clearTimeout(timer);
      try {
        unsub();
      } catch { /* ignore */ }
      resolve(snap);
    };
    timer = setTimeout(() => finish(controller.getSnapshot()), timeoutMs);
    unsub = controller.subscribe((snap) => {
      if (snap && snap.state !== "checking") finish(snap);
    });
    const recheck = controller.getSnapshot();
    if (recheck && recheck.state !== "checking") finish(recheck);
  });
}

// ── DOM & Canvas Utilities ───────────────────────────────────────────────────────────────────────

function yieldToMain() {
  if (typeof globalThis.scheduler?.yield === "function") {
    return globalThis.scheduler.yield();
  }
  return new Promise((resolve) => setTimeout(resolve, 0));
}

function readThemePalette() {
  const cs = getComputedStyle(document.documentElement);
  const get = (v, fb) => cs.getPropertyValue(v).trim() || fb;
  return {
    bg: get("--background", "rgb(249 248 244)"),
    raised: get("--bg-raised", "rgb(255 255 255)"),
    secondary: get("--bg-secondary", "rgb(242 239 232)"),
    color: get("--color", "rgb(25 24 22)"),
    muted: get("--muted", "rgb(87 83 78)"),
    border: get("--border", "rgb(226 221 211)"),
    accent: get("--accent", "rgb(63 53 232)"),
    accentInk: get("--accent-ink", "rgb(255 255 255)"),
    good: get("--good", "rgb(21 108 50)"),
    bad: get("--bad", "rgb(180 35 24)"),
  };
}

function loadHtmlImage(src) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.decoding = "async";
    img.onload = () => {
      try {
        validateImageDimensions(img.naturalWidth, img.naturalHeight);
        resolve(img);
      } catch (err) {
        reject(err);
      }
    };
    img.onerror = () => reject(new Error(`Could not decode image: ${src}`));
    img.src = src;
  });
}

function imageToBoundedRgb(img, maxEdge = WORK_MAX_EDGE) {
  const natW = img.naturalWidth || img.width;
  const natH = img.naturalHeight || img.height;
  const { width, height } = computeBoundedDimensions(natW, natH, maxEdge);
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) throw new Error("2D canvas context unavailable.");
  ctx.fillStyle = "rgb(255, 255, 255)";
  ctx.fillRect(0, 0, width, height);
  ctx.drawImage(img, 0, 0, width, height);
  const rgba = ctx.getImageData(0, 0, width, height).data;
  const rgb = flattenRgbaToWhiteRgb(rgba, width, height);
  return { rgb, width, height, naturalWidth: natW, naturalHeight: natH };
}

function boxColorCss(index) {
  const hue = (index * 53 + 220) % 360;
  return `hsl(${hue} 78% 44%)`;
}

function drawCoverImage(ctx, img, dx, dy, dw, dh) {
  const iw = img.naturalWidth || img.width || 1;
  const ih = img.naturalHeight || img.height || 1;
  const targetRatio = dw / dh;
  const srcRatio = iw / ih;
  let sx = 0;
  let sy = 0;
  let sw = iw;
  let sh = ih;
  if (srcRatio > targetRatio) {
    sw = ih * targetRatio;
    sx = (iw - sw) * 0.5;
  } else if (srcRatio < targetRatio) {
    sh = iw / targetRatio;
    sy = (ih - sh) * 0.5;
  }
  ctx.drawImage(img, sx, sy, sw, sh, dx, dy, dw, dh);
}

function attachLightDismissFallback(dialogEl) {
  if (!dialogEl || "closedBy" in HTMLDialogElement.prototype) return;
  dialogEl.addEventListener("click", (event) => {
    if (event.target !== dialogEl) return;
    const rect = dialogEl.getBoundingClientRect();
    const inside = rect.top <= event.clientY &&
      event.clientY <= rect.top + rect.height &&
      rect.left <= event.clientX &&
      event.clientX <= rect.left + rect.width;
    if (!inside) dialogEl.close();
  });
}

// ── Main Showcase Controller ─────────────────────────────────────────────────────────────────────

export function initPhotoVault({ createModelLoader, createModelPack, initStudioBar = null } = {}) {
  const $ = (id) => document.getElementById(id);
  if (
    typeof location !== "undefined" &&
    new URLSearchParams(location.search).get("standalone") === "1"
  ) {
    document.documentElement.dataset.hostMode = "standalone";
  }

  const studioBarCtrl = initStudioBar?.() || null;

  const clipClient = new StageWorkerClient({
    label: "MobileCLIP-S0",
    workerUrl: WORKER_URLS.clip,
    resultTypes: ["image-embed", "text-embed"],
  });
  const dinoClient = new StageWorkerClient({
    label: "DINOv3 ViT-S/16",
    workerUrl: WORKER_URLS.dino,
    resultTypes: ["features"],
  });
  const dfineClient = new StageWorkerClient({
    label: "D-FINE Obj365",
    workerUrl: WORKER_URLS.dfine,
    resultTypes: ["result"],
  });

  const blobUrls = new Set();
  const queryEmbeddingCache = new Map();
  const thumbImgCache = new Map();

  const state = {
    photos: STARTER_PHOTOS.map((p) => ({
      id: p.id,
      title: p.title,
      fileName: p.fileName,
      srcUrl: resolveRepoUrl(p.path),
      thumbUrl: resolveRepoUrl(p.thumb),
      width: p.width,
      height: p.height,
      alt: p.alt,
      attribution: p.attribution,
      license: p.license,
      depictsPeople: p.depictsPeople,
      isCustom: false,
      rgbCache: null,
      clipEmbedding: null,
      dinoEmbedding: null,
      detections: [],
      dfineIndexed: false,
      clipMs: null,
      dinoMs: null,
      dfineMs: null,
    })),
    ready: { clip: false, dino: false, dfine: false },
    stageInfo: { clip: null, dino: null, dfine: null },
    stageEpoch: { clip: 0, dino: 0, dfine: 0 },
    indexRunSeq: { clip: 0, dino: 0, dfine: 0 },
    indexing: { clip: false, dino: false, dfine: false },
    lastStatusTone: "",
    searchSeq: 0,
    mode: "grid", // "grid" | "duplicates" | "constellation"
    query: "",
    activeQueryEmbedding: null,
    lastQueryEncodeMs: null,
    similarAnchorId: null,
    pendingSimilarAnchorId: null,
    tagFilter: null,
    dupThreshold: DEFAULT_DUP_THRESHOLD,
    selectedPhotoId: STARTER_PHOTOS[0].id,
    hoveredNodeId: null,
    constellationNodes: [],
    constellationPcaPct: 0,
    constellationField: null,
    inspectorPhotoId: null,
    inspectorRenderSeq: 0,
    inspectorShowBoxes: true,
    inspectorSelectedBox: -1,
    nextUserSeq: 1,
  };

  let clipLoader = null;
  let dinoLoader = null;
  let dfineLoader = null;
  let packController = null;

  // DOM refs
  const commandDeck = $("commandDeck");
  const workspaceFrame = $("workspaceFrame");
  const panesEl = document.querySelector(".pv-panes");
  const searchForm = $("searchForm");
  const searchInput = $("searchInput");
  const searchBtn = $("searchBtn");
  const clearSearchBtn = $("clearSearchBtn");
  const queryPresetsEl = $("queryPresets");
  const addPhotosInput = $("addPhotosInput");
  const addFolderInput = $("addFolderInput");
  const cameraOpenBtn = $("cameraOpenBtn");
  const enablePackBtn = $("enablePackBtn");
  const reindexBtn = $("reindexBtn");
  const vaultStatusEl = $("vaultStatus");
  const vaultProgressEl = $("vaultProgress");
  const modeButtons = [...document.querySelectorAll("[data-vault-mode]")];
  const activeBannerEl = $("activeBanner");
  const activeBannerText = $("activeBannerText");
  const clearFilterBtn = $("clearFilterBtn");
  const tagPillsEl = $("tagPills");
  const vaultGridEl = $("vaultGrid");
  const clustersWrapEl = $("clustersWrap");
  const constellationCanvas = $("constellationCanvas");
  const constellationCard = $("constellationCard");
  const constellationMetaEl = $("constellationMeta");
  const constellationBadgeEl = $("constellationBadge");
  const dupThreshRange = $("dupThreshRange");
  const dupThreshOut = $("dupThreshOut");
  const dupSummaryEl = $("dupSummary");
  const exportJsonBtn = $("exportJsonBtn");
  const exportCsvBtn = $("exportCsvBtn");
  const exportPngBtn = $("exportPngBtn");
  const exportStatusEl = $("exportStatus");

  const dIndexed = $("dIndexed");
  const dQueryMs = $("dQueryMs");
  const dPcaVar = $("dPcaVar");
  const dBackends = $("dBackends");

  const inspectorDialog = $("inspectorDialog");
  const inspectorTitle = $("inspectorTitle");
  const inspectorDimsEl = $("inspectorDims");
  const inspectorCanvas = $("inspectorCanvas");
  const inspectorToggleBoxesBtn = $("inspectorToggleBoxesBtn");
  const inspectorFindSimilarBtn = $("inspectorFindSimilarBtn");
  const inspectorRemoveBtn = $("inspectorRemoveBtn");
  const inspectorCloseBtn = $("inspectorCloseBtn");
  const inspectorQueryScores = $("inspectorQueryScores");
  const inspectorNeighborsEl = $("inspectorNeighbors");
  const inspectorDetList = $("inspectorDetList");
  const inspectorMetaEl = $("inspectorMeta");

  const cameraDialog = $("cameraDialog");
  const cameraVideo = $("cameraVideo");
  const cameraAlert = $("cameraAlert");
  const cameraStatusEl = $("cameraStatus");

  attachLightDismissFallback(inspectorDialog);
  attachLightDismissFallback(cameraDialog);

  function setStatus(text, tone = "", { preserveError = false } = {}) {
    if (preserveError && state.lastStatusTone === "err") return;
    state.lastStatusTone = tone;
    vaultStatusEl.textContent = text;
    vaultStatusEl.classList.remove("ok", "err");
    if (tone === "ok") vaultStatusEl.classList.add("ok");
    else if (tone === "err") vaultStatusEl.classList.add("err");
  }

  function setInlineProgress(ratio = null, { indeterminate = false } = {}) {
    if (!vaultProgressEl) return;
    if (ratio == null && !indeterminate) {
      vaultProgressEl.hidden = true;
      vaultProgressEl.removeAttribute("value");
      return;
    }
    vaultProgressEl.hidden = false;
    if (indeterminate || ratio == null || !Number.isFinite(ratio)) {
      vaultProgressEl.removeAttribute("value");
    } else {
      const pct = Math.max(0, Math.min(100, Math.round(ratio * 100)));
      vaultProgressEl.value = pct;
      vaultProgressEl.setAttribute("value", String(pct));
    }
  }

  function syncVaultActionButtons() {
    const clipSnap = clipLoader?.getSnapshot?.() || null;
    const packSnap = packController?.getSnapshot?.() || null;
    const clipBusy = Boolean(
      clipSnap &&
        (clipSnap.isBusy || clipSnap.state === "downloading" || clipSnap.state === "initialising"),
    );
    const packBusy = Boolean(packSnap && packSnap.state === "busy");
    const anyReady = state.ready.clip || state.ready.dino || state.ready.dfine;
    const allReady = state.ready.clip && state.ready.dino && state.ready.dfine;

    if (searchBtn) {
      if (state.ready.clip) {
        searchBtn.textContent = "Search";
        searchBtn.disabled = false;
      } else if (clipBusy) {
        const pct = clipSnap?.progress?.ratio != null && Number.isFinite(clipSnap.progress.ratio)
          ? Math.min(99, Math.round(clipSnap.progress.ratio * 100))
          : null;
        searchBtn.textContent = clipSnap?.state === "initialising"
          ? "Loading MobileCLIP…"
          : pct != null
          ? `Downloading ${pct}%…`
          : "Downloading MobileCLIP…";
        searchBtn.disabled = true;
      } else if (clipSnap?.state === "released") {
        searchBtn.textContent = "Load & Search (0 B)";
        searchBtn.disabled = false;
      } else if (clipSnap?.isError) {
        searchBtn.textContent = `Retry Search Model (~${CLIP_SIZE_MB} MB)`;
        searchBtn.disabled = false;
      } else {
        searchBtn.textContent = `Download & Search (~${CLIP_SIZE_MB} MB)`;
        searchBtn.disabled = false;
      }
    }

    if (enablePackBtn) {
      if (allReady) {
        enablePackBtn.hidden = true;
        enablePackBtn.disabled = false;
      } else {
        enablePackBtn.hidden = false;
        if (packBusy) {
          const pct = packSnap?.progress?.percent;
          enablePackBtn.textContent = pct != null
            ? `Loading Pack ${pct}%…`
            : "Loading Vision Pack…";
          enablePackBtn.disabled = true;
        } else if (packSnap?.primaryAction?.kind === "load") {
          enablePackBtn.textContent = "Load All 3 Models (0 B)";
          enablePackBtn.disabled = false;
        } else if (packSnap?.primaryAction?.kind === "retry") {
          enablePackBtn.textContent = "Retry Vision Pack";
          enablePackBtn.disabled = false;
        } else {
          const remMB = packSnap?.remainingDownloadMB > 0
            ? packSnap.remainingDownloadMB
            : TOTAL_PACK_MB;
          const labelMB = Number.isFinite(remMB) ? remMB.toFixed(1) : TOTAL_PACK_MB.toFixed(1);
          enablePackBtn.textContent = `Index All 3 (~${labelMB} MB)`;
          enablePackBtn.disabled = false;
        }
      }
    }

    if (reindexBtn) {
      reindexBtn.hidden = !anyReady;
      reindexBtn.disabled = !anyReady;
    }

    const anyIndexing = state.indexing.clip || state.indexing.dino || state.indexing.dfine;
    if (packBusy && packSnap) {
      const pct = packSnap.progress?.percent;
      if (pct != null && Number.isFinite(pct)) {
        setInlineProgress(pct / 100);
      } else {
        setInlineProgress(null, { indeterminate: true });
      }
      if (!anyIndexing && packSnap.statusText) {
        setStatus(packSnap.statusText, "", { preserveError: true });
      }
    } else if (clipBusy && clipSnap) {
      const ratio = clipSnap.progress?.ratio;
      if (ratio != null && Number.isFinite(ratio)) {
        setInlineProgress(ratio);
        if (!anyIndexing) {
          setStatus(
            `Downloading MobileCLIP-S0 (~${CLIP_SIZE_MB} MB) · ${
              Math.min(99, Math.round(ratio * 100))
            }%…`,
            "",
            {
              preserveError: true,
            },
          );
        }
      } else {
        setInlineProgress(null, { indeterminate: true });
        if (!anyIndexing) {
          setStatus("Initialising MobileCLIP-S0 in Web Worker…", "", { preserveError: true });
        }
      }
    } else if (!anyIndexing) {
      setInlineProgress(null);
    }
  }

  function setExportStatus(text, tone = "") {
    exportStatusEl.textContent = text;
    exportStatusEl.classList.remove("ok", "err");
    if (tone === "ok") exportStatusEl.classList.add("ok");
    else if (tone === "err") exportStatusEl.classList.add("err");
  }

  async function ensurePhotoRgb(photo) {
    if (photo.rgbCache) return photo.rgbCache;
    const img = await loadHtmlImage(photo.srcUrl);
    const prep = imageToBoundedRgb(img, WORK_MAX_EDGE);
    photo.width = prep.naturalWidth;
    photo.height = prep.naturalHeight;
    photo.rgbCache = { rgb: prep.rgb, width: prep.width, height: prep.height };
    return photo.rgbCache;
  }

  function getCachedThumbImg(photo) {
    const existing = thumbImgCache.get(photo.id);
    if (existing?.complete && existing.naturalWidth > 0) return existing;
    if (!existing) {
      const img = new Image();
      img.decoding = "async";
      img.onload = () => drawConstellation();
      img.src = photo.thumbUrl || photo.srcUrl;
      thumbImgCache.set(photo.id, img);
    }
    return null;
  }

  // ── Derived View State ───────────────────────────────────────────────────────────────────────

  function getRankedResults() {
    if (state.similarAnchorId) {
      const res = rankByVisualSimilarity(state.photos, state.similarAnchorId, {
        tagFilter: state.tagFilter,
      });
      return { kind: "similar", anchor: res.anchor, field: res.embeddingField, items: res.ranked };
    }
    if (state.activeQueryEmbedding) {
      const res = rankByTextQuery(state.photos, state.activeQueryEmbedding, {
        logitScale: CLIP_LOGIT_SCALE,
        tagFilter: state.tagFilter,
      });
      return { kind: "query", items: res.ranked, indexedCount: res.indexedCount };
    }
    const filtered = state.tagFilter
      ? state.photos.filter((p) =>
        p.detections.some((d) => d.label.toLowerCase() === state.tagFilter.toLowerCase())
      )
      : state.photos;
    return {
      kind: "browse",
      items: filtered.map((photo, idx) => ({
        photo,
        rank: idx + 1,
        cosine: null,
        matchPct: null,
        similarity: null,
      })),
    };
  }

  function updateDiagnostics() {
    const clipCount = state.photos.filter((p) => Boolean(p.clipEmbedding)).length;
    const dinoCount = state.photos.filter((p) => Boolean(p.dinoEmbedding)).length;
    const dfineCount = state.photos.filter((p) => Boolean(p.dfineIndexed)).length;
    const total = state.photos.length;
    dIndexed.textContent =
      `CLIP ${clipCount}/${total} · DINOv3 ${dinoCount}/${total} · Obj365 ${dfineCount}/${total}`;
    dQueryMs.textContent = state.lastQueryEncodeMs != null
      ? `${state.lastQueryEncodeMs} ms text encode`
      : "—";
    dPcaVar.textContent = state.constellationField
      ? `${state.constellationPcaPct}% variance (2D PCA · ${
        state.constellationField === "dinoEmbedding" ? "DINOv3 384-d" : "CLIP 512-d"
      })`
      : "Waiting for ≥2 indexed embeddings";
    const bParts = [
      state.ready.clip ? "CLIP WASM fp16/q8" : "CLIP idle",
      state.ready.dino
        ? `DINOv3 ${String(state.stageInfo.dino?.device || "wasm").toUpperCase()} ${
          state.stageInfo.dino?.dtype || "q8"
        }`
        : "DINOv3 idle",
      state.ready.dfine ? "D-FINE WASM q8" : "Obj365 idle",
    ];
    dBackends.textContent = bParts.join(" · ");
    syncVaultActionButtons();
  }

  function renderQueryPresets() {
    const buttons = QUERY_PRESETS.map((q) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "pv-chip-btn";
      btn.textContent = q;
      const active = state.query.trim().toLowerCase() === q.toLowerCase() && !state.similarAnchorId;
      btn.setAttribute("aria-pressed", active ? "true" : "false");
      btn.addEventListener("click", () => {
        searchInput.value = q;
        if (state.ready.clip) {
          void runNaturalSearch(q);
        } else {
          state.query = q;
          state.similarAnchorId = null;
          renderQueryPresets();
          setStatus(
            `Query "${q}" ready — press "${searchBtn.textContent}" to run MobileCLIP-S0 (~${CLIP_SIZE_MB} MB) on-device.`,
          );
          searchBtn.focus();
        }
      });
      return btn;
    });
    queryPresetsEl.replaceChildren(...buttons);
  }

  function renderTagPills() {
    const tags = aggregateVaultTags(state.photos);
    if (tags.length === 0 && !state.tagFilter) {
      tagPillsEl.hidden = true;
      tagPillsEl.replaceChildren();
      return;
    }
    tagPillsEl.hidden = false;
    const pills = [];
    const allBtn = document.createElement("button");
    allBtn.type = "button";
    allBtn.className = "pv-chip-btn";
    allBtn.setAttribute("aria-pressed", state.tagFilter == null ? "true" : "false");
    const allCount = document.createElement("span");
    allCount.className = "pv-chip-count";
    allCount.textContent = String(state.photos.length);
    allBtn.append("All tags ", allCount);
    allBtn.addEventListener("click", () => {
      state.tagFilter = null;
      renderAll();
    });
    pills.push(allBtn);

    for (const tag of tags.slice(0, 18)) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "pv-chip-btn";
      const active = state.tagFilter && state.tagFilter.toLowerCase() === tag.label.toLowerCase();
      btn.setAttribute("aria-pressed", active ? "true" : "false");
      const cnt = document.createElement("span");
      cnt.className = "pv-chip-count";
      cnt.textContent = String(tag.photoCount);
      btn.append(`${tag.label} `, cnt);
      btn.addEventListener("click", () => {
        state.tagFilter = active ? null : tag.label;
        renderAll();
      });
      pills.push(btn);
    }
    tagPillsEl.replaceChildren(...pills);
  }

  function buildPhotoCard(item, { modeKind, dupClusterMap }) {
    const p = item.photo;
    const card = document.createElement("article");
    card.className = "pv-card";
    card.dataset.photoId = p.id;
    card.dataset.selected = state.selectedPhotoId === p.id ? "true" : "false";

    const media = document.createElement("div");
    media.className = "pv-card-media";

    const plateBtn = document.createElement("button");
    plateBtn.type = "button";
    plateBtn.className = "pv-card-plate";
    plateBtn.setAttribute("aria-label", `Inspect ${p.title}`);
    plateBtn.addEventListener("click", () => {
      state.selectedPhotoId = p.id;
      openInspector(p.id);
    });

    const img = document.createElement("img");
    img.src = p.thumbUrl || p.srcUrl;
    img.alt = p.alt || p.title;
    if (p.width > 0 && p.height > 0) {
      img.width = p.width;
      img.height = p.height;
    }
    img.loading = "lazy";
    plateBtn.appendChild(img);
    media.appendChild(plateBtn);

    if (modeKind === "query" || modeKind === "similar") {
      const rankBadge = document.createElement("span");
      rankBadge.className = "pv-rank-badge";
      rankBadge.textContent = `#${item.rank}`;
      media.appendChild(rankBadge);
    }

    if (modeKind === "query" && item.matchPct != null) {
      const scoreBadge = document.createElement("span");
      scoreBadge.className = "pv-score-badge";
      scoreBadge.dataset.tone = item.matchPct >= 20 ? "good" : "accent";
      scoreBadge.textContent = `${item.matchPct.toFixed(0)}% match`;
      media.appendChild(scoreBadge);
    } else if (modeKind === "similar" && item.similarity != null) {
      const scoreBadge = document.createElement("span");
      scoreBadge.className = "pv-score-badge";
      scoreBadge.dataset.tone = item.isAnchor || item.similarity >= 0.78 ? "good" : "accent";
      scoreBadge.textContent = item.isAnchor
        ? "Anchor"
        : `${(item.similarity * 100).toFixed(0)}% sim`;
      media.appendChild(scoreBadge);
    } else if (p.dfineIndexed && p.detections.length > 0) {
      const scoreBadge = document.createElement("span");
      scoreBadge.className = "pv-score-badge";
      scoreBadge.textContent = `${p.detections.length} obj`;
      media.appendChild(scoreBadge);
    }

    const body = document.createElement("div");
    body.className = "pv-card-body";

    const titleRow = document.createElement("div");
    titleRow.className = "pv-card-title-row";
    const titleEl = document.createElement("h3");
    titleEl.className = "pv-card-title";
    titleEl.textContent = p.title;
    const dimsEl = document.createElement("span");
    dimsEl.className = "pv-card-dims";
    dimsEl.textContent = `${p.width}×${p.height}`;
    titleRow.append(titleEl, dimsEl);
    body.appendChild(titleRow);

    const hasStageActivity = state.ready.clip || state.ready.dino || state.ready.dfine ||
      Boolean(p.clipEmbedding) || Boolean(p.dinoEmbedding) || Boolean(p.dfineIndexed);
    const cid = dupClusterMap.get(p.id);
    if (hasStageActivity || (cid && cid.startsWith("cluster-"))) {
      const idxRow = document.createElement("div");
      idxRow.className = "pv-card-index-row";
      const mkDot = (lbl, ok) => {
        const span = document.createElement("span");
        span.className = "pv-stage-dot";
        span.dataset.ready = ok ? "true" : "false";
        span.textContent = lbl;
        return span;
      };
      idxRow.append(
        mkDot("CLIP", Boolean(p.clipEmbedding)),
        mkDot("DINO", Boolean(p.dinoEmbedding)),
        mkDot("Obj365", Boolean(p.dfineIndexed)),
      );
      if (cid && cid.startsWith("cluster-")) {
        const clSpan = document.createElement("span");
        clSpan.className = "pv-stage-dot";
        clSpan.dataset.ready = "true";
        clSpan.textContent = cid;
        idxRow.append(clSpan);
      }
      body.appendChild(idxRow);
    }

    const uniqLabels = [...new Set(p.detections.map((d) => d.label))].slice(0, 3);
    if (uniqLabels.length || p.dfineIndexed) {
      const tagsRow = document.createElement("div");
      tagsRow.className = "pv-card-tags";
      if (uniqLabels.length) {
        for (const lbl of uniqLabels) {
          const chip = document.createElement("span");
          chip.className = "pv-mini-tag";
          chip.textContent = lbl;
          tagsRow.appendChild(chip);
        }
      } else {
        const hint = document.createElement("span");
        hint.className = "pv-muted-note";
        hint.textContent = "No Obj365 hits ≥ 25%";
        tagsRow.appendChild(hint);
      }
      body.appendChild(tagsRow);
    }

    const canSimilar = Boolean(p.dinoEmbedding || p.clipEmbedding);
    const actions = document.createElement("div");
    actions.className = canSimilar ? "pv-card-actions" : "pv-card-actions pv-card-actions-single";
    const inspectBtn = document.createElement("button");
    inspectBtn.type = "button";
    inspectBtn.className = "secondary";
    inspectBtn.textContent = "Inspect";
    inspectBtn.addEventListener("click", () => {
      state.selectedPhotoId = p.id;
      openInspector(p.id);
    });
    actions.appendChild(inspectBtn);

    if (canSimilar) {
      const similarBtn = document.createElement("button");
      similarBtn.type = "button";
      similarBtn.className = "secondary";
      similarBtn.textContent = "Similar";
      similarBtn.addEventListener("click", () => {
        findSimilarToPhoto(p.id);
      });
      actions.appendChild(similarBtn);
    }

    body.appendChild(actions);
    card.append(media, body);
    return card;
  }

  function renderGridAndClusters() {
    const dupResult = clusterNearDuplicates(state.photos, state.dupThreshold);
    dupSummaryEl.textContent = dupResult.indexedCount >= 2
      ? `${dupResult.duplicateGroupCount} near-duplicate cluster(s) · ${dupResult.duplicatePhotoCount} grouped photos at cosine ≥ ${
        dupResult.threshold.toFixed(2)
      }`
      : "Load Stage 2 (DINOv3) to compute cosine near-duplicate clusters.";

    const res = getRankedResults();

    // Active banner
    const bannerParts = [];
    if (res.kind === "similar" && res.anchor) {
      bannerParts.push(
        `Visual similarity to "${res.anchor.title}" (${
          res.field === "dinoEmbedding" ? "DINOv3 384-d CLS" : "MobileCLIP 512-d"
        })`,
      );
    } else if (res.kind === "query" && state.query) {
      bannerParts.push(`Semantic search "${state.query}" · ranked by MobileCLIP-S0 cosine`);
    }
    if (state.tagFilter) {
      bannerParts.push(`Obj365 tag: ${state.tagFilter}`);
    }
    if (bannerParts.length) {
      activeBannerEl.hidden = false;
      activeBannerText.textContent = bannerParts.join(" · ");
    } else {
      activeBannerEl.hidden = true;
    }

    // Mode visibility
    if (panesEl) panesEl.dataset.mode = state.mode;
    for (const btn of modeButtons) {
      btn.setAttribute("aria-pressed", btn.dataset.vaultMode === state.mode ? "true" : "false");
    }

    if (state.mode === "constellation") {
      vaultGridEl.hidden = true;
      clustersWrapEl.hidden = true;
      vaultGridEl.replaceChildren();
    } else if (state.mode === "duplicates") {
      vaultGridEl.hidden = true;
      clustersWrapEl.hidden = false;
      if (dupResult.indexedCount < 2) {
        const note = document.createElement("p");
        note.className = "pv-muted-note";
        note.textContent =
          "Index at least 2 photos with DINOv3 (or MobileCLIP) to inspect near-duplicate clusters.";
        clustersWrapEl.replaceChildren(note);
      } else {
        const cards = dupResult.clusters.map((cluster) => {
          const box = document.createElement("section");
          box.className = "pv-cluster-card";
          box.dataset.dup = cluster.isDuplicateGroup ? "true" : "false";
          const head = document.createElement("div");
          head.className = "pv-cluster-head";
          const h = document.createElement("h3");
          h.className = "pv-cluster-title";
          h.textContent = cluster.isDuplicateGroup
            ? `Near-Duplicate Group (${cluster.size} photos · max cosine ${
              cluster.maxSimilarity.toFixed(3)
            })`
            : `Unique Shot — ${cluster.members[0].title}`;
          head.appendChild(h);

          const membersEl = document.createElement("div");
          membersEl.className = "pv-cluster-members";
          for (const m of cluster.members) {
            membersEl.appendChild(
              buildPhotoCard(
                {
                  photo: m,
                  rank: 1,
                  similarity: cluster.isDuplicateGroup ? cluster.maxSimilarity : null,
                  isAnchor: false,
                },
                {
                  modeKind: cluster.isDuplicateGroup ? "similar" : "browse",
                  dupClusterMap: dupResult.clusterByPhotoId,
                },
              ),
            );
          }
          box.append(head, membersEl);
          return box;
        });
        clustersWrapEl.replaceChildren(...cards);
      }
    } else {
      clustersWrapEl.hidden = true;
      vaultGridEl.hidden = false;
      vaultGridEl.dataset.ranked = res.kind === "browse" ? "false" : "true";
      if (res.items.length === 0) {
        const empty = document.createElement("p");
        empty.className = "pv-muted-note";
        empty.textContent = "No photos match the active tag filter.";
        vaultGridEl.replaceChildren(empty);
      } else {
        const cards = res.items.map((item) =>
          buildPhotoCard(item, { modeKind: res.kind, dupClusterMap: dupResult.clusterByPhotoId })
        );
        vaultGridEl.replaceChildren(...cards);
      }
    }

    if (constellationCard) {
      constellationCard.dataset.focused = state.mode === "constellation" ? "true" : "false";
    }
    if (state.mode === "constellation" && typeof requestAnimationFrame === "function") {
      requestAnimationFrame(() => drawConstellation());
    }
  }

  // ── 2D Visual Constellation Canvas ───────────────────────────────────────────────────────────

  function drawConstellation() {
    if (!constellationCanvas) return;
    const rect = constellationCanvas.getBoundingClientRect();
    const cssW = Math.max(260, Math.round(rect.width || 440));
    const cssH = Math.max(210, Math.round(rect.height || Math.round(cssW * 0.75)));
    const dpr = Math.min(2, window.devicePixelRatio || 1);

    if (
      constellationCanvas.width !== Math.round(cssW * dpr) ||
      constellationCanvas.height !== Math.round(cssH * dpr)
    ) {
      constellationCanvas.width = Math.round(cssW * dpr);
      constellationCanvas.height = Math.round(cssH * dpr);
    }

    const ctx = constellationCanvas.getContext("2d");
    if (!ctx) return;
    ctx.save();
    ctx.scale(dpr, dpr);

    const pal = readThemePalette();
    const thumbSize = cssW < 340 ? 34 : 44;
    const layout = layoutConstellationNodes(state.photos, cssW, cssH, {
      padding: cssW < 340 ? 30 : 40,
      thumbSize,
    });
    state.constellationNodes = layout.nodes;
    state.constellationPcaPct = layout.varianceExplained[2];
    state.constellationField = layout.embeddingField;

    // Background & subtle grid
    ctx.fillStyle = pal.secondary;
    ctx.fillRect(0, 0, cssW, cssH);

    ctx.strokeStyle = pal.border;
    ctx.lineWidth = 1;
    for (let i = 1; i < 4; i++) {
      const gx = (cssW * i) / 4;
      const gy = (cssH * i) / 4;
      ctx.beginPath();
      ctx.moveTo(gx, 8);
      ctx.lineTo(gx, cssH - 8);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(8, gy);
      ctx.lineTo(cssW - 8, gy);
      ctx.stroke();
    }

    // Draw near-duplicate edges when embeddings exist
    const dup = clusterNearDuplicates(state.photos, state.dupThreshold);
    const nodeById = new Map(layout.nodes.map((n) => [n.photo.id, n]));
    ctx.strokeStyle = pal.accent;
    ctx.lineWidth = 1.6;
    ctx.globalAlpha = 0.55;
    for (const pair of dup.pairs) {
      const a = nodeById.get(pair.aId);
      const b = nodeById.get(pair.bId);
      if (!a || !b) continue;
      ctx.beginPath();
      ctx.moveTo(a.x, a.y);
      ctx.lineTo(b.x, b.y);
      ctx.stroke();
    }
    ctx.globalAlpha = 1;

    // Draw miniature photo nodes
    const half = thumbSize / 2;
    for (const node of layout.nodes) {
      const isSelected = node.photo.id === state.selectedPhotoId;
      const isHovered = node.photo.id === state.hoveredNodeId;
      const rx = Math.round(node.x - half);
      const ry = Math.round(node.y - half);

      ctx.save();
      ctx.beginPath();
      ctx.roundRect(rx, ry, thumbSize, thumbSize, 6);
      ctx.fillStyle = pal.raised;
      ctx.fill();
      ctx.clip();

      const img = getCachedThumbImg(node.photo);
      if (img) {
        drawCoverImage(ctx, img, rx, ry, thumbSize, thumbSize);
      } else {
        ctx.fillStyle = pal.border;
        ctx.fillRect(rx, ry, thumbSize, thumbSize);
      }
      ctx.restore();

      ctx.beginPath();
      ctx.roundRect(rx, ry, thumbSize, thumbSize, 6);
      ctx.lineWidth = isSelected || isHovered ? 2.5 : 1.25;
      ctx.strokeStyle = isSelected ? pal.accent : (isHovered ? pal.good : pal.border);
      ctx.stroke();
    }

    // Caption for selected/hovered node (clamped cleanly inside canvas bounds)
    const activeId = state.hoveredNodeId || state.selectedPhotoId;
    const activeNode = nodeById.get(activeId);
    if (activeNode) {
      const label = activeNode.photo.title;
      ctx.font = "600 11px system-ui, sans-serif";
      const textW = Math.min(cssW - 24, ctx.measureText(label).width + 14);
      const pillX = clamp(activeNode.x - textW / 2, 6, cssW - textW - 6, 6);
      const rawPillY = activeNode.y + half + 22 > cssH
        ? activeNode.y - half - 22
        : activeNode.y + half + 4;
      const pillY = clamp(rawPillY, 4, Math.max(4, cssH - 22), 4);
      ctx.fillStyle = pal.raised;
      ctx.strokeStyle = pal.accent;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.roundRect(pillX, pillY, textW, 18, 4);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = pal.color;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(label, pillX + textW / 2, pillY + 9, textW - 10);
    }

    ctx.restore();

    if (constellationBadgeEl) {
      constellationBadgeEl.textContent = layout.embeddingField
        ? `2D PCA · ${layout.varianceExplained[2]}%`
        : `${state.photos.length} frames`;
    }
    const selectedPhoto =
      state.photos.find((p) => p.id === (state.hoveredNodeId || state.selectedPhotoId)) || null;
    const selPrefix = selectedPhoto ? `Selected: ${selectedPhoto.title} · ` : "";
    constellationMetaEl.textContent = layout.embeddingField
      ? `${selPrefix}2D PCA (${
        layout.embeddingField === "dinoEmbedding" ? "DINOv3 384-d" : "MobileCLIP 512-d"
      }) · ${layout.varianceExplained[2]}% variance · Click or Arrow keys to inspect`
      : `${selPrefix}Archive grid preview · Index DINOv3 or MobileCLIP to project 2D similarity map`;
  }

  function hitTestConstellation(clientX, clientY) {
    const rect = constellationCanvas.getBoundingClientRect();
    const x = clientX - rect.left;
    const y = clientY - rect.top;
    const hitRadius = rect.width < 340 ? 22 : 28;
    let best = null;
    let bestDist = hitRadius;
    for (const node of state.constellationNodes) {
      const d = Math.hypot(node.x - x, node.y - y);
      if (d <= bestDist) {
        bestDist = d;
        best = node;
      }
    }
    return best;
  }

  function renderAll() {
    renderQueryPresets();
    renderTagPills();
    renderGridAndClusters();
    drawConstellation();
    updateDiagnostics();
  }

  // ── Lightbox Inspector Dialog ────────────────────────────────────────────────────────────────

  async function renderInspectorCanvas(photo) {
    if (!inspectorCanvas || !photo) return;
    const myRenderSeq = ++state.inspectorRenderSeq;
    try {
      const img = await loadHtmlImage(photo.srcUrl);
      if (myRenderSeq !== state.inspectorRenderSeq || state.inspectorPhotoId !== photo.id) return;

      const maxW = 560;
      const maxH = 420;
      const scale = Math.min(1, maxW / img.naturalWidth, maxH / img.naturalHeight);
      const w = Math.max(1, Math.round(img.naturalWidth * scale));
      const h = Math.max(1, Math.round(img.naturalHeight * scale));
      inspectorCanvas.width = w;
      inspectorCanvas.height = h;
      const ctx = inspectorCanvas.getContext("2d");
      if (!ctx) return;

      ctx.fillStyle = "rgb(255, 255, 255)";
      ctx.fillRect(0, 0, w, h);
      ctx.drawImage(img, 0, 0, w, h);

      if (state.inspectorShowBoxes && photo.detections.length) {
        ctx.font = "600 12px system-ui, sans-serif";
        photo.detections.forEach((det, idx) => {
          const x = det.box.xmin * w;
          const y = det.box.ymin * h;
          const bw = Math.max(2, (det.box.xmax - det.box.xmin) * w);
          const bh = Math.max(2, (det.box.ymax - det.box.ymin) * h);
          const col = boxColorCss(idx);
          const isSel = state.inspectorSelectedBox === idx;

          ctx.strokeStyle = col;
          ctx.lineWidth = isSel ? 3.5 : 2;
          ctx.strokeRect(x, y, bw, bh);

          const text = `${det.label} ${(det.score * 100).toFixed(0)}%`;
          const tw = ctx.measureText(text).width + 10;
          const ly = y >= 20 ? y - 19 : y + 2;
          ctx.fillStyle = col;
          ctx.fillRect(x, ly, Math.min(tw, w - x), 18);
          ctx.fillStyle = "rgb(255, 255, 255)";
          ctx.textBaseline = "middle";
          ctx.fillText(text, x + 5, ly + 9, Math.max(10, w - x - 8));
        });
      }
    } catch (err) {
      if (myRenderSeq !== state.inspectorRenderSeq || state.inspectorPhotoId !== photo.id) return;
      inspectorQueryScores.textContent = `Could not render inspector preview: ${
        String(err?.message || err)
      }`;
    }
  }

  function refreshOpenInspector({ redrawCanvas = false } = {}) {
    if (!inspectorDialog.open || !state.inspectorPhotoId) return;
    const photo = state.photos.find((p) => p.id === state.inspectorPhotoId);
    if (!photo) {
      inspectorDialog.close();
      return;
    }

    inspectorTitle.textContent = photo.title;
    if (inspectorDimsEl) {
      inspectorDimsEl.textContent = `${photo.width}×${photo.height} px`;
    }
    inspectorToggleBoxesBtn.hidden = photo.detections.length === 0;
    inspectorToggleBoxesBtn.setAttribute(
      "aria-pressed",
      state.inspectorShowBoxes ? "true" : "false",
    );
    inspectorToggleBoxesBtn.textContent = state.inspectorShowBoxes ? "Hide Boxes" : "Show Boxes";
    const canFindSimilar = Boolean(photo.dinoEmbedding || photo.clipEmbedding);
    const dinoSnap = dinoLoader?.getSnapshot?.() || null;
    const dinoBusy = Boolean(
      dinoSnap &&
        (dinoSnap.isBusy || dinoSnap.state === "downloading" || dinoSnap.state === "initialising"),
    );
    inspectorFindSimilarBtn.disabled = !canFindSimilar && dinoBusy;
    inspectorFindSimilarBtn.textContent = canFindSimilar
      ? "Find Visually Similar"
      : dinoBusy
      ? "Loading DINOv3…"
      : `Load DINOv3 & Find Similar (~${DINOV3_WASM_MB.toFixed(1)} MB)`;
    inspectorRemoveBtn.hidden = !photo.isCustom;

    if (state.activeQueryEmbedding && photo.clipEmbedding) {
      const rankList =
        rankByTextQuery(state.photos, state.activeQueryEmbedding, { logitScale: CLIP_LOGIT_SCALE })
          .ranked;
      const found = rankList.find((r) => r.photo.id === photo.id);
      inspectorQueryScores.textContent = found
        ? `Query "${state.query}": rank #${found.rank} · cosine ${
          found.cosine.toFixed(4)
        } · softmax ${found.matchPct.toFixed(1)}%`
        : "Not yet indexed by MobileCLIP-S0.";
    } else if (photo.clipEmbedding) {
      inspectorQueryScores.textContent =
        "MobileCLIP-S0 512-d vision vector indexed. Enter a search query above to score this photo.";
    } else {
      inspectorQueryScores.textContent =
        "Load Stage 1 (MobileCLIP-S0) to enable natural-language semantic scoring.";
    }

    const neighbors = getTopNeighbors(state.photos, photo.id, 3);
    if (neighbors.length) {
      const btns = neighbors.map((n) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "pv-neighbor-btn";
        const img = document.createElement("img");
        img.src = n.photo.thumbUrl || n.photo.srcUrl;
        img.alt = n.photo.title;
        const lbl = document.createElement("span");
        lbl.textContent = `${n.photo.title} (${(n.similarity * 100).toFixed(0)}%)`;
        btn.append(img, lbl);
        btn.addEventListener("click", () => openInspector(n.photo.id));
        return btn;
      });
      inspectorNeighborsEl.replaceChildren(...btns);
    } else {
      const msg = document.createElement("p");
      msg.className = "pv-muted-note";
      msg.textContent = "Index Stage 2 (DINOv3) across photos to inspect visual nearest neighbors.";
      inspectorNeighborsEl.replaceChildren(msg);
    }

    if (photo.detections.length) {
      const items = photo.detections.map((d, idx) => {
        const li = document.createElement("li");
        li.className = "pv-det-item";
        const name = document.createElement("span");
        name.textContent = d.label;
        const pct = document.createElement("span");
        pct.className = "pv-chip-count";
        pct.textContent = `${(d.score * 100).toFixed(1)}%`;
        li.append(name, pct);
        li.addEventListener("mouseenter", () => {
          state.inspectorSelectedBox = idx;
          void renderInspectorCanvas(photo);
        });
        return li;
      });
      inspectorDetList.replaceChildren(...items);
    } else {
      const li = document.createElement("li");
      li.className = "pv-muted-note";
      li.textContent = photo.dfineIndexed
        ? "No Objects365 detections above 25% confidence."
        : "Load Stage 3 (D-FINE Obj365) to auto-detect 365 object classes.";
      inspectorDetList.replaceChildren(li);
    }

    inspectorMetaEl.textContent = `${photo.width}×${photo.height} px · ${
      photo.isCustom ? "Local user photo (0 bytes uploaded)" : photo.attribution
    }`;
    if (redrawCanvas) void renderInspectorCanvas(photo);
  }

  function openInspector(photoId) {
    const photo = state.photos.find((p) => p.id === photoId);
    if (!photo) return;
    state.inspectorPhotoId = photo.id;
    state.inspectorSelectedBox = -1;
    if (!inspectorDialog.open) inspectorDialog.showModal();
    refreshOpenInspector({ redrawCanvas: true });
  }

  // ── Background Incremental Vault Indexing ────────────────────────────────────────────────────

  async function indexStage(stageName) {
    if (!state.ready[stageName] || state.indexing[stageName]) return;
    const myEpoch = state.stageEpoch[stageName];
    const myRunSeq = ++state.indexRunSeq[stageName];
    state.indexing[stageName] = true;

    const isUnindexed = (p) => {
      if (stageName === "clip") return !p.clipEmbedding;
      if (stageName === "dino") return !p.dinoEmbedding;
      if (stageName === "dfine") return !p.dfineIndexed;
      return false;
    };

    try {
      let processed = 0;
      while (state.ready[stageName] && state.stageEpoch[stageName] === myEpoch) {
        const remaining = state.photos.filter(isUnindexed);
        if (!remaining.length) break;
        const photo = remaining[0];
        processed += 1;
        const totalBatch = processed + remaining.length - 1;
        setInlineProgress((processed - 1) / Math.max(1, totalBatch));
        setStatus(
          `Indexing ${stageName.toUpperCase()} (${processed}/${totalBatch}): ${photo.title}…`,
          "",
          { preserveError: true },
        );
        const prep = await ensurePhotoRgb(photo);
        if (!state.ready[stageName] || state.stageEpoch[stageName] !== myEpoch) return;
        if (!state.photos.includes(photo)) continue;

        const rgbCopy = new Uint8ClampedArray(prep.rgb);
        if (stageName === "clip") {
          const res = await clipClient.request(
            "embed-image",
            { rgb: rgbCopy, width: prep.width, height: prep.height },
            [rgbCopy.buffer],
          );
          if (state.stageEpoch.clip !== myEpoch) return;
          if (!state.photos.includes(photo)) continue;
          photo.clipEmbedding = res.embedding;
          photo.clipMs = res.visionMs;
        } else if (stageName === "dino") {
          const res = await dinoClient.request(
            "extract",
            { rgb: rgbCopy, width: prep.width, height: prep.height, includePatches: false },
            [rgbCopy.buffer],
          );
          if (state.stageEpoch.dino !== myEpoch) return;
          if (!state.photos.includes(photo)) continue;
          photo.dinoEmbedding = res.clsUnit;
          photo.dinoMs = res.ms;
        } else if (stageName === "dfine") {
          const res = await dfineClient.request(
            "detect",
            { rgb: rgbCopy, width: prep.width, height: prep.height, threshold: DFINE_FLOOR },
            [rgbCopy.buffer],
          );
          if (state.stageEpoch.dfine !== myEpoch) return;
          if (!state.photos.includes(photo)) continue;
          photo.detections = normalizeDetections(
            res.detections,
            res.width || prep.width,
            res.height || prep.height,
            {
              minScore: DFINE_FLOOR,
            },
          );
          photo.dfineIndexed = true;
          photo.dfineMs = res.ms;
        }

        setInlineProgress(processed / Math.max(1, totalBatch));
        renderAll();
        if (inspectorDialog.open && state.inspectorPhotoId) {
          const redrawCanvas = stageName === "dfine" && state.inspectorPhotoId === photo.id;
          refreshOpenInspector({ redrawCanvas });
        }
        await yieldToMain();
      }

      if (processed > 0 && state.stageEpoch[stageName] === myEpoch) {
        if (stageName === "dino" && state.pendingSimilarAnchorId) {
          const anchorId = state.pendingSimilarAnchorId;
          state.pendingSimilarAnchorId = null;
          findSimilarToPhoto(anchorId);
        } else if (stageName === "clip" && state.query.trim() && !state.similarAnchorId) {
          await runNaturalSearch(state.query);
        } else {
          const indexedTotal = state.photos.filter((p) => !isUnindexed(p)).length;
          setStatus(
            `Indexed ${indexedTotal}/${state.photos.length} vault photos (${stageName.toUpperCase()} ready).`,
            "ok",
            { preserveError: true },
          );
        }
      }
    } catch (err) {
      if (isDisposedError(err)) return;
      setStatus(`${stageName.toUpperCase()} indexing error: ${String(err?.message || err)}`, "err");
    } finally {
      if (state.indexRunSeq[stageName] === myRunSeq) {
        state.indexing[stageName] = false;
      }
      updateDiagnostics();
    }
  }

  function triggerPendingIndexing() {
    if (state.ready.clip) void indexStage("clip");
    if (state.ready.dino) void indexStage("dino");
    if (state.ready.dfine) void indexStage("dfine");
  }

  // ── Natural-Language Search & Visual Similarity ──────────────────────────────────────────────

  async function runNaturalSearch(rawQuery) {
    const mySearchSeq = ++state.searchSeq;
    const q = String(rawQuery || "").trim();
    state.query = q;
    state.similarAnchorId = null;

    if (!q) {
      state.activeQueryEmbedding = null;
      state.lastQueryEncodeMs = null;
      renderAll();
      setStatus("Cleared search query — showing all vault photos.");
      return;
    }

    if (!state.ready.clip) {
      renderAll();
      setStatus("Load Stage 1 (MobileCLIP-S0) above to run natural-language search.");
      return;
    }

    const cacheKey = q.toLowerCase();
    try {
      if (queryEmbeddingCache.has(cacheKey)) {
        state.activeQueryEmbedding = queryEmbeddingCache.get(cacheKey);
        state.lastQueryEncodeMs = 0;
      } else {
        setStatus(`Encoding search query "${q}"…`);
        const res = await clipClient.request("embed-text", { queries: [q] });
        if (mySearchSeq !== state.searchSeq || state.query.trim().toLowerCase() !== cacheKey) {
          return;
        }
        queryEmbeddingCache.set(cacheKey, res.embeddings);
        state.activeQueryEmbedding = res.embeddings;
        state.lastQueryEncodeMs = res.textMs;
      }
      if (state.mode === "duplicates") state.mode = "grid";
      renderAll();
      const ranked = getRankedResults();
      const top = ranked.items[0];
      setStatus(
        top
          ? `Ranked ${ranked.items.length} photos for "${q}" (top match: ${top.photo.title}${
            top.matchPct != null ? ` · ${top.matchPct.toFixed(0)}%` : ""
          }).`
          : `No photos matched "${q}".`,
        "ok",
      );
    } catch (err) {
      if (isDisposedError(err) || mySearchSeq !== state.searchSeq) return;
      setStatus(`Search failed: ${String(err?.message || err)}`, "err");
    }
  }

  function findSimilarToPhoto(photoId) {
    const photo = state.photos.find((p) => p.id === photoId);
    if (!photo) return;
    if (!photo.dinoEmbedding && !photo.clipEmbedding) {
      setStatus(
        "Load Stage 2 (DINOv3) or Stage 1 (MobileCLIP) first to find visually similar photos.",
      );
      return;
    }
    state.searchSeq += 1;
    state.similarAnchorId = photoId;
    state.selectedPhotoId = photoId;
    if (state.mode === "duplicates") state.mode = "grid";
    renderAll();
    setStatus(`Ranked vault by visual similarity to "${photo.title}".`, "ok");
  }

  // ── Local Photo Ingestion (Files, Folders, Drag-Drop, Paste, Camera) ─────────────────────────

  async function ingestImageFiles(fileList, sourceLabel = "Added photo") {
    const files = [...(fileList || [])].filter((f) => {
      if (!f) return false;
      if (f.type && f.type.startsWith("image/")) return true;
      return /\.(png|jpe?g|webp|avif|gif|bmp)$/i.test(f.name || "");
    });
    if (!files.length) {
      setStatus("No supported image files found (PNG, JPEG, WebP, AVIF, GIF).", "err");
      return;
    }

    let addedCount = 0;
    let failedCount = 0;
    let lastPhoto = null;
    for (const file of files) {
      const objUrl = URL.createObjectURL(file);
      blobUrls.add(objUrl);
      try {
        const img = await loadHtmlImage(objUrl);
        const prep = imageToBoundedRgb(img, WORK_MAX_EDGE);
        const cleanName = (file.name || `photo-${state.nextUserSeq}`).replace(/\.[^.]+$/, "");
        const id = `user-${state.nextUserSeq++}`;
        const photo = {
          id,
          title: cleanName || id,
          fileName: file.name || `${id}.png`,
          srcUrl: objUrl,
          thumbUrl: objUrl,
          width: prep.naturalWidth,
          height: prep.naturalHeight,
          alt: `${sourceLabel}: ${cleanName}`,
          attribution: `${sourceLabel} — processed 100% locally in your browser`,
          license: "User-Local",
          depictsPeople: false,
          isCustom: true,
          rgbCache: { rgb: prep.rgb, width: prep.width, height: prep.height },
          clipEmbedding: null,
          dinoEmbedding: null,
          detections: [],
          dfineIndexed: false,
          clipMs: null,
          dinoMs: null,
          dfineMs: null,
        };
        state.photos.unshift(photo);
        state.selectedPhotoId = photo.id;
        lastPhoto = photo;
        addedCount += 1;
      } catch {
        failedCount += 1;
        blobUrls.delete(objUrl);
        URL.revokeObjectURL(objUrl);
      }
      await yieldToMain();
    }

    if (addedCount > 0 && lastPhoto) {
      renderAll();
      if (failedCount > 0) {
        setStatus(
          `Added ${addedCount} local photo(s) to the vault (${failedCount} file(s) failed to decode).`,
          "err",
        );
      } else {
        setStatus(`Added ${addedCount} local photo(s) to the vault (0 bytes uploaded).`, "ok");
      }
      triggerPendingIndexing();
    } else {
      setStatus("Could not decode the selected image file(s).", "err");
    }
  }

  // ── Exports (JSON, Formula-Safe CSV, Contact Sheet PNG) ──────────────────────────────────────

  function triggerBlobDownload(blob, filename) {
    const url = URL.createObjectURL(blob);
    blobUrls.add(url);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => {
      blobUrls.delete(url);
      URL.revokeObjectURL(url);
    }, 30_000);
  }

  function exportJson() {
    try {
      const json = formatVaultIndexJson(state.photos, {
        query: state.query || null,
        tagFilter: state.tagFilter,
        similarAnchorId: state.similarAnchorId,
        dupThreshold: state.dupThreshold,
      });
      const token = sanitizeFileToken(state.query || state.tagFilter || "all");
      triggerBlobDownload(
        new Blob([json], { type: "application/json" }),
        `photo-vault-index-${token}.json`,
      );
      setExportStatus(`Exported JSON index (${state.photos.length} photos).`, "ok");
    } catch (err) {
      setExportStatus(`JSON export failed: ${String(err?.message || err)}`, "err");
    }
  }

  function exportCsv() {
    try {
      const ranked = getRankedResults();
      const csv = formatVaultCatalogCsv(ranked.items, { dupThreshold: state.dupThreshold });
      const token = sanitizeFileToken(state.query || state.tagFilter || "all");
      triggerBlobDownload(
        new Blob([csv], { type: "text/csv;charset=utf-8" }),
        `photo-vault-catalog-${token}.csv`,
      );
      setExportStatus(`Exported formula-safe CSV (${ranked.items.length} rows).`, "ok");
    } catch (err) {
      setExportStatus(`CSV export failed: ${String(err?.message || err)}`, "err");
    }
  }

  async function exportContactSheetPng() {
    try {
      const ranked = getRankedResults();
      const items = ranked.items.slice(0, 16);
      const layout = computeContactSheetLayout(items.length);
      const canvas = document.createElement("canvas");
      canvas.width = layout.width;
      canvas.height = layout.height;
      const ctx = canvas.getContext("2d");
      if (!ctx) throw new Error("2D canvas unavailable.");

      const pal = readThemePalette();
      ctx.fillStyle = pal.bg;
      ctx.fillRect(0, 0, layout.width, layout.height);

      ctx.fillStyle = pal.color;
      ctx.font = "600 20px Georgia, serif";
      ctx.fillText("Smart Photo Vault — Contact Sheet", 24, 34);
      ctx.fillStyle = pal.muted;
      ctx.font = "12px ui-monospace, monospace";
      const sub = state.similarAnchorId
        ? `Similar to: ${ranked.anchor?.title || state.similarAnchorId}`
        : (state.query ? `Query: "${state.query}"` : "All Vault Photos");
      ctx.fillText(`${sub} · ${items.length} photos · 100% local (0 bytes uploaded)`, 24, 54);

      for (let i = 0; i < items.length; i++) {
        const item = items[i];
        const slot = layout.slots[i];
        const p = item.photo;
        ctx.fillStyle = pal.raised;
        ctx.strokeStyle = pal.border;
        ctx.lineWidth = 1;
        ctx.fillRect(slot.x, slot.y, slot.thumbW, slot.thumbH + slot.captionH);
        ctx.strokeRect(slot.x, slot.y, slot.thumbW, slot.thumbH + slot.captionH);

        try {
          const img = await loadHtmlImage(p.thumbUrl || p.srcUrl);
          ctx.save();
          ctx.beginPath();
          ctx.rect(slot.x, slot.y, slot.thumbW, slot.thumbH);
          ctx.clip();
          drawCoverImage(ctx, img, slot.x, slot.y, slot.thumbW, slot.thumbH);
          ctx.restore();
        } catch {
          ctx.fillStyle = pal.secondary;
          ctx.fillRect(slot.x, slot.y, slot.thumbW, slot.thumbH);
        }

        ctx.fillStyle = pal.color;
        ctx.font = "600 13px system-ui, sans-serif";
        const scoreStr = item.matchPct != null
          ? ` · ${item.matchPct.toFixed(0)}%`
          : (item.similarity != null && !item.isAnchor
            ? ` · ${(item.similarity * 100).toFixed(0)}% sim`
            : "");
        ctx.fillText(
          `#${item.rank} ${p.title}${scoreStr}`,
          slot.x + 8,
          slot.y + slot.thumbH + 20,
          slot.thumbW - 16,
        );

        ctx.fillStyle = pal.muted;
        ctx.font = "11px ui-monospace, monospace";
        const tagsStr = [...new Set(p.detections.map((d) => d.label))].slice(0, 3).join(", ") ||
          `${p.width}×${p.height}`;
        ctx.fillText(tagsStr, slot.x + 8, slot.y + slot.thumbH + 39, slot.thumbW - 16);
      }

      const blob = await new Promise((resolve, reject) => {
        canvas.toBlob(
          (b) => (b ? resolve(b) : reject(new Error("PNG encoding returned null"))),
          "image/png",
        );
      });
      const token = sanitizeFileToken(state.query || state.tagFilter || "all");
      triggerBlobDownload(blob, `photo-vault-contact-sheet-${token}.png`);
      setExportStatus(`Exported Contact Sheet PNG (${layout.width}×${layout.height} px).`, "ok");
    } catch (err) {
      setExportStatus(`PNG export failed: ${String(err?.message || err)}`, "err");
    }
  }

  // ── UI Event Wiring ──────────────────────────────────────────────────────────────────────────

  let searchTimer = null;
  async function startSearchModelAndRun(rawQuery) {
    const q = String(rawQuery || "").trim();
    state.query = q;
    state.similarAnchorId = null;
    if (state.ready.clip) {
      await runNaturalSearch(q);
      return;
    }
    setInlineProgress(null, { indeterminate: true });
    setStatus(
      q
        ? `Downloading MobileCLIP-S0 (~${CLIP_SIZE_MB} MB) to search "${q}" on-device…`
        : `Downloading MobileCLIP-S0 (~${CLIP_SIZE_MB} MB) to index your local photo vault…`,
    );
    await waitForSettledCheck(clipLoader);
    if (!state.ready.clip && clipLoader?.triggerPrimaryAction) {
      await clipLoader.triggerPrimaryAction();
    } else if (state.ready.clip) {
      await runNaturalSearch(q);
    }
  }

  async function startFullVaultPack() {
    const q = String(searchInput.value || "").trim();
    if (q) state.query = q;
    setInlineProgress(null, { indeterminate: true });
    setStatus(`Starting Local Vision Pack (~${TOTAL_PACK_MB.toFixed(1)} MB) on-device…`);
    if (packController) {
      await waitForSettledCheck(packController);
      await packController.triggerPrimaryAction();
    } else {
      for (const ldr of [clipLoader, dinoLoader, dfineLoader]) {
        if (!ldr) continue;
        await waitForSettledCheck(ldr);
        await ldr.triggerPrimaryAction?.();
      }
    }
  }

  searchForm.addEventListener("submit", (e) => {
    e.preventDefault();
    clearTimeout(searchTimer);
    void startSearchModelAndRun(searchInput.value);
  });
  searchInput.addEventListener("input", () => {
    clearTimeout(searchTimer);
    if (!state.ready.clip) return;
    searchTimer = setTimeout(() => {
      void runNaturalSearch(searchInput.value);
    }, 180);
  });
  clearSearchBtn.addEventListener("click", () => {
    clearTimeout(searchTimer);
    state.searchSeq += 1;
    searchInput.value = "";
    void runNaturalSearch("");
  });
  if (enablePackBtn) {
    enablePackBtn.addEventListener("click", () => {
      void startFullVaultPack();
    });
  }
  clearFilterBtn.addEventListener("click", () => {
    state.searchSeq += 1;
    state.query = "";
    searchInput.value = "";
    state.activeQueryEmbedding = null;
    state.similarAnchorId = null;
    state.tagFilter = null;
    renderAll();
    setStatus("Showing all vault photos.");
  });

  for (const btn of modeButtons) {
    btn.addEventListener("click", () => {
      state.mode = btn.dataset.vaultMode;
      renderAll();
    });
  }

  dupThreshRange.addEventListener("input", () => {
    state.dupThreshold = clamp(dupThreshRange.value, 0.35, 0.95, DEFAULT_DUP_THRESHOLD);
    dupThreshOut.textContent = state.dupThreshold.toFixed(2);
    renderGridAndClusters();
    drawConstellation();
  });

  addPhotosInput.addEventListener("change", () => {
    setDropHover(false);
    const files = addPhotosInput.files;
    if (files?.length) void ingestImageFiles(files, "Added photo");
    addPhotosInput.value = "";
  });
  addFolderInput.addEventListener("change", () => {
    setDropHover(false);
    const files = addFolderInput.files;
    if (files?.length) void ingestImageFiles(files, "Folder import");
    addFolderInput.value = "";
  });

  reindexBtn.addEventListener("click", () => triggerPendingIndexing());

  // Drag-and-drop without stopPropagation so .mie-drop-overlay dismisses cleanly
  const setDropHover = (on) => {
    if (on) {
      commandDeck.dataset.dropHover = "true";
      workspaceFrame.dataset.dropHover = "true";
    } else {
      delete commandDeck.dataset.dropHover;
      delete workspaceFrame.dataset.dropHover;
    }
  };
  window.addEventListener("dragover", (e) => {
    if (!e.dataTransfer?.types?.includes("Files")) return;
    e.preventDefault();
    setDropHover(true);
  });
  window.addEventListener("dragleave", (e) => {
    if (e.relatedTarget == null) setDropHover(false);
  });
  window.addEventListener("dragend", () => setDropHover(false));
  window.addEventListener("drop", () => setDropHover(false), { capture: true });
  window.addEventListener("drop", (e) => {
    if (!e.dataTransfer?.files?.length) {
      setDropHover(false);
      return;
    }
    e.preventDefault();
    setDropHover(false);
    void ingestImageFiles(e.dataTransfer.files, "Dropped photo");
  });

  window.addEventListener("paste", (e) => {
    if (e.defaultPrevented) return;
    const files = [];
    for (const item of e.clipboardData?.items || []) {
      if (item.type.startsWith("image/")) {
        const f = item.getAsFile();
        if (f) files.push(f);
      }
    }
    if (!files.length) return;
    e.preventDefault();
    void ingestImageFiles(files, "Pasted photo");
  });

  if ("launchQueue" in window && typeof window.launchQueue?.setConsumer === "function") {
    window.launchQueue.setConsumer(async (params) => {
      const handles = params?.files || [];
      if (!handles.length) return;
      try {
        const files = await Promise.all(handles.map((h) => h.getFile()));
        void ingestImageFiles(files, "Opened photo");
      } catch (err) {
        setStatus(`Could not open launched file(s): ${String(err?.message || err)}`, "err");
      }
    });
  }

  // Constellation canvas interactions
  constellationCanvas.addEventListener("pointermove", (e) => {
    const hit = hitTestConstellation(e.clientX, e.clientY);
    const nextHover = hit ? hit.photo.id : null;
    if (nextHover !== state.hoveredNodeId) {
      state.hoveredNodeId = nextHover;
      drawConstellation();
    }
  });
  constellationCanvas.addEventListener("pointerleave", () => {
    if (state.hoveredNodeId != null) {
      state.hoveredNodeId = null;
      drawConstellation();
    }
  });
  constellationCanvas.addEventListener("click", (e) => {
    const hit = hitTestConstellation(e.clientX, e.clientY);
    if (!hit) return;
    state.selectedPhotoId = hit.photo.id;
    renderGridAndClusters();
    drawConstellation();
    openInspector(hit.photo.id);
  });
  constellationCanvas.addEventListener("keydown", (e) => {
    if (!state.photos.length) return;
    const idx = Math.max(0, state.photos.findIndex((p) => p.id === state.selectedPhotoId));
    if (e.key === "ArrowRight" || e.key === "ArrowDown") {
      e.preventDefault();
      const next = state.photos[(idx + 1) % state.photos.length];
      state.selectedPhotoId = next.id;
      renderGridAndClusters();
      drawConstellation();
    } else if (e.key === "ArrowLeft" || e.key === "ArrowUp") {
      e.preventDefault();
      const prev = state.photos[(idx - 1 + state.photos.length) % state.photos.length];
      state.selectedPhotoId = prev.id;
      renderGridAndClusters();
      drawConstellation();
    } else if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      if (state.selectedPhotoId) openInspector(state.selectedPhotoId);
    }
  });

  // Inspector controls
  inspectorToggleBoxesBtn.addEventListener("click", () => {
    state.inspectorShowBoxes = !state.inspectorShowBoxes;
    inspectorToggleBoxesBtn.setAttribute(
      "aria-pressed",
      state.inspectorShowBoxes ? "true" : "false",
    );
    inspectorToggleBoxesBtn.textContent = state.inspectorShowBoxes ? "Hide Boxes" : "Show Boxes";
    const p = state.photos.find((x) => x.id === state.inspectorPhotoId);
    if (p) void renderInspectorCanvas(p);
  });
  inspectorFindSimilarBtn.addEventListener("click", () => {
    const id = state.inspectorPhotoId;
    if (!id) return;
    const photo = state.photos.find((p) => p.id === id);
    if (photo && (photo.dinoEmbedding || photo.clipEmbedding)) {
      inspectorDialog.close();
      findSimilarToPhoto(id);
      return;
    }
    state.pendingSimilarAnchorId = id;
    inspectorDialog.close();
    setInlineProgress(null, { indeterminate: true });
    setStatus(
      `Downloading DINOv3 ViT-S/16 (~${DINOV3_WASM_MB.toFixed(1)} MB) to rank photos similar to "${
        photo?.title || id
      }"…`,
    );
    void (async () => {
      await waitForSettledCheck(dinoLoader);
      await dinoLoader?.triggerPrimaryAction?.();
    })();
  });
  inspectorRemoveBtn.addEventListener("click", () => {
    const id = state.inspectorPhotoId;
    const idx = state.photos.findIndex((p) => p.id === id && p.isCustom);
    if (idx < 0) return;
    const [removed] = state.photos.splice(idx, 1);
    thumbImgCache.delete(removed.id);
    if (blobUrls.has(removed.srcUrl)) {
      blobUrls.delete(removed.srcUrl);
      URL.revokeObjectURL(removed.srcUrl);
    }
    if (state.similarAnchorId === id) state.similarAnchorId = null;
    if (state.selectedPhotoId === id) state.selectedPhotoId = state.photos[0]?.id || null;
    inspectorDialog.close();
    renderAll();
    setStatus(`Removed "${removed.title}" from the vault.`);
  });
  inspectorCloseBtn.addEventListener("click", () => inspectorDialog.close());
  inspectorDialog.addEventListener("close", () => {
    state.inspectorRenderSeq += 1;
    state.inspectorPhotoId = null;
    state.inspectorSelectedBox = -1;
  });

  // Camera capture dialog
  const camGuard = createCamGuard();
  let facing = "environment";
  function syncCamUi(active) {
    $("cameraSnapBtn").disabled = !active;
    $("cameraFlipBtn").disabled = !active;
    $("cameraStopBtn").disabled = !active;
  }
  async function startCamera() {
    cameraAlert.hidden = true;
    cameraStatusEl.textContent = "Requesting camera…";
    try {
      const res = await camGuard.start(cameraVideo, {
        video: { facingMode: { ideal: facing }, width: { ideal: 1280 }, height: { ideal: 960 } },
        audio: false,
      });
      if (res.aborted) return;
      syncCamUi(true);
      cameraStatusEl.textContent = "Camera live — frames stay in this tab.";
    } catch (err) {
      syncCamUi(false);
      cameraAlert.hidden = false;
      cameraAlert.textContent = classifyCameraError(err);
      cameraStatusEl.textContent = "";
    }
  }
  function stopCamera() {
    camGuard.stop();
    syncCamUi(false);
    cameraStatusEl.textContent = "Camera stopped.";
  }
  cameraOpenBtn.addEventListener("click", () => {
    cameraAlert.hidden = true;
    cameraStatusEl.textContent = "Your camera is only used after you press Enable Camera.";
    syncCamUi(false);
    cameraDialog.showModal();
  });
  $("cameraStartBtn").addEventListener("click", () => void startCamera());
  $("cameraFlipBtn").addEventListener("click", () => {
    facing = facing === "environment" ? "user" : "environment";
    void startCamera();
  });
  $("cameraStopBtn").addEventListener("click", stopCamera);
  $("cameraSnapBtn").addEventListener("click", async () => {
    const vw = cameraVideo.videoWidth;
    const vh = cameraVideo.videoHeight;
    if (!vw || !vh) {
      cameraAlert.hidden = false;
      cameraAlert.textContent = "Camera has not produced a frame yet — wait a moment and retry.";
      return;
    }
    const { width, height } = computeBoundedDimensions(vw, vh, WORK_MAX_EDGE);
    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.drawImage(cameraVideo, 0, 0, width, height);
    const blob = await new Promise((r) => canvas.toBlob(r, "image/jpeg", 0.92));
    stopCamera();
    cameraDialog.close();
    if (blob) {
      const file = new File([blob], `camera-capture-${state.nextUserSeq}.jpg`, {
        type: "image/jpeg",
      });
      await ingestImageFiles([file], "Camera capture");
    }
  });
  $("cameraCloseBtn").addEventListener("click", () => cameraDialog.close());
  cameraDialog.addEventListener("close", () => {
    camGuard.stop();
    syncCamUi(false);
  });

  // Export buttons
  exportJsonBtn.addEventListener("click", exportJson);
  exportCsvBtn.addEventListener("click", exportCsv);
  exportPngBtn.addEventListener("click", () => void exportContactSheetPng());

  // ── Shared createModelLoader Slots + Workflow Model Pack Bar ─────────────────────────────────

  clipLoader = createModelLoader({
    mount: $("loader-clip"),
    group: false,
    label: "Stage 1 · MobileCLIP-S0 Search",
    model: {
      modelId: "Xenova/mobileclip_s0",
      runtime: "transformers.js",
      dtype: "fp16/q8",
      sizeMB: CLIP_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => clipClient.load(onProgress, { loadId: Date.now() }),
    onReady: (info) => {
      state.ready.clip = true;
      state.stageInfo.clip = info;
      updateDiagnostics();
      void indexStage("clip");
    },
    onError: (err) => {
      if (isDisposedError(err)) return;
      state.ready.clip = false;
      updateDiagnostics();
      setStatus(`MobileCLIP-S0 load failed: ${String(err?.message || err)}`, "err");
    },
    dispose: () => {
      state.stageEpoch.clip += 1;
      state.indexing.clip = false;
      state.ready.clip = false;
      clipClient.dispose("MobileCLIP-S0 released from memory");
    },
    onDispose: () => {
      state.stageEpoch.clip += 1;
      state.indexing.clip = false;
      state.ready.clip = false;
      state.stageInfo.clip = null;
      updateDiagnostics();
      setStatus(
        "MobileCLIP-S0 released from memory — cached weights and indexed vectors stay ready.",
      );
    },
  });

  dinoLoader = createModelLoader({
    mount: $("loader-dino"),
    group: false,
    label: "Stage 2 · DINOv3 ViT-S/16 Similarity",
    model: {
      modelId: "onnx-community/dinov3-vits16-pretrain-lvd1689m-ONNX",
      runtime: "transformers.js",
      dtype: DINOV3_DTYPE,
      sizeMB: DINOV3_WASM_MB,
    },
    load: (onProgress) => dinoClient.load(onProgress, { backend: "auto", loadId: Date.now() }),
    onReady: (info) => {
      state.ready.dino = true;
      state.stageInfo.dino = info;
      updateDiagnostics();
      void indexStage("dino");
    },
    onError: (err) => {
      if (isDisposedError(err)) return;
      state.ready.dino = false;
      updateDiagnostics();
      setStatus(`DINOv3 ViT-S/16 load failed: ${String(err?.message || err)}`, "err");
    },
    dispose: () => {
      state.stageEpoch.dino += 1;
      state.indexing.dino = false;
      state.ready.dino = false;
      dinoClient.dispose("DINOv3 ViT-S/16 released from memory");
    },
    onDispose: () => {
      state.stageEpoch.dino += 1;
      state.indexing.dino = false;
      state.ready.dino = false;
      state.stageInfo.dino = null;
      updateDiagnostics();
      setStatus(
        "DINOv3 ViT-S/16 released from memory — similarity map and clusters stay interactive.",
      );
    },
  });

  dfineLoader = createModelLoader({
    mount: $("loader-dfine"),
    group: false,
    label: "Stage 3 · D-FINE Obj365 Auto-Tagger",
    model: {
      modelId: "onnx-community/dfine_s_obj365-ONNX",
      runtime: "transformers.js",
      dtype: DFINE_DTYPE,
      sizeMB: DFINE_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => dfineClient.load(onProgress, { dtype: DFINE_DTYPE, loadId: Date.now() }),
    onReady: (info) => {
      state.ready.dfine = true;
      state.stageInfo.dfine = info;
      updateDiagnostics();
      void indexStage("dfine");
    },
    onError: (err) => {
      if (isDisposedError(err)) return;
      state.ready.dfine = false;
      updateDiagnostics();
      setStatus(`D-FINE Obj365 load failed: ${String(err?.message || err)}`, "err");
    },
    dispose: () => {
      state.stageEpoch.dfine += 1;
      state.indexing.dfine = false;
      state.ready.dfine = false;
      dfineClient.dispose("D-FINE Obj365 released from memory");
    },
    onDispose: () => {
      state.stageEpoch.dfine += 1;
      state.indexing.dfine = false;
      state.ready.dfine = false;
      state.stageInfo.dfine = null;
      updateDiagnostics();
      setStatus("D-FINE Obj365 released from memory — detected object tags stay searchable.");
    },
  });

  const packMount = document.querySelector("[data-model-pack]");
  packController = createModelPack
    ? createModelPack({
      mount: packMount,
      loaders: [clipLoader, dinoLoader, dfineLoader],
      tuckIndividual: true,
      title: "Local Vision Pack (~99.3 MB)",
      description:
        "MobileCLIP-S0 (text search), Meta DINOv3 ViT-S/16 (visual similarity & map), and D-FINE Obj365 (365-class object tags) in shared browser cache.",
    })
    : null;

  const onLoaderChange = () => {
    syncVaultActionButtons();
    if (inspectorDialog.open) refreshOpenInspector();
  };
  const unsubLoaders = [
    clipLoader?.subscribe?.(onLoaderChange),
    dinoLoader?.subscribe?.(onLoaderChange),
    dfineLoader?.subscribe?.(onLoaderChange),
    packController?.subscribe?.(onLoaderChange),
  ].filter((fn) => typeof fn === "function");

  // Responsive canvas & theme redraw listeners
  const resizeObserver = typeof ResizeObserver === "function"
    ? new ResizeObserver(() => drawConstellation())
    : null;
  resizeObserver?.observe(constellationCanvas);

  const darkMq = window.matchMedia?.("(prefers-color-scheme: dark)") || null;
  const onThemeChange = () => drawConstellation();
  darkMq?.addEventListener?.("change", onThemeChange);

  // Teardown on pagehide + clean bfcache restore
  window.addEventListener("pagehide", () => {
    clearTimeout(searchTimer);
    for (const unsub of unsubLoaders) unsub();
    camGuard.destroy();
    resizeObserver?.disconnect();
    darkMq?.removeEventListener?.("change", onThemeChange);
    studioBarCtrl?.destroy?.();
    for (const u of blobUrls) URL.revokeObjectURL(u);
    blobUrls.clear();
    clipClient.dispose("Page unloading");
    dinoClient.dispose("Page unloading");
    dfineClient.dispose("Page unloading");
  });
  window.addEventListener("pageshow", (e) => {
    if (e.persisted) location.reload();
  });

  // Boot
  renderAll();

  return {
    state,
    clients: { clip: clipClient, dino: dinoClient, dfine: dfineClient },
    loaders: { clip: clipLoader, dino: dinoLoader, dfine: dfineLoader },
    packController,
    runNaturalSearch,
    findSimilarToPhoto,
    openInspector,
    ingestImageFiles,
  };
}
