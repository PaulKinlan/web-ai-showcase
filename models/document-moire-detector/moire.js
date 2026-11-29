// Document Moiré Detector ViT — lifecycle-safe Web Worker clients + canvas/DOM helpers
// shared by all 5 routes:
//   MoireEngine       → ./worker.js (local @huggingface/transformers@4.3.0 · 22.44 MB WASM q8, FIFO classify)
//   PpOcrStageClient  → ../pp-ocrv5-mobile/worker.js (21.5 MB WASM fp32 DBNet + CTC OCR)
//   createCamGuard()  → _startGen abort + play() try/catch + pagehide track cleanup
//
// DOM-only node construction (zero .innerHTML), zero raw hex colours (design tokens read from CSS).

import {
  analyzeMoireClassification,
  applyScanlinesToRgba,
  applySyntheticMoireToRgba,
  clamp,
  computeBoundedDimensions,
  DEVICE,
  DTYPE,
  formatPct,
  getDtypeOption,
  INPUT_SIZE,
  MAX_PREP_EDGE,
  NUM_CLASSES,
  PATCH_GRID,
  PPOCR_SIZE_MB,
  Q8_SIZE_MB,
  validateImageDimensions,
} from "./moire-core.mjs";

const MOIRE_WORKER_URL = new URL("./worker.js", import.meta.url);
const PPOCR_WORKER_URL = new URL("../pp-ocrv5-mobile/worker.js", import.meta.url);

function makeDisposeError(reason) {
  const err = new Error(reason);
  err.isDisposed = true;
  return err;
}

// ── Shared FIFO worker-client base ───────────────────────────────────────────

class FifoWorkerClient {
  constructor({ workerFactory = null, url, name }) {
    this._workerFactory = workerFactory;
    this._url = url;
    this._name = name;
    this.worker = null;
    this.ready = false;
    this.onProgress = null;
    this._loadId = 0;
    this._activeLoadId = null;
    this._loadWaiters = [];
    this._pending = new Map();
    this._queue = [];
    this._inFlight = null;
    this._id = 0;
  }

  _ensureWorker() {
    if (this.worker) return this.worker;
    const worker = this._workerFactory
      ? this._workerFactory(this._url)
      : new Worker(this._url, { type: "module" });
    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };
    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || `${this._name} worker crashed or failed to start`));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error(`${this._name} worker sent an unreadable message`));
    });
    this.worker = worker;
    return worker;
  }

  _teardownWorker(err, { sendDispose = false } = {}) {
    this.ready = false;
    this._activeLoadId = null;
    const w = this.worker;
    this.worker = null;
    if (w) {
      if (sendDispose) {
        try {
          w.postMessage({ type: "dispose" });
        } catch { /* ignore */ }
      }
      try {
        w.terminate();
      } catch { /* ignore */ }
    }
    const loadWaiters = this._loadWaiters;
    this._loadWaiters = [];
    for (const lw of loadWaiters) lw.reject(err);
    const pending = [...this._pending.values()];
    this._pending.clear();
    this._inFlight = null;
    for (const p of pending) p.reject(err);
    const queued = this._queue;
    this._queue = [];
    for (const q of queued) {
      try {
        q.payload?.bitmap?.close?.();
      } catch { /* ignore */ }
      q.reject(err);
    }
  }

  _pumpQueue() {
    while (this._inFlight == null && this._queue.length && this.worker && this.ready) {
      const job = this._queue.shift();
      this._inFlight = job.id;
      this._pending.set(job.id, job);
      try {
        if (job.transfer?.length) this.worker.postMessage(job.payload, job.transfer);
        else this.worker.postMessage(job.payload);
        return;
      } catch (err) {
        this._pending.delete(job.id);
        if (this._inFlight === job.id) this._inFlight = null;
        job.reject(err instanceof Error ? err : new Error(String(err)));
      }
    }
  }

  _settle(id, fn) {
    const job = this._pending.get(id);
    if (!job) return;
    this._pending.delete(id);
    if (this._inFlight === id) this._inFlight = null;
    fn(job);
    this._pumpQueue();
  }

  _resolveReady(info) {
    this.ready = true;
    this._activeLoadId = null;
    const waiters = this._loadWaiters;
    this._loadWaiters = [];
    for (const w of waiters) w.resolve(info);
    this._pumpQueue();
  }

  _handleError(msg) {
    if (
      msg.id == null &&
      msg.loadId != null &&
      this._activeLoadId != null &&
      msg.loadId !== this._activeLoadId
    ) {
      return;
    }
    const err = new Error(msg.message || `${this._name} worker error`);
    if (msg.id != null) {
      this._settle(msg.id, (job) => job.reject(err));
    } else if (!this.ready || this._loadWaiters.length > 0) {
      this._teardownWorker(err);
    } else {
      const firstKey = this._pending.keys().next().value;
      if (firstKey != null) this._settle(firstKey, (job) => job.reject(err));
    }
  }

  load(onProgress, extra = {}, { forceReload = false } = {}) {
    if (onProgress) this.onProgress = onProgress;
    if (!forceReload && this.ready && this.worker) return Promise.resolve(this._info());
    if (forceReload) this.ready = false;
    const worker = this._ensureWorker();
    if (!forceReload && this._loadWaiters.length > 0) {
      return new Promise((resolve, reject) => {
        this._loadWaiters.push({ resolve, reject });
      });
    }
    const loadId = ++this._loadId;
    this._activeLoadId = loadId;
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      worker.postMessage({ type: "load", loadId, ...extra });
    });
  }

  _enqueue(payload, transfer, extraMeta = {}) {
    return new Promise((resolve, reject) => {
      this._queue.push({ id: payload.id, payload, transfer, resolve, reject, ...extraMeta });
      this._pumpQueue();
    });
  }

  dispose(reason = `${this._name} disposed`) {
    this._teardownWorker(makeDisposeError(reason), { sendDispose: true });
  }
}

// ── MoireEngine (./worker.js) ────────────────────────────────────────────────

export class MoireEngine extends FifoWorkerClient {
  constructor({ workerFactory = null } = {}) {
    super({ workerFactory, url: MOIRE_WORKER_URL, name: "Document Moire Detector ViT" });
    this.device = DEVICE;
    this.dtype = DTYPE;
    this.sizeMB = Q8_SIZE_MB;
  }

  _info() {
    return { device: this.device, dtype: this.dtype, sizeMB: this.sizeMB };
  }

  load(onProgress, { dtype = DTYPE } = {}) {
    const opt = getDtypeOption(dtype);
    const needSwitch = this.ready && this.dtype !== opt.id;
    return super.load(onProgress, { dtype: opt.id }, { forceReload: needSwitch });
  }

  _onMessage(msg) {
    if (!msg) return;
    switch (msg.type) {
      case "progress":
        this.onProgress?.(msg.p);
        break;
      case "ready":
        if (msg.loadId != null && this._activeLoadId != null && msg.loadId !== this._activeLoadId) {
          break;
        }
        this.device = msg.device || DEVICE;
        this.dtype = msg.dtype || DTYPE;
        this.sizeMB = msg.sizeMB ?? Q8_SIZE_MB;
        this._resolveReady(this._info());
        break;
      case "result":
        if (msg.id == null) return;
        this._settle(msg.id, (job) => {
          const analysis = analyzeMoireClassification(msg.scores);
          job.resolve({
            scores: Array.isArray(msg.scores) ? msg.scores : [],
            analysis,
            nanCount: (Number(msg.nanCount) || 0) + analysis.nanCount,
            ms: Number(msg.ms) || 0,
            prepMs: Number(msg.prepMs) || 0,
            device: msg.device || this.device,
            dtype: msg.dtype || this.dtype,
            sizeMB: msg.sizeMB ?? this.sizeMB,
            width: Number(msg.width) || job.width || 0,
            height: Number(msg.height) || job.height || 0,
          });
        });
        break;
      case "error":
        this._handleError(msg);
        break;
    }
  }

  classify({ rgba, width, height, topK = NUM_CLASSES, dtype = null } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Document Moire Detector ViT is not initialised yet."));
    }
    const check = validateImageDimensions(width, height);
    if (!check.ok) return Promise.reject(new Error(check.error));
    if (!rgba || rgba.length !== check.width * check.height * 4) {
      return Promise.reject(new Error("No valid RGBA pixel buffer provided."));
    }
    const id = ++this._id;
    const copy = new Uint8ClampedArray(rgba);
    const targetDtype = dtype ? getDtypeOption(dtype).id : null;
    return this._enqueue(
      {
        type: "classify",
        id,
        rgba: copy,
        width: check.width,
        height: check.height,
        topK,
        ...(targetDtype ? { dtype: targetDtype } : {}),
      },
      [copy.buffer],
      { width: check.width, height: check.height },
    );
  }
}

// ── PpOcrStageClient (reuses ../pp-ocrv5-mobile/worker.js) ───────────────────

export class PpOcrStageClient extends FifoWorkerClient {
  constructor({ workerFactory = null } = {}) {
    super({ workerFactory, url: PPOCR_WORKER_URL, name: "PP-OCRv5 Mobile" });
    this.device = "wasm";
    this.dtype = "fp32";
    this.sizeMB = PPOCR_SIZE_MB;
    this.dictSize = 18383;
  }

  _info() {
    return {
      device: this.device,
      dtype: this.dtype,
      sizeMB: this.sizeMB,
      dictSize: this.dictSize,
    };
  }

  load(onProgress) {
    return super.load(onProgress, {});
  }

  _onMessage(msg) {
    if (!msg) return;
    switch (msg.type) {
      case "progress":
        this.onProgress?.(msg.p);
        break;
      case "ready":
        this.device = msg.device || "wasm";
        if (msg.dictSize) this.dictSize = msg.dictSize;
        this._resolveReady(this._info());
        break;
      case "result":
        if (msg.id == null) return;
        this._settle(msg.id, (job) =>
          job.resolve({
            lines: Array.isArray(msg.lines) ? msg.lines : [],
            totalBoxesDetected: Number(msg.totalBoxesDetected) || 0,
            detMs: Number(msg.detMs) || 0,
            recMs: Number(msg.recMs) || 0,
            totalMs: Number(msg.totalMs) || 0,
            mapW: Number(msg.mapW) || 0,
            mapH: Number(msg.mapH) || 0,
            imgW: Number(msg.imgW) || 0,
            imgH: Number(msg.imgH) || 0,
            device: msg.device || this.device,
            dictSize: Number(msg.dictSize) || this.dictSize,
          }));
        break;
      case "error":
        this._handleError(msg);
        break;
    }
  }

  recognize(bitmap, opts = {}) {
    if (!this.worker || !this.ready) {
      try {
        bitmap?.close?.();
      } catch { /* ignore */ }
      return Promise.reject(new Error("PP-OCRv5 Mobile is not initialised yet."));
    }
    const id = ++this._id;
    return this._enqueue(
      { type: "run", id, bitmap, opts },
      bitmap ? [bitmap] : [],
      {},
    );
  }
}

// ── Live Webcam Lifecycle Guard (_startGen abort + play try/catch + pagehide) ─

export function createCamGuard({
  getUserMedia = typeof navigator !== "undefined" && navigator.mediaDevices?.getUserMedia
    ? (constraints) => navigator.mediaDevices.getUserMedia(constraints)
    : null,
  win = typeof window !== "undefined" ? window : null,
} = {}) {
  let _startGen = 0;
  let activeStream = null;
  let activeVideo = null;

  function stopTracks(stream) {
    if (!stream || typeof stream.getTracks !== "function") return;
    for (const track of stream.getTracks()) {
      try {
        track.stop();
      } catch { /* ignore */ }
    }
  }

  function detachVideo(videoEl, stream) {
    if (!videoEl || (stream && videoEl.srcObject !== stream)) return;
    try {
      videoEl.pause?.();
      videoEl.srcObject = null;
    } catch { /* ignore */ }
  }

  function stop() {
    _startGen += 1;
    const prev = activeStream;
    activeStream = null;
    stopTracks(prev);
    if (activeVideo) {
      detachVideo(activeVideo, null);
      activeVideo = null;
    }
  }

  const onPageHide = () => stop();
  if (win && typeof win.addEventListener === "function") {
    win.addEventListener("pagehide", onPageHide);
  }

  async function start(
    videoEl,
    constraints = {
      video: { facingMode: "environment", width: { ideal: 640 }, height: { ideal: 480 } },
      audio: false,
    },
  ) {
    if (typeof getUserMedia !== "function") {
      throw new Error(
        "Camera access (navigator.mediaDevices.getUserMedia) is unavailable in this browser.",
      );
    }
    stop();
    const myGen = ++_startGen;
    let stream;
    try {
      stream = await getUserMedia(constraints);
    } catch (err) {
      if (myGen !== _startGen) return { aborted: true, stream: null };
      throw err;
    }
    if (myGen !== _startGen) {
      stopTracks(stream);
      return { aborted: true, stream: null };
    }
    activeStream = stream;
    activeVideo = videoEl || null;
    if (videoEl) {
      try {
        videoEl.srcObject = stream;
        if (typeof videoEl.play === "function") await videoEl.play();
      } catch (err) {
        stopTracks(stream);
        if (activeStream === stream) activeStream = null;
        if (activeVideo === videoEl) activeVideo = null;
        detachVideo(videoEl, stream);
        if (myGen !== _startGen) return { aborted: true, stream: null };
        throw err;
      }
      if (myGen !== _startGen) {
        stopTracks(stream);
        if (activeStream === stream) activeStream = null;
        if (activeVideo === videoEl) activeVideo = null;
        detachVideo(videoEl, stream);
        return { aborted: true, stream: null };
      }
    }
    return { aborted: false, stream };
  }

  function destroy() {
    stop();
    if (win && typeof win.removeEventListener === "function") {
      win.removeEventListener("pagehide", onPageHide);
    }
  }

  return {
    start,
    stop,
    destroy,
    get isActive() {
      return activeStream != null;
    },
    get startGen() {
      return _startGen;
    },
  };
}

// ── Media path resolution + procedural document plates + decoding ────────────

const REPO_ROOT_MARKERS = ["/models/", "/media/", "/public/", "/showcases/"];

export function resolveMediaUrl(repoPath) {
  const clean = String(repoPath || "").replace(/^\/+/, "");
  if (typeof location === "undefined") return `/${clean}`;
  const p = location.pathname;
  for (const marker of REPO_ROOT_MARKERS) {
    const idx = p.indexOf(marker);
    if (idx >= 0) return `${p.slice(0, idx + 1)}${clean}`;
  }
  return `/${clean}`;
}

export function loadImageElement(url) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.decoding = "async";
    img.onload = () => {
      const check = validateImageDimensions(img.naturalWidth, img.naturalHeight);
      if (!check.ok) reject(new Error(check.error));
      else resolve(img);
    };
    img.onerror = () =>
      reject(new Error("Could not decode image. Use a valid PNG, JPEG, or WebP document."));
    img.src = url;
  });
}

export async function loadUploadedImageFile(file) {
  if (!file) throw new Error("No file selected.");
  if (file.type && !file.type.startsWith("image/")) {
    throw new Error(`Unsupported file type "${file.type}". Please choose an image file.`);
  }
  const objectUrl = URL.createObjectURL(file);
  try {
    const img = await loadImageElement(objectUrl);
    return { img, objectUrl, name: file.name || "Pasted document" };
  } catch (err) {
    try {
      URL.revokeObjectURL(objectUrl);
    } catch { /* ignore */ }
    throw err;
  }
}

export function getSourceDimensions(source) {
  if (!source) return { width: 0, height: 0 };
  return {
    width: source.videoWidth || source.naturalWidth || source.width || 0,
    height: source.videoHeight || source.naturalHeight || source.height || 0,
  };
}

/**
 * Render a deterministic, clean, first-party paper document scan on an offscreen canvas
 * (zero bundled raster files; clean scans test ~70%+ clean and flip to ~96% moire when screen
 * recapture interference is applied).
 */
export function renderProceduralDocumentCanvas(template = "invoice", width = 640, height = 800) {
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.fillStyle = "rgb(250, 249, 246)";
  ctx.fillRect(0, 0, width, height);

  ctx.strokeStyle = "rgb(205, 202, 194)";
  ctx.lineWidth = 2;
  ctx.strokeRect(24, 24, width - 48, height - 48);

  ctx.fillStyle = "rgb(26, 26, 28)";
  ctx.textBaseline = "top";

  if (template === "kyc") {
    ctx.font = "bold 26px Georgia, serif";
    ctx.fillText("IDENTITY VERIFICATION FORM", 44, 52);
    ctx.font = "16px system-ui, sans-serif";
    ctx.fillText("Reference ID: KYC-2026-8821-04 · Tier 2 Onboarding", 44, 96);
    ctx.fillStyle = "rgb(225, 223, 218)";
    ctx.fillRect(44, 134, width - 88, 2);

    const rows = [
      "Applicant Full Name:    Elena M. Kowalski",
      "Document Type:          National Passport (Verified)",
      "Issuing Authority:      Republic Registry Office",
      "Date of Issue:          2022-04-18",
      "Expiry Date:            2032-04-17",
      "Registered Address:     412 Mercer Avenue, Suite 8B",
      "Tax Residency Country:  United Kingdom",
      "Compliance Screening:   Cleared · No Sanctions Match",
      "Submission Channel:     Flatbed Document Scanner 300 DPI",
      "Reviewer Sign-Off:      A. Lindqvist · Ref #9912",
    ];
    ctx.fillStyle = "rgb(28, 28, 30)";
    ctx.font = "17px system-ui, sans-serif";
    rows.forEach((txt, idx) => ctx.fillText(txt, 44, 166 + idx * 52));
  } else if (template === "receipt") {
    ctx.font = "bold 26px monospace";
    ctx.fillText("CORNERSTONE ROASTERS", 44, 52);
    ctx.font = "16px monospace";
    ctx.fillText("Receipt #204-8891 · 2026-11-28 09:42", 44, 96);
    ctx.fillStyle = "rgb(225, 223, 218)";
    ctx.fillRect(44, 132, width - 88, 2);

    const items = [
      "01  Single Origin Espresso          $4.50",
      "02  Oat Milk Cortado (2x)           $9.80",
      "03  Almond Croissant                $5.25",
      "04  Whole Bean Bag 250g            $18.00",
      "-----------------------------------------",
      "Subtotal                           $37.55",
      "Local Sales Tax (8.5%)              $3.19",
      "TOTAL CHARGED (VISA **** 4821)     $40.74",
      "AUTH CODE: 819402 · THANK YOU",
    ];
    ctx.fillStyle = "rgb(28, 28, 30)";
    ctx.font = "18px monospace";
    items.forEach((txt, idx) => ctx.fillText(txt, 44, 166 + idx * 56));
  } else {
    ctx.font = "bold 26px Georgia, serif";
    ctx.fillText("ACME LOGISTICS INVOICE #4092", 44, 52);
    ctx.font = "17px system-ui, sans-serif";
    ctx.fillText("Bill To: Northwind Traders Ltd · Account 8821-04", 44, 98);
    ctx.fillText("Issue Date: 2026-11-14 · Due Date: 2026-12-14", 44, 130);
    ctx.fillStyle = "rgb(225, 223, 218)";
    ctx.fillRect(44, 170, width - 88, 2);

    const lines = [
      "01  Freight Container Handling (40ft)       $1,420.00",
      "02  Customs Documentation & Clearance         $285.00",
      "03  Warehouse Pallet Storage (14 days)        $560.00",
      "04  Regional Courier Dispatch                  $95.00",
      "-----------------------------------------------------",
      "Subtotal: $2,360.00   VAT (10%): $236.00",
      "TOTAL DUE: $2,596.00 USD",
      "Authorized Signature: M. Vance · Status: PAID IN FULL",
    ];
    ctx.fillStyle = "rgb(28, 28, 30)";
    ctx.font = "18px system-ui, sans-serif";
    lines.forEach((txt, idx) => ctx.fillText(txt, 44, 204 + idx * 58));
  }

  return canvas;
}

export async function resolvePlateSource(plate) {
  if (!plate) throw new Error("Missing document plate specification.");
  if (plate.kind === "procedural") {
    const canvas = renderProceduralDocumentCanvas(
      plate.template || "invoice",
      plate.width || 640,
      plate.height || 800,
    );
    return { source: canvas, srcUrl: canvas.toDataURL("image/png"), isProcedural: true };
  }
  const url = resolveMediaUrl(plate.repoPath);
  const img = await loadImageElement(url);
  return { source: img, srcUrl: url, isProcedural: false };
}

/**
 * Prepare a document source into RGBA + canvas, optionally injecting deterministic LCD moiré
 * interference and/or an occlusion mask rectangle (for Basics patch sensitivity).
 */
export function prepareDocumentSource(
  source,
  {
    maxEdge = MAX_PREP_EDGE,
    targetSize = null,
    moireStrength = 0,
    moireFreq = 1.0,
    localized = false,
    maskRect = null,
    maskMode = "neutral",
  } = {},
) {
  const { width: natW, height: natH } = getSourceDimensions(source);
  const check = validateImageDimensions(natW, natH);
  if (!check.ok) throw new Error(check.error);

  const dims = targetSize
    ? { width: targetSize, height: targetSize }
    : computeBoundedDimensions(check.width, check.height, maxEdge);

  const canvas = document.createElement("canvas");
  canvas.width = dims.width;
  canvas.height = dims.height;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) throw new Error("2D canvas context unavailable.");

  ctx.fillStyle = "rgb(255, 255, 255)";
  ctx.fillRect(0, 0, dims.width, dims.height);
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(source, 0, 0, dims.width, dims.height);

  let imgData = ctx.getImageData(0, 0, dims.width, dims.height);
  let rgba = imgData.data;
  if (moireStrength > 0) {
    rgba = applySyntheticMoireToRgba(rgba, dims.width, dims.height, {
      strength: moireStrength,
      freq: moireFreq,
      localized,
    });
    imgData.data.set(rgba);
    ctx.putImageData(imgData, 0, 0);
  }

  if (maskRect) {
    ctx.fillStyle = maskMode === "black" ? "rgb(0, 0, 0)" : "rgb(128, 128, 128)";
    ctx.fillRect(maskRect.x, maskRect.y, maskRect.w, maskRect.h);
    rgba = ctx.getImageData(0, 0, dims.width, dims.height).data;
  }

  return { rgba: new Uint8ClampedArray(rgba), width: dims.width, height: dims.height, canvas };
}

/**
 * Render a Wild Stress Lab probe over a document source (including real browser JPEG
 * recompression roundtrips, Gaussian blur, downscale nearest-neighbor aliasing, LCD scan-lines,
 * and localized elliptical screen glare).
 */
export async function renderWildProbeCanvas(
  source,
  spec,
  { moireStrength = 0, targetEdge = 448 } = {},
) {
  const base = prepareDocumentSource(source, {
    maxEdge: targetEdge,
    moireStrength,
  });

  if (!spec || spec.kind === "baseline") return base;

  const w = base.width;
  const h = base.height;
  const outCanvas = document.createElement("canvas");
  outCanvas.width = w;
  outCanvas.height = h;
  const ctx = outCanvas.getContext("2d", { willReadFrequently: true });

  if (spec.kind === "jpeg") {
    const quality = clamp(spec.params?.quality ?? 0.25, 0.05, 0.95);
    const blob = await new Promise((resolve, reject) => {
      if (typeof base.canvas.toBlob === "function") {
        base.canvas.toBlob(
          (b) => (b ? resolve(b) : reject(new Error("JPEG encode failed"))),
          "image/jpeg",
          quality,
        );
      } else {
        reject(new Error("Canvas JPEG encoding unavailable"));
      }
    });
    const url = URL.createObjectURL(blob);
    try {
      const jpgImg = await loadImageElement(url);
      ctx.drawImage(jpgImg, 0, 0, w, h);
    } finally {
      try {
        URL.revokeObjectURL(url);
      } catch { /* ignore */ }
    }
  } else if (spec.kind === "blur") {
    const px = clamp(spec.params?.blurPx ?? 2.0, 0.5, 8);
    ctx.fillStyle = "rgb(255, 255, 255)";
    ctx.fillRect(0, 0, w, h);
    ctx.filter = `blur(${px}px)`;
    ctx.drawImage(base.canvas, 0, 0, w, h);
    ctx.filter = "none";
  } else if (spec.kind === "downscale") {
    const smallEdge = Math.max(56, Math.round(spec.params?.targetPx ?? 112));
    const small = document.createElement("canvas");
    const scale = smallEdge / Math.max(w, h);
    small.width = Math.max(32, Math.round(w * scale));
    small.height = Math.max(32, Math.round(h * scale));
    small.getContext("2d").drawImage(base.canvas, 0, 0, small.width, small.height);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(small, 0, 0, w, h);
    ctx.imageSmoothingEnabled = true;
  } else if (spec.kind === "scanlines") {
    ctx.drawImage(base.canvas, 0, 0, w, h);
    const id = ctx.getImageData(0, 0, w, h);
    const modRgba = applyScanlinesToRgba(id.data, w, h, spec.params || {});
    id.data.set(modRgba);
    ctx.putImageData(id, 0, 0);
  } else if (spec.kind === "localized-moire") {
    ctx.drawImage(base.canvas, 0, 0, w, h);
    const id = ctx.getImageData(0, 0, w, h);
    const modRgba = applySyntheticMoireToRgba(id.data, w, h, {
      strength: spec.params?.strength ?? 0.9,
      freq: spec.params?.freq ?? 1.05,
      localized: true,
    });
    id.data.set(modRgba);
    ctx.putImageData(id, 0, 0);
  } else {
    ctx.drawImage(base.canvas, 0, 0, w, h);
  }

  const rgba = new Uint8ClampedArray(ctx.getImageData(0, 0, w, h).data);
  return { rgba, width: w, height: h, canvas: outCanvas };
}

// ── Theme tokens & Canvas renderers (zero raw hex) ───────────────────────────

export function readToken(name, fallback = "currentColor") {
  if (typeof document === "undefined") return fallback;
  const v = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  return v || fallback;
}

export function drawPreviewCanvas(canvas, source, { maxWidth = 640, maxHeight = 520 } = {}) {
  if (!canvas || !source) return null;
  const { width: natW, height: natH } = getSourceDimensions(source);
  const check = validateImageDimensions(natW, natH);
  if (!check.ok) return null;
  const scale = Math.min(1, maxWidth / check.width, maxHeight / check.height);
  const w = Math.max(1, Math.round(check.width * scale));
  const h = Math.max(1, Math.round(check.height * scale));
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  const ctx = canvas.getContext("2d");
  if (!ctx) return null;
  ctx.fillStyle = "rgb(255, 255, 255)";
  ctx.fillRect(0, 0, w, h);
  ctx.drawImage(source, 0, 0, w, h);
  return { width: w, height: h, scale };
}

/** Draw centered 2D DFT log-magnitude spectrum with high-frequency annulus marker. */
export function drawSpectrumCanvas(canvas, spectrum, { displaySize = 256 } = {}) {
  if (!canvas || !spectrum) return;
  const n = spectrum.size;
  if (canvas.width !== displaySize || canvas.height !== displaySize) {
    canvas.width = displaySize;
    canvas.height = displaySize;
  }
  const off = document.createElement("canvas");
  off.width = n;
  off.height = n;
  const octx = off.getContext("2d");
  const imgData = octx.createImageData(n, n);
  const maxLog = spectrum.maxLog || 1;
  for (let i = 0; i < n * n; i++) {
    const t = Math.min(1, Math.max(0, spectrum.logMagnitudes[i] / maxLog));
    const p = i * 4;
    // Indigo-amber perceptual ramp computed procedurally in RGBA
    imgData.data[p] = Math.round(18 + 232 * Math.pow(t, 1.35));
    imgData.data[p + 1] = Math.round(20 + 185 * Math.pow(t, 1.8));
    imgData.data[p + 2] = Math.round(48 + 165 * t * (1 - 0.45 * t));
    imgData.data[p + 3] = 255;
  }
  octx.putImageData(imgData, 0, 0);

  const ctx = canvas.getContext("2d");
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(off, 0, 0, displaySize, displaySize);
  ctx.imageSmoothingEnabled = true;

  const accent = readToken("--accent", "rgb(63, 53, 232)");
  const half = displaySize / 2;
  ctx.save();
  ctx.strokeStyle = accent;
  ctx.lineWidth = 1.5;
  ctx.setLineDash([5, 4]);
  ctx.beginPath();
  ctx.arc(half, half, half * 0.45 * Math.SQRT2, 0, Math.PI * 2);
  ctx.stroke();
  ctx.restore();
}

/** Draw 224×224 preview with 4×4 occlusion sensitivity heatmap + optional 14×14 ViT patch grid. */
export function drawOcclusionHeatmap(
  canvas,
  source,
  cells = [],
  { size = 448, selectedIndex = -1, showHeat = true, showPatchGrid = false } = {},
) {
  if (!canvas || !source) return null;
  if (canvas.width !== size || canvas.height !== size) {
    canvas.width = size;
    canvas.height = size;
  }
  const ctx = canvas.getContext("2d");
  if (!ctx) return null;
  ctx.fillStyle = "rgb(255, 255, 255)";
  ctx.fillRect(0, 0, size, size);
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(source, 0, 0, size, size);

  const accent = readToken("--accent", "rgb(63, 53, 232)");
  const border = readToken("--border", "rgb(226, 221, 211)");
  const ink = readToken("--accent-ink", "rgb(255, 255, 255)");

  cells.forEach((cell, idx) => {
    const x = cell.nx * size;
    const y = cell.ny * size;
    const w = cell.nw * size;
    const h = cell.nh * size;
    if (showHeat) {
      const imp = Math.max(0, Math.min(1, Number(cell.importance) || 0));
      const r = Math.round(215 + 30 * imp);
      const g = Math.round(160 * (1 - imp * 0.78));
      const b = Math.round(40 * (1 - imp));
      const alpha = 0.08 + imp * 0.56;
      ctx.fillStyle = `rgba(${r}, ${g}, ${b}, ${alpha.toFixed(3)})`;
      ctx.fillRect(x, y, w, h);
    }

    ctx.save();
    ctx.lineWidth = idx === selectedIndex ? 3.5 : 1;
    ctx.strokeStyle = idx === selectedIndex ? accent : border;
    ctx.strokeRect(x, y, w, h);

    if (typeof cell.drop === "number") {
      const tag = `${cell.drop >= 0 ? "-" : "+"}${(Math.abs(cell.drop) * 100).toFixed(1)}%`;
      ctx.font = "600 12px ui-monospace, monospace";
      const tw = ctx.measureText(tag).width + 8;
      ctx.fillStyle = "rgba(25, 24, 22, 0.76)";
      ctx.fillRect(x + 4, y + 4, tw, 18);
      ctx.fillStyle = ink;
      ctx.textBaseline = "top";
      ctx.fillText(tag, x + 8, y + 7);
    }
    ctx.restore();
  });

  if (showPatchGrid) {
    const step = size / PATCH_GRID;
    ctx.save();
    ctx.strokeStyle = accent;
    ctx.globalAlpha = 0.48;
    ctx.lineWidth = 1;
    for (let k = 1; k < PATCH_GRID; k++) {
      const pos = k * step;
      ctx.beginPath();
      ctx.moveTo(pos, 0);
      ctx.lineTo(pos, size);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(0, pos);
      ctx.lineTo(size, pos);
      ctx.stroke();
    }
    ctx.restore();
  }

  return { width: size, height: size };
}

/** Draw PP-OCRv5 Mobile oriented polygons onto the multi-model document canvas. */
export function drawOcrBoxesCanvas(
  canvas,
  source,
  lines = [],
  { maxWidth = 680, maxHeight = 680, gateBlocked = false } = {},
) {
  const fit = drawPreviewCanvas(canvas, source, { maxWidth, maxHeight });
  if (!fit) return null;
  const ctx = canvas.getContext("2d");
  const { width: natW } = getSourceDimensions(source);
  const scale = natW > 0 ? fit.width / natW : fit.scale;
  const tone = gateBlocked
    ? readToken("--bad", "rgb(180, 35, 24)")
    : readToken("--good", "rgb(21, 108, 50)");
  const ink = readToken("--accent-ink", "rgb(255, 255, 255)");

  lines.forEach((line, idx) => {
    const pts = line.points;
    if (!Array.isArray(pts) || pts.length < 4) return;
    ctx.save();
    ctx.strokeStyle = tone;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(pts[0].x * scale, pts[0].y * scale);
    for (let i = 1; i < pts.length; i++) {
      ctx.lineTo(pts[i].x * scale, pts[i].y * scale);
    }
    ctx.closePath();
    ctx.stroke();

    const lx = Math.max(0, pts[0].x * scale);
    const ly = Math.max(0, pts[0].y * scale - 16);
    const tag = String(idx + 1);
    ctx.font = "600 11px ui-monospace, monospace";
    const tw = ctx.measureText(tag).width + 6;
    ctx.fillStyle = tone;
    ctx.fillRect(lx, ly, tw, 15);
    ctx.fillStyle = ink;
    ctx.textBaseline = "top";
    ctx.fillText(tag, lx + 3, ly + 2);
    ctx.restore();
  });
  return fit;
}

// ── DOM renderers (safe node construction only, zero .innerHTML) ─────────────

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text != null) node.textContent = text;
  return node;
}

export function renderProbabilityBars(container, items = [], { caption = "" } = {}) {
  if (!container) return;
  const fig = el("figure", "dm-dist");
  if (caption) fig.append(el("figcaption", "dm-dist-cap", caption));
  const list = el("ol", "dm-dist-list");
  list.setAttribute("aria-label", caption || "Document Moire Detector class probabilities");

  if (!items.length) {
    const empty = el(
      "p",
      "muted",
      "Run Document Moire Detector ViT to inspect clean vs moire probabilities.",
    );
    container.replaceChildren(empty);
    return;
  }

  items.forEach((item, i) => {
    const li = el("li", "dm-row");
    if (i === 0) li.classList.add("is-top");
    if (item.label === "moire") li.classList.add("is-moire");
    if (item.label === "clean") li.classList.add("is-clean");
    const labelEl = el("span", "dm-row-label", item.label);
    labelEl.title = item.label;
    li.append(labelEl);

    const track = el("span", "dm-track");
    track.setAttribute("aria-hidden", "true");
    const bar = el("span", "dm-bar");
    bar.style.inlineSize = `${Math.max(0, Math.min(100, (item.score || 0) * 100)).toFixed(2)}%`;
    track.append(bar);
    li.append(track);

    li.append(el("span", "dm-row-val", formatPct(item.score)));
    list.append(li);
  });

  fig.append(list);
  container.replaceChildren(fig);
}

export function renderConfidenceHistogram(container, { bins = [], total = 0 } = {}) {
  if (!container) return;
  const maxCount = Math.max(1, ...bins.map((b) => b.count));
  const list = el("ol", "dm-dist-list");
  list.setAttribute("aria-label", "Moire probability distribution across screened documents");

  for (const b of bins) {
    const li = el("li", "dm-row");
    li.append(el("span", "dm-row-label", b.label));
    const track = el("span", "dm-track");
    track.setAttribute("aria-hidden", "true");
    const bar = el("span", "dm-bar");
    bar.style.inlineSize = total > 0 ? `${Math.round((b.count / maxCount) * 100)}%` : "0%";
    track.append(bar);
    li.append(track);
    li.append(el("span", "dm-row-val", `${b.count}`));
    list.append(li);
  }
  container.replaceChildren(list);
}

export function renderPlateStrip(container, plates, onSelect, { activeId = null } = {}) {
  const buttons = plates.map((plate) => {
    const btn = el("button", "dm-sample-btn");
    btn.type = "button";
    btn.dataset.plateId = plate.id;
    btn.setAttribute("aria-pressed", plate.id === activeId ? "true" : "false");

    const img = document.createElement("img");
    if (plate.kind === "procedural") {
      const c = renderProceduralDocumentCanvas(plate.template || "invoice", 320, 400);
      if (plate.defaultMoireStrength > 0) {
        const ctx = c.getContext("2d", { willReadFrequently: true });
        const id = ctx.getImageData(0, 0, c.width, c.height);
        const mod = applySyntheticMoireToRgba(id.data, c.width, c.height, {
          strength: plate.defaultMoireStrength,
        });
        id.data.set(mod);
        ctx.putImageData(id, 0, 0);
      }
      img.src = c.toDataURL("image/png");
    } else {
      img.src = resolveMediaUrl(plate.repoPath);
    }
    img.alt = plate.alt;
    img.loading = "lazy";
    img.decoding = "async";
    img.width = 160;
    img.height = 106;
    btn.append(img, el("span", "", plate.label));
    btn.addEventListener("click", () => onSelect(plate));
    return btn;
  });
  container.replaceChildren(...buttons);
  return {
    markActive(id) {
      for (const b of buttons) {
        b.setAttribute("aria-pressed", b.dataset.plateId === id ? "true" : "false");
      }
    },
    setDisabled(disabled) {
      for (const b of buttons) b.disabled = Boolean(disabled);
    },
  };
}

/**
 * Drag-and-drop on a full-hitbox <label> upload zone.
 * Calls e.preventDefault() WITHOUT e.stopPropagation() so media-input-enhance.js's
 * .mie-drop-overlay always dismisses cleanly on drop while still respecting defaultPrevented.
 * Passes { locked: true | false } to onReject so locked drops never clobber runSeq/hasInputError.
 */
export function wireDropZone(
  zone,
  input,
  onFiles,
  { onReject = null, isLocked = () => false, win = typeof window !== "undefined" ? window : null } =
    {},
) {
  if (!zone || !input) return () => {};
  const onClearDrag = () => zone.classList.remove("is-drag");
  const onOver = (e) => {
    e.preventDefault();
    if (!input.disabled && !isLocked()) zone.classList.add("is-drag");
  };
  const onLeave = () => onClearDrag();
  const onDrop = (e) => {
    e.preventDefault();
    onClearDrag();
    const raw = [...(e.dataTransfer?.files || [])];
    if (input.disabled || isLocked()) {
      if (raw.length && onReject) {
        onReject("Busy processing the current document — please wait before dropping new files.", {
          locked: true,
        });
      }
      return;
    }
    const files = raw.filter((f) => !f.type || f.type.startsWith("image/"));
    if (files.length) onFiles(input.multiple ? files : files.slice(0, 1));
    else if (raw.length && onReject) {
      onReject(
        `Unsupported file type "${raw[0].type || "unknown"}". Please drop an image file.`,
        { locked: false },
      );
    }
  };
  const onChange = () => {
    onClearDrag();
    const files = [...(input.files || [])];
    input.value = "";
    if (input.disabled || isLocked()) {
      if (files.length && onReject) {
        onReject("Busy processing the current document — please wait before selecting new files.", {
          locked: true,
        });
      }
      return;
    }
    if (files.length) onFiles(files);
  };
  zone.addEventListener("dragover", onOver);
  zone.addEventListener("dragleave", onLeave);
  zone.addEventListener("drop", onDrop);
  input.addEventListener("change", onChange);
  if (win && typeof win.addEventListener === "function") {
    win.addEventListener("drop", onClearDrag, true);
    win.addEventListener("dragend", onClearDrag);
  }
  return () => {
    zone.removeEventListener("dragover", onOver);
    zone.removeEventListener("dragleave", onLeave);
    zone.removeEventListener("drop", onDrop);
    input.removeEventListener("change", onChange);
    if (win && typeof win.removeEventListener === "function") {
      win.removeEventListener("drop", onClearDrag, true);
      win.removeEventListener("dragend", onClearDrag);
    }
  };
}

/**
 * Ctrl/Cmd+V image paste handler that respects e.defaultPrevented and editable targets
 * so it interoperates cleanly without double-firing.
 */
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
      (active.tagName === "INPUT" || active.tagName === "TEXTAREA" || active.isContentEditable) &&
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
    onFiles(multiple ? files : files.slice(0, 1));
  };
  target.addEventListener("paste", onPaste);
  return () => target.removeEventListener("paste", onPaste);
}

// ── Tracked downloads + cooperative yield ────────────────────────────────────

const pendingDownloadUrls = new Set();

export function revokePendingDownloads() {
  for (const url of pendingDownloadUrls) {
    try {
      URL.revokeObjectURL(url);
    } catch { /* ignore */ }
  }
  pendingDownloadUrls.clear();
}

export function triggerBlobDownload(blob, filename) {
  const url = URL.createObjectURL(blob);
  pendingDownloadUrls.add(url);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.style.display = "none";
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => {
    if (pendingDownloadUrls.delete(url)) {
      try {
        URL.revokeObjectURL(url);
      } catch { /* ignore */ }
    }
  }, 60000);
}

export function downloadText(text, filename, mime = "text/plain;charset=utf-8") {
  triggerBlobDownload(new Blob([text], { type: mime }), filename);
}

/** scheduler.yield() with setTimeout(0) fallback (modern-web-guidance: break-up-long-tasks). */
export async function yieldToMain() {
  if (typeof globalThis.scheduler?.yield === "function") await globalThis.scheduler.yield();
  else await new Promise((resolve) => setTimeout(resolve, 0));
}
