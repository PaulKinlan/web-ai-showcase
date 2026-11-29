// Front-end lifecycle-safe Web Worker clients, white-flattened 0x0-guarded image/video prep,
// createCamGuard(), drag-and-drop & paste wiring, 14x14 canvas renderers, perturbation builder,
// and tracked Blob downloads for ViT-Base Patch16-224 IN21k.
//
// DOM-only node construction (zero HTML string sinks), zero raw hex colors, strict FIFO worker queue,
// err.isDisposed = true on dispose.

import {
  computeBoundedDimensions,
  DTYPE,
  flattenRgbaToWhiteRgb,
  GRID_SIZE,
  HIDDEN_SIZE,
  TINYCLIP_SIZE_MB,
  TOTAL_TOKENS,
  validateImageDimensions,
  WASM_SIZE_MB,
} from "./vit21k-core.mjs";

const VIT_WORKER_URL = new URL("./worker.js", import.meta.url);
const TINYCLIP_WORKER_URL = new URL(
  "../tinyclip-vit-8m-16-text-3m-yfcc15m/worker.js",
  import.meta.url,
);

function makeDisposeError(reason) {
  const err = new Error(reason);
  err.isDisposed = true;
  return err;
}

// ── Shared FIFO Worker Client Base ───────────────────────────────────────────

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
      e?.preventDefault?.();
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
    for (const q of queued) q.reject(err);
  }

  _pumpQueue() {
    while (this._inFlight == null && this._queue.length && this.worker && this.ready) {
      const job = this._queue.shift();
      this._inFlight = job.id;
      this._pending.set(job.id, job);
      try {
        if (job.transfer && job.transfer.length) {
          this.worker.postMessage(job.payload, job.transfer);
        } else {
          this.worker.postMessage(job.payload);
        }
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

  load(onProgress, extra = {}) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) return Promise.resolve(this._info());
    const worker = this._ensureWorker();
    if (this._loadWaiters.length > 0) {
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

  _enqueue(payload, transfer = [], extraMeta = {}) {
    return new Promise((resolve, reject) => {
      this._queue.push({ id: payload.id, payload, transfer, resolve, reject, ...extraMeta });
      this._pumpQueue();
    });
  }

  dispose(reason = `${this._name} disposed`) {
    this._teardownWorker(makeDisposeError(reason), { sendDispose: true });
  }
}

// ── Vit21kEngine (./worker.js) ───────────────────────────────────────────────

export class Vit21kEngine extends FifoWorkerClient {
  constructor({ workerFactory = null } = {}) {
    super({ workerFactory, url: VIT_WORKER_URL, name: "ViT-Base Patch16-224 IN21k" });
    this.device = "wasm";
    this.dtype = DTYPE;
    this.dtypeLabel = "q8 (WASM)";
    this.sizeMB = WASM_SIZE_MB;
  }

  _info() {
    return {
      device: this.device,
      dtype: this.dtype,
      dtypeLabel: this.dtypeLabel,
      sizeMB: this.sizeMB,
    };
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
        this.device = msg.device || "wasm";
        this.dtype = msg.dtype || DTYPE;
        this.dtypeLabel = msg.dtypeLabel || "q8 (WASM)";
        this.sizeMB = msg.sizeMB ?? WASM_SIZE_MB;
        this._resolveReady(this._info());
        break;
      case "features":
        if (msg.id == null) return;
        this._settle(msg.id, (job) => {
          job.resolve({
            dims: msg.dims || [1, TOTAL_TOKENS, HIDDEN_SIZE],
            seqLen: msg.seqLen ?? TOTAL_TOKENS,
            hidden: msg.hidden ?? HIDDEN_SIZE,
            patchStart: msg.patchStart ?? 1,
            numRegisters: msg.numRegisters ?? 0,
            gridSize: msg.gridSize ?? GRID_SIZE,
            numPatches: msg.numPatches ?? GRID_SIZE * GRID_SIZE,
            nanCount: Number(msg.nanCount) || 0,
            clsNorm: Number(msg.clsNorm) || 0,
            clsUnit: msg.clsUnit,
            meanPatchUnit: msg.meanPatchUnit,
            fusedUnit: msg.fusedUnit,
            patchNorms: msg.patchNorms,
            patchCosToCls: msg.patchCosToCls,
            patchUnitFlat: msg.patchUnitFlat || null,
            ms: Number(msg.ms) || 0,
            device: msg.device || this.device,
            dtype: msg.dtype || this.dtype,
            dtypeLabel: msg.dtypeLabel || this.dtypeLabel,
            sizeMB: msg.sizeMB ?? this.sizeMB,
          });
        });
        break;
      case "error":
        this._handleError(msg);
        break;
    }
  }

  extract({ rgb = null, width = 0, height = 0, imageUrl = null, includePatches = true } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("ViT-Base IN21k is not initialised yet."));
    }
    const id = ++this._id;
    let payload;
    let transfer = [];

    if (rgb && width > 0 && height > 0) {
      const check = validateImageDimensions(width, height);
      if (!check.ok) return Promise.reject(new Error(check.error));
      const copy = new Uint8ClampedArray(rgb);
      payload = {
        type: "extract",
        id,
        rgb: copy,
        width: check.width,
        height: check.height,
        includePatches: Boolean(includePatches),
      };
      transfer = [copy.buffer];
    } else if (imageUrl) {
      payload = {
        type: "extract",
        id,
        imageUrl: String(imageUrl),
        includePatches: Boolean(includePatches),
      };
    } else {
      return Promise.reject(new Error("No valid image pixel buffer or URL provided."));
    }

    return this._enqueue(payload, transfer);
  }
}

// ── TinyClipStageClient (reuses ../tinyclip-vit-8m-16-text-3m-yfcc15m/worker.js)

export class TinyClipStageClient extends FifoWorkerClient {
  constructor({ workerFactory = null } = {}) {
    super({ workerFactory, url: TINYCLIP_WORKER_URL, name: "TinyCLIP ViT-8M/16" });
    this.device = "wasm";
    this.dtype = "q8";
    this.sizeMB = TINYCLIP_SIZE_MB;
  }

  _info() {
    return { device: this.device, dtype: this.dtype, sizeMB: this.sizeMB };
  }

  load(onProgress) {
    return super.load(onProgress, { dtype: "q8" });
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
        this.device = msg.device || "wasm";
        this.dtype = msg.dtype || "q8";
        this.sizeMB = msg.sizeMB ?? TINYCLIP_SIZE_MB;
        this._resolveReady(this._info());
        break;
      case "result":
        if (msg.id == null) return;
        this._settle(msg.id, (job) => {
          const classNames = Array.isArray(msg.classNames) && msg.classNames.length
            ? msg.classNames.map((x) => String(x))
            : Array.isArray(msg.labels)
            ? msg.labels.map((x) => String(x))
            : (job.labels || []).map((x) => String(x));
          const rawScores = Array.isArray(msg.scores) ? msg.scores.map((s) => Number(s) || 0) : [];
          const ranked = classNames
            .map((label, i) => ({ label, score: rawScores[i] ?? 0 }))
            .sort((a, b) => b.score - a.score);
          job.resolve({
            classNames,
            rawScores,
            scores: ranked,
            logits: Array.isArray(msg.logits) ? msg.logits : null,
            cosines: Array.isArray(msg.cosines) ? msg.cosines : null,
            nanCount: Number(msg.nanCount) || 0,
            ms: Number(msg.ms) || 0,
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

  classify({ rgb, width, height, labels = [], template = "a photo of {}" } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("TinyCLIP ViT-8M/16 is not initialised yet."));
    }
    const check = validateImageDimensions(width, height);
    if (!check.ok) return Promise.reject(new Error(check.error));
    if (!rgb || rgb.length !== check.width * check.height * 3) {
      return Promise.reject(new Error("Invalid RGB pixel buffer for TinyCLIP."));
    }
    const cleanLabels = (Array.isArray(labels) ? labels : [])
      .map((l) => String(l ?? "").trim())
      .filter(Boolean);
    if (!cleanLabels.length) {
      return Promise.reject(new Error("Provide at least one zero-shot candidate label."));
    }
    const id = ++this._id;
    const copy = new Uint8ClampedArray(rgb);
    return this._enqueue(
      {
        type: "classify",
        id,
        rgb: copy,
        width: check.width,
        height: check.height,
        labels: cleanLabels,
        template,
        dtype: "q8",
      },
      [copy.buffer],
      { width: check.width, height: check.height, labels: cleanLabels },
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

  function stop() {
    _startGen += 1;
    const prev = activeStream;
    activeStream = null;
    stopTracks(prev);
    if (activeVideo) {
      try {
        activeVideo.pause?.();
        activeVideo.srcObject = null;
      } catch { /* ignore */ }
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
    const stream = await getUserMedia(constraints);
    if (myGen !== _startGen) {
      stopTracks(stream);
      return { aborted: true, stream: null };
    }

    activeStream = stream;
    activeVideo = videoEl || null;
    if (videoEl) {
      try {
        videoEl.srcObject = stream;
        if (typeof videoEl.play === "function") {
          await videoEl.play();
        }
      } catch (err) {
        stopTracks(stream);
        if (activeStream === stream) activeStream = null;
        if (activeVideo === videoEl) activeVideo = null;
        if (videoEl.srcObject === stream) {
          try {
            videoEl.pause?.();
            videoEl.srcObject = null;
          } catch { /* ignore */ }
        }
        if (myGen !== _startGen) {
          return { aborted: true, stream: null };
        }
        throw err;
      }
      if (myGen !== _startGen) {
        stopTracks(stream);
        if (activeStream === stream) activeStream = null;
        if (activeVideo === videoEl) activeVideo = null;
        if (videoEl.srcObject === stream) {
          try {
            videoEl.pause?.();
            videoEl.srcObject = null;
          } catch { /* ignore */ }
        }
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

// ── Drag-and-Drop, File Input, and Window Paste Wiring ───────────────────────

/**
 * Wire drag-and-drop without e.stopPropagation() and with capture-phase hover cleanup
 * so drop-hover highlight never sticks across failed drops, drags outside window, or blur.
 */
export function wireDropZone({
  dropZone,
  fileInput,
  onFiles,
  onReject = null,
  isLocked = () => false,
  multiple = false,
  win = typeof window !== "undefined" ? window : null,
} = {}) {
  const clearHover = () => {
    dropZone?.classList?.remove("is-dragover");
  };

  const handleFiles = (fileList) => {
    const arr = Array.from(fileList || []).filter(Boolean);
    if (!arr.length) return;
    if (isLocked()) {
      onReject?.("Wait for the active step to finish before switching photos.", { locked: true });
      return;
    }
    const imgs = arr.filter((f) => !f.type || f.type.startsWith("image/"));
    if (!imgs.length) {
      onReject?.(
        `Unsupported file type "${
          arr[0].type || "unknown"
        }". Please choose a PNG, JPEG, or WebP image.`,
        { locked: false },
      );
      return;
    }
    onFiles?.(multiple ? imgs : [imgs[0]], "drop");
  };

  if (fileInput) {
    fileInput.addEventListener("change", () => {
      const picked = Array.from(fileInput.files || []);
      fileInput.value = "";
      if (!picked.length) return;
      if (isLocked()) {
        onReject?.("Wait for the active step to finish before switching photos.", { locked: true });
        return;
      }
      onFiles?.(multiple ? picked : [picked[0]], "file");
    });
  }

  if (dropZone) {
    dropZone.addEventListener("dragover", (e) => {
      e.preventDefault();
      if (!isLocked()) dropZone.classList.add("is-dragover");
    });
    dropZone.addEventListener("dragleave", (e) => {
      if (!e.relatedTarget || !dropZone.contains(e.relatedTarget)) {
        clearHover();
      }
    });
    dropZone.addEventListener("drop", (e) => {
      e.preventDefault();
      clearHover();
      handleFiles(e.dataTransfer?.files);
    });
  }

  if (win && typeof win.addEventListener === "function") {
    win.addEventListener("dragend", clearHover, true);
    win.addEventListener("drop", clearHover, true);
    win.addEventListener("blur", clearHover);
  }

  return () => {
    clearHover();
    if (win && typeof win.removeEventListener === "function") {
      win.removeEventListener("dragend", clearHover, true);
      win.removeEventListener("drop", clearHover, true);
      win.removeEventListener("blur", clearHover);
    }
  };
}

function isEditableTarget(el) {
  if (!el || typeof el !== "object") return false;
  const tag = String(el.tagName || "").toUpperCase();
  if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") {
    return el.type !== "file" && el.type !== "button" && el.type !== "checkbox" &&
      el.type !== "radio";
  }
  if (el.isContentEditable) return true;
  if (typeof el.getAttribute === "function" && el.getAttribute("role") === "textbox") return true;
  return false;
}

/**
 * Wire window paste with `if (e.defaultPrevented) return;` and editable-target guards.
 */
export function wirePasteImage({
  onFiles,
  onReject = null,
  isLocked = () => false,
  multiple = false,
  win = typeof window !== "undefined" ? window : null,
} = {}) {
  if (!win || typeof win.addEventListener !== "function") return () => {};
  const handler = (e) => {
    if (e.defaultPrevented) return;
    const activeEl = win.document?.activeElement;
    if (isEditableTarget(e.target) || isEditableTarget(activeEl)) return;

    const files = [];
    const rejected = [];
    for (const item of Array.from(e.clipboardData?.items || [])) {
      if (item.kind === "file") {
        const f = item.getAsFile?.();
        if (f) {
          if (!f.type || f.type.startsWith("image/")) files.push(f);
          else rejected.push(f);
        }
      }
    }
    if (!files.length && !rejected.length && e.clipboardData?.files?.length) {
      for (const f of Array.from(e.clipboardData.files)) {
        if (!f.type || f.type.startsWith("image/")) files.push(f);
        else rejected.push(f);
      }
    }
    if (!files.length) {
      if (rejected.length) {
        e.preventDefault();
        onReject?.(
          `Unsupported pasted file type "${
            rejected[0].type || "unknown"
          }". Paste a PNG, JPEG, or WebP image.`,
          { locked: false },
        );
      }
      return;
    }
    e.preventDefault();
    if (isLocked()) {
      onReject?.("Wait for the active step to finish before pasting a new photo.", {
        locked: true,
      });
      return;
    }
    onFiles?.(multiple ? files : [files[0]], "paste");
  };
  win.addEventListener("paste", handler);
  return () => win.removeEventListener("paste", handler);
}

export const wireWindowPaste = wirePasteImage;

// ── Image Loading, White-Flattened RGB Prep & Perturbation Builders ──────────

export function loadImageElement(url) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.decoding = "async";
    img.onload = () => {
      const check = validateImageDimensions(img.naturalWidth, img.naturalHeight);
      if (!check.ok) {
        reject(new Error(check.error));
        return;
      }
      resolve(img);
    };
    img.onerror = () => {
      reject(new Error("Could not decode image file. Upload a valid PNG, JPEG, or WebP photo."));
    };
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
    return { img, objectUrl, name: file.name || "Uploaded image" };
  } catch (err) {
    try {
      URL.revokeObjectURL(objectUrl);
    } catch { /* ignore */ }
    throw err;
  }
}

export function prepareRgbBufferFromSource(source, { maxEdge = 448 } = {}) {
  const natW = source?.videoWidth ?? source?.naturalWidth ?? source?.width ?? 0;
  const natH = source?.videoHeight ?? source?.naturalHeight ?? source?.height ?? 0;
  const check = validateImageDimensions(natW, natH);
  if (!check.ok) throw new Error(check.error);

  const { width, height } = computeBoundedDimensions(check.width, check.height, maxEdge);
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) throw new Error("2D canvas context unavailable.");

  ctx.fillStyle = "rgb(255, 255, 255)";
  ctx.fillRect(0, 0, width, height);
  ctx.drawImage(source, 0, 0, width, height);

  const imgData = ctx.getImageData(0, 0, width, height);
  const rgb = flattenRgbaToWhiteRgb(imgData.data, width, height);
  return {
    rgb,
    width,
    height,
    sourceWidth: check.width,
    sourceHeight: check.height,
  };
}

/**
 * Create a perturbed offscreen canvas copy of `img` for the Wild Invariance Lab:
 *   "flip" | "crop75" | "crop50" | "grayscale" | "blur" | "bright"
 */
export function createPerturbedCanvas(img, kind) {
  const natW = img.naturalWidth || img.width || 224;
  const natH = img.naturalHeight || img.height || 224;
  const { width, height } = computeBoundedDimensions(natW, natH, 384);
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) throw new Error("2D canvas context unavailable.");

  ctx.fillStyle = "rgb(255, 255, 255)";
  ctx.fillRect(0, 0, width, height);

  if (kind === "flip") {
    ctx.save();
    ctx.translate(width, 0);
    ctx.scale(-1, 1);
    ctx.drawImage(img, 0, 0, width, height);
    ctx.restore();
  } else if (kind === "crop75" || kind === "crop50") {
    const frac = kind === "crop50" ? 0.5 : 0.75;
    const sw = Math.max(16, Math.round(natW * frac));
    const sh = Math.max(16, Math.round(natH * frac));
    const sx = Math.floor((natW - sw) / 2);
    const sy = Math.floor((natH - sh) / 2);
    ctx.drawImage(img, sx, sy, sw, sh, 0, 0, width, height);
  } else if (kind === "grayscale") {
    ctx.drawImage(img, 0, 0, width, height);
    const id = ctx.getImageData(0, 0, width, height);
    const d = id.data;
    for (let i = 0; i < d.length; i += 4) {
      const y = Math.round(0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2]);
      d[i] = y;
      d[i + 1] = y;
      d[i + 2] = y;
    }
    ctx.putImageData(id, 0, 0);
  } else if (kind === "blur") {
    ctx.filter = "blur(3px)";
    ctx.drawImage(img, 0, 0, width, height);
    ctx.filter = "none";
  } else if (kind === "bright") {
    ctx.drawImage(img, 0, 0, width, height);
    const id = ctx.getImageData(0, 0, width, height);
    const d = id.data;
    for (let i = 0; i < d.length; i += 4) {
      d[i] = Math.min(255, Math.round(d[i] * 1.28 + 18));
      d[i + 1] = Math.min(255, Math.round(d[i + 1] * 1.28 + 18));
      d[i + 2] = Math.min(255, Math.round(d[i + 2] * 1.28 + 18));
    }
    ctx.putImageData(id, 0, 0);
  } else {
    ctx.drawImage(img, 0, 0, width, height);
  }
  return canvas;
}

// ── Color Ramp & Canvas Visualization Helpers (Zero Raw Hex) ─────────────────

export function plasmaColor(t) {
  const x = Math.max(0, Math.min(1, Number(t) || 0));
  const stops = [
    [13, 8, 135],
    [126, 3, 168],
    [204, 71, 120],
    [248, 149, 64],
    [240, 249, 33],
  ];
  const scaled = x * (stops.length - 1);
  const idx = Math.min(stops.length - 2, Math.floor(scaled));
  const f = scaled - idx;
  const a = stops[idx];
  const b = stops[idx + 1];
  return [
    Math.round(a[0] + (b[0] - a[0]) * f),
    Math.round(a[1] + (b[1] - a[1]) * f),
    Math.round(a[2] + (b[2] - a[2]) * f),
  ];
}

export function drawGridOverlayCanvas(
  canvas,
  source,
  {
    gridSize = GRID_SIZE,
    mode = "patch-sim",
    simGrid = null,
    patchCosToCls = null,
    patchNorms = null,
    pcaRgb = null,
    fgMask = null,
    selectedRow = -1,
    selectedCol = -1,
    opacity = 0.68,
    smooth = true,
    gridLines = false,
    outlierIndices = null,
    maxWidth = 640,
    maxHeight = 640,
  } = {},
) {
  if (!canvas || !source) return null;
  const natW = source.videoWidth ?? source.naturalWidth ?? source.width ?? 0;
  const natH = source.videoHeight ?? source.naturalHeight ?? source.height ?? 0;
  const check = validateImageDimensions(natW, natH);
  if (!check.ok) return null;

  const { width: w, height: h } = computeBoundedDimensions(
    check.width,
    check.height,
    Math.min(maxWidth, maxHeight),
  );
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }

  const ctx = canvas.getContext("2d");
  if (!ctx) return null;

  ctx.fillStyle = "rgb(255, 255, 255)";
  ctx.fillRect(0, 0, w, h);
  ctx.drawImage(source, 0, 0, w, h);

  const g = Math.max(1, Number(gridSize) || GRID_SIZE);
  const n = g * g;
  const alpha = Math.max(0, Math.min(1, Number(opacity) || 0));

  let hasOverlay = false;
  const gridCanvas = document.createElement("canvas");
  gridCanvas.width = g;
  gridCanvas.height = g;
  const gctx = gridCanvas.getContext("2d");
  const imgData = gctx.createImageData(g, g);

  if (mode === "pca" && pcaRgb && pcaRgb.length >= n * 3) {
    hasOverlay = true;
    for (let i = 0; i < n; i++) {
      imgData.data[i * 4] = pcaRgb[i * 3];
      imgData.data[i * 4 + 1] = pcaRgb[i * 3 + 1];
      imgData.data[i * 4 + 2] = pcaRgb[i * 3 + 2];
      imgData.data[i * 4 + 3] = fgMask && !fgMask[i] ? 28 : 255;
    }
  } else {
    let vals = null;
    if (mode === "patch-sim" && simGrid) vals = simGrid;
    else if (mode === "cls-sim" && patchCosToCls) vals = patchCosToCls;
    else if (mode === "patch-norm" && patchNorms) vals = patchNorms;

    if (vals && vals.length >= n) {
      hasOverlay = true;
      let lo = Infinity;
      let hi = -Infinity;
      for (let i = 0; i < n; i++) {
        if (vals[i] < lo) lo = vals[i];
        if (vals[i] > hi) hi = vals[i];
      }
      const span = hi - lo || 1;
      for (let i = 0; i < n; i++) {
        const t = Math.max(0, Math.min(1, (vals[i] - lo) / span));
        const [r, gc, b] = plasmaColor(t);
        imgData.data[i * 4] = r;
        imgData.data[i * 4 + 1] = gc;
        imgData.data[i * 4 + 2] = b;
        imgData.data[i * 4 + 3] = 255;
      }
    }
  }

  if (hasOverlay && alpha > 0) {
    gctx.putImageData(imgData, 0, 0);
    ctx.save();
    ctx.globalAlpha = alpha;
    ctx.imageSmoothingEnabled = Boolean(smooth);
    ctx.drawImage(gridCanvas, 0, 0, w, h);
    ctx.restore();
  }

  const cellW = w / g;
  const cellH = h / g;

  if (gridLines) {
    ctx.save();
    ctx.strokeStyle = "rgb(255 255 255 / 0.38)";
    ctx.lineWidth = 1;
    for (let i = 1; i < g; i++) {
      const x = Math.round(i * cellW) + 0.5;
      const y = Math.round(i * cellH) + 0.5;
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, h);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(w, y);
      ctx.stroke();
    }
    ctx.restore();
  }

  if (outlierIndices && outlierIndices.size > 0) {
    ctx.save();
    ctx.strokeStyle = "rgb(255 215 0)";
    ctx.lineWidth = 2.4;
    for (const idx of outlierIndices) {
      const r = Math.floor(idx / g);
      const c = idx % g;
      ctx.strokeRect(
        c * cellW + 1.5,
        r * cellH + 1.5,
        Math.max(2, cellW - 3),
        Math.max(2, cellH - 3),
      );
    }
    ctx.restore();
  }

  if (selectedRow >= 0 && selectedRow < g && selectedCol >= 0 && selectedCol < g) {
    const x = selectedCol * cellW;
    const y = selectedRow * cellH;
    ctx.save();
    ctx.strokeStyle = "rgb(255 255 255)";
    ctx.lineWidth = 4;
    ctx.strokeRect(x + 1, y + 1, Math.max(2, cellW - 2), Math.max(2, cellH - 2));
    ctx.strokeStyle = "rgb(63 53 232)";
    ctx.lineWidth = 2;
    ctx.strokeRect(x + 1, y + 1, Math.max(2, cellW - 2), Math.max(2, cellH - 2));
    ctx.restore();
  }

  return { width: w, height: h };
}

export function drawCorrespondenceCanvas(
  canvas,
  source,
  {
    gridSize = GRID_SIZE,
    simGrid = null,
    highlightRow = -1,
    highlightCol = -1,
    topMatches = [],
    opacity = 0.56,
    maxWidth = 520,
    maxHeight = 520,
  } = {},
) {
  if (!canvas || !source) return null;
  const res = drawGridOverlayCanvas(canvas, source, {
    gridSize,
    mode: simGrid ? "patch-sim" : "none",
    simGrid,
    selectedRow: highlightRow,
    selectedCol: highlightCol,
    opacity: simGrid ? opacity : 0,
    smooth: true,
    gridLines: false,
    maxWidth,
    maxHeight,
  });
  if (!res) return null;

  const ctx = canvas.getContext("2d");
  if (!ctx || !Array.isArray(topMatches) || !topMatches.length) return res;

  const g = Math.max(1, Number(gridSize) || GRID_SIZE);
  const cellW = res.width / g;
  const cellH = res.height / g;

  ctx.save();
  for (let i = topMatches.length - 1; i >= 0; i--) {
    const m = topMatches[i];
    const x = m.col * cellW;
    const y = m.row * cellH;
    const isTop1 = i === 0;
    ctx.strokeStyle = isTop1 ? "rgb(21 108 50)" : "rgb(255 255 255 / 0.9)";
    ctx.lineWidth = isTop1 ? 3.5 : 2;
    ctx.strokeRect(x + 1, y + 1, Math.max(2, cellW - 2), Math.max(2, cellH - 2));

    const badge = `#${m.rank}`;
    ctx.font = "700 11px ui-monospace, monospace";
    const tw = ctx.measureText(badge).width + 6;
    ctx.fillStyle = isTop1 ? "rgb(21 108 50)" : "rgb(25 24 22 / 0.86)";
    ctx.fillRect(x + 1, Math.max(0, y - 14), tw, 14);
    ctx.fillStyle = "rgb(255, 255, 255)";
    ctx.textBaseline = "top";
    ctx.fillText(badge, x + 4, Math.max(0, y - 13));
  }
  ctx.restore();
  return res;
}

export function eventToPatchCell(canvas, evt, gridSize = GRID_SIZE) {
  const rect = canvas.getBoundingClientRect();
  if (!rect.width || !rect.height) return { row: 0, col: 0 };
  const x = Math.max(0, Math.min(0.9999, (evt.clientX - rect.left) / rect.width));
  const y = Math.max(0, Math.min(0.9999, (evt.clientY - rect.top) / rect.height));
  const g = Math.max(1, Number(gridSize) || GRID_SIZE);
  return {
    row: Math.min(g - 1, Math.max(0, Math.floor(y * g))),
    col: Math.min(g - 1, Math.max(0, Math.floor(x * g))),
  };
}

/** Render DOM-only token norm comparison bars ([CLS], patch median, P95, max outlier). */
export function renderNormBars(container, { clsNorm = 0, diag = null } = {}) {
  if (!container) return;
  if (!diag || !Number.isFinite(diag.patchMedian)) {
    container.replaceChildren();
    return;
  }
  const rows = [
    { label: "[CLS] (tok 0)", value: clsNorm, tone: "cls" },
    { label: "Patch median", value: diag.patchMedian, tone: "patch" },
    { label: "Patch P95", value: diag.patchP95, tone: "patch" },
    {
      label: "Patch max",
      value: diag.patchMax,
      tone: diag.maxToMedianRatio >= 1.5 ? "outlier" : "patch",
    },
  ];
  const maxVal = Math.max(1e-6, ...rows.map((r) => r.value));

  const frag = document.createDocumentFragment();
  for (const r of rows) {
    const row = document.createElement("div");
    row.className = "v-bar-row";

    const lbl = document.createElement("span");
    lbl.className = "v-bar-label";
    lbl.textContent = r.label;

    const track = document.createElement("span");
    track.className = "v-bar-track";

    const fill = document.createElement("span");
    fill.className = r.tone === "outlier"
      ? "v-bar-fill tone-outlier"
      : r.tone === "patch"
      ? "v-bar-fill tone-patch"
      : "v-bar-fill";
    fill.style.inlineSize = `${Math.max(4, Math.min(100, (r.value / maxVal) * 100)).toFixed(1)}%`;
    track.append(fill);

    const val = document.createElement("span");
    val.className = "v-bar-val";
    val.textContent = r.value.toFixed(1);

    row.append(lbl, track, val);
    frag.append(row);
  }
  container.replaceChildren(frag);
}

// ── Tracked Downloads & Cooperative Main-Thread Yield ────────────────────────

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
    if (pendingDownloadUrls.has(url)) {
      pendingDownloadUrls.delete(url);
      try {
        URL.revokeObjectURL(url);
      } catch { /* ignore */ }
    }
  }, 60000);
}

export async function yieldToMain() {
  if (typeof globalThis !== "undefined" && typeof globalThis.scheduler?.yield === "function") {
    await globalThis.scheduler.yield();
  } else {
    await new Promise((resolve) => setTimeout(resolve, 0));
  }
}
