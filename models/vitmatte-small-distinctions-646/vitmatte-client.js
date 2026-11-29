// Shared browser-side client helpers for ViTMatte-Small (Distinctions-646).
// Pure DOM construction — every DOM node is built explicitly with createElement / textContent.

import {
  BACKDROP_PRESETS,
  compositeAlphaRgba,
  computeBoundedDims,
  DEFAULT_MAX_EDGE,
  DEVICE,
  DTYPE,
  paintTrimapStroke,
  SAMPLE_PHOTOS,
  TRIMAP_BG,
  TRIMAP_FG,
  TRIMAP_UNKNOWN,
} from "./vitmatte-core.mjs";

const pendingUrls = new Set();

export function revokePendingDownloads() {
  for (const url of pendingUrls) {
    try {
      URL.revokeObjectURL(url);
    } catch { /* ignore */ }
  }
  pendingUrls.clear();
}

export function yieldToMain() {
  if (typeof globalThis.scheduler?.yield === "function") {
    return globalThis.scheduler.yield();
  }
  return new Promise((resolve) => setTimeout(resolve, 0));
}

export function resolveMediaUrl(assetPath, depthToRoot = "../../") {
  const clean = String(assetPath || "").replace(/^\/+/, "");
  return `${depthToRoot}media/${clean}`;
}

export function loadImageElement(src) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.decoding = "async";
    img.crossOrigin = "anonymous";
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error(`Could not load image: ${src}`));
    img.src = src;
  });
}

export async function loadSamplePhoto(sample, depthToRoot = "../../") {
  try {
    return await loadImageElement(resolveMediaUrl(sample.asset, depthToRoot));
  } catch {
    return await loadImageElement(
      resolveMediaUrl(sample.fallbackAsset || sample.asset, depthToRoot),
    );
  }
}

export async function loadImageFile(file) {
  if (!file || !file.type?.startsWith("image/")) {
    throw new Error("Please select a valid image file (PNG, JPEG, or WebP).");
  }
  const url = URL.createObjectURL(file);
  try {
    return await loadImageElement(url);
  } finally {
    URL.revokeObjectURL(url);
  }
}

/**
 * Draw an HTMLImageElement / HTMLVideoElement / ImageBitmap into an aspect-preserving working frame,
 * flattening any transparent PNG pixels onto opaque warm paper so matting never receives black alpha.
 */
export function prepareWorkingFrame(source, maxEdge = DEFAULT_MAX_EDGE) {
  const natW = source.naturalWidth || source.videoWidth || source.width;
  const natH = source.naturalHeight || source.videoHeight || source.height;
  const { width, height } = computeBoundedDims(natW, natH, maxEdge);

  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  // Flatten transparent inputs onto opaque warm off-white paper before matting
  ctx.fillStyle = "rgb(249, 248, 244)";
  ctx.fillRect(0, 0, width, height);
  ctx.drawImage(source, 0, 0, width, height);

  const imageData = ctx.getImageData(0, 0, width, height);
  const rgba = new Uint8ClampedArray(imageData.data);
  const rgb = new Uint8Array(width * height * 3);
  for (let i = 0, p = 0; i < rgba.length; i += 4, p += 3) {
    rgb[p] = rgba[i];
    rgb[p + 1] = rgba[i + 1];
    rgb[p + 2] = rgba[i + 2];
  }

  return {
    width,
    height,
    naturalWidth: natW,
    naturalHeight: natH,
    rgba,
    rgb,
    canvas,
  };
}

export function frameToDataUrl(frame, type = "image/jpeg", quality = 0.94) {
  return frame.canvas.toDataURL(type, quality);
}

/** Render rights-verified sample thumbnail strip using explicit DOM nodes. */
export function renderSampleStrip(
  container,
  samples = SAMPLE_PHOTOS,
  { activeId = samples[0]?.id, depthToRoot = "../../", onSelect } = {},
) {
  const buttons = [];
  const frag = document.createDocumentFragment();

  samples.forEach((sample, idx) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "vm-sample";
    btn.dataset.sample = sample.id;
    btn.setAttribute("aria-pressed", sample.id === activeId ? "true" : "false");

    const img = document.createElement("img");
    img.src = resolveMediaUrl(sample.asset, depthToRoot);
    img.alt = sample.alt;
    img.width = 48;
    img.height = 36;
    if (idx === 0) {
      img.setAttribute("fetchpriority", "high");
    } else {
      img.loading = "lazy";
    }

    const span = document.createElement("span");
    span.className = "vm-sample-label";
    span.textContent = sample.shortLabel || sample.label;

    btn.append(img, span);
    btn.addEventListener("click", () => {
      for (const b of buttons) {
        b.setAttribute("aria-pressed", b === btn ? "true" : "false");
      }
      onSelect?.(sample);
    });

    buttons.push(btn);
    frag.append(btn);
  });

  container.replaceChildren(frag);
  return {
    setActive(id) {
      for (const b of buttons) {
        b.setAttribute("aria-pressed", b.dataset.sample === id ? "true" : "false");
      }
    },
    setDisabled(disabled) {
      for (const b of buttons) b.disabled = !!disabled;
    },
  };
}

/** Draw source photo with calm, legible translucent trimap tint overlay. */
export function renderTrimapCanvas(
  canvas,
  srcCanvas,
  trimap,
  width,
  height,
  overlayOpacity = 0.52,
) {
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, width, height);
  ctx.drawImage(srcCanvas, 0, 0, width, height);

  if (!trimap || overlayOpacity <= 0) return;

  const overlay = ctx.createImageData(width, height);
  const d = overlay.data;
  const aFg = Math.round(overlayOpacity * 110);
  const aUnk = Math.round(overlayOpacity * 175);
  const aBg = Math.round(overlayOpacity * 155);

  for (let i = 0; i < trimap.length; i++) {
    const v = trimap[i];
    const o = i * 4;
    if (v >= 200) {
      // Definite FG: crisp emerald-green highlight
      d[o] = 28;
      d[o + 1] = 152;
      d[o + 2] = 84;
      d[o + 3] = aFg;
    } else if (v <= 55) {
      // Definite BG: quiet slate veil
      d[o] = 28;
      d[o + 1] = 30;
      d[o + 2] = 38;
      d[o + 3] = aBg;
    } else {
      // Unknown transition band: warm amber wash
      d[o] = 228;
      d[o + 1] = 152;
      d[o + 2] = 24;
      d[o + 3] = aUnk;
    }
  }

  const tmp = document.createElement("canvas");
  tmp.width = width;
  tmp.height = height;
  tmp.getContext("2d").putImageData(overlay, 0, 0);
  ctx.drawImage(tmp, 0, 0);
}

/** Draw pure 3-value grayscale trimap (0 = black BG, 128 = gray Unknown, 255 = white FG). */
export function renderPureTrimapCanvas(canvas, trimap, width, height) {
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
  const ctx = canvas.getContext("2d");
  const imgData = ctx.createImageData(width, height);
  const d = imgData.data;
  for (let i = 0; i < trimap.length; i++) {
    const v = trimap[i];
    const o = i * 4;
    d[o] = v;
    d[o + 1] = v;
    d[o + 2] = v;
    d[o + 3] = 255;
  }
  ctx.putImageData(imgData, 0, 0);
}

/** Composite RGBA photo + alpha matte over a backdrop preset onto a canvas. */
export function renderCompositeCanvas(
  canvas,
  srcRgba,
  alpha,
  width,
  height,
  backdrop = BACKDROP_PRESETS[0],
  opts = {},
) {
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
  const ctx = canvas.getContext("2d");
  const comp = compositeAlphaRgba(srcRgba, alpha, width, height, backdrop, opts);
  ctx.putImageData(new ImageData(comp, width, height), 0, 0);
}

/** Render per-pixel alpha difference heatmap (blue = subtle, amber = moderate, red = strong delta). */
export function renderDeltaHeatmapCanvas(canvas, alphaA, alphaB, width, height) {
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
  const ctx = canvas.getContext("2d");
  const imgData = ctx.createImageData(width, height);
  const d = imgData.data;
  const total = width * height;
  for (let i = 0; i < total; i++) {
    const diff = Math.abs(alphaA[i] - alphaB[i]);
    const t = diff / 255;
    const o = i * 4;
    if (diff < 6) {
      d[o] = 30;
      d[o + 1] = 32;
      d[o + 2] = 38;
    } else if (t < 0.35) {
      const k = t / 0.35;
      d[o] = Math.round(45 + k * 195);
      d[o + 1] = Math.round(115 + k * 85);
      d[o + 2] = Math.round(215 - k * 145);
    } else {
      const k = Math.min(1, (t - 0.35) / 0.65);
      d[o] = Math.round(240 - k * 25);
      d[o + 1] = Math.round(200 - k * 155);
      d[o + 2] = Math.round(70 - k * 42);
    }
    d[o + 3] = 255;
  }
  ctx.putImageData(imgData, 0, 0);
}

/** Render 16-bin alpha histogram bars using pure DOM nodes. */
export function renderAlphaHistogram(container, hist) {
  const maxVal = Math.max(1, ...hist);
  const wrap = document.createElement("div");
  wrap.className = "vm-hist";
  wrap.setAttribute("role", "img");
  wrap.setAttribute(
    "aria-label",
    "16-bin alpha distribution histogram from 0.0 background to 1.0 foreground",
  );

  hist.forEach((count, bin) => {
    const col = document.createElement("div");
    col.className = "vm-hist-col";
    const pct = Math.max(2, Math.round((count / maxVal) * 100));
    const bar = document.createElement("div");
    bar.className = bin === 0
      ? "vm-hist-bar is-bg"
      : bin === 15
      ? "vm-hist-bar is-fg"
      : "vm-hist-bar is-soft";
    bar.style.blockSize = `${pct}%`;
    bar.title = `Bin ${bin} (${Math.round((bin / 16) * 100)}–${
      Math.round(((bin + 1) / 16) * 100)
    }%): ${count.toLocaleString()} px`;
    col.append(bar);
    wrap.append(col);
  });

  const axis = document.createElement("div");
  axis.className = "vm-hist-axis";
  const l0 = document.createElement("span");
  l0.textContent = "0.0 (BG)";
  const l1 = document.createElement("span");
  l1.textContent = "0.5 (Soft hair/fur edges)";
  const l2 = document.createElement("span");
  l2.textContent = "1.0 (FG)";
  axis.append(l0, l1, l2);

  container.replaceChildren(wrap, axis);
}

/** Export true transparent RGBA PNG using canvas.toBlob with deterministic URL cleanup. */
export async function exportTransparentPng(
  srcRgba,
  alpha,
  width,
  height,
  filename = "vitmatte-cutout.png",
) {
  const c = document.createElement("canvas");
  c.width = width;
  c.height = height;
  const ctx = c.getContext("2d");
  const rgba = compositeAlphaRgba(srcRgba, alpha, width, height, { kind: "transparent" });
  ctx.putImageData(new ImageData(rgba, width, height), 0, 0);

  const blob = await new Promise((resolve) => c.toBlob(resolve, "image/png"));
  if (!blob) throw new Error("Browser failed to encode PNG cutout.");
  const url = URL.createObjectURL(blob);
  pendingUrls.add(url);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => {
    URL.revokeObjectURL(url);
    pendingUrls.delete(url);
  }, 15000);
}

export function downloadTextFile(text, filename, mime = "application/json;charset=utf-8") {
  const blob = new Blob([text], { type: mime });
  const url = URL.createObjectURL(blob);
  pendingUrls.add(url);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => {
    URL.revokeObjectURL(url);
    pendingUrls.delete(url);
  }, 15000);
}

/** Wire drag-and-drop image upload without stopPropagation pitfalls. */
export function wireDropZone(zoneEl, onFiles) {
  if (!zoneEl) return () => {};
  const onDragOver = (e) => {
    e.preventDefault();
    zoneEl.classList.add("is-drag");
  };
  const onDragLeave = (e) => {
    if (!zoneEl.contains(e.relatedTarget)) {
      zoneEl.classList.remove("is-drag");
    }
  };
  const onDrop = (e) => {
    e.preventDefault();
    zoneEl.classList.remove("is-drag");
    const files = Array.from(e.dataTransfer?.files || []).filter((f) =>
      f.type?.startsWith("image/")
    );
    if (files.length) onFiles(files);
  };
  zoneEl.addEventListener("dragover", onDragOver);
  zoneEl.addEventListener("dragleave", onDragLeave);
  zoneEl.addEventListener("drop", onDrop);
  return () => {
    zoneEl.removeEventListener("dragover", onDragOver);
    zoneEl.removeEventListener("dragleave", onDragLeave);
    zoneEl.removeEventListener("drop", onDrop);
  };
}

/** Wire Ctrl/Cmd+V image paste globally (respecting defaultPrevented). */
export function wirePasteImage(onFile) {
  const onPaste = (e) => {
    if (e.defaultPrevented) return;
    const items = Array.from(e.clipboardData?.items || []);
    const imgItem = items.find((item) => item.type?.startsWith("image/"));
    if (!imgItem) return;
    const file = imgItem.getAsFile();
    if (file) onFile(file);
  };
  window.addEventListener("paste", onPaste);
  return () => window.removeEventListener("paste", onPaste);
}

/**
 * Interactive pointer-events Trimap Brush controller with undo history (max 20 snapshots).
 * Maps CSS pointer coordinates accurately to intrinsic canvas pixels.
 */
export function createTrimapPainter(canvas, { getState, onStrokeUpdate, onStrokeCommit }) {
  let drawing = false;
  let lastX = 0;
  let lastY = 0;
  let strokeSnapshot = null;

  function toCanvasCoords(e) {
    const rect = canvas.getBoundingClientRect();
    const scaleX = canvas.width / Math.max(1, rect.width);
    const scaleY = canvas.height / Math.max(1, rect.height);
    return {
      x: (e.clientX - rect.left) * scaleX,
      y: (e.clientY - rect.top) * scaleY,
    };
  }

  function brushValue(tool) {
    if (tool === "fg") return TRIMAP_FG;
    if (tool === "bg") return TRIMAP_BG;
    return TRIMAP_UNKNOWN;
  }

  const onPointerDown = (e) => {
    if (e.button !== 0 && e.pointerType === "mouse") return;
    const st = getState();
    if (!st || !st.trimap || st.locked) return;
    e.preventDefault();
    canvas.setPointerCapture?.(e.pointerId);
    drawing = true;
    strokeSnapshot = new Uint8Array(st.trimap);
    const { x, y } = toCanvasCoords(e);
    lastX = x;
    lastY = y;
    paintTrimapStroke(
      st.trimap,
      st.width,
      st.height,
      x,
      y,
      x,
      y,
      st.brushRadius,
      brushValue(st.tool),
    );
    onStrokeUpdate?.();
  };

  const onPointerMove = (e) => {
    if (!drawing) return;
    const st = getState();
    if (!st || !st.trimap || st.locked) return;
    e.preventDefault();
    const { x, y } = toCanvasCoords(e);
    paintTrimapStroke(
      st.trimap,
      st.width,
      st.height,
      lastX,
      lastY,
      x,
      y,
      st.brushRadius,
      brushValue(st.tool),
    );
    lastX = x;
    lastY = y;
    onStrokeUpdate?.();
  };

  const finishStroke = (e) => {
    if (!drawing) return;
    drawing = false;
    try {
      canvas.releasePointerCapture?.(e.pointerId);
    } catch { /* ignore */ }
    if (strokeSnapshot) {
      onStrokeCommit?.(strokeSnapshot);
      strokeSnapshot = null;
    }
  };

  canvas.addEventListener("pointerdown", onPointerDown);
  canvas.addEventListener("pointermove", onPointerMove);
  canvas.addEventListener("pointerup", finishStroke);
  canvas.addEventListener("pointercancel", finishStroke);

  return () => {
    canvas.removeEventListener("pointerdown", onPointerDown);
    canvas.removeEventListener("pointermove", onPointerMove);
    canvas.removeEventListener("pointerup", finishStroke);
    canvas.removeEventListener("pointercancel", finishStroke);
  };
}

/**
 * Dedicated off-main-thread client for models/vitmatte-small-distinctions-646/worker.js.
 * Supports clean load, transferable matte inference, and epoch-safe memory release.
 */
export class VitMatteEngine {
  constructor(workerUrl = new URL("./worker.js", import.meta.url)) {
    this.workerUrl = workerUrl;
    this.worker = null;
    this.ready = false;
    this.reqId = 0;
    this.pending = new Map();
    this.loadWaiters = [];
    this.disposeWaiters = [];
    this.progressCb = null;
  }

  _ensureWorker() {
    if (this.worker) return this.worker;
    const w = new Worker(this.workerUrl, { type: "module" });
    w.addEventListener("message", (e) => this._onMessage(e.data || {}));
    w.addEventListener("error", (e) => {
      const msg = e?.message || "ViTMatte worker encountered an unexpected error.";
      this._rejectAll(new Error(msg));
    });
    this.worker = w;
    return w;
  }

  _rejectAll(err) {
    for (const waiter of this.loadWaiters.splice(0)) waiter.reject(err);
    for (const waiter of this.disposeWaiters.splice(0)) waiter.resolve();
    for (const [, p] of this.pending) p.reject(err);
    this.pending.clear();
  }

  _onMessage(msg) {
    if (msg.type === "progress") {
      this.progressCb?.(msg.p);
    } else if (msg.type === "ready") {
      this.ready = true;
      for (const waiter of this.loadWaiters.splice(0)) {
        waiter.resolve({
          device: msg.device || DEVICE,
          dtype: msg.dtype || DTYPE,
          loadMs: msg.loadMs ?? 0,
        });
      }
    } else if (msg.type === "result") {
      const entry = this.pending.get(msg.id);
      if (entry) {
        this.pending.delete(msg.id);
        entry.resolve(msg);
      } else if (msg.cutout) {
        try {
          msg.cutout.close();
        } catch { /* ignore */ }
      }
    } else if (msg.type === "disposed") {
      this.ready = false;
      for (const waiter of this.disposeWaiters.splice(0)) waiter.resolve();
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "ViTMatte worker error");
      if (msg.id != null && this.pending.has(msg.id)) {
        const entry = this.pending.get(msg.id);
        this.pending.delete(msg.id);
        entry.reject(err);
      } else if (this.loadWaiters.length) {
        for (const waiter of this.loadWaiters.splice(0)) waiter.reject(err);
      } else {
        for (const [, p] of this.pending) p.reject(err);
        this.pending.clear();
      }
    }
  }

  async load(onProgress) {
    this.progressCb = onProgress || null;
    if (this.ready && this.worker) return this;
    const w = this._ensureWorker();
    return new Promise((resolve, reject) => {
      this.loadWaiters.push({ resolve: () => resolve(this), reject });
      w.postMessage({ type: "load" });
    });
  }

  async matte({ width, height, rgb, trimap }) {
    if (!this.worker || !this.ready) {
      throw new Error("ViTMatte model is not initialised yet.");
    }
    const id = ++this.reqId;
    // Clone buffers before transfer so caller retains its original RGB and interactive trimap intact.
    const rgbCopy = new Uint8Array(rgb);
    const trimapCopy = new Uint8Array(trimap);
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.worker.postMessage(
        { type: "matte", id, width, height, rgb: rgbCopy, trimap: trimapCopy },
        [rgbCopy.buffer, trimapCopy.buffer],
      );
    });
  }

  async dispose() {
    this.ready = false;
    this.progressCb = null;
    if (!this.worker) return;
    const w = this.worker;
    const cancelErr = new Error("ViTMatte model released from memory.");
    cancelErr.isDisposed = true;
    for (const waiter of this.loadWaiters.splice(0)) waiter.reject(cancelErr);
    for (const [, p] of this.pending) p.reject(cancelErr);
    this.pending.clear();

    await new Promise((resolve) => {
      const timer = setTimeout(resolve, 1500);
      this.disposeWaiters.push({
        resolve: () => {
          clearTimeout(timer);
          resolve();
        },
      });
      try {
        w.postMessage({ type: "dispose" });
      } catch {
        clearTimeout(timer);
        resolve();
      }
    });

    try {
      w.terminate();
    } catch { /* ignore */ }
    if (this.worker === w) this.worker = null;
  }
}

/**
 * Stage 1 adapter reusing sibling models/ormbg-background-removal/worker.js (44.3 MB WASM q8, Apache-2.0)
 * for automatic foreground mask generation in multi-model/.
 */
export class OrmbgStageClient {
  constructor(workerUrl = new URL("../../ormbg-background-removal/worker.js", import.meta.url)) {
    this.workerUrl = workerUrl;
    this.worker = null;
    this.ready = false;
    this.reqId = 0;
    this.pending = new Map();
    this.loadWaiters = [];
    this.disposeWaiters = [];
    this.progressCb = null;
  }

  _ensureWorker() {
    if (this.worker) return this.worker;
    const w = new Worker(this.workerUrl, { type: "module" });
    w.addEventListener("message", (e) => this._onMessage(e.data || {}));
    w.addEventListener("error", (e) => {
      const err = new Error(e?.message || "ORMBG Stage 1 worker failed.");
      for (const waiter of this.loadWaiters.splice(0)) waiter.reject(err);
      for (const [, p] of this.pending) p.reject(err);
      this.pending.clear();
    });
    this.worker = w;
    return w;
  }

  _onMessage(msg) {
    if (msg.type === "progress") {
      this.progressCb?.(msg.p);
    } else if (msg.type === "ready") {
      this.ready = true;
      for (const waiter of this.loadWaiters.splice(0)) waiter.resolve(this);
    } else if (msg.type === "result") {
      const entry = this.pending.get(msg.id);
      if (entry) {
        this.pending.delete(msg.id);
        entry.resolve(msg);
      } else if (msg.cutout) {
        try {
          msg.cutout.close();
        } catch { /* ignore */ }
      }
    } else if (msg.type === "disposed") {
      this.ready = false;
      for (const waiter of this.disposeWaiters.splice(0)) waiter.resolve();
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "ORMBG Stage 1 error");
      if (msg.id != null && this.pending.has(msg.id)) {
        const entry = this.pending.get(msg.id);
        this.pending.delete(msg.id);
        entry.reject(err);
      } else if (this.loadWaiters.length) {
        for (const waiter of this.loadWaiters.splice(0)) waiter.reject(err);
      } else {
        for (const [, p] of this.pending) p.reject(err);
        this.pending.clear();
      }
    }
  }

  async load(onProgress) {
    this.progressCb = onProgress || null;
    if (this.ready && this.worker) return this;
    const w = this._ensureWorker();
    return new Promise((resolve, reject) => {
      this.loadWaiters.push({ resolve, reject });
      w.postMessage({ type: "load" });
    });
  }

  async segment(imageDataUrl) {
    if (!this.worker || !this.ready) {
      throw new Error("Stage 1 ORMBG model is not initialised yet.");
    }
    const id = ++this.reqId;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.worker.postMessage({ type: "segment", id, image: imageDataUrl });
    });
  }

  async dispose() {
    this.ready = false;
    this.progressCb = null;
    if (!this.worker) return;
    const w = this.worker;
    const cancelErr = new Error("ORMBG Stage 1 released from memory.");
    cancelErr.isDisposed = true;
    for (const waiter of this.loadWaiters.splice(0)) waiter.reject(cancelErr);
    for (const [, p] of this.pending) p.reject(cancelErr);
    this.pending.clear();

    await new Promise((resolve) => {
      const timer = setTimeout(resolve, 1500);
      this.disposeWaiters.push({
        resolve: () => {
          clearTimeout(timer);
          resolve();
        },
      });
      try {
        w.postMessage({ type: "dispose" });
      } catch {
        clearTimeout(timer);
        resolve();
      }
    });

    try {
      w.terminate();
    } catch { /* ignore */ }
    if (this.worker === w) this.worker = null;
  }
}
