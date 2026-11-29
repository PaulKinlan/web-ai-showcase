// Browser UI, Canvas rendering, WebGL probe, media input, and Worker clients for
// MediaPipe ObjectDetector. Strictly safe DOM APIs only and zero raw hex color literals.

import { SupersededError, WorkerClient } from "../../lib/worker-protocol.js";
import {
  buildCanvasFilter,
  computeCropRect,
  DEFAULT_VARIANT_ID,
  detectWebGLSupport,
  normalizeMediaPipeDetections,
  validateImageDimensions,
  WORKER_DETECTION_FLOOR,
} from "./object-detector-core.mjs";

export function yieldToMain() {
  if (typeof globalThis.scheduler?.yield === "function") {
    return globalThis.scheduler.yield();
  }
  return new Promise((resolve) => setTimeout(resolve, 0));
}

export function probeWebGL() {
  if (typeof document === "undefined") {
    return { available: false, version: null, reason: "Document unavailable." };
  }
  return detectWebGLSupport(() => document.createElement("canvas"));
}

export function renderWebGLNotice(container, probe) {
  if (!container) return;
  if (probe?.available) {
    container.hidden = true;
    container.replaceChildren();
    return;
  }
  container.hidden = false;
  container.className = "od-webgl-alert";
  container.setAttribute("role", "alert");
  const strong = document.createElement("strong");
  strong.textContent = "WebGL required for MediaPipe ObjectDetector: ";
  const msg = document.createElement("span");
  msg.textContent =
    probe?.reason ||
    "WebGL is unavailable in this browser. Enable hardware acceleration or WebGL to run live on-device object detection. No synthetic or canned boxes are shown.";
  container.replaceChildren(strong, msg);
}

export function getThemePalette() {
  if (typeof document === "undefined" || typeof getComputedStyle !== "function") {
    return {
      accent: "CanvasText",
      good: "CanvasText",
      warn: "CanvasText",
      bad: "CanvasText",
      ink: "CanvasText",
      surface: "Canvas",
    };
  }
  const styles = getComputedStyle(document.documentElement);
  const read = (name, fallback) => styles.getPropertyValue(name).trim() || fallback;
  return {
    accent: read("--accent", "Highlight"),
    good: read("--good", "Highlight"),
    warn: read("--warn", "Highlight"),
    bad: read("--bad", "Highlight"),
    ink: read("--color", "CanvasText"),
    accentInk: read("--accent-ink", "HighlightText"),
    surface: read("--bg-raised", "Canvas"),
  };
}

export class ObjectDetectorEngine {
  constructor(client, info) {
    this.client = client;
    this.info = info || {};
    this.disposed = false;
  }

  static async create({
    variantId = DEFAULT_VARIANT_ID,
    runningMode = "IMAGE",
    scoreThreshold = WORKER_DETECTION_FLOOR,
    maxResults = 40,
    categoryAllowlist = [],
    categoryDenylist = [],
    onProgress,
  } = {}) {
    const gl = probeWebGL();
    if (!gl.available) {
      throw new Error(gl.reason);
    }
    const client = new WorkerClient({
      url: new URL("./worker.js", import.meta.url),
      name: `mediapipe-object-detector-${variantId}`,
      maxInFlight: 1,
      maxQueue: 1,
      module: false,
    });
    await client.ready;
    try {
      const { result } = await client.request(
        "configure",
        {
          variantId,
          runningMode,
          scoreThreshold,
          maxResults,
          categoryAllowlist,
          categoryDenylist,
        },
        { onProgress },
      );
      return new ObjectDetectorEngine(client, result);
    } catch (error) {
      client.terminate();
      throw error;
    }
  }

  async updateOptions(opts = {}) {
    if (this.disposed) throw new Error("ObjectDetector has been released from memory.");
    const { result } = await this.client.request("updateOptions", opts, { channel: "options" });
    return result;
  }

  async detect(source, opts = {}) {
    if (this.disposed) return null;
    const width = source?.naturalWidth || source?.videoWidth || source?.width || 0;
    const height = source?.naturalHeight || source?.videoHeight || source?.height || 0;
    const check = validateImageDimensions(width, height);
    if (!check.ok) throw new Error(check.reason);

    const bitmap = await createImageBitmap(source);
    try {
      const { result } = await this.client.request(
        "detect",
        {
          bitmap,
          runningMode: opts.runningMode || "IMAGE",
          timestampMs: opts.timestampMs,
          applyOptions: Boolean(opts.applyOptions),
          scoreThreshold: opts.scoreThreshold,
          maxResults: opts.maxResults,
          categoryAllowlist: opts.categoryAllowlist,
          categoryDenylist: opts.categoryDenylist,
        },
        { transfer: [bitmap], channel: opts.channel || "detect" },
      );
      if (this.disposed) return null;
      const { detections, nanCount } = normalizeMediaPipeDetections(
        result.detections,
        result.width,
        result.height,
      );
      return {
        detections,
        nanCount,
        inferenceMs: result.inferenceMs,
        width: result.width,
        height: result.height,
        variantId: result.variantId,
        delegate: result.delegate,
        runningMode: result.runningMode,
      };
    } catch (error) {
      if (
        this.disposed ||
        error instanceof SupersededError ||
        error?.name === "AbortError"
      ) {
        return null;
      }
      throw error;
    }
  }

  terminate() {
    this.disposed = true;
    return this.client.terminate();
  }
}

/**
 * Reuses the built Stage 2 MobileNetV3-Small worker (../../mobilenetv3-small-100-lamb-in1k/worker.js)
 * for fine-grained 1,000-class ImageNet classification on cropped detections.
 */
export class MobileNetV3StageClient {
  constructor(workerUrl) {
    this.workerUrl =
      workerUrl || new URL("../mobilenetv3-small-100-lamb-in1k/worker.js", import.meta.url);
    this.worker = null;
    this.ready = false;
    this.device = "wasm";
    this.pending = new Map();
    this.nextId = 1;
    this.loadPromise = null;
    this.disposed = false;
  }

  async load(onProgress) {
    if (this.ready && this.worker && !this.disposed) {
      return { device: this.device };
    }
    this.disposed = false;
    if (this.loadPromise) return this.loadPromise;

    this.loadPromise = new Promise((resolve, reject) => {
      const worker = new Worker(this.workerUrl, { type: "module" });
      this.worker = worker;

      worker.addEventListener("message", (event) => {
        const msg = event.data || {};
        if (msg.type === "progress") {
          onProgress?.(msg.p);
          return;
        }
        if (msg.type === "ready") {
          this.ready = true;
          this.device = msg.device || "wasm";
          resolve({ device: this.device });
          return;
        }
        if (msg.type === "result") {
          const entry = this.pending.get(msg.id);
          if (entry) {
            this.pending.delete(msg.id);
            entry.resolve(msg);
          }
          return;
        }
        if (msg.type === "error") {
          if (msg.id && this.pending.has(msg.id)) {
            const entry = this.pending.get(msg.id);
            this.pending.delete(msg.id);
            entry.reject(new Error(msg.message || "MobileNetV3 inference failed."));
          } else if (!this.ready) {
            reject(new Error(msg.message || "MobileNetV3 failed to load."));
          }
        }
      });

      worker.addEventListener("error", (err) => {
        const error = new Error(err?.message || "MobileNetV3 worker crashed.");
        if (!this.ready) reject(error);
        for (const [, entry] of this.pending) entry.reject(error);
        this.pending.clear();
      });

      worker.postMessage({ type: "load" });
    }).finally(() => {
      this.loadPromise = null;
    });

    return this.loadPromise;
  }

  async classify(imageDataUrl, topK = 3) {
    if (this.disposed || !this.worker || !this.ready) {
      throw new Error("MobileNetV3 classifier is not loaded.");
    }
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.worker.postMessage({ type: "run", id, image: imageDataUrl, topK });
    });
  }

  dispose() {
    this.disposed = true;
    this.ready = false;
    for (const [, entry] of this.pending) {
      const err = new Error("MobileNetV3 released from memory.");
      err.isDisposed = true;
      entry.reject(err);
    }
    this.pending.clear();
    try {
      this.worker?.terminate?.();
    } catch { /* ignore */ }
    this.worker = null;
  }
}

export function decodeImage(src) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.decoding = "async";
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error("The selected image could not be decoded."));
    img.src = src;
  });
}

export function resolveAssetUrl(relPath, prefix = "../../") {
  if (/^(?:https?:|blob:|data:|\/)/i.test(relPath)) return relPath;
  return `${prefix}${relPath}`;
}

export function renderSampleStrip(container, samples, activeId, onSelect, { prefix = "../../" } = {}) {
  if (!container) return;
  const frag = document.createDocumentFragment();
  for (const sample of samples) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "od-sample-btn";
    btn.dataset.sampleId = sample.id;
    btn.setAttribute("aria-pressed", String(sample.id === activeId));
    btn.setAttribute("aria-label", `Use sample photo: ${sample.label} (${sample.alt})`);

    const img = document.createElement("img");
    img.src = resolveAssetUrl(sample.path, prefix);
    img.alt = "";
    img.width = 38;
    img.height = 38;
    img.loading = sample.id === activeId ? "eager" : "lazy";

    const text = document.createElement("span");
    text.textContent = sample.label;

    btn.append(img, text);
    btn.addEventListener("click", () => {
      for (const peer of container.querySelectorAll("button[data-sample-id]")) {
        peer.setAttribute("aria-pressed", String(peer === btn));
      }
      onSelect(sample);
    });
    frag.append(btn);
  }
  container.replaceChildren(frag);
}

export function updateCreditLine(el, sample) {
  if (!el) return;
  if (!sample) {
    el.textContent = "Source: local user image — stays strictly on this device.";
    return;
  }
  el.textContent = `Photo: ${sample.label} — ${sample.creator} (${sample.license}).`;
}

export function wireImageInput({ fileInput, dropZone, onFiles, onError, multiple = false }) {
  async function handleList(fileList) {
    const files = Array.from(fileList || []).filter(Boolean);
    if (!files.length) return;
    const images = files.filter((f) => !f.type || f.type.startsWith("image/"));
    if (!images.length) {
      onError?.("Please choose a valid image file (PNG, JPEG, WebP, AVIF, or GIF).");
      return;
    }
    try {
      await onFiles(multiple ? images : [images[0]]);
    } catch (err) {
      onError?.(err?.message || "Could not load the selected image.");
    }
  }

  if (fileInput) {
    fileInput.addEventListener("change", () => {
      const files = fileInput.files;
      if (files?.length) void handleList(files);
      fileInput.value = "";
    });
  }

  if (dropZone) {
    for (const ev of ["dragenter", "dragover"]) {
      dropZone.addEventListener(ev, (e) => {
        e.preventDefault();
        dropZone.classList.add("is-drag");
      });
    }
    for (const ev of ["dragleave", "drop"]) {
      dropZone.addEventListener(ev, () => {
        dropZone.classList.remove("is-drag");
      });
    }
    dropZone.addEventListener("drop", (e) => {
      e.preventDefault();
      const files = e.dataTransfer?.files;
      if (files?.length) void handleList(files);
    });
  }

  const onPaste = (e) => {
    if (e.defaultPrevented) return;
    const t = e.target;
    if (
      (t?.tagName === "INPUT" && t.type !== "file") ||
      t?.tagName === "TEXTAREA" ||
      t?.isContentEditable
    ) {
      return;
    }
    const items = Array.from(e.clipboardData?.items || []);
    const imgFiles = items
      .filter((it) => it.type.startsWith("image/"))
      .map((it) => it.getAsFile())
      .filter(Boolean);
    if (imgFiles.length) {
      e.preventDefault();
      void handleList(imgFiles);
    }
  };
  document.addEventListener("paste", onPaste);
  return () => document.removeEventListener("paste", onPaste);
}

export function createCameraController({ videoEl, statusEl, onStateChange }) {
  let stream = null;
  let seq = 0;

  function setCamStatus(msg, isErr = false) {
    if (!statusEl) return;
    statusEl.textContent = msg;
    statusEl.classList.remove("ok", "err");
    if (isErr) statusEl.classList.add("err");
  }

  async function open() {
    if (stream) return true;
    const mySeq = ++seq;
    if (!navigator.mediaDevices?.getUserMedia) {
      setCamStatus("Camera API (getUserMedia) is unavailable in this browser or context.", true);
      onStateChange?.(false);
      return false;
    }
    setCamStatus("Requesting camera permission…");
    try {
      const s = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "environment", width: { ideal: 960 }, height: { ideal: 640 } },
        audio: false,
      });
      if (mySeq !== seq) {
        for (const t of s.getTracks()) t.stop();
        return false;
      }
      stream = s;
      if (videoEl) {
        videoEl.srcObject = stream;
        await videoEl.play();
      }
      setCamStatus("Camera active — frames stay strictly on this device.");
      onStateChange?.(true);
      return true;
    } catch (err) {
      setCamStatus(`Camera unavailable: ${err?.message || String(err)}`, true);
      onStateChange?.(false);
      return false;
    }
  }

  function close() {
    seq++;
    if (stream) {
      for (const track of stream.getTracks()) track.stop();
      stream = null;
    }
    if (videoEl) {
      videoEl.pause?.();
      videoEl.srcObject = null;
    }
    setCamStatus("Camera closed.");
    onStateChange?.(false);
  }

  function snapshotToCanvas() {
    if (!stream || !videoEl || !videoEl.videoWidth || !videoEl.videoHeight) {
      throw new Error("Camera stream is not ready yet.");
    }
    const c = document.createElement("canvas");
    c.width = videoEl.videoWidth;
    c.height = videoEl.videoHeight;
    c.getContext("2d").drawImage(videoEl, 0, 0, c.width, c.height);
    return c;
  }

  globalThis.addEventListener("pagehide", close, { once: true });

  return {
    open,
    close,
    snapshotToCanvas,
    isOpen: () => Boolean(stream),
  };
}

export function renderTransformedCanvas(source, { brightness = 100, contrast = 100, blurPx = 0, scale = 1 } = {}) {
  const srcW = source.naturalWidth || source.videoWidth || source.width;
  const srcH = source.naturalHeight || source.videoHeight || source.height;
  const clampedScale = Math.max(0.2, Math.min(1.0, Number(scale) || 1));
  const w = Math.max(32, Math.round(srcW * clampedScale));
  const h = Math.max(32, Math.round(srcH * clampedScale));

  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d");
  ctx.filter = buildCanvasFilter({ brightness, contrast, blurPx });
  ctx.drawImage(source, 0, 0, w, h);
  ctx.filter = "none";
  return canvas;
}

export function drawDetectionsCanvas(
  canvas,
  source,
  detections = [],
  { selectedId = null, redactLabels = null, showLabels = true } = {},
) {
  if (!canvas || !source) return;
  const w = source.naturalWidth || source.videoWidth || source.width;
  const h = source.naturalHeight || source.videoHeight || source.height;
  if (!w || !h) return;

  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d");
  ctx.drawImage(source, 0, 0, w, h);

  const palette = getThemePalette();
  const redactSet = redactLabels instanceof Set ? redactLabels : null;

  // Optional privacy redaction pass (pixelates/blurs chosen classes locally on canvas)
  if (redactSet && redactSet.size > 0) {
    for (const d of detections) {
      if (!redactSet.has(d.label)) continue;
      ctx.save();
      ctx.beginPath();
      ctx.rect(d.xmin, d.ymin, d.width, d.height);
      ctx.clip();
      ctx.filter = `blur(${Math.max(10, Math.round(Math.min(w, h) * 0.025))}px)`;
      ctx.drawImage(source, 0, 0, w, h);
      ctx.restore();
    }
  }

  const baseLine = Math.max(2, Math.round(Math.min(w, h) * 0.004));
  const fontSize = Math.max(13, Math.round(Math.min(w, h) * 0.024));
  const strokes = [palette.accent, palette.good, palette.warn, palette.bad];

  ctx.font = `600 ${fontSize}px system-ui, -apple-system, sans-serif`;
  ctx.textBaseline = "top";

  for (let i = 0; i < detections.length; i++) {
    const d = detections[i];
    const isSelected = selectedId && d.id === selectedId;
    const color = isSelected ? palette.accent : strokes[i % strokes.length];

    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = isSelected ? baseLine * 1.8 : baseLine;
    ctx.strokeRect(d.xmin, d.ymin, d.width, d.height);

    if (showLabels) {
      const text = `${d.label} ${Math.round(d.score * 100)}%`;
      const padX = Math.max(5, Math.round(fontSize * 0.35));
      const padY = Math.max(3, Math.round(fontSize * 0.2));
      const metrics = ctx.measureText(text);
      const plateW = Math.ceil(metrics.width + padX * 2);
      const plateH = Math.ceil(fontSize + padY * 2);
      const px = Math.min(Math.max(0, d.xmin), Math.max(0, w - plateW));
      const py = d.ymin - plateH >= 0 ? d.ymin - plateH : Math.min(h - plateH, d.ymin + 2);

      ctx.fillStyle = color;
      ctx.fillRect(px, py, plateW, plateH);
      ctx.fillStyle = palette.accentInk || palette.surface;
      ctx.fillText(text, px + padX, py + padY);
    }
    ctx.restore();
  }
}

export function renderBoxOverlayButtons(layerEl, detections, imgWidth, imgHeight, selectedId, onSelect) {
  if (!layerEl) return;
  const focusedId = document.activeElement?.dataset?.boxId || null;
  const frag = document.createDocumentFragment();
  const w = Math.max(1, Number(imgWidth) || 1);
  const h = Math.max(1, Number(imgHeight) || 1);

  for (const d of detections || []) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "od-box-hotspot";
    btn.dataset.boxId = d.id;
    btn.setAttribute("aria-pressed", String(d.id === selectedId));
    btn.setAttribute(
      "aria-label",
      `Inspect detection #${d.rank}: ${d.label}, ${Math.round(d.score * 100)}% confidence`,
    );
    btn.style.left = `${(d.xmin / w) * 100}%`;
    btn.style.top = `${(d.ymin / h) * 100}%`;
    btn.style.width = `${(d.width / w) * 100}%`;
    btn.style.height = `${(d.height / h) * 100}%`;
    btn.addEventListener("click", () => onSelect(d));
    frag.append(btn);
  }

  layerEl.replaceChildren(frag);
  if (focusedId) {
    layerEl.querySelector(`button[data-box-id="${CSS.escape(focusedId)}"]`)?.focus({
      preventScroll: true,
    });
  }
}

export function renderBoxChips(listEl, detections, selectedId, onSelect) {
  if (!listEl) return;
  const focusedId = document.activeElement?.dataset?.chipBoxId || null;
  if (!detections || !detections.length) {
    const p = document.createElement("p");
    p.className = "muted";
    p.textContent = "No objects above the current threshold.";
    listEl.replaceChildren(p);
    return;
  }
  const frag = document.createDocumentFragment();
  for (const d of detections) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "od-box-chip";
    btn.dataset.chipBoxId = d.id;
    btn.setAttribute("aria-pressed", String(d.id === selectedId));
    const lbl = document.createElement("span");
    lbl.textContent = `#${d.rank} ${d.label}`;
    const sc = document.createElement("span");
    sc.className = "od-score";
    sc.textContent = `${(d.score * 100).toFixed(1)}%`;
    btn.append(lbl, sc);
    btn.addEventListener("click", () => onSelect(d));
    frag.append(btn);
  }
  listEl.replaceChildren(frag);
  if (focusedId) {
    listEl.querySelector(`button[data-chip-box-id="${CSS.escape(focusedId)}"]`)?.focus({
      preventScroll: true,
    });
  }
}

export function renderHistogram(container, bins) {
  if (!container) return;
  const max = Math.max(1, ...(bins || []).map((b) => b.count));
  const wrap = document.createElement("div");
  wrap.className = "od-hist";
  for (const bin of bins || []) {
    const row = document.createElement("div");
    row.className = "od-hist-row";
    const lbl = document.createElement("span");
    lbl.textContent = bin.label;
    const track = document.createElement("div");
    track.className = "od-hist-track";
    const fill = document.createElement("span");
    fill.className = "od-hist-fill";
    fill.style.inlineSize = `${Math.round((bin.count / max) * 100)}%`;
    track.append(fill);
    const cnt = document.createElement("span");
    cnt.textContent = String(bin.count);
    row.append(lbl, track, cnt);
    wrap.append(row);
  }
  container.replaceChildren(wrap);
}

export function cropBoxToDataUrl(source, box, padRatio = 0.08) {
  const srcW = source.naturalWidth || source.videoWidth || source.width;
  const srcH = source.naturalHeight || source.videoHeight || source.height;
  const rect = computeCropRect(box, srcW, srcH, padRatio);
  const c = document.createElement("canvas");
  c.width = rect.width;
  c.height = rect.height;
  c.getContext("2d").drawImage(
    source,
    rect.x,
    rect.y,
    rect.width,
    rect.height,
    0,
    0,
    rect.width,
    rect.height,
  );
  return { dataUrl: c.toDataURL("image/png"), rect };
}

export function downloadTextFile(text, filename, mimeType = "text/plain;charset=utf-8") {
  const blob = new Blob([text], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function downloadCanvasPng(canvas, filename) {
  return new Promise((resolve) => {
    canvas.toBlob((blob) => {
      if (!blob) return resolve(false);
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = filename;
      a.click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
      resolve(true);
    }, "image/png");
  });
}
