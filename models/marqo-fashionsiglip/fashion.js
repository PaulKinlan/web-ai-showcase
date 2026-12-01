// Browser client utilities for Marqo/marqo-fashionSigLIP (Apache-2.0) on a local Transformers.js 4.3.2
// worker, plus the Stage 1 client that reuses the BUILT models/segformer-b0-clothes/worker.js.
//
// Invariants:
//   - FIFO outbound serialisation (<= 1 in-flight op per worker), per-request ids
//   - Worker-identity guards + fatal error/messageerror teardown so Retry spawns a clean worker
//   - dispose() rejects pending work with cancelledByEpoch (no spurious error flashes)
//   - Zero HTML string injection (DOM builders only), zero raw hex colours
//   - Cooperative yieldToMain() (scheduler.yield with setTimeout(0) fallback)

import {
  APPAREL_SCENES,
  BACKEND_PLANS,
  calibrateScores,
  chooseBackendPlan,
  countNonFinite,
  SEG_DTYPE,
  SEG_SIZE_MB,
  STREET_BACKGROUND,
  validateImageDimensions,
  validateUploadMeta,
} from "./fashion-core.mjs";
import { renderProceduralOutfit } from "../segformer-b0-clothes/segformer.js";

const SIGLIP_WORKER_URL = new URL("./worker.js", import.meta.url);
const SEGFORMER_WORKER_URL = new URL("../segformer-b0-clothes/worker.js", import.meta.url);

export async function yieldToMain() {
  if (typeof globalThis.scheduler?.yield === "function") {
    await globalThis.scheduler.yield();
    return;
  }
  await new Promise((resolve) => setTimeout(resolve, 0));
}

export function resolveMediaUrl(repoRelativePath, depthFromRoot = 2) {
  return `${"../".repeat(Math.max(0, depthFromRoot))}${String(repoRelativePath || "").replace(/^\/+/, "")}`;
}

function makeCancelError(message) {
  const err = new Error(message);
  err.cancelledByEpoch = true;
  err.isDisposed = true;
  return err;
}

export function isDisposedError(err) {
  return Boolean(err?.cancelledByEpoch || err?.isDisposed);
}

// ── Backend capability probe (WebGPU q4f16 needs an adapter WITH shader-f16) ─────────────────────

export async function detectBackendPlan({ search = globalThis.location?.search || "" } = {}) {
  const forceWasm = new URLSearchParams(search).get("backend") === "wasm";
  let hasAdapter = false;
  let shaderF16 = false;
  let adapterNote = "navigator.gpu unavailable";
  if (!forceWasm && typeof navigator !== "undefined" && navigator.gpu) {
    try {
      const adapter = await navigator.gpu.requestAdapter();
      if (adapter) {
        hasAdapter = true;
        shaderF16 = adapter.features?.has?.("shader-f16") === true;
        const info = adapter.info || {};
        adapterNote = `${info.vendor || "gpu"}${info.architecture ? `/${info.architecture}` : ""} · shader-f16: ${shaderF16}`;
      } else {
        adapterNote = "navigator.gpu present but no adapter";
      }
    } catch (err) {
      adapterNote = `WebGPU adapter request failed: ${err?.message || err}`;
    }
  } else if (forceWasm) {
    adapterNote = "?backend=wasm forced CPU WASM";
  }
  const plan = chooseBackendPlan({ hasAdapter, shaderF16, forceWasm });
  return { ...plan, hasAdapter, shaderF16, adapterNote, forced: forceWasm };
}

// ── Generic FIFO worker client ───────────────────────────────────────────────────────────────────

class FifoWorkerClient {
  constructor({ url, name, workerFactory = null }) {
    this._url = url;
    this._name = name;
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.onProgress = null;
    this._loadWaiters = [];
    this._pending = new Map();
    this._queue = [];
    this._inFlight = null;
    this._id = 0;
    this.readyInfo = null;
  }

  _ensureWorker() {
    if (this.worker) return this.worker;
    const worker = this._workerFactory
      ? this._workerFactory(this._url)
      : new Worker(this._url, { type: "module" });
    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardown(err);
    };
    worker.addEventListener("message", (ev) => {
      if (this.worker !== worker) return;
      this._onMessage(ev.data);
    });
    worker.addEventListener("error", (ev) => {
      onFatal(new Error(ev?.message || `${this._name} worker crashed or failed to start`));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error(`${this._name} worker sent an unreadable message`));
    });
    this.worker = worker;
    return worker;
  }

  _teardown(err, { sendDispose = false } = {}) {
    this.ready = false;
    this.readyInfo = null;
    const w = this.worker;
    this.worker = null;
    if (w) {
      if (sendDispose) {
        try { w.postMessage({ type: "dispose" }); } catch { /* ignore */ }
      }
      try { w.terminate(); } catch { /* ignore */ }
    }
    const waiters = this._loadWaiters;
    this._loadWaiters = [];
    for (const x of waiters) x.reject(err);
    const pending = [...this._pending.values()];
    this._pending.clear();
    for (const p of pending) p.reject(err);
    const queued = this._queue;
    this._queue = [];
    for (const q of queued) q.reject(err);
    this._inFlight = null;
  }

  _resolveReady(info) {
    this.ready = true;
    this.readyInfo = info;
    const waiters = this._loadWaiters;
    this._loadWaiters = [];
    for (const w of waiters) w.resolve(info);
    this._pump();
  }

  _settle(id, value, isError = false) {
    const entry = this._pending.get(id);
    if (!entry) return false;
    this._pending.delete(id);
    this._inFlight = null;
    if (isError) entry.reject(value);
    else entry.resolve(value);
    this._pump();
    return true;
  }

  _onMessage(msg) {
    if (!msg) return;
    if (msg.type === "progress") {
      this.onProgress?.(msg.p || msg.progress);
      return;
    }
    if (msg.type === "error") {
      const err = new Error(msg.message || `${this._name} worker error`);
      if (msg.id == null || !this._settle(msg.id, err, true)) this._teardown(err);
      return;
    }
    this._handle(msg);
  }

  _startLoad(worker) {
    worker.postMessage({ type: "load" });
  }

  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) return Promise.resolve(this.readyInfo);
    const needStart = this._loadWaiters.length === 0;
    const promise = new Promise((resolve, reject) => this._loadWaiters.push({ resolve, reject }));
    if (needStart) this._startLoad(this._ensureWorker());
    return promise;
  }

  _enqueue(buildPayload) {
    return new Promise((resolve, reject) => {
      this._queue.push({ buildPayload, resolve, reject });
      this._pump();
    });
  }

  _pump() {
    if (this._inFlight || !this._queue.length || !this.worker || !this.ready) return;
    const next = this._queue.shift();
    const id = ++this._id;
    const { msg, transfer } = next.buildPayload(id);
    this._inFlight = id;
    this._pending.set(id, { resolve: next.resolve, reject: next.reject, meta: msg.meta || null });
    if (transfer?.length) this.worker.postMessage(msg, transfer);
    else this.worker.postMessage(msg);
  }

  dispose(reason = `${this._name} released from memory`) {
    this._teardown(makeCancelError(reason), { sendDispose: true });
  }
}

// ── FashionSigLIPEngine ──────────────────────────────────────────────────────────────────────────

export class FashionSigLIPEngine extends FifoWorkerClient {
  constructor({ workerFactory = null, plan = BACKEND_PLANS.wasm } = {}) {
    super({ url: SIGLIP_WORKER_URL, name: "Marqo-FashionSigLIP", workerFactory });
    this.plan = plan;
  }

  setPlan(plan) {
    this.plan = plan;
  }

  _startLoad(worker) {
    worker.postMessage({ type: "load", device: this.plan.device, dtype: this.plan.dtype });
  }

  _handle(msg) {
    if (msg.type === "ready") {
      this._resolveReady({
        device: msg.device,
        dtype: msg.dtype,
        initMs: msg.initMs ?? 0,
        sizeMB: msg.dtype === "q4f16" ? BACKEND_PLANS.webgpu.sizeMB : BACKEND_PLANS.wasm.sizeMB,
      });
      return;
    }
    if (msg.type === "scored") {
      this._settle(msg.id, {
        results: (msg.results || []).map((r) => ({
          cosines: r.cosines,
          embedding: r.embedding instanceof Float32Array ? r.embedding : new Float32Array(r.embedding || []),
          visionMs: r.visionMs ?? 0,
          nanCount: (r.nanCount ?? 0) + countNonFinite(r.cosines || []),
        })),
        textMs: msg.textMs ?? 0,
        textEncoded: msg.textEncoded ?? 0,
        textCached: msg.textCached ?? 0,
        inputDims: msg.inputDims || null,
        textDims: msg.textDims || null,
        visionDims: msg.visionDims || null,
        pixelDims: msg.pixelDims || null,
        nanCount: msg.nanCount ?? 0,
        device: msg.device,
        dtype: msg.dtype,
      });
    }
  }

  /** Score N RGBA images against the prompt list. Buffers are copied then transferred. */
  score(images, prompts) {
    if (!Array.isArray(prompts) || prompts.length === 0) {
      return Promise.reject(new Error("Supply at least one FashionSigLIP text probe."));
    }
    for (const img of images) validateImageDimensions(img.width, img.height);
    return this._enqueue((id) => {
      const copies = images.map((img) => new Uint8ClampedArray(img.rgba));
      return {
        msg: {
          type: "score",
          id,
          prompts: [...prompts],
          images: copies.map((c, i) => ({ rgbaBuffer: c.buffer, width: images[i].width, height: images[i].height })),
        },
        transfer: copies.map((c) => c.buffer),
      };
    });
  }

  /** Convenience: score one image and return the calibration table. */
  async classify(image, tags, calibrationOpts = {}) {
    const out = await this.score([image], tags.map((t) => t.prompt));
    const r = out.results[0];
    return { ...out, result: r, calibration: calibrateScores(r.cosines, tags, calibrationOpts) };
  }
}

// ── Stage 1 client: reuses the built models/segformer-b0-clothes/worker.js ───────────────────────

export class SegFormerStageClient extends FifoWorkerClient {
  constructor({ workerFactory = null } = {}) {
    super({ url: SEGFORMER_WORKER_URL, name: "SegFormer-B0 Clothes", workerFactory });
  }

  _handle(msg) {
    if (msg.type === "ready") {
      this._resolveReady({ device: msg.device || "wasm", dtype: msg.dtype || SEG_DTYPE, initMs: msg.initMs ?? 0, sizeMB: SEG_SIZE_MB });
      return;
    }
    if (msg.type === "segmented") {
      try { msg.overlayBitmap?.close?.(); } catch { /* ignore */ }
      this._settle(msg.id, {
        width: msg.width,
        height: msg.height,
        inputSize: msg.inputSize,
        pixelDims: msg.pixelDims,
        logitsDims: msg.logitsDims,
        classMap: new Uint8Array(msg.classMapBuffer),
        confMap: new Uint8Array(msg.confMapBuffer),
        nanCount: msg.nanCount ?? 0,
        elapsedMs: msg.elapsedMs ?? 0,
        device: msg.device || "wasm",
        dtype: msg.dtype || SEG_DTYPE,
      });
    }
  }

  segment({ rgba, width, height, inputSize = 512 }) {
    validateImageDimensions(width, height);
    return this._enqueue((id) => {
      const copy = new Uint8ClampedArray(rgba);
      return {
        msg: { type: "segment", id, rgbaBuffer: copy.buffer, width, height, inputSize },
        transfer: [copy.buffer],
      };
    });
  }
}

// ── Image loading & canvas helpers ───────────────────────────────────────────────────────────────

export function loadImageElement(src) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.decoding = "async";
    img.onload = () => {
      if (!img.naturalWidth || !img.naturalHeight) reject(new Error("Image decoded with zero dimensions."));
      else resolve(img);
    };
    img.onerror = () => reject(new Error(`Could not decode image from ${src}`));
    img.src = src;
  });
}

export function prepareWorkingCanvas(source, maxDim = 512) {
  const origWidth = source.naturalWidth || source.width;
  const origHeight = source.naturalHeight || source.height;
  validateImageDimensions(origWidth, origHeight);
  const scale = Math.min(1, maxDim / Math.max(origWidth, origHeight));
  const width = Math.max(16, Math.round(origWidth * scale));
  const height = Math.max(16, Math.round(origHeight * scale));
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(source, 0, 0, width, height);
  return { rgba: new Uint8ClampedArray(ctx.getImageData(0, 0, width, height).data), width, height, origWidth, origHeight };
}

export async function loadSceneBundle(scene, depthFromRoot = 2, maxDim = 512) {
  if (scene.kind === "procedural") {
    const canvas = document.createElement("canvas");
    canvas.width = 512;
    canvas.height = 640;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    renderProceduralOutfit(ctx, scene.id, 512, 640);
    const full = { rgba: new Uint8ClampedArray(ctx.getImageData(0, 0, 512, 640).data), width: 512, height: 640 };
    if (maxDim >= 640) return { ...full, origWidth: 512, origHeight: 640 };
    return prepareWorkingCanvas(canvas, maxDim);
  }
  const img = await loadImageElement(resolveMediaUrl(scene.file, depthFromRoot));
  return prepareWorkingCanvas(img, maxDim);
}

export async function loadStreetBackground(depthFromRoot = 2, maxDim = 512) {
  const img = await loadImageElement(resolveMediaUrl(STREET_BACKGROUND.file, depthFromRoot));
  return prepareWorkingCanvas(img, maxDim);
}

export async function loadUploadedImageFile(file) {
  if (!file) throw new Error("No file selected.");
  validateUploadMeta({ name: file.name || "", type: file.type || "", size: file.size || 0 });
  const objectUrl = URL.createObjectURL(file);
  try {
    const img = await loadImageElement(objectUrl);
    validateImageDimensions(img.naturalWidth, img.naturalHeight);
    return { img, name: file.name || "uploaded-photo" };
  } catch (err) {
    throw new Error(`Could not decode "${file.name}" as a valid image (${err?.message || err}).`);
  } finally {
    URL.revokeObjectURL(objectUrl);
  }
}

export function renderRgbaToCanvas(canvas, rgba, width, height) {
  canvas.width = width;
  canvas.height = height;
  canvas.getContext("2d").putImageData(new ImageData(new Uint8ClampedArray(rgba), width, height), 0, 0);
}

const thumbCache = new Map();
export function sceneThumbnailUrl(scene, depthFromRoot = 2) {
  if (scene.kind !== "procedural") return resolveMediaUrl(scene.file, depthFromRoot);
  if (thumbCache.has(scene.id)) return thumbCache.get(scene.id);
  const full = document.createElement("canvas");
  full.width = 256;
  full.height = 320;
  renderProceduralOutfit(full.getContext("2d"), scene.id, 256, 320);
  const t = document.createElement("canvas");
  t.width = 160;
  t.height = 120;
  const g = t.getContext("2d");
  g.fillStyle = "rgb(245 241 233)";
  g.fillRect(0, 0, 160, 120);
  const s = Math.min(160 / 256, 120 / 320);
  g.drawImage(full, (160 - 256 * s) / 2, (120 - 320 * s) / 2, 256 * s, 320 * s);
  const url = t.toDataURL("image/png");
  thumbCache.set(scene.id, url);
  return url;
}

/** Build a rights-safe scene picker strip (img alt + label); onPick(scene). */
export function buildSceneStrip(host, { scenes = APPAREL_SCENES, activeId, depthFromRoot = 2, onPick }) {
  host.replaceChildren(
    ...scenes.map((s) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "sample-btn";
      btn.dataset.sample = s.id;
      btn.setAttribute("aria-pressed", String(s.id === activeId));
      const img = document.createElement("img");
      img.src = sceneThumbnailUrl(s, depthFromRoot);
      img.alt = s.alt;
      img.width = 160;
      img.height = 120;
      img.loading = "lazy";
      img.decoding = "async";
      const lbl = document.createElement("span");
      lbl.className = "sample-lbl";
      lbl.textContent = s.label;
      btn.append(img, lbl);
      btn.addEventListener("click", () => onPick(s));
      return btn;
    }),
  );
}

export function markActiveScene(host, id) {
  for (const b of host.querySelectorAll(".sample-btn")) b.setAttribute("aria-pressed", String(b.dataset.sample === id));
}

/** Render horizontal probability bars (DOM builders only). rows: {label, value(0..1), detail, emphasis}. */
export function renderBars(host, rows, { emptyText = "No scores yet." } = {}) {
  if (!rows.length) {
    const p = document.createElement("p");
    p.className = "muted fs-empty";
    p.textContent = emptyText;
    host.replaceChildren(p);
    return;
  }
  host.replaceChildren(
    ...rows.map((r) => {
      const row = document.createElement("div");
      row.className = r.emphasis ? "fs-bar-row is-top" : "fs-bar-row";
      const head = document.createElement("div");
      head.className = "fs-bar-head";
      const name = document.createElement("span");
      name.className = "fs-bar-label";
      name.textContent = r.label;
      const val = document.createElement("span");
      val.className = "fs-mono";
      val.textContent = r.detail;
      head.append(name, val);
      const track = document.createElement("div");
      track.className = "fs-bar-track";
      const fill = document.createElement("div");
      fill.className = r.tone === "warn" ? "fs-bar-fill is-warn" : r.tone === "alt" ? "fs-bar-fill is-alt" : "fs-bar-fill";
      fill.style.width = `${Math.max(0.5, Math.min(100, (r.value || 0) * 100))}%`;
      track.append(fill);
      row.append(head, track);
      return row;
    }),
  );
}

/** Build a <table> with caption + th scopes (DOM builders only). */
export function renderTable(host, { caption, columns, rows }) {
  const table = document.createElement("table");
  table.className = "fs-table";
  const cap = document.createElement("caption");
  cap.textContent = caption;
  const thead = document.createElement("thead");
  const hr = document.createElement("tr");
  for (const c of columns) {
    const th = document.createElement("th");
    th.scope = "col";
    th.textContent = c;
    hr.append(th);
  }
  thead.append(hr);
  const tbody = document.createElement("tbody");
  for (const r of rows) {
    const tr = document.createElement("tr");
    r.forEach((cell, i) => {
      const el = document.createElement(i === 0 ? "th" : "td");
      if (i === 0) el.scope = "row";
      el.textContent = cell == null ? "" : String(cell);
      tr.append(el);
    });
    tbody.append(tr);
  }
  table.append(cap, thead, tbody);
  const wrap = document.createElement("div");
  wrap.className = "fs-table-wrap";
  wrap.tabIndex = 0;
  wrap.setAttribute("role", "region");
  wrap.setAttribute("aria-label", caption);
  wrap.append(table);
  host.replaceChildren(wrap);
}

// ── Drag-drop / paste / export helpers ───────────────────────────────────────────────────────────

export function wireImageDropAndPaste({ dropZone, fileInput, multiple = false, onFiles }) {
  fileInput?.addEventListener("change", () => {
    const files = [...(fileInput.files || [])];
    fileInput.value = "";
    if (files.length) onFiles(multiple ? files : [files[0]]);
  });
  if (dropZone) {
    dropZone.addEventListener("dragover", (ev) => {
      ev.preventDefault();
      dropZone.classList.add("is-dragover");
    });
    dropZone.addEventListener("dragleave", () => dropZone.classList.remove("is-dragover"));
    dropZone.addEventListener("drop", (ev) => {
      ev.preventDefault();
      dropZone.classList.remove("is-dragover");
      const files = [...(ev.dataTransfer?.files || [])];
      if (files.length) onFiles(multiple ? files : [files[0]]);
    });
  }
  window.addEventListener("paste", (ev) => {
    const files = [...(ev.clipboardData?.items || [])]
      .filter((it) => it.kind === "file")
      .map((it) => it.getAsFile())
      .filter(Boolean);
    if (files.length) onFiles(multiple ? files : [files[0]]);
  });
}

const pendingBlobUrls = new Set();

export function exportTextFile(content, filename, mimeType) {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  pendingBlobUrls.add(url);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  setTimeout(() => {
    URL.revokeObjectURL(url);
    pendingBlobUrls.delete(url);
  }, 5000);
  return blob.size;
}

export function revokePendingDownloads() {
  for (const url of pendingBlobUrls) {
    try { URL.revokeObjectURL(url); } catch { /* ignore */ }
  }
  pendingBlobUrls.clear();
}

export function formatDims(d) {
  return Array.isArray(d) ? `[${d.join(", ")}]` : "–";
}
