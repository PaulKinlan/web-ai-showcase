// Front-end lifecycle-safe Web Worker clients, WebGPU capability banner helper, procedural
// 960x640 document/formula/table/receipt Canvas renderer (zero raster binaries), interactive
// crop & perturbation Canvas transforms, pure-DOM zero-CDN Math AST + Markdown/Table renderer,
// drag-and-drop / paste wiring, and tracked Blob downloads for models/glm-ocr/.
//
// DOM-only node construction (no HTML string sinks), zero raw hex literals, strict FIFO worker queues,
// err.isDisposed = true on dispose, and cooperative scheduler.yield() pacing.

import {
  BGE_DIM,
  BGE_DTYPE,
  BGE_SIZE_MB,
  CATALOGUE_SIZE_MB,
  computeBoundedDimensions,
  cropRectToPixels,
  formatMathPlainText,
  MAX_UPLOAD_BYTES,
  parseLatexToAst,
  PLATE_HEIGHT,
  PLATE_WIDTH,
  Q4_CATALOGUE_SIZE_MB,
  renderDocumentPlate,
  validateImageDimensions,
} from "./glm-core.mjs";

const GLM_OCR_WORKER_URL = new URL("./worker.js", import.meta.url);
const BGE_WORKER_URL = new URL("./bge-worker.js", import.meta.url);

function makeDisposeError(reason) {
  const err = new Error(reason);
  err.isDisposed = true;
  return err;
}

export function yieldToMain() {
  if (typeof globalThis.scheduler?.yield === "function") {
    return globalThis.scheduler.yield();
  }
  return new Promise((resolve) => setTimeout(resolve, 0));
}

// ── 1. WebGPU Capability Probe & Honest #capBanner Disclosure ────────────────

export async function probeWebGpuForGlmOcr() {
  if (typeof navigator === "undefined" || !("gpu" in navigator)) {
    return {
      supported: false,
      hasF16: false,
      dtype: "q4f16",
      sizeMB: CATALOGUE_SIZE_MB,
      vendor: "",
      architecture: "",
      reason: "navigator.gpu is unavailable in this browser",
    };
  }
  try {
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) {
      return {
        supported: false,
        hasF16: false,
        dtype: "q4f16",
        sizeMB: CATALOGUE_SIZE_MB,
        vendor: "",
        architecture: "",
        reason: "navigator.gpu.requestAdapter() returned null — GPU disabled or no WebGPU adapter",
      };
    }
    const hasF16 = Boolean(adapter.features && adapter.features.has("shader-f16"));
    const info = adapter.info || {};
    return {
      supported: true,
      hasF16,
      dtype: hasF16 ? "q4f16" : "q4",
      sizeMB: hasF16 ? CATALOGUE_SIZE_MB : Q4_CATALOGUE_SIZE_MB,
      vendor: info.vendor || "",
      architecture: info.architecture || "",
      reason: "",
    };
  } catch (err) {
    return {
      supported: false,
      hasF16: false,
      dtype: "q4f16",
      sizeMB: CATALOGUE_SIZE_MB,
      vendor: "",
      architecture: "",
      reason: String(err?.message || err),
    };
  }
}

export function renderCapBanner(bannerEl, cap, { multiModelNote = false } = {}) {
  if (!bannerEl) return;
  bannerEl.replaceChildren();
  bannerEl.hidden = false;

  const title = document.createElement("strong");
  const detail = document.createElement("span");

  if (!cap?.supported) {
    bannerEl.className = "glm-cap-banner is-warn";
    title.textContent = "WebGPU Required · CPU WASM Unsupported: ";
    const baseMsg =
      `No active WebGPU adapter detected (${cap?.reason || "adapter unavailable"}). ` +
      "Quantized GLM-OCR (q4f16 658.1 MB / q4 742.4 MB) requires WebGPU because ONNX Runtime Web's " +
      "CPU WASM execution provider fails GatherBlockQuantized(1) (ERROR_CODE: 9) on /model/embed_tokens/Gather_Quant. " +
      "Open this page in Chrome, Edge, or another WebGPU-capable browser with hardware acceleration enabled.";
    detail.textContent = multiModelNote
      ? `${baseMsg} Stage 2 (bge-small-en-v1.5, 34.7 MB CPU WASM) still runs locally on CPU if you want to embed and search custom Markdown text.`
      : baseMsg;
  } else {
    bannerEl.className = "glm-cap-banner is-ok";
    const hw = [cap.vendor, cap.architecture].filter(Boolean).join(" / ");
    const hwLabel = hw ? ` (${hw})` : "";
    if (cap.hasF16) {
      title.textContent = "WebGPU Ready (shader-f16): ";
      detail.textContent =
        `Active WebGPU adapter${hwLabel} supports shader-f16 — GLM-OCR loads q4f16 (~${CATALOGUE_SIZE_MB} MB, 3 ONNX sessions with use_external_data_format: true).`;
    } else {
      title.textContent = "WebGPU Ready (q4 fallback): ";
      detail.textContent =
        `Active WebGPU adapter${hwLabel} lacks shader-f16 — GLM-OCR automatically selects q4 (~${Q4_CATALOGUE_SIZE_MB} MB, 3 ONNX sessions with use_external_data_format: true).`;
    }
  }

  bannerEl.append(title, detail);
}

// ── 2. Shared FIFO Worker Client Base ────────────────────────────────────────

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

// ── 3. GlmOcrEngine (./worker.js) ────────────────────────────────────────────

export class GlmOcrEngine extends FifoWorkerClient {
  constructor({ workerFactory = null } = {}) {
    super({ workerFactory, url: GLM_OCR_WORKER_URL, name: "GLM-OCR" });
    this.device = "webgpu";
    this.dtype = "q4f16";
    this.hasF16 = true;
    this.sizeMB = CATALOGUE_SIZE_MB;
    this.sessions = [];
  }

  _info() {
    return {
      device: this.device,
      dtype: this.dtype,
      hasF16: this.hasF16,
      sizeMB: this.sizeMB,
      sessions: [...this.sessions],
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
        this.device = msg.device || "webgpu";
        this.dtype = msg.dtype || "q4f16";
        this.hasF16 = msg.hasF16 !== false;
        this.sizeMB = Number(msg.sizeMB) || (this.hasF16 ? CATALOGUE_SIZE_MB : Q4_CATALOGUE_SIZE_MB);
        this.sessions = Array.isArray(msg.sessions) ? msg.sessions : [];
        this._resolveReady(this._info());
        break;
      case "token": {
        const job = this._pending.get(msg.id);
        if (job?.onToken) {
          job.onToken({
            text: msg.text || "",
            accumulated: msg.accumulated || "",
            tokenCount: Number(msg.tokenCount) || 0,
          });
        }
        break;
      }
      case "result":
        if (msg.id == null) return;
        this._settle(msg.id, (job) => {
          job.resolve({
            mode: msg.mode || "text",
            promptText: msg.promptText || "Text Recognition:",
            chatPrompt: msg.chatPrompt || "",
            text: String(msg.text || ""),
            generatedTokens: Number(msg.generatedTokens) || 0,
            inputTokens: Number(msg.inputTokens) || 0,
            pixelDims: Array.isArray(msg.pixelDims) ? msg.pixelDims : [],
            imageGridThw: Array.isArray(msg.imageGridThw) ? msg.imageGridThw : [],
            ms: Number(msg.ms) || 0,
            tokPerSec: Number(msg.tokPerSec) || 0,
            device: msg.device || this.device,
            dtype: msg.dtype || this.dtype,
            hasF16: msg.hasF16 !== false,
            sizeMB: Number(msg.sizeMB) || this.sizeMB,
            sessions: Array.isArray(msg.sessions) ? msg.sessions : [...this.sessions],
            imageWidth: Number(msg.imageWidth) || 0,
            imageHeight: Number(msg.imageHeight) || 0,
            nanCount: Number(msg.nanCount) || 0,
          });
        });
        break;
      case "error":
        this._handleError(msg);
        break;
      default:
        break;
    }
  }

  recognize({ dataUrl, mode = "text", maxNewTokens = 448, onToken = null }) {
    if (!this.ready || !this.worker) {
      return Promise.reject(new Error("GLM-OCR is not loaded yet."));
    }
    if (typeof dataUrl !== "string" || !dataUrl.startsWith("data:image/")) {
      return Promise.reject(new Error("recognize() requires a valid image data URL."));
    }
    const id = ++this._id;
    return this._enqueue(
      {
        type: "recognize",
        id,
        dataUrl,
        mode,
        maxNewTokens,
      },
      [],
      { onToken },
    );
  }
}

// ── 4. BgeSmallEngine (./bge-worker.js) ──────────────────────────────────────

export class BgeSmallEngine extends FifoWorkerClient {
  constructor({ workerFactory = null } = {}) {
    super({ workerFactory, url: BGE_WORKER_URL, name: "bge-small-en-v1.5" });
    this.device = "wasm";
    this.dtype = BGE_DTYPE;
    this.dim = BGE_DIM;
    this.sizeMB = BGE_SIZE_MB;
  }

  _info() {
    return {
      device: this.device,
      dtype: this.dtype,
      dim: this.dim,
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
        this.dtype = msg.dtype || BGE_DTYPE;
        this.dim = Number(msg.dim) || BGE_DIM;
        this.sizeMB = Number(msg.sizeMB) || BGE_SIZE_MB;
        this._resolveReady(this._info());
        break;
      case "embeddings":
        if (msg.id == null) return;
        this._settle(msg.id, (job) => {
          job.resolve({
            texts: Array.isArray(msg.texts) ? msg.texts : [],
            embeddings: Array.isArray(msg.embeddings) ? msg.embeddings : [],
            norms: Array.isArray(msg.norms) ? msg.norms : [],
            dim: Number(msg.dim) || this.dim,
            nanCount: Number(msg.nanCount) || 0,
            ms: Number(msg.ms) || 0,
            device: msg.device || this.device,
            dtype: msg.dtype || this.dtype,
          });
        });
        break;
      case "error":
        this._handleError(msg);
        break;
      default:
        break;
    }
  }

  embed(texts) {
    if (!this.ready || !this.worker) {
      return Promise.reject(new Error("bge-small-en-v1.5 is not loaded yet."));
    }
    const list = Array.isArray(texts) ? texts.map((t) => String(t ?? "").trim()).filter(Boolean) : [];
    if (list.length === 0) {
      return Promise.reject(new Error("embed() requires at least one non-empty text passage."));
    }
    const id = ++this._id;
    return this._enqueue({ type: "embed", id, texts: list });
  }
}

// ── 5. Procedural Document Plate, Crop & Perturbation Canvas Helpers ─────────

export function renderPlateCanvas(plateId, width = PLATE_WIDTH, height = PLATE_HEIGHT) {
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d");
  renderDocumentPlate(ctx, plateId, width, height);
  return canvas;
}

export function createThumbCanvas(source, maxW = 144, maxH = 96) {
  const canvas = document.createElement("canvas");
  canvas.width = maxW;
  canvas.height = maxH;
  canvas.className = "glm-thumb-canvas";
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = "rgb(255 255 255)";
  ctx.fillRect(0, 0, maxW, maxH);
  const sw = source.naturalWidth || source.width || maxW;
  const sh = source.naturalHeight || source.height || maxH;
  const scale = Math.min(maxW / sw, maxH / sh);
  const dw = Math.round(sw * scale);
  const dh = Math.round(sh * scale);
  ctx.drawImage(source, Math.round((maxW - dw) / 2), Math.round((maxH - dh) / 2), dw, dh);
  return canvas;
}

export function drawSourceToCanvas(targetCanvas, source, maxSide = 960) {
  const sw = source.naturalWidth || source.width || PLATE_WIDTH;
  const sh = source.naturalHeight || source.height || PLATE_HEIGHT;
  const bounded = computeBoundedDimensions(sw, sh, maxSide);
  targetCanvas.width = bounded.width;
  targetCanvas.height = bounded.height;
  const ctx = targetCanvas.getContext("2d");
  ctx.fillStyle = "rgb(255 255 255)";
  ctx.fillRect(0, 0, bounded.width, bounded.height);
  ctx.drawImage(source, 0, 0, bounded.width, bounded.height);
  return bounded;
}

export function extractCroppedDataUrl(source, normRect = null, maxSide = 1200) {
  const sw = source.naturalWidth || source.width || PLATE_WIDTH;
  const sh = source.naturalHeight || source.height || PLATE_HEIGHT;
  const crop = normRect ? cropRectToPixels(normRect, sw, sh) : { sx: 0, sy: 0, sw, sh };
  const bounded = computeBoundedDimensions(crop.sw, crop.sh, maxSide);
  const out = document.createElement("canvas");
  out.width = bounded.width;
  out.height = bounded.height;
  const ctx = out.getContext("2d");
  ctx.fillStyle = "rgb(255 255 255)";
  ctx.fillRect(0, 0, bounded.width, bounded.height);
  ctx.drawImage(source, crop.sx, crop.sy, crop.sw, crop.sh, 0, 0, bounded.width, bounded.height);
  return {
    dataUrl: out.toDataURL("image/png"),
    width: bounded.width,
    height: bounded.height,
    crop,
    canvas: out,
  };
}

export function renderPerturbedPlateCanvas(
  source,
  kind,
  { angleDeg = 6, fadePct = 52, gridDensity = 24 } = {},
) {
  const sw = source.naturalWidth || source.width || PLATE_WIDTH;
  const sh = source.naturalHeight || source.height || PLATE_HEIGHT;
  const bounded = computeBoundedDimensions(sw, sh, PLATE_WIDTH);
  const W = bounded.width;
  const H = bounded.height;

  const canvas = document.createElement("canvas");
  canvas.width = W;
  canvas.height = H;
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = "rgb(255 255 255)";
  ctx.fillRect(0, 0, W, H);

  if (kind === "rotate") {
    ctx.fillStyle = "rgb(236 234 228)";
    ctx.fillRect(0, 0, W, H);
    ctx.save();
    ctx.translate(W / 2, H / 2);
    ctx.rotate((Number(angleDeg) * Math.PI) / 180);
    ctx.scale(0.92, 0.92);
    ctx.drawImage(source, -W / 2, -H / 2, W, H);
    ctx.restore();
    return canvas;
  }

  ctx.drawImage(source, 0, 0, W, H);

  if (kind === "fade") {
    // Low-contrast photocopy washout + warm aged paper veil
    const alpha = Math.max(0.18, Math.min(0.78, Number(fadePct) / 100));
    ctx.fillStyle = `rgb(236 229 212 / ${alpha.toFixed(2)})`;
    ctx.fillRect(0, 0, W, H);
    return canvas;
  }

  if (kind === "grid") {
    const step = Math.max(16, Math.min(48, Number(gridDensity) || 24));
    ctx.strokeStyle = "rgb(142 168 196 / 0.45)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let x = step; x < W; x += step) {
      ctx.moveTo(x + 0.5, 0);
      ctx.lineTo(x + 0.5, H);
    }
    for (let y = step; y < H; y += step) {
      ctx.moveTo(0, y + 0.5);
      ctx.lineTo(W, y + 0.5);
    }
    ctx.stroke();

    // Deterministic scan speckles (seeded LCG so audit runs are reproducible)
    let seed = 133742;
    ctx.fillStyle = "rgb(72 68 64 / 0.28)";
    for (let i = 0; i < 420; i++) {
      seed = (seed * 1664525 + 1013904223) >>> 0;
      const sx = seed % W;
      seed = (seed * 1664525 + 1013904223) >>> 0;
      const sy = seed % H;
      const r = (seed & 1) + 1;
      ctx.fillRect(sx, sy, r, r);
    }
    return canvas;
  }

  return canvas;
}

// ── 6. Pure-DOM Zero-CDN Math AST & Structured Document/Table Renderer ───────

function renderAstNode(node) {
  if (!node) return document.createTextNode("");
  switch (node.type) {
    case "row": {
      const span = document.createElement("span");
      span.className = "glm-math-row";
      for (const ch of node.children || []) span.append(renderAstNode(ch));
      return span;
    }
    case "frac": {
      const wrap = document.createElement("span");
      wrap.className = "glm-math-frac";
      const num = document.createElement("span");
      num.className = "glm-math-num";
      num.append(renderAstNode(node.num));
      const den = document.createElement("span");
      den.className = "glm-math-den";
      den.append(renderAstNode(node.den));
      wrap.append(num, den);
      return wrap;
    }
    case "sqrt": {
      const wrap = document.createElement("span");
      wrap.className = "glm-math-sqrt";
      if (node.index) {
        const idx = document.createElement("sup");
        idx.className = "glm-math-root-idx";
        idx.append(renderAstNode(node.index));
        wrap.append(idx);
      }
      const rad = document.createElement("span");
      rad.className = "glm-math-rad";
      rad.textContent = "√";
      const body = document.createElement("span");
      body.className = "glm-math-rad-body";
      body.append(renderAstNode(node.body));
      wrap.append(rad, body);
      return wrap;
    }
    case "sup": {
      const wrap = document.createElement("span");
      wrap.className = "glm-math-script";
      const sup = document.createElement("sup");
      sup.className = "glm-math-sup";
      sup.append(renderAstNode(node.sup));
      wrap.append(renderAstNode(node.base), sup);
      return wrap;
    }
    case "sub": {
      const wrap = document.createElement("span");
      wrap.className = "glm-math-script";
      const sub = document.createElement("sub");
      sub.className = "glm-math-sub";
      sub.append(renderAstNode(node.sub));
      wrap.append(renderAstNode(node.base), sub);
      return wrap;
    }
    case "subsup": {
      const wrap = document.createElement("span");
      wrap.className = "glm-math-script";
      const stack = document.createElement("span");
      stack.className = "glm-math-subsup";
      const sup = document.createElement("span");
      sup.className = "glm-math-sup";
      sup.append(renderAstNode(node.sup));
      const sub = document.createElement("span");
      sub.className = "glm-math-sub";
      sub.append(renderAstNode(node.sub));
      stack.append(sup, sub);
      wrap.append(renderAstNode(node.base), stack);
      return wrap;
    }
    case "bigop": {
      const span = document.createElement("span");
      span.className = "glm-math-bigop";
      span.textContent = node.value;
      return span;
    }
    case "func": {
      const span = document.createElement("span");
      span.className = "glm-math-func";
      span.textContent = node.value;
      return span;
    }
    case "op": {
      const span = document.createElement("span");
      span.className = "glm-math-op";
      span.textContent = ` ${node.value} `;
      return span;
    }
    case "ident": {
      const i = document.createElement("var");
      i.className = "glm-math-ident";
      i.textContent = node.value;
      return i;
    }
    case "bold": {
      const strong = document.createElement("strong");
      strong.textContent = node.value;
      return strong;
    }
    case "accent": {
      const span = document.createElement("span");
      span.className = "glm-math-accent";
      span.append(renderAstNode(node.body));
      return span;
    }
    default: {
      const span = document.createElement("span");
      span.textContent = String(node.value || "");
      return span;
    }
  }
}

export function renderMathAstToDom(latex, { display = false } = {}) {
  const ast = parseLatexToAst(latex);
  const el = document.createElement(display ? "div" : "span");
  el.className = display ? "glm-math glm-math-display" : "glm-math glm-math-inline";
  el.setAttribute("role", "math");
  el.setAttribute("aria-label", formatMathPlainText(ast) || String(latex || ""));
  el.append(renderAstNode(ast));
  return el;
}

function appendInlineSegments(parent, segments) {
  for (const seg of segments || []) {
    if (seg.type === "math") {
      parent.append(renderMathAstToDom(seg.value, { display: false }));
    } else {
      parent.append(document.createTextNode(seg.value));
    }
  }
}

export function renderParsedDocumentToDom(container, parsed, { emptyMessage = "Run GLM-OCR to render structured Markdown, LaTeX, and tables." } = {}) {
  if (!container) return;
  if (!parsed || !parsed.blocks || parsed.blocks.length === 0) {
    const p = document.createElement("p");
    p.className = "muted";
    p.style.margin = "0";
    p.textContent = emptyMessage;
    container.replaceChildren(p);
    return;
  }

  const frag = document.createDocumentFragment();
  let tableCount = 0;

  for (const blk of parsed.blocks) {
    if (blk.kind === "heading") {
      const tag = blk.level <= 1 ? "h4" : blk.level === 2 ? "h5" : "h6";
      const h = document.createElement(tag);
      h.className = "glm-doc-heading";
      appendInlineSegments(h, blk.segments);
      frag.append(h);
    } else if (blk.kind === "equation") {
      const card = document.createElement("div");
      card.className = "glm-eq-block";
      card.append(renderMathAstToDom(blk.latex, { display: true }));
      const code = document.createElement("code");
      code.className = "glm-eq-src";
      code.textContent = blk.latex;
      card.append(code);
      frag.append(card);
    } else if (blk.kind === "table") {
      tableCount += 1;
      const wrap = document.createElement("div");
      wrap.className = "glm-table-wrap";
      const table = document.createElement("table");
      table.className = "glm-data-table";
      const cap = document.createElement("caption");
      cap.textContent = `Extracted Table ${tableCount} (${blk.rows.length} rows × ${Math.max(blk.headers.length, blk.rows[0]?.length || 0)} cols)`;
      table.append(cap);

      if (blk.headers.length) {
        const thead = document.createElement("thead");
        const tr = document.createElement("tr");
        for (const col of blk.headers) {
          const th = document.createElement("th");
          th.scope = "col";
          th.textContent = col;
          tr.append(th);
        }
        thead.append(tr);
        table.append(thead);
      }

      const tbody = document.createElement("tbody");
      for (const row of blk.rows) {
        const tr = document.createElement("tr");
        for (const cell of row) {
          const td = document.createElement("td");
          td.textContent = cell;
          tr.append(td);
        }
        tbody.append(tr);
      }
      table.append(tbody);
      wrap.append(table);
      frag.append(wrap);
    } else {
      const p = document.createElement("p");
      p.className = "glm-doc-para";
      appendInlineSegments(p, blk.segments || [{ type: "text", value: blk.raw }]);
      frag.append(p);
    }
  }

  container.replaceChildren(frag);
}

// ── 7. Metric Bars, File Upload, Drag-Drop, Paste & Tracked Blob Downloads ──

export function renderMetricBars(container, items) {
  if (!container) return;
  const frag = document.createDocumentFragment();
  for (const item of items || []) {
    const row = document.createElement("div");
    row.className = "glm-bar-row";

    const head = document.createElement("div");
    head.className = "glm-bar-head";
    const lbl = document.createElement("span");
    lbl.textContent = item.label;
    const val = document.createElement("strong");
    val.textContent = item.displayValue;
    head.append(lbl, val);

    const track = document.createElement("div");
    track.className = "glm-bar-track";
    const fill = document.createElement("div");
    fill.className = `glm-bar-fill ${item.tone ? `is-${item.tone}` : ""}`.trim();
    const pct = Math.max(0, Math.min(100, Number(item.ratio || 0) * 100));
    fill.style.width = `${pct.toFixed(1)}%`;
    track.append(fill);

    row.append(head, track);
    frag.append(row);
  }
  container.replaceChildren(frag);
}

const IMAGE_MIME_RE = /^image\/(png|jpeg|jpg|webp|gif|bmp|avif)$/i;
const IMAGE_EXT_RE = /\.(png|jpe?g|webp|gif|bmp|avif)$/i;

export async function loadUploadedImageFile(file) {
  if (!file) throw new Error("No image file provided.");
  const name = String(file.name || "uploaded-document.png");
  const typeOk = IMAGE_MIME_RE.test(file.type || "") || (!file.type && IMAGE_EXT_RE.test(name));
  if (!typeOk) {
    throw new Error(`Unsupported file "${name}" (${file.type || "unknown type"}). Please upload a PNG, JPEG, or WebP document image.`);
  }
  if (file.size > MAX_UPLOAD_BYTES) {
    throw new Error(`File "${name}" exceeds the ${Math.round(MAX_UPLOAD_BYTES / (1024 * 1024))} MB safety cap.`);
  }

  const objectUrl = URL.createObjectURL(file);
  try {
    const img = await new Promise((resolve, reject) => {
      const el = new Image();
      el.onload = () => resolve(el);
      el.onerror = () => reject(new Error(`Browser could not decode "${name}" as a valid image.`));
      el.src = objectUrl;
    });
    const check = validateImageDimensions(img.naturalWidth, img.naturalHeight);
    if (!check.ok) {
      throw new Error(check.reason);
    }
    return { img, objectUrl, name, width: check.width, height: check.height };
  } catch (err) {
    try { URL.revokeObjectURL(objectUrl); } catch { /* ignore */ }
    throw err;
  }
}

export function wireDropZone({ dropZone, fileInput, onFiles, onReject, isLocked = () => false, multiple = false }) {
  if (fileInput) {
    fileInput.addEventListener("change", () => {
      const files = Array.from(fileInput.files || []);
      fileInput.value = "";
      if (!files.length) return;
      if (isLocked()) {
        onReject?.("Wait for the current OCR pass to finish before replacing the document.", { locked: true });
        return;
      }
      onFiles?.(multiple ? files : [files[0]]);
    });
  }
  if (!dropZone) return;

  dropZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropZone.classList.add("is-dragover");
  });
  dropZone.addEventListener("dragleave", () => {
    dropZone.classList.remove("is-dragover");
  });
  dropZone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropZone.classList.remove("is-dragover");
    if (isLocked()) {
      onReject?.("Wait for the current OCR pass to finish before dropping new files.", { locked: true });
      return;
    }
    const files = Array.from(e.dataTransfer?.files || []);
    if (!files.length) return;
    onFiles?.(multiple ? files : [files[0]]);
  });
}

export function wirePasteImage({ onFiles, onReject, isLocked = () => false, multiple = false }) {
  document.addEventListener("paste", (e) => {
    const targetTag = String(e.target?.tagName || "").toUpperCase();
    if (targetTag === "INPUT" || targetTag === "TEXTAREA") return;
    const files = [];
    for (const item of Array.from(e.clipboardData?.items || [])) {
      if (item.kind === "file") {
        const f = item.getAsFile();
        if (f) files.push(f);
      }
    }
    if (!files.length) return;
    e.preventDefault();
    if (isLocked()) {
      onReject?.("Wait for the current OCR pass to finish before pasting an image.", { locked: true });
      return;
    }
    onFiles?.(multiple ? files : [files[0]]);
  });
}

const pendingBlobUrls = new Set();

export function triggerBlobDownload(blob, filename) {
  const url = URL.createObjectURL(blob);
  pendingBlobUrls.add(url);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => {
    if (pendingBlobUrls.has(url)) {
      pendingBlobUrls.delete(url);
      try { URL.revokeObjectURL(url); } catch { /* ignore */ }
    }
  }, 5000);
}

export function revokePendingDownloads() {
  for (const url of pendingBlobUrls) {
    try { URL.revokeObjectURL(url); } catch { /* ignore */ }
  }
  pendingBlobUrls.clear();
}
