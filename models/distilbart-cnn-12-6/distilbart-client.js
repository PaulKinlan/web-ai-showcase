// Front-end lifecycle-safe Web Worker clients and DOM-only rendering helpers for DistilBART CNN 12-6.
//
// Exports:
//   - DistilBartEngine: FIFO worker client for models/distilbart-cnn-12-6/worker.js (362.31 MB q8 WASM)
//   - ZeroShotEntailmentClient: FIFO worker client reusing ../../models/zero-shot-text/worker.js
//     (Xenova/nli-deberta-v3-xsmall, 87.25 MB q8 WASM)
//   - DOM-only rendering, canvas decode timeline, file/drag/paste intake & export utilities.

import {
  ARCHITECTURE_NAME,
  D_MODEL,
  DECODER_LAYERS,
  DEFAULT_LENGTH_PENALTY,
  DEFAULT_MAX_LENGTH,
  DEFAULT_MIN_LENGTH,
  DEFAULT_NUM_BEAMS,
  ENCODER_LAYERS,
  MAX_POSITION_EMBEDDINGS,
  STAGE2_DTYPE,
  STAGE2_SIZE_MB,
  VOCAB_SIZE,
  WASM_DTYPE,
  WASM_SIZE_MB,
} from "./distilbart-core.mjs";

const DISTILBART_WORKER_URL = new URL("./worker.js", import.meta.url);
const ZERO_SHOT_WORKER_URL = new URL(
  "../../models/zero-shot-text/worker.js",
  import.meta.url,
);

function makeDisposedError(message) {
  const err = new Error(message || "Model released from memory");
  err.isDisposed = true;
  return err;
}

class FifoWorkerClientBase {
  constructor({ workerFactory = null, url, name }) {
    this._workerFactory = workerFactory;
    this._url = url;
    this._name = name;
    this.worker = null;
    this.ready = false;
    this._loading = false;
    this._loadWaiters = [];
    this._pending = new Map();
    this._queue = [];
    this._inFlight = null;
    this._id = 0;
    this.onProgress = null;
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
    this._loading = false;
    const w = this.worker;
    this.worker = null;
    if (w) {
      if (sendDispose) {
        try {
          w.postMessage({ type: "dispose" });
        } catch {
          // Worker already closing.
        }
      }
      try {
        w.terminate();
      } catch {
        // Worker already terminated.
      }
    }
    this._rejectAll(err);
  }

  _rejectAll(err) {
    const waiters = this._loadWaiters;
    this._loadWaiters = [];
    for (const w of waiters) w.reject(err);

    const pending = [...this._pending.values()];
    this._pending.clear();
    this._inFlight = null;
    for (const p of pending) p.reject(err);

    const queued = this._queue;
    this._queue = [];
    for (const q of queued) q.reject(err);
  }

  _pumpQueue() {
    if (this._inFlight != null || !this._queue.length || !this.worker || !this.ready) return;
    const job = this._queue.shift();
    this._inFlight = job.id;
    this._pending.set(job.id, job);
    this.worker.postMessage(job.payload);
  }

  _enqueue(buildPayload, callbacks = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error(`${this._name} is not initialised yet.`));
    }
    const id = ++this._id;
    const payload = { ...buildPayload, id };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, resolve, reject, ...callbacks });
      this._pumpQueue();
    });
  }

  _resolveJob(id, msg) {
    if (id == null) return false;
    const job = this._pending.get(id);
    if (!job) return false;
    this._pending.delete(id);
    if (this._inFlight === id) this._inFlight = null;
    job.resolve(msg);
    this._pumpQueue();
    return true;
  }

  _handleErrorMessage(msg) {
    const err = new Error(msg.message || `${this._name} worker error`);
    if (msg.id != null) {
      const job = this._pending.get(msg.id);
      if (!job) return;
      this._pending.delete(msg.id);
      if (this._inFlight === msg.id) this._inFlight = null;
      job.reject(err);
      this._pumpQueue();
    } else if (!this.ready || this._loadWaiters.length > 0) {
      this._teardownWorker(err);
    } else {
      const firstKey = this._pending.keys().next().value;
      if (firstKey != null) {
        const job = this._pending.get(firstKey);
        this._pending.delete(firstKey);
        if (this._inFlight === firstKey) this._inFlight = null;
        job.reject(err);
        this._pumpQueue();
      }
    }
  }
}

// ── 1. DistilBART CNN 12-6 Worker Client ─────────────────────────────────────

export class DistilBartEngine extends FifoWorkerClientBase {
  constructor({ workerFactory = null } = {}) {
    super({ workerFactory, url: DISTILBART_WORKER_URL, name: "DistilBART CNN 12-6" });
    this.device = "wasm";
    this.dtype = WASM_DTYPE;
    this.sizeMB = WASM_SIZE_MB;
    this.architecture = ARCHITECTURE_NAME;
    this.vocabSize = VOCAB_SIZE;
    this.encoderLayers = ENCODER_LAYERS;
    this.decoderLayers = DECODER_LAYERS;
    this.dModel = D_MODEL;
    this.maxPositions = MAX_POSITION_EMBEDDINGS;
  }

  _info() {
    return {
      device: this.device,
      dtype: this.dtype,
      sizeMB: this.sizeMB,
      architecture: this.architecture,
      vocabSize: this.vocabSize,
      encoderLayers: this.encoderLayers,
      decoderLayers: this.decoderLayers,
      dModel: this.dModel,
      maxPositions: this.maxPositions,
    };
  }

  _onMessage(msg) {
    if (!msg || typeof msg !== "object") return;
    if (msg.type === "progress") {
      this.onProgress?.(msg.p);
    } else if (msg.type === "stream") {
      if (msg.id == null) return;
      this._pending.get(msg.id)?.onStream?.(msg.text);
    } else if (msg.type === "step") {
      if (msg.id == null) return;
      this._pending.get(msg.id)?.onStep?.(msg.done, msg.total, msg.stepLabel);
    } else if (msg.type === "ready") {
      this.ready = true;
      this._loading = false;
      this.device = msg.device || "wasm";
      this.dtype = msg.dtype || WASM_DTYPE;
      this.sizeMB = msg.sizeMB ?? WASM_SIZE_MB;
      this.architecture = msg.architecture || ARCHITECTURE_NAME;
      this.vocabSize = msg.vocabSize ?? VOCAB_SIZE;
      this.encoderLayers = msg.encoderLayers ?? ENCODER_LAYERS;
      this.decoderLayers = msg.decoderLayers ?? DECODER_LAYERS;
      this.dModel = msg.dModel ?? D_MODEL;
      this.maxPositions = msg.maxPositions ?? MAX_POSITION_EMBEDDINGS;

      const info = this._info();
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      for (const w of waiters) w.resolve(info);
      this._pumpQueue();
    } else if (msg.type === "summaryResult" || msg.type === "compareResult") {
      this._resolveJob(msg.id, msg);
    } else if (msg.type === "error") {
      this._handleErrorMessage(msg);
    }
  }

  /** Coalesced load() for Xenova/distilbart-cnn-12-6 (362.31 MB WASM q8). */
  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) {
      return Promise.resolve(this._info());
    }
    const worker = this._ensureWorker();
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (this._loadWaiters.length === 1 && !this._loading) {
        this._loading = true;
        worker.postMessage({ type: "load" });
      }
    });
  }

  /** Summarize a document off-thread in strict FIFO order. */
  summarize(
    text,
    {
      minLength = DEFAULT_MIN_LENGTH,
      maxLength = DEFAULT_MAX_LENGTH,
      numBeams = DEFAULT_NUM_BEAMS,
      lengthPenalty = DEFAULT_LENGTH_PENALTY,
      stream = true,
      includePieces = true,
      onStream = null,
    } = {},
  ) {
    return this._enqueue(
      {
        type: "summarize",
        text: String(text ?? ""),
        minLength,
        maxLength,
        numBeams,
        lengthPenalty,
        stream: Boolean(stream),
        includePieces: Boolean(includePieces),
      },
      { onStream },
    );
  }

  /** Compare multiple min_length / max_length / num_beams budgets sequentially. */
  compareLengths(text, configs = [], { onStep = null } = {}) {
    return this._enqueue(
      {
        type: "compareLengths",
        text: String(text ?? ""),
        configs: Array.isArray(configs) ? configs : [],
      },
      { onStep },
    );
  }

  dispose(reason = "DistilBART CNN 12-6 released from memory") {
    this._teardownWorker(makeDisposedError(reason), { sendDispose: true });
  }
}

// ── 2. Reused Zero-Shot DeBERTa-v3 NLI Client (Multi-Model Stage 2) ──────────

/**
 * Lifecycle-safe FIFO Stage 2 client reusing ../../models/zero-shot-text/worker.js
 * (Xenova/nli-deberta-v3-xsmall, 87.25 MB q8 WASM, MIT).
 * Note: zero-shot-text/worker.js has no dispose handler, so terminate() releases it cleanly.
 */
export class ZeroShotEntailmentClient extends FifoWorkerClientBase {
  constructor({ workerFactory = null } = {}) {
    super({ workerFactory, url: ZERO_SHOT_WORKER_URL, name: "DeBERTa-v3 Zero-Shot NLI" });
    this.device = "wasm";
    this.dtype = STAGE2_DTYPE;
    this.sizeMB = STAGE2_SIZE_MB;
  }

  _onMessage(msg) {
    if (!msg || typeof msg !== "object") return;
    if (msg.type === "progress") {
      this.onProgress?.(msg.p);
    } else if (msg.type === "ready") {
      this.ready = true;
      this._loading = false;
      this.device = msg.device || "wasm";
      const info = { device: this.device, dtype: this.dtype, sizeMB: this.sizeMB };
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      for (const w of waiters) w.resolve(info);
      this._pumpQueue();
    } else if (msg.type === "result") {
      this._resolveJob(msg.id, msg);
    } else if (msg.type === "error") {
      this._handleErrorMessage(msg);
    }
  }

  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) {
      return Promise.resolve({ device: this.device, dtype: this.dtype, sizeMB: this.sizeMB });
    }
    const worker = this._ensureWorker();
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (this._loadWaiters.length === 1 && !this._loading) {
        this._loading = true;
        worker.postMessage({ type: "load" });
      }
    });
  }

  classify(text, labels, multiLabel = true) {
    const list = (Array.isArray(labels) ? labels : [labels])
      .map((l) => String(l ?? "").trim())
      .filter(Boolean);
    return this._enqueue({
      type: "run",
      text: String(text ?? ""),
      labels: list,
      multiLabel: Boolean(multiLabel),
    });
  }

  dispose(reason = "DeBERTa-v3 Zero-Shot NLI released from memory") {
    this._teardownWorker(makeDisposedError(reason), { sendDispose: false });
  }
}

// ── 3. DOM-Only Rendering, Timeline Canvas & Intake Helpers ──────────────────

export function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(props || {})) {
    if (v == null || v === false) continue;
    if (k === "className") node.className = String(v);
    else if (k === "textContent") node.textContent = String(v);
    else if (k === "dataset" && typeof v === "object") {
      for (const [dk, dv] of Object.entries(v)) {
        if (dv != null) node.dataset[dk] = String(dv);
      }
    } else if (k === "style" && typeof v === "object") {
      Object.assign(node.style, v);
    } else if (k === "checked" || k === "disabled" || k === "hidden" || k === "selected") {
      node[k] = Boolean(v);
    } else if (k === "value") {
      node.value = String(v);
    } else {
      node.setAttribute(k, v === true ? "" : String(v));
    }
  }
  for (const child of children) {
    if (child == null || child === false) continue;
    if (typeof child === "string" || typeof child === "number") {
      node.append(document.createTextNode(String(child)));
    } else {
      node.append(child);
    }
  }
  return node;
}

export function renderBpeTokenPills(
  container,
  formatted,
  { showSpecial = false, limit = 160 } = {},
) {
  container.replaceChildren();
  const all = (formatted?.pieces || []).filter((p) => showSpecial || p.kind !== "special");
  if (!all.length) {
    container.append(
      el("span", { className: "muted", textContent: "No byte-level BPE tokens yet." }),
    );
    return;
  }

  const shown = all.slice(0, limit);
  const frag = document.createDocumentFragment();
  for (const piece of shown) {
    const badge = piece.kind === "start" ? "Ġ" : piece.kind === "subword" ? "+" : "★";
    const idLabel = piece.id != null ? ` · id ${piece.id}` : "";
    frag.append(
      el(
        "span",
        {
          className: `db-tok ${piece.kind}`,
          title: `Token #${piece.index + 1}: ${piece.raw} (${piece.kind}${idLabel})`,
        },
        el("span", { className: "db-tok-mark", "aria-hidden": "true", textContent: badge }),
        document.createTextNode(piece.display),
      ),
    );
  }
  if (all.length > limit) {
    frag.append(
      el("span", {
        className: "db-tok special",
        textContent: `+${all.length - limit} more tokens`,
      }),
    );
  }
  container.append(frag);
}

export function renderWordDiff(container, diff) {
  container.replaceChildren();
  const tokens = diff?.tokens || [];
  if (!tokens.length) {
    container.append(el("span", { className: "muted", textContent: "No diff tokens yet." }));
    return;
  }
  const frag = document.createDocumentFragment();
  for (let i = 0; i < tokens.length; i++) {
    const tok = tokens[i];
    if (i > 0) frag.append(document.createTextNode(" "));
    if (tok.kind === "same") {
      frag.append(el("span", { className: "db-diff-same", textContent: tok.text }));
    } else if (tok.kind === "added") {
      frag.append(el("ins", { className: "db-diff-add", textContent: tok.text }));
    } else {
      frag.append(el("del", { className: "db-diff-del", textContent: tok.text }));
    }
  }
  container.append(frag);
}

/** Draw per-token decode intervals (ms) on canvas using CSS custom properties (no raw hex). */
export function drawDecodeTimeline(canvas, intervals) {
  if (!canvas) return;
  const cs = getComputedStyle(document.documentElement);
  const accent = cs.getPropertyValue("--accent").trim() || "currentColor";
  const muted = cs.getPropertyValue("--muted").trim() || "currentColor";
  const dpr = self.devicePixelRatio || 1;
  const w = canvas.clientWidth || 600;
  const h = canvas.clientHeight || 96;
  canvas.width = Math.max(1, Math.round(w * dpr));
  canvas.height = Math.max(1, Math.round(h * dpr));
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);

  if (!intervals || intervals.length === 0) {
    ctx.fillStyle = muted;
    ctx.font = "12px system-ui, sans-serif";
    ctx.fillText(
      "Per-token timeline records greedy decoding (num_beams = 1). Beam search emits on completion.",
      8,
      Math.round(h / 2),
    );
    return;
  }

  const max = Math.max(...intervals, 1);
  const n = intervals.length;
  const bw = Math.max(1, w / n);
  for (let i = 0; i < n; i++) {
    const bh = Math.max(2, (intervals[i] / max) * (h - 20));
    ctx.fillStyle = accent;
    ctx.globalAlpha = 0.85;
    ctx.fillRect(i * bw, h - bh, Math.max(1, bw - 1), bh);
  }
  ctx.globalAlpha = 1;
  ctx.fillStyle = muted;
  ctx.font = "11px ui-monospace, monospace";
  const avg = Math.round(intervals.reduce((a, b) => a + b, 0) / n);
  ctx.fillText(`${n} decode steps · avg ${avg} ms/tok · peak ${max} ms/tok`, 6, 13);
}

export async function yieldToMain() {
  if (typeof globalThis.scheduler?.yield === "function") {
    await globalThis.scheduler.yield();
  } else {
    await new Promise((resolve) => setTimeout(resolve, 0));
  }
}

export async function readTextFile(file, { maxBytes = 1_048_576 } = {}) {
  if (!file) throw new Error("No file selected.");
  if (file.size > maxBytes) {
    throw new Error(
      `“${file.name}” is ${(file.size / 1024).toFixed(0)} KB — please choose a file under ${
        Math.round(maxBytes / 1024)
      } KB.`,
    );
  }
  const text = await file.text();
  if (!text.trim()) throw new Error(`“${file.name}” is empty.`);
  return text;
}

/**
 * Wire file input, drag-and-drop (no stopPropagation, capture-phase cleanup), and window paste.
 */
export function wireTextIntake({
  input = null,
  dropZone = null,
  isLocked = () => false,
  onFiles = null,
  onTextPaste = null,
  onError = null,
} = {}) {
  const clearHover = () => {
    dropZone?.classList.remove("is-dragover");
  };

  const onInputChange = async () => {
    clearHover();
    const files = [...(input?.files || [])];
    if (input) input.value = "";
    if (!files.length) return;
    if (isLocked()) {
      onError?.("Wait for the active run or file read to finish before uploading.");
      return;
    }
    await onFiles?.(files, "input");
  };

  const onDragEnter = (e) => {
    e.preventDefault();
    if (!isLocked()) dropZone?.classList.add("is-dragover");
  };
  const onDragOver = (e) => {
    e.preventDefault();
    if (!isLocked()) dropZone?.classList.add("is-dragover");
  };
  const onDragLeave = (e) => {
    if (!e.relatedTarget || !dropZone?.contains(e.relatedTarget)) clearHover();
  };
  const onDrop = async (e) => {
    e.preventDefault();
    clearHover();
    if (isLocked()) {
      onError?.("Wait for the active run or file read to finish before dropping files.");
      return;
    }
    const files = [...(e.dataTransfer?.files || [])];
    if (files.length) await onFiles?.(files, "drop");
  };

  const onPaste = async (e) => {
    if (e.defaultPrevented || isLocked()) return;
    const files = [...(e.clipboardData?.files || [])];
    if (files.length) {
      e.preventDefault();
      await onFiles?.(files, "paste");
      return;
    }
    const target = e.target;
    const isEditable = target instanceof HTMLElement &&
      (target.tagName === "INPUT" ||
        target.tagName === "TEXTAREA" ||
        target.tagName === "SELECT" ||
        target.isContentEditable);
    if (isEditable || !onTextPaste) return;
    const txt = e.clipboardData?.getData("text/plain") || "";
    if (txt.trim()) {
      e.preventDefault();
      await onTextPaste(txt);
    }
  };

  input?.addEventListener("change", onInputChange);
  dropZone?.addEventListener("dragenter", onDragEnter);
  dropZone?.addEventListener("dragover", onDragOver);
  dropZone?.addEventListener("dragleave", onDragLeave);
  dropZone?.addEventListener("drop", onDrop);
  window.addEventListener("drop", clearHover, true);
  window.addEventListener("dragend", clearHover, true);
  window.addEventListener("paste", onPaste);

  return () => {
    input?.removeEventListener("change", onInputChange);
    dropZone?.removeEventListener("dragenter", onDragEnter);
    dropZone?.removeEventListener("dragover", onDragOver);
    dropZone?.removeEventListener("dragleave", onDragLeave);
    dropZone?.removeEventListener("drop", onDrop);
    window.removeEventListener("drop", clearHover, true);
    window.removeEventListener("dragend", clearHover, true);
    window.removeEventListener("paste", onPaste);
  };
}

export async function copyToClipboard(text) {
  if (navigator.clipboard?.writeText) {
    try {
      await navigator.clipboard.writeText(String(text ?? ""));
      return true;
    } catch {
      return false;
    }
  }
  return false;
}

const activeBlobUrls = new Set();

export function triggerBlobDownload(filename, content, mimeType) {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  activeBlobUrls.add(url);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => {
    URL.revokeObjectURL(url);
    activeBlobUrls.delete(url);
  }, 60_000);
}

export function revokePendingDownloads() {
  for (const url of activeBlobUrls) {
    URL.revokeObjectURL(url);
  }
  activeBlobUrls.clear();
}
