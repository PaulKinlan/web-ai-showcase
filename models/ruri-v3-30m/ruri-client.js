// Front-end lifecycle-safe Web Worker clients, Effortless Input UX binder,
// HiDPI Canvas 2D visualizers (256-d vector sparkline, N×N cosine heatmap, grouped ablation bars),
// and XSS-safe DOM helpers for cl-nagoya/ruri-v3-30m + Opus-MT JA→EN Stage 2.
//
// Invariants:
// - Strictly FIFO outbound queues (<= 1 in-flight op per worker) for both workers.
// - Worker-identity guards so late messages from a terminated worker never corrupt state.
// - Fatal "error" / "messageerror" and load-phase error teardown so Retry spawns a fresh worker.
// - Immediate-reject dispose() tagged err.isDisposed = true so Release never flashes .status.err.
// - DOM-only node construction (zero HTML-string sinks); zero raw hex color literals.

import { clearModelCache } from "../../lib/model-cache.js";
import {
  DEFAULT_CONTEXT_CAP,
  EMBEDDING_DIM,
  MAX_CONTEXT_TOKENS,
  MODEL_SIZE_MB,
  POOLING,
  STAGE2_DTYPE,
  STAGE2_SIZE_MB,
  UPSTREAM_MODEL,
  VOCAB_SIZE,
  WASM_DTYPE,
} from "./ruri-core.mjs";

const RURI_WORKER_URL = new URL("./worker.js", import.meta.url);
const OPUS_WORKER_URL = new URL("../opus-mt-ja-en/worker.js", import.meta.url);
const pendingObjectUrls = new Set();

function makeDisposedError(reason) {
  const err = new Error(reason);
  err.isDisposed = true;
  return err;
}

/** Cooperative main-thread yield (modern-web-guidance: break-up-long-tasks). */
export async function yieldToMain() {
  if (typeof globalThis.scheduler?.yield === "function") {
    await globalThis.scheduler.yield();
  } else {
    await new Promise((resolve) => setTimeout(resolve, 0));
  }
}

/** Pure DOM builder with zero innerHTML. */
export function el(tag, props = null, ...children) {
  const node = document.createElement(tag);
  if (props) {
    for (const [key, val] of Object.entries(props)) {
      if (val == null) continue;
      if (key === "className") node.className = String(val);
      else if (key === "textContent") node.textContent = String(val);
      else if (key === "dataset" && typeof val === "object") {
        for (const [dk, dv] of Object.entries(val)) node.dataset[dk] = String(dv);
      } else if (key === "style" && typeof val === "object") {
        for (const [sk, sv] of Object.entries(val)) node.style[sk] = String(sv);
      } else if (key.startsWith("on") && typeof val === "function") {
        node.addEventListener(key.slice(2).toLowerCase(), val);
      } else if (typeof val === "boolean") {
        if (key in node) node[key] = val;
        if (val) node.setAttribute(key, "");
      } else {
        node.setAttribute(key, String(val));
      }
    }
  }
  for (const child of children.flat()) {
    if (child == null || child === false) continue;
    node.append(typeof child === "string" ? document.createTextNode(child) : child);
  }
  return node;
}

/** Clear all children from an element without touching innerHTML. */
export function clearEl(node) {
  node?.replaceChildren();
}

/** Trigger a tracked Blob download and schedule ObjectURL revocation. */
export function triggerBlobDownload(content, filename, mimeType) {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  pendingObjectUrls.add(url);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.rel = "noopener";
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => {
    URL.revokeObjectURL(url);
    pendingObjectUrls.delete(url);
  }, 60_000);
}

/** Revoke any pending download ObjectURLs on pagehide. */
export function revokePendingDownloads() {
  for (const url of pendingObjectUrls) {
    try {
      URL.revokeObjectURL(url);
    } catch {
      // Ignore already revoked URLs.
    }
  }
  pendingObjectUrls.clear();
}

/**
 * Effortless Input UX binder for text routes:
 * - Visible file input supporting .txt, .md, .csv, .json with try/catch/finally resetting isReading & value
 * - Drag-and-drop without stopPropagation() + window capture-phase drop/dragend cleanup
 * - window paste listener with !e.defaultPrevented & editable-element guard
 * - clearInputError() hook invoked whenever valid input arrives
 */
export function setupTextInputSurface({
  dropzone,
  fileInput,
  fileLabel = null,
  isBusy = () => false,
  onFileText,
  onPasteText,
  onError,
  clearInputError,
}) {
  let reading = false;
  let seq = 0;

  function setReading(next) {
    reading = Boolean(next);
    if (fileInput) fileInput.disabled = reading || isBusy();
    if (fileLabel) fileLabel.classList.toggle("is-disabled", reading || isBusy());
  }

  async function handleFiles(fileList) {
    const file = fileList?.[0];
    if (!file || reading || isBusy()) return;
    const mySeq = ++seq;
    setReading(true);
    try {
      const text = await file.text();
      if (mySeq !== seq || isBusy()) return;
      if (!text || !text.trim()) {
        onError?.(`"${file.name}" is empty or contains only whitespace.`);
        return;
      }
      clearInputError?.();
      await onFileText?.(text, file.name);
    } catch (err) {
      if (mySeq !== seq) return;
      onError?.(`Could not read "${file.name}": ${err?.message ?? err}`);
    } finally {
      if (mySeq === seq) {
        setReading(false);
        if (fileInput) fileInput.value = "";
      }
    }
  }

  if (fileInput) {
    fileInput.addEventListener("change", (e) => {
      const files = e.target.files;
      void handleFiles(files);
    });
  }

  const clearDrag = () => dropzone?.classList.remove("is-dragover");
  if (dropzone) {
    for (const ev of ["dragenter", "dragover"]) {
      dropzone.addEventListener(ev, (e) => {
        e.preventDefault();
        dropzone.classList.add("is-dragover");
      });
    }
    dropzone.addEventListener("dragleave", (e) => {
      e.preventDefault();
      if (!dropzone.contains(e.relatedTarget)) clearDrag();
    });
    dropzone.addEventListener("drop", (e) => {
      e.preventDefault();
      clearDrag();
      const files = e.dataTransfer?.files;
      if (files?.length) {
        void handleFiles(files);
        return;
      }
      const text = e.dataTransfer?.getData("text/plain");
      if (text && text.trim() && !isBusy()) {
        clearInputError?.();
        void onPasteText?.(text);
      }
    });
  }

  const onWindowClearDrag = () => clearDrag();
  const onWindowPaste = (e) => {
    if (e.defaultPrevented || reading || isBusy()) return;
    const active = document.activeElement;
    const tag = active?.tagName;
    if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || active?.isContentEditable) {
      return;
    }
    const text = e.clipboardData?.getData("text/plain");
    if (!text || !text.trim()) return;
    e.preventDefault();
    clearInputError?.();
    void onPasteText?.(text);
  };

  window.addEventListener("drop", onWindowClearDrag, true);
  window.addEventListener("dragend", onWindowClearDrag, true);
  window.addEventListener("paste", onWindowPaste);

  return {
    isReading: () => reading,
    syncDisabled: () => setReading(reading),
    cancelPending: () => {
      seq += 1;
      setReading(false);
    },
    destroy: () => {
      window.removeEventListener("drop", onWindowClearDrag, true);
      window.removeEventListener("dragend", onWindowClearDrag, true);
      window.removeEventListener("paste", onWindowPaste);
    },
  };
}

// ── 1. cl-nagoya/ruri-v3-30m Worker Client ──────────────────────────────────────────────────────────

export class RuriEmbedEngine {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = "wasm";
    this.dtype = WASM_DTYPE;
    this.sizeMB = MODEL_SIZE_MB;
    this.pooling = POOLING;
    this.dim = EMBEDDING_DIM;
    this.maxContextTokens = MAX_CONTEXT_TOKENS;
    this.vocabSize = VOCAB_SIZE;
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
      ? this._workerFactory(RURI_WORKER_URL)
      : new Worker(RURI_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "Ruri v3 30M worker failed to start or crashed"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("Ruri v3 30M worker sent an unreadable message"));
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
          // Worker already closed.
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

  _onMessage(msg) {
    if (!msg || typeof msg !== "object") return;
    if (msg.type === "progress") {
      this.onProgress?.(msg.p);
    } else if (msg.type === "ready") {
      this.ready = true;
      this._loading = false;
      this.device = msg.device || "wasm";
      this.dtype = msg.dtype || WASM_DTYPE;
      this.sizeMB = msg.sizeMB ?? MODEL_SIZE_MB;
      this.pooling = msg.pooling || POOLING;
      this.dim = msg.dim ?? EMBEDDING_DIM;
      this.maxContextTokens = msg.maxContextTokens ?? MAX_CONTEXT_TOKENS;
      this.vocabSize = msg.vocabSize ?? VOCAB_SIZE;
      const info = {
        device: this.device,
        dtype: this.dtype,
        sizeMB: this.sizeMB,
        pooling: this.pooling,
        dim: this.dim,
        maxContextTokens: this.maxContextTokens,
        vocabSize: this.vocabSize,
      };
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      for (const w of waiters) w.resolve(info);
      this._pumpQueue();
    } else if (msg.type === "embed-progress") {
      const job = this._pending.get(msg.id);
      job?.onItemProgress?.({ done: msg.done, total: msg.total, tokens: msg.tokens });
    } else if (msg.type === "batchProgress") {
      const job = this._pending.get(msg.id);
      job?.onStep?.(msg);
    } else if (msg.type === "result") {
      if (msg.id == null) return;
      const job = this._pending.get(msg.id);
      if (!job) return;
      this._pending.delete(msg.id);
      if (this._inFlight === msg.id) this._inFlight = null;
      job.resolve(msg);
      this._pumpQueue();
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "Ruri v3 30M worker error");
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

  /** Coalesced load(): concurrent callers share one { type: "load" } message. */
  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) {
      return Promise.resolve({
        device: this.device,
        dtype: this.dtype,
        sizeMB: this.sizeMB,
        pooling: this.pooling,
        dim: this.dim,
        maxContextTokens: this.maxContextTokens,
        vocabSize: this.vocabSize,
      });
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

  /** Embed an array of texts sequentially off-thread (FIFO serialized). */
  embed(texts, { maxTokens = DEFAULT_CONTEXT_CAP, onItemProgress = null } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Ruri v3 30M model is not initialised yet."));
    }
    const id = ++this._id;
    const payload = { type: "embed", id, texts: Array.from(texts || [], String), maxTokens };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, resolve, reject, onItemProgress });
      this._pumpQueue();
    });
  }

  /** Batch-embed corpus items with per-item progress and mid-batch Cancel support. */
  batchEmbed(items, { maxTokens = DEFAULT_CONTEXT_CAP, onStep = null } = {}) {
    if (!this.worker || !this.ready) {
      return {
        jobId: 0,
        promise: Promise.reject(new Error("Ruri v3 30M model is not initialised yet.")),
      };
    }
    const id = ++this._id;
    const payload = { type: "batchEmbed", id, items: Array.from(items || []), maxTokens };
    const promise = new Promise((resolve, reject) => {
      this._queue.push({ id, payload, resolve, reject, onStep });
      this._pumpQueue();
    });
    return { jobId: id, promise };
  }

  /** Cancel a queued or active batchEmbed job cleanly. */
  cancelBatch(jobId) {
    const idx = this._queue.findIndex((j) => j.id === jobId);
    if (idx >= 0) {
      const [removed] = this._queue.splice(idx, 1);
      removed.resolve({
        type: "result",
        mode: "batchEmbed",
        id: jobId,
        results: [],
        completed: 0,
        total: removed.payload?.items?.length || 0,
        cancelled: true,
        nanCount: 0,
        ms: 0,
        device: this.device,
        dtype: this.dtype,
      });
      return;
    }
    if (this.worker && this._inFlight === jobId) {
      try {
        this.worker.postMessage({ type: "cancel", id: jobId });
      } catch {
        // Worker already closed.
      }
    }
  }

  /** Inspect SentencePiece subword tokenization for an array of texts (FIFO serialized). */
  tokenize(texts, { maxTokens = MAX_CONTEXT_TOKENS } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Ruri v3 30M model is not initialised yet."));
    }
    const id = ++this._id;
    const payload = { type: "tokenize", id, texts: Array.from(texts || [], String), maxTokens };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, resolve, reject });
      this._pumpQueue();
    });
  }

  /** Dispose pipeline and terminate worker cleanly (rejects pending callers with err.isDisposed = true). */
  dispose(reason = "Ruri v3 30M released from memory") {
    this._teardownWorker(makeDisposedError(reason), { sendDispose: true });
  }
}

// ── 2. Stage 2 Client reusing ../opus-mt-ja-en/worker.js ───────────────────────────────────────────

export class OpusMtStageClient {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = "wasm";
    this.dtype = STAGE2_DTYPE;
    this.sizeMB = STAGE2_SIZE_MB;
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
      ? this._workerFactory(OPUS_WORKER_URL)
      : new Worker(OPUS_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "Opus-MT JA→EN worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("Opus-MT JA→EN worker sent an unreadable message"));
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
          // Worker already closed.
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

  _onMessage(msg) {
    if (!msg || typeof msg !== "object") return;
    if (msg.type === "progress") {
      this.onProgress?.(msg.p);
    } else if (msg.type === "ready") {
      this.ready = true;
      this._loading = false;
      this.device = msg.device || "wasm";
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      for (const w of waiters) w.resolve(this);
      this._pumpQueue();
    } else if (msg.type === "stream") {
      this._pending.get(msg.id)?.onStream?.(msg.text);
    } else if (msg.type === "batchProgress") {
      this._pending.get(msg.id)?.onStep?.(msg);
    } else if (msg.type === "result") {
      if (msg.id == null) return;
      const job = this._pending.get(msg.id);
      if (!job) return;
      this._pending.delete(msg.id);
      if (this._inFlight === msg.id) this._inFlight = null;
      job.resolve(msg);
      this._pumpQueue();
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "Opus-MT JA→EN worker error");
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

  /** Coalesced load() for Stage 2 Opus-MT JA→EN. */
  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) return Promise.resolve(this);
    const worker = this._ensureWorker();
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (this._loadWaiters.length === 1 && !this._loading) {
        this._loading = true;
        worker.postMessage({ type: "load" });
      }
    });
  }

  /** Translate a batch of shortlisted Japanese passages into English off-thread. */
  translateBatch(items, { numBeams = 1, maxNewTokens = 192, onStep = null } = {}) {
    if (!this.worker || !this.ready) {
      return {
        jobId: 0,
        promise: Promise.reject(new Error("Opus-MT JA→EN Stage 2 is not initialised yet.")),
      };
    }
    const id = ++this._id;
    const msg = {
      type: "translateBatch",
      id,
      payload: { items: Array.from(items || [], String), numBeams, maxNewTokens },
    };
    const promise = new Promise((resolve, reject) => {
      this._queue.push({ id, payload: msg, resolve, reject, onStep });
      this._pumpQueue();
    });
    return { jobId: id, promise };
  }

  /** Cancel a queued or active Stage 2 translation batch. */
  cancelBatch(jobId) {
    const idx = this._queue.findIndex((j) => j.id === jobId);
    if (idx >= 0) {
      const [removed] = this._queue.splice(idx, 1);
      removed.resolve({
        type: "result",
        mode: "translateBatch",
        id: jobId,
        results: [],
        completed: 0,
        total: removed.payload?.payload?.items?.length || 0,
        totalInTokens: 0,
        totalOutTokens: 0,
        nanCount: 0,
        totalMs: 0,
        cancelled: true,
        device: this.device,
      });
      return;
    }
    if (this.worker && this._inFlight === jobId) {
      try {
        this.worker.postMessage({ type: "cancel", id: jobId });
      } catch {
        // Worker already closed.
      }
    }
  }

  /** Dispose Stage 2 worker cleanly (rejects pending callers with err.isDisposed = true). */
  dispose(reason = "Opus-MT JA→EN Stage 2 released from memory") {
    this._teardownWorker(makeDisposedError(reason), { sendDispose: true });
  }
}

// ── 3. HiDPI Canvas 2D Visualizers (zero raw hex literals) ─────────────────────────────────────────

function resolveCanvasTokens(canvas) {
  const cs = getComputedStyle(canvas);
  const pick = (name, fallback) => cs.getPropertyValue(name).trim() || fallback;
  return {
    bg: pick("--bg-raised", "Canvas"),
    bgAlt: pick("--bg-secondary", "Canvas"),
    text: pick("--color", "CanvasText"),
    muted: pick("--muted", "GrayText"),
    border: pick("--border", "GrayText"),
    accent: pick("--accent", "Highlight"),
    good: pick("--good", "Highlight"),
    bad: pick("--bad", "Mark"),
    warn: pick("--warn", "Mark"),
    mono: pick("--font-mono", "monospace"),
  };
}

function sizeCanvasHiDPI(canvas, logicalH) {
  const dpr = Math.min(2.5, Math.max(1, window.devicePixelRatio || 1));
  const w = Math.max(
    260,
    Math.floor(canvas.clientWidth || canvas.parentElement?.clientWidth || 520),
  );
  canvas.width = Math.round(w * dpr);
  canvas.height = Math.round(logicalH * dpr);
  canvas.style.blockSize = `${logicalH}px`;
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h: logicalH };
}

/** Render a 256-d embedding vector signed magnitude sparkline onto Canvas 2D. */
export function renderVectorSparkline(canvas, vec, { title = "256-d unit embedding" } = {}) {
  if (!canvas || !vec?.length) return;
  const tok = resolveCanvasTokens(canvas);
  const { ctx, w, h } = sizeCanvasHiDPI(canvas, 136);
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = tok.bg;
  ctx.fillRect(0, 0, w, h);

  ctx.fillStyle = tok.muted;
  ctx.font = `11px ${tok.mono}`;
  ctx.fillText(title, 10, 16);

  const padX = 10;
  const topY = 26;
  const plotH = h - topY - 14;
  const midY = topY + plotH / 2;
  ctx.strokeStyle = tok.border;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(padX, midY);
  ctx.lineTo(w - padX, midY);
  ctx.stroke();

  let maxAbs = 0.05;
  for (let i = 0; i < vec.length; i++) {
    const a = Math.abs(Number(vec[i]) || 0);
    if (a > maxAbs) maxAbs = a;
  }

  const plotW = w - padX * 2;
  const step = plotW / vec.length;
  const barW = Math.max(1, step * 0.78);
  for (let i = 0; i < vec.length; i++) {
    const v = Number(vec[i]) || 0;
    const bh = (Math.abs(v) / maxAbs) * (plotH / 2 - 3);
    const x = padX + i * step;
    ctx.fillStyle = v >= 0 ? tok.accent : tok.warn;
    if (v >= 0) ctx.fillRect(x, midY - bh, barW, bh);
    else ctx.fillRect(x, midY, barW, bh);
  }
}

/** Render an N×N cosine similarity matrix onto HiDPI Canvas 2D using CSS custom properties. */
export function renderCosineHeatmap(canvas, labels, matrix) {
  if (!canvas || !matrix?.length) return;
  const n = matrix.length;
  const tok = resolveCanvasTokens(canvas);
  const compact = (canvas.clientWidth || 400) < 440;
  const labelW = compact ? 52 : 76;
  const cellArea = Math.max(150, (canvas.clientWidth || 440) - labelW - 14);
  const cellSize = Math.min(54, Math.max(26, Math.floor(cellArea / n)));
  const topPad = 28;
  const logicalH = topPad + n * cellSize + 14;
  const { ctx, w, h } = sizeCanvasHiDPI(canvas, logicalH);

  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = tok.bg;
  ctx.fillRect(0, 0, w, h);
  ctx.font = `${compact ? 10 : 11}px ${tok.mono}`;

  for (let i = 0; i < n; i++) {
    const lbl = String(labels[i] || `S${i + 1}`).slice(0, compact ? 6 : 10);
    ctx.fillStyle = tok.muted;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(lbl, labelW + i * cellSize + cellSize / 2, topPad / 2);
    ctx.textAlign = "right";
    ctx.fillText(lbl, labelW - 6, topPad + i * cellSize + cellSize / 2);

    for (let j = 0; j < n; j++) {
      const val = Number(matrix[i][j]) || 0;
      const x = labelW + j * cellSize;
      const y = topPad + i * cellSize;
      const alpha = Math.max(0.08, Math.min(0.92, (val + 0.15) / 1.15));
      ctx.fillStyle = tok.bgAlt;
      ctx.fillRect(x + 1, y + 1, cellSize - 2, cellSize - 2);
      ctx.save();
      ctx.globalAlpha = alpha;
      ctx.fillStyle = val >= 0.85 ? tok.good : val >= 0.65 ? tok.accent : tok.warn;
      ctx.fillRect(x + 1, y + 1, cellSize - 2, cellSize - 2);
      ctx.restore();
      ctx.strokeStyle = tok.border;
      ctx.strokeRect(x + 1, y + 1, cellSize - 2, cellSize - 2);

      ctx.fillStyle = tok.text;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(val.toFixed(2), x + cellSize / 2, y + cellSize / 2);
    }
  }
}

/** Render a horizontal paired bar chart (e.g., full vs clipped or positive vs trap cosine). */
export function renderComparisonBars(
  canvas,
  rows,
  { labelA = "Series A", labelB = "Series B" } = {},
) {
  if (!canvas || !rows?.length) return;
  const tok = resolveCanvasTokens(canvas);
  const rowH = 40;
  const topPad = 28;
  const logicalH = topPad + rows.length * rowH + 12;
  const { ctx, w, h } = sizeCanvasHiDPI(canvas, logicalH);

  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = tok.bg;
  ctx.fillRect(0, 0, w, h);

  ctx.font = `11px ${tok.mono}`;
  ctx.textBaseline = "middle";
  ctx.fillStyle = tok.accent;
  ctx.fillRect(10, 10, 10, 10);
  ctx.fillStyle = tok.text;
  ctx.fillText(labelA, 26, 15);
  if (labelB) {
    const xB = Math.min(w - 140, 170);
    ctx.fillStyle = tok.warn;
    ctx.fillRect(xB, 10, 10, 10);
    ctx.fillStyle = tok.text;
    ctx.fillText(labelB, xB + 16, 15);
  }

  const labelW = Math.min(130, Math.floor(w * 0.34));
  const valW = 48;
  const barAreaW = Math.max(60, w - labelW - valW - 18);

  rows.forEach((r, idx) => {
    const y = topPad + idx * rowH;
    ctx.fillStyle = tok.text;
    ctx.textAlign = "left";
    ctx.fillText(String(r.label || "").slice(0, 18), 10, y + 18);

    const a = Math.max(0, Math.min(1, Number(r.a) || 0));
    ctx.fillStyle = tok.bgAlt;
    ctx.fillRect(labelW, y + 6, barAreaW, 10);
    ctx.fillStyle = r.aGood ? tok.good : tok.accent;
    ctx.fillRect(labelW, y + 6, barAreaW * a, 10);
    ctx.fillStyle = tok.muted;
    ctx.textAlign = "right";
    ctx.fillText(a.toFixed(3), w - 8, y + 11);

    if (r.b != null) {
      const b = Math.max(0, Math.min(1, Number(r.b) || 0));
      ctx.fillStyle = tok.bgAlt;
      ctx.fillRect(labelW, y + 20, barAreaW, 10);
      ctx.fillStyle = tok.warn;
      ctx.fillRect(labelW, y + 20, barAreaW * b, 10);
      ctx.fillStyle = tok.muted;
      ctx.fillText(b.toFixed(3), w - 8, y + 25);
    }
  });
}

/** Clear a Canvas 2D element cleanly when model outputs reset. */
export function clearCanvas(canvas) {
  if (!canvas) return;
  const ctx = canvas.getContext?.("2d");
  if (!ctx) return;
  ctx.save();
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.restore();
}

/**
 * Clean up cached companion cl-nagoya/ruri-v3-30m tokenizer assets when Clear cached model runs.
 * Preserves cached files during ordinary Release from memory (operation === "releasing").
 */
export async function clearCompanionTokenizerCache(loaderRef) {
  if (loaderRef?.getSnapshot?.().operation !== "clearing") return 0;
  try {
    return await clearModelCache(UPSTREAM_MODEL);
  } catch {
    return 0;
  }
}
