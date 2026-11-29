// Front-end controller & DOM helpers for Helsinki-NLP/opus-mt-en-es (Xenova/opus-mt-en-es):
//   - OpusEnEsEngine: strictly FIFO-serialized outbound queue, worker-identity guards, error/messageerror
//     and load-phase error teardown for Retry, coalesced load(), streaming + batch progress callbacks,
//     and immediate-reject dispose() (tagged err.isDisposed = true so user Release never flashes .err).
//   - MultilingualEmbedClient: lifecycle-safe FIFO Stage 2 client reusing ../opus-mt-en-romance/embed-worker.js
//     (Xenova/paraphrase-multilingual-MiniLM-L12-v2, 118 MB q8 WASM, Apache-2.0) with zero weight duplication.
//   - yieldToMain() using scheduler.yield() with setTimeout(0) fallback (modern-web-guidance).
//   - Pure DOM createElement builders (zero HTML string injection, zero raw hex literals) & tracked ObjectURL downloads.

import {
  DECODER_BYTES,
  ENCODER_BYTES,
  MODEL_MAX_LENGTH,
  MODEL_TOTAL_BYTES,
  MODEL_VOCAB_SIZE,
  STAGE2_DIM,
  STAGE2_DTYPE,
  STAGE2_SIZE_MB,
} from "./opus-en-es-core.mjs";

const OPUS_WORKER_URL = new URL("./worker.js", import.meta.url);
const EMBED_WORKER_URL = new URL("../opus-mt-en-romance/embed-worker.js", import.meta.url);

function makeDisposedError(reason) {
  const err = new Error(reason);
  err.isDisposed = true;
  return err;
}

/**
 * Cooperative main-thread yield per modern-web-guidance (break-up-long-tasks).
 * Uses scheduler.yield() when available and falls back cleanly to setTimeout(0).
 */
export async function yieldToMain() {
  if (typeof globalThis.scheduler?.yield === "function") {
    await globalThis.scheduler.yield();
  } else {
    await new Promise((resolve) => setTimeout(resolve, 0));
  }
}

/**
 * Lifecycle-safe FIFO client for OPUS-MT EN→ES worker.js.
 */
export class OpusEnEsEngine {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = "wasm";
    this.meta = null;
    this.onProgress = null;
    this._loading = false;
    this._loadWaiters = [];
    this._pending = new Map();
    this._queue = [];
    this._inFlight = null;
    this._id = 0;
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
      onFatal(new Error(e?.message || "Opus-MT EN→ES worker failed to start or crashed"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("Opus-MT EN→ES worker message deserialization failed"));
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
      this.meta = {
        vocabSize: msg.vocabSize || MODEL_VOCAB_SIZE,
        maxLength: msg.maxLength || MODEL_MAX_LENGTH,
        encoderBytes: msg.encoderBytes || ENCODER_BYTES,
        decoderBytes: msg.decoderBytes || DECODER_BYTES,
        totalBytes: msg.totalBytes || MODEL_TOTAL_BYTES,
      };
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      for (const w of waiters) w.resolve(this);
      this._pumpQueue();
    } else if (msg.type === "stream") {
      if (msg.id != null && this._pending.has(msg.id)) {
        this._pending.get(msg.id).onStream?.(msg.text);
      }
    } else if (msg.type === "batchProgress") {
      if (msg.id != null && this._pending.has(msg.id)) {
        this._pending.get(msg.id).onStep?.(msg);
      }
    } else if (msg.type === "result") {
      if (msg.id != null) {
        const job = this._pending.get(msg.id);
        if (!job) return;
        this._pending.delete(msg.id);
        if (this._inFlight === msg.id) this._inFlight = null;
        job.resolve(msg);
        this._pumpQueue();
      }
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "Opus-MT EN→ES worker error");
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

  /** Translate English text (optionally sentence-segmented, FIFO-serialized). */
  translate(payload, { onStream = null, onStep = null } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Opus-MT EN→ES model is not initialised yet."));
    }
    const id = ++this._id;
    const msg = { type: "translate", id, payload };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload: msg, resolve, reject, onStream, onStep });
      this._pumpQueue();
    });
  }

  /** Compare Beam 1 vs Beam 2 vs Beam 4 in-worker (FIFO-serialized). */
  compareBeams(payload) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Opus-MT EN→ES model is not initialised yet."));
    }
    const id = ++this._id;
    const msg = { type: "compareBeams", id, payload };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload: msg, resolve, reject });
      this._pumpQueue();
    });
  }

  /** Compare paired Formal (usted) / Informal (tú) / Gender Agreement prompts in-worker (FIFO-serialized). */
  compareRegister(payload) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Opus-MT EN→ES model is not initialised yet."));
    }
    const id = ++this._id;
    const msg = { type: "compareRegister", id, payload };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload: msg, resolve, reject });
      this._pumpQueue();
    });
  }

  /** Translate an array of English lines sequentially off-thread with step callbacks & cancel support. */
  translateBatch(payload, { onStep = null } = {}) {
    if (!this.worker || !this.ready) {
      return {
        jobId: 0,
        promise: Promise.reject(new Error("Opus-MT EN→ES model is not initialised yet.")),
      };
    }
    const id = ++this._id;
    const msg = { type: "translateBatch", id, payload };
    const promise = new Promise((resolve, reject) => {
      this._queue.push({ id, payload: msg, resolve, reject, onStep });
      this._pumpQueue();
    });
    return { jobId: id, promise };
  }

  /** Cancel a queued or active batch translation cleanly. */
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

  /** Dispose pipeline and terminate worker cleanly (rejects active callers with err.isDisposed = true). */
  dispose(reason = "Opus-MT EN→ES released from memory") {
    this._teardownWorker(makeDisposedError(reason), { sendDispose: true });
  }
}

/**
 * Lifecycle-safe FIFO Stage 2 client reusing ../opus-mt-en-romance/embed-worker.js
 * (Xenova/paraphrase-multilingual-MiniLM-L12-v2, 118 MB q8 WASM, 384-d, Apache-2.0).
 */
export class MultilingualEmbedClient {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = "wasm";
    this.dtype = STAGE2_DTYPE;
    this.sizeMB = STAGE2_SIZE_MB;
    this.dim = STAGE2_DIM;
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
      ? this._workerFactory(EMBED_WORKER_URL)
      : new Worker(EMBED_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "Multilingual MiniLM worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("Multilingual MiniLM worker sent an unreadable message"));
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

  _onMessage(msg) {
    if (!msg || typeof msg !== "object") return;
    if (msg.type === "progress") {
      this.onProgress?.(msg.p);
    } else if (msg.type === "ready") {
      this.ready = true;
      this._loading = false;
      this.device = msg.device || "wasm";
      this.dtype = msg.dtype || STAGE2_DTYPE;
      this.sizeMB = msg.sizeMB ?? STAGE2_SIZE_MB;
      this.dim = msg.dim ?? STAGE2_DIM;
      const info = { device: this.device, dtype: this.dtype, sizeMB: this.sizeMB, dim: this.dim };
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      for (const w of waiters) w.resolve(info);
      this._pumpQueue();
    } else if (msg.type === "fidelityResult") {
      if (msg.id == null) return;
      const job = this._pending.get(msg.id);
      if (!job) return;
      this._pending.delete(msg.id);
      if (this._inFlight === msg.id) this._inFlight = null;
      job.resolve(msg);
      this._pumpQueue();
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "Multilingual MiniLM worker error");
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

  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) {
      return Promise.resolve({
        device: this.device,
        dtype: this.dtype,
        sizeMB: this.sizeMB,
        dim: this.dim,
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

  scoreFidelity(sourceText, items) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Multilingual MiniLM Stage 2 model is not initialised yet."));
    }
    const id = ++this._id;
    const payload = {
      type: "scoreFidelity",
      id,
      sourceText: String(sourceText ?? ""),
      items: Array.isArray(items) ? items : [],
    };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, resolve, reject });
      this._pumpQueue();
    });
  }

  dispose(reason = "Multilingual MiniLM released from memory") {
    this._teardownWorker(makeDisposedError(reason), { sendDispose: true });
  }
}

// ── DOM-only element builder & diagnostics renderers (ZERO HTML string injection) ──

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
      node.setAttribute(k, String(v));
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

export function renderTokenChips(
  container,
  tokens,
  { emptyText = "Run a translation to inspect subwords." } = {},
) {
  container.replaceChildren();
  const list = Array.isArray(tokens) ? tokens : [];
  if (!list.length) {
    container.append(el("p", { className: "muted", textContent: emptyText }));
    return;
  }
  const frag = document.createDocumentFragment();
  for (const tok of list) {
    const piece = String(tok?.piece ?? "");
    const id = Number(tok?.id);
    const isSpecial = piece === "</s>" || piece === "<pad>" || piece === "<unk>" || id === 0 ||
      id === 65000;
    const isUnk = piece === "<unk>";
    const cls = isUnk ? "es-tok-chip is-unk" : isSpecial ? "es-tok-chip is-special" : "es-tok-chip";
    frag.append(
      el(
        "span",
        { className: cls, title: `ID ${id}: ${piece}` },
        el("span", { textContent: piece }),
        el("span", { className: "es-tok-id", textContent: String(id) }),
      ),
    );
  }
  container.append(frag);
}

export function renderDiffTokens(container, tokens, { lang = "es" } = {}) {
  container.replaceChildren();
  const list = Array.isArray(tokens) ? tokens : [];
  if (!list.length) {
    container.append(el("span", { className: "muted", textContent: "(empty)" }));
    return;
  }
  const frag = document.createDocumentFragment();
  list.forEach((tok, idx) => {
    if (idx > 0) frag.append(document.createTextNode(" "));
    if (tok.kind === "changed") {
      frag.append(el("span", { className: "es-diff-changed", lang, textContent: tok.text }));
    } else {
      frag.append(el("span", { lang, textContent: tok.text }));
    }
  });
  container.append(frag);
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
