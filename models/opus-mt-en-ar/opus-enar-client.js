// Front-end controller & DOM helpers for Helsinki-NLP/opus-mt-en-ar (Xenova/opus-mt-en-ar):
//   - OpusEnArEngine: strictly FIFO-serialized outbound queue, worker-identity guards, error/messageerror
//     and load-phase error teardown for Retry, coalesced load(), streaming + batch progress callbacks,
//     and immediate-reject dispose() (tagged err.isDisposed = true so user Release never flashes .err).
//   - BackTransArEnClient: lifecycle-safe FIFO Stage 2 client reusing ../opus-mt-ar-en/worker.js
//     (Xenova/opus-mt-ar-en, 110.88 MB q8 WASM, Apache-2.0) with genuine dispose() teardown.
//   - yieldToMain() using scheduler.yield() with setTimeout(0) fallback (modern-web-guidance).
//   - Pure DOM createElement builders (zero HTML string injection, zero raw hex literals) & tracked ObjectURL downloads.

import {
  DECODER_BYTES,
  DEVICE,
  ENCODER_BYTES,
  MODEL_MAX_LENGTH,
  MODEL_SIZE_MB,
  MODEL_TOTAL_BYTES,
  MODEL_VOCAB_SIZE,
  STAGE2_DTYPE,
  STAGE2_SIZE_MB,
  WASM_DTYPE,
} from "./opus-enar-core.mjs";

const OPUS_ENAR_WORKER_URL = new URL("./worker.js", import.meta.url);
const OPUS_AREN_WORKER_URL = new URL("../opus-mt-ar-en/worker.js", import.meta.url);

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
 * Lifecycle-safe FIFO client for OPUS-MT EN→AR worker.js.
 */
export class OpusEnArEngine {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = DEVICE;
    this.dtype = WASM_DTYPE;
    this.sizeMB = MODEL_SIZE_MB;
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
      ? this._workerFactory(OPUS_ENAR_WORKER_URL)
      : new Worker(OPUS_ENAR_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "Opus-MT EN→AR worker failed to start or crashed"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("Opus-MT EN→AR worker message deserialization failed"));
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
      this.device = msg.device || DEVICE;
      this.dtype = msg.dtype || WASM_DTYPE;
      this.sizeMB = msg.sizeMB ?? MODEL_SIZE_MB;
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
      const err = new Error(msg.message || "Opus-MT EN→AR worker error");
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

  /** Translate English text into RTL Arabic (optionally sentence-segmented, FIFO-serialized). */
  translate(payload, { onStream = null, onStep = null } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Opus-MT EN→AR model is not initialised yet."));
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
      return Promise.reject(new Error("Opus-MT EN→AR model is not initialised yet."));
    }
    const id = ++this._id;
    const msg = { type: "compareBeams", id, payload };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload: msg, resolve, reject });
      this._pumpQueue();
    });
  }

  /** Run paired A/B ablation (bidi numbers/acronyms or >>ara<< control-tag) in-worker. */
  ablatePairs(payload) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Opus-MT EN→AR model is not initialised yet."));
    }
    const id = ++this._id;
    const msg = { type: "ablatePairs", id, payload };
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
        promise: Promise.reject(new Error("Opus-MT EN→AR model is not initialised yet.")),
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
  dispose(reason = "Opus-MT EN→AR released from memory") {
    this._teardownWorker(makeDisposedError(reason), { sendDispose: true });
  }
}

/**
 * Lifecycle-safe FIFO Stage 2 client reusing ../opus-mt-ar-en/worker.js
 * (Xenova/opus-mt-ar-en, 110.88 MB q8 WASM, Apache-2.0) for EN→AR→EN round-trip verification.
 */
export class BackTransArEnClient {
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
      ? this._workerFactory(OPUS_AREN_WORKER_URL)
      : new Worker(OPUS_AREN_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "Opus-MT AR→EN verifier worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("Opus-MT AR→EN verifier worker sent an unreadable message"));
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
    const waiters = this._loadWaiters;
    this._loadWaiters = [];
    for (const lw of waiters) lw.reject(err);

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
      const info = { device: this.device, dtype: this.dtype, sizeMB: this.sizeMB };
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      for (const w of waiters) w.resolve(info);
      this._pumpQueue();
    } else if (msg.type === "result") {
      if (msg.id == null) return;
      const job = this._pending.get(msg.id);
      if (!job) return;
      this._pending.delete(msg.id);
      if (this._inFlight === msg.id) this._inFlight = null;
      job.resolve(msg);
      this._pumpQueue();
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "Opus-MT AR→EN verifier worker error");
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

  backTranslate(arabicText, { numBeams = 1, maxNewTokens = 256, splitSentences = true } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Opus-MT AR→EN verifier is not initialised yet."));
    }
    const cleanText = String(arabicText ?? "").trim();
    if (!cleanText) {
      return Promise.reject(new Error("Back-translation requires non-empty Arabic RTL text."));
    }
    const id = ++this._id;
    const msg = {
      type: "translate",
      id,
      payload: {
        text: cleanText,
        numBeams,
        maxNewTokens,
        splitSentences: Boolean(splitSentences),
        includeTokens: false,
      },
    };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload: msg, resolve, reject });
      this._pumpQueue();
    });
  }

  dispose(reason = "Opus-MT AR→EN verifier released from memory") {
    this._teardownWorker(makeDisposedError(reason), { sendDispose: true });
  }
}

// ── Pure DOM Helpers & Tracked Blob Downloads ─────────────────────────────────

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
    node.append(typeof child === "string" ? document.createTextNode(child) : child);
  }
  return node;
}

/** Render real SentencePiece tokens into an accessible chip container using pure DOM nodes. */
export function renderTokenChips(container, tokens, { emptyText = "No tokens yet." } = {}) {
  container.replaceChildren();
  if (!Array.isArray(tokens) || tokens.length === 0) {
    container.append(el("p", { className: "muted", textContent: emptyText }));
    return;
  }
  const frag = document.createDocumentFragment();
  for (const tok of tokens) {
    const piece = String(tok?.piece ?? "");
    const isUnk = piece === "<unk>";
    const isControl = /^>>[A-Za-z0-9_+-]+<<$/.test(piece);
    const isSpecial = piece === "</s>" || piece === "<pad>" || isUnk || isControl;
    const chip = el(
      "span",
      {
        className: `enar-tok-chip${isUnk ? " is-unk" : isSpecial ? " is-special" : ""}`,
        title: `SentencePiece ID ${tok.id}`,
      },
      el("span", { textContent: piece }),
      el("span", { className: "enar-tok-id", textContent: `#${tok.id}` }),
    );
    frag.append(chip);
  }
  container.append(frag);
}

/** Render word-diff token spans into a container using pure DOM nodes. */
export function renderDiffTokens(container, diffTokens) {
  container.replaceChildren();
  if (!Array.isArray(diffTokens) || diffTokens.length === 0) {
    container.append(el("span", { className: "muted", textContent: "—" }));
    return;
  }
  const frag = document.createDocumentFragment();
  diffTokens.forEach((tok, idx) => {
    if (idx > 0) frag.append(document.createTextNode(" "));
    if (tok.kind === "changed") {
      frag.append(el("mark", { className: "enar-diff-changed", textContent: tok.text }));
    } else {
      frag.append(document.createTextNode(tok.text));
    }
  });
  container.append(frag);
}

const pendingObjectUrls = new Set();

export function triggerBlobDownload(filename, content, mimeType) {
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
  }, 4000);
}

export function revokePendingDownloads() {
  for (const url of pendingObjectUrls) {
    try {
      URL.revokeObjectURL(url);
    } catch {
      // Ignore already-revoked URL.
    }
  }
  pendingObjectUrls.clear();
}
