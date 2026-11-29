// Front-end controller & DOM helpers for SmolLM2-360M Base (HuggingFaceTB/SmolLM2-360M):
//   - SmolLM2BaseEngine: strictly FIFO-serialized outbound queue, worker-identity guards, error/messageerror
//     teardown for Retry, coalesced load(), streaming token callbacks, Interruptable stop(), batch cancel,
//     and immediate-reject dispose() (tagged err.isDisposed = true so user Release never flashes .err).
//   - DebertaZeroShotClient: lifecycle-safe FIFO Stage 2 client reusing
//     ../deberta-v3-xsmall-zeroshot-v1-1-all-33/worker.js (95.9 MB q8 WASM, MIT).
//   - yieldToMain() using scheduler.yield() with setTimeout(0) fallback (modern-web-guidance).
//   - Pure DOM createElement builders (zero HTML string injection, zero raw hex literals).

import {
  DEVICE,
  MAX_POSITION_EMBEDDINGS,
  MODEL_SIZE_MB,
  MODEL_TOTAL_BYTES,
  MODEL_VOCAB_SIZE,
  STAGE2_DTYPE,
  STAGE2_SIZE_MB,
  WASM_DTYPE,
} from "./smollm2-base-core.mjs";

const SMOLLM2_WORKER_URL = new URL("./worker.js", import.meta.url);
const DEBERTA_ZS_WORKER_URL = new URL(
  "../deberta-v3-xsmall-zeroshot-v1-1-all-33/worker.js",
  import.meta.url,
);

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
 * Lifecycle-safe FIFO client for SmolLM2-360M Base worker.js.
 */
export class SmolLM2BaseEngine {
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
      ? this._workerFactory(SMOLLM2_WORKER_URL)
      : new Worker(SMOLLM2_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "SmolLM2-360M worker failed to start or crashed"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("SmolLM2-360M worker message deserialization failed"));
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
        maxLength: msg.maxLength || MAX_POSITION_EMBEDDINGS,
        totalBytes: msg.totalBytes || MODEL_TOTAL_BYTES,
      };
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      for (const w of waiters) w.resolve(this);
      this._pumpQueue();
    } else if (msg.type === "token" || msg.type === "stream") {
      if (msg.id != null && this._pending.has(msg.id)) {
        this._pending.get(msg.id).onStream?.(msg);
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
      const err = new Error(msg.message || "SmolLM2-360M worker error");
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

  _enqueue(type, payload, { onStream = null, onStep = null } = {}) {
    if (!this.worker || !this.ready) {
      return {
        jobId: 0,
        promise: Promise.reject(new Error("SmolLM2-360M model is not initialised yet.")),
      };
    }
    const id = ++this._id;
    const msg = { type, id, payload };
    const promise = new Promise((resolve, reject) => {
      this._queue.push({ id, payload: msg, resolve, reject, onStream, onStep });
      this._pumpQueue();
    });
    return { jobId: id, promise };
  }

  generate(payload, { onStream = null } = {}) {
    return this._enqueue("generate", payload, { onStream }).promise;
  }

  inspectLogits(payload) {
    return this._enqueue("inspectLogits", payload).promise;
  }

  compareSampling(payload) {
    return this._enqueue("compareSampling", payload).promise;
  }

  ablatePairs(payload) {
    return this._enqueue("ablatePairs", payload).promise;
  }

  generateBatch(payload, { onStep = null } = {}) {
    return this._enqueue("generateBatch", payload, { onStep });
  }

  stop() {
    if (!this.worker) return;
    try {
      this.worker.postMessage({ type: "stop" });
    } catch {
      // Worker already closed.
    }
  }

  cancelBatch(jobId) {
    const idx = this._queue.findIndex((j) => j.id === jobId);
    if (idx >= 0) {
      const [removed] = this._queue.splice(idx, 1);
      removed.resolve({
        type: "result",
        mode: "generateBatch",
        id: jobId,
        results: [],
        completed: 0,
        total: removed.payload?.payload?.items?.length || 0,
        totalInTokens: 0,
        totalOutTokens: 0,
        totalMs: 0,
        tokPerSec: 0,
        nanCount: 0,
        cancelled: true,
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

  /** Dispose pipeline and terminate worker cleanly (rejects active callers with err.isDisposed = true). */
  dispose(reason = "SmolLM2-360M released from memory") {
    this._teardownWorker(makeDisposedError(reason), { sendDispose: true });
  }
}

/**
 * Lifecycle-safe FIFO Stage 2 client reusing ../deberta-v3-xsmall-zeroshot-v1-1-all-33/worker.js.
 */
export class DebertaZeroShotClient {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = "wasm";
    this.dtype = STAGE2_DTYPE;
    this.sizeMB = STAGE2_SIZE_MB;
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
      ? this._workerFactory(DEBERTA_ZS_WORKER_URL)
      : new Worker(DEBERTA_ZS_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "DeBERTa-v3-XSmall Stage 2 worker failed"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("DeBERTa-v3-XSmall Stage 2 message deserialization failed"));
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
    for (const wt of waiters) wt.reject(err);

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
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      for (const wt of waiters) wt.resolve(this);
      this._pumpQueue();
    } else if (msg.type === "result") {
      const id = msg.id;
      if (id != null && this._pending.has(id)) {
        const job = this._pending.get(id);
        this._pending.delete(id);
        if (this._inFlight === id) this._inFlight = null;
        job.resolve(msg);
        this._pumpQueue();
      }
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "DeBERTa-v3-XSmall Stage 2 error");
      if (msg.id != null && this._pending.has(msg.id)) {
        const job = this._pending.get(msg.id);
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

  classify({ text, labels, hypothesisTemplate = "This text is {}.", multiLabel = false }) {
    if (!this.worker || !this.ready) {
      return Promise.reject(
        new Error("DeBERTa-v3-XSmall Stage 2 verifier is not initialised yet."),
      );
    }
    const id = ++this._id;
    const payload = {
      type: "classify",
      id,
      text: String(text ?? ""),
      labels: Array.isArray(labels) ? labels : [],
      hypothesisTemplate,
      multiLabel: Boolean(multiLabel),
    };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, resolve, reject });
      this._pumpQueue();
    });
  }

  dispose(reason = "DeBERTa-v3-XSmall Stage 2 released from memory") {
    this._teardownWorker(makeDisposedError(reason), { sendDispose: true });
  }
}

// ── Pure DOM Helpers (zero innerHTML) ─────────────────────────────────────────

export function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  if (attrs && typeof attrs === "object") {
    for (const [k, v] of Object.entries(attrs)) {
      if (v == null || v === false) continue;
      if (k === "className") node.className = String(v);
      else if (k === "textContent") node.textContent = String(v);
      else if (k === "dataset" && typeof v === "object") {
        for (const [dk, dv] of Object.entries(v)) {
          if (dv != null) node.dataset[dk] = String(dv);
        }
      } else if (k === "style" && typeof v === "object") {
        Object.assign(node.style, v);
      } else if (k === "hidden" || k === "disabled" || k === "checked" || k === "selected") {
        node[k] = Boolean(v);
      } else {
        node.setAttribute(k, v === true ? "" : String(v));
      }
    }
  }
  for (const child of children) {
    if (child == null || child === false) continue;
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return node;
}

export function renderTokenChips(container, tokens) {
  container.replaceChildren();
  if (!Array.isArray(tokens) || tokens.length === 0) {
    container.append(el("p", { className: "muted", textContent: "No tokens to display." }));
    return;
  }
  const frag = document.createDocumentFragment();
  for (const tok of tokens) {
    const piece = String(tok?.piece ?? "");
    const isSpecial = piece.startsWith("<|") || piece.startsWith("<repo") ||
      piece.startsWith("<file");
    const chip = el(
      "span",
      { className: `smol-tok-chip${isSpecial ? " is-special" : ""}` },
      el("span", { textContent: piece.replace(/\n/g, "↵") }),
      el("span", { className: "smol-tok-id", textContent: `#${tok.id}` }),
    );
    frag.append(chip);
  }
  container.append(frag);
}

export function renderNextTokenBars(container, topTokens, { highlightTop = true } = {}) {
  container.replaceChildren();
  if (!Array.isArray(topTokens) || topTokens.length === 0) {
    container.append(
      el("span", {
        className: "muted",
        textContent: "Run generation or inspect logits to view next-token probabilities.",
      }),
    );
    return;
  }
  const frag = document.createDocumentFragment();
  topTokens.forEach((item, idx) => {
    const pct = Math.max(0, Math.min(100, Number(item.pct) || 0));
    const printable = String(item.token ?? "").replace(/\n/g, "\\n").replace(/\t/g, "\\t");
    const labelText = printable === "" ? `(id ${item.id})` : `"${printable}"`;
    frag.append(
      el(
        "div",
        { className: "smol-prob-row" },
        el("span", {
          className: "smol-prob-tok",
          textContent: `${labelText}  [logit ${item.logit}]`,
        }),
        el("strong", { className: "mono", textContent: `${pct.toFixed(1)}%` }),
        el(
          "div",
          { className: "smol-prob-bar-bg", role: "presentation" },
          el("div", {
            className: `smol-prob-bar-fill${highlightTop && idx === 0 ? " is-good" : ""}`,
            style: { inlineSize: `${Math.max(1.5, pct)}%` },
          }),
        ),
      ),
    );
  });
  container.append(frag);
}

export function renderDiffTokens(container, tokens) {
  container.replaceChildren();
  if (!Array.isArray(tokens) || tokens.length === 0) {
    container.textContent = "—";
    return;
  }
  const frag = document.createDocumentFragment();
  tokens.forEach((tok, idx) => {
    if (idx > 0) frag.append(document.createTextNode(" "));
    if (tok.kind === "changed") {
      frag.append(el("span", { className: "smol-diff-changed", textContent: tok.text }));
    } else {
      frag.append(document.createTextNode(tok.text));
    }
  });
  container.append(frag);
}

const pendingBlobUrls = new Set();

export function revokePendingDownloads() {
  for (const url of pendingBlobUrls) {
    try {
      URL.revokeObjectURL(url);
    } catch {
      // Ignore revoke error.
    }
  }
  pendingBlobUrls.clear();
}

export function triggerBlobDownload(filename, content, mimeType) {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  pendingBlobUrls.add(url);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.style.display = "none";
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => {
    pendingBlobUrls.delete(url);
    try {
      URL.revokeObjectURL(url);
    } catch {
      // Ignore revoke error.
    }
  }, 60_000);
}
