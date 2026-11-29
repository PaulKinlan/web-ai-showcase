// Front-end lifecycle-safe Web Worker clients and DOM-only rendering helpers for
// DeBERTa-v2 Tiny Japanese IME (18.01 MB q8 WASM, local @huggingface/transformers@4.3.0)
// and Stage 2 Multilingual E5-Small (118 MB q8 WASM, shared 3.7.5).
//
// Invariants:
//   - Strict outbound FIFO serialization (<= 1 in-flight op per worker).
//   - Worker-identity guards so late messages from terminated workers never corrupt state.
//   - Fatal "error" / "messageerror" teardown so Retry spawns a fresh worker.
//   - Immediate-reject dispose() tagged with err.isDisposed = true so Release never flashes .status.err.
//   - ZERO HTML string injection (DOM-only element creation) and ZERO raw hex colors.
//   - Tracked Blob URL cleanup on pagehide.

import {
  MASK_TOKEN,
  STAGE2_DIM,
  STAGE2_DTYPE,
  STAGE2_SIZE_MB,
  VOCAB_SIZE,
  WASM_DTYPE,
  WASM_SIZE_MB,
} from "./deberta-ja-core.mjs";

const DEBERTA_WORKER_URL = new URL("./worker.js", import.meta.url);
const E5_WORKER_URL = new URL("./e5-worker.js", import.meta.url);

function makeDisposedError(message) {
  const err = new Error(message || "Model released from memory");
  err.isDisposed = true;
  return err;
}

export function isDisposedError(err) {
  return Boolean(err && err.isDisposed === true);
}

// ── 1. DeBERTa-v2 Tiny Japanese Worker Client ────────────────────────────────

export class DebertaJaEngine {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = "wasm";
    this.dtype = WASM_DTYPE;
    this.sizeMB = WASM_SIZE_MB;
    this.maskToken = MASK_TOKEN;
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
      ? this._workerFactory(DEBERTA_WORKER_URL)
      : new Worker(DEBERTA_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "DeBERTa-v2 Tiny Japanese worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("DeBERTa-v2 Tiny Japanese worker sent an unreadable message"));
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
      this.dtype = msg.dtype || WASM_DTYPE;
      this.sizeMB = msg.sizeMB ?? WASM_SIZE_MB;
      this.maskToken = msg.maskToken || MASK_TOKEN;
      this.vocabSize = msg.vocabSize ?? VOCAB_SIZE;

      const info = {
        device: this.device,
        dtype: this.dtype,
        sizeMB: this.sizeMB,
        maskToken: this.maskToken,
        vocabSize: this.vocabSize,
      };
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
      const err = new Error(msg.message || "DeBERTa-v2 Tiny Japanese worker error");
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

  /** Coalesced load() for limoXD/deberta-v2-tiny-japanese-ime-web (18.01 MB WASM q8). */
  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) {
      return Promise.resolve({
        device: this.device,
        dtype: this.dtype,
        sizeMB: this.sizeMB,
        maskToken: this.maskToken,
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

  /** Run off-main-thread Japanese fill-mask & optional finite IME candidate scoring in FIFO order. */
  fill(text, { segment = true, topk = 8, includeRawLogits = true, candidateTokens = [] } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(
        new Error("DeBERTa-v2 Tiny Japanese model is not initialised yet."),
      );
    }
    const id = ++this._id;
    const payload = {
      type: "fill",
      id,
      text: String(text ?? ""),
      segment: Boolean(segment),
      topk: Number(topk) || 8,
      includeRawLogits: Boolean(includeRawLogits),
      candidateTokens: Array.isArray(candidateTokens) ? candidateTokens : [],
    };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, resolve, reject });
      this._pumpQueue();
    });
  }

  /** Terminate the worker and immediately reject pending promises with isDisposed=true. */
  dispose(reason = "DeBERTa-v2 Tiny Japanese released from memory") {
    this._teardownWorker(makeDisposedError(reason), { sendDispose: true });
  }
}

// ── 2. Multilingual E5-Small Semantic Reranker Client (Stage 2) ──────────────

export class MultilingualE5Client {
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
      ? this._workerFactory(E5_WORKER_URL)
      : new Worker(E5_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "Multilingual E5-Small worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("Multilingual E5-Small worker sent an unreadable message"));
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
    } else if (msg.type === "scored") {
      if (msg.id == null) return;
      const job = this._pending.get(msg.id);
      if (!job) return;
      this._pending.delete(msg.id);
      if (this._inFlight === msg.id) this._inFlight = null;
      job.resolve(msg);
      this._pumpQueue();
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "Multilingual E5-Small worker error");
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

  score(reference, candidates = []) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Multilingual E5-Small model is not initialised yet."));
    }
    const id = ++this._id;
    const payload = {
      type: "score",
      id,
      reference: String(reference ?? ""),
      candidates: Array.isArray(candidates) ? candidates : [],
    };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, resolve, reject });
      this._pumpQueue();
    });
  }

  dispose(reason = "Multilingual E5-Small released from memory") {
    this._teardownWorker(makeDisposedError(reason), { sendDispose: true });
  }
}

// ── 3. DOM-Only Helpers, Yield, File I/O & Tracked Blob Downloads ────────────

export function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  if (attrs && typeof attrs === "object") {
    for (const [key, val] of Object.entries(attrs)) {
      if (val == null || val === false) continue;
      if (key === "className") {
        node.className = String(val);
      } else if (key === "text") {
        node.textContent = String(val);
      } else if (key === "style" && typeof val === "object") {
        for (const [sk, sv] of Object.entries(val)) {
          if (sv != null) node.style.setProperty(sk, String(sv));
        }
      } else if (key.startsWith("on") && typeof val === "function") {
        node.addEventListener(key.slice(2).toLowerCase(), val);
      } else if (val === true) {
        node.setAttribute(key, "");
      } else {
        node.setAttribute(key, String(val));
      }
    }
  }
  for (const child of children.flat()) {
    if (child == null || child === false) continue;
    if (typeof child === "string" || typeof child === "number") {
      node.appendChild(document.createTextNode(String(child)));
    } else {
      node.appendChild(child);
    }
  }
  return node;
}

export async function yieldToMain() {
  if (typeof globalThis.scheduler?.yield === "function") {
    await globalThis.scheduler.yield();
  } else {
    await new Promise((resolve) => setTimeout(resolve, 0));
  }
}

export function readTextFile(file) {
  return new Promise((resolve, reject) => {
    if (!file) {
      reject(new Error("No file selected."));
      return;
    }
    if (typeof file.text === "function") {
      file.text().then(resolve, reject);
      return;
    }
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result ?? ""));
    reader.onerror = () => reject(new Error("Failed to read file."));
    reader.readAsText(file);
  });
}

const activeBlobUrls = new Set();

export function revokePendingDownloads() {
  for (const url of activeBlobUrls) {
    try {
      URL.revokeObjectURL(url);
    } catch {
      // Ignore revoke errors.
    }
  }
  activeBlobUrls.clear();
}

export function triggerBlobDownload(content, filename, mime = "text/plain;charset=utf-8") {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  activeBlobUrls.add(url);
  const a = el("a", { href: url, download: filename, hidden: true });
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => {
    if (activeBlobUrls.has(url)) {
      URL.revokeObjectURL(url);
      activeBlobUrls.delete(url);
    }
  }, 60_000);
}

if (typeof window !== "undefined") {
  window.addEventListener("pagehide", revokePendingDownloads);
}

export function renderSubwordChips(container, chips = []) {
  container.replaceChildren();
  if (!chips.length) {
    container.appendChild(el("span", { className: "muted", text: "No tokens to display." }));
    return;
  }
  for (const ch of chips) {
    const cls = [
      "dj-tok",
      ch.isMask ? "is-mask" : "",
      ch.isSpecial && !ch.isMask ? "is-special" : "",
      ch.isWordStart ? "is-start" : "",
      ch.isContinuation ? "is-cont" : "",
    ].filter(Boolean).join(" ");
    container.appendChild(
      el(
        "span",
        {
          className: cls,
          title: `Token #${ch.index} · ID ${ch.id} · raw: ${ch.rawPiece}`,
        },
        el("span", { className: "dj-tok-text", lang: "ja", text: ch.display }),
        el("span", { className: "dj-tok-id", text: String(ch.id) }),
      ),
    );
  }
}

export function renderPredictionList(container, predictions = [], { selectedIndex = 0, onSelect = null } = {}) {
  container.replaceChildren();
  if (!predictions.length) {
    container.appendChild(el("span", { className: "muted", text: "No predictions yet." }));
    return;
  }
  const maxProb = Math.max(0.01, ...predictions.map((p) => Number(p.prob || 0)));
  predictions.forEach((pred, idx) => {
    const pct = (pred.prob * 100).toFixed(1);
    const barPct = Math.max(2, Math.round((pred.prob / maxProb) * 100));
    const logitStr = pred.rawLogit != null ? `logit ${pred.rawLogit.toFixed(2)}` : "";
    const row = el(
      "button",
      {
        type: "button",
        className: "dj-pred-row",
        "aria-pressed": idx === selectedIndex ? "true" : "false",
        onClick: onSelect ? () => onSelect(idx, pred) : null,
      },
      el("span", { className: "dj-pred-rank", text: `#${pred.rank}` }),
      el("span", { className: "dj-pred-tok", lang: "ja", text: pred.token_str }),
      el(
        "span",
        { className: "dj-pred-bar-wrap", "aria-hidden": "true" },
        el("span", { className: "dj-pred-bar", style: { "--pct": `${barPct}%` } }),
      ),
      el("span", { className: "dj-pred-meta", text: `${pct}%${logitStr ? ` · ${logitStr}` : ""}` }),
    );
    container.appendChild(row);
  });
}
