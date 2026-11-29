// Front-end lifecycle-safe Web Worker clients and DOM-only rendering helpers for
// DistilBERT Multilingual Cased (139.32 MB q8 WASM) and Stage 2 mBERT Language Detection (25.83 MB q8 WASM).
//
// Invariants:
//   - Strict outbound FIFO serialization (<= 1 in-flight op per worker) on both clients.
//   - Worker-identity guards so late messages from terminated workers never corrupt state.
//   - Fatal "error" / "messageerror" teardown so Retry spawns a fresh worker.
//   - Immediate-reject dispose() tagged with err.isDisposed = true so Release never flashes .status.err.
//   - ZERO HTML string injection (DOM-only element creation) and ZERO raw hex colors.
//   - Tracked Blob URL cleanup on pagehide.

import {
  STAGE2_DTYPE,
  STAGE2_LABELS_COUNT,
  STAGE2_SIZE_MB,
  VOCAB_SIZE,
  WASM_DTYPE,
  WASM_SIZE_MB,
} from "./distilbert-mbert-core.mjs";

const DISTIL_MBERT_WORKER_URL = new URL("./worker.js", import.meta.url);
const LANG_DETECT_WORKER_URL = new URL(
  "../mbert-language-detection/worker.js",
  import.meta.url,
);

function makeDisposedError(message) {
  const err = new Error(message || "Model released from memory");
  err.isDisposed = true;
  return err;
}

export function isDisposedError(err) {
  return Boolean(err && err.isDisposed === true);
}

// ── 1. DistilBERT Multilingual Cased Worker Client (Stage 1) ─────────────────

export class DistilMbertEngine {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = "wasm";
    this.dtype = WASM_DTYPE;
    this.sizeMB = WASM_SIZE_MB;
    this.maskToken = "[MASK]";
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
      ? this._workerFactory(DISTIL_MBERT_WORKER_URL)
      : new Worker(DISTIL_MBERT_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(
        new Error(
          e?.message || "DistilBERT Multilingual Cased worker crashed or failed to start",
        ),
      );
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("DistilBERT Multilingual Cased worker sent an unreadable message"));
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
      this.maskToken = msg.maskToken || "[MASK]";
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
      const err = new Error(msg.message || "DistilBERT Multilingual Cased worker error");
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

  /** Coalesced load() for onnx-community/distilbert-base-multilingual-cased-ONNX (139.32 MB WASM q8). */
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

  /** Run off-main-thread fill-mask inference in strict FIFO order. */
  fill(text, { topk = 8, includeRawLogits = true } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(
        new Error("DistilBERT Multilingual Cased model is not initialised yet."),
      );
    }
    const id = ++this._id;
    const payload = {
      type: "fill",
      id,
      text: String(text ?? ""),
      topk: Number(topk) || 8,
      includeRawLogits: Boolean(includeRawLogits),
    };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, resolve, reject });
      this._pumpQueue();
    });
  }

  /** Terminate the worker and immediately reject pending promises with isDisposed=true. */
  dispose(reason = "DistilBERT Multilingual Cased released from memory") {
    this._teardownWorker(makeDisposedError(reason), { sendDispose: true });
  }
}

// ── 2. Reused mBERT Language Detection Client (Stage 2) ──────────────────────

/**
 * Lifecycle-safe FIFO Stage 2 client reusing
 * ../mbert-language-detection/worker.js
 * (onnx-community/language_detection-ONNX, 25.83 MB q8 WASM, MIT, 201 FLORES-200 languages).
 */
export class MbertLangDetectClient {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = "wasm";
    this.dtype = STAGE2_DTYPE;
    this.sizeMB = STAGE2_SIZE_MB;
    this.nLabels = STAGE2_LABELS_COUNT;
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
      ? this._workerFactory(LANG_DETECT_WORKER_URL)
      : new Worker(LANG_DETECT_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(
        new Error(
          e?.message || "mBERT Language Detection worker crashed or failed to start",
        ),
      );
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("mBERT Language Detection worker sent an unreadable message"));
    });

    this.worker = worker;
    return worker;
  }

  _teardownWorker(err) {
    this.ready = false;
    this._loading = false;
    const w = this.worker;
    this.worker = null;
    if (w) {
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
      const info = {
        device: this.device,
        dtype: this.dtype,
        sizeMB: this.sizeMB,
        nLabels: this.nLabels,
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
      const err = new Error(msg.message || "mBERT Language Detection worker error");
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

  /** Coalesced load() for onnx-community/language_detection-ONNX (25.83 MB WASM q8). */
  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) {
      return Promise.resolve({
        device: this.device,
        dtype: this.dtype,
        sizeMB: this.sizeMB,
        nLabels: this.nLabels,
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

  /** Detect FLORES-200 language distribution for a single string in FIFO order. */
  detect(text) {
    if (!this.worker || !this.ready) {
      return Promise.reject(
        new Error("mBERT Language Detection Stage 2 model is not initialised yet."),
      );
    }
    const id = ++this._id;
    const payload = {
      type: "run",
      id,
      text: String(text ?? ""),
    };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, resolve, reject });
      this._pumpQueue();
    });
  }

  /** Sequentially classify an array of completed cloze candidate items via sibling worker. */
  async detectBatch(items) {
    const list = Array.isArray(items) ? items : [];
    const results = [];
    let totalMs = 0;
    for (const item of list) {
      const res = await this.detect(item.text);
      const ms = Number(res?.ms ?? 0);
      totalMs += ms;
      results.push({
        code: item.code,
        token: item.token,
        text: item.text,
        scores: Array.isArray(res?.scores) ? res.scores : [],
        ms,
        device: res?.device || this.device,
      });
    }
    return {
      results,
      ms: Math.max(1, Math.round(totalMs)),
      device: this.device,
    };
  }

  /** Terminate Stage 2 worker and reject pending promises with isDisposed=true. */
  dispose(reason = "mBERT Language Detection released from memory") {
    this._teardownWorker(makeDisposedError(reason));
  }
}

// ── 3. DOM-Only Rendering & File/Export Helpers ──────────────────────────────

export function el(tag, props = {}, children = []) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (v === undefined || v === null) continue;
    if (k === "className") node.className = String(v);
    else if (k === "textContent") node.textContent = String(v);
    else if (k === "dataset" && typeof v === "object") {
      for (const [dk, dv] of Object.entries(v)) node.dataset[dk] = String(dv);
    } else if (k === "style" && typeof v === "object") {
      Object.assign(node.style, v);
    } else if (k in node && k !== "list") {
      node[k] = v;
    } else {
      node.setAttribute(k, String(v));
    }
  }
  for (const ch of Array.isArray(children) ? children : [children]) {
    if (ch !== null && ch !== undefined) node.append(ch);
  }
  return node;
}

export function renderPredictionBars(container, predictions, { onSelect = null } = {}) {
  container.replaceChildren();
  const list = Array.isArray(predictions) ? predictions : [];
  if (!list.length) {
    container.append(
      el("span", { className: "muted", textContent: "No predictions available." }),
    );
    return;
  }
  const maxProb = Math.max(1e-6, ...list.map((p) => Number(p?.prob ?? 0)));
  for (let i = 0; i < list.length; i++) {
    const p = list[i];
    const pct = Math.max(0, Math.min(100, Number(p?.prob ?? 0) * 100));
    const fillPct = Math.max(2, (Number(p?.prob ?? 0) / maxProb) * 100);
    const tag = onSelect ? "button" : "div";
    const rowProps = {
      className: `dm-pred-row${onSelect ? " is-clickable" : ""}`,
    };
    if (onSelect) {
      rowProps.type = "button";
    }
    const row = el(tag, rowProps, [
      el("span", { className: "dm-pred-rank", textContent: `#${p.rank ?? i + 1}` }),
      el("span", {
        className: `dm-pred-tok${p.isContinuation ? " is-cont" : ""}`,
        dir: "auto",
        title: `Token ID ${p.tokenId} · WordPiece "${p.rawPiece}"`,
        textContent: p.token,
      }),
      el("span", { className: "dm-bar-track" }, [
        el("span", {
          className: "dm-bar-fill",
          style: { inlineSize: `${fillPct.toFixed(1)}%` },
        }),
      ]),
      el("span", { className: "dm-pred-prob", textContent: `${pct.toFixed(1)}%` }),
      el("span", {
        className: "dm-pred-logit",
        textContent: p.logit != null ? `z ${p.logit.toFixed(2)}` : `id ${p.tokenId}`,
      }),
    ]);
    if (onSelect) {
      row.addEventListener("click", () => onSelect(p));
    }
    container.append(row);
  }
}

export function renderWordPieceChips(container, chips) {
  container.replaceChildren();
  const list = Array.isArray(chips) ? chips : [];
  if (!list.length) {
    container.append(
      el("span", {
        className: "muted",
        textContent: "Run inference to inspect cased WordPiece tokens.",
      }),
    );
    return;
  }
  for (const c of list) {
    const cls = c.isMask
      ? "dm-tok-chip is-mask"
      : c.isUnknown
      ? "dm-tok-chip is-unk"
      : c.isSpecial
      ? "dm-tok-chip is-special"
      : c.isContinuation
      ? "dm-tok-chip is-subword"
      : "dm-tok-chip is-wordstart";
    container.append(
      el("span", {
        className: cls,
        dir: "auto",
        title: `Position ${c.index} · WordPiece ID ${c.id}`,
      }, [
        el("span", { className: "dm-tok-piece", textContent: c.display }),
        el("span", { className: "dm-tok-id", textContent: String(c.id) }),
      ]),
    );
  }
}

export function yieldToMain() {
  if (typeof globalThis.scheduler?.yield === "function") {
    return globalThis.scheduler.yield();
  }
  return new Promise((resolve) => setTimeout(resolve, 0));
}

export function readTextFile(file) {
  return new Promise((resolve, reject) => {
    if (!file) {
      reject(new Error("No file selected"));
      return;
    }
    if (file.size > 4 * 1024 * 1024) {
      reject(new Error(`File ${file.name} exceeds 4 MB local browser text limit`));
      return;
    }
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result ?? ""));
    reader.onerror = () => reject(reader.error || new Error(`Failed to read ${file.name}`));
    reader.readAsText(file);
  });
}

const pendingBlobUrls = new Set();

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
    URL.revokeObjectURL(url);
  }, 1500);
}

export function revokePendingDownloads() {
  for (const url of pendingBlobUrls) {
    URL.revokeObjectURL(url);
  }
  pendingBlobUrls.clear();
}
