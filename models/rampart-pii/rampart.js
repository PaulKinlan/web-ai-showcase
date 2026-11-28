// Front-end lifecycle-safe Web Worker clients and DOM-only rendering helpers for Rampart PII.
//
// Exports:
//   - RampartEngine: FIFO worker client for models/rampart-pii/worker.js (14.69 MB q4 WASM)
//   - ZeroShotComplianceClient: FIFO worker client reusing ../zero-shot-text/worker.js (70 MB q8 WASM)
//   - DOM-only rendering helpers (ZERO HTML string injection, ZERO raw hex colors):
//       el, renderHighlightedText, renderRedactedPreview, renderDiffColumns,
//       yieldToMain, readTextFile, copyToClipboard, triggerBlobDownload, revokePendingDownloads.
//
// Invariants:
//   - Strict outbound FIFO serialization (<= 1 in-flight op per worker) on both clients.
//   - Worker-identity guards so late messages from terminated workers never corrupt state.
//   - Fatal "error" / "messageerror" and load-phase error teardown so Retry spawns a clean worker.
//   - Immediate-reject dispose() tagged with err.isDisposed = true so Release never flashes .status.err.
//   - Tracked Blob URL cleanup on pagehide.

import {
  DEFAULT_CONFIDENCE_THRESHOLD,
  ENTITY_TYPE_MAP,
  ID2LABEL,
  NUM_LABELS,
  STAGE2_DTYPE,
  STAGE2_SIZE_MB,
  WASM_DTYPE,
  WASM_SIZE_MB,
} from "./rampart-core.mjs";

const RAMPART_WORKER_URL = new URL("./worker.js", import.meta.url);
const ZERO_SHOT_WORKER_URL = new URL("../zero-shot-text/worker.js", import.meta.url);

function makeDisposedError(message) {
  const err = new Error(message || "Model released from memory");
  err.isDisposed = true;
  return err;
}

// ── 1. Rampart PII Worker Client ─────────────────────────────────────────────

export class RampartEngine {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = "wasm";
    this.dtype = WASM_DTYPE;
    this.sizeMB = WASM_SIZE_MB;
    this.numLabels = NUM_LABELS;
    this.id2label = ID2LABEL;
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
      ? this._workerFactory(RAMPART_WORKER_URL)
      : new Worker(RAMPART_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "Rampart PII worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("Rampart PII worker sent an unreadable message"));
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
      this.numLabels = msg.numLabels ?? NUM_LABELS;
      if (msg.id2label) this.id2label = msg.id2label;

      const info = {
        device: this.device,
        dtype: this.dtype,
        sizeMB: this.sizeMB,
        numLabels: this.numLabels,
        id2label: this.id2label,
      };
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      for (const w of waiters) w.resolve(info);
      this._pumpQueue();
    } else if (msg.type === "result" || msg.type === "batchResult") {
      if (msg.id == null) return;
      const job = this._pending.get(msg.id);
      if (!job) return;
      this._pending.delete(msg.id);
      if (this._inFlight === msg.id) this._inFlight = null;
      job.resolve(msg);
      this._pumpQueue();
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "Rampart PII worker error");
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

  /** Coalesced load() for Rampart PII (14.69 MB WASM q4). */
  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) {
      return Promise.resolve({
        device: this.device,
        dtype: this.dtype,
        sizeMB: this.sizeMB,
        numLabels: this.numLabels,
        id2label: this.id2label,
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

  /** Run off-main-thread PII token classification on one text string in FIFO order. */
  analyze(text, { minScore = DEFAULT_CONFIDENCE_THRESHOLD } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Rampart PII model is not initialised yet."));
    }
    const id = ++this._id;
    const payload = { type: "analyze", id, text: String(text ?? ""), minScore };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, resolve, reject });
      this._pumpQueue();
    });
  }

  /** Run off-main-thread PII token classification across an array of text strings in FIFO order. */
  analyzeBatch(texts, { minScore = DEFAULT_CONFIDENCE_THRESHOLD } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Rampart PII model is not initialised yet."));
    }
    const id = ++this._id;
    const payload = {
      type: "analyzeBatch",
      id,
      texts: (Array.isArray(texts) ? texts : []).map((t) => String(t ?? "")),
      minScore,
    };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, resolve, reject });
      this._pumpQueue();
    });
  }

  /** Terminate the worker and immediately reject every queued/in-flight/load promise with isDisposed=true. */
  dispose(reason = "Rampart PII released from memory") {
    this._teardownWorker(makeDisposedError(reason), { sendDispose: true });
  }
}

// ── 2. Reused Zero-Shot NLI Compliance Stage Client (Multi-Model) ────────────

/**
 * Lifecycle-safe FIFO Stage 2 client reusing ../zero-shot-text/worker.js
 * (Xenova/nli-deberta-v3-xsmall, 70 MB q8 WASM, MIT) with zero weight duplication.
 */
export class ZeroShotComplianceClient {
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
      ? this._workerFactory(ZERO_SHOT_WORKER_URL)
      : new Worker(ZERO_SHOT_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "Zero-Shot NLI worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("Zero-Shot NLI worker sent an unreadable message"));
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
        // Already terminated.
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
      for (const w of waiters) w.resolve({ device: this.device, dtype: this.dtype, sizeMB: this.sizeMB });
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
      const err = new Error(msg.message || "Zero-Shot NLI worker error");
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

  /** Classify redacted text against candidate compliance labels in strict FIFO order. */
  classify(text, labels, multiLabel = true) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Zero-Shot Compliance classifier is not initialised yet."));
    }
    const cleanLabels = (Array.isArray(labels) ? labels : [])
      .map((l) => String(l ?? "").trim())
      .filter(Boolean);
    if (!cleanLabels.length) {
      return Promise.reject(new Error("Provide at least one compliance candidate label."));
    }
    const id = ++this._id;
    const payload = {
      type: "run",
      id,
      text: String(text ?? ""),
      labels: cleanLabels,
      multiLabel: Boolean(multiLabel),
    };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, resolve, reject });
      this._pumpQueue();
    });
  }

  /** Terminate the worker and immediately reject every pending/queued/load promise with isDisposed=true. */
  dispose(reason = "Zero-Shot Compliance classifier released from memory") {
    this._teardownWorker(makeDisposedError(reason));
  }
}

// ── 3. DOM-Only Rendering & Platform Helpers (ZERO HTML string injection) ────

export function el(tag, props = {}, children = []) {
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
      for (const [sk, sv] of Object.entries(v)) {
        if (sv != null) node.style[sk] = String(sv);
      }
    } else if (k in node && !k.includes("-") && k !== "list" && k !== "role") {
      node[k] = v;
    } else {
      node.setAttribute(k, v === true ? "" : String(v));
    }
  }
  const list = Array.isArray(children) ? children : [children];
  for (const child of list) {
    if (child == null || child === false) continue;
    if (typeof child === "string" || typeof child === "number") {
      node.append(document.createTextNode(String(child)));
    } else {
      node.append(child);
    }
  }
  return node;
}

/**
 * Render source text with semantic <mark> PII highlights using pure DOM nodes (TextNode + <mark>).
 * Never uses HTML string injection; pairs color with inline entity label tags so meaning never relies on color alone.
 */
export function renderHighlightedText(container, text, spans, { showTags = true } = {}) {
  const src = String(text ?? "");
  const sorted = (Array.isArray(spans) ? spans : [])
    .filter((s) => s && typeof s.start === "number" && typeof s.end === "number" && s.end > s.start)
    .slice()
    .sort((a, b) => a.start - b.start);

  const frag = document.createDocumentFragment();
  let cursor = 0;

  for (const span of sorted) {
    if (span.start < cursor) continue;
    if (span.start > cursor) {
      frag.append(document.createTextNode(src.slice(cursor, span.start)));
    }
    const meta = ENTITY_TYPE_MAP[span.type];
    const group = span.group || meta?.group || "identity";
    const scorePct = Math.round((span.score ?? 0) * 100);

    const mark = el(
      "mark",
      {
        className: `rp-mark rp-grp-${group}`,
        title: `${span.type} (${scorePct}% confidence)`,
        dataset: { type: span.type, group },
      },
      [document.createTextNode(src.slice(span.start, span.end))],
    );
    if (showTags) {
      mark.append(
        el("span", {
          className: "rp-tag",
          textContent: span.type,
        }),
      );
    }
    frag.append(mark);
    cursor = span.end;
  }

  if (cursor < src.length) {
    frag.append(document.createTextNode(src.slice(cursor)));
  }

  if (!src.length) {
    frag.append(el("span", { className: "muted", textContent: "Enter or paste text above to scan for PII." }));
  }

  container.replaceChildren(frag);
}

/**
 * Render redacted output with semantic <ins> replacement badges using pure DOM nodes.
 */
export function renderRedactedPreview(container, redactedResult) {
  const frag = document.createDocumentFragment();
  const text = String(redactedResult?.redactedText ?? "");
  const reps = Array.isArray(redactedResult?.replacements) ? redactedResult.replacements : [];

  if (!text.length) {
    frag.append(el("span", { className: "muted", textContent: "Redacted output will appear here." }));
    container.replaceChildren(frag);
    return;
  }

  let cursor = 0;
  for (const rep of reps) {
    if (rep.redactedStart < cursor) continue;
    if (rep.redactedStart > cursor) {
      frag.append(document.createTextNode(text.slice(cursor, rep.redactedStart)));
    }
    frag.append(
      el("ins", {
        className: `rp-ins rp-grp-${rep.group || "identity"}`,
        title: `Replaced ${rep.type} (${Math.round((rep.score ?? 0) * 100)}%)`,
        textContent: rep.replacement,
      }),
    );
    cursor = rep.redactedEnd;
  }

  if (cursor < text.length) {
    frag.append(document.createTextNode(text.slice(cursor)));
  }

  container.replaceChildren(frag);
}

/**
 * Yield to the main thread cleanly using scheduler.yield() with setTimeout(0) fallback
 * (per modern-web-guidance: break-up-long-tasks).
 */
export async function yieldToMain() {
  if (typeof globalThis.scheduler?.yield === "function") {
    await globalThis.scheduler.yield();
  } else {
    await new Promise((resolve) => setTimeout(resolve, 0));
  }
}

/**
 * Read a local text/csv/json/log file cleanly with size guard (default 2 MB).
 */
export async function readTextFile(file, maxBytes = 2 * 1024 * 1024) {
  if (!file) throw new Error("No file selected.");
  if (file.size > maxBytes) {
    throw new Error(
      `File is too large (${(file.size / 1_000_000).toFixed(2)} MB). Keep local uploads under ${(maxBytes / 1_000_000).toFixed(1)} MB.`,
    );
  }
  return await file.text();
}

/**
 * Copy text to clipboard cleanly with honest success/failure return.
 */
export async function copyToClipboard(text) {
  if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
    await navigator.clipboard.writeText(String(text ?? ""));
    return true;
  }
  throw new Error("Clipboard API is unavailable in this browser context.");
}

// Tracked Blob URLs so pagehide always revokes any pending downloads.
const pendingBlobUrls = new Set();

export function triggerBlobDownload(filename, content, mimeType = "text/plain;charset=utf-8") {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  pendingBlobUrls.add(url);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.rel = "noopener";
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => {
    if (pendingBlobUrls.has(url)) {
      URL.revokeObjectURL(url);
      pendingBlobUrls.delete(url);
    }
  }, 60_000);
}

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
