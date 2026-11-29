// Front-end lifecycle-safe Web Worker clients, effortless file/drop/paste handlers, HiDPI Canvas 2D
// PCA / drift / bitext renderers (design tokens only), and DOM-only renderers for:
// sentence-transformers/paraphrase-multilingual-mpnet-base-v2
// -> Xenova/paraphrase-multilingual-mpnet-base-v2 + Stage 2 mDeBERTa-v3 Multilingual NLI.
//
// Invariants:
// - Strict outbound FIFO serialization (<= 1 in-flight op per worker) on both clients.
// - Worker-identity guards so late messages from terminated workers never corrupt state.
// - Fatal "error" / "messageerror" and load-phase error teardown so Retry spawns a clean worker.
// - Immediate-reject dispose() tagged with err.isDisposed = true so Release never flashes .status.err.
// - Tracked Blob URL cleanup on pagehide.
// - ZERO HTML string injection (DOM builders only) and ZERO raw hex color literals anywhere.

import {
  EMBEDDING_DIM,
  MAX_POSITION_EMBEDDINGS,
  MODEL_MAX_LENGTH,
  POOLING,
  SBERT_MAX_SEQ_LENGTH,
  STAGE2_DTYPE,
  STAGE2_SIZE_MB,
  VOCAB_SIZE,
  WASM_DTYPE,
  WASM_SIZE_MB,
} from "./mpnet-multi-core.mjs";

const MPNET_WORKER_URL = new URL("./worker.js", import.meta.url);
const MDEBERTA_WORKER_URL = new URL(
  "../mdeberta-v3-base-xnli-multilingual-nli-2mil7/worker.js",
  import.meta.url,
);

function makeDisposedError(reason) {
  const err = new Error(reason || "Model released from memory");
  err.isDisposed = true;
  return err;
}

class FifoWorkerClient {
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

  _resolveReady(info) {
    this.ready = true;
    this._loading = false;
    const waiters = this._loadWaiters;
    this._loadWaiters = [];
    for (const w of waiters) w.resolve(info);
    this._pumpQueue();
  }

  _handleError(msg) {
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

  _enqueue(payload, extraMeta = {}) {
    return new Promise((resolve, reject) => {
      this._queue.push({ id: payload.id, payload, resolve, reject, ...extraMeta });
      this._pumpQueue();
    });
  }

  dispose(reason = `${this._name} released from memory`) {
    this._teardownWorker(makeDisposedError(reason), { sendDispose: true });
  }
}

// ── 1. Paraphrase Multilingual MPNet Worker Client ────────────────────────────

function unpackFlatVectors(flat, n, dim) {
  const out = new Array(n);
  if (!(flat instanceof Float64Array || ArrayBuffer.isView(flat) || Array.isArray(flat))) {
    return out;
  }
  for (let i = 0; i < n; i++) {
    const row = new Float64Array(dim);
    const base = i * dim;
    for (let j = 0; j < dim; j++) row[j] = Number(flat[base + j] ?? 0);
    out[i] = row;
  }
  return out;
}

export class ParaphraseMpnetEngine extends FifoWorkerClient {
  constructor({ workerFactory = null } = {}) {
    super({ workerFactory, url: MPNET_WORKER_URL, name: "paraphrase-multilingual-mpnet-base-v2" });
    this.device = "wasm";
    this.dtype = WASM_DTYPE;
    this.sizeMB = WASM_SIZE_MB;
    this.pooling = POOLING;
    this.dim = EMBEDDING_DIM;
    this.maxPositionEmbeddings = MAX_POSITION_EMBEDDINGS;
    this.modelMaxLength = MODEL_MAX_LENGTH;
    this.sbertMaxSeqLength = SBERT_MAX_SEQ_LENGTH;
    this.vocabSize = VOCAB_SIZE;
    this._activeBatchId = null;
  }

  _info() {
    return {
      device: this.device,
      dtype: this.dtype,
      sizeMB: this.sizeMB,
      pooling: this.pooling,
      dim: this.dim,
      maxPositionEmbeddings: this.maxPositionEmbeddings,
      modelMaxLength: this.modelMaxLength,
      sbertMaxSeqLength: this.sbertMaxSeqLength,
      vocabSize: this.vocabSize,
    };
  }

  _onMessage(msg) {
    if (!msg || typeof msg !== "object") return;
    if (msg.type === "progress") {
      this.onProgress?.(msg.p);
    } else if (msg.type === "ready") {
      this.device = msg.device || "wasm";
      this.dtype = msg.dtype || WASM_DTYPE;
      this.sizeMB = msg.sizeMB ?? WASM_SIZE_MB;
      this.pooling = msg.pooling || POOLING;
      this.dim = msg.dim ?? EMBEDDING_DIM;
      this.maxPositionEmbeddings = msg.maxPositionEmbeddings ?? MAX_POSITION_EMBEDDINGS;
      this.modelMaxLength = msg.modelMaxLength ?? MODEL_MAX_LENGTH;
      this.sbertMaxSeqLength = msg.sbertMaxSeqLength ?? SBERT_MAX_SEQ_LENGTH;
      this.vocabSize = msg.vocabSize ?? VOCAB_SIZE;
      this._resolveReady(this._info());
    } else if (msg.type === "batch-progress") {
      const job = this._pending.get(msg.id);
      job?.onBatchProgress?.({
        done: msg.done,
        total: msg.total,
        label: msg.label,
        ms: msg.ms,
      });
    } else if (msg.type === "result") {
      if (msg.id == null) return;
      const job = this._pending.get(msg.id);
      if (!job) return;
      this._pending.delete(msg.id);
      if (this._inFlight === msg.id) this._inFlight = null;
      if (this._activeBatchId === msg.id) this._activeBatchId = null;

      if (msg.parity) {
        job.resolve(msg.parity);
      } else if (msg.mode === "batch") {
        const n = Number(msg.n ?? 0);
        const dim = Number(msg.dim ?? this.dim);
        job.resolve({
          items: Array.isArray(msg.items) ? msg.items : [],
          embeddings: unpackFlatVectors(msg.flat, n, dim),
          dim,
          n,
          cancelled: Boolean(msg.cancelled),
          nanCount: Number(msg.nanCount ?? 0),
          ms: Number(msg.ms ?? 0),
          device: msg.device || this.device,
          dtype: msg.dtype || this.dtype,
          maxLength: Number(msg.maxLength ?? SBERT_MAX_SEQ_LENGTH),
        });
      } else {
        const n = Number(msg.n ?? 0);
        const dim = Number(msg.dim ?? this.dim);
        job.resolve({
          embeddings: unpackFlatVectors(msg.flat, n, dim),
          norms: Array.isArray(msg.norms) ? msg.norms : [],
          dim,
          n,
          maxLength: Number(msg.maxLength ?? SBERT_MAX_SEQ_LENGTH),
          tokenMeta: Array.isArray(msg.tokenMeta) ? msg.tokenMeta : [],
          nanCount: Number(msg.nanCount ?? 0),
          ms: Number(msg.ms ?? 0),
          device: msg.device || this.device,
          dtype: msg.dtype || this.dtype,
          pooling: msg.pooling || this.pooling,
        });
      }
      this._pumpQueue();
    } else if (msg.type === "error") {
      if (this._activeBatchId === msg.id) this._activeBatchId = null;
      this._handleError(msg);
    }
  }

  /** Coalesced load() for Xenova/paraphrase-multilingual-mpnet-base-v2 (295.7 MB WASM q8). */
  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) return Promise.resolve(this._info());
    const worker = this._ensureWorker();
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (this._loadWaiters.length === 1 && !this._loading) {
        this._loading = true;
        worker.postMessage({ type: "load" });
      }
    });
  }

  /** Embed an array of texts off the main thread in strict FIFO order. */
  embed(texts, { maxLength = SBERT_MAX_SEQ_LENGTH, includeTokens = true } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(
        new Error("paraphrase-multilingual-mpnet-base-v2 is not initialised yet."),
      );
    }
    const clean = (Array.isArray(texts) ? texts : [])
      .map((t) => String(t ?? ""))
      .filter((t) => t.trim().length > 0);
    if (!clean.length) {
      return Promise.reject(new Error("Provide at least one non-empty text to embed."));
    }
    const id = ++this._id;
    return this._enqueue({
      type: "embed",
      id,
      texts: clean,
      maxLength,
      includeTokens,
    });
  }

  /** Run cancellable batch embedding with per-item progress streaming. */
  embedBatch(items, { maxLength = SBERT_MAX_SEQ_LENGTH, onBatchProgress = null } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(
        new Error("paraphrase-multilingual-mpnet-base-v2 is not initialised yet."),
      );
    }
    const clean = (Array.isArray(items) ? items : []).filter((r) => String(r?.text ?? "").trim());
    if (!clean.length) {
      return Promise.reject(new Error("No non-empty items in batch."));
    }
    const id = ++this._id;
    this._activeBatchId = id;
    return this._enqueue(
      {
        type: "batch",
        id,
        items: clean,
        maxLength,
      },
      { onBatchProgress },
    );
  }

  cancelBatch() {
    if (this.worker && this._activeBatchId != null) {
      try {
        this.worker.postMessage({ type: "cancel", id: this._activeBatchId });
      } catch {
        // Worker closing.
      }
    }
  }

  /** Verify stock pipeline("feature-extraction", { pooling: "mean", normalize: true }) parity. */
  parity(texts, { maxLength = SBERT_MAX_SEQ_LENGTH } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(
        new Error("paraphrase-multilingual-mpnet-base-v2 is not initialised yet."),
      );
    }
    const id = ++this._id;
    return this._enqueue({
      type: "parity",
      id,
      texts: Array.isArray(texts) ? texts : [],
      maxLength,
    });
  }

  dispose(reason = "paraphrase-multilingual-mpnet-base-v2 released from memory") {
    this._activeBatchId = null;
    super.dispose(reason);
  }
}

// ── 2. Reused Stage 2 Sibling Client (mDeBERTa-v3 Multilingual NLI) ──────────

export class MdebertaNliClient extends FifoWorkerClient {
  constructor({ workerFactory = null } = {}) {
    super({
      workerFactory,
      url: MDEBERTA_WORKER_URL,
      name: "mDeBERTa-v3 Multilingual NLI",
    });
    this.device = "wasm";
    this.dtype = STAGE2_DTYPE;
    this.sizeMB = STAGE2_SIZE_MB;
    this.id2label = { 0: "entailment", 1: "neutral", 2: "contradiction" };
  }

  _info() {
    return {
      device: this.device,
      dtype: this.dtype,
      sizeMB: this.sizeMB,
      id2label: this.id2label,
    };
  }

  _onMessage(msg) {
    if (!msg || typeof msg !== "object") return;
    if (msg.type === "progress") {
      this.onProgress?.(msg.p);
    } else if (msg.type === "ready") {
      this.device = msg.device || "wasm";
      this.dtype = msg.dtype || STAGE2_DTYPE;
      this.sizeMB = msg.sizeMB ?? STAGE2_SIZE_MB;
      if (msg.id2label) this.id2label = msg.id2label;
      this._resolveReady(this._info());
    } else if (msg.type === "classify-progress") {
      const job = this._pending.get(msg.id);
      job?.onItemProgress?.({
        done: msg.done,
        total: msg.total,
        label: msg.label,
        usedTokens: msg.usedTokens,
      });
    } else if (msg.type === "result") {
      if (msg.id == null) return;
      const job = this._pending.get(msg.id);
      if (!job) return;
      this._pending.delete(msg.id);
      if (this._inFlight === msg.id) this._inFlight = null;
      job.resolve(msg);
      this._pumpQueue();
    } else if (msg.type === "error") {
      this._handleError(msg);
    }
  }

  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) return Promise.resolve(this._info());
    const worker = this._ensureWorker();
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (this._loadWaiters.length === 1 && !this._loading) {
        this._loading = true;
        worker.postMessage({ type: "load" });
      }
    });
  }

  /** Verify whether `premise` entails, is neutral toward, or contradicts `hypothesis` claim. */
  verifyPair(premise, hypothesis, { onItemProgress = null } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("mDeBERTa-v3 Multilingual NLI is not initialised yet."));
    }
    const cleanPremise = String(premise ?? "").trim();
    const cleanHypothesis = String(hypothesis ?? "").trim();
    if (!cleanPremise || !cleanHypothesis) {
      return Promise.reject(new Error("Provide both a passage and a claim to verify."));
    }
    const id = ++this._id;
    return this._enqueue(
      {
        type: "classify",
        id,
        text: cleanPremise,
        labels: [cleanHypothesis],
        hypothesisTemplate: "{}",
        multiLabel: true,
      },
      { onItemProgress },
    );
  }
}

// ── 3. DOM-Only Helpers, Effortless File/Drop/Paste & Tracked Downloads ──────

export function el(tag, props = {}, children = []) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(props || {})) {
    if (v == null || v === false) continue;
    if (k === "className") node.className = String(v);
    else if (k === "textContent") node.textContent = String(v);
    else if (k === "dataset" && typeof v === "object") {
      for (const [dk, dv] of Object.entries(v)) node.dataset[dk] = String(dv);
    } else if (k.startsWith("on") && typeof v === "function") {
      node.addEventListener(k.slice(2).toLowerCase(), v);
    } else if (v === true) {
      node.setAttribute(k, "");
    } else {
      node.setAttribute(k, String(v));
    }
  }
  for (const child of Array.isArray(children) ? children : [children]) {
    if (child == null || child === false) continue;
    node.append(typeof child === "string" ? document.createTextNode(child) : child);
  }
  return node;
}

const ACCEPTED_EXT = [".txt", ".md", ".markdown", ".csv", ".json"];

export function isAcceptedFile(file) {
  if (!file) return false;
  const name = String(file.name || "").toLowerCase();
  const type = String(file.type || "").toLowerCase();
  if (ACCEPTED_EXT.some((ext) => name.endsWith(ext))) return true;
  return (
    type.startsWith("text/") ||
    type === "application/json" ||
    type === "application/csv"
  );
}

export function wireFileAndDrop(
  dropZone,
  fileInput,
  onFiles,
  { isBusy = () => false, multiple = false, onReject = null } = {},
) {
  if (!dropZone || !fileInput) return () => {};
  let dragDepth = 0;

  const acceptList = (files) => {
    const arr = Array.from(files || []);
    const valid = arr.filter(isAcceptedFile);
    if (!valid.length) {
      onReject?.("Unsupported file type. Drop .txt, .md, .csv, or .json files.");
      return;
    }
    onFiles(multiple ? valid : valid.slice(0, 1));
  };

  const onChange = () => {
    if (isBusy()) {
      fileInput.value = "";
      return;
    }
    if (fileInput.files?.length) acceptList(fileInput.files);
    fileInput.value = "";
  };

  const onDragEnter = (e) => {
    e.preventDefault();
    if (isBusy()) return;
    dragDepth += 1;
    dropZone.classList.add("is-drag");
  };
  const onDragOver = (e) => {
    e.preventDefault();
  };
  const onDragLeave = (e) => {
    e.preventDefault();
    dragDepth = Math.max(0, dragDepth - 1);
    if (dragDepth === 0) dropZone.classList.remove("is-drag");
  };
  const onDrop = (e) => {
    e.preventDefault();
    dragDepth = 0;
    dropZone.classList.remove("is-drag");
    if (isBusy()) return;
    if (e.dataTransfer?.files?.length) acceptList(e.dataTransfer.files);
  };

  fileInput.addEventListener("change", onChange);
  dropZone.addEventListener("dragenter", onDragEnter);
  dropZone.addEventListener("dragover", onDragOver);
  dropZone.addEventListener("dragleave", onDragLeave);
  dropZone.addEventListener("drop", onDrop);

  return () => {
    fileInput.removeEventListener("change", onChange);
    dropZone.removeEventListener("dragenter", onDragEnter);
    dropZone.removeEventListener("dragover", onDragOver);
    dropZone.removeEventListener("dragleave", onDragLeave);
    dropZone.removeEventListener("drop", onDrop);
  };
}

export function wireWindowPaste(
  { onFiles, onText },
  { isBusy = () => false, multiple = false, target = window } = {},
) {
  const onPaste = (e) => {
    if (isBusy()) return;
    const active = document.activeElement;
    if (active && (active.tagName === "TEXTAREA" || active.tagName === "INPUT")) return;
    const cd = e.clipboardData;
    if (!cd) return;
    const files = Array.from(cd.files || []).filter(isAcceptedFile);
    if (files.length && onFiles) {
      e.preventDefault();
      onFiles(multiple ? files : files.slice(0, 1));
      return;
    }
    const text = cd.getData?.("text/plain");
    if (text && text.trim() && onText) {
      e.preventDefault();
      onText(text);
    }
  };

  target.addEventListener("paste", onPaste);
  return () => target.removeEventListener("paste", onPaste);
}

const pendingDownloadUrls = new Set();

export function revokePendingDownloads() {
  for (const url of pendingDownloadUrls) {
    try {
      URL.revokeObjectURL(url);
    } catch {
      // ignore
    }
  }
  pendingDownloadUrls.clear();
}

export function triggerTextDownload(text, filename, mime = "text/plain;charset=utf-8") {
  const blob = new Blob([text], { type: mime });
  const url = URL.createObjectURL(blob);
  pendingDownloadUrls.add(url);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.style.display = "none";
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => {
    if (pendingDownloadUrls.delete(url)) {
      try {
        URL.revokeObjectURL(url);
      } catch {
        // ignore
      }
    }
  }, 60_000);
}

export async function yieldToMain() {
  if (typeof globalThis.scheduler?.yield === "function") await globalThis.scheduler.yield();
  else await new Promise((resolve) => setTimeout(resolve, 0));
}

// ── 4. Design-Token Color Resolution & Collision-Free Label Placement ────────

let tokenProbeCtx = null;
export function resolveCssColor(varName, fallbackCss) {
  if (typeof document === "undefined") return fallbackCss;
  const raw = getComputedStyle(document.documentElement).getPropertyValue(varName).trim();
  const val = raw || fallbackCss;
  if (!tokenProbeCtx) {
    const c = document.createElement("canvas");
    c.width = 1;
    c.height = 1;
    tokenProbeCtx = c.getContext("2d");
  }
  if (!tokenProbeCtx) return val;
  tokenProbeCtx.fillStyle = fallbackCss;
  tokenProbeCtx.fillStyle = val;
  return tokenProbeCtx.fillStyle || fallbackCss;
}

/**
 * Deterministic collision-free label placement for 2D PCA / drift canvases down to 360px mobile.
 */
export function computeLabelBoxes(items = [], width = 328, height = 260, { pad = 8 } = {}) {
  const placed = [];
  const offsets = [
    [10, -10],
    [10, 12],
    [-10, -10],
    [-10, 12],
    [0, -18],
    [0, 18],
    [14, -22],
    [14, 22],
  ];

  const overlap = (a, b) =>
    !(a.x + a.w + 2 <= b.x || b.x + b.w + 2 <= a.x || a.y + a.h + 2 <= b.y || b.y + b.h + 2 <= a.y);

  for (const item of items) {
    const w = Math.max(24, Number(item.w ?? 64));
    const h = Math.max(14, Number(item.h ?? 18));
    let best = null;
    for (const [dx, dy] of offsets) {
      const rawX = dx < 0 ? item.px + dx - w : dx === 0 ? item.px - w / 2 : item.px + dx;
      const rawY = item.py + dy - h / 2;
      const x = Math.max(pad, Math.min(width - pad - w, rawX));
      const y = Math.max(pad, Math.min(height - pad - h, rawY));
      const candidate = { x, y, w, h };
      if (!placed.some((p) => overlap(candidate, p))) {
        best = candidate;
        break;
      }
    }
    if (!best) {
      // Spiral vertical nudge fallback inside safe canvas bounds
      for (let step = 0; step < 24; step++) {
        const yTry = pad + ((item.py + step * 18) % Math.max(20, height - pad * 2 - h));
        const xTry = Math.max(pad, Math.min(width - pad - w, item.px - w / 2));
        const candidate = { x: xTry, y: yTry, w, h };
        if (!placed.some((p) => overlap(candidate, p))) {
          best = candidate;
          break;
        }
      }
    }
    if (!best) {
      best = {
        x: Math.max(pad, Math.min(width - pad - w, item.px + 8)),
        y: Math.max(pad, Math.min(height - pad - h, item.py - h / 2)),
        w,
        h,
      };
    }
    placed.push(best);
  }
  return placed;
}

// ── 5. Shared DOM & HiDPI Canvas 2D Renderers ────────────────────────────────

export function renderRankedList(
  container,
  rows = [],
  emptyMsg = "Run embedding to inspect results.",
) {
  if (!container) return;
  if (!rows.length) {
    container.replaceChildren(el("p", { className: "muted", textContent: emptyMsg }));
    return;
  }
  const frag = document.createDocumentFragment();
  rows.forEach((row, idx) => {
    const pct = Math.max(0, Math.min(100, row.score * 100));
    frag.append(
      el("li", { className: `mp-bar-item${idx === 0 ? " is-top" : ""}` }, [
        el("div", { className: "mp-bar-head" }, [
          el("span", { className: "mp-bar-label", dir: "auto" }, [
            el("span", { className: "mp-rank-pill", textContent: `#${idx + 1}` }),
            document.createTextNode(` ${row.label}`),
          ]),
          el("span", { className: "mp-bar-score", textContent: row.score.toFixed(3) }),
        ]),
        el("div", { className: "mp-bar-track" }, [
          el("div", {
            className: "mp-bar-fill",
            style: `inline-size: ${Math.max(2, pct).toFixed(1)}%`,
          }),
        ]),
        row.sub ? el("p", { className: "mp-bar-sub", dir: "auto", textContent: row.sub }) : null,
      ]),
    );
  });
  container.replaceChildren(el("ul", { className: "mp-bar-list" }, [frag]));
}

export function renderCosineMatrix(
  container,
  matrix = [],
  labels = [],
  { selected = null, onSelect = null } = {},
) {
  if (!container) return;
  if (!matrix.length) {
    container.replaceChildren(
      el("span", {
        className: "muted",
        textContent: "Run embedding to compute the cosine matrix.",
      }),
    );
    return;
  }
  const n = matrix.length;
  const headerCells = [el("th", { scope: "col", textContent: "Pair" })];
  for (let j = 0; j < n; j++) {
    headerCells.push(
      el("th", { scope: "col", title: labels[j] || `S${j + 1}`, textContent: `S${j + 1}` }),
    );
  }

  const bodyRows = [];
  for (let i = 0; i < n; i++) {
    const tds = [
      el("th", { scope: "row", title: labels[i] || `S${i + 1}`, textContent: `S${i + 1}` }),
    ];
    for (let j = 0; j < n; j++) {
      const val = Number(matrix[i][j] ?? 0);
      const isSel = selected && selected.i === i && selected.j === j;
      const cls = `mp-cell-btn${isSel ? " is-selected" : ""}`;
      const strength = Math.max(0, Math.min(1, val));
      const bgStyle = i === j
        ? "background: var(--bg-secondary)"
        : val >= 0.65
        ? `background: color-mix(in srgb, var(--good) ${
          Math.round(strength * 28)
        }%, var(--bg-raised))`
        : val >= 0.35
        ? `background: color-mix(in srgb, var(--accent) ${
          Math.round(strength * 24)
        }%, var(--bg-raised))`
        : `background: color-mix(in srgb, var(--warn) ${
          Math.round((1 - strength) * 10)
        }%, var(--bg-raised))`;
      tds.push(
        el("td", {}, [
          el("button", {
            type: "button",
            className: cls,
            style: bgStyle,
            textContent: val.toFixed(2),
            "aria-label": `Similarity between S${i + 1} and S${j + 1}: ${val.toFixed(3)}`,
            onClick: () => onSelect?.(i, j, val),
          }),
        ]),
      );
    }
    bodyRows.push(el("tr", {}, tds));
  }

  container.replaceChildren(
    el("table", { className: "mp-matrix" }, [
      el("thead", {}, [el("tr", {}, headerCells)]),
      el("tbody", {}, bodyRows),
    ]),
  );
}

export function renderSentencePieceChips(container, pieces = []) {
  if (!container) return;
  if (!pieces.length) {
    container.replaceChildren(
      el("span", {
        className: "muted",
        textContent: "250k XLM-R SentencePiece subword tokens appear after embedding.",
      }),
    );
    return;
  }
  const frag = document.createDocumentFragment();
  for (const p of pieces) {
    const cls = p.isSpecial
      ? "mp-sp-chip is-special"
      : p.isUnknown
      ? "mp-sp-chip is-unk"
      : "mp-sp-chip";
    frag.append(
      el("span", {
        className: cls,
        title: `id=${p.id} · token=${p.token}`,
        textContent: p.token,
      }),
    );
  }
  container.replaceChildren(frag);
}

export function renderVectorStrip(container, vec = [], count = 96) {
  if (!container) return;
  if (!vec?.length) {
    container.replaceChildren();
    return;
  }
  const limit = Math.min(count, vec.length);
  let maxAbs = 0.01;
  for (let i = 0; i < limit; i++) {
    const a = Math.abs(Number(vec[i] ?? 0));
    if (a > maxAbs) maxAbs = a;
  }
  const frag = document.createDocumentFragment();
  for (let i = 0; i < limit; i++) {
    const v = Number(vec[i] ?? 0);
    const pct = Math.min(100, Math.max(12, Math.round((Math.abs(v) / maxAbs) * 90)));
    const token = v >= 0 ? "var(--accent)" : "var(--warn)";
    frag.append(
      el("span", {
        className: "mp-vec-cell",
        title: `dim[${i}] = ${v.toFixed(4)}`,
        style: `background: color-mix(in srgb, ${token} ${pct}%, var(--bg-raised))`,
      }),
    );
  }
  container.replaceChildren(frag);
}

/**
 * Draw a HiDPI 2D PCA scatter canvas using public/styles.css tokens only.
 */
export function drawPcaCanvas(canvas, points = [], labels = [], { queryPoint = null } = {}) {
  if (!canvas) return;
  const cssW = Math.max(280, Math.round(canvas.clientWidth || 520));
  const cssH = 260;
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  if (canvas.width !== cssW * dpr || canvas.height !== cssH * dpr) {
    canvas.width = cssW * dpr;
    canvas.height = cssH * dpr;
  }
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  const bg = resolveCssColor("--bg-raised", "rgb(255, 255, 255)");
  const border = resolveCssColor("--border", "rgb(226, 221, 211)");
  const muted = resolveCssColor("--muted", "rgb(87, 83, 78)");
  const color = resolveCssColor("--color", "rgb(25, 24, 22)");
  const accent = resolveCssColor("--accent", "rgb(63, 53, 232)");
  const good = resolveCssColor("--good", "rgb(21, 108, 50)");

  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, cssW, cssH);

  const pad = 26;
  const cw = cssW - pad * 2;
  const ch = cssH - pad * 2;

  ctx.strokeStyle = border;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(pad, cssH / 2);
  ctx.lineTo(cssW - pad, cssH / 2);
  ctx.moveTo(cssW / 2, pad);
  ctx.lineTo(cssW / 2, cssH - pad);
  ctx.stroke();

  const allPts = queryPoint ? [...points, queryPoint] : points;
  if (!allPts.length) {
    ctx.fillStyle = muted;
    ctx.font = "500 12px system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("Run embedding to project 768-d vectors into 2D PCA space.", cssW / 2, cssH / 2);
    return;
  }

  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  for (const p of allPts) {
    if (p.x < minX) minX = p.x;
    if (p.x > maxX) maxX = p.x;
    if (p.y < minY) minY = p.y;
    if (p.y > maxY) maxY = p.y;
  }
  const spanX = Math.max(0.05, maxX - minX);
  const spanY = Math.max(0.05, maxY - minY);
  const mapX = (x) => pad + ((x - minX) / spanX) * cw;
  const mapY = (y) => pad + ch - ((y - minY) / spanY) * ch;

  const labelItems = points.map((p, idx) => ({
    px: mapX(p.x),
    py: mapY(p.y),
    w: 36,
    h: 16,
    text: labels[idx] || `S${idx + 1}`,
    isQuery: false,
  }));
  if (queryPoint) {
    labelItems.push({
      px: mapX(queryPoint.x),
      py: mapY(queryPoint.y),
      w: 44,
      h: 16,
      text: "Query",
      isQuery: true,
    });
  }
  const boxes = computeLabelBoxes(labelItems, cssW, cssH, { pad: 8 });

  labelItems.forEach((pt, idx) => {
    ctx.fillStyle = pt.isQuery ? good : accent;
    ctx.beginPath();
    ctx.arc(pt.px, pt.py, pt.isQuery ? 6.5 : 5, 0, Math.PI * 2);
    ctx.fill();

    const box = boxes[idx];
    ctx.fillStyle = pt.isQuery ? good : color;
    ctx.font = pt.isQuery ? "700 11px ui-monospace, monospace" : "600 10px ui-monospace, monospace";
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.fillText(pt.text, box.x, box.y + box.h / 2);
  });
}

/**
 * Draw a HiDPI 2D PCA drift trajectory canvas across frozen anchor points.
 */
export function drawDriftCanvas(canvas, anchors = [], trajectory = []) {
  if (!canvas) return;
  const cssW = Math.max(280, Math.round(canvas.clientWidth || 560));
  const cssH = 270;
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  if (canvas.width !== cssW * dpr || canvas.height !== cssH * dpr) {
    canvas.width = cssW * dpr;
    canvas.height = cssH * dpr;
  }
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  const bg = resolveCssColor("--bg-raised", "rgb(255, 255, 255)");
  const border = resolveCssColor("--border", "rgb(226, 221, 211)");
  const muted = resolveCssColor("--muted", "rgb(87, 83, 78)");
  const color = resolveCssColor("--color", "rgb(25, 24, 22)");
  const accent = resolveCssColor("--accent", "rgb(63, 53, 232)");
  const good = resolveCssColor("--good", "rgb(21, 108, 50)");

  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, cssW, cssH);

  const all = [...anchors, ...trajectory];
  if (!all.length) {
    ctx.fillStyle = muted;
    ctx.font = "500 12px system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(
      "Initialise the model to project the 6-domain PCA anchor constellation.",
      cssW / 2,
      cssH / 2,
    );
    return;
  }

  const pad = 28;
  const cw = cssW - pad * 2;
  const ch = cssH - pad * 2;

  ctx.strokeStyle = border;
  ctx.lineWidth = 1;
  ctx.strokeRect(pad, pad, cw, ch);

  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  for (const p of all) {
    if (p.x < minX) minX = p.x;
    if (p.x > maxX) maxX = p.x;
    if (p.y < minY) minY = p.y;
    if (p.y > maxY) maxY = p.y;
  }
  const spanX = Math.max(0.05, maxX - minX);
  const spanY = Math.max(0.05, maxY - minY);
  const mapX = (x) => pad + ((x - minX) / spanX) * cw;
  const mapY = (y) => pad + ch - ((y - minY) / spanY) * ch;

  // Draw trajectory path
  if (trajectory.length >= 2) {
    ctx.strokeStyle = accent;
    ctx.lineWidth = 2;
    ctx.beginPath();
    trajectory.forEach((p, idx) => {
      const x = mapX(p.x);
      const y = mapY(p.y);
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
  }

  const labelItems = [
    ...anchors.map((a) => ({
      px: mapX(a.x),
      py: mapY(a.y),
      w: Math.min(82, (a.label?.length || 6) * 7 + 8),
      h: 16,
      text: a.label,
      kind: "anchor",
    })),
    ...trajectory.map((t, idx) => ({
      px: mapX(t.x),
      py: mapY(t.y),
      w: Math.min(76, (t.label?.length || 6) * 7 + 8),
      h: 16,
      text: t.label,
      kind: idx === trajectory.length - 1 ? "current" : "step",
    })),
  ];
  const boxes = computeLabelBoxes(labelItems, cssW, cssH, { pad: 8 });

  labelItems.forEach((pt, idx) => {
    ctx.fillStyle = pt.kind === "anchor" ? muted : pt.kind === "current" ? good : accent;
    ctx.beginPath();
    ctx.arc(pt.px, pt.py, pt.kind === "current" ? 6.5 : 4.5, 0, Math.PI * 2);
    ctx.fill();

    const box = boxes[idx];
    ctx.fillStyle = pt.kind === "anchor" ? muted : pt.kind === "current" ? good : color;
    ctx.font = pt.kind === "current"
      ? "700 10px ui-monospace, monospace"
      : "600 10px ui-monospace, monospace";
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.fillText(pt.text, box.x, box.y + box.h / 2);
  });
}

/**
 * Draw a HiDPI grouped bar chart comparing true cross-lingual pair cosine vs highest distractor cosine.
 */
export function drawBitextBarsCanvas(canvas, rows = []) {
  if (!canvas) return;
  const cssW = Math.max(280, Math.round(canvas.clientWidth || 620));
  const cssH = 220;
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  if (canvas.width !== cssW * dpr || canvas.height !== cssH * dpr) {
    canvas.width = cssW * dpr;
    canvas.height = cssH * dpr;
  }
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  const bg = resolveCssColor("--bg-raised", "rgb(255, 255, 255)");
  const border = resolveCssColor("--border", "rgb(226, 221, 211)");
  const muted = resolveCssColor("--muted", "rgb(87, 83, 78)");
  const color = resolveCssColor("--color", "rgb(25, 24, 22)");
  const good = resolveCssColor("--good", "rgb(21, 108, 50)");
  const warn = resolveCssColor("--warn", "rgb(138, 90, 0)");

  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, cssW, cssH);

  const padL = 42, padR = 14, padT = 28, padB = 34;
  const cw = cssW - padL - padR;
  const ch = cssH - padT - padB;

  ctx.strokeStyle = border;
  ctx.lineWidth = 1;
  ctx.font = "500 10px ui-monospace, monospace";
  ctx.fillStyle = muted;
  ctx.textAlign = "right";
  for (const val of [0, 0.25, 0.5, 0.75, 1.0]) {
    const y = padT + ch - val * ch;
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(padL + cw, y);
    ctx.stroke();
    ctx.fillText(val.toFixed(2), padL - 6, y + 3);
  }

  if (!rows.length) {
    ctx.textAlign = "center";
    ctx.fillStyle = muted;
    ctx.font = "500 12px system-ui, sans-serif";
    ctx.fillText(
      "Run cross-lingual bitext alignment to compare true pairs vs distractors.",
      padL + cw / 2,
      padT + ch / 2,
    );
    return;
  }

  const slotW = cw / rows.length;
  const barW = Math.max(6, Math.min(18, slotW * 0.34));
  rows.forEach((r, idx) => {
    const cx = padL + idx * slotW + slotW / 2;
    const hDiag = Math.max(2, Math.max(0, Math.min(1, r.diag)) * ch);
    const hOff = Math.max(2, Math.max(0, Math.min(1, r.bestOff)) * ch);
    ctx.fillStyle = good;
    ctx.fillRect(cx - barW - 2, padT + ch - hDiag, barW, hDiag);
    ctx.fillStyle = warn;
    ctx.fillRect(cx + 2, padT + ch - hOff, barW, hOff);
    ctx.fillStyle = color;
    ctx.textAlign = "center";
    ctx.font = "600 10px ui-monospace, monospace";
    ctx.fillText(r.lang || `P${idx + 1}`, cx, cssH - 12);
  });

  ctx.textAlign = "left";
  ctx.font = "600 10px ui-monospace, monospace";
  ctx.fillStyle = good;
  ctx.fillText("■ True bitext pair", padL, 14);
  ctx.fillStyle = warn;
  ctx.fillText("■ Best distractor", padL + 135, 14);
}
