// Front-end lifecycle-safe Web Worker clients and DOM-only rendering helpers for OPUS-MT ES→EN.
//
// Exports:
//   - OpusEsEngine: FIFO worker client for models/opus-mt-es-en/worker.js (113.11 MB q8 WASM)
//   - ZeroShotRoutingClient: FIFO worker client reusing ../zero-shot-text/worker.js (70 MB q8 WASM)
//   - DOM-only rendering & utility helpers (ZERO HTML string injection, ZERO raw hex colors):
//       el, renderTokenPills, renderWordDiff, yieldToMain, readTextFile,
//       copyToClipboard, triggerBlobDownload, revokePendingDownloads.
//
// Invariants:
//   - Strict outbound FIFO serialization (<= 1 in-flight op per worker) on both clients.
//   - Worker-identity guards so late messages from terminated workers never corrupt state.
//   - Fatal "error" / "messageerror" and load-phase error teardown so Retry spawns a clean worker.
//   - Immediate-reject dispose() tagged with err.isDisposed = true so Release never flashes .status.err.
//   - Tracked Blob URL cleanup on pagehide.

import {
  ATTENTION_HEADS,
  D_MODEL,
  DECODER_LAYERS,
  DEFAULT_MAX_NEW_TOKENS,
  DEFAULT_NUM_BEAMS,
  ENCODER_LAYERS,
  STAGE2_DTYPE,
  STAGE2_SIZE_MB,
  VOCAB_SIZE,
  WASM_DTYPE,
  WASM_SIZE_MB,
} from "./opus-es-core.mjs";

const OPUS_ES_WORKER_URL = new URL("./worker.js", import.meta.url);
const ZERO_SHOT_WORKER_URL = new URL("../zero-shot-text/worker.js", import.meta.url);

function makeDisposedError(message) {
  const err = new Error(message || "Model released from memory");
  err.isDisposed = true;
  return err;
}

// ── 1. OPUS-MT ES→EN Worker Client ───────────────────────────────────────────

export class OpusEsEngine {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = "wasm";
    this.dtype = WASM_DTYPE;
    this.sizeMB = WASM_SIZE_MB;
    this.vocabSize = VOCAB_SIZE;
    this.encoderLayers = ENCODER_LAYERS;
    this.decoderLayers = DECODER_LAYERS;
    this.dModel = D_MODEL;
    this.attentionHeads = ATTENTION_HEADS;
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
      ? this._workerFactory(OPUS_ES_WORKER_URL)
      : new Worker(OPUS_ES_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "OPUS-MT ES→EN worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("OPUS-MT ES→EN worker sent an unreadable message"));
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
    } else if (msg.type === "step") {
      if (msg.id == null) return;
      const job = this._pending.get(msg.id);
      job?.onStep?.(msg.done, msg.total);
    } else if (msg.type === "ready") {
      this.ready = true;
      this._loading = false;
      this.device = msg.device || "wasm";
      this.dtype = msg.dtype || WASM_DTYPE;
      this.sizeMB = msg.sizeMB ?? WASM_SIZE_MB;
      this.vocabSize = msg.vocabSize ?? VOCAB_SIZE;
      this.encoderLayers = msg.encoderLayers ?? ENCODER_LAYERS;
      this.decoderLayers = msg.decoderLayers ?? DECODER_LAYERS;
      this.dModel = msg.dModel ?? D_MODEL;
      this.attentionHeads = msg.attentionHeads ?? ATTENTION_HEADS;

      const info = {
        device: this.device,
        dtype: this.dtype,
        sizeMB: this.sizeMB,
        vocabSize: this.vocabSize,
        encoderLayers: this.encoderLayers,
        decoderLayers: this.decoderLayers,
        dModel: this.dModel,
        attentionHeads: this.attentionHeads,
      };
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      for (const w of waiters) w.resolve(info);
      this._pumpQueue();
    } else if (
      msg.type === "result" ||
      msg.type === "compareResult" ||
      msg.type === "batchResult"
    ) {
      if (msg.id == null) return;
      const job = this._pending.get(msg.id);
      if (!job) return;
      this._pending.delete(msg.id);
      if (this._inFlight === msg.id) this._inFlight = null;
      job.resolve(msg);
      this._pumpQueue();
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "OPUS-MT ES→EN worker error");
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

  /** Coalesced load() for Xenova/opus-mt-es-en (113.11 MB WASM q8). */
  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) {
      return Promise.resolve({
        device: this.device,
        dtype: this.dtype,
        sizeMB: this.sizeMB,
        vocabSize: this.vocabSize,
        encoderLayers: this.encoderLayers,
        decoderLayers: this.decoderLayers,
        dModel: this.dModel,
        attentionHeads: this.attentionHeads,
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

  /** Translate Spanish text to English in strict FIFO order. */
  translate(
    text,
    {
      numBeams = DEFAULT_NUM_BEAMS,
      maxNewTokens = DEFAULT_MAX_NEW_TOKENS,
      sentenceAlign = false,
      onStep = null,
    } = {},
  ) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("OPUS-MT ES→EN model is not initialised yet."));
    }
    const id = ++this._id;
    const payload = {
      type: "translate",
      id,
      text: String(text ?? ""),
      numBeams,
      maxNewTokens,
      sentenceAlign: Boolean(sentenceAlign),
    };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, resolve, reject, onStep });
      this._pumpQueue();
    });
  }

  /** Compare Greedy (num_beams=1) vs Beam Search (num_beams=beamWidth) in one worker pass. */
  compareBeams(
    text,
    { beamWidth = 3, maxNewTokens = DEFAULT_MAX_NEW_TOKENS } = {},
  ) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("OPUS-MT ES→EN model is not initialised yet."));
    }
    const id = ++this._id;
    const payload = {
      type: "compareBeams",
      id,
      text: String(text ?? ""),
      beamWidth,
      maxNewTokens,
    };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, resolve, reject, onStep: null });
      this._pumpQueue();
    });
  }

  /** Translate an array of Spanish strings sequentially off the main thread with per-item progress. */
  translateBatch(
    texts,
    {
      numBeams = DEFAULT_NUM_BEAMS,
      maxNewTokens = DEFAULT_MAX_NEW_TOKENS,
      onStep = null,
    } = {},
  ) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("OPUS-MT ES→EN model is not initialised yet."));
    }
    const id = ++this._id;
    const payload = {
      type: "translateBatch",
      id,
      texts: (Array.isArray(texts) ? texts : []).map((t) => String(t ?? "")),
      numBeams,
      maxNewTokens,
    };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, resolve, reject, onStep });
      this._pumpQueue();
    });
  }

  /** Terminate the worker and immediately reject every queued/in-flight/load promise with isDisposed=true. */
  dispose(reason = "OPUS-MT ES→EN released from memory") {
    this._teardownWorker(makeDisposedError(reason), { sendDispose: true });
  }
}

// ── 2. Reused Zero-Shot NLI Routing Client (Multi-Model Stage 2) ─────────────

/**
 * Lifecycle-safe FIFO Stage 2 client reusing ../zero-shot-text/worker.js
 * (Xenova/nli-deberta-v3-xsmall, 70 MB q8 WASM, MIT) with zero weight duplication.
 */
export class ZeroShotRoutingClient {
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

  classify(text, labels, multiLabel = true) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Zero-Shot NLI classifier is not initialised yet."));
    }
    const id = ++this._id;
    const payload = {
      type: "run",
      id,
      text: String(text ?? ""),
      labels: Array.isArray(labels) ? labels : [],
      multiLabel: Boolean(multiLabel),
    };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, resolve, reject });
      this._pumpQueue();
    });
  }

  dispose(reason = "Zero-Shot NLI classifier released from memory") {
    this._teardownWorker(makeDisposedError(reason));
  }
}

// ── 3. DOM-Only Rendering & Utility Helpers (ZERO HTML string injection) ─────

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

/**
 * Render SentencePiece subword pieces as accessible DOM pills (word-start vs subword vs special).
 */
export function renderTokenPills(container, formattedTokens, { showSpecial = false } = {}) {
  container.replaceChildren();
  const pieces = (formattedTokens?.pieces || []).filter((p) => showSpecial || p.kind !== "special");
  if (!pieces.length) {
    container.append(el("span", { className: "muted", textContent: "No SentencePiece tokens yet." }));
    return;
  }

  const frag = document.createDocumentFragment();
  for (const piece of pieces) {
    const badgeText =
      piece.kind === "start" ? "▁" : piece.kind === "subword" ? "+" : "★";
    const pill = el(
      "span",
      {
        className: `os-tok ${piece.kind}`,
        title: `Piece #${piece.index + 1}: ${piece.raw} (${piece.kind})`,
      },
      el("span", { className: "os-tok-mark", "aria-hidden": "true", textContent: badgeText }),
      document.createTextNode(piece.display),
    );
    frag.append(pill);
  }
  container.append(frag);
}

/**
 * Render a word-level diff between Greedy (num_beams=1) and Beam Search (num_beams=k) using
 * semantic <del>/<ins> elements and zero HTML string injection.
 */
export function renderWordDiff(
  container,
  diff,
  {
    removedTitle = "Greedy only (num_beams=1)",
    addedTitle = "Beam search choice",
    identicalText = "Identical English output — greedy decoding already matched the beam-search optimum on this input.",
  } = {},
) {
  container.replaceChildren();
  if (!diff || !diff.ops?.length) {
    container.append(el("span", { className: "muted", textContent: "Run comparison above to inspect word differences." }));
    return;
  }

  if (diff.identical) {
    container.append(el("span", { className: "os-diff-same-banner", textContent: identicalText }));
    return;
  }

  const frag = document.createDocumentFragment();
  diff.ops.forEach((op, idx) => {
    if (idx > 0) frag.append(document.createTextNode(" "));
    if (op.kind === "same") {
      frag.append(document.createTextNode(op.word));
    } else if (op.kind === "removed") {
      frag.append(el("del", { className: "os-diff-del", title: removedTitle }, op.word));
    } else {
      frag.append(el("ins", { className: "os-diff-ins", title: addedTitle }, op.word));
    }
  });
  container.append(frag);
}

/**
 * Render per-word subword fertility pills from groupPiecesByWord() output: each Spanish word shows
 * its live SentencePiece split and piece count; words with >= 3 pieces are flagged as high-fertility.
 */
export function renderFertilityPills(container, groups) {
  container.replaceChildren();
  const list = Array.isArray(groups) ? groups : [];
  if (!list.length) {
    container.append(el("span", { className: "muted", textContent: "No words tokenized yet." }));
    return;
  }
  const frag = document.createDocumentFragment();
  for (const g of list) {
    const level = g.count >= 3 ? "high" : g.count === 2 ? "mid" : "low";
    frag.append(
      el(
        "span",
        {
          className: `os-fert ${level}`,
          title: `${g.word}: ${g.count} SentencePiece piece${g.count === 1 ? "" : "s"} (${g.pieces.join(" + ")})`,
        },
        el("span", { className: "os-fert-word", lang: "es", textContent: g.word }),
        el("span", { className: "os-fert-split", "aria-hidden": "true", textContent: g.pieces.join("·") }),
        el("span", { className: "os-fert-count", textContent: `×${g.count}` }),
      ),
    );
  }
  container.append(frag);
}

/** Break up main-thread rendering loops per modern-web-guidance (scheduler.yield + setTimeout fallback). */
export async function yieldToMain() {
  if (typeof globalThis.scheduler?.yield === "function") {
    await globalThis.scheduler.yield();
  } else {
    await new Promise((resolve) => setTimeout(resolve, 0));
  }
}

export function readTextFile(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.addEventListener("load", () => resolve(String(reader.result ?? "")));
    reader.addEventListener("error", () => reject(new Error("Could not read the selected file.")));
    reader.readAsText(file, "utf-8");
  });
}

export async function copyToClipboard(text) {
  if (!navigator.clipboard?.writeText) return false;
  try {
    await navigator.clipboard.writeText(String(text ?? ""));
    return true;
  } catch {
    return false;
  }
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
