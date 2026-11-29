// Front-end lifecycle-safe Web Worker clients and DOM-only rendering helpers for Google T5-Small.
//
// Exports:
//   - T5SmallEngine: FIFO worker client for models/t5-small/worker.js (78.07 MB q8 WASM)
//   - MultilingualEmbedClient: FIFO worker client reusing ../../models/opus-mt-en-romance/embed-worker.js (118.31 MB q8 WASM)
//   - DOM-only rendering & utility helpers (ZERO HTML string injection, ZERO raw hex colors):
//       el, renderTokenPills, renderWordDiff, yieldToMain, readTextFile,
//       copyToClipboard, triggerBlobDownload, revokePendingDownloads.

import {
  ALL_TRANSLATION_CODES,
  D_FF,
  D_MODEL,
  DECODER_LAYERS,
  DEFAULT_MAX_NEW_TOKENS,
  DEFAULT_NUM_BEAMS,
  ENCODER_LAYERS,
  NUM_HEADS,
  STAGE2_DIM,
  STAGE2_DTYPE,
  STAGE2_SIZE_MB,
  VOCAB_SIZE,
  WASM_DTYPE,
  WASM_SIZE_MB,
} from "./t5-core.mjs";

const T5_WORKER_URL = new URL("./worker.js", import.meta.url);
const EMBED_WORKER_URL = new URL(
  "../../models/opus-mt-en-romance/embed-worker.js",
  import.meta.url,
);

function makeDisposedError(message) {
  const err = new Error(message || "Model released from memory");
  err.isDisposed = true;
  return err;
}

// ── 1. Google T5-Small Worker Client ──────────────────────────────────────────

export class T5SmallEngine {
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
    this.dFf = D_FF;
    this.numHeads = NUM_HEADS;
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
      ? this._workerFactory(T5_WORKER_URL)
      : new Worker(T5_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "T5-Small worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("T5-Small worker sent an unreadable message"));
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
      job?.onStep?.(msg.done, msg.total, msg.stepLabel);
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
      this.dFf = msg.dFf ?? D_FF;
      this.numHeads = msg.numHeads ?? NUM_HEADS;

      const info = {
        device: this.device,
        dtype: this.dtype,
        sizeMB: this.sizeMB,
        vocabSize: this.vocabSize,
        encoderLayers: this.encoderLayers,
        decoderLayers: this.decoderLayers,
        dModel: this.dModel,
        dFf: this.dFf,
        numHeads: this.numHeads,
      };
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      for (const w of waiters) w.resolve(info);
      this._pumpQueue();
    } else if (
      msg.type === "taskResult" || msg.type === "ablationResult" || msg.type === "twoStepResult"
    ) {
      if (msg.id == null) return;
      const job = this._pending.get(msg.id);
      if (!job) return;
      this._pending.delete(msg.id);
      if (this._inFlight === msg.id) this._inFlight = null;
      job.resolve(msg);
      this._pumpQueue();
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "T5-Small worker error");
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

  /** Coalesced load() for Xenova/t5-small (78.07 MB WASM q8). */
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
        dFf: this.dFf,
        numHeads: this.numHeads,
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

  /** Run a single text2text-generation prompt in strict FIFO order. */
  runTask(
    prompt,
    {
      prefixText = "",
      numBeams = DEFAULT_NUM_BEAMS,
      maxNewTokens = DEFAULT_MAX_NEW_TOKENS,
    } = {},
  ) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Google T5-Small model is not initialised yet."));
    }
    const id = ++this._id;
    const payload = {
      type: "runTask",
      id,
      prompt: String(prompt ?? ""),
      prefixText: String(prefixText ?? ""),
      numBeams,
      maxNewTokens,
    };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, resolve, reject });
      this._pumpQueue();
    });
  }

  /** Run prefix-grammar ablation + beam search sweep in strict FIFO order. */
  ablatePrefix(
    text,
    {
      targetCode = "fr",
      numBeams = 1,
      maxNewTokens = DEFAULT_MAX_NEW_TOKENS,
      includeBeamSweep = true,
      onStep = null,
    } = {},
  ) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Google T5-Small model is not initialised yet."));
    }
    const id = ++this._id;
    const payload = {
      type: "ablatePrefix",
      id,
      text: String(text ?? ""),
      targetCode,
      numBeams,
      maxNewTokens,
      includeBeamSweep: Boolean(includeBeamSweep),
    };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, resolve, reject, onStep });
      this._pumpQueue();
    });
  }

  /** Run live two-step T5 pass: summarize: -> translate English to French/German/Romanian: */
  summarizeAndTranslate(
    text,
    {
      targetCodes = ALL_TRANSLATION_CODES,
      summaryMaxTokens = 96,
      translateMaxTokens = 160,
      numBeams = 1,
      onStep = null,
    } = {},
  ) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Google T5-Small model is not initialised yet."));
    }
    const id = ++this._id;
    const payload = {
      type: "summarizeAndTranslate",
      id,
      text: String(text ?? ""),
      targetCodes: Array.isArray(targetCodes) ? targetCodes : [targetCodes],
      summaryMaxTokens,
      translateMaxTokens,
      numBeams,
    };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, resolve, reject, onStep });
      this._pumpQueue();
    });
  }

  dispose(reason = "Google T5-Small released from memory") {
    this._teardownWorker(makeDisposedError(reason), { sendDispose: true });
  }
}

// ── 2. Reused Cross-Lingual MiniLM Semantic Fidelity Worker Client (Stage 2) ──

/**
 * Lifecycle-safe FIFO Stage 2 client reusing ../../models/opus-mt-en-romance/embed-worker.js
 * (Xenova/paraphrase-multilingual-MiniLM-L12-v2, 118.31 MB q8 WASM, Apache-2.0).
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
 * Render T5 SentencePiece subword pieces as accessible DOM pills (prefix vs word-start vs subword vs special).
 */
export function renderTokenPills(container, formattedTokens, { showSpecial = false } = {}) {
  container.replaceChildren();
  const pieces = (formattedTokens?.pieces || []).filter((p) => showSpecial || p.kind !== "special");
  if (!pieces.length) {
    container.append(
      el("span", { className: "muted", textContent: "No SentencePiece tokens yet." }),
    );
    return;
  }

  const frag = document.createDocumentFragment();
  for (const piece of pieces) {
    const badgeText = piece.kind === "prefix"
      ? "PFX"
      : piece.kind === "start"
      ? "▁"
      : piece.kind === "subword"
      ? "+"
      : "★";
    const idLabel = piece.id != null ? ` · id ${piece.id}` : "";
    const pill = el(
      "span",
      {
        className: `t5-tok ${piece.kind}`,
        title: `Piece #${piece.index + 1}: ${piece.raw} (${piece.kind}${idLabel})`,
      },
      el("span", { className: "t5-tok-mark", "aria-hidden": "true", textContent: badgeText }),
      document.createTextNode(piece.display),
    );
    frag.append(pill);
  }
  container.append(frag);
}

/**
 * Render a word-level LCS diff cleanly using DOM nodes (zero innerHTML).
 */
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
      frag.append(el("span", { className: "t5-diff-same", textContent: tok.text }));
    } else if (tok.kind === "added") {
      frag.append(el("ins", { className: "t5-diff-add", textContent: tok.text }));
    } else {
      frag.append(el("del", { className: "t5-diff-del", textContent: tok.text }));
    }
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
