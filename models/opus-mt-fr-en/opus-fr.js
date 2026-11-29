// Front-end lifecycle-safe Web Worker clients and DOM-only rendering helpers for OPUS-MT FR→EN.
//
// Exports:
//   - OpusFrEngine: FIFO worker client for models/opus-mt-fr-en/worker.js (107.47 MB q8 WASM)
//   - ZeroShotRoutingClient: FIFO worker client reusing ../zero-shot-text/worker.js (87.25 MB q8 WASM)
//   - DOM-only rendering & utility helpers (ZERO HTML string injection, ZERO raw hex colors):
//       el, renderTokenPills, renderWordFertility, renderWordDiff, yieldToMain, readTextFile,
//       attachFileDrop, copyToClipboard, triggerBlobDownload, revokePendingDownloads.
//
// Invariants:
//   - Strict outbound FIFO serialization (<= 1 in-flight op per worker) on both clients.
//   - Out-of-band cancelBatch(jobId) so a superseded batch stops between items instead of blocking the queue.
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
} from "./opus-fr-core.mjs";

const OPUS_FR_WORKER_URL = new URL("./worker.js", import.meta.url);
const ZERO_SHOT_WORKER_URL = new URL("../zero-shot-text/worker.js", import.meta.url);

function makeDisposedError(message) {
  const err = new Error(message || "Model released from memory");
  err.isDisposed = true;
  return err;
}

// ── 1. OPUS-MT FR→EN Worker Client ───────────────────────────────────────────

export class OpusFrEngine {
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
      ? this._workerFactory(OPUS_FR_WORKER_URL)
      : new Worker(OPUS_FR_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "OPUS-MT FR→EN worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("OPUS-MT FR→EN worker sent an unreadable message"));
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
      msg.type === "batchResult" ||
      msg.type === "tokensResult"
    ) {
      if (msg.id == null) return;
      const job = this._pending.get(msg.id);
      if (!job) return;
      this._pending.delete(msg.id);
      if (this._inFlight === msg.id) this._inFlight = null;
      job.resolve(msg);
      this._pumpQueue();
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "OPUS-MT FR→EN worker error");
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

  /** Coalesced load() for Xenova/opus-mt-fr-en (107.47 MB WASM q8). */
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

  /** Translate French text to English in strict FIFO order. */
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
      return Promise.reject(new Error("OPUS-MT FR→EN model is not initialised yet."));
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

  /** Run the same French text through a beam ladder (default num_beams 1 → 2 → 4) in one worker pass. */
  compareBeams(
    text,
    { widths = [1, 2, 4], maxNewTokens = DEFAULT_MAX_NEW_TOKENS, onStep = null } = {},
  ) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("OPUS-MT FR→EN model is not initialised yet."));
    }
    const id = ++this._id;
    const payload = {
      type: "compareBeams",
      id,
      text: String(text ?? ""),
      widths: Array.isArray(widths) ? widths : [1, 2, 4],
      maxNewTokens,
    };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, resolve, reject, onStep });
      this._pumpQueue();
    });
  }

  /**
   * Translate an array of French strings sequentially off the main thread with per-item progress.
   * The returned promise carries a numeric `jobId` usable with cancelBatch().
   */
  translateBatch(
    texts,
    {
      numBeams = DEFAULT_NUM_BEAMS,
      maxNewTokens = DEFAULT_MAX_NEW_TOKENS,
      onStep = null,
    } = {},
  ) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("OPUS-MT FR→EN model is not initialised yet."));
    }
    const id = ++this._id;
    const payload = {
      type: "translateBatch",
      id,
      texts: (Array.isArray(texts) ? texts : []).map((t) => String(t ?? "")),
      numBeams,
      maxNewTokens,
    };
    const promise = new Promise((resolve, reject) => {
      this._queue.push({ id, payload, resolve, reject, onStep });
      this._pumpQueue();
    });
    promise.jobId = id;
    return promise;
  }

  /** Inspect live SentencePiece pieces for a list of individual French words (elisions, accents, compounds). */
  tokenizeWords(words) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("OPUS-MT FR→EN model is not initialised yet."));
    }
    const id = ++this._id;
    const payload = {
      type: "tokenizeWords",
      id,
      words: (Array.isArray(words) ? words : []).map((w) => String(w ?? "")),
    };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, resolve, reject, onStep: null });
      this._pumpQueue();
    });
  }

  /**
   * Cancel a batch job: a still-queued job is dropped (rejected with err.isCancelled = true); an
   * in-flight job gets an out-of-band "cancel" so the worker stops between items and resolves early
   * with { cancelled: true } — freeing the FIFO for the next request.
   */
  cancelBatch(jobId) {
    if (jobId == null) return;
    const qIdx = this._queue.findIndex((q) => q.id === jobId);
    if (qIdx !== -1) {
      const [job] = this._queue.splice(qIdx, 1);
      const err = new Error("Batch cancelled before it started");
      err.isCancelled = true;
      job.reject(err);
      return;
    }
    if (this._inFlight === jobId && this.worker) {
      try {
        this.worker.postMessage({ type: "cancel", id: jobId });
      } catch {
        // Worker already gone; teardown path rejects pending work.
      }
    }
  }

  /** Terminate the worker and immediately reject every queued/in-flight/load promise with isDisposed=true. */
  dispose(reason = "OPUS-MT FR→EN released from memory") {
    this._teardownWorker(makeDisposedError(reason), { sendDispose: true });
  }
}

// ── 2. Reused Zero-Shot NLI Routing Client (Multi-Model Stage 2) ─────────────

/**
 * Lifecycle-safe FIFO Stage 2 client reusing ../zero-shot-text/worker.js
 * (Xenova/nli-deberta-v3-xsmall, 87.25 MB q8 WASM, MIT) with zero weight duplication.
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
    container.append(
      el("span", { className: "muted", textContent: "No SentencePiece tokens yet." }),
    );
    return;
  }

  const frag = document.createDocumentFragment();
  for (const piece of pieces) {
    const badgeText = piece.kind === "start" ? "▁" : piece.kind === "subword" ? "+" : "★";
    const pill = el(
      "span",
      {
        className: `of-tok ${piece.kind}`,
        title: `Piece #${piece.index + 1}: ${piece.raw} (${piece.kind})`,
      },
      el("span", { className: "of-tok-mark", "aria-hidden": "true", textContent: badgeText }),
      document.createTextNode(piece.display),
    );
    frag.append(pill);
  }
  container.append(frag);
}

/**
 * Render per-word SentencePiece fertility pills: each surface word shows its pieces and a ×n count,
 * so elided clitics (l'·avocat) and accented/compound words that fragment stand out.
 */
export function renderWordFertility(
  container,
  groups,
  { emptyText = "No words to inspect yet." } = {},
) {
  container.replaceChildren();
  const list = Array.isArray(groups) ? groups : [];
  if (!list.length) {
    container.append(el("span", { className: "muted", textContent: emptyText }));
    return;
  }
  const frag = document.createDocumentFragment();
  for (const g of list) {
    const level = g.count >= 4 ? "high" : g.count >= 2 ? "mid" : "one";
    frag.append(
      el(
        "span",
        {
          className: `of-word ${level}`,
          title: `${g.text}: ${g.count} SentencePiece piece${g.count === 1 ? "" : "s"} (${
            g.pieces.join(" · ")
          })`,
        },
        el("span", { className: "of-word-text", textContent: g.text }),
        el("span", { className: "of-word-pieces", textContent: g.pieces.join("·") }),
        el("span", { className: "of-word-count", textContent: `×${g.count}` }),
      ),
    );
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
    identicalText =
      "Identical English output — greedy decoding already matched the beam-search optimum on this input.",
    removedTitle = "Greedy only (num_beams=1)",
    addedTitle = "Beam search choice",
  } = {},
) {
  container.replaceChildren();
  if (!diff || !diff.ops?.length) {
    container.append(
      el("span", {
        className: "muted",
        textContent: "Run comparison above to inspect word differences.",
      }),
    );
    return;
  }

  if (diff.identical) {
    container.append(
      el("span", {
        className: "of-diff-same-banner",
        textContent: identicalText,
      }),
    );
    return;
  }

  const frag = document.createDocumentFragment();
  diff.ops.forEach((op, idx) => {
    if (idx > 0) frag.append(document.createTextNode(" "));
    if (op.kind === "same") {
      frag.append(document.createTextNode(op.word));
    } else if (op.kind === "removed") {
      frag.append(
        el("del", { className: "of-diff-del", title: removedTitle }, op.word),
      );
    } else {
      frag.append(
        el("ins", { className: "of-diff-ins", title: addedTitle }, op.word),
      );
    }
  });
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

/**
 * Make a container accept dropped files (dragenter/over/leave/drop) with a visible .is-dragover
 * state. The real <input type="file"> inside stays the keyboard/screen-reader path.
 */
export function attachFileDrop(zone, onFile) {
  if (!zone) return () => {};
  let depth = 0;
  const hasFiles = (e) => Array.from(e.dataTransfer?.types || []).includes("Files");
  const onEnter = (e) => {
    if (!hasFiles(e)) return;
    e.preventDefault();
    depth += 1;
    zone.classList.add("is-dragover");
  };
  const onOver = (e) => {
    if (!hasFiles(e)) return;
    e.preventDefault();
    if (e.dataTransfer) e.dataTransfer.dropEffect = "copy";
  };
  const onLeave = () => {
    depth = Math.max(0, depth - 1);
    if (depth === 0) zone.classList.remove("is-dragover");
  };
  const onDrop = (e) => {
    if (!hasFiles(e)) return;
    e.preventDefault();
    depth = 0;
    zone.classList.remove("is-dragover");
    const file = e.dataTransfer?.files?.[0];
    if (file) onFile(file);
  };
  zone.addEventListener("dragenter", onEnter);
  zone.addEventListener("dragover", onOver);
  zone.addEventListener("dragleave", onLeave);
  zone.addEventListener("drop", onDrop);
  return () => {
    zone.removeEventListener("dragenter", onEnter);
    zone.removeEventListener("dragover", onOver);
    zone.removeEventListener("dragleave", onLeave);
    zone.removeEventListener("drop", onDrop);
  };
}

export async function copyToClipboard(text) {
  if (navigator.clipboard?.writeText) {
    await navigator.clipboard.writeText(String(text ?? ""));
    return true;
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
