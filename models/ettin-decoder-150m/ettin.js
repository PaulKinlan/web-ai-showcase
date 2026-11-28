// Front-end lifecycle-safe Web Worker clients and XSS-safe DOM helpers for
// JHU CLSP Ettin-Decoder-150M (worker.js) and Ettin-Encoder-32M (encoder-worker.js).
// Enforces FIFO outbound queues (<= 1 in-flight op per worker), worker-identity guards,
// fatal error/messageerror/load-error teardown for clean Retry recovery, coalesced load(),
// immediate-reject dispose(), and tracked Blob URL cleanup on pagehide.

import {
  computeTokenStats,
  DECODER_LAYER_TYPES,
  ENCODER_WASM_DTYPE,
  ENCODER_WASM_SIZE_MB,
  formatTokenDisplay,
  WASM_DTYPE,
  WASM_SIZE_MB,
} from "./ettin-core.mjs";

const DECODER_WORKER_URL = new URL("./worker.js", import.meta.url);
const ENCODER_WORKER_URL = new URL("./encoder-worker.js", import.meta.url);

export class EttinDecoderEngine {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = "wasm";
    this.dtype = WASM_DTYPE;
    this.dtypeLabel = "q4 (WASM)";
    this.sizeMB = WASM_SIZE_MB;
    this.reason = null;
    this.gpu = null;
    this.requestedBackend = null;
    this._loadingBackend = null;
    this.onProgress = null;
    this._loadWaiters = [];
    this._probeWaiters = [];
    this._pending = new Map();
    this._queue = [];
    this._inFlight = null;
    this._id = 0;
  }

  _ensureWorker() {
    if (this.worker) return this.worker;
    const worker = this._workerFactory
      ? this._workerFactory(DECODER_WORKER_URL)
      : new Worker(DECODER_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "Ettin-Decoder-150M worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("Ettin-Decoder-150M worker sent an unreadable message"));
    });

    this.worker = worker;
    return worker;
  }

  _teardownWorker(err, { sendDispose = false } = {}) {
    this.ready = false;
    this.requestedBackend = null;
    this._loadingBackend = null;
    const w = this.worker;
    this.worker = null;
    if (w) {
      if (sendDispose) {
        try {
          w.postMessage({ type: "dispose" });
        } catch { /* ignore */ }
      }
      try {
        w.terminate();
      } catch { /* ignore */ }
    }
    this._rejectAll(err);
  }

  _rejectAll(err) {
    const loadWaiters = this._loadWaiters;
    this._loadWaiters = [];
    for (const w of loadWaiters) w.reject(err);

    const probeWaiters = this._probeWaiters;
    this._probeWaiters = [];
    for (const w of probeWaiters) w.reject(err);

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
    if (!msg) return;
    switch (msg.type) {
      case "progress":
        this.onProgress?.(msg.p);
        break;
      case "probe-result": {
        this.gpu = msg.gpu || null;
        const waiters = this._probeWaiters;
        this._probeWaiters = [];
        for (const w of waiters) w.resolve(msg);
        break;
      }
      case "ready": {
        this.ready = true;
        this.device = msg.device || "wasm";
        this.dtype = msg.dtype || this.dtype;
        this.dtypeLabel = msg.dtypeLabel || this.dtypeLabel;
        this.sizeMB = msg.sizeMB ?? this.sizeMB;
        this.reason = msg.reason || null;
        this.gpu = msg.gpu || this.gpu;
        this.requestedBackend = this._loadingBackend || this.requestedBackend || "auto";
        this._loadingBackend = null;
        const info = {
          device: this.device,
          dtype: this.dtype,
          dtypeLabel: this.dtypeLabel,
          sizeMB: this.sizeMB,
          reason: this.reason,
          gpu: this.gpu,
        };
        const waiters = this._loadWaiters;
        this._loadWaiters = [];
        for (const w of waiters) w.resolve(info);
        this._pumpQueue();
        break;
      }
      case "token": {
        const active = msg.id != null ? this._pending.get(msg.id) : null;
        active?.onToken?.({
          chunk: msg.chunk,
          tokens: msg.tokens,
          t: msg.t,
          ttftMs: msg.ttftMs,
        });
        break;
      }
      case "done": {
        if (msg.id == null) return;
        const job = this._pending.get(msg.id);
        if (!job) return;
        this._pending.delete(msg.id);
        if (this._inFlight === msg.id) this._inFlight = null;
        const stats = computeTokenStats({
          tokenCount: msg.tokens,
          ttftMs: msg.ttftMs,
          totalMs: msg.ms,
          tokenTimestamps: msg.tokenTimestamps,
        });
        job.resolve({
          text: msg.text,
          ms: msg.ms,
          ttftMs: stats.ttftMs,
          tokens: stats.tokens,
          tokensPerSec: stats.tokensPerSec,
          decodeTokensPerSec: stats.decodeTokensPerSec,
          interTokenLatencies: stats.interTokenLatencies,
          medianItlMs: stats.medianItlMs,
          tokenTimestamps: msg.tokenTimestamps || [],
          promptTokens: msg.promptTokens,
          cancelled: Boolean(msg.cancelled),
          device: msg.device || this.device,
          dtype: msg.dtype || this.dtype,
          dtypeLabel: msg.dtypeLabel || this.dtypeLabel,
        });
        this._pumpQueue();
        break;
      }
      case "topk-result": {
        if (msg.id == null) return;
        const job = this._pending.get(msg.id);
        if (!job) return;
        this._pending.delete(msg.id);
        if (this._inFlight === msg.id) this._inFlight = null;
        job.resolve({
          prompt: msg.prompt,
          promptTokens: msg.promptTokens,
          promptTokenPieces: msg.promptTokenPieces || [],
          tokens: msg.tokens || [],
          entropyBits: msg.entropyBits ?? 0,
          totalVocab: msg.totalVocab ?? 0,
          candidateScores: msg.candidateScores || [],
          probs: msg.probs || null,
          ms: msg.ms ?? 0,
          device: msg.device || this.device,
          dtype: msg.dtype || this.dtype,
          dtypeLabel: msg.dtypeLabel || this.dtypeLabel,
        });
        this._pumpQueue();
        break;
      }
      case "error": {
        const err = new Error(msg.message || "Ettin-Decoder-150M worker error");
        if (msg.id != null) {
          const job = this._pending.get(msg.id);
          if (!job) return;
          this._pending.delete(msg.id);
          if (this._inFlight === msg.id) this._inFlight = null;
          job.reject(err);
          this._pumpQueue();
        } else if (!this.ready || this._loadWaiters.length > 0) {
          // Load-phase worker failure: tear down worker so Retry spawns a clean fresh worker.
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
        break;
      }
    }
  }

  probe() {
    const worker = this._ensureWorker();
    return new Promise((resolve, reject) => {
      this._probeWaiters.push({ resolve, reject });
      worker.postMessage({ type: "probe" });
    });
  }

  /** Coalesced load() supporting backend switching ("auto" | "webgpu" | "wasm"). */
  load(onProgress, { backend = "auto" } = {}) {
    if (onProgress) this.onProgress = onProgress;
    const reqBackend = String(backend || "auto").toLowerCase();
    if (
      this.ready &&
      this.worker &&
      (this.requestedBackend === reqBackend || (reqBackend === "wasm" && this.device === "wasm"))
    ) {
      return Promise.resolve({
        device: this.device,
        dtype: this.dtype,
        dtypeLabel: this.dtypeLabel,
        sizeMB: this.sizeMB,
        reason: this.reason,
        gpu: this.gpu,
      });
    }
    const worker = this._ensureWorker();
    const shouldPost = this._loadWaiters.length === 0 || this._loadingBackend !== reqBackend;
    // Mark not-ready before posting a backend-switching load so no inference job slips in early.
    this.ready = false;
    this._loadingBackend = reqBackend;
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (shouldPost) {
        worker.postMessage({ type: "load", backend: reqBackend });
      }
    });
  }

  /** Stream causal completion tokens (strictly FIFO-serialized). */
  generate({
    prompt = "",
    maxNewTokens = 64,
    doSample = false,
    temperature = 0.7,
    topP = 0.9,
    topK = 50,
    repetitionPenalty = 1.08,
    onToken = null,
  } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Ettin-Decoder-150M is not initialised yet."));
    }
    const id = ++this._id;
    const payload = {
      type: "generate",
      id,
      prompt: String(prompt ?? ""),
      maxNewTokens,
      doSample,
      temperature,
      topP,
      topK,
      repetitionPenalty,
    };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, onToken, resolve, reject });
      this._pumpQueue();
    });
  }

  /** Single forward pass returning top-k next tokens, exact Shannon entropy, and optional full probs. */
  nextTokenTopK({
    prompt = "",
    k = 12,
    temperature = 1.0,
    includeProbs = false,
    candidates = null,
  } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Ettin-Decoder-150M is not initialised yet."));
    }
    const id = ++this._id;
    const payload = {
      type: "nextTokenTopK",
      id,
      prompt: String(prompt ?? ""),
      k,
      temperature,
      includeProbs,
      candidates,
    };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, resolve, reject });
      this._pumpQueue();
    });
  }

  /** Interrupt the currently streaming generation cleanly. */
  cancel() {
    if (this.worker && this._inFlight != null) {
      try {
        this.worker.postMessage({ type: "cancel" });
      } catch { /* ignore */ }
    }
  }

  /** Terminate the worker and immediately reject every queued/in-flight/load promise. */
  dispose(reason = "Ettin-Decoder-150M disposed") {
    this._teardownWorker(new Error(reason), { sendDispose: true });
  }
}

export class EttinEncoderEngine {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = "wasm";
    this.dtype = ENCODER_WASM_DTYPE;
    this.dtypeLabel = "q8 (WASM)";
    this.sizeMB = ENCODER_WASM_SIZE_MB;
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
      ? this._workerFactory(ENCODER_WORKER_URL)
      : new Worker(ENCODER_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "Ettin-Encoder-32M worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("Ettin-Encoder-32M worker sent an unreadable message"));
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
        } catch { /* ignore */ }
      }
      try {
        w.terminate();
      } catch { /* ignore */ }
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
    if (!msg) return;
    if (msg.type === "progress") {
      this.onProgress?.(msg.p);
    } else if (msg.type === "ready") {
      this.ready = true;
      this._loading = false;
      this.device = msg.device || "wasm";
      this.dtype = msg.dtype || ENCODER_WASM_DTYPE;
      this.dtypeLabel = msg.dtypeLabel || "q8 (WASM)";
      this.sizeMB = msg.sizeMB ?? ENCODER_WASM_SIZE_MB;
      const info = {
        device: this.device,
        dtype: this.dtype,
        dtypeLabel: this.dtypeLabel,
        sizeMB: this.sizeMB,
      };
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      for (const w of waiters) w.resolve(info);
      this._pumpQueue();
    } else if (msg.type === "mask-result") {
      if (msg.id == null) return;
      const job = this._pending.get(msg.id);
      if (!job) return;
      this._pending.delete(msg.id);
      if (this._inFlight === msg.id) this._inFlight = null;
      job.resolve({
        text: msg.text,
        hasMask: Boolean(msg.hasMask),
        maskPos: msg.maskPos,
        promptTokens: msg.promptTokens ?? 0,
        tokens: msg.tokens || [],
        entropyBits: msg.entropyBits ?? 0,
        totalVocab: msg.totalVocab ?? 0,
        candidateScores: msg.candidateScores || [],
        probs: msg.probs || null,
        ms: msg.ms ?? 0,
        device: msg.device || this.device,
        dtype: msg.dtype || this.dtype,
        dtypeLabel: msg.dtypeLabel || this.dtypeLabel,
      });
      this._pumpQueue();
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "Ettin-Encoder-32M worker error");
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

  /** Coalesced load() for Ettin-Encoder-32M WASM q8 (38.81 MB). */
  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) {
      return Promise.resolve({
        device: this.device,
        dtype: this.dtype,
        dtypeLabel: this.dtypeLabel,
        sizeMB: this.sizeMB,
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

  /** Predict masked token distribution via bidirectional attention (strictly FIFO-serialized). */
  fillMask({ text = "", k = 12, includeProbs = false, candidates = null } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Ettin-Encoder-32M is not initialised yet."));
    }
    const id = ++this._id;
    const payload = {
      type: "fillMask",
      id,
      text: String(text ?? ""),
      k,
      includeProbs,
      candidates,
    };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, resolve, reject });
      this._pumpQueue();
    });
  }

  /** Terminate the worker and immediately reject every queued/in-flight/load promise. */
  dispose(reason = "Ettin-Encoder-32M disposed") {
    this._teardownWorker(new Error(reason), { sendDispose: true });
  }
}

// ── Tracked Blob downloads (revoked cleanly on pagehide) ─────────────────────

const pendingDownloads = new Set();

export function triggerBlobDownload(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.append(a);
  a.click();
  a.remove();
  const entry = { url, timer: null };
  entry.timer = setTimeout(() => {
    pendingDownloads.delete(entry);
    try {
      URL.revokeObjectURL(url);
    } catch { /* ignore */ }
  }, 4000);
  pendingDownloads.add(entry);
  return url;
}

export function revokePendingDownloads() {
  for (const entry of pendingDownloads) {
    clearTimeout(entry.timer);
    try {
      URL.revokeObjectURL(entry.url);
    } catch { /* ignore */ }
  }
  pendingDownloads.clear();
}

// ── XSS-safe DOM builders (createElement + textContent only) ─────────────────

/**
 * Render top-k token probability bars cleanly using DOM APIs only.
 * If `interactive` is true, each row is a >=44px real <button> calling `onSelectToken(item)`.
 */
export function renderTopKBars(
  container,
  tokens,
  { maxBars = 12, interactive = false, onSelectToken = null, emptyText = "Run inference to inspect next-token probabilities." } = {},
) {
  const frag = document.createDocumentFragment();
  if (!Array.isArray(tokens) || tokens.length === 0) {
    const p = document.createElement("p");
    p.className = "muted";
    p.textContent = emptyText;
    frag.append(p);
    container.replaceChildren(frag);
    return;
  }

  const slice = tokens.slice(0, maxBars);
  const maxProb = Math.max(0.01, ...slice.map((t) => Number(t.prob) || 0));

  for (const item of slice) {
    const pct = ((Number(item.prob) || 0) * 100);
    const pctLabel = pct >= 10 ? `${pct.toFixed(1)}%` : `${pct.toFixed(2)}%`;
    const widthPct = Math.max(2, Math.min(100, (item.prob / maxProb) * 100));
    const displayTok = formatTokenDisplay(item.token);

    const row = interactive ? document.createElement("button") : document.createElement("div");
    row.className = interactive ? "et-topk-btn" : "et-topk-row";
    if (interactive) {
      row.type = "button";
      row.setAttribute("aria-label", `Append token ${displayTok} (${pctLabel})`);
      row.addEventListener("click", () => onSelectToken?.(item));
    }

    const tokSpan = document.createElement("span");
    tokSpan.className = "et-topk-tok";
    tokSpan.textContent = displayTok;
    tokSpan.title = `token id ${item.tokenId} · logit ${Number(item.logit).toFixed(2)}`;

    const barWrap = document.createElement("span");
    barWrap.className = "et-topk-track";
    const bar = document.createElement("span");
    bar.className = "et-topk-bar";
    bar.style.inlineSize = `${widthPct.toFixed(1)}%`;
    barWrap.append(bar);

    const meta = document.createElement("span");
    meta.className = "et-topk-pct";
    meta.textContent = `${pctLabel}`;

    row.append(tokSpan, barWrap, meta);
    frag.append(row);
  }
  container.replaceChildren(frag);
}

/** Render inspectable BPE tokenization chips cleanly via DOM nodes. */
export function renderTokenChips(container, pieces) {
  const frag = document.createDocumentFragment();
  if (!Array.isArray(pieces) || pieces.length === 0) {
    const p = document.createElement("p");
    p.className = "muted";
    p.textContent = "No tokens yet.";
    frag.append(p);
    container.replaceChildren(frag);
    return;
  }
  for (const piece of pieces) {
    const chip = document.createElement("span");
    chip.className = "et-tok-chip";
    const txt = document.createElement("span");
    txt.className = "et-tok-text";
    txt.textContent = formatTokenDisplay(piece.text);
    const idEl = document.createElement("span");
    idEl.className = "et-tok-id";
    idEl.textContent = String(piece.id);
    chip.append(txt, idEl);
    frag.append(chip);
  }
  container.replaceChildren(frag);
}

/** Render the 22-layer ModernBERT Decoder alternating full/sliding attention topology strip. */
export function renderLayerStrip(container, layerTypes = DECODER_LAYER_TYPES) {
  const frag = document.createDocumentFragment();
  layerTypes.forEach((kind, i) => {
    const cell = document.createElement("span");
    const isFull = kind === "full_attention";
    cell.className = isFull ? "et-layer et-layer-full" : "et-layer et-layer-slide";
    cell.title = `Layer ${i}: ${isFull ? "Full Causal Attention (RoPE 160k)" : "Sliding-Window Causal Attention (w=64)"}`;
    cell.textContent = isFull ? `L${i}·G` : `L${i}·S`;
    frag.append(cell);
  });
  container.replaceChildren(frag);
}
