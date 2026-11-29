// Lifecycle-safe FIFO Web Worker clients, WordPiece boundary & logit Canvas visualizers,
// and accessible drag-drop / paste / download helpers for DistilBERT Uncased Distilled SQuAD.
//
// Upstream model: distilbert/distilbert-base-uncased-distilled-squad (Apache-2.0, 6-layer DistilBERT, do_lower_case: true)
// Loaded ONNX:    Xenova/distilbert-base-uncased-distilled-squad (66.98 MB q8 WASM)
// Stage 1 MM:     ../mxbai-embed-xsmall-v1/worker.js (mixedbread-ai/mxbai-embed-xsmall-v1, 24.45 MB q8 WASM)
//
// Invariants:
// - Strict FIFO outbound queues, coalesced load(), worker-identity guards, fatal teardown for Retry,
//   and immediate-reject dispose(err.isDisposed = true).
// - Pure DOM node builders only (zero HTML string injection); zero raw hex literals (Canvas reads CSS custom properties from :root).
// - Drag-drop omits stopPropagation() and cleans up on capture-phase window drop/dragend; window paste
//   respects e.defaultPrevented and editable controls.

import {
  DEFAULT_DOC_STRIDE,
  DEFAULT_MAX_ANSWER_LEN,
  DEFAULT_TOPK,
  MAX_SEQ_LENGTH,
  segmentContextBySpan,
  STAGE1_DIM,
  STAGE1_DTYPE,
  STAGE1_SIZE_MB,
} from "./distil-core.mjs";

const QA_WORKER_URL = new URL("./worker.js", import.meta.url);
const MXBAI_WORKER_URL = new URL("../mxbai-embed-xsmall-v1/worker.js", import.meta.url);

const pendingBlobUrls = new Set();

function makeDisposedError(reason) {
  const err = new Error(reason);
  err.isDisposed = true;
  return err;
}

export function isDisposedError(err) {
  return Boolean(err && (err.isDisposed || err.cancelledByEpoch));
}

/** Yield control back to the browser event loop (modern-web-guidance: break-up-long-tasks). */
export async function yieldToMain() {
  if (typeof globalThis.scheduler?.yield === "function") {
    await globalThis.scheduler.yield();
  } else {
    await new Promise((resolve) => setTimeout(resolve, 0));
  }
}

/**
 * Lifecycle-safe FIFO client for models/distilbert-base-uncased-distilled-squad/worker.js.
 */
export class DistilBertQaEngine {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = "wasm";
    this.dtype = "q8";
    this.maxSeqLength = MAX_SEQ_LENGTH;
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
      ? this._workerFactory(QA_WORKER_URL)
      : new Worker(QA_WORKER_URL, { type: "module" });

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
        new Error(e?.message || "DistilBERT Uncased SQuAD worker crashed or failed to start"),
      );
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("DistilBERT Uncased SQuAD worker message deserialization failed"));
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
          // Ignore postMessage failure on closing worker.
        }
      }
      try {
        w.terminate();
      } catch {
        // Ignore termination failure.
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
    while (this._inFlight == null && this._queue.length && this.worker && this.ready) {
      const job = this._queue.shift();
      this._inFlight = job.id;
      this._pending.set(job.id, job);
      try {
        this.worker.postMessage(job.payload);
        return;
      } catch (err) {
        this._pending.delete(job.id);
        if (this._inFlight === job.id) this._inFlight = null;
        job.reject(err instanceof Error ? err : new Error(String(err)));
      }
    }
  }

  _onMessage(msg) {
    if (!msg || typeof msg !== "object") return;
    if (msg.type === "progress") {
      this.onProgress?.(msg.p);
    } else if (msg.type === "ready") {
      this.ready = true;
      this._loading = false;
      this.device = msg.device || "wasm";
      this.dtype = msg.dtype || "q8";
      this.maxSeqLength = msg.maxSeqLength || MAX_SEQ_LENGTH;
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      for (const w of waiters) w.resolve(this);
      this._pumpQueue();
    } else if (msg.type === "result" || msg.type === "window-result") {
      if (msg.id == null) return;
      const job = this._pending.get(msg.id);
      if (!job) return;
      this._pending.delete(msg.id);
      if (this._inFlight === msg.id) this._inFlight = null;
      job.resolve(msg);
      this._pumpQueue();
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "DistilBERT Uncased SQuAD worker error");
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

  /** Coalesced load(): concurrent callers share a single { type: "load" } message. */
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

  /** Run single-question extractive QA off-thread (FIFO-serialized). */
  answer({
    question,
    context,
    topK = DEFAULT_TOPK,
    maxAnswerLen = DEFAULT_MAX_ANSWER_LEN,
    includeInternals = true,
  }) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("DistilBERT Uncased SQuAD is not initialised yet."));
    }
    const id = ++this._id;
    const payload = {
      type: "answer",
      id,
      question,
      context,
      topK,
      maxAnswerLen,
      includeInternals,
    };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, resolve, reject });
      this._pumpQueue();
    });
  }

  /** Compare 512-token single pass vs doc_stride sliding windows off-thread (FIFO-serialized). */
  probeWindows({
    question,
    context,
    maxChars = 1300,
    strideChars = DEFAULT_DOC_STRIDE * 3,
  }) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("DistilBERT Uncased SQuAD is not initialised yet."));
    }
    const id = ++this._id;
    const payload = {
      type: "probeWindows",
      id,
      question,
      context,
      maxChars,
      strideChars,
    };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, resolve, reject });
      this._pumpQueue();
    });
  }

  /** Release memory cleanly: send dispose, terminate worker, and reject waiters with err.isDisposed. */
  dispose(reason = "DistilBERT Uncased SQuAD released from memory") {
    this._teardownWorker(makeDisposedError(reason), { sendDispose: true });
  }
}

/**
 * Lifecycle-safe FIFO Stage 1 client reusing ../mxbai-embed-xsmall-v1/worker.js
 * ("mixedbread-ai/mxbai-embed-xsmall-v1", 24.45 MB q8 WASM, Apache-2.0) with zero weight duplication.
 */
export class MxbaiStageClient {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = "wasm";
    this.dtype = STAGE1_DTYPE;
    this.sizeMB = STAGE1_SIZE_MB;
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
      ? this._workerFactory(MXBAI_WORKER_URL)
      : new Worker(MXBAI_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "mxbai-embed-xsmall-v1 worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("mxbai-embed-xsmall-v1 worker message deserialization failed"));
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
          // Ignore postMessage failure on closing worker.
        }
      }
      try {
        w.terminate();
      } catch {
        // Ignore termination failure.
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
    while (this._inFlight == null && this._queue.length && this.worker && this.ready) {
      const job = this._queue.shift();
      this._inFlight = job.id;
      this._pending.set(job.id, job);
      try {
        this.worker.postMessage(job.payload);
        return;
      } catch (err) {
        this._pending.delete(job.id);
        if (this._inFlight === job.id) this._inFlight = null;
        job.reject(err instanceof Error ? err : new Error(String(err)));
      }
    }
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
      for (const w of waiters) w.resolve(this);
      this._pumpQueue();
    } else if (msg.type === "result") {
      if (msg.id == null) return;
      const job = this._pending.get(msg.id);
      if (!job) return;
      this._pending.delete(msg.id);
      if (this._inFlight === msg.id) this._inFlight = null;
      job.resolve({
        texts: msg.texts || [],
        embeddings: msg.embeddings || [],
        postNorms: msg.postNorms || [],
        dim: msg.dim ?? STAGE1_DIM,
        ms: msg.ms ?? 0,
        nanCount: msg.nanCount ?? 0,
        device: msg.device || this.device,
      });
      this._pumpQueue();
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "mxbai-embed-xsmall-v1 worker error");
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

  /** Embed an array of texts into 384-d L2-normalized vectors (FIFO-serialized). */
  embed(texts) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("mxbai-embed-xsmall-v1 retriever is not initialised yet."));
    }
    if (!Array.isArray(texts) || texts.length === 0) {
      return Promise.reject(new Error("At least one text string is required to embed."));
    }
    const id = ++this._id;
    const payload = { type: "embed", id, texts };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, resolve, reject });
      this._pumpQueue();
    });
  }

  /** Release Stage 1 worker cleanly with err.isDisposed = true. */
  dispose(reason = "Stage 1 (mxbai-embed-xsmall-v1) released from memory") {
    this._teardownWorker(makeDisposedError(reason), { sendDispose: true });
  }
}

// ─── Safe DOM & Canvas Visualization Helpers (Pure DOM Builders, Zero Raw Hex) ────────────────

export function readThemeTokens() {
  if (typeof document === "undefined" || typeof getComputedStyle !== "function") {
    return {
      color: "CanvasText",
      bg: "Canvas",
      bgRaised: "Canvas",
      bgSecondary: "Canvas",
      border: "GrayText",
      muted: "GrayText",
      accent: "Highlight",
      good: "CanvasText",
      bad: "CanvasText",
      warn: "CanvasText",
      fontMono: "ui-monospace, monospace",
      fontBody: "system-ui, sans-serif",
    };
  }
  const s = getComputedStyle(document.documentElement);
  const g = (name, fb) => s.getPropertyValue(name).trim() || fb;
  return {
    color: g("--color", "CanvasText"),
    bg: g("--background", "Canvas"),
    bgRaised: g("--bg-raised", "Canvas"),
    bgSecondary: g("--bg-secondary", "Canvas"),
    border: g("--border", "GrayText"),
    muted: g("--muted", "GrayText"),
    accent: g("--accent", "Highlight"),
    good: g("--good", "CanvasText"),
    bad: g("--bad", "CanvasText"),
    warn: g("--warn", "CanvasText"),
    fontMono: g("--font-mono", "ui-monospace, monospace"),
    fontBody: g("--font-body", "system-ui, sans-serif"),
  };
}

export function clearChildren(el) {
  if (!el) return;
  while (el.firstChild) el.removeChild(el.firstChild);
}

/**
 * Highlight exact character offsets [start, end) using pure TextNodes + semantic <mark>.
 */
export function renderHighlightedPassage(container, context, start, end) {
  if (!container) return;
  clearChildren(container);
  const text = String(context ?? "");
  if (!text) {
    const empty = document.createElement("span");
    empty.className = "muted";
    empty.textContent = "No passage text provided.";
    container.appendChild(empty);
    return;
  }
  const segments = segmentContextBySpan(text, start, end);
  for (const seg of segments) {
    if (seg.highlighted) {
      const mark = document.createElement("mark");
      mark.className = "db-mark";
      mark.textContent = seg.text;
      container.appendChild(mark);
    } else {
      container.appendChild(document.createTextNode(seg.text));
    }
  }
}

/**
 * Render Top-K candidate span leaderboard using pure DOM nodes.
 */
export function renderCandidateSpans(
  container,
  candidates,
  {
    activeIndex = 0,
    onSelect = null,
    emptyMessage = "Run DistilBERT Uncased SQuAD to inspect candidate spans.",
  } = {},
) {
  if (!container) return;
  clearChildren(container);

  if (!candidates || !candidates.length) {
    const empty = document.createElement("p");
    empty.className = "muted";
    empty.textContent = emptyMessage;
    container.appendChild(empty);
    return;
  }

  const frag = document.createDocumentFragment();
  candidates.forEach((cand, idx) => {
    const el = document.createElement(onSelect ? "button" : "div");
    if (onSelect) {
      el.type = "button";
      el.setAttribute("aria-pressed", idx === activeIndex ? "true" : "false");
      el.addEventListener("click", () => onSelect(cand, idx));
    }
    el.className = `db-cand-row${idx === activeIndex ? " is-active" : ""}`;

    const head = document.createElement("div");
    head.className = "db-cand-head";

    const title = document.createElement("span");
    title.className = "db-cand-text";
    title.textContent = `#${idx + 1} “${cand.answer}”`;

    const meta = document.createElement("span");
    meta.className = "db-cand-pct";
    const locTxt = cand.located ? `[${cand.start}..${cand.end}]` : "[unlocated]";
    const logitTxt = Number.isFinite(cand.logitSum) ? ` · Σ=${cand.logitSum.toFixed(2)}` : "";
    const tokTxt = Number.isFinite(cand.tokenLen) ? ` · ${cand.tokenLen} tok` : "";
    meta.textContent = `${(cand.score * 100).toFixed(2)}%${logitTxt}${tokTxt} · ${locTxt}`;

    head.append(title, meta);

    const track = document.createElement("div");
    track.className = "db-bar-track";
    const fill = document.createElement("div");
    fill.className = `db-bar-fill ${idx === 0 ? "db-bar-good" : "db-bar-accent"}`;
    fill.style.inlineSize = `${Math.max(1, Math.min(100, (cand.score || 0) * 100)).toFixed(2)}%`;
    track.appendChild(fill);

    el.append(head, track);
    frag.appendChild(el);
  });

  container.appendChild(frag);
}

/**
 * Render exact [CLS] question [SEP] context [SEP] token sequence with WordPiece ## subword badges
 * and active [seqStart..seqEnd] span boundaries.
 */
export function renderWordPieceRibbon(container, internals, activeCand = null) {
  if (!container) return;
  clearChildren(container);
  if (!internals || !Array.isArray(internals.allTokens) || !internals.allTokens.length) {
    const p = document.createElement("p");
    p.className = "muted";
    p.textContent =
      "Run logit inspection above to render [CLS] question [SEP] context [SEP] token boundaries.";
    container.appendChild(p);
    return;
  }

  const frag = document.createDocumentFragment();
  const { allTokens, ctxStart, ctxEnd } = internals;
  const selStart = activeCand?.seqStart ?? -1;
  const selEnd = activeCand?.seqEnd ?? -1;

  allTokens.forEach((tok, idx) => {
    const span = document.createElement("span");
    const isSpecial = idx === 0 || idx === ctxStart - 1 || idx > ctxEnd;
    const isQuestion = idx > 0 && idx < ctxStart - 1;
    const isSubword = tok.startsWith("##");
    const inSpan = selStart >= 0 && idx >= selStart && idx <= selEnd;

    let cls = "db-tok";
    if (isSpecial) cls += " is-special";
    else if (isQuestion) cls += " is-question";
    else cls += " is-context";
    if (isSubword) cls += " is-subword";
    if (inSpan) cls += " is-span";
    if (idx === selStart) cls += " is-start";
    if (idx === selEnd) cls += " is-end";

    span.className = cls;
    span.title = `seq[${idx}] ${tok}${isSubword ? " (WordPiece ## continuation)" : ""}${
      idx === selStart ? " [SPAN START]" : ""
    }${idx === selEnd ? " [SPAN END]" : ""}`;

    const idxEl = document.createElement("small");
    idxEl.textContent = String(idx);

    const txtEl = document.createElement("code");
    txtEl.textContent = tok;

    span.append(idxEl, txtEl);
    frag.appendChild(span);
  });

  container.appendChild(frag);
}

/**
 * Draw a HiDPI Canvas chart of DistilBERT context token P(start) and P(end) distributions.
 */
export function drawLogitHeatmapCanvas(canvas, internals) {
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const cssW = canvas.clientWidth || 640;
  const cssH = canvas.clientHeight || 225;
  canvas.width = Math.round(cssW * dpr);
  canvas.height = Math.round(cssH * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  const theme = readThemeTokens();
  ctx.fillStyle = theme.bgRaised;
  ctx.fillRect(0, 0, cssW, cssH);

  const padL = 44;
  const padR = 14;
  const padT = 28;
  const padB = 48;
  const plotW = Math.max(40, cssW - padL - padR);
  const plotH = Math.max(40, cssH - padT - padB);

  ctx.strokeStyle = theme.border;
  ctx.lineWidth = 1;
  ctx.font = `11px ${theme.fontMono}`;
  ctx.fillStyle = theme.muted;
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (const frac of [0, 0.5, 1]) {
    const y = padT + plotH * (1 - frac);
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(padL + plotW, y);
    ctx.stroke();
    ctx.fillText(`${Math.round(frac * 100)}%`, padL - 6, y);
  }

  if (!internals || !Array.isArray(internals.contextTokens) || !internals.contextTokens.length) {
    ctx.fillStyle = theme.muted;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.font = `13px ${theme.fontBody}`;
    ctx.fillText(
      "Run inference to plot WordPiece start/end probabilities across context tokens.",
      cssW / 2,
      cssH / 2,
    );
    return;
  }

  const maxVisible = Math.min(44, internals.contextTokens.length);
  let sliceStart = 0;
  if (internals.contextTokens.length > maxVisible) {
    const center = Math.floor(((internals.argStart ?? 0) + (internals.argEnd ?? 0)) / 2);
    sliceStart = Math.max(
      0,
      Math.min(internals.contextTokens.length - maxVisible, center - Math.floor(maxVisible / 2)),
    );
  }

  const visibleTokens = internals.contextTokens.slice(sliceStart, sliceStart + maxVisible);
  const visibleStart = internals.contextStartProbs.slice(sliceStart, sliceStart + maxVisible);
  const visibleEnd = internals.contextEndProbs.slice(sliceStart, sliceStart + maxVisible);

  const n = visibleTokens.length;
  const slotW = plotW / n;
  const barW = Math.max(2, Math.min(10, (slotW - 2) / 2));

  for (let i = 0; i < n; i++) {
    const x0 = padL + i * slotW + 1;
    const hStart = Math.max(0, Math.min(1, visibleStart[i])) * plotH;
    const hEnd = Math.max(0, Math.min(1, visibleEnd[i])) * plotH;

    ctx.fillStyle = theme.accent;
    ctx.fillRect(x0, padT + plotH - hStart, barW, hStart);

    ctx.fillStyle = theme.good;
    ctx.fillRect(x0 + barW + 1, padT + plotH - hEnd, barW, hEnd);

    const isPeak = visibleStart[i] >= 0.08 || visibleEnd[i] >= 0.08;
    const step = Math.max(1, Math.ceil(n / 12));
    if (isPeak || i % step === 0) {
      const lbl = String(visibleTokens[i]).replace(/\s+/g, " ").trim().slice(0, 10);
      ctx.save();
      ctx.translate(x0 + barW, padT + plotH + 8);
      ctx.rotate(Math.PI / 5);
      ctx.fillStyle = isPeak ? theme.color : theme.muted;
      ctx.font = `${isPeak ? "600 " : ""}10px ${theme.fontMono}`;
      ctx.textAlign = "left";
      ctx.textBaseline = "top";
      ctx.fillText(lbl || "·", 0, 0);
      ctx.restore();
    }
  }

  const narrow = cssW <= 380;
  ctx.font = `${narrow ? 10 : 11}px ${theme.fontMono}`;
  ctx.textAlign = "left";
  ctx.textBaseline = "middle";
  const legendY = 13;
  const items = [
    { color: theme.accent, text: "P(start)" },
    { color: theme.good, text: "P(end)" },
    { color: theme.warn, text: "SQuAD v1.1 (no [CLS] gate)" },
  ];
  let lx = padL;
  for (const it of items) {
    const w = 12 + ctx.measureText(it.text).width;
    if (lx > padL && lx + w > cssW - padR) break;
    ctx.fillStyle = it.color;
    ctx.fillRect(lx, legendY - 4, 8, 8);
    ctx.fillStyle = theme.color;
    ctx.fillText(it.text, lx + 11, legendY);
    lx += w + (narrow ? 14 : 22);
  }
}

// ─── File Upload, Drag-Drop (no stopPropagation), Paste, and Blob Download ──────────────────

export async function readTextFileSafely(file, { maxBytes = 1_048_576 } = {}) {
  if (!file) throw new Error("No file selected.");
  if (file.size > maxBytes) {
    throw new Error(
      `File “${file.name}” is ${(file.size / 1024).toFixed(0)} KB — please upload a file under ${
        Math.round(maxBytes / 1024)
      } KB.`,
    );
  }
  const text = (await file.text()).replace(/\r\n?/g, "\n").trim();
  if (!text) {
    throw new Error(`File “${file.name}” appears to be empty.`);
  }
  return { name: file.name, size: file.size, text };
}

/**
 * Wire accessible file input, drag-and-drop (NO stopPropagation + capture-phase window drop/dragend),
 * and window paste (checking e.defaultPrevented and editable targets).
 */
export function wireDocumentDropAndPaste({
  input,
  dropZone,
  onFiles,
  onTextPaste = null,
  isLocked = () => false,
  onError = () => {},
}) {
  const clearHover = () => {
    dropZone?.classList.remove("is-dragover");
  };

  if (input) {
    input.addEventListener("change", async () => {
      const files = [...(input.files || [])];
      input.value = "";
      if (!files.length) return;
      if (isLocked()) {
        onError("Wait for the active run or file read to finish before uploading.");
        return;
      }
      await onFiles(files, "file");
    });
  }

  if (dropZone) {
    dropZone.addEventListener("dragover", (e) => {
      e.preventDefault();
      if (!isLocked()) dropZone.classList.add("is-dragover");
    });
    dropZone.addEventListener("dragleave", (e) => {
      if (!e.relatedTarget || !dropZone.contains(e.relatedTarget)) {
        clearHover();
      }
    });
    dropZone.addEventListener("drop", async (e) => {
      e.preventDefault();
      clearHover();
      if (isLocked()) {
        onError("Wait for the active run or file read to finish before dropping files.");
        return;
      }
      const files = [...(e.dataTransfer?.files || [])];
      if (files.length) await onFiles(files, "drop");
    });
  }

  if (typeof window !== "undefined") {
    window.addEventListener("dragend", clearHover, true);
    window.addEventListener("drop", clearHover, true);
    window.addEventListener("paste", async (e) => {
      if (e.defaultPrevented) return;
      if (isLocked()) return;

      const files = [...(e.clipboardData?.files || [])];
      if (files.length) {
        e.preventDefault();
        await onFiles(files, "paste");
        return;
      }

      const target = e.target;
      const isEditable = target instanceof HTMLElement &&
        (target.tagName === "INPUT" ||
          target.tagName === "TEXTAREA" ||
          target.tagName === "SELECT" ||
          target.isContentEditable);
      if (isEditable || !onTextPaste) return;

      const txt = e.clipboardData?.getData("text/plain") || "";
      if (txt.trim()) {
        e.preventDefault();
        await onTextPaste(txt);
      }
    });
  }
}

export function triggerBlobDownload(filename, content, mimeType = "text/plain;charset=utf-8") {
  const blob = content instanceof Blob ? content : new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  pendingBlobUrls.add(url);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.style.display = "none";
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => {
    URL.revokeObjectURL(url);
    pendingBlobUrls.delete(url);
  }, 2500);
}

export function revokePendingDownloads() {
  for (const url of pendingBlobUrls) {
    try {
      URL.revokeObjectURL(url);
    } catch {
      // Ignore cleanup errors on unload.
    }
  }
  pendingBlobUrls.clear();
}
