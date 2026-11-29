// Lifecycle-safe FIFO Web Worker clients and pure DOM / Canvas visualization helpers
// for RoBERTa-Base SQuAD2 (deepset/roberta-base-squad2 via onnx-community/roberta-base-squad2-ONNX).
//
// Invariants:
// - Strict outbound FIFO queues, coalesced load(), worker-identity guards, fatal error /
//   messageerror / load-phase teardown for Retry, and immediate-reject dispose(isDisposed = true).
// - LeafStageClient reuses ../mdbr-leaf-ir/worker.js (MongoDB/mdbr-leaf-ir, 23.17 MB q8, Apache-2.0)
//   using its exact { type: "embed", id, texts } protocol with zero weight duplication.
// - Pure DOM builders only (zero innerHTML usage); zero raw hex literals (reads CSS custom properties).
// - scheduler.yield() with setTimeout(0) fallback per modern-web-guidance (break-up-long-tasks).

import {
  DEFAULT_ABSTENTION_THRESHOLD,
  DEFAULT_TOPK,
  LEAF_DIM,
  LEAF_DTYPE,
  LEAF_SIZE_MB,
  segmentContextBySpan,
} from "./roberta-qa-core.mjs";

const QA_WORKER_URL = new URL("./worker.js", import.meta.url);
const LEAF_WORKER_URL = new URL("../mdbr-leaf-ir/worker.js", import.meta.url);

function makeDisposedError(reason) {
  const err = new Error(reason);
  err.isDisposed = true;
  return err;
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
 * Lifecycle-safe FIFO client for models/roberta-base-squad2/worker.js.
 */
export class RobertaQaEngine {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = "wasm";
    this.dtype = "q8";
    this.maxSeqLength = 512;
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
      onFatal(new Error(e?.message || "RoBERTa-Base SQuAD2 worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("RoBERTa-Base SQuAD2 worker message deserialization failed"));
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
      this.maxSeqLength = msg.maxSeqLength || 512;
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      for (const w of waiters) w.resolve(this);
      this._pumpQueue();
    } else if (msg.type === "batch-progress") {
      const job = this._pending.get(msg.id);
      if (job?.onItemProgress) {
        job.onItemProgress({ completed: msg.completed, total: msg.total });
      }
    } else if (msg.type === "result" || msg.type === "batch-result") {
      if (msg.id == null) return;
      const job = this._pending.get(msg.id);
      if (!job) return;
      this._pending.delete(msg.id);
      if (this._inFlight === msg.id) this._inFlight = null;
      job.resolve(msg);
      this._pumpQueue();
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "RoBERTa-Base SQuAD2 worker error");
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

  /** Run single-question extractive QA (FIFO-serialized). */
  answer({
    question,
    context,
    topk = DEFAULT_TOPK,
    threshold = DEFAULT_ABSTENTION_THRESHOLD,
    includeInternals = true,
  }) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("RoBERTa-Base SQuAD2 is not initialised yet."));
    }
    const id = ++this._id;
    const payload = {
      type: "answer",
      id,
      question,
      context,
      topk,
      threshold,
      includeInternals,
    };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, resolve, reject });
      this._pumpQueue();
    });
  }

  /** Run a sequential batch of QA items in the worker with incremental progress callbacks. */
  runBatch(
    items,
    { topk = 3, threshold = DEFAULT_ABSTENTION_THRESHOLD, onItemProgress = null } = {},
  ) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("RoBERTa-Base SQuAD2 is not initialised yet."));
    }
    if (!Array.isArray(items) || items.length === 0) {
      return Promise.reject(new Error("At least one question is required to run batch QA."));
    }
    const id = ++this._id;
    const payload = {
      type: "batch",
      id,
      items,
      topk,
      threshold,
    };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, resolve, reject, onItemProgress });
      this._pumpQueue();
    });
  }

  /** Release memory cleanly: send dispose, terminate worker, and reject waiters with err.isDisposed. */
  dispose(reason = "RoBERTa-Base SQuAD2 released from memory") {
    this._teardownWorker(makeDisposedError(reason), { sendDispose: true });
  }
}

/**
 * Lifecycle-safe FIFO Stage 1 client reusing ../mdbr-leaf-ir/worker.js
 * ("MongoDB/mdbr-leaf-ir", 23.17 MB WASM q8, Apache-2.0) with zero weight duplication.
 * Speaks the exact mdbr-leaf-ir worker protocol: { type: "load" }, { type: "embed", id, texts }, { type: "dispose" }.
 */
export class LeafStageClient {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = "wasm";
    this.dtype = LEAF_DTYPE;
    this.sizeMB = LEAF_SIZE_MB;
    this.dim = LEAF_DIM;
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
      ? this._workerFactory(LEAF_WORKER_URL)
      : new Worker(LEAF_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "MongoDB LEAF IR worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("MongoDB LEAF IR worker message deserialization failed"));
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
      this.dtype = msg.dtype || LEAF_DTYPE;
      this.dim = msg.dim ?? LEAF_DIM;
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
        tokenCounts: msg.tokenCounts || [],
        truncatedFlags: msg.truncatedFlags || [],
        nanCount: msg.nanCount ?? 0,
        dim: msg.dim ?? LEAF_DIM,
        ms: msg.ms ?? 0,
        device: msg.device || this.device,
      });
      this._pumpQueue();
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "MongoDB LEAF IR worker error");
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

  /** Embed an array of texts into L2-normalized 384-d vectors via mdbr-leaf-ir { type: "embed" }. */
  embed(texts) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("MongoDB LEAF IR retriever is not initialised yet."));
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

  /** Send dispose + terminate the LEAF worker cleanly with err.isDisposed = true (zero .status.err flash). */
  dispose(reason = "MongoDB LEAF IR retriever released from memory") {
    this._teardownWorker(makeDisposedError(reason), { sendDispose: true });
  }
}

// ─── Safe DOM & Canvas Rendering Helpers (pure DOM only, zero raw hex) ────────────────────

/** Read current design-system CSS tokens from :root for accessible Canvas rendering in light/dark. */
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

/** Clear a DOM node safely using DOM child removal. */
export function clearChildren(el) {
  if (!el) return;
  while (el.firstChild) el.removeChild(el.firstChild);
}

/**
 * Render a source passage with exact character-offset highlighting using pure TextNodes + <mark>
 * (semantic <mark> preserves accessibility and avoids any innerHTML manipulation).
 */
export function renderHighlightedPassage(container, context, start, end, { abstained = false } = {}) {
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

  if (abstained) {
    container.appendChild(document.createTextNode(text));
    return;
  }

  const segments = segmentContextBySpan(text, start, end);
  for (const seg of segments) {
    if (seg.highlighted) {
      const mark = document.createElement("mark");
      mark.className = "qa-mark";
      mark.textContent = seg.text;
      container.appendChild(mark);
    } else {
      container.appendChild(document.createTextNode(seg.text));
    }
  }
}

/**
 * Render top-K candidate spans as accessible probability bars using pure DOM nodes.
 * Clicking any candidate button invokes onSelect(candidate, idx) to highlight that span.
 */
export function renderProbabilityBars(
  container,
  candidates,
  { threshold = DEFAULT_ABSTENTION_THRESHOLD, nullProb = null, activeIndex = 0, onSelect = null } = {},
) {
  if (!container) return;
  clearChildren(container);

  const frag = document.createDocumentFragment();

  if (Number.isFinite(nullProb)) {
    const nullRow = document.createElement("div");
    nullRow.className = "qa-cand-row qa-cand-null";

    const head = document.createElement("div");
    head.className = "qa-cand-head";

    const title = document.createElement("span");
    title.className = "qa-cand-text";
    title.textContent = "<s> Unanswerable (null span)";

    const pct = document.createElement("span");
    pct.className = "qa-cand-pct";
    pct.textContent = `${(nullProb * 100).toFixed(2)}%`;

    head.append(title, pct);

    const track = document.createElement("div");
    track.className = "qa-bar-track";
    const fill = document.createElement("div");
    fill.className = "qa-bar-fill qa-bar-null";
    fill.style.inlineSize = `${Math.max(0.5, Math.min(100, nullProb * 100)).toFixed(2)}%`;
    track.appendChild(fill);

    nullRow.append(head, track);
    frag.appendChild(nullRow);
  }

  if (!candidates || !candidates.length) {
    const empty = document.createElement("p");
    empty.className = "muted";
    empty.textContent = "Run RoBERTa-Base SQuAD2 to inspect candidate spans.";
    frag.appendChild(empty);
    container.appendChild(frag);
    return;
  }

  candidates.forEach((cand, idx) => {
    const above = cand.score >= threshold;
    const el = document.createElement(onSelect ? "button" : "div");
    if (onSelect) {
      el.type = "button";
      el.setAttribute("aria-pressed", idx === activeIndex ? "true" : "false");
      el.addEventListener("click", () => onSelect(cand, idx));
    }
    el.className = `qa-cand-row${idx === activeIndex ? " is-active" : ""}${above ? " is-pass" : " is-below"}`;

    const head = document.createElement("div");
    head.className = "qa-cand-head";

    const title = document.createElement("span");
    title.className = "qa-cand-text";
    title.textContent = `#${idx + 1} “${cand.answer}”`;

    const meta = document.createElement("span");
    meta.className = "qa-cand-pct";
    const locTxt = cand.located ? `[${cand.start}..${cand.end}]` : "[unlocated]";
    meta.textContent = `${(cand.score * 100).toFixed(2)}% · ${locTxt}`;

    head.append(title, meta);

    const track = document.createElement("div");
    track.className = "qa-bar-track";
    const fill = document.createElement("div");
    fill.className = `qa-bar-fill ${above ? "qa-bar-good" : "qa-bar-muted"}`;
    fill.style.inlineSize = `${Math.max(0.5, Math.min(100, cand.score * 100)).toFixed(2)}%`;
    track.appendChild(fill);

    el.append(head, track);
    frag.appendChild(el);
  });

  container.appendChild(frag);
}

/**
 * Draw a HiDPI Canvas chart of SQuAD v2 <s> null probability + context token start/end probabilities.
 * Uses responsive wrapping legend so nothing clips at 360px mobile viewports.
 */
export function drawTokenHeatmapCanvas(canvas, internals, { nullProb = 0, clsStartProb = 0, clsEndProb = 0 } = {}) {
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const cssW = canvas.clientWidth || 640;
  const cssH = canvas.clientHeight || 220;
  canvas.width = Math.round(cssW * dpr);
  canvas.height = Math.round(cssH * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  const tokensTheme = readThemeTokens();
  ctx.fillStyle = tokensTheme.bgRaised;
  ctx.fillRect(0, 0, cssW, cssH);

  const narrow = cssW <= 380;
  const padL = narrow ? 38 : 44;
  const padR = 14;
  const padT = narrow ? 34 : 28;
  const padB = 48;
  const plotW = Math.max(40, cssW - padL - padR);
  const plotH = Math.max(40, cssH - padT - padB);

  // Subtle horizontal gridlines
  ctx.strokeStyle = tokensTheme.border;
  ctx.lineWidth = 1;
  ctx.font = `11px ${tokensTheme.fontMono}`;
  ctx.fillStyle = tokensTheme.muted;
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

  if (!internals || !Array.isArray(internals.tokens) || !internals.tokens.length) {
    ctx.fillStyle = tokensTheme.muted;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.font = `13px ${tokensTheme.fontBody}`;
    ctx.fillText("Run inference to plot start/end & <s> null token probabilities.", cssW / 2, cssH / 2);
    return;
  }

  // Show <s> null slot at index 0 + up to 44 tokens centered around argStart..argEnd
  const maxVisible = Math.min(narrow ? 28 : 44, internals.tokens.length);
  let sliceStart = 0;
  if (internals.tokens.length > maxVisible) {
    const center = Math.floor(((internals.argStart ?? 0) + (internals.argEnd ?? 0)) / 2);
    sliceStart = Math.max(0, Math.min(internals.tokens.length - maxVisible, center - Math.floor(maxVisible / 2)));
  }
  const visibleTokens = ["<s>", ...internals.tokens.slice(sliceStart, sliceStart + maxVisible)];
  const visibleStart = [clsStartProb, ...internals.startProbs.slice(sliceStart, sliceStart + maxVisible)];
  const visibleEnd = [clsEndProb, ...internals.endProbs.slice(sliceStart, sliceStart + maxVisible)];

  const n = visibleTokens.length;
  const slotW = plotW / n;
  const barW = Math.max(2, Math.min(10, (slotW - 2) / 2));

  for (let i = 0; i < n; i++) {
    const x0 = padL + i * slotW + 1;
    const hStart = Math.max(0, Math.min(1, visibleStart[i])) * plotH;
    const hEnd = Math.max(0, Math.min(1, visibleEnd[i])) * plotH;

    ctx.fillStyle = i === 0 ? tokensTheme.bad : tokensTheme.accent;
    ctx.fillRect(x0, padT + plotH - hStart, barW, hStart);

    ctx.fillStyle = i === 0 ? tokensTheme.warn : tokensTheme.good;
    ctx.fillRect(x0 + barW + 1, padT + plotH - hEnd, barW, hEnd);

    const isPeak = i === 0 || visibleStart[i] >= 0.08 || visibleEnd[i] >= 0.08;
    const step = Math.max(1, Math.ceil(n / (narrow ? 8 : 12)));
    if (isPeak || i % step === 0) {
      const lbl = String(visibleTokens[i]).replace(/\s+/g, " ").trim().slice(0, 9);
      ctx.save();
      ctx.translate(x0 + barW, padT + plotH + 8);
      ctx.rotate(Math.PI / 5);
      ctx.fillStyle = isPeak ? tokensTheme.color : tokensTheme.muted;
      ctx.font = `${isPeak ? "600 " : ""}10px ${tokensTheme.fontMono}`;
      ctx.textAlign = "left";
      ctx.textBaseline = "top";
      ctx.fillText(lbl || "·", 0, 0);
      ctx.restore();
    }
  }

  // Responsive non-clipping legend at top
  ctx.font = `${narrow ? 10 : 11}px ${tokensTheme.fontMono}`;
  ctx.textAlign = "left";
  ctx.textBaseline = "middle";
  const items = narrow
    ? [
        { color: tokensTheme.bad, text: `<s> ${(nullProb * 100).toFixed(1)}%` },
        { color: tokensTheme.accent, text: "Start" },
        { color: tokensTheme.good, text: "End" },
      ]
    : [
        { color: tokensTheme.bad, text: `<s> null ${(nullProb * 100).toFixed(1)}%` },
        { color: tokensTheme.accent, text: "P(start)" },
        { color: tokensTheme.good, text: "P(end)" },
      ];
  let lx = padL;
  let ly = 12;
  const gap = narrow ? 14 : 22;
  for (const it of items) {
    const w = 12 + ctx.measureText(it.text).width;
    if (lx > padL && lx + w > cssW - padR) {
      lx = padL;
      ly += 12;
    }
    ctx.fillStyle = it.color;
    ctx.fillRect(lx, ly - 4, 8, 8);
    ctx.fillStyle = tokensTheme.color;
    ctx.fillText(it.text, lx + 12, ly);
    lx += w + gap;
  }
}

/**
 * Draw HiDPI Canvas chart of SQuAD v2 Abstention Threshold Calibration Curve:
 * Accuracy, Hallucination Rate (FP), and False Abstention Rate (FN) across [0.00..1.00].
 * Uses responsive non-clipping legend layout for 360px viewports.
 */
export function drawCalibrationCanvas(canvas, curvePoints, activeThreshold = DEFAULT_ABSTENTION_THRESHOLD) {
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const cssW = canvas.clientWidth || 640;
  const cssH = canvas.clientHeight || 220;
  canvas.width = Math.round(cssW * dpr);
  canvas.height = Math.round(cssH * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  const t = readThemeTokens();
  ctx.fillStyle = t.bgRaised;
  ctx.fillRect(0, 0, cssW, cssH);

  const narrow = cssW <= 380;
  const padL = narrow ? 38 : 46;
  const padR = 14;
  const padT = narrow ? 36 : 28;
  const padB = 34;
  const plotW = Math.max(40, cssW - padL - padR);
  const plotH = Math.max(40, cssH - padT - padB);

  // Gridlines
  ctx.strokeStyle = t.border;
  ctx.lineWidth = 1;
  ctx.font = `11px ${t.fontMono}`;
  ctx.fillStyle = t.muted;
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (const frac of [0, 0.25, 0.5, 0.75, 1]) {
    const y = padT + plotH * (1 - frac);
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(padL + plotW, y);
    ctx.stroke();
    ctx.fillText(`${Math.round(frac * 100)}%`, padL - 6, y);
  }

  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  for (const frac of [0, 0.25, 0.5, 0.75, 1]) {
    const x = padL + plotW * frac;
    ctx.fillText(frac.toFixed(2), x, padT + plotH + 8);
  }

  if (!Array.isArray(curvePoints) || curvePoints.length < 2) {
    ctx.fillStyle = t.muted;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.font = `13px ${t.fontBody}`;
    ctx.fillText("Run the 6-probe calibration sweep to plot live abstention curves.", cssW / 2, cssH / 2);
    return;
  }

  const drawSeries = (getter, color, dash = []) => {
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = 2.4;
    ctx.setLineDash(dash);
    ctx.beginPath();
    curvePoints.forEach((pt, idx) => {
      const x = padL + pt.threshold * plotW;
      const y = padT + (1 - Math.max(0, Math.min(1, getter(pt)))) * plotH;
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
    ctx.restore();
  };

  drawSeries((p) => p.accuracy, t.good);
  drawSeries((p) => p.hallucinationRate, t.bad, [6, 4]);
  drawSeries((p) => p.falseAbstentionRate, t.warn, [3, 3]);

  // Active threshold cursor
  const tau = Number.isFinite(Number(activeThreshold)) ? Math.max(0, Math.min(1, Number(activeThreshold))) : DEFAULT_ABSTENTION_THRESHOLD;
  const cx = padL + tau * plotW;
  ctx.save();
  ctx.strokeStyle = t.accent;
  ctx.lineWidth = 2;
  ctx.setLineDash([4, 3]);
  ctx.beginPath();
  ctx.moveTo(cx, padT);
  ctx.lineTo(cx, padT + plotH);
  ctx.stroke();
  ctx.restore();

  // Responsive non-clipping legend (wraps cleanly on <= 380px screens)
  ctx.font = `${narrow ? 10 : 11}px ${t.fontMono}`;
  ctx.textAlign = "left";
  ctx.textBaseline = "middle";
  const legendItems = narrow
    ? [
        { color: t.good, label: "Acc" },
        { color: t.bad, label: "FP" },
        { color: t.warn, label: "FN" },
        { color: t.accent, label: `τ=${tau.toFixed(2)}` },
      ]
    : [
        { color: t.good, label: "Accuracy" },
        { color: t.bad, label: "Hallucination (FP)" },
        { color: t.warn, label: "False abstain (FN)" },
        { color: t.accent, label: `τ=${tau.toFixed(2)}` },
      ];
  const gap = narrow ? 12 : 22;
  let lx = padL;
  let ly = 11;
  for (const item of legendItems) {
    const w = 13 + ctx.measureText(item.label).width;
    if (lx > padL && lx + w > cssW - padR) {
      lx = padL;
      ly += 13;
    }
    ctx.fillStyle = item.color;
    ctx.fillRect(lx, ly - 3, 9, 6);
    ctx.fillStyle = t.color;
    ctx.fillText(item.label, lx + 13, ly);
    lx += w + gap;
  }
}

/** Read a user-uploaded .txt / .md / text file safely with size bounds. */
export async function readTextFileSafely(file, { maxBytes = 262_144 } = {}) {
  if (!file) throw new Error("No file selected.");
  if (file.size > maxBytes) {
    throw new Error(
      `File “${file.name}” is ${(file.size / 1024).toFixed(0)} KB — please upload a text file under ${Math.round(maxBytes / 1024)} KB.`,
    );
  }
  const text = (await file.text()).replace(/\r\n?/g, "\n").trim();
  if (!text) {
    throw new Error(`File “${file.name}” appears to be empty.`);
  }
  return { name: file.name, size: file.size, text };
}

/** Wire drag-and-drop onto a text dropzone cleanly. */
export function wireTextDropzone(zoneEl, onFile) {
  if (!zoneEl) return;
  const prevent = (e) => {
    e.preventDefault();
    e.stopPropagation();
  };
  zoneEl.addEventListener("dragenter", (e) => {
    prevent(e);
    zoneEl.classList.add("is-dragover");
  });
  zoneEl.addEventListener("dragover", (e) => {
    prevent(e);
    zoneEl.classList.add("is-dragover");
  });
  zoneEl.addEventListener("dragleave", (e) => {
    prevent(e);
    zoneEl.classList.remove("is-dragover");
  });
  zoneEl.addEventListener("drop", (e) => {
    prevent(e);
    zoneEl.classList.remove("is-dragover");
    const file = e.dataTransfer?.files?.[0];
    if (file) onFile(file);
  });
}

/** Trigger a client-side file download (CSV / JSON) with proper Blob URL cleanup. */
export function triggerDownload(filename, content, mimeType = "text/plain;charset=utf-8") {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 2500);
}
