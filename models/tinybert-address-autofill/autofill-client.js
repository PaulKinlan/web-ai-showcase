// Front-end lifecycle-safe Web Worker clients, pure-DOM rendering helpers (zero raw HTML sinks),
// HiDPI Canvas 2D 66-class logit visualizer (reads CSS custom properties — zero raw hex),
// WordPiece token inspector, file drop/upload validator, and Blob export utilities for
// models/tinybert-address-autofill/.

import {
  DEFAULT_TOP_K,
  FIREFOX_AUTOFILL_LABELS,
  mapFirefoxLabelToWhatwg,
  NUM_LABELS,
  STAGE2_DTYPE,
  STAGE2_SIZE_MB,
  WASM_DTYPE,
  WASM_SIZE_MB,
} from "./autofill-core.mjs";

const AUTOFILL_WORKER_URL = new URL("./worker.js", import.meta.url);
const BERT_PII_WORKER_URL = new URL("../bert-small-pii-detection/worker.js", import.meta.url);

function makeDisposedError(message) {
  const err = new Error(message || "Model released from memory");
  err.isDisposed = true;
  return err;
}

export function isDisposedError(err) {
  return Boolean(err && err.isDisposed === true);
}

/** Yield back to the main thread using scheduler.yield() with setTimeout fallback (break-up-long-tasks). */
export async function yieldToMain() {
  if (typeof globalThis.scheduler?.yield === "function") {
    await globalThis.scheduler.yield();
  } else {
    await new Promise((resolve) => setTimeout(resolve, 0));
  }
}

// ── 1. TinyBERT Address Autofill Worker Client (FIFO + Pause/Resume/Cancel) ──

export class TinyBertAutofillEngine {
  constructor({ workerFactory = null } = {}) {
    this._workerUrl = AUTOFILL_WORKER_URL;
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = "wasm";
    this.dtype = WASM_DTYPE;
    this.sizeMB = WASM_SIZE_MB;
    this.numLabels = NUM_LABELS;
    this.id2label = FIREFOX_AUTOFILL_LABELS;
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
      ? this._workerFactory(this._workerUrl)
      : new Worker(this._workerUrl, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "TinyBERT autofill worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("TinyBERT autofill worker sent an unreadable message"));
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
    const waiters = this._loadWaiters.splice(0);
    for (const w of waiters) w.reject(err);

    if (this._inFlight) {
      const cur = this._inFlight;
      this._inFlight = null;
      this._pending.delete(cur.id);
      cur.reject(err);
    }
    const queued = this._queue.splice(0);
    for (const q of queued) q.reject(err);

    for (const [, p] of this._pending) p.reject(err);
    this._pending.clear();
  }

  _pump() {
    if (this._inFlight || !this._queue.length || !this.worker || !this.ready) return;
    const next = this._queue.shift();
    this._inFlight = next;
    this._pending.set(next.id, next);
    this.worker.postMessage(next.payload);
  }

  _onMessage(msg) {
    if (!msg || typeof msg !== "object") return;
    if (msg.type === "progress") {
      this.onProgress?.(msg.p);
      return;
    }
    if (msg.type === "ready") {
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
      const waiters = this._loadWaiters.splice(0);
      for (const w of waiters) w.resolve(info);
      this._pump();
      return;
    }
    if (msg.type === "batchItem") {
      const job = this._pending.get(msg.id);
      job?.onItem?.(msg);
      return;
    }
    if (msg.type === "batchPaused") {
      const job = this._pending.get(msg.id);
      job?.onPaused?.(msg);
      return;
    }
    if (msg.type === "batchResumed") {
      const job = this._pending.get(msg.id);
      job?.onResumed?.(msg);
      return;
    }
    if (msg.type === "result" || msg.type === "batchResult") {
      if (msg.id == null) return;
      const job = this._pending.get(msg.id);
      if (!job) return;
      this._pending.delete(msg.id);
      if (this._inFlight?.id === msg.id) this._inFlight = null;
      job.resolve(msg);
      this._pump();
      return;
    }
    if (msg.type === "error") {
      const err = new Error(msg.message || "TinyBERT autofill worker error");
      if (msg.id != null && this._pending.has(msg.id)) {
        const job = this._pending.get(msg.id);
        this._pending.delete(msg.id);
        if (this._inFlight?.id === msg.id) this._inFlight = null;
        job.reject(err);
        this._pump();
      } else if (!this.ready || this._loadWaiters.length > 0) {
        this._teardownWorker(err);
      } else if (this._inFlight) {
        const cur = this._inFlight;
        this._inFlight = null;
        this._pending.delete(cur.id);
        cur.reject(err);
        this._pump();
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
        numLabels: this.numLabels,
        id2label: this.id2label,
      });
    }
    const worker = this._ensureWorker();
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (!this._loading) {
        this._loading = true;
        worker.postMessage({ type: "load" });
      }
    });
  }

  _enqueue(payload, callbacks = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("TinyBERT autofill model is not initialized yet."));
    }
    const id = ++this._id;
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload: { ...payload, id }, resolve, reject, ...callbacks });
      this._pump();
    });
  }

  classify(text, { topK = DEFAULT_TOP_K, includeTokens = true, includeAllLogits = true } = {}) {
    return this._enqueue({
      type: "classify",
      text: String(text ?? ""),
      topK,
      includeTokens,
      includeAllLogits,
    });
  }

  classifyBatch(
    items,
    { topK = DEFAULT_TOP_K, stepDelayMs = 0, onItem = null, onPaused = null, onResumed = null } = {},
  ) {
    return this._enqueue(
      {
        type: "classifyBatch",
        items,
        topK,
        stepDelayMs,
      },
      { onItem, onPaused, onResumed },
    );
  }

  pauseActiveBatch() {
    if (!this.worker || !this._inFlight || this._inFlight.payload?.type !== "classifyBatch") return false;
    try {
      this.worker.postMessage({ type: "pauseBatch", targetId: this._inFlight.id });
      return true;
    } catch {
      return false;
    }
  }

  resumeActiveBatch() {
    if (!this.worker || !this._inFlight || this._inFlight.payload?.type !== "classifyBatch") return false;
    try {
      this.worker.postMessage({ type: "resumeBatch", targetId: this._inFlight.id });
      return true;
    } catch {
      return false;
    }
  }

  cancelActiveBatch() {
    if (!this.worker || !this._inFlight || this._inFlight.payload?.type !== "classifyBatch") return false;
    try {
      this.worker.postMessage({ type: "cancelBatch", targetId: this._inFlight.id });
      return true;
    } catch {
      return false;
    }
  }

  dispose(reason = "TinyBERT autofill released from memory") {
    this._teardownWorker(makeDisposedError(reason), { sendDispose: true });
  }
}

// ── 2. Reused Sibling Stage 2 BERT-Small PII Worker Client (Multi-Model) ─────

/**
 * Lifecycle-safe FIFO Stage 2 client reusing ../bert-small-pii-detection/worker.js
 * (onnx-community/bert-small-pii-detection-ONNX, 28.75 MB q8 WASM, Apache-2.0)
 * with zero weight duplication and isolated lifecycle from Stage 1.
 */
export class SiblingBertPiiClient {
  constructor({ workerFactory = null } = {}) {
    this._workerUrl = BERT_PII_WORKER_URL;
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
      ? this._workerFactory(this._workerUrl)
      : new Worker(this._workerUrl, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "BERT-Small PII worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("BERT-Small PII worker sent an unreadable message"));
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
    const waiters = this._loadWaiters.splice(0);
    for (const w of waiters) w.reject(err);

    if (this._inFlight) {
      const cur = this._inFlight;
      this._inFlight = null;
      this._pending.delete(cur.id);
      cur.reject(err);
    }
    const queued = this._queue.splice(0);
    for (const q of queued) q.reject(err);

    for (const [, p] of this._pending) p.reject(err);
    this._pending.clear();
  }

  _pump() {
    if (this._inFlight || !this._queue.length || !this.worker || !this.ready) return;
    const next = this._queue.shift();
    this._inFlight = next;
    this._pending.set(next.id, next);
    this.worker.postMessage(next.payload);
  }

  _onMessage(msg) {
    if (!msg || typeof msg !== "object") return;
    if (msg.type === "progress") {
      this.onProgress?.(msg.p);
      return;
    }
    if (msg.type === "ready") {
      this.ready = true;
      this._loading = false;
      this.device = msg.device || "wasm";
      this.dtype = msg.dtype || STAGE2_DTYPE;
      this.sizeMB = msg.sizeMB ?? STAGE2_SIZE_MB;
      const info = {
        device: this.device,
        dtype: this.dtype,
        sizeMB: this.sizeMB,
        numLabels: msg.numLabels ?? 49,
      };
      const waiters = this._loadWaiters.splice(0);
      for (const w of waiters) w.resolve(info);
      this._pump();
      return;
    }
    if (msg.type === "result") {
      if (msg.id == null) return;
      const job = this._pending.get(msg.id);
      if (!job) return;
      this._pending.delete(msg.id);
      if (this._inFlight?.id === msg.id) this._inFlight = null;
      job.resolve(msg);
      this._pump();
      return;
    }
    if (msg.type === "error") {
      const err = new Error(msg.message || "BERT-Small PII worker error");
      if (msg.id != null && this._pending.has(msg.id)) {
        const job = this._pending.get(msg.id);
        this._pending.delete(msg.id);
        if (this._inFlight?.id === msg.id) this._inFlight = null;
        job.reject(err);
        this._pump();
      } else if (!this.ready || this._loadWaiters.length > 0) {
        this._teardownWorker(err);
      } else if (this._inFlight) {
        const cur = this._inFlight;
        this._inFlight = null;
        this._pending.delete(cur.id);
        cur.reject(err);
        this._pump();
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
        numLabels: 49,
      });
    }
    const worker = this._ensureWorker();
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (!this._loading) {
        this._loading = true;
        worker.postMessage({ type: "load" });
      }
    });
  }

  analyze(text, { minScore = 0.5 } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("BERT-Small PII model is not initialized yet."));
    }
    const id = ++this._id;
    const payload = { type: "analyze", id, text: String(text ?? ""), minScore };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, resolve, reject });
      this._pump();
    });
  }

  dispose(reason = "BERT-Small PII released from memory") {
    this._teardownWorker(makeDisposedError(reason), { sendDispose: true });
  }
}

// ── 3. Pure-DOM Helpers (Zero Raw HTML String Injection) ─────────────────────

export function el(tag, props = {}, children = []) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(props || {})) {
    if (v === undefined || v === null) continue;
    if (k === "class" || k === "className") {
      node.className = String(v);
    } else if (k === "textContent") {
      node.textContent = String(v);
    } else if (k === "dataset" && typeof v === "object") {
      for (const [dk, dv] of Object.entries(v)) {
        if (dv !== undefined && dv !== null) node.dataset[dk] = String(dv);
      }
    } else if (k === "style" && typeof v === "object") {
      for (const [sk, sv] of Object.entries(v)) {
        if (sv !== undefined && sv !== null) node.style[sk] = String(sv);
      }
    } else if (k in node && k !== "list" && k !== "form" && k !== "type") {
      try {
        node[k] = v;
      } catch {
        node.setAttribute(k, String(v));
      }
    } else {
      node.setAttribute(k, String(v));
    }
  }
  const list = Array.isArray(children) ? children : [children];
  for (const child of list) {
    if (child === undefined || child === null || child === false) continue;
    node.append(typeof child === "string" || typeof child === "number" ? document.createTextNode(String(child)) : child);
  }
  return node;
}

export function fmtPct(prob, decimals = 1) {
  const n = Number(prob);
  if (!Number.isFinite(n)) return "–";
  return `${(n * 100).toFixed(decimals)}%`;
}

export function fmtSignedPct(deltaProb, decimals = 1) {
  const n = Number(deltaProb);
  if (!Number.isFinite(n)) return "–";
  const pp = n * 100;
  const sign = pp > 0.005 ? "+" : "";
  return `${sign}${pp.toFixed(decimals)} pp`;
}

export function fmtLogit(z, decimals = 2) {
  const n = Number(z);
  if (!Number.isFinite(n)) return "–";
  const sign = n >= 0 ? "+" : "";
  return `${sign}${n.toFixed(decimals)}`;
}

// ── 4. Top-K Softmax + Raw Logit Probability Bars ────────────────────────────

export function renderProbBars(container, predictions, { emptyText = "Run inference to inspect 66-class probabilities." } = {}) {
  const list = Array.isArray(predictions) ? predictions : [];
  if (!list.length) {
    container.replaceChildren(el("p", { class: "ta-empty", textContent: emptyText }));
    return;
  }

  const rows = list.map((item, rank) => {
    const info = mapFirefoxLabelToWhatwg(item.label);
    const pct = Math.max(0, Math.min(100, (Number(item.score) || 0) * 100));
    const isTop = rank === 0;
    const toneClass = isTop ? (item.label === "other" ? "tone-muted" : "tone-accent") : "tone-sub";

    return el("div", { class: `ta-score-row${isTop ? " is-top" : ""}` }, [
      el("div", { class: "ta-score-head" }, [
        el("span", { class: "ta-score-label" }, [
          el("span", { class: "ta-rank-num", textContent: `#${rank + 1}` }),
          el("code", { textContent: item.label }),
          info.whatwgToken && info.whatwgToken !== item.label
            ? el("span", { class: "ta-whatwg-hint", textContent: `→ ${info.whatwgToken}` })
            : null,
        ]),
        el("span", { class: "ta-score-vals" }, [
          el("span", { class: "ta-logit-val", textContent: `z = ${fmtLogit(item.logit)}` }),
          el("strong", { textContent: fmtPct(item.score) }),
        ]),
      ]),
      el("div", { class: "ta-bar-track", role: "presentation" }, [
        el("div", {
          class: `ta-bar-fill ${toneClass}`,
          style: { width: `${Math.max(1.5, pct).toFixed(1)}%` },
        }),
      ]),
    ]);
  });

  container.replaceChildren(...rows);
}

// ── 5. HiDPI Canvas 2D 66-Class Raw Logit Visualizer (Zero Raw Hex) ──────────

export function renderLogitChart(canvas, allScores) {
  if (!canvas || typeof canvas.getContext !== "function") return;
  const scores = Array.isArray(allScores) ? allScores : [];
  const rect = canvas.getBoundingClientRect();
  const cssWidth = Math.max(260, Math.round(rect.width || 480));
  const cssHeight = Math.max(170, Math.round(rect.height || 190));
  const dpr = Math.min(2, window.devicePixelRatio || 1);

  canvas.width = Math.round(cssWidth * dpr);
  canvas.height = Math.round(cssHeight * dpr);

  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  const styles = getComputedStyle(document.documentElement);
  const bg = styles.getPropertyValue("--bg-raised").trim() || "Canvas";
  const border = styles.getPropertyValue("--border").trim() || "GrayText";
  const muted = styles.getPropertyValue("--muted").trim() || "GrayText";
  const ink = styles.getPropertyValue("--color").trim() || "CanvasText";
  const accent = styles.getPropertyValue("--accent").trim() || "Highlight";
  const good = styles.getPropertyValue("--good").trim() || accent;
  const warn = styles.getPropertyValue("--warn").trim() || accent;

  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, cssWidth, cssHeight);

  if (!scores.length) {
    ctx.fillStyle = muted;
    ctx.font = "12px system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("Classify a form field to plot all 66 raw logits.", cssWidth / 2, cssHeight / 2);
    return;
  }

  const padL = 38;
  const padR = 12;
  const padT = 16;
  const padB = 26;
  const plotW = Math.max(100, cssWidth - padL - padR);
  const plotH = Math.max(60, cssHeight - padT - padB);

  let minZ = -4;
  let maxZ = 12;
  for (const s of scores) {
    if (s.logit < minZ) minZ = Math.floor(s.logit - 1);
    if (s.logit > maxZ) maxZ = Math.ceil(s.logit + 1);
  }
  const range = Math.max(1, maxZ - minZ);
  const yOf = (z) => padT + ((maxZ - z) / range) * plotH;
  const zeroY = yOf(0);

  // Horizontal reference gridlines
  ctx.strokeStyle = border;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(padL, zeroY);
  ctx.lineTo(padL + plotW, zeroY);
  ctx.stroke();

  // Y-axis ticks
  ctx.fillStyle = muted;
  ctx.font = "10px ui-monospace, monospace";
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (const tick of [maxZ, 0, minZ]) {
    const ty = yOf(tick);
    ctx.fillText(tick > 0 ? `+${tick}` : String(tick), padL - 6, ty);
  }

  // Find top-1 and top-2 indices (excluding slot 0)
  const ranked = [...scores].filter((s) => !s.isSlot0).sort((a, b) => b.logit - a.logit);
  const top1Idx = ranked[0]?.index ?? -1;
  const top2Idx = ranked[1]?.index ?? -1;

  const barStep = plotW / scores.length;
  const barW = Math.max(2, barStep - 1.5);

  for (let i = 0; i < scores.length; i++) {
    const s = scores[i];
    const x = padL + i * barStep + 0.5;
    const y = yOf(s.logit);
    const h = Math.max(1, Math.abs(zeroY - y));
    const topY = Math.min(y, zeroY);

    if (s.index === top1Idx) {
      ctx.fillStyle = accent;
    } else if (s.index === top2Idx) {
      ctx.fillStyle = good;
    } else if (s.isSlot0) {
      ctx.fillStyle = warn;
    } else {
      ctx.fillStyle = border;
    }
    ctx.fillRect(x, topY, barW, h);
  }

  // Bottom legend & top-1 annotation
  ctx.fillStyle = muted;
  ctx.font = "10px ui-monospace, monospace";
  ctx.textAlign = "left";
  ctx.textBaseline = "alphabetic";
  ctx.fillText("idx 0 (pad) · 1..65 Mozilla autofill classes", padL, cssHeight - 8);

  if (ranked[0]) {
    ctx.fillStyle = ink;
    ctx.textAlign = "right";
    ctx.fillText(
      `#1 [${ranked[0].index}] ${ranked[0].label} (${fmtLogit(ranked[0].logit)})`,
      cssWidth - padR,
      cssHeight - 8,
    );
  }
}

// ── 6. WordPiece Token Ribbon ────────────────────────────────────────────────

export function renderTokenRibbon(container, tokens, { maxVisible = 64 } = {}) {
  const list = Array.isArray(tokens) ? tokens : [];
  if (!list.length) {
    container.replaceChildren(
      el("p", { class: "ta-empty", textContent: "Classify a field signature to inspect WordPiece tokens." }),
    );
    return;
  }

  const shown = list.slice(0, maxVisible);
  const nodes = shown.map((tok, i) => {
    const isSpecial = tok === "[CLS]" || tok === "[SEP]" || tok === "[PAD]" || tok === "[UNK]";
    const isSubword = tok.startsWith("##");
    const isContext = tok.startsWith("bb") || tok.startsWith("aa") || tok === "a" || tok === "c";
    const cls = isSpecial
      ? "ta-tok is-special"
      : isSubword
        ? "ta-tok is-subword"
        : isContext
          ? "ta-tok is-ctx"
          : "ta-tok";
    return el("span", { class: cls, title: `Token #${i}: ${tok}`, textContent: tok });
  });

  if (list.length > maxVisible) {
    nodes.push(el("span", { class: "ta-tok is-special", textContent: `+${list.length - maxVisible} more` }));
  }

  container.replaceChildren(...nodes);
}

// ── 7. Pure-DOM PII Span Highlighter (Multi-Model Stage 2) ───────────────────

export function renderPiiHighlightedValue(container, text, spans) {
  const src = String(text || "");
  const list = Array.isArray(spans)
    ? [...spans]
        .filter((s) => Number.isFinite(s.start) && Number.isFinite(s.end) && s.end > s.start)
        .sort((a, b) => a.start - b.start)
    : [];

  if (!src) {
    container.replaceChildren(el("span", { class: "muted", textContent: "(empty)" }));
    return;
  }

  if (!list.length) {
    container.replaceChildren(document.createTextNode(src));
    return;
  }

  const frag = document.createDocumentFragment();
  let cursor = 0;
  for (const sp of list) {
    const start = Math.max(cursor, Math.min(src.length, sp.start));
    const end = Math.max(start, Math.min(src.length, sp.end));
    if (start > cursor) {
      frag.append(document.createTextNode(src.slice(cursor, start)));
    }
    if (end > start) {
      const mark = el("mark", { class: "ta-pii-mark", title: `${sp.type} (${fmtPct(sp.score)})` }, [
        document.createTextNode(src.slice(start, end)),
        el("span", { class: "ta-pii-tag", textContent: sp.type }),
      ]);
      frag.append(mark);
      cursor = end;
    }
  }
  if (cursor < src.length) {
    frag.append(document.createTextNode(src.slice(cursor)));
  }
  container.replaceChildren(frag);
}

// ── 8. Safe File Validation, Drag-and-Drop, Clipboard & Blob Exports ─────────

const ALLOWED_TEXT_EXTS = new Set([".html", ".htm", ".txt", ".xml", ".xhtml", ".json"]);

export function validateTextUploadFile(file) {
  if (!file) return { ok: false, error: "No file selected." };
  const name = String(file.name || "upload");
  const lower = name.toLowerCase();
  const dotIdx = lower.lastIndexOf(".");
  const ext = dotIdx >= 0 ? lower.slice(dotIdx) : "";
  const mime = String(file.type || "").toLowerCase();

  if (file.size > 512_000) {
    return { ok: false, error: `File "${name}" exceeds 500 KB limit for in-browser form parsing.` };
  }

  const extOk = ALLOWED_TEXT_EXTS.has(ext);
  const mimeOk =
    mime.startsWith("text/") ||
    mime === "application/json" ||
    mime === "application/xhtml+xml" ||
    mime === "application/xml";

  if (!extOk && !mimeOk) {
    return {
      ok: false,
      error: `Unsupported file "${name}" (${ext || mime || "unknown type"}). Drop or choose an .html, .htm, or .txt form snippet.`,
    };
  }
  return { ok: true, error: null, name };
}

export async function readValidatedTextFile(file) {
  const check = validateTextUploadFile(file);
  if (!check.ok) throw new Error(check.error);
  const buf = await file.arrayBuffer();
  const bytes = new Uint8Array(buf);
  // Reject binary payloads containing NUL bytes even if renamed to .txt/.html.
  const scanLen = Math.min(bytes.length, 4096);
  for (let i = 0; i < scanLen; i++) {
    if (bytes[i] === 0) {
      throw new Error(`File "${file.name}" appears to be binary (NUL byte detected). Provide plain HTML or text.`);
    }
  }
  return new TextDecoder("utf-8").decode(bytes);
}

export function wireFileDropZone(zoneEl, inputEl, { onText, onError }) {
  if (!zoneEl || !inputEl) return;

  const handleFile = async (file) => {
    if (!file) return;
    try {
      const text = await readValidatedTextFile(file);
      onText?.(text, file.name);
    } catch (err) {
      onError?.(err instanceof Error ? err : new Error(String(err)));
    }
  };

  inputEl.addEventListener("change", () => {
    const file = inputEl.files?.[0];
    inputEl.value = "";
    if (file) handleFile(file);
  });

  zoneEl.addEventListener("dragenter", (e) => {
    e.preventDefault();
    zoneEl.classList.add("is-dragover");
  });
  zoneEl.addEventListener("dragover", (e) => {
    e.preventDefault();
    zoneEl.classList.add("is-dragover");
  });
  zoneEl.addEventListener("dragleave", (e) => {
    if (e.target === zoneEl) zoneEl.classList.remove("is-dragover");
  });
  zoneEl.addEventListener("drop", (e) => {
    e.preventDefault();
    zoneEl.classList.remove("is-dragover");
    const file = e.dataTransfer?.files?.[0];
    if (file) handleFile(file);
  });
}

const pendingBlobUrls = new Set();

export function triggerBlobDownload(filename, content, mimeType = "text/plain;charset=utf-8") {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  pendingBlobUrls.add(url);
  const a = el("a", { href: url, download: filename, style: { display: "none" } });
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => {
    URL.revokeObjectURL(url);
    pendingBlobUrls.delete(url);
  }, 5000);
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

export async function copyToClipboard(text) {
  if (navigator.clipboard?.writeText) {
    await navigator.clipboard.writeText(String(text ?? ""));
    return true;
  }
  return false;
}
