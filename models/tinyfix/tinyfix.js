// Shared front-end controller, lifecycle-safe Web Worker clients (TinyFix Stage 1 +
// reused DistilBERT SST-2 Stage 2), XSS-safe <del>/<ins> diff renderers (zero innerHTML),
// theme-aware Canvas 2D visualizations (zero raw hex), and cooperative scheduling helpers
// for the 5-route models/tinyfix/ showcase.

import { applyFixesToText, DEFAULT_TINYFIX_MODE } from "./tinyfix-core.mjs";

const TINYFIX_WORKER_URL = new URL("./worker.js", import.meta.url);
const SST2_WORKER_URL = new URL("../distilbert-base-uncased-finetuned-sst-2-english/worker.js", import.meta.url);

/**
 * Cooperative main-thread yield following modern-web-guidance (break-up-long-tasks):
 * uses scheduler.yield() where available with a clean setTimeout(0) fallback.
 */
export async function yieldToMain() {
  if (
    typeof globalThis !== "undefined" &&
    "scheduler" in globalThis &&
    "yield" in globalThis.scheduler
  ) {
    await globalThis.scheduler.yield();
    return;
  }
  await new Promise((resolve) => setTimeout(resolve, 0));
}

export function isCancelledError(err) {
  return Boolean(err?.cancelled || err?.cancelledByEpoch || err?.isDisposed);
}

/**
 * Lifecycle-safe FIFO client for ./worker.js (paperweight/tinyfix, 3.55 MB quint8 CPU WASM).
 * Enforces coalesced load(), worker-identity guards, fatal-error teardown, and clean dispose().
 */
export class TinyFixEngine {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this._loading = false;
    this.device = "wasm";
    this.dtype = "quint8";
    this.vocabCount = 20000;
    this.wordsCount = 80000;
    this.mixupCount = 160;
    this.onProgress = null;
    this._loadWaiters = [];
    this._pending = new Map();
    this._queue = [];
    this._inFlight = null;
    this._id = 0;
  }

  _ensureWorker() {
    if (this.worker) return this.worker;
    const worker = this._workerFactory
      ? this._workerFactory(TINYFIX_WORKER_URL)
      : new Worker(TINYFIX_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "TinyFix worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("TinyFix worker message deserialization failed"));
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
          // Ignore teardown message error
        }
      }
      try {
        w.terminate();
      } catch {
        // Ignore terminate error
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
      this.dtype = msg.dtype || "quint8";
      this.vocabCount = msg.vocabCount ?? this.vocabCount;
      this.wordsCount = msg.wordsCount ?? this.wordsCount;
      this.mixupCount = msg.mixupCount ?? this.mixupCount;
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      for (const w of waiters) w.resolve(this);
      this._pumpQueue();
    } else if (msg.type === "result" || msg.type === "probe-result") {
      if (msg.id != null) {
        const p = this._pending.get(msg.id);
        if (!p) return;
        this._pending.delete(msg.id);
        if (this._inFlight === msg.id) this._inFlight = null;
        p.resolve(msg);
        this._pumpQueue();
      }
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "TinyFix worker error");
      if (msg.id != null) {
        const p = this._pending.get(msg.id);
        if (!p) return;
        this._pending.delete(msg.id);
        if (this._inFlight === msg.id) this._inFlight = null;
        p.reject(err);
        this._pumpQueue();
      } else {
        this._teardownWorker(err);
      }
    }
  }

  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) return Promise.resolve(this);
    const worker = this._ensureWorker();
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (!this._loading) {
        this._loading = true;
        worker.postMessage({ type: "load" });
      }
    });
  }

  _enqueue(payload) {
    if (!this.ready || !this.worker) {
      return Promise.reject(new Error("TinyFix model is not loaded yet"));
    }
    const id = ++this._id;
    return new Promise((resolve, reject) => {
      this._queue.push({ id, resolve, reject, payload: { ...payload, id } });
      this._pumpQueue();
    });
  }

  check(text, { mode = DEFAULT_TINYFIX_MODE } = {}) {
    return this._enqueue({
      type: "check",
      text: String(text ?? ""),
      mode: mode === "careful" ? "careful" : "eager",
    });
  }

  probeContext({ leftText = "", targetWord = "form", rightText = "", rightWindowLimit = 4 } = {}) {
    return this._enqueue({
      type: "probe-context",
      leftText: String(leftText ?? ""),
      targetWord: String(targetWord ?? ""),
      rightText: String(rightText ?? ""),
      rightWindowLimit: Number(rightWindowLimit ?? 4),
    });
  }

  dispose(reason = "TinyFix released from memory") {
    const err = new Error(reason);
    err.cancelled = true;
    this._teardownWorker(err, { sendDispose: true });
  }
}

/**
 * Lifecycle-safe FIFO Stage 2 client reusing already-built
 * ../distilbert-base-uncased-finetuned-sst-2-english/worker.js
 * (Xenova/distilbert-base-uncased-finetuned-sst-2-english, 68.29 MB q8 WASM, Apache-2.0)
 * with zero edits to that model directory and clean worker termination on Release.
 */
export class Sst2StageClient {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this._loading = false;
    this.device = "wasm";
    this.dtype = "q8";
    this.onProgress = null;
    this._loadWaiters = [];
    this._pending = new Map();
    this._queue = [];
    this._inFlight = null;
    this._id = 0;
  }

  _ensureWorker() {
    if (this.worker) return this.worker;
    const worker = this._workerFactory
      ? this._workerFactory(SST2_WORKER_URL)
      : new Worker(SST2_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "DistilBERT SST-2 worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("DistilBERT SST-2 worker message deserialization failed"));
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
          // Ignore teardown message error
        }
      }
      try {
        w.terminate();
      } catch {
        // Ignore terminate error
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
      this.dtype = msg.dtype || "q8";
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      for (const w of waiters) w.resolve(this);
      this._pumpQueue();
    } else if (msg.type === "result" || msg.type === "batchResult") {
      if (msg.id != null) {
        const p = this._pending.get(msg.id);
        if (!p) return;
        this._pending.delete(msg.id);
        if (this._inFlight === msg.id) this._inFlight = null;
        const normItem = (item) => {
          if (!item || typeof item !== "object") return item;
          const pos = Number(item.byLabel?.POSITIVE ?? item.positive ?? 0.5);
          const neg = Number(item.byLabel?.NEGATIVE ?? item.negative ?? 0.5);
          return {
            ...item,
            label: item.topLabel || item.label || (pos >= neg ? "POSITIVE" : "NEGATIVE"),
            confidence: Number(item.topScore ?? item.confidence ?? Math.max(pos, neg)),
            positive: pos,
            negative: neg,
            margin: Number(item.logitMargin ?? item.margin ?? 0),
            signedMargin: Number(item.signedLogitMargin ?? item.signedMargin ?? 0),
          };
        };
        const out = msg.type === "batchResult"
          ? { ...msg, results: (msg.results || []).map(normItem) }
          : normItem(msg);
        p.resolve(out);
        this._pumpQueue();
      }
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "DistilBERT SST-2 worker error");
      if (msg.id != null) {
        const p = this._pending.get(msg.id);
        if (!p) return;
        this._pending.delete(msg.id);
        if (this._inFlight === msg.id) this._inFlight = null;
        p.reject(err);
        this._pumpQueue();
      } else {
        this._teardownWorker(err);
      }
    }
  }

  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) return Promise.resolve(this);
    const worker = this._ensureWorker();
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (!this._loading) {
        this._loading = true;
        worker.postMessage({ type: "load" });
      }
    });
  }

  _enqueue(payload) {
    if (!this.ready || !this.worker) {
      return Promise.reject(new Error("DistilBERT SST-2 Stage 2 model is not loaded yet"));
    }
    const id = ++this._id;
    return new Promise((resolve, reject) => {
      this._queue.push({ id, resolve, reject, payload: { ...payload, id } });
      this._pumpQueue();
    });
  }

  classify(text, { includeTokens = true, includeLogits = true } = {}) {
    return this._enqueue({
      type: "classify",
      text: String(text ?? ""),
      includeTokens,
      includeLogits,
    });
  }

  classifyBatch(items, { includeTokens = true, includeLogits = true } = {}) {
    return this._enqueue({
      type: "classifyBatch",
      items: (items || []).map((t) => (typeof t === "string" ? t : String(t?.text ?? ""))),
      includeTokens,
      includeLogits,
    });
  }

  dispose(reason = "DistilBERT SST-2 Stage 2 released") {
    const err = new Error(reason);
    err.cancelled = true;
    this._teardownWorker(err, { sendDispose: true });
  }
}

// ── XSS-Safe DOM Builders (strictly zero innerHTML) ──────────────────────────

export function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null || v === false) continue;
    if (k === "className") node.className = String(v);
    else if (k === "textContent") node.textContent = String(v);
    else if (k === "value") node.value = String(v);
    else if (k === "disabled") node.disabled = Boolean(v);
    else if (k === "hidden") node.hidden = Boolean(v);
    else if (k === "dataset" && typeof v === "object") {
      for (const [dk, dv] of Object.entries(v)) {
        if (dv != null) node.dataset[dk] = String(dv);
      }
    } else if (k.startsWith("on") && typeof v === "function") {
      node.addEventListener(k.slice(2).toLowerCase(), v);
    } else {
      node.setAttribute(k, v === true ? "" : String(v));
    }
  }
  for (const child of children.flat()) {
    if (child == null || child === false) continue;
    node.append(typeof child === "string" ? document.createTextNode(child) : child);
  }
  return node;
}

/**
 * Renders inline <del>/<ins> diff segments cleanly using real semantic HTML elements (zero innerHTML).
 */
export function renderInlineDiff(container, sourceText, appliedFixes = []) {
  const { cleanedText, segments } = applyFixesToText(sourceText, appliedFixes);
  const frag = document.createDocumentFragment();
  for (const seg of segments) {
    if (seg.kind === "plain") {
      frag.append(document.createTextNode(seg.text));
    } else {
      const pair = el(
        "span",
        {
          className: "tf-edit-pair",
          title: `${seg.fix?.kind || "edit"} · conf ${fmtPct(seg.fix?.confidence ?? 0)}`,
        },
        el("del", { className: "tf-del", textContent: seg.original }),
        el("span", { className: "tf-arrow", "aria-hidden": "true", textContent: "→" }),
        el("ins", { className: "tf-ins", textContent: seg.replacement }),
      );
      frag.append(pair);
    }
  }
  container.replaceChildren(frag);
  return cleanedText;
}

/**
 * Renders ranked GRU lexicon candidate probability/margin bars (zero innerHTML).
 */
export function renderCandidateBars(container, candidates = []) {
  if (!candidates || candidates.length === 0) {
    container.replaceChildren(
      el("p", { className: "muted", textContent: "No lexicon candidates scored for this selection." }),
    );
    return;
  }
  const frag = document.createDocumentFragment();
  for (const cand of candidates) {
    const pct = Math.max(2, Math.round((Number(cand.prob) || 0) * 100));
    const fill = el("div", { className: "tf-cand-bar-fill" });
    fill.style.width = `${pct}%`;

    const wordBadge = el(
      "span",
      {},
      el("strong", { textContent: cand.word }),
      cand.isTyped ? el("span", { className: "muted", textContent: " (typed)" }) : null,
      cand.winsTop1 ? el("span", { className: "tf-badge is-good", textContent: "TOP-1" }) : null,
      cand.isKnownMixup ? el("span", { className: "tf-badge is-accent", textContent: "MIXUP" }) : null,
    );

    const logitStr = Number.isFinite(cand.logit) ? `z=${cand.logit.toFixed(2)}` : "rule";
    const marginStr = Number.isFinite(cand.margin) ? `Δ${fmtSigned(cand.margin, 2)}` : "";
    const costStr = Number.isFinite(cand.cost) ? `cost ${cand.cost.toFixed(1)}` : "";
    const metaText = [fmtPct(cand.prob ?? 0), logitStr, marginStr, costStr].filter(Boolean).join(" · ");

    const rowClass = [
      "tf-cand-row",
      cand.winsTop1 ? "is-winner" : "",
      cand.isTyped ? "is-typed" : "",
    ]
      .filter(Boolean)
      .join(" ");

    frag.append(
      el(
        "div",
        { className: rowClass },
        wordBadge,
        el("div", { className: "tf-cand-bar-track" }, fill),
        el("span", { className: "muted", textContent: metaText }),
      ),
    );
  }
  container.replaceChildren(frag);
}

/**
 * Renders GRU context-window or DistilBERT WordPiece tokens as accessible chips.
 */
export function renderTokenChips(container, tokens = [], { mode = "gru" } = {}) {
  if (!tokens || tokens.length === 0) {
    container.replaceChildren(el("span", { className: "muted", textContent: "Empty window" }));
    return;
  }
  const frag = document.createDocumentFragment();
  for (const tok of tokens) {
    const label = String(tok.token ?? tok.text ?? "");
    const isPad = label === "<pad>" || label === "[PAD]";
    const isSpecial =
      tok.isSpecial || label === "<start>" || label === "<name>" || label === "<num>" || label === "<unk>";
    const isSubword = Boolean(tok.isSubword);
    const cls = [
      "tf-tok-chip",
      isPad ? "is-pad" : "",
      isSpecial ? "is-special" : "",
      mode === "wordpiece" && isSubword ? "is-subword" : "",
    ]
      .filter(Boolean)
      .join(" ");
    frag.append(
      el(
        "span",
        { className: cls },
        el("span", { textContent: label }),
        tok.id != null ? el("span", { className: "tf-tok-id", textContent: `#${tok.id}` }) : null,
      ),
    );
  }
  container.replaceChildren(frag);
}

// ── Theme-Aware Canvas 2D Visualizations (zero raw hex) ──────────────────────

function readThemePalette() {
  const cs = getComputedStyle(document.documentElement);
  const pick = (name, fallback) => cs.getPropertyValue(name).trim() || fallback;
  return {
    bg: pick("--bg-secondary", "Canvas"),
    surface: pick("--bg-raised", "Canvas"),
    ink: pick("--color", "CanvasText"),
    muted: pick("--muted", "GrayText"),
    border: pick("--border", "GrayText"),
    accent: pick("--accent", "Highlight"),
    good: pick("--good", "Highlight"),
    bad: pick("--bad", "Highlight"),
    warn: pick("--warn", "Highlight"),
    mono: pick("--font-mono", "ui-monospace, monospace"),
  };
}

export function bindThemeRedraw(drawFn) {
  if (typeof window === "undefined" || typeof window.matchMedia !== "function") return () => {};
  const mq = window.matchMedia("(prefers-color-scheme: dark)");
  const handler = () => drawFn();
  mq.addEventListener?.("change", handler);
  return () => mq.removeEventListener?.("change", handler);
}

/** Horizontal GRU candidate logit bar chart (Overview & Basics). */
export function drawCandidateLogitCanvas(canvas, candidates = [], title = "GRU candidate logits") {
  if (!canvas || typeof canvas.getContext !== "function") return;
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  const pal = readThemePalette();

  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = pal.bg;
  ctx.fillRect(0, 0, w, h);

  ctx.fillStyle = pal.muted;
  ctx.font = `600 11px ${pal.mono}`;
  ctx.textBaseline = "top";
  ctx.fillText(title, 12, 8);

  const list = (candidates || []).filter((c) => Number.isFinite(c.logit)).slice(0, 6);
  if (list.length === 0) {
    ctx.fillStyle = pal.muted;
    ctx.font = `12px ${pal.mono}`;
    ctx.fillText("Run TinyFix to plot live bidirectional GRU logits.", 12, 42);
    return;
  }

  let minVal = 0;
  let maxVal = 0;
  for (const c of list) {
    if (c.logit < minVal) minVal = c.logit;
    if (c.logit > maxVal) maxVal = c.logit;
  }
  const span = Math.max(1, maxVal - minVal);
  const labelW = 92;
  const rightPad = 56;
  const plotW = Math.max(60, w - labelW - rightPad);
  const zeroX = labelW + ((0 - minVal) / span) * plotW;

  const topY = 28;
  const rowH = Math.max(16, Math.floor((h - topY - 10) / list.length));

  // Zero baseline
  ctx.strokeStyle = pal.border;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(zeroX, topY - 2);
  ctx.lineTo(zeroX, h - 8);
  ctx.stroke();

  list.forEach((cand, idx) => {
    const y = topY + idx * rowH;
    const barH = Math.max(10, rowH - 6);
    const valX = labelW + ((cand.logit - minVal) / span) * plotW;
    const barX = Math.min(zeroX, valX);
    const barW = Math.max(3, Math.abs(valX - zeroX));

    ctx.fillStyle = cand.winsTop1 ? pal.good : cand.isTyped ? pal.warn : pal.accent;
    ctx.fillRect(barX, y + 2, barW, barH);

    ctx.fillStyle = pal.ink;
    ctx.font = `${cand.winsTop1 ? "700" : "500"} 11px ${pal.mono}`;
    ctx.textBaseline = "middle";
    const lbl = cand.isTyped ? `${cand.word}*` : cand.word;
    ctx.fillText(lbl.slice(0, 11), 10, y + 2 + barH / 2);

    ctx.fillStyle = pal.muted;
    ctx.font = `11px ${pal.mono}`;
    ctx.fillText(cand.logit.toFixed(2), w - rightPad + 6, y + 2 + barH / 2);
  });
}

/** Side-by-side Context A vs Context B candidate logit comparison chart (Basics). */
export function drawContextCompareCanvas(canvas, resA, resB) {
  if (!canvas || typeof canvas.getContext !== "function") return;
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  const pal = readThemePalette();

  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = pal.bg;
  ctx.fillRect(0, 0, w, h);

  if (!resA?.candidates?.length || !resB?.candidates?.length) {
    ctx.fillStyle = pal.muted;
    ctx.font = `12px ${pal.mono}`;
    ctx.fillText("Run Context A vs Context B probe to compare bidirectional GRU logits.", 12, 24);
    return;
  }

  const mapA = new Map(resA.candidates.map((c) => [c.word, c.logit]));
  const mapB = new Map(resB.candidates.map((c) => [c.word, c.logit]));
  const words = [...new Set([...resA.candidates.slice(0, 4).map((c) => c.word), ...resB.candidates.slice(0, 4).map((c) => c.word)])].slice(0, 5);

  let minV = 0;
  let maxV = 0;
  for (const word of words) {
    for (const v of [mapA.get(word) ?? 0, mapB.get(word) ?? 0]) {
      if (v < minV) minV = v;
      if (v > maxV) maxV = v;
    }
  }
  const span = Math.max(1, maxV - minV);
  const labelW = 86;
  const rightPad = 14;
  const plotW = Math.max(80, w - labelW - rightPad);
  const zeroX = labelW + ((0 - minV) / span) * plotW;

  // Legend
  ctx.font = `600 11px ${pal.mono}`;
  ctx.textBaseline = "top";
  ctx.fillStyle = pal.accent;
  ctx.fillRect(12, 10, 10, 10);
  ctx.fillStyle = pal.ink;
  ctx.fillText("Context A", 26, 9);
  ctx.fillStyle = pal.good;
  ctx.fillRect(114, 10, 10, 10);
  ctx.fillStyle = pal.ink;
  ctx.fillText("Context B", 128, 9);

  const topY = 30;
  const groupH = Math.max(24, Math.floor((h - topY - 8) / words.length));

  ctx.strokeStyle = pal.border;
  ctx.beginPath();
  ctx.moveTo(zeroX, topY - 2);
  ctx.lineTo(zeroX, h - 6);
  ctx.stroke();

  words.forEach((word, i) => {
    const y = topY + i * groupH;
    const vA = mapA.get(word) ?? 0;
    const vB = mapB.get(word) ?? 0;
    const xA = labelW + ((vA - minV) / span) * plotW;
    const xB = labelW + ((vB - minV) / span) * plotW;

    ctx.fillStyle = pal.ink;
    ctx.font = `600 11px ${pal.mono}`;
    ctx.textBaseline = "middle";
    ctx.fillText(word.slice(0, 10), 10, y + groupH / 2 - 2);

    ctx.fillStyle = pal.accent;
    ctx.fillRect(Math.min(zeroX, xA), y + 2, Math.max(3, Math.abs(xA - zeroX)), 8);
    ctx.fillStyle = pal.good;
    ctx.fillRect(Math.min(zeroX, xB), y + 12, Math.max(3, Math.abs(xB - zeroX)), 8);
  });
}

/** Per-bucket Recall / Protection bar chart (Wild Stress Matrix). */
export function drawStressMatrixCanvas(canvas, evals = []) {
  if (!canvas || typeof canvas.getContext !== "function") return;
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  const pal = readThemePalette();

  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = pal.bg;
  ctx.fillRect(0, 0, w, h);

  if (!evals || evals.length === 0) {
    ctx.fillStyle = pal.muted;
    ctx.font = `12px ${pal.mono}`;
    ctx.fillText("Run Stress Matrix to plot live recall & token-preservation scores.", 12, 26);
    return;
  }

  ctx.fillStyle = pal.muted;
  ctx.font = `600 11px ${pal.mono}`;
  ctx.textBaseline = "top";
  ctx.fillText("Bucket score (%) — recall on noise buckets / preservation on clean & code buckets", 12, 8);

  const shortLabel = (title) => {
    const clean = String(title || "").trim();
    if (clean.length <= 24) return clean;
    const cut = clean.slice(0, 23).replace(/\s+\S*$/, "").trimEnd();
    return `${cut || clean.slice(0, 22)}…`;
  };

  const labelW = 186;
  const rightPad = 56;
  const plotW = Math.max(80, w - labelW - rightPad);
  const topY = 28;
  const rowH = Math.max(20, Math.floor((h - topY - 10) / evals.length));

  evals.forEach((ev, idx) => {
    const y = topY + idx * rowH;
    const barH = Math.max(12, rowH - 8);
    const pct = ev.recallPct != null ? ev.recallPct : ev.protectedPreservedPct;
    const fillW = Math.max(3, (pct / 100) * plotW);

    ctx.fillStyle = pal.surface;
    ctx.fillRect(labelW, y + 2, plotW, barH);
    ctx.fillStyle = ev.verdict === "Pass" ? pal.good : ev.verdict === "Partial recall" ? pal.warn : pal.bad;
    ctx.fillRect(labelW, y + 2, fillW, barH);

    ctx.fillStyle = pal.ink;
    ctx.font = `500 11px ${pal.mono}`;
    ctx.textBaseline = "middle";
    ctx.fillText(shortLabel(ev.title), 10, y + 2 + barH / 2);

    ctx.fillStyle = pal.muted;
    ctx.fillText(`${pct.toFixed(0)}%`, labelW + plotW + 8, y + 2 + barH / 2);
  });
}

/** Before vs After TinyFix sentiment & WordPiece subword bar chart (Multi-model). */
export function drawSentimentDeltaCanvas(canvas, beforeRes, afterRes) {
  if (!canvas || typeof canvas.getContext !== "function") return;
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  const pal = readThemePalette();

  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = pal.bg;
  ctx.fillRect(0, 0, w, h);

  if (!beforeRes || !afterRes) {
    ctx.fillStyle = pal.muted;
    ctx.font = `12px ${pal.mono}`;
    ctx.fillText("Run both stages to compare DistilBERT SST-2 scores Before vs After TinyFix.", 12, 24);
    return;
  }

  const rows = [
    { label: "Before P(POS)", val: Number(beforeRes.positive ?? 0), color: pal.warn },
    { label: "After P(POS)", val: Number(afterRes.positive ?? 0), color: pal.good },
    { label: "Before P(NEG)", val: Number(beforeRes.negative ?? 0), color: pal.muted },
    { label: "After P(NEG)", val: Number(afterRes.negative ?? 0), color: pal.accent },
  ];

  const labelW = 114;
  const rightPad = 56;
  const plotW = Math.max(80, w - labelW - rightPad);
  const topY = 14;
  const rowH = Math.max(20, Math.floor((h - topY - 10) / rows.length));

  rows.forEach((r, idx) => {
    const y = topY + idx * rowH;
    const barH = Math.max(12, rowH - 8);
    ctx.fillStyle = pal.surface;
    ctx.fillRect(labelW, y + 2, plotW, barH);
    ctx.fillStyle = r.color;
    ctx.fillRect(labelW, y + 2, Math.max(3, r.val * plotW), barH);

    ctx.fillStyle = pal.ink;
    ctx.font = `600 11px ${pal.mono}`;
    ctx.textBaseline = "middle";
    ctx.fillText(r.label, 10, y + 2 + barH / 2);

    ctx.fillStyle = pal.muted;
    ctx.fillText(`${(r.val * 100).toFixed(1)}%`, labelW + plotW + 8, y + 2 + barH / 2);
  });
}

// ── Formatting & Tracked Blob Export Utilities ───────────────────────────────

export function fmtPct(v) {
  return `${(Number(v || 0) * 100).toFixed(1)}%`;
}

export function fmtSigned(v, digits = 2) {
  const n = Number(v || 0);
  return `${n >= 0 ? "+" : ""}${n.toFixed(digits)}`;
}

const activeObjectUrls = new Set();

export function revokeTrackedUrls() {
  for (const url of activeObjectUrls) {
    try {
      URL.revokeObjectURL(url);
    } catch {
      // Ignore already-revoked URL
    }
  }
  activeObjectUrls.clear();
}

export function triggerTextDownload(filename, content, mimeType = "text/plain;charset=utf-8") {
  const blob = new Blob([String(content ?? "")], { type: mimeType });
  const url = URL.createObjectURL(blob);
  activeObjectUrls.add(url);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => {
    if (activeObjectUrls.has(url)) {
      URL.revokeObjectURL(url);
      activeObjectUrls.delete(url);
    }
  }, 5000);
}
