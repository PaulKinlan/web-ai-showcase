// Shared front-end controller, lifecycle-safe Web Worker clients (Pythia-70M Stage 1 +
// reused BERT-NER Stage 2), theme-aware Canvas 2D visualizations, and XSS-safe DOM helpers
// (zero innerHTML, zero raw hex) for the 5-route pythia-70m-deduped showcase.

import { ARCHITECTURE, ENTITY_LABELS } from "./pythia-core.mjs";

const PYTHIA_WORKER_URL = new URL("./worker.js", import.meta.url);
const BERT_NER_WORKER_URL = new URL("../bert-ner/worker.js", import.meta.url);

/**
 * Cooperative main-thread yield following modern-web-guidance (break-up-long-tasks):
 * uses scheduler.yield() where available with a clean setTimeout(0) fallback.
 */
export async function yieldToMain() {
  if (
    typeof globalThis !== "undefined" && "scheduler" in globalThis &&
    "yield" in globalThis.scheduler
  ) {
    await globalThis.scheduler.yield();
    return;
  }
  await new Promise((resolve) => setTimeout(resolve, 0));
}

/**
 * Lifecycle-safe FIFO client for ./worker.js (Xenova/pythia-70m-deduped, 73.6 MB q8 WASM).
 * Enforces coalesced load(), worker-identity guards, fatal error teardown so Retry spawns a clean
 * worker, streaming token callbacks, responsive mid-stream cancel(), and clean dispose().
 */
export class PythiaEngine {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this._loading = false;
    this.device = "wasm";
    this.dtype = "q8";
    this.vocabSize = ARCHITECTURE.vocabSize;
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
      ? this._workerFactory(PYTHIA_WORKER_URL)
      : new Worker(PYTHIA_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "Pythia-70M worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("Pythia-70M worker message deserialization failed"));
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
    if (!msg || typeof msg !== "object") return;
    if (msg.type === "progress") {
      this.onProgress?.(msg.p);
    } else if (msg.type === "ready") {
      this.ready = true;
      this._loading = false;
      this.device = msg.device || "wasm";
      this.dtype = msg.dtype || "q8";
      this.vocabSize = msg.vocabSize || ARCHITECTURE.vocabSize;
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      for (const w of waiters) w.resolve(this);
      this._pumpQueue();
    } else if (msg.type === "token") {
      const p = msg.id != null ? this._pending.get(msg.id) : null;
      p?.onToken?.(msg);
    } else if (
      msg.type === "done" ||
      msg.type === "tokenize-result" ||
      msg.type === "topk-result"
    ) {
      if (msg.id != null) {
        const p = this._pending.get(msg.id);
        if (!p) return;
        this._pending.delete(msg.id);
        if (this._inFlight === msg.id) this._inFlight = null;
        p.resolve(msg);
        this._pumpQueue();
      }
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "Pythia-70M worker error");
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
        worker.postMessage({ type: "load", id: ++this._id });
      }
    });
  }

  _enqueue(payload, onToken = null) {
    if (!this.ready || !this.worker) {
      return Promise.reject(new Error("Pythia-70M model is not loaded yet"));
    }
    const id = ++this._id;
    return new Promise((resolve, reject) => {
      this._queue.push({
        id,
        resolve,
        reject,
        onToken,
        payload: { ...payload, id },
      });
      this._pumpQueue();
    });
  }

  tokenize(text) {
    return this._enqueue({ type: "tokenize", text: String(text ?? "") });
  }

  generate(prompt, opts = {}, onToken = null) {
    return this._enqueue(
      { type: "generate", prompt: String(prompt ?? ""), opts },
      onToken,
    );
  }

  inspectNextToken(prompt, opts = {}) {
    return this._enqueue({
      type: "inspectNextToken",
      prompt: String(prompt ?? ""),
      opts,
    });
  }

  cancel() {
    if (!this.worker) return;
    try {
      this.worker.postMessage({ type: "cancel" });
    } catch { /* ignore */ }
  }

  dispose(reason = "Pythia-70M model released") {
    const err = new Error(reason);
    err.cancelled = true;
    this._teardownWorker(err, { sendDispose: true });
  }
}

/**
 * Lifecycle-safe FIFO Stage 2 client reusing already-built ../bert-ner/worker.js
 * (Xenova/bert-base-NER, 110 MB q8 WASM, MIT, CoNLL-2003 PER/ORG/LOC/MISC)
 * with zero edits to models/bert-ner/ and clean worker termination on Release.
 */
export class BertNerStageClient {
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
      ? this._workerFactory(BERT_NER_WORKER_URL)
      : new Worker(BERT_NER_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "BERT-NER Stage 2 worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("BERT-NER Stage 2 worker message deserialization failed"));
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
    } else if (msg.type === "ner" || msg.type === "nerMany") {
      if (msg.id != null) {
        const p = this._pending.get(msg.id);
        if (!p) return;
        this._pending.delete(msg.id);
        if (this._inFlight === msg.id) this._inFlight = null;
        p.resolve(msg);
        this._pumpQueue();
      }
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "BERT-NER Stage 2 worker error");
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
      return Promise.reject(new Error("BERT-NER Stage 2 model is not loaded yet"));
    }
    const id = ++this._id;
    return new Promise((resolve, reject) => {
      this._queue.push({ id, resolve, reject, payload: { ...payload, id } });
      this._pumpQueue();
    });
  }

  ner(text) {
    return this._enqueue({ type: "ner", text: String(text ?? "") });
  }

  nerMany(texts) {
    return this._enqueue({ type: "nerMany", texts: (texts || []).map((t) => String(t ?? "")) });
  }

  dispose(reason = "BERT-NER Stage 2 model released") {
    const err = new Error(reason);
    err.cancelled = true;
    this._teardownWorker(err);
  }
}

/**
 * Safe DOM element builder (strictly zero innerHTML).
 */
export function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null || v === false) continue;
    if (k === "className") node.className = String(v);
    else if (k === "textContent") node.textContent = String(v);
    else if (k === "value") node.value = String(v);
    else if (k === "disabled") node.disabled = Boolean(v);
    else if (k === "hidden") node.hidden = Boolean(v);
    else if (k === "checked") node.checked = Boolean(v);
    else if (k.startsWith("on") && typeof v === "function") {
      node.addEventListener(k.slice(2).toLowerCase(), v);
    } else if (k === "dataset" && typeof v === "object") {
      for (const [dk, dv] of Object.entries(v)) {
        if (dv != null) node.dataset[dk] = String(dv);
      }
    } else {
      node.setAttribute(k, v === true ? "" : String(v));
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

export function fmtPct(ratio) {
  const n = Number(ratio);
  if (!Number.isFinite(n)) return "–";
  return `${(n * 100).toFixed(1)}%`;
}

/**
 * Render clickable BPE token chips with token IDs, prompt/generated origin tags, and detail callback.
 */
export async function renderTokenChips(
  container,
  pieces = [],
  { onSelect = null, maxChips = 180 } = {},
) {
  const frag = document.createDocumentFragment();
  const capped = pieces.slice(0, maxChips);
  let deadline = performance.now() + 32;

  for (let i = 0; i < capped.length; i++) {
    const piece = capped[i];
    const origin = piece.origin || "prompt";
    const btn = el(
      "button",
      {
        type: "button",
        className: `py-tok-btn is-${origin}${piece.isSpecial ? " is-special" : ""}`,
        "aria-pressed": "false",
        "aria-label": `Token ${
          i + 1
        }: ${piece.display}, ID ${piece.id}, ${piece.bytes} bytes, ${origin}`,
        onClick: () => {
          for (const sib of container.querySelectorAll(".py-tok-btn")) {
            sib.setAttribute("aria-pressed", "false");
          }
          btn.setAttribute("aria-pressed", "true");
          onSelect?.(piece, i);
        },
      },
      el("span", { className: "py-tok-piece", textContent: piece.display }),
      el("span", { className: "py-tok-id", textContent: `#${piece.id}` }),
    );
    frag.append(btn);
    if (performance.now() >= deadline) {
      await yieldToMain();
      deadline = performance.now() + 32;
    }
  }

  if (pieces.length > maxChips) {
    frag.append(
      el("span", {
        className: "muted py-tok-more",
        textContent: `+${pieces.length - maxChips} more tokens`,
      }),
    );
  }
  container.replaceChildren(frag);
}

/**
 * Render ranked next-token probability bars from computeTopKFromLogits().
 */
export function renderTopKBars(container, tokens = []) {
  if (!tokens.length) {
    container.replaceChildren(
      el("p", {
        className: "muted",
        textContent: "Run generation or Inspect Next-Token to view 50,304-vocab probabilities.",
      }),
    );
    return;
  }
  const rows = tokens.map((tok) => {
    const pct = Math.max(0, Math.min(100, tok.prob * 100));
    return el(
      "div",
      { className: "py-topk-row" },
      el("span", {
        className: "py-topk-tok",
        title: `ID #${tok.id} · logit ${tok.logit}`,
        textContent: `${tok.display} (#${tok.id})`,
      }),
      el(
        "span",
        { className: "py-topk-track", "aria-hidden": "true" },
        el("span", {
          className: "py-topk-bar",
          style: `inline-size:${Math.max(1.5, pct).toFixed(1)}%`,
        }),
      ),
      el("span", { className: "py-topk-pct", textContent: `${pct.toFixed(1)}%` }),
    );
  });
  container.replaceChildren(...rows);
}

/**
 * Render prompt + generated continuation with accessible Grounded vs Newly Invented entity marks.
 */
export function renderAuditedText(container, prompt = "", generated = "", audit = null) {
  const fullText = String(prompt ?? "") + String(generated ?? "");
  const boundary = String(prompt ?? "").length;
  const spans = (audit?.fullEntities || [])
    .filter((s) => s.start != null && s.end != null && s.end > s.start)
    .sort((a, b) => a.start - b.start);

  const frag = document.createDocumentFragment();

  const appendPlainRange = (from, to) => {
    if (to <= from) return;
    if (from < boundary && to > boundary) {
      frag.append(
        el("span", {
          className: "py-audit-prompt-text",
          textContent: fullText.slice(from, boundary),
        }),
        el("span", { className: "py-audit-gen-text", textContent: fullText.slice(boundary, to) }),
      );
    } else if (to <= boundary) {
      frag.append(
        el("span", { className: "py-audit-prompt-text", textContent: fullText.slice(from, to) }),
      );
    } else {
      frag.append(
        el("span", { className: "py-audit-gen-text", textContent: fullText.slice(from, to) }),
      );
    }
  };

  let cursor = 0;
  for (const sp of spans) {
    if (sp.start < cursor) continue;
    appendPlainRange(cursor, sp.start);
    const label = ENTITY_LABELS[sp.type] || sp.type;
    const statusLabel = sp.status === "invented"
      ? "NEW"
      : sp.status === "grounded"
      ? "GROUNDED"
      : "PROMPT";
    const mark = el(
      "mark",
      {
        className: `py-ent is-${sp.status}`,
        title: `${label} (${sp.type}) · ${statusLabel} · ${
          (sp.score * 100).toFixed(1)
        }% confidence`,
      },
      el("span", { textContent: fullText.slice(sp.start, sp.end) }),
      el("span", { className: "py-ent-tag", textContent: `${sp.type} · ${statusLabel}` }),
    );
    frag.append(mark);
    cursor = sp.end;
  }
  appendPlainRange(cursor, fullText.length);
  container.replaceChildren(frag);
}

function readThemePalette() {
  const cs = getComputedStyle(document.documentElement);
  const pick = (name, fallback) => cs.getPropertyValue(name).trim() || fallback;
  return {
    bg: pick("--bg-raised", "Canvas"),
    bgSoft: pick("--bg-secondary", "Canvas"),
    ink: pick("--color", "CanvasText"),
    muted: pick("--muted", "GrayText"),
    border: pick("--border", "GrayText"),
    accent: pick("--accent", "LinkText"),
    good: pick("--good", "LinkText"),
    warn: pick("--warn", "MarkText"),
  };
}

/**
 * Draw per-token cumulative & step latency sparkbar chart on Canvas 2D using live design tokens.
 */
export function drawTokenLatencyCanvas(canvas, tokenTimestamps = [], ttftMs = 0) {
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const pal = readThemePalette();
  const w = canvas.width;
  const h = canvas.height;

  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = pal.bg;
  ctx.fillRect(0, 0, w, h);

  if (!tokenTimestamps.length) {
    ctx.fillStyle = pal.muted;
    ctx.font = "13px ui-monospace, Menlo, monospace";
    ctx.textBaseline = "middle";
    ctx.fillText("Run Generate to plot per-token step latency (ms) and TTFT.", 16, h / 2);
    return;
  }

  const deltas = tokenTimestamps.map((
    t,
    i,
  ) => (i === 0 ? Math.max(1, t) : Math.max(1, t - tokenTimestamps[i - 1])));
  const maxDelta = Math.max(10, ...deltas);
  const padL = 44;
  const padR = 14;
  const padT = 18;
  const padB = 24;
  const plotW = Math.max(20, w - padL - padR);
  const plotH = Math.max(20, h - padT - padB);

  // Grid baseline
  ctx.strokeStyle = pal.border;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(padL, padT + plotH);
  ctx.lineTo(w - padR, padT + plotH);
  ctx.moveTo(padL, padT);
  ctx.lineTo(w - padR, padT);
  ctx.stroke();

  const barStep = plotW / deltas.length;
  const barW = Math.max(3, Math.min(26, barStep * 0.72));
  for (let i = 0; i < deltas.length; i++) {
    const bh = Math.max(2, (deltas[i] / maxDelta) * plotH);
    const x = padL + i * barStep + (barStep - barW) / 2;
    const y = padT + plotH - bh;
    ctx.fillStyle = i === 0 ? pal.warn : pal.accent;
    ctx.fillRect(x, y, barW, bh);
  }

  ctx.fillStyle = pal.muted;
  ctx.font = "11px ui-monospace, Menlo, monospace";
  ctx.textBaseline = "top";
  ctx.fillText(`${Math.round(maxDelta)}ms`, 6, padT - 2);
  ctx.fillText("0ms", 14, padT + plotH - 8);
  ctx.fillText(
    `TTFT ${Math.round(ttftMs)} ms (first bar) · ${deltas.length} decode steps`,
    padL,
    h - 16,
  );
}

/**
 * Draw GPT-NeoX partial-RoPE (rotary_pct = 0.25) head-dimension & 2048-context gauge on Canvas 2D.
 */
export function drawRopeGeometryCanvas(canvas, promptTokens = 0, generatedTokens = 0) {
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const pal = readThemePalette();
  const w = canvas.width;
  const h = canvas.height;

  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = pal.bg;
  ctx.fillRect(0, 0, w, h);

  const pad = 16;
  const barW = w - pad * 2;

  // Row 1: Partial RoPE 64-dim head layout (16 rotary + 48 pass-through)
  ctx.fillStyle = pal.ink;
  ctx.font = "12px ui-monospace, Menlo, monospace";
  ctx.textBaseline = "top";
  ctx.fillText(
    "Attention head dims (64 per head x 8 heads): 25% RoPE (16 dims) + 75% pass-through (48 dims)",
    pad,
    10,
  );

  const y1 = 30;
  const h1 = 22;
  const ropeW = barW * ARCHITECTURE.rotaryPct;
  ctx.fillStyle = pal.accent;
  ctx.fillRect(pad, y1, ropeW, h1);
  ctx.fillStyle = pal.bgSoft;
  ctx.fillRect(pad + ropeW, y1, barW - ropeW, h1);
  ctx.strokeStyle = pal.border;
  ctx.strokeRect(pad, y1, barW, h1);

  ctx.fillStyle = pal.muted;
  ctx.font = "11px ui-monospace, Menlo, monospace";
  ctx.fillText("dims 0..15 rotary (base 10000)", pad + 4, y1 + h1 + 6);
  ctx.fillText("dims 16..63 unrotated residual", pad + ropeW + 8, y1 + h1 + 6);

  // Row 2: 2048-token context window occupancy (clean vertical gap below Row 1 labels)
  const total = promptTokens + generatedTokens;
  const y2Label = 88;
  const y2 = 108;
  ctx.fillStyle = pal.ink;
  ctx.font = "12px ui-monospace, Menlo, monospace";
  ctx.fillText(
    `Context window occupancy: ${total} / ${ARCHITECTURE.maxPositionEmbeddings} tokens (${promptTokens} prompt + ${generatedTokens} generated)`,
    pad,
    y2Label,
  );

  ctx.fillStyle = pal.bgSoft;
  ctx.fillRect(pad, y2, barW, 20);
  const pW = Math.min(barW, (promptTokens / ARCHITECTURE.maxPositionEmbeddings) * barW);
  const gW = Math.min(barW - pW, (generatedTokens / ARCHITECTURE.maxPositionEmbeddings) * barW);
  if (pW > 0) {
    ctx.fillStyle = pal.good;
    ctx.fillRect(pad, y2, Math.max(4, pW), 20);
  }
  if (gW > 0) {
    ctx.fillStyle = pal.accent;
    ctx.fillRect(pad + Math.max(pW > 0 ? 4 : 0, pW), y2, Math.max(4, gW), 20);
  }
  ctx.strokeStyle = pal.border;
  ctx.strokeRect(pad, y2, barW, 20);
}

const trackedUrls = new Set();

export function triggerTextDownload(filename, content, mime = "text/plain;charset=utf-8") {
  const blob = new Blob([String(content ?? "")], { type: mime });
  const url = URL.createObjectURL(blob);
  trackedUrls.add(url);
  const a = el("a", { href: url, download: filename, hidden: true });
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => {
    URL.revokeObjectURL(url);
    trackedUrls.delete(url);
  }, 5000);
}

export function revokeTrackedUrls(extra = []) {
  for (const url of trackedUrls) {
    try {
      URL.revokeObjectURL(url);
    } catch { /* ignore */ }
  }
  trackedUrls.clear();
  for (const url of extra) {
    if (url) {
      try {
        URL.revokeObjectURL(url);
      } catch { /* ignore */ }
    }
  }
}
