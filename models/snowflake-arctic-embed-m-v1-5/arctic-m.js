// Front-end lifecycle-safe Web Worker clients, HiDPI Canvas 2D visualizers
// (768-d sparkline + 256-d MRL cutoff + 16-bin histogram, Matryoshka retention curve,
// 2D PCA semantic constellation, 6-probe stress chart, Stage 1 -> Stage 2 Rank-Shift Bump Chart),
// drag-drop/paste wiring, and DOM helpers for Snowflake/snowflake-arctic-embed-m-v1.5 + MS MARCO MiniLM-L-12-v2.
//
// Invariants:
// - Strict outbound FIFO serialization (<= 1 in-flight op per worker) for both workers.
// - Worker-identity guards so late messages from a terminated worker never corrupt state.
// - Fatal "error" / "messageerror" and load-phase error teardown so Retry spawns a clean worker.
// - Immediate-reject dispose() tagged with err.isDisposed = true so Release never flashes .status.err.
// - Tracked Blob URL cleanup on pagehide.
// - DOM-only node construction (zero HTML string injection) and zero raw hex color literals anywhere.

import {
  EMBEDDING_DIM,
  MAX_CONTEXT_TOKENS,
  POOLING,
  RERANKER_DTYPE,
  RERANKER_SIZE_MB,
  WASM_DTYPE,
  WASM_SIZE_MB,
} from "./arctic-m-core.mjs";

const ARCTIC_WORKER_URL = new URL("./worker.js", import.meta.url);
const RERANKER_L12_WORKER_URL = new URL("../ms-marco-minilm-l12/worker.js", import.meta.url);

function makeDisposedError(reason) {
  const err = new Error(reason);
  err.isDisposed = true;
  return err;
}

export function isDisposedError(err) {
  return Boolean(err?.isDisposed || err?.cancelledByEpoch);
}

// ── 1. Snowflake Arctic Embed M v1.5 Worker Client ───────────────────────────

export class ArcticMEngine {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = "wasm";
    this.dtype = WASM_DTYPE;
    this.sizeMB = WASM_SIZE_MB;
    this.pooling = POOLING;
    this.dim = EMBEDDING_DIM;
    this.maxContextTokens = MAX_CONTEXT_TOKENS;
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
      ? this._workerFactory(ARCTIC_WORKER_URL)
      : new Worker(ARCTIC_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "Arctic Embed M v1.5 worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("Arctic Embed M v1.5 worker sent an unreadable message"));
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
          // Ignore postMessage failure during teardown.
        }
      }
      try {
        w.terminate();
      } catch {
        // Ignore terminate failure.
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
    if (!msg) return;
    if (msg.type === "progress") {
      this.onProgress?.(msg.p);
    } else if (msg.type === "ready") {
      this.ready = true;
      this._loading = false;
      this.device = msg.device || "wasm";
      this.dtype = msg.dtype || WASM_DTYPE;
      this.sizeMB = msg.sizeMB ?? WASM_SIZE_MB;
      this.pooling = msg.pooling || POOLING;
      this.dim = msg.dim ?? EMBEDDING_DIM;
      this.maxContextTokens = msg.maxContextTokens ?? MAX_CONTEXT_TOKENS;
      const info = {
        device: this.device,
        dtype: this.dtype,
        sizeMB: this.sizeMB,
        pooling: this.pooling,
        dim: this.dim,
        maxContextTokens: this.maxContextTokens,
      };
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
      job.resolve({
        texts: msg.texts || [],
        embeddings: msg.embeddings || [],
        postNorms: msg.postNorms || [],
        tokenCounts: msg.tokenCounts || [],
        truncatedFlags: msg.truncatedFlags || [],
        clsIds: msg.clsIds || [],
        sepIds: msg.sepIds || [],
        nanCount: msg.nanCount ?? 0,
        dim: msg.dim ?? this.dim,
        ms: msg.ms ?? 0,
        device: msg.device || this.device,
        dtype: msg.dtype || this.dtype,
        pooling: msg.pooling || this.pooling,
      });
      this._pumpQueue();
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "Arctic Embed M v1.5 worker error");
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

  /** Coalesced load() for Snowflake/snowflake-arctic-embed-m-v1.5 (WASM q8, 110.15 MB). */
  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) {
      return Promise.resolve({
        device: this.device,
        dtype: this.dtype,
        sizeMB: this.sizeMB,
        pooling: this.pooling,
        dim: this.dim,
        maxContextTokens: this.maxContextTokens,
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

  /** Embed an array of texts via CLS pooling + L2 norm (strictly FIFO-serialized). */
  embed(texts) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Arctic Embed M v1.5 is not initialised yet."));
    }
    const list = Array.isArray(texts) ? texts.map((t) => String(t ?? "")) : [String(texts ?? "")];
    const id = ++this._id;
    const payload = { type: "embed", id, texts: list };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, resolve, reject });
      this._pumpQueue();
    });
  }

  /** Terminate worker and immediately reject every queued/in-flight/load promise with isDisposed=true. */
  dispose(reason = "Snowflake Arctic Embed M v1.5 released from memory") {
    this._teardownWorker(makeDisposedError(reason), { sendDispose: true });
  }
}

// ── 2. Stage 2 MS MARCO MiniLM-L-12-v2 Cross-Encoder Client ──────────────────

export class MsMarcoL12RerankerClient {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = "wasm";
    this.dtype = RERANKER_DTYPE;
    this.sizeMB = RERANKER_SIZE_MB;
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
      ? this._workerFactory(RERANKER_L12_WORKER_URL)
      : new Worker(RERANKER_L12_WORKER_URL, { type: "module" });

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
        new Error(e?.message || "MS MARCO MiniLM-L-12-v2 worker crashed or failed to start"),
      );
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("MS MARCO MiniLM-L-12-v2 worker sent an unreadable message"));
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
          // Ignore postMessage failure during teardown.
        }
      }
      try {
        w.terminate();
      } catch {
        // Ignore terminate failure.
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
    if (!msg) return;
    if (msg.type === "progress") {
      this.onProgress?.(msg.p);
    } else if (msg.type === "ready") {
      this.ready = true;
      this._loading = false;
      this.device = msg.device || "wasm";
      this.dtype = msg.dtype || RERANKER_DTYPE;
      this.sizeMB = msg.sizeMB ?? RERANKER_SIZE_MB;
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
      job.resolve({
        query: msg.query || "",
        results: msg.results || [],
        totalTokens: msg.totalTokens ?? 0,
        nanCount: msg.nanCount ?? 0,
        ms: msg.ms ?? 0,
        perPairMs: msg.perPairMs ?? 0,
        device: msg.device || this.device,
      });
      this._pumpQueue();
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "MS MARCO MiniLM-L-12-v2 worker error");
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

  /** Coalesced load() for Stage 2 MS MARCO MiniLM-L-12-v2 Cross-Encoder (34.20 MB q8 WASM). */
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

  /** Rerank passages via ../ms-marco-minilm-l12/worker.js using exact `type: "run"`. */
  rerank(query, passages, { maxLength = MAX_CONTEXT_TOKENS, includeTokens = false } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("MS MARCO MiniLM-L-12-v2 Reranker is not initialised yet."));
    }
    const id = ++this._id;
    const payload = {
      type: "run",
      id,
      query: String(query ?? ""),
      passages: Array.isArray(passages) ? passages.map((p) => String(p ?? "")) : [],
      maxLength,
      includeTokens,
    };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, resolve, reject });
      this._pumpQueue();
    });
  }

  /** Terminate worker and reject pending operations with isDisposed=true. */
  dispose(reason = "MS MARCO MiniLM-L-12-v2 Reranker released from memory") {
    this._teardownWorker(makeDisposedError(reason), { sendDispose: true });
  }
}

// ── 3. Design-Token Reader & HiDPI Canvas Setup ──────────────────────────────

function readTokens() {
  const cs = getComputedStyle(document.documentElement);
  const get = (name, fb) => cs.getPropertyValue(name).trim() || fb;
  return {
    bg: get("--background", "Canvas"),
    bgRaised: get("--bg-raised", "Canvas"),
    bgSecondary: get("--bg-secondary", "Canvas"),
    color: get("--color", "CanvasText"),
    muted: get("--muted", "GrayText"),
    border: get("--border", "GrayText"),
    accent: get("--accent", "Highlight"),
    good: get("--good", "Highlight"),
    bad: get("--bad", "Mark"),
    warn: get("--warn", "Mark"),
    fontMono: get("--font-mono", "ui-monospace, monospace"),
    fontBody: get("--font-body", "system-ui, sans-serif"),
  };
}

function setupHiDpiCanvas(canvas, cssHeight) {
  const dpr = Math.max(1, Math.min(2, window.devicePixelRatio || 1));
  const rect = canvas.getBoundingClientRect();
  const cssW = Math.max(260, Math.round(rect.width || canvas.clientWidth || 640));
  const cssH = Math.max(140, Math.round(cssHeight));
  canvas.width = Math.round(cssW * dpr);
  canvas.height = Math.round(cssH * dpr);
  canvas.style.blockSize = `${cssH}px`;
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w: cssW, h: cssH };
}

function truncateTextToFit(ctx, text, maxWidth) {
  const raw = String(text ?? "");
  if (ctx.measureText(raw).width <= maxWidth) return raw;
  const ell = "…";
  let lo = 0;
  let hi = raw.length;
  while (lo < hi) {
    const mid = Math.ceil((lo + hi) / 2);
    if (ctx.measureText(raw.slice(0, mid) + ell).width <= maxWidth) lo = mid;
    else hi = mid - 1;
  }
  return lo > 0 ? raw.slice(0, lo) + ell : ell;
}

// ── 4. 768-d Sparkline + Matryoshka 256-d Cutoff + 16-Bin Histogram Canvas ───

export function renderVectorSparklineHistogram(
  canvas,
  vec,
  stats,
  { title = "768-d [CLS] unit vector", activeDim = 768 } = {},
) {
  if (!canvas || !vec?.length) return;
  const tokens = readTokens();
  const { ctx, w, h } = setupHiDpiCanvas(canvas, 224);

  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = tokens.bgRaised;
  ctx.fillRect(0, 0, w, h);

  ctx.fillStyle = tokens.muted;
  ctx.font = `600 11px ${tokens.fontMono}`;
  ctx.fillText(truncateTextToFit(ctx, title, w - 24), 12, 18);

  const sparkX = 12;
  const sparkY = 26;
  const sparkW = w - 24;
  const sparkH = 82;
  const midY = sparkY + sparkH / 2;

  ctx.fillStyle = tokens.bgSecondary;
  ctx.fillRect(sparkX, sparkY, sparkW, sparkH);

  // Highlight active MRL prefix region when truncated (e.g. 256-d out of 768-d)
  if (activeDim < vec.length) {
    const cutX = sparkX + (activeDim / vec.length) * sparkW;
    ctx.fillStyle = tokens.bgRaised;
    ctx.globalAlpha = 0.55;
    ctx.fillRect(cutX, sparkY, sparkX + sparkW - cutX, sparkH);
    ctx.globalAlpha = 1;
  }

  ctx.strokeStyle = tokens.border;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(sparkX, midY);
  ctx.lineTo(sparkX + sparkW, midY);
  ctx.stroke();

  const absMax = Math.max(0.08, Math.abs(stats?.min || 0), Math.abs(stats?.max || 0));
  const step = Math.max(1, Math.ceil(vec.length / Math.max(120, Math.floor(sparkW))));
  const barW = Math.max(1, (sparkW / vec.length) * step);
  for (let i = 0; i < vec.length; i += step) {
    const val = Number(vec[i]) || 0;
    const x = sparkX + (i / vec.length) * sparkW;
    const mag = Math.min(1, Math.abs(val) / absMax) * (sparkH * 0.44);
    ctx.globalAlpha = i < activeDim ? 1 : 0.28;
    ctx.fillStyle = val >= 0 ? tokens.accent : tokens.good;
    ctx.fillRect(x, val >= 0 ? midY - mag : midY, Math.max(1, barW - 0.2), mag);
  }
  ctx.globalAlpha = 1;

  // MRL boundary markers at 128d, 256d (official Matryoshka), 512d
  ctx.setLineDash([4, 3]);
  ctx.strokeStyle = tokens.warn;
  ctx.font = `600 9px ${tokens.fontMono}`;
  for (const mrlDim of [128, 256, 512]) {
    if (mrlDim >= vec.length) continue;
    const mx = sparkX + (mrlDim / vec.length) * sparkW;
    ctx.beginPath();
    ctx.moveTo(mx, sparkY);
    ctx.lineTo(mx, sparkY + sparkH);
    ctx.stroke();
    ctx.fillStyle = tokens.warn;
    ctx.fillText(mrlDim === 256 ? "256d MRL" : `${mrlDim}d`, mx + 3, sparkY + 11);
  }
  ctx.setLineDash([]);

  // Bottom band: 16-bin distribution histogram
  const histY = 126;
  const histH = 74;
  ctx.fillStyle = tokens.muted;
  ctx.font = `600 10px ${tokens.fontMono}`;
  ctx.fillText("16-bin coordinate distribution", sparkX, histY - 5);

  ctx.fillStyle = tokens.bgSecondary;
  ctx.fillRect(sparkX, histY, sparkW, histH);

  const bins = stats?.histogram || [];
  const maxBin = Math.max(1, ...bins);
  const slotW = sparkW / Math.max(1, bins.length);
  bins.forEach((cnt, bIdx) => {
    const bh = (cnt / maxBin) * (histH - 16);
    const bx = sparkX + bIdx * slotW + 2;
    const bw = Math.max(3, slotW - 4);
    const by = histY + histH - bh - 4;
    ctx.fillStyle = bIdx >= 8 ? tokens.accent : tokens.good;
    ctx.fillRect(bx, by, bw, bh);
  });

  ctx.fillStyle = tokens.muted;
  ctx.font = `500 10px ${tokens.fontMono}`;
  const r = (stats?.histRange ?? 0.2).toFixed(2);
  ctx.fillText(`-${r}`, sparkX + 4, histY + histH + 14);
  ctx.textAlign = "center";
  ctx.fillText("0.00", sparkX + sparkW / 2, histY + histH + 14);
  ctx.textAlign = "right";
  ctx.fillText(`+${r}`, sparkX + sparkW - 4, histY + histH + 14);
  ctx.textAlign = "start";
}

// ── 5. Matryoshka Precision Retention Curve Canvas ───────────────────────────

export function renderMrlRetentionCanvas(canvas, rows) {
  if (!canvas || !rows?.length) return;
  const tokens = readTokens();
  const { ctx, w, h } = setupHiDpiCanvas(canvas, 240);

  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = tokens.bgRaised;
  ctx.fillRect(0, 0, w, h);

  const padL = 42;
  const padR = 16;
  const padT = 32;
  const padB = 48;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;

  ctx.fillStyle = tokens.muted;
  ctx.font = `600 11px ${tokens.fontMono}`;
  ctx.fillText(
    truncateTextToFit(ctx, "Kendall tau / Spearman rho & retrieval margin across MRL", w - 24),
    12,
    18,
  );

  const maxMargin = Math.max(0.25, ...rows.map((r) => Math.abs(r.margin) + 0.05));
  const yOf = (val) => padT + plotH - ((val + 0.08) / (maxMargin + 0.08)) * plotH;
  const zeroY = yOf(0);

  ctx.strokeStyle = tokens.border;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(padL, zeroY);
  ctx.lineTo(w - padR, zeroY);
  ctx.stroke();

  const slotW = plotW / rows.length;
  rows.forEach((r, idx) => {
    const cx = padL + slotW * (idx + 0.5);
    const barW = Math.min(34, Math.max(14, slotW * 0.42));
    const topY = yOf(Math.max(0, r.margin));
    const botY = r.margin >= 0 ? zeroY : yOf(r.margin);
    const barH = Math.max(3, Math.abs(botY - topY));

    ctx.fillStyle = r.kind === "int4"
      ? tokens.warn
      : r.kind === "int8"
      ? tokens.good
      : r.dim === 256
      ? tokens.good
      : tokens.accent;
    ctx.fillRect(cx - barW / 2, r.margin >= 0 ? topY : zeroY, barW, barH);

    ctx.fillStyle = tokens.color;
    ctx.font = `600 10px ${tokens.fontMono}`;
    ctx.textAlign = "center";
    ctx.fillText(
      `${r.margin >= 0 ? "+" : ""}${r.margin.toFixed(3)}`,
      cx,
      (r.margin >= 0 ? topY : botY) - 5,
    );

    const shortLabel = r.kind === "int4"
      ? "256 int4"
      : r.kind === "int8"
      ? "256 int8"
      : `${r.dim}d`;
    ctx.fillStyle = tokens.color;
    ctx.fillText(shortLabel, cx, h - 25);
    ctx.fillStyle = tokens.muted;
    ctx.font = `500 9px ${tokens.fontMono}`;
    ctx.fillText(`τ ${r.kendallTau.toFixed(2)} · ${r.compressionRatio.toFixed(0)}x`, cx, h - 10);
  });
  ctx.textAlign = "start";
}

// ── 6. Collision-Free Label Placement + 2D PCA Constellation Canvas ──────────

export function computeLabelBoxes(items, width, height, { pad = 6, topPad = 28 } = {}) {
  const boxes = [];
  const candidates = [
    [10, -8],
    [10, 12],
    [-10, -8],
    [-10, 12],
    [14, -18],
    [14, 22],
    [-14, -18],
    [-14, 22],
  ];

  const overlaps = (a, b) =>
    !(a.x + a.w + 2 <= b.x || b.x + b.w + 2 <= a.x || a.y + a.h + 2 <= b.y || b.y + b.h + 2 <= a.y);

  for (const item of items) {
    let chosen = null;
    for (const [dx, dy] of candidates) {
      const x = Math.max(
        pad,
        Math.min(width - pad - item.w, item.px + (dx < 0 ? dx - item.w : dx)),
      );
      const y = Math.max(topPad, Math.min(height - pad - item.h, item.py + dy - item.h / 2));
      const box = { x, y, w: item.w, h: item.h };
      if (!boxes.some((other) => overlaps(box, other))) {
        chosen = box;
        break;
      }
    }
    if (!chosen) {
      let best = {
        x: Math.max(pad, Math.min(width - pad - item.w, item.px + 10)),
        y: Math.max(topPad, Math.min(height - pad - item.h, item.py - item.h / 2)),
        w: item.w,
        h: item.h,
      };
      for (let step = 0; step < 16; step++) {
        const tryY = Math.max(
          topPad,
          Math.min(height - pad - item.h, best.y + (step % 2 === 0 ? step * 8 : -step * 8)),
        );
        const cand = { ...best, y: tryY };
        if (!boxes.some((other) => overlaps(cand, other))) {
          best = cand;
          break;
        }
      }
      chosen = best;
    }
    boxes.push(chosen);
  }
  return boxes;
}

export function renderPcaConstellationCanvas(
  canvas,
  points,
  queryPoint = null,
  { title = "2D PCA semantic constellation", activeIndex = -1, rayIndices = [] } = {},
) {
  if (!canvas || !points?.length) return [];
  const tokens = readTokens();
  const palette = [tokens.accent, tokens.good, tokens.warn, tokens.bad];
  const { ctx, w, h } = setupHiDpiCanvas(canvas, 268);

  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = tokens.bgRaised;
  ctx.fillRect(0, 0, w, h);

  ctx.fillStyle = tokens.muted;
  ctx.font = `600 11px ${tokens.fontMono}`;
  ctx.fillText(truncateTextToFit(ctx, title, w - 24), 12, 18);

  const allX = points.map((p) => p.x);
  const allY = points.map((p) => p.y);
  if (queryPoint) {
    allX.push(queryPoint.x);
    allY.push(queryPoint.y);
  }
  const minX = Math.min(...allX);
  const maxX = Math.max(...allX);
  const minY = Math.min(...allY);
  const maxY = Math.max(...allY);
  const spanX = Math.max(0.05, maxX - minX);
  const spanY = Math.max(0.05, maxY - minY);

  const padL = 24;
  const padR = 24;
  const padT = 32;
  const padB = 22;
  const mapX = (x) => padL + ((x - minX) / spanX) * (w - padL - padR);
  const mapY = (y) => h - padB - ((y - minY) / spanY) * (h - padT - padB);

  const placedPoints = points.map((pt, idx) => ({
    ...pt,
    idx,
    px: mapX(pt.x),
    py: mapY(pt.y),
  }));

  let qScreen = null;
  if (queryPoint) {
    qScreen = { px: mapX(queryPoint.x), py: mapY(queryPoint.y) };
    ctx.setLineDash([4, 3]);
    ctx.strokeStyle = tokens.accent;
    ctx.lineWidth = 1.6;
    for (const rIdx of rayIndices) {
      const target = placedPoints[rIdx];
      if (!target) continue;
      ctx.beginPath();
      ctx.moveTo(qScreen.px, qScreen.py);
      ctx.lineTo(target.px, target.py);
      ctx.stroke();
    }
    ctx.setLineDash([]);
  }

  ctx.font = `600 10px ${tokens.fontMono}`;
  const labelRequests = placedPoints.map((pt) => {
    const lbl = String(pt.label || `D${pt.idx + 1}`);
    const wBox = Math.min(76, Math.max(32, ctx.measureText(lbl).width + 8));
    return { px: pt.px, py: pt.py, w: wBox, h: 15, lbl, idx: pt.idx };
  });
  const boxes = computeLabelBoxes(labelRequests, w, h, { pad: 6, topPad: 28 });

  placedPoints.forEach((pt, idx) => {
    const col = palette[(pt.colorIdx ?? 0) % palette.length];
    const isActive = idx === activeIndex;
    ctx.fillStyle = col;
    ctx.beginPath();
    ctx.arc(pt.px, pt.py, isActive ? 7 : 5, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = isActive ? tokens.color : tokens.bgRaised;
    ctx.lineWidth = isActive ? 2.2 : 1.5;
    ctx.stroke();

    const b = boxes[idx];
    ctx.fillStyle = tokens.bgSecondary;
    ctx.fillRect(b.x, b.y, b.w, b.h);
    ctx.strokeStyle = isActive ? tokens.accent : tokens.border;
    ctx.lineWidth = isActive ? 1.5 : 1;
    ctx.strokeRect(b.x, b.y, b.w, b.h);
    ctx.fillStyle = tokens.color;
    ctx.fillText(truncateTextToFit(ctx, labelRequests[idx].lbl, b.w - 6), b.x + 4, b.y + 11);
  });

  if (qScreen) {
    ctx.fillStyle = tokens.accent;
    ctx.beginPath();
    ctx.moveTo(qScreen.px, qScreen.py - 8);
    ctx.lineTo(qScreen.px + 8, qScreen.py);
    ctx.lineTo(qScreen.px, qScreen.py + 8);
    ctx.lineTo(qScreen.px - 8, qScreen.py);
    ctx.closePath();
    ctx.fill();
    ctx.strokeStyle = tokens.bgRaised;
    ctx.lineWidth = 1.8;
    ctx.stroke();
  }

  return placedPoints;
}

// ── 7. Wild Stress Probes Margin Chart ───────────────────────────────────────

export function renderAdversarialChartCanvas(canvas, probes) {
  if (!canvas || !probes?.length) return;
  const tokens = readTokens();
  const { ctx, w, h } = setupHiDpiCanvas(canvas, 232);

  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = tokens.bgRaised;
  ctx.fillRect(0, 0, w, h);

  ctx.fillStyle = tokens.muted;
  ctx.font = `600 11px ${tokens.fontMono}`;
  ctx.fillText(
    truncateTextToFit(ctx, "Live separation margin cos(A,B) − cos(A,C)", w - 24),
    12,
    18,
  );

  const padL = 42;
  const padR = 16;
  const padT = 32;
  const padB = 42;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;

  const minM = Math.min(-0.08, ...probes.map((p) => p.margin - 0.03));
  const maxM = Math.max(0.2, ...probes.map((p) => p.margin + 0.04));
  const span = Math.max(0.1, maxM - minM);
  const yOf = (val) => padT + plotH - ((val - minM) / span) * plotH;
  const zeroY = yOf(0);

  ctx.strokeStyle = tokens.border;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(padL, zeroY);
  ctx.lineTo(w - padR, zeroY);
  ctx.stroke();

  const slotW = plotW / probes.length;
  probes.forEach((p, idx) => {
    const cx = padL + slotW * (idx + 0.5);
    const barW = Math.min(34, Math.max(14, slotW * 0.42));
    const yVal = yOf(p.margin);
    const topY = Math.min(yVal, zeroY);
    const barH = Math.max(3, Math.abs(yVal - zeroY));

    ctx.fillStyle = p.passed ? tokens.good : tokens.bad;
    ctx.fillRect(cx - barW / 2, topY, barW, barH);

    ctx.fillStyle = tokens.color;
    ctx.font = `600 10px ${tokens.fontMono}`;
    ctx.textAlign = "center";
    ctx.fillText(
      `${p.margin >= 0 ? "+" : ""}${p.margin.toFixed(3)}`,
      cx,
      p.margin >= 0 ? topY - 5 : topY + barH + 12,
    );

    const shortLbl = `P${idx + 1}`;
    ctx.fillStyle = tokens.muted;
    ctx.fillText(shortLbl, cx, h - 12);
  });
  ctx.textAlign = "start";
}

// ── 8. Stage 1 -> Stage 2 Rank-Shift Bump Chart Canvas ───────────────────────

export function renderBumpChartCanvas(canvas, rows) {
  if (!canvas || !rows?.length) return;
  const tokens = readTokens();
  const rowCount = rows.length;
  const { ctx, w, h } = setupHiDpiCanvas(canvas, Math.max(210, 68 + rowCount * 34));

  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = tokens.bgRaised;
  ctx.fillRect(0, 0, w, h);

  const narrow = w < 460;
  const padX = narrow ? 14 : 24;
  const col1X = narrow ? Math.round(w * 0.34) : Math.round(w * 0.35);
  const col2X = narrow ? Math.round(w * 0.66) : Math.round(w * 0.65);
  const maxHeaderW = Math.max(70, col1X - padX);

  const leftHeader = narrow ? "S1: ARCTIC-M" : "STAGE 1: ARCTIC-M V1.5 BI-ENCODER";
  const rightHeader = narrow ? "S2: MARCO-L12" : "STAGE 2: MS MARCO L-12 CROSS";

  ctx.font = `700 10px ${tokens.fontMono}`;
  ctx.fillStyle = tokens.muted;
  ctx.fillText(truncateTextToFit(ctx, leftHeader, maxHeaderW), padX, 20);
  ctx.textAlign = "right";
  ctx.fillText(truncateTextToFit(ctx, rightHeader, maxHeaderW), w - padX, 20);
  ctx.textAlign = "start";

  const yOf = (rank) => 46 + (rank - 1) * 34;

  for (const r of rows) {
    const y1 = yOf(r.stage1Rank);
    const y2 = yOf(r.stage2Rank);
    const color = r.rankDelta > 0 ? tokens.good : r.rankDelta < 0 ? tokens.warn : tokens.border;

    ctx.strokeStyle = color;
    ctx.lineWidth = r.rankDelta !== 0 ? 2.6 : 1.6;
    ctx.beginPath();
    ctx.moveTo(col1X, y1);
    const midX = (col1X + col2X) / 2;
    ctx.bezierCurveTo(midX, y1, midX, y2, col2X, y2);
    ctx.stroke();

    ctx.fillStyle = tokens.accent;
    ctx.beginPath();
    ctx.arc(col1X, y1, 5, 0, Math.PI * 2);
    ctx.fill();

    ctx.font = `600 11px ${tokens.fontMono}`;
    ctx.fillStyle = tokens.color;
    ctx.textAlign = "right";
    const leftTxt = truncateTextToFit(ctx, `#${r.stage1Rank} ${r.id}`, col1X - padX - 8);
    ctx.fillText(leftTxt, col1X - 10, y1 + 4);

    ctx.fillStyle = color === tokens.border ? tokens.accent : color;
    ctx.beginPath();
    ctx.arc(col2X, y2, 5.5, 0, Math.PI * 2);
    ctx.fill();

    ctx.textAlign = "left";
    const deltaStr = r.rankDelta > 0
      ? ` (+${r.rankDelta})`
      : r.rankDelta < 0
      ? ` (${r.rankDelta})`
      : "";
    const rightTxt = truncateTextToFit(
      ctx,
      `#${r.stage2Rank} ${r.id}${deltaStr}`,
      w - col2X - padX - 8,
    );
    ctx.fillStyle = r.rankDelta > 0 ? tokens.good : r.rankDelta < 0 ? tokens.warn : tokens.color;
    ctx.fillText(rightTxt, col2X + 10, y2 + 4);
  }
  ctx.textAlign = "start";
}

// ── 9. Yield, File Upload, Drag-Drop (No stopPropagation) & Window Paste ─────

export async function yieldToMain() {
  if (typeof globalThis.scheduler?.yield === "function") {
    await globalThis.scheduler.yield();
  } else {
    await new Promise((r) => setTimeout(r, 0));
  }
}

export async function readTextFile(file) {
  if (!file) throw new Error("No file selected.");
  if (file.size > 10 * 1024 * 1024) {
    throw new Error(`File "${file.name}" exceeds the 10 MB browser text import safety limit.`);
  }
  return file.text();
}

/**
 * Wire accessible file input, drag-and-drop (NO stopPropagation + capture-phase window cleanup),
 * and window paste (respecting e.defaultPrevented and editable controls).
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

const pendingBlobUrls = new Set();

export function triggerBlobDownload(filename, content, mimeType) {
  const blob = content instanceof Blob ? content : new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  pendingBlobUrls.add(url);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.style.display = "none";
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => {
    URL.revokeObjectURL(url);
    pendingBlobUrls.delete(url);
  }, 60_000);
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
