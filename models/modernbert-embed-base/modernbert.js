// Front-end lifecycle-safe Web Worker clients, HiDPI Canvas 2D visualizers
// (768-d vector sparkline, N×N cosine heatmap, MRL retention curve, 2D PCA constellation
// & live query compass, two-stage Rank-Shift Bump Chart), and XSS-safe DOM helpers
// for nomic-ai/modernbert-embed-base + MS MARCO MiniLM Cross-Encoder Stage 2.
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
  WASM_MEASURED_CEILING,
  RERANKER_DTYPE,
  RERANKER_SIZE_MB,
  WASM_DTYPE,
  WASM_SIZE_MB,
} from "./modernbert-core.mjs";

const MBERT_WORKER_URL = new URL("./worker.js", import.meta.url);
const RERANKER_WORKER_URL = new URL("../ms-marco-reranker/worker.js", import.meta.url);

function makeDisposedError(reason) {
  const err = new Error(reason);
  err.isDisposed = true;
  return err;
}

// ── 1. nomic-ai/modernbert-embed-base Worker Client ────────────────────────────────────

export class ModernBertEmbedEngine {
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
    this.browserCeiling = WASM_MEASURED_CEILING;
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
      ? this._workerFactory(MBERT_WORKER_URL)
      : new Worker(MBERT_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "ModernBERT-Embed worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("ModernBERT-Embed worker sent an unreadable message"));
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
      this.dtype = msg.dtype || WASM_DTYPE;
      this.sizeMB = msg.sizeMB ?? WASM_SIZE_MB;
      this.pooling = msg.pooling || POOLING;
      this.dim = msg.dim ?? EMBEDDING_DIM;
      this.maxContextTokens = msg.maxContextTokens ?? MAX_CONTEXT_TOKENS;
      this.browserCeiling = msg.browserCeiling ?? WASM_MEASURED_CEILING;
      const info = {
        device: this.device,
        dtype: this.dtype,
        sizeMB: this.sizeMB,
        pooling: this.pooling,
        dim: this.dim,
        maxContextTokens: this.maxContextTokens,
        browserCeiling: this.browserCeiling,
      };
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      for (const w of waiters) w.resolve(info);
      this._pumpQueue();
    } else if (msg.type === "embed-progress") {
      const job = this._pending.get(msg.id);
      job?.onItemProgress?.({ done: msg.done, total: msg.total, tokens: msg.tokens });
    } else if (msg.type === "result") {
      if (msg.id == null) return;
      const job = this._pending.get(msg.id);
      if (!job) return;
      this._pending.delete(msg.id);
      if (this._inFlight === msg.id) this._inFlight = null;
      if (msg.parity) {
        job.resolve(msg.parity);
      } else {
        job.resolve({
          texts: msg.texts || [],
          embeddings: msg.embeddings || [],
          postNorms: msg.postNorms || [],
          preNorms: msg.preNorms || [],
          tokenCounts: msg.tokenCounts || [],
          usedTokens: msg.usedTokens || [],
          truncatedFlags: msg.truncatedFlags || [],
          itemMs: msg.itemMs || [],
          maxTokens: msg.maxTokens ?? 0,
          nanCount: msg.nanCount ?? 0,
          dim: msg.dim ?? this.dim,
          ms: msg.ms ?? 0,
          device: msg.device || this.device,
          dtype: msg.dtype || this.dtype,
          pooling: msg.pooling || this.pooling,
        });
      }
      this._pumpQueue();
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "ModernBERT-Embed worker error");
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

  /** Coalesced load() for nomic-ai/modernbert-embed-base (WASM q8, 150.34 MB). */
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
        browserCeiling: this.browserCeiling,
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

  /**
   * Embed an array of (already prefixed) texts via masked mean pooling + L2 norm, clipping each
   * text at maxTokens (strictly FIFO-serialized; onItemProgress streams per-document progress).
   */
  embed(texts, { maxTokens = this.browserCeiling, onItemProgress = null } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("ModernBERT-Embed is not initialised yet."));
    }
    const list = Array.isArray(texts) ? texts.map((t) => String(t ?? "")) : [String(texts ?? "")];
    const id = ++this._id;
    const payload = { type: "embed", id, texts: list, maxTokens };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, resolve, reject, onItemProgress });
      this._pumpQueue();
    });
  }

  /** Compare the stock pipeline() output with the manual pooled vector for one text. */
  parity(text) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("ModernBERT-Embed is not initialised yet."));
    }
    const id = ++this._id;
    const payload = { type: "parity", id, text: String(text ?? "") };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, resolve, reject });
      this._pumpQueue();
    });
  }

  /** Terminate the worker and immediately reject every queued/in-flight/load promise with isDisposed=true. */
  dispose(reason = "ModernBERT-Embed disposed") {
    this._teardownWorker(makeDisposedError(reason), { sendDispose: true });
  }
}

// ── 2. Reused MS MARCO MiniLM Cross-Encoder Stage 2 Client ───────────────────

/**
 * Lifecycle-safe FIFO client reusing ../ms-marco-reranker/worker.js
 * (Xenova/ms-marco-MiniLM-L-6-v2, 23.1 MB WASM q8).
 * Enforces strict outbound FIFO serialization because the shared reranker worker has no opQueue.
 */
export class MsMarcoRerankerClient {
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
      ? this._workerFactory(RERANKER_WORKER_URL)
      : new Worker(RERANKER_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "MS MARCO MiniLM reranker worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("MS MARCO MiniLM reranker worker sent an unreadable message"));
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
    if (!msg) return;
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
      job.resolve({
        query: msg.query || "",
        results: msg.results || [],
        ms: msg.ms ?? 0,
        device: msg.device || this.device,
      });
      this._pumpQueue();
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "MS MARCO MiniLM reranker worker error");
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

  rerank(query, passages) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("MS MARCO MiniLM reranker is not initialised yet."));
    }
    const list = Array.isArray(passages) ? passages.map((p) => String(p ?? "")) : [];
    const id = ++this._id;
    const payload = { type: "run", id, query: String(query ?? ""), passages: list };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, resolve, reject });
      this._pumpQueue();
    });
  }

  dispose(reason = "MS MARCO MiniLM reranker disposed") {
    this._teardownWorker(makeDisposedError(reason));
  }
}

// ── 3. Theme Tokens & HiDPI Canvas Helpers (ZERO raw hex literals) ───────────

export function readThemeTokens() {
  if (typeof window === "undefined" || typeof document === "undefined") {
    return {
      bg: "Canvas",
      bgSecondary: "Canvas",
      bgRaised: "Canvas",
      color: "CanvasText",
      muted: "GrayText",
      border: "GrayText",
      borderStrong: "CanvasText",
      accent: "LinkText",
      accentInk: "Canvas",
      good: "CanvasText",
      bad: "CanvasText",
      warn: "CanvasText",
      fontBody: "sans-serif",
      fontMono: "monospace",
    };
  }
  const s = getComputedStyle(document.documentElement);
  const g = (prop, fallback) => s.getPropertyValue(prop).trim() || fallback;
  return {
    bg: g("--background", "Canvas"),
    bgSecondary: g("--bg-secondary", "Canvas"),
    bgRaised: g("--bg-raised", "Canvas"),
    color: g("--color", "CanvasText"),
    muted: g("--muted", "GrayText"),
    border: g("--border", "GrayText"),
    borderStrong: g("--border-strong", "CanvasText"),
    accent: g("--accent", "LinkText"),
    accentInk: g("--accent-ink", "Canvas"),
    good: g("--good", "CanvasText"),
    bad: g("--bad", "CanvasText"),
    warn: g("--warn", "CanvasText"),
    fontBody: g("--font-body", "system-ui, sans-serif"),
    fontMono: g("--font-mono", "ui-monospace, monospace"),
  };
}

function setupHiDpiCanvas(canvas, cssHeight) {
  const rect = canvas.getBoundingClientRect();
  const width = Math.max(260, Math.round(rect.width || canvas.clientWidth || 640));
  const height = Math.max(120, Math.round(cssHeight || rect.height || 240));
  const dpr = Math.min(2.5, Math.max(1, (typeof window !== "undefined" ? window.devicePixelRatio : 1) || 1));
  canvas.width = Math.round(width * dpr);
  canvas.height = Math.round(height * dpr);
  canvas.style.blockSize = `${height}px`;
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, width, height, dpr };
}

function truncateTextToFit(ctx, text, maxWidth) {
  const str = String(text ?? "");
  if (ctx.measureText(str).width <= maxWidth) return str;
  const ell = "…";
  let lo = 0;
  let hi = str.length;
  while (lo < hi) {
    const mid = Math.ceil((lo + hi) / 2);
    if (ctx.measureText(str.slice(0, mid) + ell).width <= maxWidth) lo = mid;
    else hi = mid - 1;
  }
  return str.slice(0, Math.max(1, lo)) + ell;
}

// ── 4. Collision-Free Label Placer (Desktop + 360px Mobile) ──────────────────

/**
 * Greedily place rectangular label boxes near anchor points (px, py) within [pad, width-pad]
 * x [pad, height-pad] with zero overlaps.
 */
export function computeLabelBoxes(items, width, height, { pad = 8 } = {}) {
  const placed = [];
  const offsets = [
    [10, -10],
    [10, 14],
    [-10, -10],
    [-10, 14],
    [0, -22],
    [0, 22],
    [14, 0],
    [-14, 0],
    [12, -26],
    [12, 26],
    [-12, -26],
    [-12, 26],
  ];

  const overlapsAny = (box) => {
    for (const p of placed) {
      if (!(box.x + box.w + 2 <= p.x || p.x + p.w + 2 <= box.x || box.y + box.h + 2 <= p.y || p.y + p.h + 2 <= box.y)) {
        return true;
      }
    }
    return false;
  };

  for (const item of items) {
    const w = Math.min(item.w, Math.max(24, width - pad * 2));
    const h = item.h;
    let chosen = null;

    for (const [dx, dy] of offsets) {
      const rawX = dx < 0 ? item.px + dx - w : dx === 0 ? item.px - w / 2 : item.px + dx;
      const rawY = dy < 0 ? item.py + dy - h / 2 : item.py + dy - h / 2;
      const x = Math.max(pad, Math.min(width - pad - w, rawX));
      const y = Math.max(pad, Math.min(height - pad - h, rawY));
      const candidate = { x, y, w, h };
      if (!overlapsAny(candidate)) {
        chosen = candidate;
        break;
      }
    }

    if (!chosen) {
      // Spiral vertical/horizontal scan inside safe bounds to guarantee non-overlap when space exists.
      outer: for (let stepY = 0; stepY <= height - pad * 2 - h; stepY += Math.max(6, Math.floor(h * 0.75))) {
        for (const dirY of [1, -1]) {
          const y = Math.max(pad, Math.min(height - pad - h, item.py - h / 2 + dirY * stepY));
          for (let stepX = 0; stepX <= width - pad * 2 - w; stepX += 18) {
            for (const dirX of [1, -1]) {
              const x = Math.max(pad, Math.min(width - pad - w, item.px - w / 2 + dirX * stepX));
              const candidate = { x, y, w, h };
              if (!overlapsAny(candidate)) {
                chosen = candidate;
                break outer;
              }
            }
          }
        }
      }
    }

    if (!chosen) {
      chosen = {
        x: Math.max(pad, Math.min(width - pad - w, item.px + 8)),
        y: Math.max(pad, Math.min(height - pad - h, item.py - h / 2)),
        w,
        h,
      };
    }
    placed.push(chosen);
  }

  return placed;
}

// ── 5. Overview: 768-d Vector Sparkline Canvas ───────────────────────────────

export function renderVectorSparkline(canvas, vec, { title = "768-d L2-Normalized Vector" } = {}) {
  if (!canvas || !vec || !vec.length) return;
  const tokens = readThemeTokens();
  const { ctx, width, height } = setupHiDpiCanvas(canvas, 132);

  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = tokens.bgRaised;
  ctx.fillRect(0, 0, width, height);

  const padL = 12;
  const padR = 12;
  const padT = 24;
  const padB = 18;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;
  const midY = padT + plotH / 2;

  ctx.font = `600 11px ${tokens.fontMono}`;
  ctx.fillStyle = tokens.muted;
  ctx.textBaseline = "top";
  ctx.fillText(truncateTextToFit(ctx, title, plotW), padL, 6);

  // Zero baseline
  ctx.strokeStyle = tokens.border;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(padL, midY);
  ctx.lineTo(padL + plotW, midY);
  ctx.stroke();

  let maxAbs = 0.001;
  for (let i = 0; i < vec.length; i++) {
    const a = Math.abs(Number(vec[i]) || 0);
    if (a > maxAbs) maxAbs = a;
  }

  const n = vec.length;
  const step = plotW / n;
  const barW = Math.max(1, step * 0.85);
  const halfH = plotH / 2 - 4;

  for (let i = 0; i < n; i++) {
    const v = Number(vec[i]) || 0;
    const h = (Math.abs(v) / maxAbs) * halfH;
    const x = padL + i * step;
    ctx.fillStyle = v >= 0 ? tokens.accent : tokens.warn;
    ctx.globalAlpha = 0.85;
    if (v >= 0) {
      ctx.fillRect(x, midY - h, barW, Math.max(1, h));
    } else {
      ctx.fillRect(x, midY, barW, Math.max(1, h));
    }
  }
  ctx.globalAlpha = 1;

  // MRL boundary guides (64d, 128d, 256d, 512d)
  const marks = [64, 128, 256, 512];
  ctx.font = `500 10px ${tokens.fontMono}`;
  ctx.textBaseline = "bottom";
  for (const m of marks) {
    if (m >= n) continue;
    const mx = padL + (m / n) * plotW;
    ctx.strokeStyle = tokens.borderStrong;
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(mx, padT);
    ctx.lineTo(mx, padT + plotH);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = tokens.muted;
    ctx.fillText(`${m}d`, Math.min(width - 28, mx + 3), height - 3);
  }
}

// ── 6. Basics: Interactive N×N Cosine Heatmap Canvas ─────────────────────────

export function renderCosineHeatmapCanvas(canvas, labels, matrix, selected = { r: 0, c: 1 }) {
  if (!canvas || !matrix || !matrix.length) return null;
  const n = matrix.length;
  const tokens = readThemeTokens();
  const rect = canvas.getBoundingClientRect();
  const availW = Math.max(260, Math.round(rect.width || 520));
  const labelMargin = availW < 420 ? 52 : 76;
  const topMargin = 32;
  const padR = 12;
  const padB = 16;
  const gridSize = Math.max(160, Math.min(availW - labelMargin - padR, 420));
  const cellSize = gridSize / n;
  const cssHeight = Math.round(topMargin + gridSize + padB);

  const { ctx, width, height } = setupHiDpiCanvas(canvas, cssHeight);
  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = tokens.bgRaised;
  ctx.fillRect(0, 0, width, height);

  const gridLeft = labelMargin;
  const gridTop = topMargin;

  // Column & row headers
  ctx.font = `600 11px ${tokens.fontMono}`;
  ctx.fillStyle = tokens.muted;
  for (let i = 0; i < n; i++) {
    const lbl = truncateTextToFit(ctx, labels[i] || `T${i + 1}`, Math.max(28, cellSize - 4));
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(lbl, gridLeft + i * cellSize + cellSize / 2, gridTop - 14);

    ctx.textAlign = "right";
    const rowLbl = truncateTextToFit(ctx, labels[i] || `T${i + 1}`, labelMargin - 8);
    ctx.fillText(rowLbl, gridLeft - 8, gridTop + i * cellSize + cellSize / 2);
  }

  for (let r = 0; r < n; r++) {
    for (let c = 0; c < n; c++) {
      const score = Number(matrix[r][c]) || 0;
      const x = gridLeft + c * cellSize;
      const y = gridTop + r * cellSize;

      // Base surface
      ctx.fillStyle = tokens.bgSecondary;
      ctx.fillRect(x + 1, y + 1, cellSize - 2, cellSize - 2);

      // Token-tinted heat fill using globalAlpha (zero raw hex!)
      const mag = Math.min(1, Math.abs(score));
      ctx.fillStyle = score >= 0 ? tokens.accent : tokens.bad;
      ctx.globalAlpha = r === c ? 0.24 : Math.max(0.05, mag * 0.78);
      ctx.fillRect(x + 1, y + 1, cellSize - 2, cellSize - 2);
      ctx.globalAlpha = 1;

      // Crisp cell border
      ctx.strokeStyle = tokens.border;
      ctx.lineWidth = 1;
      ctx.strokeRect(x + 0.5, y + 0.5, cellSize - 1, cellSize - 1);

      // Selected outline
      if (selected && selected.r === r && selected.c === c) {
        ctx.strokeStyle = tokens.color;
        ctx.lineWidth = 2.5;
        ctx.strokeRect(x + 2, y + 2, cellSize - 4, cellSize - 4);
      }

      // Numeric readout if cell is wide enough
      if (cellSize >= 32) {
        ctx.font = `600 ${cellSize >= 46 ? 11 : 9}px ${tokens.fontMono}`;
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        const useInverse = r !== c && score >= 0.58;
        ctx.fillStyle = useInverse ? tokens.accentInk : tokens.color;
        ctx.fillText(score.toFixed(2), x + cellSize / 2, y + cellSize / 2);
      }
    }
  }

  return { gridLeft, gridTop, gridSize, cellSize, n };
}

export function hitTestHeatmapCell(event, canvas, layout) {
  if (!canvas || !layout) return null;
  const rect = canvas.getBoundingClientRect();
  const contentW = canvas.clientWidth || rect.width;
  const contentH = canvas.clientHeight || rect.height;
  if (contentW <= 0 || contentH <= 0) return null;
  const x = event.clientX - rect.left - (canvas.clientLeft || 0);
  const y = event.clientY - rect.top - (canvas.clientTop || 0);
  const c = Math.floor((x - layout.gridLeft) / layout.cellSize);
  const r = Math.floor((y - layout.gridTop) / layout.cellSize);
  if (r < 0 || c < 0 || r >= layout.n || c >= layout.n) return null;
  return { r, c };
}

// ── 7. Basics: MRL Dimension Retention Curve Canvas ──────────────────────────

export function renderMrlRetentionCanvas(canvas, curve) {
  if (!canvas || !curve || !curve.length) return;
  const tokens = readThemeTokens();
  const { ctx, width, height } = setupHiDpiCanvas(canvas, 220);

  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = tokens.bgRaised;
  ctx.fillRect(0, 0, width, height);

  const padL = 44;
  const padR = 20;
  const padT = 26;
  const padB = 36;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  // Determine Y bounds across bestPos, bestNeg, and margin
  let minY = 0;
  let maxY = 1;
  for (const pt of curve) {
    minY = Math.min(minY, pt.bestNeg, pt.margin, 0);
    maxY = Math.max(maxY, pt.bestPos, pt.margin, 0.8);
  }
  minY = Math.floor(minY * 10) / 10;
  maxY = Math.min(1, Math.ceil(maxY * 10) / 10);
  if (maxY - minY < 0.2) maxY = minY + 0.4;

  const yOf = (val) => padT + plotH - ((val - minY) / (maxY - minY)) * plotH;
  const xOf = (idx) => (curve.length === 1 ? padL + plotW / 2 : padL + (idx / (curve.length - 1)) * plotW);

  // Horizontal grid + Y ticks
  ctx.font = `500 10px ${tokens.fontMono}`;
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  const ticks = 4;
  for (let t = 0; t <= ticks; t++) {
    const val = minY + (t / ticks) * (maxY - minY);
    const y = yOf(val);
    ctx.strokeStyle = tokens.border;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(padL + plotW, y);
    ctx.stroke();
    ctx.fillStyle = tokens.muted;
    ctx.fillText(val.toFixed(2), padL - 6, y);
  }

  // X axis labels
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  curve.forEach((pt, idx) => {
    const x = xOf(idx);
    ctx.fillStyle = tokens.color;
    ctx.font = `600 11px ${tokens.fontMono}`;
    ctx.fillText(`${pt.dim}d`, x, padT + plotH + 8);
    ctx.fillStyle = tokens.muted;
    ctx.font = `500 9px ${tokens.fontMono}`;
    ctx.fillText(`${pt.fp32Bytes}B`, x, padT + plotH + 22);
  });

  const drawSeries = (getter, color, dashed = false) => {
    ctx.strokeStyle = color;
    ctx.lineWidth = 2.5;
    if (dashed) ctx.setLineDash([5, 4]);
    ctx.beginPath();
    curve.forEach((pt, idx) => {
      const x = xOf(idx);
      const y = yOf(getter(pt));
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
    ctx.setLineDash([]);

    curve.forEach((pt, idx) => {
      const x = xOf(idx);
      const y = yOf(getter(pt));
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.arc(x, y, 4.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = tokens.bgRaised;
      ctx.lineWidth = 1.5;
      ctx.stroke();
    });
  };

  drawSeries((p) => p.bestPos, tokens.accent, false);
  drawSeries((p) => p.margin, tokens.good, false);
  drawSeries((p) => p.bestNeg, tokens.warn, true);

  // Legend top
  const legend = [
    { label: "Best Pos", color: tokens.accent },
    { label: "Margin", color: tokens.good },
    { label: "Best Neg", color: tokens.warn },
  ];
  let lx = padL;
  ctx.font = `600 10px ${tokens.fontMono}`;
  ctx.textAlign = "left";
  ctx.textBaseline = "middle";
  for (const item of legend) {
    ctx.fillStyle = item.color;
    ctx.fillRect(lx, 8, 10, 6);
    ctx.fillStyle = tokens.color;
    ctx.fillText(item.label, lx + 14, 11);
    lx += ctx.measureText(item.label).width + 28;
  }
}

// ── 8. Wild: 2D PCA Semantic Constellation & Live Query Compass ──────────────

export function renderConstellationCanvas(
  canvas,
  {
    passages = [],
    points = [],
    queryPoint = null,
    queryScores = [],
    topK = 4,
    selectedIndex = 0,
    hoverIndex = -1,
    clusterColors = null,
  } = {},
) {
  if (!canvas || !points.length) return null;
  const tokens = readThemeTokens();
  const rect = canvas.getBoundingClientRect();
  const narrow = (rect.width || 640) < 460;
  const { ctx, width, height } = setupHiDpiCanvas(canvas, narrow ? 320 : 380);

  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = tokens.bgRaised;
  ctx.fillRect(0, 0, width, height);

  const palette = clusterColors || [tokens.accent, tokens.good, tokens.warn, tokens.bad, tokens.borderStrong];
  const clusterMap = new Map();
  for (const p of passages) {
    const key = p.cluster || "General";
    if (!clusterMap.has(key)) {
      clusterMap.set(key, palette[clusterMap.size % palette.length]);
    }
  }

  // Compute safe world bounds including optional queryPoint
  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;
  const allPts = queryPoint ? [...points, queryPoint] : points;
  for (const pt of allPts) {
    if (pt.x < minX) minX = pt.x;
    if (pt.x > maxX) maxX = pt.x;
    if (pt.y < minY) minY = pt.y;
    if (pt.y > maxY) maxY = pt.y;
  }
  const spanX = Math.max(0.08, maxX - minX);
  const spanY = Math.max(0.08, maxY - minY);
  const padX = narrow ? 28 : 42;
  const padY = 30;
  const toScreen = (pt) => ({
    px: padX + ((pt.x - minX) / spanX) * (width - padX * 2),
    py: height - padY - ((pt.y - minY) / spanY) * (height - padY * 2),
  });

  // Subtle PCA axes crosshair through world origin if visible
  const origin = toScreen({ x: 0, y: 0 });
  ctx.strokeStyle = tokens.border;
  ctx.lineWidth = 1;
  ctx.setLineDash([4, 4]);
  if (origin.px > padX && origin.px < width - padX) {
    ctx.beginPath();
    ctx.moveTo(origin.px, 14);
    ctx.lineTo(origin.px, height - 14);
    ctx.stroke();
  }
  if (origin.py > 14 && origin.py < height - 14) {
    ctx.beginPath();
    ctx.moveTo(14, origin.py);
    ctx.lineTo(width - 14, origin.py);
    ctx.stroke();
  }
  ctx.setLineDash([]);

  const screenNodes = points.map((pt, idx) => {
    const pos = toScreen(pt);
    const cluster = passages[idx]?.cluster || "General";
    return {
      index: idx,
      px: pos.px,
      py: pos.py,
      cluster,
      color: clusterMap.get(cluster) || tokens.accent,
      score: queryScores[idx] ?? null,
    };
  });

  // Soft cluster centroid halos
  const clusterGroups = new Map();
  for (const node of screenNodes) {
    if (!clusterGroups.has(node.cluster)) clusterGroups.set(node.cluster, []);
    clusterGroups.get(node.cluster).push(node);
  }
  for (const [clusterName, nodes] of clusterGroups.entries()) {
    if (nodes.length < 2) continue;
    const cx = nodes.reduce((s, n) => s + n.px, 0) / nodes.length;
    const cy = nodes.reduce((s, n) => s + n.py, 0) / nodes.length;
    const rad = Math.max(26, ...nodes.map((n) => Math.hypot(n.px - cx, n.py - cy) + 14));
    ctx.fillStyle = clusterMap.get(clusterName) || tokens.accent;
    ctx.globalAlpha = 0.08;
    ctx.beginPath();
    ctx.arc(cx, cy, Math.min(rad, Math.min(width, height) * 0.34), 0, Math.PI * 2);
    ctx.fill();
    ctx.globalAlpha = 1;
  }

  // Live Query Compass attraction rays to top-K nearest neighbors
  let queryScreen = null;
  const topNeighborSet = new Set();
  if (queryPoint && queryScores.length === points.length) {
    queryScreen = toScreen(queryPoint);
    const ranked = queryScores
      .map((score, idx) => ({ idx, score }))
      .sort((a, b) => b.score - a.score)
      .slice(0, Math.max(1, topK));

    ranked.forEach((hit, rankIdx) => {
      topNeighborSet.add(hit.idx);
      const target = screenNodes[hit.idx];
      const strength = Math.max(0.15, Math.min(1, (hit.score + 0.1) / 0.85));
      ctx.strokeStyle = rankIdx === 0 ? tokens.good : tokens.accent;
      ctx.lineWidth = rankIdx === 0 ? 3.2 : 1.5 + strength * 1.4;
      ctx.globalAlpha = rankIdx === 0 ? 0.92 : 0.45 + strength * 0.35;
      ctx.beginPath();
      ctx.moveTo(queryScreen.px, queryScreen.py);
      ctx.lineTo(target.px, target.py);
      ctx.stroke();
      ctx.globalAlpha = 1;

      // Midpoint cosine badge for top 2 rays
      if (rankIdx < 2) {
        const mx = (queryScreen.px + target.px) / 2;
        const my = (queryScreen.py + target.py) / 2;
        const txt = hit.score.toFixed(2);
        ctx.font = `700 10px ${tokens.fontMono}`;
        const tw = ctx.measureText(txt).width + 8;
        ctx.fillStyle = tokens.bgRaised;
        ctx.fillRect(mx - tw / 2, my - 8, tw, 16);
        ctx.strokeStyle = rankIdx === 0 ? tokens.good : tokens.accent;
        ctx.lineWidth = 1;
        ctx.strokeRect(mx - tw / 2, my - 8, tw, 16);
        ctx.fillStyle = rankIdx === 0 ? tokens.good : tokens.accent;
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(txt, mx, my);
      }
    });
  }

  // Draw passage nodes
  for (const node of screenNodes) {
    const isSel = node.index === selectedIndex;
    const isHover = node.index === hoverIndex;
    const isTop = topNeighborSet.has(node.index);
    const r = isSel ? 8.5 : isTop ? 7.5 : isHover ? 7.5 : 5.8;

    ctx.fillStyle = node.color;
    ctx.beginPath();
    ctx.arc(node.px, node.py, r, 0, Math.PI * 2);
    ctx.fill();

    ctx.strokeStyle = isSel ? tokens.color : tokens.bgRaised;
    ctx.lineWidth = isSel ? 2.5 : 1.5;
    ctx.stroke();

    if (isSel) {
      ctx.strokeStyle = tokens.accent;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(node.px, node.py, r + 4, 0, Math.PI * 2);
      ctx.stroke();
    }
  }

  // Draw Query Compass star
  if (queryScreen) {
    const { px, py } = queryScreen;
    ctx.fillStyle = tokens.color;
    ctx.strokeStyle = tokens.bgRaised;
    ctx.lineWidth = 2;
    ctx.beginPath();
    for (let i = 0; i < 10; i++) {
      const ang = (Math.PI / 5) * i - Math.PI / 2;
      const rad = i % 2 === 0 ? 11 : 5;
      const sx = px + Math.cos(ang) * rad;
      const sy = py + Math.sin(ang) * rad;
      if (i === 0) ctx.moveTo(sx, sy);
      else ctx.lineTo(sx, sy);
    }
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
  }

  // Place collision-free labels for key nodes (selected + top neighbors + cluster reps on narrow, or all short IDs)
  ctx.font = `600 10px ${tokens.fontMono}`;
  const labelCandidates = [];
  for (const node of screenNodes) {
    const p = passages[node.index];
    const isImportant = node.index === selectedIndex || topNeighborSet.has(node.index) || !narrow;
    if (!isImportant) continue;
    const shortText = narrow ? (p?.id || `P${node.index + 1}`) : `${p?.id || `P${node.index + 1}`}`;
    const w = Math.ceil(ctx.measureText(shortText).width) + 8;
    labelCandidates.push({ node, text: shortText, px: node.px, py: node.py, w, h: 16 });
  }
  if (queryScreen) {
    const qText = "QUERY ★";
    const w = Math.ceil(ctx.measureText(qText).width) + 10;
    labelCandidates.unshift({ node: null, text: qText, px: queryScreen.px, py: queryScreen.py, w, h: 18, isQuery: true });
  }

  const boxes = computeLabelBoxes(labelCandidates, width, height, { pad: 6 });
  labelCandidates.forEach((cand, i) => {
    const b = boxes[i];
    ctx.fillStyle = cand.isQuery ? tokens.color : tokens.bgRaised;
    ctx.globalAlpha = cand.isQuery ? 0.94 : 0.88;
    ctx.fillRect(b.x, b.y, b.w, b.h);
    ctx.globalAlpha = 1;
    ctx.strokeStyle = cand.isQuery ? tokens.color : tokens.border;
    ctx.lineWidth = 1;
    ctx.strokeRect(b.x, b.y, b.w, b.h);

    ctx.fillStyle = cand.isQuery ? tokens.bgRaised : tokens.color;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(cand.text, b.x + b.w / 2, b.y + b.h / 2 + 0.5);
  });

  return { width, height, screenNodes, queryScreen, clusterMap };
}

export function hitTestConstellationNode(event, canvas, layout, maxRadius = 22) {
  if (!canvas || !layout || !layout.screenNodes?.length) return -1;
  const rect = canvas.getBoundingClientRect();
  const x = event.clientX - rect.left - (canvas.clientLeft || 0);
  const y = event.clientY - rect.top - (canvas.clientTop || 0);
  let bestIdx = -1;
  let bestDist = maxRadius;
  for (const node of layout.screenNodes) {
    const d = Math.hypot(node.px - x, node.py - y);
    if (d < bestDist) {
      bestDist = d;
      bestIdx = node.index;
    }
  }
  return bestIdx;
}

// ── 9. Multi-Model: Stage 1 → Stage 2 Rank-Shift Bump Chart Canvas ───────────

export function renderBumpChartCanvas(canvas, shifts) {
  if (!canvas || !shifts || !shifts.length) return;
  const tokens = readThemeTokens();
  const rect = canvas.getBoundingClientRect();
  const narrow = (rect.width || 640) < 480;
  const rowH = narrow ? 38 : 40;
  const padT = 36;
  const padB = 18;
  const cssHeight = Math.max(200, padT + shifts.length * rowH + padB);
  const { ctx, width, height } = setupHiDpiCanvas(canvas, cssHeight);

  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = tokens.bgRaised;
  ctx.fillRect(0, 0, width, height);

  const sidePad = narrow ? 10 : 18;
  const leftLabelW = narrow ? Math.floor(width * 0.31) : Math.floor(width * 0.33);
  const rightLabelW = leftLabelW;
  const leftX = sidePad + leftLabelW + 14;
  const rightX = width - sidePad - rightLabelW - 14;

  // Column headers (compact + truncated on narrow 360px viewports to guarantee zero overlap)
  const maxHeaderW = Math.max(40, Math.floor((width - sidePad * 2) / 2) - 6);
  const leftHeader = narrow ? "S1: MBERT" : "STAGE 1: MODERNBERT-EMBED";
  const rightHeader = narrow ? "S2: RERANK" : "STAGE 2: CROSS-ENCODER";
  ctx.font = `700 11px ${tokens.fontMono}`;
  ctx.fillStyle = tokens.muted;
  ctx.textBaseline = "top";
  ctx.textAlign = "left";
  ctx.fillText(truncateTextToFit(ctx, leftHeader, maxHeaderW), sidePad, 10);
  ctx.textAlign = "right";
  ctx.fillText(truncateTextToFit(ctx, rightHeader, maxHeaderW), width - sidePad, 10);

  const yOfRank = (rank) => padT + (rank - 1) * rowH + rowH / 2;

  // Smooth cubic Bezier rank-shift ribbons
  for (const row of shifts) {
    const y1 = yOfRank(row.stage1Rank);
    const y2 = yOfRank(row.stage2Rank);
    const cx1 = leftX + (rightX - leftX) * 0.42;
    const cx2 = leftX + (rightX - leftX) * 0.58;
    const strokeColor = row.rankDelta > 0 ? tokens.good : row.rankDelta < 0 ? tokens.bad : tokens.muted;

    ctx.strokeStyle = strokeColor;
    ctx.lineWidth = row.stage2Rank === 1 ? 3.5 : row.rankDelta !== 0 ? 2.5 : 1.5;
    ctx.globalAlpha = row.rankDelta !== 0 || row.stage2Rank === 1 ? 0.85 : 0.42;
    ctx.beginPath();
    ctx.moveTo(leftX, y1);
    ctx.bezierCurveTo(cx1, y1, cx2, y2, rightX, y2);
    ctx.stroke();
    ctx.globalAlpha = 1;

    // Endpoints
    for (const [ex, ey] of [[leftX, y1], [rightX, y2]]) {
      ctx.fillStyle = strokeColor;
      ctx.beginPath();
      ctx.arc(ex, ey, row.stage2Rank === 1 ? 5.5 : 4.2, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = tokens.bgRaised;
      ctx.lineWidth = 1.5;
      ctx.stroke();
    }

    // Left label (Stage 1 rank + short title + cosine)
    ctx.font = `600 11px ${tokens.fontMono}`;
    ctx.fillStyle = tokens.color;
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    const leftText = `#${row.stage1Rank} ${row.id} ${row.title}`;
    ctx.fillText(truncateTextToFit(ctx, leftText, leftLabelW), sidePad, y1 - 6);
    ctx.font = `500 10px ${tokens.fontMono}`;
    ctx.fillStyle = tokens.muted;
    ctx.fillText(`cos ${row.stage1Score.toFixed(3)}`, sidePad, y1 + 8);

    // Right label (Stage 2 rank + delta + logit)
    ctx.font = `600 11px ${tokens.fontMono}`;
    ctx.fillStyle = strokeColor;
    ctx.textAlign = "right";
    const deltaStr = row.rankDelta > 0 ? `+${row.rankDelta} ▲` : row.rankDelta < 0 ? `${row.rankDelta} ▼` : "0 •";
    const rightText = `#${row.stage2Rank} ${row.id} (${deltaStr})`;
    ctx.fillText(truncateTextToFit(ctx, rightText, rightLabelW), width - sidePad, y2 - 6);
    ctx.font = `500 10px ${tokens.fontMono}`;
    ctx.fillStyle = tokens.muted;
    ctx.fillText(`logit ${row.stage2Logit.toFixed(2)}`, width - sidePad, y2 + 8);
  }
}

// ── 9b. Wild: Needle-in-a-Long-Document Position Chart ───────────────────────

/**
 * Plot query→document cosine as the needle moves through a long document.
 * points: [{ pos (0..1), full, clip, usedTokens, clipTokens, needleTokenPos }]
 * Draws the full-context series (accent) and the 512-token clipped series (warn, dashed), plus a
 * vertical marker where the 512-token horizon falls inside the document.
 */
export function renderNeedleChart(canvas, points, { baseline = null, horizonFrac = null } = {}) {
  if (!canvas || !points || !points.length) return;
  const tokens = readThemeTokens();
  const rect = canvas.getBoundingClientRect();
  const narrow = (rect.width || 640) < 460;
  const { ctx, width, height } = setupHiDpiCanvas(canvas, narrow ? 220 : 250);
  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = tokens.bgRaised;
  ctx.fillRect(0, 0, width, height);

  const padL = 44;
  const padR = 16;
  const padT = 30;
  const padB = 34;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  const vals = points.flatMap((p) => [p.full, p.clip]).filter((v) => Number.isFinite(v));
  if (Number.isFinite(baseline)) vals.push(baseline);
  let minY = Math.min(...vals);
  let maxY = Math.max(...vals);
  const span = Math.max(0.08, maxY - minY);
  minY = Math.floor((minY - span * 0.15) * 50) / 50;
  maxY = Math.ceil((maxY + span * 0.15) * 50) / 50;
  const yOf = (v) => padT + plotH - ((v - minY) / (maxY - minY)) * plotH;
  const xOf = (pos) => padL + Math.max(0, Math.min(1, pos)) * plotW;

  ctx.font = `500 10px ${tokens.fontMono}`;
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (let t = 0; t <= 4; t++) {
    const v = minY + (t / 4) * (maxY - minY);
    const y = yOf(v);
    ctx.strokeStyle = tokens.border;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(padL + plotW, y);
    ctx.stroke();
    ctx.fillStyle = tokens.muted;
    ctx.fillText(v.toFixed(2), padL - 6, y);
  }

  // 512-token horizon marker
  if (Number.isFinite(horizonFrac) && horizonFrac > 0 && horizonFrac < 1) {
    const hx = xOf(horizonFrac);
    ctx.strokeStyle = tokens.bad;
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    ctx.moveTo(hx, padT);
    ctx.lineTo(hx, padT + plotH);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = tokens.bad;
    ctx.textAlign = hx > width - 90 ? "right" : "left";
    ctx.textBaseline = "top";
    ctx.fillText("512-token horizon", hx + (hx > width - 90 ? -4 : 4), padT + 2);
  }

  // Baseline (needle-free document)
  if (Number.isFinite(baseline)) {
    const by = yOf(baseline);
    ctx.strokeStyle = tokens.muted;
    ctx.setLineDash([2, 4]);
    ctx.beginPath();
    ctx.moveTo(padL, by);
    ctx.lineTo(padL + plotW, by);
    ctx.stroke();
    ctx.setLineDash([]);
  }

  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  ctx.fillStyle = tokens.color;
  ctx.font = `600 10px ${tokens.fontMono}`;
  for (const p of points) {
    ctx.fillText(`${Math.round(p.pos * 100)}%`, xOf(p.pos), padT + plotH + 8);
  }

  const drawSeries = (key, color, dashed) => {
    const pts = points.filter((p) => Number.isFinite(p[key]));
    if (!pts.length) return;
    ctx.strokeStyle = color;
    ctx.lineWidth = 2.5;
    if (dashed) ctx.setLineDash([6, 4]);
    ctx.beginPath();
    pts.forEach((p, i) => {
      const x = xOf(p.pos);
      const y = yOf(p[key]);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
    ctx.setLineDash([]);
    for (const p of pts) {
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.arc(xOf(p.pos), yOf(p[key]), 4.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = tokens.bgRaised;
      ctx.lineWidth = 1.5;
      ctx.stroke();
    }
  };
  drawSeries("clip", tokens.warn, true);
  drawSeries("full", tokens.accent, false);

  const legend = [
    { label: narrow ? "Full ctx" : "Full context (ModernBERT)", color: tokens.accent },
    { label: narrow ? "512 clip" : "Clipped at 512 tokens", color: tokens.warn },
  ];
  if (Number.isFinite(baseline)) legend.push({ label: narrow ? "No needle" : "No-needle baseline", color: tokens.muted });
  let lx = padL;
  ctx.font = `600 10px ${tokens.fontMono}`;
  ctx.textAlign = "left";
  ctx.textBaseline = "middle";
  for (const item of legend) {
    ctx.fillStyle = item.color;
    ctx.fillRect(lx, 9, 10, 6);
    ctx.fillStyle = tokens.color;
    const label = truncateTextToFit(ctx, item.label, Math.max(40, width - lx - 30));
    ctx.fillText(label, lx + 14, 12);
    lx += ctx.measureText(label).width + 26;
    if (lx > width - 40) break;
  }
}

// ── 10. Tracked Blob URL Downloads & XSS-Safe DOM Helpers ────────────────────

const trackedUrls = new Set();

export function revokePendingDownloads() {
  for (const url of trackedUrls) {
    try {
      URL.revokeObjectURL(url);
    } catch { /* ignore */ }
  }
  trackedUrls.clear();
}

export function triggerTrackedDownload(content, filename, mimeType = "text/plain;charset=utf-8") {
  const blob = content instanceof Blob ? content : new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  trackedUrls.add(url);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.rel = "noopener";
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => {
    if (trackedUrls.has(url)) {
      URL.revokeObjectURL(url);
      trackedUrls.delete(url);
    }
  }, 15_000);
}

export function exportCanvasPng(canvas, filename) {
  return new Promise((resolve, reject) => {
    if (!canvas || typeof canvas.toBlob !== "function") {
      reject(new Error("Canvas export is unavailable."));
      return;
    }
    canvas.toBlob((blob) => {
      if (!blob) {
        reject(new Error("Could not encode PNG image."));
        return;
      }
      triggerTrackedDownload(blob, filename, "image/png");
      resolve(true);
    }, "image/png");
  });
}

export function clearEl(node) {
  if (!node) return;
  while (node.firstChild) node.removeChild(node.firstChild);
}

export function el(tag, attrs = null, ...children) {
  const node = document.createElement(tag);
  if (attrs) {
    for (const [k, v] of Object.entries(attrs)) {
      if (v === null || v === undefined || v === false) continue;
      if (k === "className") node.className = String(v);
      else if (k === "textContent") node.textContent = String(v);
      else if (k === "style" && typeof v === "object") Object.assign(node.style, v);
      else if (k.startsWith("on") && typeof v === "function") node.addEventListener(k.slice(2).toLowerCase(), v);
      else if (v === true) node.setAttribute(k, "");
      else node.setAttribute(k, String(v));
    }
  }
  for (const child of children) {
    if (child == null || child === false) continue;
    if (typeof child === "string" || typeof child === "number") {
      node.appendChild(document.createTextNode(String(child)));
    } else {
      node.appendChild(child);
    }
  }
  return node;
}
