// Front-end lifecycle-safe Web Worker clients, HiDPI Canvas 2D visualizers
// (512-d sparkline + histogram, token scaling chart, 2D PCA constellation, needle-depth chart),
// drag-drop/paste wiring, and XSS-safe DOM helpers for Jina Embeddings v2 Small EN + MS MARCO Reranker.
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
  WASM_MEASURED_CEILING,
  WASM_SIZE_MB,
} from "./jina-core.mjs";

const JINA_WORKER_URL = new URL("./worker.js", import.meta.url);
const RERANKER_WORKER_URL = new URL("./reranker-worker.js", import.meta.url);

function makeDisposedError(reason) {
  const err = new Error(reason);
  err.isDisposed = true;
  return err;
}

// ── 1. Jina Embeddings v2 Small EN Worker Client ─────────────────────────────

export class JinaEngine {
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
    this.wasmCeiling = WASM_MEASURED_CEILING;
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
      ? this._workerFactory(JINA_WORKER_URL)
      : new Worker(JINA_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "Jina v2 Small EN worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("Jina v2 Small EN worker sent an unreadable message"));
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
      this.wasmCeiling = msg.wasmCeiling ?? WASM_MEASURED_CEILING;
      const info = {
        device: this.device,
        dtype: this.dtype,
        sizeMB: this.sizeMB,
        pooling: this.pooling,
        dim: this.dim,
        maxContextTokens: this.maxContextTokens,
        wasmCeiling: this.wasmCeiling,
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
        nanCount: msg.nanCount ?? 0,
        tokenCounts: msg.tokenCounts || [],
        usedTokenCounts: msg.usedTokenCounts || [],
        truncatedFlags: msg.truncatedFlags || [],
        clampedFlags: msg.clampedFlags || [],
        truncatedPreviews: msg.truncatedPreviews || [],
        dim: msg.dim ?? this.dim,
        ms: msg.ms ?? 0,
        device: msg.device || this.device,
        dtype: msg.dtype || this.dtype,
        pooling: msg.pooling || this.pooling,
        maxTokens: msg.maxTokens ?? this.wasmCeiling,
      });
      this._pumpQueue();
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "Jina v2 Small EN worker error");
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

  /** Coalesced load() for Jina Embeddings v2 Small EN (WASM q8, 32.77 MB). */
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
        wasmCeiling: this.wasmCeiling,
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

  /** Embed an array of texts via mean pooling + L2 norm (strictly FIFO-serialized). */
  embed(texts, { maxTokens = null } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Jina Embeddings v2 Small EN is not initialised yet."));
    }
    const list = Array.isArray(texts) ? texts.map((t) => String(t ?? "")) : [String(texts ?? "")];
    const id = ++this._id;
    const payload = {
      type: "embed",
      id,
      texts: list,
      maxTokens,
    };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, resolve, reject });
      this._pumpQueue();
    });
  }

  /** Terminate worker and immediately reject every queued/in-flight/load promise with isDisposed=true. */
  dispose(reason = "Jina Embeddings v2 Small EN released from memory") {
    this._teardownWorker(makeDisposedError(reason), { sendDispose: true });
  }
}

// ── 2. Stage 2 MS MARCO Cross-Encoder Reranker Client ────────────────────────

export class RerankerStageClient {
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
      onFatal(
        new Error(e?.message || "MS MARCO MiniLM reranker worker crashed or failed to start"),
      );
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("MS MARCO MiniLM reranker worker sent an unreadable message"));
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
        nanCount: msg.nanCount ?? 0,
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

  /** Coalesced load() for Stage 2 MS MARCO MiniLM Cross-Encoder (22.7 MB WASM q8). */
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

  /** Score (query, passage) pairs through the cross-encoder in FIFO order. */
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

  /** Terminate worker and immediately reject every queued/in-flight/load promise with isDisposed=true. */
  dispose(reason = "MS MARCO MiniLM reranker released from memory") {
    this._teardownWorker(makeDisposedError(reason), { sendDispose: true });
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
  const height = Math.max(130, Math.round(cssHeight || rect.height || 240));
  const dpr = Math.min(
    2.5,
    Math.max(1, (typeof window !== "undefined" ? window.devicePixelRatio : 1) || 1),
  );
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
 * Place rectangular label boxes near anchor points (px, py) inside [pad, width - pad]
 * x [pad, height - pad] with zero overlaps.
 */
export function computeLabelBoxes(items, width, height, { pad = 8 } = {}) {
  const placed = [];
  const offsets = [
    [10, -12],
    [10, 14],
    [-10, -12],
    [-10, 14],
    [0, -24],
    [0, 24],
    [14, 0],
    [-14, 0],
    [12, -28],
    [12, 28],
    [-12, -28],
    [-12, 28],
  ];

  const overlapsAny = (box) => {
    for (const p of placed) {
      if (
        !(box.x + box.w + 2 <= p.x || p.x + p.w + 2 <= box.x || box.y + box.h + 2 <= p.y ||
          p.y + p.h + 2 <= box.y)
      ) {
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
      const rawY = item.py + dy - h / 2;
      const x = Math.max(pad, Math.min(width - pad - w, rawX));
      const y = Math.max(pad, Math.min(height - pad - h, rawY));
      const candidate = { x, y, w, h };
      if (!overlapsAny(candidate)) {
        chosen = candidate;
        break;
      }
    }

    if (!chosen) {
      outer: for (
        let stepY = 0;
        stepY <= height - pad * 2 - h;
        stepY += Math.max(6, Math.floor(h * 0.75))
      ) {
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

// ── 5. 512-d Vector Sparkline + Histogram Canvas ─────────────────────────────

export function renderVectorSparklineHistogram(
  canvas,
  vec,
  stats,
  { title = "512-d Vector Sparkline & Value Histogram" } = {},
) {
  if (!canvas || !vec || !vec.length) return;
  const tokens = readThemeTokens();
  const { ctx, width, height } = setupHiDpiCanvas(canvas, 210);

  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = tokens.bgRaised;
  ctx.fillRect(0, 0, width, height);

  const padL = 12;
  const padR = 12;
  const plotW = width - padL - padR;

  ctx.font = `600 11px ${tokens.fontMono}`;
  ctx.fillStyle = tokens.muted;
  ctx.textBaseline = "top";
  ctx.fillText(truncateTextToFit(ctx, title, plotW), padL, 8);

  // Top half: 512-d signed sparkline
  const sparkTop = 26;
  const sparkH = 74;
  const midY = sparkTop + sparkH / 2;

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
  const halfH = sparkH / 2 - 4;

  for (let i = 0; i < n; i++) {
    const v = Number(vec[i]) || 0;
    const h = (Math.abs(v) / maxAbs) * halfH;
    const x = padL + i * step;
    ctx.fillStyle = v >= 0 ? tokens.accent : tokens.warn;
    ctx.globalAlpha = 0.85;
    if (v >= 0) ctx.fillRect(x, midY - h, barW, Math.max(1, h));
    else ctx.fillRect(x, midY, barW, Math.max(1, h));
  }
  ctx.globalAlpha = 1;

  // Divider + Histogram label
  const histLabelY = sparkTop + sparkH + 10;
  ctx.font = `600 10px ${tokens.fontMono}`;
  ctx.fillStyle = tokens.muted;
  ctx.textBaseline = "top";
  const histRange = stats
    ? `Distribution (${stats.histogram.length} bins · [${stats.histMin.toFixed(3)}, ${
      stats.histMax.toFixed(3)
    }])`
    : "Value distribution";
  ctx.fillText(truncateTextToFit(ctx, histRange, plotW), padL, histLabelY);

  const histTop = histLabelY + 16;
  const histH = height - histTop - 16;
  const bins = stats?.histogram || [];
  const maxCount = Math.max(1, ...bins);
  const binW = bins.length ? plotW / bins.length : plotW;

  for (let b = 0; b < bins.length; b++) {
    const bh = (bins[b] / maxCount) * Math.max(10, histH - 4);
    const bx = padL + b * binW + 2;
    const bw = Math.max(3, binW - 4);
    const by = histTop + histH - bh;
    ctx.fillStyle = b < bins.length / 2 ? tokens.warn : tokens.accent;
    ctx.globalAlpha = 0.82;
    ctx.fillRect(bx, by, bw, Math.max(2, bh));
  }
  ctx.globalAlpha = 1;

  ctx.strokeStyle = tokens.border;
  ctx.beginPath();
  ctx.moveTo(padL, histTop + histH);
  ctx.lineTo(padL + plotW, histTop + histH);
  ctx.stroke();
}

// ── 6. Basics: Token Scaling Latency Chart ───────────────────────────────────

export function renderTokenScalingCanvas(canvas, rows) {
  if (!canvas || !rows || !rows.length) return;
  const tokens = readThemeTokens();
  const { ctx, width, height } = setupHiDpiCanvas(canvas, 210);

  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = tokens.bgRaised;
  ctx.fillRect(0, 0, width, height);

  const padL = 14;
  const padR = 14;
  const padT = 26;
  const padB = 34;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  ctx.font = `600 11px ${tokens.fontMono}`;
  ctx.fillStyle = tokens.muted;
  ctx.textBaseline = "top";
  ctx.fillText(
    truncateTextToFit(ctx, "Live WASM latency across sequence lengths (ms)", plotW),
    padL,
    7,
  );

  const maxMs = Math.max(50, ...rows.map((r) => r.ms || 0));
  const slotW = plotW / rows.length;
  const barW = Math.min(48, Math.max(18, slotW * 0.56));

  ctx.strokeStyle = tokens.border;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(padL, padT + plotH);
  ctx.lineTo(padL + plotW, padT + plotH);
  ctx.stroke();

  rows.forEach((row, idx) => {
    const cx = padL + slotW * (idx + 0.5);
    const bh = Math.max(4, ((row.ms || 0) / maxMs) * (plotH - 18));
    const bx = cx - barW / 2;
    const by = padT + plotH - bh;
    ctx.fillStyle = row.actualTok > 512 ? tokens.good : tokens.accent;
    ctx.globalAlpha = 0.88;
    ctx.fillRect(bx, by, barW, bh);
    ctx.globalAlpha = 1;

    ctx.font = `600 10px ${tokens.fontMono}`;
    ctx.fillStyle = tokens.color;
    ctx.textAlign = "center";
    ctx.textBaseline = "bottom";
    ctx.fillText(`${row.ms}ms`, cx, by - 3);

    ctx.fillStyle = tokens.muted;
    ctx.textBaseline = "top";
    ctx.fillText(`${row.actualTok}t`, cx, padT + plotH + 6);
  });
  ctx.textAlign = "start";
}

// ── 7. 2D PCA Constellation Canvas (Practical & Wild, Collision-Free @360px) ─

export function renderPcaCanvas(
  canvas,
  points,
  queryPoint = null,
  {
    title = "2D PCA Semantic Map",
    connectChain = false,
  } = {},
) {
  if (!canvas || !points || !points.length) return;
  const tokens = readThemeTokens();
  const isNarrow = (canvas.getBoundingClientRect().width || 640) < 440;
  const { ctx, width, height } = setupHiDpiCanvas(canvas, isNarrow ? 255 : 290);

  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = tokens.bgRaised;
  ctx.fillRect(0, 0, width, height);

  const padL = 24;
  const padR = 24;
  const padT = 30;
  const padB = 24;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  const all = queryPoint ? [...points, queryPoint] : [...points];
  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;
  for (const p of all) {
    if (p.x < minX) minX = p.x;
    if (p.x > maxX) maxX = p.x;
    if (p.y < minY) minY = p.y;
    if (p.y > maxY) maxY = p.y;
  }
  const spanX = Math.max(0.05, maxX - minX) * 1.24;
  const spanY = Math.max(0.05, maxY - minY) * 1.24;
  const midX = (minX + maxX) / 2;
  const midY = (minY + maxY) / 2;

  const toPx = (pt) => ({
    px: padL + ((pt.x - (midX - spanX / 2)) / spanX) * plotW,
    py: padT + (1 - (pt.y - (midY - spanY / 2)) / spanY) * plotH,
  });

  // Subtle frame & crosshairs
  ctx.strokeStyle = tokens.border;
  ctx.lineWidth = 1;
  ctx.strokeRect(padL, padT, plotW, plotH);
  const centerPx = toPx({ x: midX, y: midY });
  ctx.setLineDash([4, 4]);
  ctx.beginPath();
  ctx.moveTo(padL, centerPx.py);
  ctx.lineTo(padL + plotW, centerPx.py);
  ctx.moveTo(centerPx.px, padT);
  ctx.lineTo(centerPx.px, padT + plotH);
  ctx.stroke();
  ctx.setLineDash([]);

  ctx.font = `600 11px ${tokens.fontMono}`;
  ctx.fillStyle = tokens.muted;
  ctx.textBaseline = "top";
  ctx.fillText(truncateTextToFit(ctx, title, width - 20), 10, 8);

  const palette = [tokens.accent, tokens.good, tokens.warn, tokens.bad, tokens.borderStrong];

  if (connectChain) {
    const chain = points.filter((p) => p.chainOrder != null).sort((a, b) =>
      a.chainOrder - b.chainOrder
    );
    if (chain.length >= 2) {
      ctx.strokeStyle = tokens.accent;
      ctx.lineWidth = 2;
      ctx.beginPath();
      chain.forEach((pt, idx) => {
        const c = toPx(pt);
        if (idx === 0) ctx.moveTo(c.px, c.py);
        else ctx.lineTo(c.px, c.py);
      });
      ctx.stroke();
    }
  }

  const labelFont = isNarrow ? `500 10px ${tokens.fontBody}` : `500 11px ${tokens.fontBody}`;
  ctx.font = labelFont;
  const maxLabelW = isNarrow ? 112 : 155;
  const anchorItems = [];

  points.forEach((pt, i) => {
    const c = toPx(pt);
    const col = pt.colorRole === "good"
      ? tokens.good
      : pt.colorRole === "warn"
      ? tokens.warn
      : pt.colorRole === "bad"
      ? tokens.bad
      : palette[(pt.clusterId ? pt.clusterId - 1 : i) % palette.length];
    const r = pt.radius ?? (isNarrow ? 6 : 7);

    ctx.fillStyle = col;
    ctx.beginPath();
    ctx.arc(c.px, c.py, r, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = tokens.bgRaised;
    ctx.lineWidth = 1.5;
    ctx.stroke();

    const lbl = truncateTextToFit(ctx, pt.label || `P${i + 1}`, maxLabelW);
    const w = Math.ceil(ctx.measureText(lbl).width) + 10;
    anchorItems.push({ px: c.px, py: c.py, w, h: 18, lbl, col });
  });

  if (queryPoint) {
    const q = toPx(queryPoint);
    ctx.strokeStyle = tokens.bad;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(q.px, q.py, 9, 0, Math.PI * 2);
    ctx.moveTo(q.px - 13, q.py);
    ctx.lineTo(q.px + 13, q.py);
    ctx.moveTo(q.px, q.py - 13);
    ctx.lineTo(q.px, q.py + 13);
    ctx.stroke();

    const qLbl = truncateTextToFit(ctx, queryPoint.label || "Query", maxLabelW);
    const qw = Math.ceil(ctx.measureText(qLbl).width) + 10;
    anchorItems.push({
      px: q.px,
      py: q.py,
      w: qw,
      h: 18,
      lbl: qLbl,
      col: tokens.bad,
      isQuery: true,
    });
  }

  const boxes = computeLabelBoxes(anchorItems, width, height, { pad: 8 });
  ctx.font = labelFont;
  ctx.textBaseline = "middle";
  boxes.forEach((box, idx) => {
    const item = anchorItems[idx];
    ctx.fillStyle = tokens.bgRaised;
    ctx.globalAlpha = 0.92;
    ctx.fillRect(box.x, box.y, box.w, box.h);
    ctx.globalAlpha = 1;
    ctx.strokeStyle = item.isQuery ? tokens.bad : tokens.border;
    ctx.lineWidth = 1;
    ctx.strokeRect(box.x, box.y, box.w, box.h);

    ctx.fillStyle = item.isQuery ? tokens.bad : tokens.color;
    ctx.fillText(item.lbl, box.x + 5, box.y + box.h / 2 + 0.5);
  });
}

// ── 8. Wild: Needle Depth Cosine Sensitivity Chart ───────────────────────────

export function renderNeedleDepthCanvas(canvas, depthRows) {
  if (!canvas || !depthRows || !depthRows.length) return;
  const tokens = readThemeTokens();
  const isNarrow = (canvas.getBoundingClientRect().width || 640) < 440;
  const { ctx, width, height } = setupHiDpiCanvas(canvas, isNarrow ? 215 : 230);

  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = tokens.bgRaised;
  ctx.fillRect(0, 0, width, height);

  const padL = 42;
  const padR = 16;
  const padT = 32;
  const padB = 34;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  ctx.font = `600 11px ${tokens.fontMono}`;
  ctx.fillStyle = tokens.muted;
  ctx.textBaseline = "top";
  ctx.fillText(
    truncateTextToFit(ctx, "Query cosine vs needle depth: Full ALiBi vs 512-tok clip", width - 20),
    10,
    8,
  );

  const vals = depthRows.flatMap((r) => [r.fullCos, r.clipCos]);
  const minV = Math.max(0, Math.min(...vals) - 0.05);
  const maxV = Math.min(1, Math.max(...vals) + 0.05);
  const spanV = Math.max(0.08, maxV - minV);

  const yOf = (v) => padT + (1 - (v - minV) / spanV) * plotH;
  const slotW = plotW / depthRows.length;

  ctx.strokeStyle = tokens.border;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(padL, padT);
  ctx.lineTo(padL, padT + plotH);
  ctx.lineTo(padL + plotW, padT + plotH);
  ctx.stroke();

  // Y ticks
  ctx.font = `500 10px ${tokens.fontMono}`;
  ctx.fillStyle = tokens.muted;
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  [minV, (minV + maxV) / 2, maxV].forEach((v) => {
    const y = yOf(v);
    ctx.fillText(v.toFixed(2), padL - 5, y);
  });
  ctx.textAlign = "start";

  const drawSeries = (key, color, dashed) => {
    ctx.strokeStyle = color;
    ctx.lineWidth = 2.2;
    ctx.setLineDash(dashed ? [5, 4] : []);
    ctx.beginPath();
    depthRows.forEach((r, idx) => {
      const x = padL + slotW * (idx + 0.5);
      const y = yOf(r[key]);
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
    ctx.setLineDash([]);

    depthRows.forEach((r, idx) => {
      const x = padL + slotW * (idx + 0.5);
      const y = yOf(r[key]);
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.arc(x, y, 5, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = tokens.bgRaised;
      ctx.lineWidth = 1.5;
      ctx.stroke();
    });
  };

  drawSeries("clipCos", tokens.warn, true);
  drawSeries("fullCos", tokens.good, false);

  ctx.font = `600 10px ${tokens.fontMono}`;
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  depthRows.forEach((r, idx) => {
    const x = padL + slotW * (idx + 0.5);
    ctx.fillStyle = tokens.color;
    ctx.fillText(`${Math.round(r.depth * 100)}%`, x, padT + plotH + 8);
  });
  ctx.textAlign = "start";
}

// ── 9. DOM, Drag-Drop, Paste, Yield & Tracked Blob Helpers ───────────────────

export function el(tag, props = null, ...children) {
  const node = document.createElement(tag);
  if (props) {
    for (const [k, v] of Object.entries(props)) {
      if (v === undefined || v === null) continue;
      if (k === "className") node.className = v;
      else if (k === "textContent") node.textContent = v;
      else if (k === "dataset" && typeof v === "object") {
        for (const [dk, dv] of Object.entries(v)) node.dataset[dk] = String(dv);
      } else if (k.startsWith("on") && typeof v === "function") {
        node.addEventListener(k.slice(2).toLowerCase(), v);
      } else if (k === "disabled" || k === "checked" || k === "hidden" || k === "selected") {
        node[k] = Boolean(v);
      } else {
        node.setAttribute(k, String(v));
      }
    }
  }
  for (const ch of children.flat()) {
    if (ch === undefined || ch === null || ch === false) continue;
    node.append(typeof ch === "string" ? document.createTextNode(ch) : ch);
  }
  return node;
}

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
 * Wire accessible file input, drag-and-drop (no stopPropagation + capture-phase cleanup),
 * and window paste (respecting e.defaultPrevented) for text/doc routes.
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

  // Capture-phase cleanup ensures .is-dragover never stays stuck if drop occurs outside the zone.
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

      // Only intercept plain-text paste at window level when focus is NOT inside an editable control.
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
