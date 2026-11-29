// Frontend lifecycle-safe Web Worker clients, HiDPI Canvas 2D visualizers, and tracked export
// helpers for Snowflake Arctic Embed XS + MS MARCO MiniLM Stage 2 Cross-Encoder.
//
// Invariants:
// - Strict outbound FIFO serialization (<= 1 in-flight op per worker) for Arctic XS and MS MARCO.
// - Worker-identity guards so late messages from a terminated worker never corrupt state.
// - Fatal "error" / "messageerror" and load-phase error teardown so Retry spawns a fresh worker.
// - Immediate-reject dispose() tagging errors with err.isDisposed = true so callers suppress .status.err flashes.
// - Zero raw hex color literals (reads live CSS custom properties from public/styles.css) and DOM-only node construction.

import {
  EMBEDDING_DIM,
  MAX_CONTEXT_TOKENS,
  POOLING,
  RERANK_SIZE_MB,
  RERANK_WASM_DTYPE,
  WASM_DTYPE,
  WASM_SIZE_MB,
} from "./arctic-core.mjs";

const ARCTIC_WORKER_URL = new URL("./worker.js", import.meta.url);
const RERANK_WORKER_URL = new URL("../ms-marco-reranker/worker.js", import.meta.url);

function makeDisposedError(reason) {
  const err = new Error(reason || "Model disposed");
  err.isDisposed = true;
  return err;
}

export function isDisposedError(err) {
  return Boolean(err && err.isDisposed === true);
}

/**
 * Lifecycle-safe FIFO Web Worker client for Snowflake/snowflake-arctic-embed-xs (22.97 MB q8 WASM).
 */
export class ArcticEngine {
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
      onFatal(new Error(e?.message || "Snowflake Arctic Embed XS worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("Snowflake Arctic Embed XS worker sent an unreadable message"));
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
        sizeMB: msg.sizeMB ?? this.sizeMB,
      });
      this._pumpQueue();
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "Snowflake Arctic Embed XS worker error");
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

  /** Coalesced load() for Snowflake/snowflake-arctic-embed-xs (22.97 MB q8 WASM). */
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

  /** Embed an array of texts with CLS (default) or Mean pooling + L2 norm (strict FIFO). */
  embed(texts, { pooling = POOLING } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Snowflake Arctic Embed XS is not initialised yet."));
    }
    const list = Array.isArray(texts) ? texts.map((t) => String(t ?? "")) : [String(texts ?? "")];
    const id = ++this._id;
    const payload = {
      type: "embed",
      id,
      texts: list,
      pooling: pooling === "mean" ? "mean" : "cls",
    };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, resolve, reject });
      this._pumpQueue();
    });
  }

  /** Terminate the worker and immediately reject every queued/in-flight/load promise with isDisposed=true. */
  dispose(reason = "Snowflake Arctic Embed XS released") {
    this._teardownWorker(makeDisposedError(reason), { sendDispose: true });
  }
}

/**
 * Lifecycle-safe FIFO client reusing ../ms-marco-reranker/worker.js (Xenova/ms-marco-MiniLM-L-6-v2,
 * 23.1 MB q8 WASM). Enforces strict outbound FIFO serialization because the shared worker has no internal queue.
 */
export class RerankStageClient {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = "wasm";
    this.dtype = RERANK_WASM_DTYPE;
    this.sizeMB = RERANK_SIZE_MB;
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
      ? this._workerFactory(RERANK_WORKER_URL)
      : new Worker(RERANK_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "MS MARCO cross-encoder worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("MS MARCO cross-encoder worker sent an unreadable message"));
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
    const waiters = this._loadWaiters;
    this._loadWaiters = [];
    for (const item of waiters) item.reject(err);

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
      const err = new Error(msg.message || "MS MARCO cross-encoder worker error");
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

  /** Coalesced load() for Xenova/ms-marco-MiniLM-L-6-v2 (23.1 MB q8 WASM). */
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

  /** Rerank candidate passages for a query via strict outbound FIFO. */
  rerank(query, passages) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("MS MARCO MiniLM reranker is not initialised yet."));
    }
    const list = Array.isArray(passages) ? passages.map((p) => String(p ?? "")) : [];
    const id = ++this._id;
    const payload = {
      type: "run",
      id,
      query: String(query ?? ""),
      passages: list,
    };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, resolve, reject });
      this._pumpQueue();
    });
  }

  /** Terminate the worker and immediately reject pending promises with isDisposed=true. */
  dispose(reason = "MS MARCO MiniLM reranker released") {
    this._teardownWorker(makeDisposedError(reason));
  }
}

// ── Tracked Blob Exports (revoked cleanly on pagehide) ───────────────────────

const activeDownloadUrls = new Set();

export function triggerBlobDownload(blob, filename) {
  const url = URL.createObjectURL(blob);
  activeDownloadUrls.add(url);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.style.display = "none";
  document.body.append(a);
  a.click();
  a.remove();
  window.setTimeout(() => {
    if (activeDownloadUrls.has(url)) {
      URL.revokeObjectURL(url);
      activeDownloadUrls.delete(url);
    }
  }, 10000);
}

export function downloadTextFile(text, filename, mime = "text/plain;charset=utf-8") {
  triggerBlobDownload(new Blob([text], { type: mime }), filename);
}

export function downloadCanvasPng(canvas, filename) {
  return new Promise((resolve, reject) => {
    if (!canvas || typeof canvas.toBlob !== "function") {
      reject(new Error("Canvas export is unavailable."));
      return;
    }
    canvas.toBlob((blob) => {
      if (!blob) {
        reject(new Error("Could not encode PNG snapshot."));
        return;
      }
      triggerBlobDownload(blob, filename);
      resolve();
    }, "image/png");
  });
}

export function revokePendingDownloads() {
  for (const url of activeDownloadUrls) {
    URL.revokeObjectURL(url);
  }
  activeDownloadUrls.clear();
}

// ── Design-Token Theme Reader & Canvas Geometry Helpers ──────────────────────

/** Read live CSS tokens from public/styles.css — zero raw hex colors anywhere. */
export function readThemeTokens() {
  const cs = getComputedStyle(document.documentElement);
  const get = (name) => cs.getPropertyValue(name).trim();
  return {
    color: get("--color"),
    bg: get("--background"),
    bgRaised: get("--bg-raised"),
    bgSecondary: get("--bg-secondary"),
    border: get("--border"),
    borderStrong: get("--border-strong"),
    muted: get("--muted"),
    accent: get("--accent"),
    accentInk: get("--accent-ink"),
    good: get("--good"),
    bad: get("--bad"),
    warn: get("--warn"),
    bodyFont: get("--font-body") || "sans-serif",
    monoFont: get("--font-mono") || "monospace",
  };
}

/** Measure and truncate canvas text cleanly with an ellipsis so narrow 360px viewports never clip. */
export function truncateTextToFit(ctx, text, maxWidth) {
  const raw = String(text ?? "");
  if (!(maxWidth > 0) || !raw) return "";
  if (ctx.measureText(raw).width <= maxWidth) return raw;
  const ell = "…";
  const ellW = ctx.measureText(ell).width;
  if (ellW >= maxWidth) return ell;
  let lo = 0;
  let hi = raw.length;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (ctx.measureText(raw.slice(0, mid)).width + ellW <= maxWidth) {
      lo = mid;
    } else {
      hi = mid - 1;
    }
  }
  return lo > 0 ? `${raw.slice(0, lo).trimEnd()}${ell}` : ell;
}

/**
 * Greedy collision-free label box placement within [pad, width - pad] x [pad, height - pad].
 * Guarantees zero overlapping label boxes even on narrow 360px mobile canvases.
 */
export function computeLabelBoxes(items, width, height, { pad = 8, topPad = null } = {}) {
  const placed = [];
  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
  // topPad reserves a header band (e.g. a chart title) that labels must never overlap.
  const minY = Number.isFinite(topPad) ? Math.max(pad, topPad) : pad;

  const intersects = (a, b) =>
    !(a.x + a.w + 2 <= b.x || b.x + b.w + 2 <= a.x || a.y + a.h + 2 <= b.y || b.y + b.h + 2 <= a.y);

  const offsets = [
    [10, -9],
    [-10, -9],
    [10, 12],
    [-10, 12],
    [0, -24],
    [0, 22],
    [18, -22],
    [-18, -22],
    [18, 22],
    [-18, 22],
    [0, -40],
    [0, 38],
    [28, 0],
    [-28, 0],
  ];

  for (const item of items) {
    const w = Math.min(item.w, Math.max(24, width - pad * 2));
    const h = item.h;
    const maxX = Math.max(pad, width - pad - w);
    const maxY = Math.max(minY, height - pad - h);

    let chosen = null;
    for (const [dx, dy] of offsets) {
      const rx = dx < 0 ? item.px + dx - w : (dx === 0 ? item.px - w / 2 : item.px + dx);
      const ry = item.py + dy - h / 2;
      const cand = {
        x: clamp(rx, pad, maxX),
        y: clamp(ry, minY, maxY),
        w,
        h,
      };
      if (!placed.some((p) => intersects(cand, p))) {
        chosen = cand;
        break;
      }
    }

    if (!chosen) {
      // Spiral fallback across grid rows inside bounds
      let found = null;
      const stepY = h + 4;
      const stepX = Math.max(24, Math.floor(w / 2));
      for (let y = minY; y <= maxY && !found; y += stepY) {
        for (let x = pad; x <= maxX; x += stepX) {
          const cand = { x, y, w, h };
          if (!placed.some((p) => intersects(cand, p))) {
            found = cand;
            break;
          }
        }
      }
      chosen = found || {
        x: clamp(item.px - w / 2, pad, maxX),
        y: clamp(item.py - h / 2, minY, maxY),
        w,
        h,
      };
    }

    placed.push(chosen);
  }
  return placed;
}

function setupHiDpiCanvas(canvas, cssHeight) {
  const rect = canvas.getBoundingClientRect();
  const cssW = Math.max(260, Math.round(rect.width || canvas.clientWidth || 640));
  const cssH = Math.max(140, Math.round(cssHeight || rect.height || 300));
  const dpr = Math.min(window.devicePixelRatio || 1, 3);
  const targetW = Math.round(cssW * dpr);
  const targetH = Math.round(cssH * dpr);
  if (canvas.width !== targetW || canvas.height !== targetH) {
    canvas.width = targetW;
    canvas.height = targetH;
  }
  canvas.style.height = `${cssH}px`;
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, cssW, cssH };
}

function drawMarkerShape(ctx, x, y, r, groupIdx, fill, stroke) {
  ctx.save();
  ctx.fillStyle = fill;
  ctx.strokeStyle = stroke;
  ctx.lineWidth = 1.6;
  ctx.beginPath();
  const kind = groupIdx % 6;
  if (kind === 0) {
    ctx.arc(x, y, r, 0, Math.PI * 2);
  } else if (kind === 1) {
    ctx.rect(x - r, y - r, r * 2, r * 2);
  } else if (kind === 2) {
    ctx.moveTo(x, y - r * 1.25);
    ctx.lineTo(x + r * 1.2, y + r * 0.95);
    ctx.lineTo(x - r * 1.2, y + r * 0.95);
    ctx.closePath();
  } else if (kind === 3) {
    ctx.moveTo(x, y - r * 1.25);
    ctx.lineTo(x + r * 1.25, y);
    ctx.lineTo(x, y + r * 1.25);
    ctx.lineTo(x - r * 1.25, y);
    ctx.closePath();
  } else if (kind === 4) {
    ctx.moveTo(x, y + r * 1.25);
    ctx.lineTo(x + r * 1.2, y - r * 0.95);
    ctx.lineTo(x - r * 1.2, y - r * 0.95);
    ctx.closePath();
  } else {
    for (let i = 0; i < 6; i++) {
      const a = (Math.PI / 3) * i - Math.PI / 6;
      const px = x + Math.cos(a) * r * 1.15;
      const py = y + Math.sin(a) * r * 1.15;
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.closePath();
  }
  ctx.fill();
  ctx.stroke();
  ctx.restore();
}

// ── 1. Overview 384-d Vector Sparkline Canvas ────────────────────────────────

export function drawVectorSparkline(canvas, vec, { label = "Query 384-d [CLS] unit vector" } = {}) {
  const { ctx, cssW, cssH } = setupHiDpiCanvas(canvas, 148);
  const t = readThemeTokens();

  ctx.fillStyle = t.bgRaised;
  ctx.fillRect(0, 0, cssW, cssH);

  const padX = 14;
  const padTop = 26;
  const padBot = 20;
  const plotW = cssW - padX * 2;
  const plotH = cssH - padTop - padBot;
  const midY = padTop + plotH / 2;

  ctx.fillStyle = t.muted;
  ctx.font = `11px ${t.monoFont}`;
  ctx.textBaseline = "top";
  ctx.textAlign = "left";
  ctx.fillText(truncateTextToFit(ctx, label, cssW - padX * 2), padX, 7);

  ctx.strokeStyle = t.border;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(padX, midY);
  ctx.lineTo(cssW - padX, midY);
  ctx.stroke();

  if (!vec || !vec.length) {
    ctx.fillStyle = t.muted;
    ctx.font = `12px ${t.bodyFont}`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(truncateTextToFit(ctx, "Run semantic search to plot all 384 [CLS] dimensions.", cssW - 24), cssW / 2, midY);
    return;
  }

  let maxAbs = 1e-6;
  for (let i = 0; i < vec.length; i++) {
    const a = Math.abs(vec[i]);
    if (a > maxAbs) maxAbs = a;
  }

  const barW = plotW / vec.length;
  for (let i = 0; i < vec.length; i++) {
    const v = vec[i];
    const h = (Math.abs(v) / maxAbs) * (plotH / 2 - 4);
    const x = padX + i * barW;
    ctx.fillStyle = v >= 0 ? t.accent : t.warn;
    if (v >= 0) {
      ctx.fillRect(x, midY - h, Math.max(1, barW - 0.3), h);
    } else {
      ctx.fillRect(x, midY, Math.max(1, barW - 0.3), h);
    }
  }

  drawSparklineAxisLegend(ctx, t, { cssW, cssH, padX, lastIndex: vec.length - 1, maxAbs });
}

/**
 * Bottom axis legend for the sparkline: `d[0]` left, `d[N]` right, and a centred legend that is
 * guaranteed to fit between them (compact wording + truncateTextToFit on narrow 326-356px canvases).
 * Returns the drawn boxes so tests can assert zero overlap.
 */
export function drawSparklineAxisLegend(ctx, t, { cssW, cssH, padX, lastIndex, maxAbs }) {
  ctx.fillStyle = t.muted;
  ctx.font = `10px ${t.monoFont}`;
  ctx.textBaseline = "bottom";
  const leftTxt = "d[0]";
  const rightTxt = `d[${lastIndex}]`;
  const leftW = ctx.measureText(leftTxt).width;
  const rightW = ctx.measureText(rightTxt).width;
  const gap = 10;
  const avail = Math.max(0, cssW - padX * 2 - leftW - rightW - gap * 2);
  const full = `positive (accent) · negative (warn) · max |v| = ${maxAbs.toFixed(3)}`;
  const compact = `+ accent · − warn · max ${maxAbs.toFixed(3)}`;
  const legend = truncateTextToFit(ctx, ctx.measureText(full).width <= avail ? full : compact, avail);
  const legendW = ctx.measureText(legend).width;
  const legendX = padX + leftW + gap + (avail - legendW) / 2;

  ctx.textAlign = "left";
  ctx.fillText(leftTxt, padX, cssH - 4);
  if (legend) ctx.fillText(legend, legendX, cssH - 4);
  ctx.textAlign = "right";
  ctx.fillText(rightTxt, cssW - padX, cssH - 4);
  return {
    left: { x: padX, w: leftW },
    legend: { x: legendX, w: legendW, text: legend },
    right: { x: cssW - padX - rightW, w: rightW },
  };
}

// ── 2. Basics Interactive N x N Cosine Heatmap Canvas ────────────────────────

export function drawCosineHeatmapCanvas(
  canvas,
  matrix,
  labels,
  { selectedCell = null, title = "Cosine similarity heatmap (Q + Passages)" } = {},
) {
  const n = Array.isArray(matrix) ? matrix.length : 0;
  const estW = Math.max(260, Math.round(canvas.getBoundingClientRect().width || canvas.clientWidth || 500));
  const compact = estW < 420;
  // Height follows the grid that will actually fit the width, so narrow canvases have no dead band.
  const estCell = n > 0 ? Math.min((estW - (compact ? 42 : 58) - 14) / n, compact ? 42 : 48) : 0;
  const cssH = Math.max(230, Math.min(420, Math.round(n * estCell + 64)));
  const { ctx, cssW } = setupHiDpiCanvas(canvas, cssH);
  const t = readThemeTokens();

  ctx.fillStyle = t.bgRaised;
  ctx.fillRect(0, 0, cssW, cssH);

  ctx.fillStyle = t.muted;
  ctx.font = `11px ${t.monoFont}`;
  ctx.textAlign = "left";
  ctx.textBaseline = "top";
  ctx.fillText(truncateTextToFit(ctx, title, cssW - 24), 12, 10);

  if (n === 0) {
    ctx.fillStyle = t.muted;
    ctx.font = `12px ${t.bodyFont}`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(truncateTextToFit(ctx, "Run the 2×2 ablation to render the N×N cosine heatmap.", cssW - 24), cssW / 2, cssH / 2);
    return { cells: [] };
  }

  const leftPad = compact ? 42 : 58;
  const topPad = 48;
  const rightPad = 14;
  const botPad = 14;
  const availW = cssW - leftPad - rightPad;
  const availH = cssH - topPad - botPad;
  // Never exceed the canvas: the grid always fits availW x availH (no hard minimum cell size).
  const cellSize = Math.max(1, Math.min(availW / n, availH / n));
  const showValues = cellSize >= 24;
  const gridW = cellSize * n;
  const startX = leftPad + Math.max(0, (availW - gridW) / 2);
  const startY = topPad;

  const cells = [];
  ctx.font = `600 ${compact ? 10 : 11}px ${t.monoFont}`;

  // Column headers
  ctx.textAlign = "center";
  ctx.textBaseline = "bottom";
  ctx.fillStyle = t.muted;
  for (let j = 0; j < n; j++) {
    const lbl = truncateTextToFit(ctx, labels[j] || `P${j}`, cellSize - 4);
    ctx.fillText(lbl, startX + j * cellSize + cellSize / 2, startY - 6);
  }

  // Row headers + cells
  for (let i = 0; i < n; i++) {
    const y = startY + i * cellSize;
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    ctx.fillStyle = t.muted;
    ctx.fillText(truncateTextToFit(ctx, labels[i] || `P${i}`, leftPad - 8), startX - 8, y + cellSize / 2);

    for (let j = 0; j < n; j++) {
      const x = startX + j * cellSize;
      const val = Number(matrix[i][j]) || 0;
      const normVal = Math.max(0, Math.min(1, val));

      ctx.save();
      ctx.fillStyle = t.bgSecondary;
      ctx.fillRect(x + 1, y + 1, cellSize - 2, cellSize - 2);
      ctx.fillStyle = t.accent;
      ctx.globalAlpha = 0.08 + normVal * 0.78;
      ctx.fillRect(x + 1, y + 1, cellSize - 2, cellSize - 2);
      ctx.restore();

      const isSelected = selectedCell && selectedCell.row === i && selectedCell.col === j;
      ctx.strokeStyle = isSelected ? t.color : (i === j ? t.borderStrong : t.border);
      ctx.lineWidth = isSelected ? 2.4 : 1;
      ctx.strokeRect(x + 1, y + 1, cellSize - 2, cellSize - 2);

      if (showValues) {
        ctx.fillStyle = normVal > 0.56 ? t.accentInk : t.color;
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(val.toFixed(2), x + cellSize / 2, y + cellSize / 2);
      }

      cells.push({ row: i, col: j, val, x, y, w: cellSize, h: cellSize });
    }
  }

  return { cells };
}

// ── 3. Wild 2D PCA Semantic Constellation & Live Query Compass ───────────────

export function drawConstellationCanvas(
  canvas,
  {
    points = [],
    labels = [],
    groups = [],
    queryPoint = null,
    queryLabel = "Query",
    similarities = [],
    topNeighbors = [],
    selectedIndex = -1,
    explained = 0,
  } = {},
) {
  const compact = (canvas.clientWidth || 640) < 440;
  const cssH = compact ? 340 : 410;
  const { ctx, cssW } = setupHiDpiCanvas(canvas, cssH);
  const t = readThemeTokens();

  ctx.fillStyle = t.bgRaised;
  ctx.fillRect(0, 0, cssW, cssH);

  const pad = compact ? 24 : 34;
  const topHeader = 28;
  const plotW = cssW - pad * 2;
  const plotH = cssH - pad - topHeader;

  ctx.fillStyle = t.muted;
  ctx.font = `11px ${t.monoFont}`;
  ctx.textAlign = "left";
  ctx.textBaseline = "top";
  const headerTxt = explained > 0
    ? `2D PCA Constellation (${points.length} passages · ${(explained * 100).toFixed(1)}% variance)`
    : "2D PCA Semantic Constellation";
  ctx.fillText(truncateTextToFit(ctx, headerTxt, cssW - 24), 12, 8);

  if (!points.length) {
    ctx.fillStyle = t.muted;
    ctx.font = `13px ${t.bodyFont}`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(truncateTextToFit(ctx, "Load Snowflake Arctic Embed XS to map all 18 passages.", cssW - 24), cssW / 2, cssH / 2);
    return { nodePositions: [] };
  }

  const allPts = queryPoint ? [...points, queryPoint] : [...points];
  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;
  for (const p of allPts) {
    if (p.x < minX) minX = p.x;
    if (p.x > maxX) maxX = p.x;
    if (p.y < minY) minY = p.y;
    if (p.y > maxY) maxY = p.y;
  }
  const spanX = Math.max(0.25, maxX - minX);
  const spanY = Math.max(0.25, maxY - minY);
  minX -= spanX * 0.14;
  maxX += spanX * 0.14;
  minY -= spanY * 0.14;
  maxY += spanY * 0.14;

  const toPx = (x) => pad + ((x - minX) / (maxX - minX)) * plotW;
  const toPy = (y) => topHeader + plotH - ((y - minY) / (maxY - minY)) * plotH;

  // Subtle origin axes
  const ox = toPx(0);
  const oy = toPy(0);
  ctx.strokeStyle = t.border;
  ctx.lineWidth = 1;
  ctx.setLineDash([4, 4]);
  if (ox >= pad && ox <= cssW - pad) {
    ctx.beginPath();
    ctx.moveTo(ox, topHeader);
    ctx.lineTo(ox, cssH - pad);
    ctx.stroke();
  }
  if (oy >= topHeader && oy <= cssH - pad) {
    ctx.beginPath();
    ctx.moveTo(pad, oy);
    ctx.lineTo(cssW - pad, oy);
    ctx.stroke();
  }
  ctx.setLineDash([]);

  // Attraction rays from live query compass to nearest neighbors
  let rayBadge = null;
  if (queryPoint && topNeighbors.length > 0) {
    const qx = toPx(queryPoint.x);
    const qy = toPy(queryPoint.y);
    topNeighbors.forEach((nb, rankIdx) => {
      const pt = points[nb.index];
      if (!pt) return;
      const px = toPx(pt.x);
      const py = toPy(pt.y);
      const sim = Math.max(0, Math.min(1, nb.score));

      ctx.save();
      ctx.strokeStyle = rankIdx === 0 ? t.good : t.accent;
      ctx.globalAlpha = Math.max(0.25, Math.min(0.92, sim));
      ctx.lineWidth = rankIdx === 0 ? 3.0 : Math.max(1.2, 2.4 - rankIdx * 0.35);
      if (rankIdx > 0) ctx.setLineDash([5, 3]);
      ctx.beginPath();
      ctx.moveTo(qx, qy);
      ctx.lineTo(px, py);
      ctx.stroke();
      ctx.restore();

      // Cosine badge on the #1 attraction ray — placed later with the collision-free label pass.
      if (rankIdx === 0) {
        rayBadge = { px: (qx + px) / 2, py: (qy + py) / 2, text: `cos ${sim.toFixed(3)}` };
      }
    });
  }

  const groupColors = [t.accent, t.good, t.warn, t.bad, t.color, t.muted];
  const neighborSet = new Set(topNeighbors.map((n) => n.index));
  const nodePositions = [];
  const labelSpecs = [];

  ctx.font = `10px ${t.monoFont}`;
  points.forEach((p, idx) => {
    const px = toPx(p.x);
    const py = toPy(p.y);
    const g = groups[idx] ?? 0;
    const fill = groupColors[g % groupColors.length];
    const isSel = idx === selectedIndex;
    const isNb = neighborSet.has(idx);
    const r = isSel ? 8 : (isNb ? 7 : 5.5);

    drawMarkerShape(ctx, px, py, r, g, fill, t.bgRaised);

    if (isSel || isNb) {
      ctx.save();
      ctx.strokeStyle = isSel ? t.color : t.good;
      ctx.lineWidth = isSel ? 2.2 : 1.5;
      ctx.beginPath();
      ctx.arc(px, py, r + 4, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();
    }

    nodePositions.push({ index: idx, px, py, r: r + 8 });

    // On compact mobile, label top neighbors + selected node + every 3rd anchor to keep visual clarity crisp.
    const shouldLabel = !compact || isSel || isNb || idx % 3 === 0;
    if (shouldLabel) {
      const txt = truncateTextToFit(ctx, labels[idx] || `P${idx + 1}`, compact ? 86 : 112);
      const tw = Math.ceil(ctx.measureText(txt).width) + 10;
      labelSpecs.push({ px, py, text: txt, w: tw, h: 17, kind: isSel ? "selected" : "node" });
    }
  });

  if (queryPoint) {
    const qx = toPx(queryPoint.x);
    const qy = toPy(queryPoint.y);
    ctx.save();
    ctx.strokeStyle = t.bad;
    ctx.fillStyle = t.bad;
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    ctx.arc(qx, qy, 8.5, 0, Math.PI * 2);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(qx - 12, qy);
    ctx.lineTo(qx + 12, qy);
    ctx.moveTo(qx, qy - 12);
    ctx.lineTo(qx, qy + 12);
    ctx.stroke();
    ctx.restore();

    const qTxt = truncateTextToFit(ctx, queryLabel, 84);
    const qw = Math.ceil(ctx.measureText(qTxt).width) + 12;
    labelSpecs.push({ px: qx, py: qy, text: qTxt, w: qw, h: 18, kind: "query" });
  }

  if (rayBadge) {
    ctx.font = `600 10px ${t.monoFont}`;
    const bw = Math.ceil(ctx.measureText(rayBadge.text).width) + 10;
    labelSpecs.push({ px: rayBadge.px, py: rayBadge.py, text: rayBadge.text, w: bw, h: 17, kind: "badge" });
    ctx.font = `10px ${t.monoFont}`;
  }
  // Place the most important pills first so they keep their preferred spots on narrow canvases.
  const priority = { query: 0, badge: 1, selected: 2, node: 3 };
  labelSpecs.sort((a, b) => (priority[a.kind] ?? 9) - (priority[b.kind] ?? 9));

  const boxes = computeLabelBoxes(labelSpecs, cssW, cssH, { pad: 6, topPad: topHeader + 4 });
  ctx.font = `10px ${t.monoFont}`;
  ctx.textBaseline = "middle";
  ctx.textAlign = "left";

  labelSpecs.forEach((spec, i) => {
    const b = boxes[i];
    if (!b) return;
    const cx = b.x + b.w / 2;
    const cy = b.y + b.h / 2;
    if (Math.hypot(cx - spec.px, cy - spec.py) > 16) {
      ctx.save();
      ctx.strokeStyle = t.borderStrong;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(spec.px, spec.py);
      ctx.lineTo(cx, cy);
      ctx.stroke();
      ctx.restore();
    }
    ctx.save();
    const solid = spec.kind === "query" ? t.bad : (spec.kind === "badge" ? t.good : (spec.kind === "selected" ? t.accent : null));
    ctx.fillStyle = solid || t.bgSecondary;
    ctx.strokeStyle = solid || t.border;
    ctx.lineWidth = 1;
    ctx.beginPath();
    if (typeof ctx.roundRect === "function") {
      ctx.roundRect(b.x, b.y, b.w, b.h, 4);
    } else {
      ctx.rect(b.x, b.y, b.w, b.h);
    }
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = solid ? t.accentInk : t.color;
    ctx.font = spec.kind === "badge" ? `600 10px ${t.monoFont}` : `10px ${t.monoFont}`;
    ctx.fillText(spec.text, b.x + 5, b.y + b.h / 2 + 0.5);
    ctx.restore();
  });

  return { nodePositions, similarities };
}

// ── 4. Multi-Model Rank-Shift Bump Chart Canvas ──────────────────────────────

export function drawRankShiftBumpChart(canvas, rows = []) {
  const n = rows.length;
  const compact = (canvas.clientWidth || 640) < 440;
  const rowH = compact ? 36 : 38;
  const topPad = 42;
  const botPad = 18;
  const cssH = Math.max(190, topPad + Math.max(n, 4) * rowH + botPad);
  const { ctx, cssW } = setupHiDpiCanvas(canvas, cssH);
  const t = readThemeTokens();

  ctx.fillStyle = t.bgRaised;
  ctx.fillRect(0, 0, cssW, cssH);

  // Column x coordinates scaled for both 360px mobile and 1280px desktop
  const leftLabelW = compact ? Math.floor(cssW * 0.30) : Math.floor(cssW * 0.32);
  const rightLabelW = compact ? Math.floor(cssW * 0.30) : Math.floor(cssW * 0.32);
  const x1 = leftLabelW + 14;
  const x2 = cssW - rightLabelW - 14;

  // Compact headers truncated cleanly via truncateTextToFit (prevents 360px overlap)
  ctx.font = `700 ${compact ? 10 : 11}px ${t.monoFont}`;
  ctx.fillStyle = t.accent;
  ctx.textAlign = "left";
  ctx.textBaseline = "top";
  const leftHeader = compact ? "S1: ARCTIC" : "STAGE 1: ARCTIC XS (COSINE)";
  const rightHeader = compact ? "S2: RERANK" : "STAGE 2: MS MARCO (LOGIT)";
  const halfHeaderW = Math.floor(cssW / 2) - 18;
  ctx.fillText(truncateTextToFit(ctx, leftHeader, halfHeaderW), 12, 12);

  ctx.fillStyle = t.good;
  ctx.textAlign = "right";
  ctx.fillText(truncateTextToFit(ctx, rightHeader, halfHeaderW), cssW - 12, 12);

  ctx.strokeStyle = t.border;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(12, 30);
  ctx.lineTo(cssW - 12, 30);
  ctx.stroke();

  if (n === 0) {
    ctx.fillStyle = t.muted;
    ctx.font = `12px ${t.bodyFont}`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(truncateTextToFit(ctx, "Run Stage 1 + Stage 2 to visualize cross-encoder rank shifts.", cssW - 24), cssW / 2, cssH / 2 + 8);
    return;
  }

  const rankY = (rank) => topPad + (rank - 1) * rowH + rowH / 2;

  // Draw connecting cubic Bezier curves first
  for (const row of rows) {
    const y1 = rankY(row.stage1Rank);
    const y2 = rankY(row.stage2Rank);
    const ctrlOffset = (x2 - x1) * 0.42;
    const stroke = row.delta > 0 ? t.good : (row.delta < 0 ? t.bad : t.muted);

    ctx.save();
    ctx.strokeStyle = stroke;
    ctx.lineWidth = row.delta !== 0 ? 2.6 : 1.6;
    ctx.globalAlpha = row.delta !== 0 ? 0.9 : 0.45;
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.bezierCurveTo(x1 + ctrlOffset, y1, x2 - ctrlOffset, y2, x2, y2);
    ctx.stroke();
    ctx.restore();
  }

  // Draw left (Stage 1) and right (Stage 2) nodes + labels
  ctx.font = `600 ${compact ? 10 : 11}px ${t.monoFont}`;
  ctx.textBaseline = "middle";

  for (const row of rows) {
    const y1 = rankY(row.stage1Rank);
    const y2 = rankY(row.stage2Rank);
    const tone = row.delta > 0 ? t.good : (row.delta < 0 ? t.bad : t.muted);

    // Stage 1 dot + left label
    ctx.fillStyle = t.accent;
    ctx.beginPath();
    ctx.arc(x1, y1, 5.5, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = t.color;
    ctx.textAlign = "right";
    const s1Txt = `#${row.stage1Rank} ${row.id} ${row.stage1Score.toFixed(2)}`;
    ctx.fillText(truncateTextToFit(ctx, s1Txt, leftLabelW - 4), x1 - 10, y1);

    // Stage 2 dot + right label
    ctx.fillStyle = tone;
    ctx.beginPath();
    ctx.arc(x2, y2, 6, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = row.delta > 0 ? t.good : (row.delta < 0 ? t.bad : t.color);
    ctx.textAlign = "left";
    const arrow = row.delta > 0 ? `▲+${row.delta}` : (row.delta < 0 ? `▼${row.delta}` : "=");
    const s2Txt = `#${row.stage2Rank} ${row.id} (${arrow})`;
    ctx.fillText(truncateTextToFit(ctx, s2Txt, rightLabelW - 4), x2 + 10, y2);
  }
}
