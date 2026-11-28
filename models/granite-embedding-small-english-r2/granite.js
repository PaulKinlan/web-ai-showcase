// Front-end lifecycle-safe Web Worker clients, HiDPI Canvas 2D PCA constellation renderer,
// and XSS-safe DOM helpers for IBM Granite Embedding Small English R2 + MiniLM Stage 2.
//
// Invariants:
// - Strict outbound FIFO serialization (<= 1 in-flight op per worker) for both Granite R2 and MiniLM.
// - Worker-identity guards so late messages from a terminated worker never corrupt state.
// - Fatal "error" / "messageerror" and load-phase error teardown so Retry spawns a clean worker.
// - Immediate-reject dispose() and tracked Blob URL cleanup on pagehide.
// - DOM-only node construction (zero HTML string injection) and zero raw hex color literals anywhere.

import {
  EMBEDDING_DIM,
  LAYER_TYPES,
  MAX_CONTEXT_TOKENS,
  MINILM_SIZE_MB,
  MINILM_WASM_DTYPE,
  POOLING,
  WASM_DTYPE,
  WASM_SIZE_MB,
} from "./granite-core.mjs";

const GRANITE_WORKER_URL = new URL("./worker.js", import.meta.url);
const MINILM_WORKER_URL = new URL("../minilm-embeddings/worker.js", import.meta.url);

export class GraniteEngine {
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
      ? this._workerFactory(GRANITE_WORKER_URL)
      : new Worker(GRANITE_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "Granite Embedding R2 worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("Granite Embedding R2 worker sent an unreadable message"));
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
        usedTokenCounts: msg.usedTokenCounts || [],
        truncatedFlags: msg.truncatedFlags || [],
        truncatedPreviews: msg.truncatedPreviews || [],
        clsIds: msg.clsIds || [],
        sepIds: msg.sepIds || [],
        dim: msg.dim ?? this.dim,
        ms: msg.ms ?? 0,
        device: msg.device || this.device,
        dtype: msg.dtype || this.dtype,
        pooling: msg.pooling || this.pooling,
        maxTokens: msg.maxTokens ?? this.maxContextTokens,
      });
      this._pumpQueue();
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "Granite Embedding R2 worker error");
      if (msg.id != null) {
        const job = this._pending.get(msg.id);
        if (!job) return;
        this._pending.delete(msg.id);
        if (this._inFlight === msg.id) this._inFlight = null;
        job.reject(err);
        this._pumpQueue();
      } else if (!this.ready || this._loadWaiters.length > 0) {
        // Load-phase failure: tear down worker so Retry spawns a clean fresh worker.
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

  /** Coalesced load() for Granite Embedding Small English R2 (WASM q8, 54.61 MB). */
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
  embed(texts, { maxTokens = null } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Granite Embedding Small English R2 is not initialised yet."));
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

  /** Terminate the worker and immediately reject every queued/in-flight/load promise. */
  dispose(reason = "Granite Embedding Small English R2 disposed") {
    this._teardownWorker(new Error(reason), { sendDispose: true });
  }
}

/**
 * Lifecycle-safe FIFO client for the shared ../minilm-embeddings/worker.js (Xenova/all-MiniLM-L6-v2,
 * 23.7 MB WASM q8). Enforces strict outbound FIFO serialization because the upstream MiniLM worker
 * does not maintain an internal opQueue.
 */
export class MinilmStageClient {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = "wasm";
    this.dtype = MINILM_WASM_DTYPE;
    this.sizeMB = MINILM_SIZE_MB;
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
      ? this._workerFactory(MINILM_WORKER_URL)
      : new Worker(MINILM_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "all-MiniLM-L6-v2 worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("all-MiniLM-L6-v2 worker sent an unreadable message"));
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
      const info = {
        device: this.device,
        dtype: this.dtype,
        sizeMB: this.sizeMB,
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
        norms: msg.norms || [],
        dim: msg.dim ?? EMBEDDING_DIM,
        ms: msg.ms ?? 0,
        device: msg.device || this.device,
      });
      this._pumpQueue();
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "all-MiniLM-L6-v2 worker error");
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

  /** Coalesced load() for MiniLM Stage 2 (Xenova/all-MiniLM-L6-v2, WASM q8). */
  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) {
      return Promise.resolve({
        device: this.device,
        dtype: this.dtype,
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

  /** Embed an array of texts via MiniLM mean-pooling (strictly FIFO-serialized). */
  embed(texts) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("all-MiniLM-L6-v2 is not initialised yet."));
    }
    const list = Array.isArray(texts) ? texts.map((t) => String(t ?? "")) : [String(texts ?? "")];
    const id = ++this._id;
    const payload = { type: "run", id, texts: list };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, resolve, reject });
      this._pumpQueue();
    });
  }

  /** Terminate the MiniLM worker and immediately reject all queued/in-flight/load promises. */
  dispose(reason = "all-MiniLM-L6-v2 disposed") {
    this._teardownWorker(new Error(reason));
  }
}

// ── Tracked Blob Downloads (revoked cleanly on pagehide) ─────────────────────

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

// ── HiDPI Canvas 2D PCA Constellation & Trajectory Renderer ──────────────────

function readThemePalette() {
  if (typeof document === "undefined" || typeof getComputedStyle !== "function") {
    return {
      bgRaised: "Canvas",
      bgSecondary: "Canvas",
      border: "GrayText",
      borderStrong: "GrayText",
      color: "CanvasText",
      muted: "GrayText",
      accent: "LinkText",
      accentInk: "Canvas",
      good: "CanvasText",
      bad: "CanvasText",
      warn: "CanvasText",
      monoFont: "ui-monospace, Menlo, monospace",
      bodyFont: "system-ui, sans-serif",
    };
  }
  const s = getComputedStyle(document.documentElement);
  const g = (name) => s.getPropertyValue(name).trim();
  return {
    bgRaised: g("--bg-raised") || "Canvas",
    bgSecondary: g("--bg-secondary") || "Canvas",
    border: g("--border") || "GrayText",
    borderStrong: g("--border-strong") || "GrayText",
    color: g("--color") || "CanvasText",
    muted: g("--muted") || "GrayText",
    accent: g("--accent") || "LinkText",
    accentInk: g("--accent-ink") || "Canvas",
    good: g("--good") || "CanvasText",
    bad: g("--bad") || "CanvasText",
    warn: g("--warn") || "CanvasText",
    monoFont: g("--font-mono") || "ui-monospace, Menlo, monospace",
    bodyFont: g("--font-body") || "system-ui, sans-serif",
  };
}

function rectsOverlap(a, b, gap = 4) {
  return !(
    a.x + a.w + gap <= b.x ||
    b.x + b.w + gap <= a.x ||
    a.y + a.h + gap <= b.y ||
    b.y + b.h + gap <= a.y
  );
}

/**
 * Deterministic collision-free label placement for Canvas 2D scatter plots (crisp down to 360px mobile).
 * Tries 8 radial candidate offsets around each anchor point, clamping strictly inside canvas margins
 * and falling back to minimum-overlap position with a thin leader line when density is high.
 */
export function computeLabelBoxes(items, width, height, { pad = 12 } = {}) {
  const placed = [];
  const offsets = [
    { dx: 10, dy: -8, align: "left" },
    { dx: 10, dy: 14, align: "left" },
    { dx: -10, dy: -8, align: "right" },
    { dx: -10, dy: 14, align: "right" },
    { dx: 0, dy: -16, align: "center" },
    { dx: 0, dy: 20, align: "center" },
    { dx: 16, dy: -22, align: "left" },
    { dx: -16, dy: 24, align: "right" },
    { dx: 0, dy: -32, align: "center" },
    { dx: 0, dy: 34, align: "center" },
  ];

  for (const item of items) {
    const bw = item.w;
    const bh = item.h;
    let bestBox = null;
    let bestPenalty = Infinity;

    for (let oi = 0; oi < offsets.length; oi++) {
      const off = offsets[oi];
      let x = item.px + off.dx;
      if (off.align === "right") x -= bw;
      else if (off.align === "center") x -= bw / 2;
      let y = item.py + off.dy - bh / 2;

      x = Math.max(pad, Math.min(width - pad - bw, x));
      y = Math.max(pad, Math.min(height - pad - bh, y));

      const cand = { x, y, w: bw, h: bh };
      let penalty = oi * 0.25;
      for (const prev of placed) {
        if (rectsOverlap(cand, prev, 4)) penalty += 1000;
      }
      // Also avoid covering other points' marker dots.
      for (const other of items) {
        const dotBox = { x: other.px - 7, y: other.py - 7, w: 14, h: 14 };
        if (rectsOverlap(cand, dotBox, 2)) penalty += 250;
      }
      if (penalty < bestPenalty) {
        bestPenalty = penalty;
        bestBox = cand;
        if (penalty < 1) break;
      }
    }

    // If still colliding on tiny viewports, step vertically in clean slots to guarantee zero overlap.
    if (bestPenalty >= 1000 && bestBox) {
      for (let step = 1; step <= 12; step++) {
        for (const dir of [-1, 1]) {
          const ny = Math.max(pad, Math.min(height - pad - bh, bestBox.y + dir * step * (bh + 4)));
          const cand = { x: bestBox.x, y: ny, w: bw, h: bh };
          const collides = placed.some((prev) => rectsOverlap(cand, prev, 3));
          if (!collides) {
            bestBox = cand;
            bestPenalty = 0;
            break;
          }
        }
        if (bestPenalty === 0) break;
      }
    }

    placed.push(bestBox);
  }
  return placed;
}

function drawMarkerShape(ctx, x, y, r, shapeIndex, fill, stroke) {
  ctx.save();
  ctx.fillStyle = fill;
  ctx.strokeStyle = stroke;
  ctx.lineWidth = 1.6;
  ctx.beginPath();
  const shape = shapeIndex % 4;
  if (shape === 0) {
    ctx.arc(x, y, r, 0, Math.PI * 2);
  } else if (shape === 1) {
    ctx.moveTo(x, y - r - 1);
    ctx.lineTo(x + r + 1, y);
    ctx.lineTo(x, y + r + 1);
    ctx.lineTo(x - r - 1, y);
    ctx.closePath();
  } else if (shape === 2) {
    ctx.rect(x - r + 0.5, y - r + 0.5, (r - 0.5) * 2, (r - 0.5) * 2);
  } else {
    ctx.moveTo(x, y - r - 1.5);
    ctx.lineTo(x + r + 1.5, y + r);
    ctx.lineTo(x - r - 1.5, y + r);
    ctx.closePath();
  }
  ctx.fill();
  ctx.stroke();
  ctx.restore();
}

/**
 * Render a crisp HiDPI 2D PCA constellation (with optional query reticle and/or live drift trajectory).
 * Works cleanly at 1280px desktop and 360px mobile with zero raw hex colors and zero label overlap.
 */
export function renderPcaCanvas(
  canvas,
  {
    points = [],
    labels = [],
    groups = null,
    queryPoint = null,
    queryLabel = "Query",
    trajectory = [],
    explained = 0,
    highlightIndex = -1,
    aspectRatio = 0.66,
    minHeight = 250,
    maxHeight = 380,
  } = {},
) {
  if (!canvas || typeof canvas.getContext !== "function") return;
  const theme = readThemePalette();
  const rect = canvas.getBoundingClientRect();
  const cssW = Math.max(260, Math.round(rect.width || canvas.clientWidth || 340));
  const cssH = Math.max(minHeight, Math.min(maxHeight, Math.round(cssW * aspectRatio)));
  const dpr = Math.max(1, Math.min(3, typeof window !== "undefined" ? window.devicePixelRatio || 1 : 1));

  canvas.width = Math.round(cssW * dpr);
  canvas.height = Math.round(cssH * dpr);
  canvas.style.blockSize = `${cssH}px`;

  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  // Surface background.
  ctx.fillStyle = theme.bgRaised;
  ctx.fillRect(0, 0, cssW, cssH);

  const allCoords = [...points];
  if (queryPoint) allCoords.push(queryPoint);
  for (const t of trajectory) allCoords.push(t);

  if (allCoords.length === 0) {
    ctx.fillStyle = theme.muted;
    ctx.font = `12px ${theme.monoFont}`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText("Run Granite R2 to project 384-d vectors.", cssW / 2, cssH / 2);
    return;
  }

  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;
  for (const c of allCoords) {
    if (c.x < minX) minX = c.x;
    if (c.x > maxX) maxX = c.x;
    if (c.y < minY) minY = c.y;
    if (c.y > maxY) maxY = c.y;
  }
  const spanX = Math.max(1e-4, maxX - minX);
  const spanY = Math.max(1e-4, maxY - minY);
  const padX = cssW < 420 ? 34 : 46;
  const padTop = 30;
  const padBottom = 34;

  const toPx = (x) => padX + ((x - minX) / spanX) * (cssW - 2 * padX);
  const toPy = (y) => cssH - padBottom - ((y - minY) / spanY) * (cssH - padTop - padBottom);

  // Subtle gridlines and axes.
  ctx.save();
  ctx.strokeStyle = theme.border;
  ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {
    const gx = padX + ((cssW - 2 * padX) * i) / 4;
    const gy = padTop + ((cssH - padTop - padBottom) * i) / 4;
    ctx.beginPath();
    ctx.moveTo(gx, padTop);
    ctx.lineTo(gx, cssH - padBottom);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(padX, gy);
    ctx.lineTo(cssW - padX, gy);
    ctx.stroke();
  }
  // Highlight zero crosshairs if inside range.
  ctx.strokeStyle = theme.borderStrong;
  ctx.setLineDash([4, 4]);
  if (minX <= 0 && maxX >= 0) {
    const zx = toPx(0);
    ctx.beginPath();
    ctx.moveTo(zx, padTop);
    ctx.lineTo(zx, cssH - padBottom);
    ctx.stroke();
  }
  if (minY <= 0 && maxY >= 0) {
    const zy = toPy(0);
    ctx.beginPath();
    ctx.moveTo(padX, zy);
    ctx.lineTo(cssW - padX, zy);
    ctx.stroke();
  }
  ctx.restore();

  // Axis captions.
  ctx.fillStyle = theme.muted;
  ctx.font = `10.5px ${theme.monoFont}`;
  ctx.textAlign = "right";
  ctx.textBaseline = "alphabetic";
  ctx.fillText(
    `PC1 + PC2 (${(Math.max(0, Math.min(1, explained)) * 100).toFixed(0)}% var) →`,
    cssW - 10,
    cssH - 10,
  );
  ctx.textAlign = "left";
  ctx.fillText("PC2 ↑", 10, 18);

  const groupColors = [theme.accent, theme.good, theme.warn, theme.bad, theme.borderStrong];

  // Draw live semantic drift trajectory beneath markers.
  if (trajectory.length > 0) {
    ctx.save();
    ctx.strokeStyle = theme.accent;
    ctx.lineWidth = 2.4;
    ctx.setLineDash([6, 4]);
    ctx.beginPath();
    trajectory.forEach((pt, idx) => {
      const tx = toPx(pt.x);
      const ty = toPy(pt.y);
      if (idx === 0) ctx.moveTo(tx, ty);
      else ctx.lineTo(tx, ty);
    });
    ctx.stroke();
    ctx.setLineDash([]);

    // Draw directional arrowheads along segments.
    for (let i = 1; i < trajectory.length; i++) {
      const x1 = toPx(trajectory[i - 1].x);
      const y1 = toPy(trajectory[i - 1].y);
      const x2 = toPx(trajectory[i].x);
      const y2 = toPy(trajectory[i].y);
      const dx = x2 - x1;
      const dy = y2 - y1;
      const len = Math.hypot(dx, dy);
      if (len > 16) {
        const ang = Math.atan2(dy, dx);
        const mx = x1 + dx * 0.58;
        const my = y1 + dy * 0.58;
        ctx.fillStyle = theme.accent;
        ctx.beginPath();
        ctx.moveTo(mx, my);
        ctx.lineTo(mx - 7 * Math.cos(ang - 0.45), my - 7 * Math.sin(ang - 0.45));
        ctx.lineTo(mx - 7 * Math.cos(ang + 0.45), my - 7 * Math.sin(ang + 0.45));
        ctx.closePath();
        ctx.fill();
      }
    }

    // Waypoint circles with step numbers.
    trajectory.forEach((pt, idx) => {
      const tx = toPx(pt.x);
      const ty = toPy(pt.y);
      const isLast = idx === trajectory.length - 1;
      const r = isLast ? 9 : 6.5;
      ctx.fillStyle = isLast ? theme.accent : theme.bgRaised;
      ctx.strokeStyle = theme.accent;
      ctx.lineWidth = isLast ? 2.5 : 2;
      ctx.beginPath();
      ctx.arc(tx, ty, r, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();

      ctx.fillStyle = isLast ? theme.accentInk : theme.accent;
      ctx.font = `bold ${isLast ? 9.5 : 8.5}px ${theme.monoFont}`;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(String(idx + 1), tx, ty + 0.5);
    });
    ctx.restore();
  }

  // Draw constellation anchor / document points and collect label specs.
  const compact = cssW < 420;
  const maxLabelChars = compact ? 14 : 22;
  ctx.font = `10.5px ${theme.monoFont}`;
  const labelSpecs = [];

  points.forEach((p, idx) => {
    const px = toPx(p.x);
    const py = toPy(p.y);
    const g = Array.isArray(groups) ? (groups[idx] ?? 0) : 0;
    const fill = groupColors[g % groupColors.length];
    const isHi = idx === highlightIndex;
    const radius = isHi ? 7.5 : 5.5;
    drawMarkerShape(ctx, px, py, radius, g, fill, theme.bgRaised);

    if (isHi) {
      ctx.save();
      ctx.strokeStyle = fill;
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.arc(px, py, radius + 4, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();
    }

    const rawLabel = String(labels[idx] ?? `D${idx + 1}`);
    const text = rawLabel.length > maxLabelChars ? rawLabel.slice(0, maxLabelChars - 1) + "…" : rawLabel;
    const tw = Math.ceil(ctx.measureText(text).width) + 10;
    labelSpecs.push({ px, py, text, w: tw, h: 18, accent: fill, kind: "point" });
  });

  if (queryPoint) {
    const qx = toPx(queryPoint.x);
    const qy = toPy(queryPoint.y);
    ctx.save();
    ctx.strokeStyle = theme.bad;
    ctx.fillStyle = theme.bad;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(qx, qy, 8, 0, Math.PI * 2);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(qx - 11, qy);
    ctx.lineTo(qx + 11, qy);
    ctx.moveTo(qx, qy - 11);
    ctx.lineTo(qx, qy + 11);
    ctx.stroke();
    ctx.restore();
    const tw = Math.ceil(ctx.measureText(queryLabel).width) + 12;
    labelSpecs.push({ px: qx, py: qy, text: queryLabel, w: tw, h: 18, accent: theme.bad, kind: "query" });
  }

  // Place all labels with zero overlap and draw leader connectors when offset.
  const boxes = computeLabelBoxes(labelSpecs, cssW, cssH, { pad: 8 });
  ctx.font = `10.5px ${theme.monoFont}`;
  ctx.textBaseline = "middle";
  ctx.textAlign = "left";

  labelSpecs.forEach((spec, idx) => {
    const b = boxes[idx];
    if (!b) return;
    const cx = b.x + b.w / 2;
    const cy = b.y + b.h / 2;
    if (Math.hypot(cx - spec.px, cy - spec.py) > 16) {
      ctx.save();
      ctx.strokeStyle = theme.borderStrong;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(spec.px, spec.py);
      ctx.lineTo(cx, cy);
      ctx.stroke();
      ctx.restore();
    }

    ctx.save();
    ctx.fillStyle = spec.kind === "query" ? theme.bad : theme.bgSecondary;
    ctx.strokeStyle = spec.kind === "query" ? theme.bad : theme.border;
    ctx.lineWidth = 1;
    ctx.beginPath();
    if (typeof ctx.roundRect === "function") {
      ctx.roundRect(b.x, b.y, b.w, b.h, 5);
    } else {
      ctx.rect(b.x, b.y, b.w, b.h);
    }
    ctx.fill();
    ctx.stroke();

    ctx.fillStyle = spec.kind === "query" ? theme.accentInk : theme.color;
    ctx.fillText(spec.text, b.x + 5, b.y + b.h / 2 + 0.5);
    ctx.restore();
  });
}

// ── XSS-Safe DOM Builders (createElement + textContent only) ─────────────────

/** Render an accessible n x n cosine similarity heatmap table. */
export function renderCosineMatrix(
  container,
  matrix,
  labels,
  { caption = "Pairwise cosine similarity matrix (CLS unit vectors)", onSelectCell = null } = {},
) {
  const n = Array.isArray(matrix) ? matrix.length : 0;
  if (n === 0) {
    const p = document.createElement("p");
    p.className = "muted";
    p.textContent = "Embed at least two texts to compute cosine similarities.";
    container.replaceChildren(p);
    return;
  }

  const table = document.createElement("table");
  table.className = "gr-matrix";

  const cap = document.createElement("caption");
  cap.className = "gr-sr-only";
  cap.textContent = caption;
  table.append(cap);

  const thead = document.createElement("thead");
  const hr = document.createElement("tr");
  const corner = document.createElement("th");
  corner.scope = "col";
  corner.textContent = "Doc";
  hr.append(corner);

  for (let j = 0; j < n; j++) {
    const th = document.createElement("th");
    th.scope = "col";
    th.textContent = `D${j + 1}`;
    th.title = String(labels[j] ?? `Doc ${j + 1}`);
    hr.append(th);
  }
  thead.append(hr);
  table.append(thead);

  const tbody = document.createElement("tbody");
  for (let i = 0; i < n; i++) {
    const tr = document.createElement("tr");
    const rh = document.createElement("th");
    rh.scope = "row";
    rh.textContent = `D${i + 1}`;
    rh.title = String(labels[i] ?? `Doc ${i + 1}`);
    tr.append(rh);

    for (let j = 0; j < n; j++) {
      const td = document.createElement("td");
      const val = Number(matrix[i][j]) || 0;
      const pct = Math.max(0, Math.min(1, val));
      td.style.background = `color-mix(in srgb, var(--accent) ${(pct * 85).toFixed(0)}%, var(--bg-raised))`;
      td.style.color = pct > 0.62 ? "var(--accent-ink)" : "var(--color)";
      if (i === j) td.classList.add("gr-diag");

      if (typeof onSelectCell === "function") {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "gr-cell-btn";
        btn.style.color = "inherit";
        btn.textContent = val.toFixed(2);
        btn.setAttribute("aria-label", `Cosine similarity between D${i + 1} and D${j + 1}: ${val.toFixed(4)}`);
        btn.title = `D${i + 1} ↔ D${j + 1}: ${val.toFixed(4)}`;
        btn.addEventListener("click", () => onSelectCell(i, j, val));
        td.append(btn);
      } else {
        td.textContent = val.toFixed(2);
        td.title = `D${i + 1} ↔ D${j + 1}: ${val.toFixed(4)}`;
      }
      tr.append(td);
    }
    tbody.append(tr);
  }
  table.append(tbody);
  container.replaceChildren(table);
}

/** Render the first `count` dimensions of a 384-d [CLS] vector as a color-coded heatmap strip. */
export function renderVectorStrip(container, vec, { count = 96 } = {}) {
  const frag = document.createDocumentFragment();
  if (!vec || !vec.length) {
    const p = document.createElement("p");
    p.className = "muted";
    p.textContent = "Embed a document to inspect its 384-d [CLS] coordinates.";
    frag.append(p);
    container.replaceChildren(frag);
    return;
  }
  const slice = Array.from(vec.slice(0, count));
  const maxAbs = Math.max(1e-6, ...slice.map((v) => Math.abs(v)));
  slice.forEach((val, idx) => {
    const cell = document.createElement("span");
    cell.className = "gr-vec-cell";
    const t = Math.min(1, Math.abs(val) / maxAbs);
    const tone = val >= 0 ? "var(--accent)" : "var(--warn)";
    cell.style.background = `color-mix(in srgb, ${tone} ${(t * 92 + 8).toFixed(0)}%, var(--bg-raised))`;
    cell.title = `dim[${idx}] = ${val.toFixed(5)}`;
    frag.append(cell);
  });
  container.replaceChildren(frag);
}

/** Render the 12-layer ModernBERT alternating Global (RoPE 80k) / Local Sliding-Window (w=128) strip. */
export function renderLayerStrip(container, layerTypes = LAYER_TYPES) {
  const frag = document.createDocumentFragment();
  layerTypes.forEach((kind, idx) => {
    const chip = document.createElement("span");
    const isGlobal = kind === "global_attention";
    chip.className = isGlobal ? "gr-layer gr-layer-global" : "gr-layer gr-layer-local";
    chip.textContent = isGlobal ? `L${idx}·Global` : `L${idx}·Local`;
    chip.title = isGlobal
      ? `Layer ${idx}: Full 8,192-token Global Attention (RoPE θ=80,000)`
      : `Layer ${idx}: Sliding-Window Local Attention (window=128, RoPE θ=10,000)`;
    frag.append(chip);
  });
  container.replaceChildren(frag);
}
