// Front-end lifecycle-safe Web Worker clients, HiDPI Canvas 2D visualizers
// (768-d [CLS] sparkline + 16-bin histogram, 2D PCA constellation with collision-free
// labels, NxN cosine similarity heatmap, [CLS] vs Mean & 25-tok vs 512-tok ablation chart,
// 6-probe stress margin chart, Stage 1 Biomedical NER -> Stage 2 SapBERT UMLS linking chart),
// drag-drop/paste wiring, and pure DOM helpers for cambridgeltl/SapBERT-from-PubMedBERT-fulltext.
//
// Invariants:
// - Strict outbound FIFO serialization (<= 1 in-flight op per worker) for both workers.
// - Worker-identity guards so late messages from a terminated worker never corrupt state.
// - Fatal "error" / "messageerror" and load-phase error teardown so Retry spawns a clean worker.
// - Immediate-reject dispose() tagged with err.isDisposed = true so Release never flashes .status.err.
// - Tracked Blob URL cleanup on pagehide.
// - DOM-only node construction and zero raw hex color literals anywhere.

import {
  EMBEDDING_DIM,
  ENTITY_MAX_SEQ,
  FULL_MAX_SEQ,
  MAX_POSITION_EMBEDDINGS,
  POOLING,
  STAGE1_DTYPE,
  STAGE1_SIZE_MB,
  WASM_DTYPE,
  WASM_SIZE_MB,
} from "./sapbert-core.mjs";

const SAPBERT_WORKER_URL = new URL("./worker.js", import.meta.url);
const BIOMED_NER_WORKER_URL = new URL("../biomedical-ner/worker.js", import.meta.url);

function makeDisposedError(reason) {
  const err = new Error(reason);
  err.isDisposed = true;
  return err;
}

export function isDisposedError(err) {
  return Boolean(err?.isDisposed || err?.cancelledByEpoch);
}

export function clearChildren(el) {
  if (el) el.replaceChildren();
}

// ── 1. Base FIFO Worker Client ───────────────────────────────────────────────

class FifoWorkerClient {
  constructor({ workerFactory = null, url, name }) {
    this._workerFactory = workerFactory;
    this._url = url;
    this._name = name;
    this.worker = null;
    this.ready = false;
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
      ? this._workerFactory(this._url)
      : new Worker(this._url, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || `${this._name} worker crashed or failed to start`));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error(`${this._name} worker sent an unreadable message`));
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

  _resolveReady(info) {
    this.ready = true;
    this._loading = false;
    const waiters = this._loadWaiters;
    this._loadWaiters = [];
    for (const w of waiters) w.resolve(info);
    this._pumpQueue();
  }

  _handleError(msg) {
    const err = new Error(msg.message || `${this._name} worker error`);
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

  _enqueue(payload) {
    return new Promise((resolve, reject) => {
      this._queue.push({ id: payload.id, payload, resolve, reject });
      this._pumpQueue();
    });
  }

  dispose(reason = `${this._name} released from memory`, { sendDispose = true } = {}) {
    this._teardownWorker(makeDisposedError(reason), { sendDispose });
  }
}

// ── 2. cambridgeltl/SapBERT-from-PubMedBERT-fulltext Worker Client ───────────

export class SapBertEngine extends FifoWorkerClient {
  constructor({ workerFactory = null } = {}) {
    super({
      workerFactory,
      url: SAPBERT_WORKER_URL,
      name: "SapBERT-from-PubMedBERT-fulltext",
    });
    this.device = "wasm";
    this.dtype = WASM_DTYPE;
    this.sizeMB = WASM_SIZE_MB;
    this.pooling = POOLING;
    this.dim = EMBEDDING_DIM;
    this.maxSeqLength = FULL_MAX_SEQ;
    this.maxPositionEmbeddings = MAX_POSITION_EMBEDDINGS;
  }

  _info() {
    return {
      device: this.device,
      dtype: this.dtype,
      sizeMB: this.sizeMB,
      pooling: this.pooling,
      dim: this.dim,
      maxSeqLength: this.maxSeqLength,
      maxPositionEmbeddings: this.maxPositionEmbeddings,
    };
  }

  _onMessage(msg) {
    if (!msg || typeof msg !== "object") return;
    if (msg.type === "progress") {
      this.onProgress?.(msg.p);
    } else if (msg.type === "ready") {
      this.device = msg.device || "wasm";
      this.dtype = msg.dtype || WASM_DTYPE;
      this.sizeMB = msg.sizeMB ?? WASM_SIZE_MB;
      this.pooling = msg.pooling || POOLING;
      this.dim = msg.dim ?? EMBEDDING_DIM;
      this.maxSeqLength = msg.maxSeqLength ?? FULL_MAX_SEQ;
      this.maxPositionEmbeddings = msg.maxPositionEmbeddings ?? MAX_POSITION_EMBEDDINGS;
      this._resolveReady(this._info());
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
        truncatedAtLimit: msg.truncatedAtLimit || [],
        truncatedAt25: msg.truncatedAt25 || [],
        clsIds: msg.clsIds || [],
        sepIds: msg.sepIds || [],
        unkCounts: msg.unkCounts || [],
        subwordCounts: msg.subwordCounts || [],
        samplePieces: msg.samplePieces || [],
        nanCount: msg.nanCount ?? 0,
        dim: msg.dim ?? this.dim,
        ms: msg.ms ?? 0,
        device: msg.device || this.device,
        dtype: msg.dtype || this.dtype,
        pooling: msg.pooling || this.pooling,
        seqLimit: msg.seqLimit ?? this.maxSeqLength,
      });
      this._pumpQueue();
    } else if (msg.type === "error") {
      this._handleError(msg);
    }
  }

  /** Coalesced load() for Xenova/SapBERT-from-PubMedBERT-fulltext (WASM q8, 110.79 MB). */
  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) return Promise.resolve(this._info());
    const worker = this._ensureWorker();
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (this._loadWaiters.length === 1 && !this._loading) {
        this._loading = true;
        worker.postMessage({ type: "load" });
      }
    });
  }

  /** Embed biomedical texts via [CLS] (default) or Mean pooling + L2 norm (FIFO-serialized). */
  embed(texts, { pooling = POOLING, seqLimit = FULL_MAX_SEQ } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(
        new Error("SapBERT-from-PubMedBERT-fulltext is not initialised yet."),
      );
    }
    const list = Array.isArray(texts) ? texts.map((t) => String(t ?? "")) : [String(texts ?? "")];
    const id = ++this._id;
    return this._enqueue({
      type: "embed",
      id,
      texts: list,
      pooling: pooling === "mean" ? "mean" : "cls",
      seqLimit: seqLimit === ENTITY_MAX_SEQ ? ENTITY_MAX_SEQ : FULL_MAX_SEQ,
    });
  }

  /** Terminate worker and reject pending operations with isDisposed=true. */
  dispose(reason = "SapBERT-from-PubMedBERT-fulltext released from memory") {
    super.dispose(reason, { sendDispose: true });
  }
}

// ── 3. Stage 1 Biomedical NER Worker Client (../biomedical-ner/worker.js) ────

export class BiomedNerStageClient extends FifoWorkerClient {
  constructor({ workerFactory = null } = {}) {
    super({
      workerFactory,
      url: BIOMED_NER_WORKER_URL,
      name: "Biomedical NER (d4data/biomedical-ner-all)",
    });
    this.device = "wasm";
    this.dtype = STAGE1_DTYPE;
    this.sizeMB = STAGE1_SIZE_MB;
  }

  _info() {
    return { device: this.device, dtype: this.dtype, sizeMB: this.sizeMB };
  }

  _onMessage(msg) {
    if (!msg || typeof msg !== "object") return;
    if (msg.type === "progress") {
      this.onProgress?.(msg.p);
    } else if (msg.type === "ready") {
      this.device = msg.device || "wasm";
      this._resolveReady(this._info());
    } else if (msg.type === "ner") {
      if (msg.id == null) return;
      const job = this._pending.get(msg.id);
      if (!job) return;
      this._pending.delete(msg.id);
      if (this._inFlight === msg.id) this._inFlight = null;
      job.resolve({
        text: msg.text || "",
        tokens: msg.tokens || [],
        spans: msg.spans || [],
        ms: msg.ms ?? 0,
        device: msg.device || this.device,
      });
      this._pumpQueue();
    } else if (msg.type === "error") {
      this._handleError(msg);
    }
  }

  /** Coalesced load() for onnx-community/biomedical-ner-all-ONNX via ../biomedical-ner/worker.js. */
  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) return Promise.resolve(this._info());
    const worker = this._ensureWorker();
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (this._loadWaiters.length === 1 && !this._loading) {
        this._loading = true;
        worker.postMessage({ type: "load" });
      }
    });
  }

  /** Extract clinical entity spans from free text via ../biomedical-ner/worker.js. */
  extract(text) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Stage 1 Biomedical NER is not initialised yet."));
    }
    const id = ++this._id;
    return this._enqueue({
      type: "ner",
      id,
      text: String(text ?? ""),
    });
  }

  /** ../biomedical-ner/worker.js has no dispose message handler; terminate() frees its WASM heap. */
  dispose(reason = "Stage 1 (Biomedical NER) released from memory") {
    super.dispose(reason, { sendDispose: false });
  }
}

// ── 4. Design-Token Reader & HiDPI Canvas Setup ──────────────────────────────

export function readThemeTokens() {
  if (typeof document === "undefined" || typeof getComputedStyle !== "function") {
    return {
      bg: "Canvas",
      bgRaised: "Canvas",
      bgSecondary: "Canvas",
      color: "CanvasText",
      muted: "GrayText",
      border: "GrayText",
      accent: "Highlight",
      good: "CanvasText",
      bad: "CanvasText",
      warn: "CanvasText",
      fontMono: "ui-monospace, monospace",
      fontBody: "system-ui, sans-serif",
    };
  }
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

// ── 5. 768-d [CLS] Sparkline + 16-Bin Histogram Canvas ───────────────────────

export function renderVectorSparklineHistogram(
  canvas,
  vec,
  stats,
  { title = "768-d [CLS] unit vector" } = {},
) {
  if (!canvas || !vec?.length) return;
  const tokens = readThemeTokens();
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

  ctx.strokeStyle = tokens.border;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(sparkX, midY);
  ctx.lineTo(sparkX + sparkW, midY);
  ctx.stroke();

  const absMax = Math.max(0.08, Math.abs(stats?.min || 0), Math.abs(stats?.max || 0));
  const step = Math.max(1, Math.ceil(vec.length / Math.max(160, Math.floor(sparkW))));
  const barW = Math.max(1, (sparkW / vec.length) * step);
  for (let i = 0; i < vec.length; i += step) {
    const val = Number(vec[i]) || 0;
    const x = sparkX + (i / vec.length) * sparkW;
    const mag = Math.min(1, Math.abs(val) / absMax) * (sparkH * 0.44);
    ctx.fillStyle = val >= 0 ? tokens.accent : tokens.good;
    ctx.fillRect(x, val >= 0 ? midY - mag : midY, Math.max(1, barW - 0.2), mag);
  }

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
  { title = "2D PCA UMLS synonym constellation", activeIndex = -1, rayIndices = [] } = {},
) {
  if (!canvas || !points?.length) return [];
  const tokens = readThemeTokens();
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
    const lbl = String(pt.label || `U${pt.idx + 1}`);
    const wBox = Math.min(82, Math.max(32, ctx.measureText(lbl).width + 8));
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

// ── 7. Pairwise Cosine Matrix Heatmap Canvas ─────────────────────────────────

export function renderSimilarityMatrixCanvas(
  canvas,
  matrix,
  labels,
  { threshold = 0.58, title = "Pairwise biomedical cosine matrix" } = {},
) {
  if (!canvas || !matrix?.length) return;
  const tokens = readThemeTokens();
  const n = Math.min(12, matrix.length);
  const { ctx, w, h } = setupHiDpiCanvas(canvas, Math.max(210, 56 + n * 20));

  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = tokens.bgRaised;
  ctx.fillRect(0, 0, w, h);

  ctx.fillStyle = tokens.muted;
  ctx.font = `600 11px ${tokens.fontMono}`;
  ctx.fillText(truncateTextToFit(ctx, title, w - 24), 12, 18);

  const labelPad = 56;
  const gridSize = Math.min(w - labelPad - 18, h - 46);
  const cell = Math.max(10, Math.floor(gridSize / n));
  const startX = labelPad;
  const startY = 34;

  ctx.font = `500 9px ${tokens.fontMono}`;
  for (let i = 0; i < n; i++) {
    const lbl = truncateTextToFit(ctx, labels?.[i] || `T${i + 1}`, labelPad - 10);
    ctx.fillStyle = tokens.muted;
    ctx.textAlign = "right";
    ctx.fillText(lbl, startX - 6, startY + i * cell + cell * 0.68);
    ctx.textAlign = "center";
    ctx.fillText(lbl, startX + i * cell + cell / 2, startY - 5);

    for (let j = 0; j < n; j++) {
      const val = Number(matrix[i][j]) || 0;
      const x = startX + j * cell;
      const y = startY + i * cell;
      const clamped = Math.max(0, Math.min(1, val));
      ctx.fillStyle = tokens.bgSecondary;
      ctx.fillRect(x + 1, y + 1, cell - 2, cell - 2);
      ctx.globalAlpha = 0.15 + clamped * 0.85;
      ctx.fillStyle = i === j ? tokens.accent : val >= threshold ? tokens.good : tokens.accent;
      ctx.fillRect(x + 1, y + 1, cell - 2, cell - 2);
      ctx.globalAlpha = 1;
      if (cell >= 22) {
        ctx.fillStyle = tokens.color;
        ctx.textAlign = "center";
        ctx.fillText(val.toFixed(2), x + cell / 2, y + cell * 0.65);
      }
    }
  }
  ctx.textAlign = "start";
}

// ── 8. Basics [CLS] vs Mean & 25-tok vs 512-tok Ablation Chart ───────────────

export function renderPoolingAblationCanvas(canvas, comparisons) {
  if (!canvas || !comparisons?.length) return;
  const tokens = readThemeTokens();
  const { ctx, w, h } = setupHiDpiCanvas(canvas, 236);

  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = tokens.bgRaised;
  ctx.fillRect(0, 0, w, h);

  ctx.fillStyle = tokens.muted;
  ctx.font = `600 11px ${tokens.fontMono}`;
  ctx.fillText("Synonym separation margin: mean(synonym cos) − mean(distractor cos)", 12, 18);

  const startX = 16;
  const labelW = Math.min(176, Math.round(w * 0.37));
  const barAreaW = Math.max(80, w - startX - labelW - 70);
  const rowH = 44;
  const maxVal = Math.max(0.18, ...comparisons.map((c) => Math.abs(c.margin || 0)));

  comparisons.forEach((c, idx) => {
    const y = 34 + idx * rowH;
    ctx.fillStyle = tokens.color;
    ctx.font = `600 11px ${tokens.fontBody}`;
    ctx.fillText(truncateTextToFit(ctx, c.label, labelW - 8), startX, y + 20);

    const bx = startX + labelW;
    ctx.fillStyle = tokens.bgSecondary;
    ctx.fillRect(bx, y + 7, barAreaW, 20);

    const frac = Math.max(0, Math.min(1, Math.max(0, c.margin) / maxVal));
    ctx.fillStyle = c.official ? tokens.good : c.margin >= 0.08 ? tokens.accent : tokens.warn;
    ctx.fillRect(bx, y + 7, frac * barAreaW, 20);

    ctx.fillStyle = tokens.muted;
    ctx.font = `600 10px ${tokens.fontMono}`;
    ctx.fillText(
      `${c.margin >= 0 ? "+" : ""}${c.margin.toFixed(3)}`,
      bx + barAreaW + 8,
      y + 21,
    );
  });
}

// ── 9. Wild Adversarial Margin Chart ─────────────────────────────────────────

export function renderAdversarialChartCanvas(canvas, probes) {
  if (!canvas || !probes?.length) return;
  const tokens = readThemeTokens();
  const rowH = 38;
  const { ctx, w, h } = setupHiDpiCanvas(canvas, 56 + probes.length * rowH);

  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = tokens.bgRaised;
  ctx.fillRect(0, 0, w, h);

  ctx.fillStyle = tokens.muted;
  ctx.font = `600 11px ${tokens.fontMono}`;
  ctx.fillText("Live probe separation margin: cos(A, synonym B) − cos(A, trap C)", 12, 18);

  const labelW = Math.min(188, Math.round(w * 0.4));
  const chartX = 12 + labelW;
  const chartW = Math.max(90, w - chartX - 66);
  const zeroX = chartX + chartW * 0.4;
  const maxMag = Math.max(0.25, ...probes.map((p) => Math.abs(p.margin || 0)));

  ctx.strokeStyle = tokens.border;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(zeroX, 28);
  ctx.lineTo(zeroX, h - 14);
  ctx.stroke();

  probes.forEach((p, idx) => {
    const y = 34 + idx * rowH;
    ctx.fillStyle = tokens.color;
    ctx.font = `500 11px ${tokens.fontBody}`;
    ctx.fillText(truncateTextToFit(ctx, p.label, labelW - 10), 12, y + 18);

    const mag = (Math.abs(p.margin) / maxMag) * (chartW * 0.52);
    ctx.fillStyle = p.margin > 0.02 ? tokens.good : tokens.bad;
    if (p.margin >= 0) {
      ctx.fillRect(zeroX, y + 6, mag, 18);
    } else {
      ctx.fillRect(Math.max(chartX, zeroX - mag), y + 6, mag, 18);
    }

    ctx.fillStyle = tokens.muted;
    ctx.font = `600 10px ${tokens.fontMono}`;
    ctx.fillText(
      `${p.margin >= 0 ? "+" : ""}${p.margin.toFixed(3)}`,
      chartX + chartW + 8,
      y + 19,
    );
  });
}

// ── 10. Multi-Model Stage 1 NER -> Stage 2 SapBERT UMLS Linking Chart ────────

export function renderTwoStageUmlsCanvas(canvas, rows) {
  if (!canvas || !rows?.length) return;
  const tokens = readThemeTokens();
  const rowH = 38;
  const { ctx, w, h } = setupHiDpiCanvas(canvas, 58 + rows.length * rowH);

  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = tokens.bgRaised;
  ctx.fillRect(0, 0, w, h);

  ctx.fillStyle = tokens.muted;
  ctx.font = `600 11px ${tokens.fontMono}`;
  ctx.fillText(
    "Stage 1 NER confidence (blue) vs Stage 2 SapBERT UMLS top-1 cosine (green/amber)",
    12,
    18,
  );

  const labelW = Math.min(180, Math.round(w * 0.36));
  const barX = 12 + labelW;
  const barW = Math.max(80, w - barX - 64);

  rows.forEach((r, idx) => {
    const y = 34 + idx * rowH;
    ctx.fillStyle = tokens.color;
    ctx.font = `600 11px ${tokens.fontBody}`;
    ctx.fillText(truncateTextToFit(ctx, `${r.spanText} -> ${r.cui}`, labelW - 10), 12, y + 18);

    ctx.fillStyle = tokens.bgSecondary;
    ctx.fillRect(barX, y + 4, barW, 10);
    ctx.fillRect(barX, y + 17, barW, 10);

    ctx.fillStyle = tokens.accent;
    ctx.fillRect(barX, y + 4, Math.max(0, Math.min(1, r.nerScore)) * barW, 10);

    ctx.fillStyle = r.tone === "good" ? tokens.good : r.tone === "warn" ? tokens.warn : tokens.bad;
    ctx.fillRect(barX, y + 17, Math.max(0, Math.min(1, r.umlsCosine)) * barW, 10);

    ctx.fillStyle = tokens.muted;
    ctx.font = `600 10px ${tokens.fontMono}`;
    ctx.fillText(`${r.umlsCosine.toFixed(2)}`, barX + barW + 8, y + 25);
  });
}

// ── 11. Safe File Input, Document Drag-Drop & Paste, Blob Download, Yield ────

const pendingUrls = new Set();

export function triggerBlobDownload(filename, content, mimeType = "text/plain;charset=utf-8") {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  pendingUrls.add(url);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.style.display = "none";
  document.body.append(a);
  a.click();
  setTimeout(() => {
    a.remove();
    URL.revokeObjectURL(url);
    pendingUrls.delete(url);
  }, 1500);
}

export function revokePendingDownloads() {
  for (const url of pendingUrls) {
    try {
      URL.revokeObjectURL(url);
    } catch {
      // Ignore cleanup errors.
    }
  }
  pendingUrls.clear();
}

export async function readTextFile(file) {
  if (!file) throw new Error("No file selected.");
  if (file.size > 2 * 1024 * 1024) {
    throw new Error(`File "${file.name}" exceeds the 2 MB browser text upload limit.`);
  }
  return await file.text();
}

export function wireDocumentDropAndPaste({
  input,
  dropZone,
  onFiles,
  onTextPaste,
  isLocked = () => false,
  onError = () => {},
} = {}) {
  let dragDepth = 0;

  const setActive = (active) => {
    dropZone?.classList.toggle("is-dragover", active);
  };

  if (input) {
    input.addEventListener("change", () => {
      const files = input.files ? [...input.files] : [];
      input.value = "";
      if (files.length) void onFiles?.(files);
    });
  }

  const onDragEnter = (e) => {
    if (!e.dataTransfer?.types?.includes("Files")) return;
    e.preventDefault();
    dragDepth += 1;
    setActive(true);
  };
  const onDragOver = (e) => {
    if (!e.dataTransfer?.types?.includes("Files")) return;
    e.preventDefault();
    if (e.dataTransfer) e.dataTransfer.dropEffect = isLocked() ? "none" : "copy";
  };
  const onDragLeave = (e) => {
    if (!e.dataTransfer?.types?.includes("Files")) return;
    dragDepth = Math.max(0, dragDepth - 1);
    if (dragDepth === 0) setActive(false);
  };
  const onDrop = (e) => {
    if (!e.dataTransfer?.files?.length) return;
    e.preventDefault();
    dragDepth = 0;
    setActive(false);
    if (isLocked()) {
      onError("Wait for the active model run to finish before dropping files.");
      return;
    }
    void onFiles?.([...e.dataTransfer.files]);
  };
  const onDragEnd = () => {
    dragDepth = 0;
    setActive(false);
  };

  const onPaste = (e) => {
    if (e.defaultPrevented) return;
    const target = e.target;
    if (
      target instanceof HTMLElement &&
      (target.tagName === "INPUT" || target.tagName === "TEXTAREA" || target.isContentEditable)
    ) {
      return;
    }
    const files = e.clipboardData?.files ? [...e.clipboardData.files] : [];
    if (files.length) {
      e.preventDefault();
      if (!isLocked()) void onFiles?.(files);
      return;
    }
    const txt = e.clipboardData?.getData("text/plain")?.trim();
    if (txt && onTextPaste) {
      e.preventDefault();
      if (!isLocked()) void onTextPaste(txt);
    }
  };

  document.addEventListener("dragenter", onDragEnter, true);
  document.addEventListener("dragover", onDragOver, true);
  document.addEventListener("dragleave", onDragLeave, true);
  document.addEventListener("drop", onDrop, true);
  window.addEventListener("dragend", onDragEnd, true);
  window.addEventListener("blur", onDragEnd);
  document.addEventListener("paste", onPaste);

  return () => {
    document.removeEventListener("dragenter", onDragEnter, true);
    document.removeEventListener("dragover", onDragOver, true);
    document.removeEventListener("dragleave", onDragLeave, true);
    document.removeEventListener("drop", onDrop, true);
    window.removeEventListener("dragend", onDragEnd, true);
    window.removeEventListener("blur", onDragEnd);
    document.removeEventListener("paste", onPaste);
  };
}

export function yieldToMain() {
  if (typeof globalThis.scheduler?.yield === "function") {
    return globalThis.scheduler.yield();
  }
  return new Promise((resolve) => setTimeout(resolve, 0));
}
