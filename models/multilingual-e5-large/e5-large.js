// Front-end lifecycle-safe Web Worker clients, HiDPI Canvas 2D visualizers
// (1024-d mean-pooled sparkline + 16-bin histogram, 2D PCA semantic constellation with
// collision-free labels, 4-way E5 prefix/pooling ablation chart, 6-probe stress chart,
// Stage 1 Multilingual E5 Large -> Stage 2 BGE-reranker-base pipeline chart),
// drag-drop/paste wiring, and DOM helpers for intfloat/multilingual-e5-large.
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
  MAX_CONTEXT_TOKENS,
  POOLING,
  STAGE2_DTYPE,
  STAGE2_SIZE_MB,
  summarizeVector,
  WASM_DTYPE,
  WASM_SIZE_MB,
} from "./e5-large-core.mjs";

const E5_WORKER_URL = new URL("./worker.js", import.meta.url);
const RERANK_WORKER_URL = new URL("./reranker-worker.js", import.meta.url);

function makeDisposedError(reason) {
  const err = new Error(reason);
  err.isDisposed = true;
  return err;
}

export function isDisposedError(err) {
  return Boolean(err?.isDisposed || err?.cancelledByEpoch);
}

// ── 1. Shared FIFO Web Worker Client Base ────────────────────────────────────

class FifoWorkerClient {
  constructor({ workerFactory = null, url, name }) {
    this._workerFactory = workerFactory;
    this._url = url;
    this._name = name;
    this.worker = null;
    this.ready = false;
    this.device = "wasm";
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
    if (this._inFlight != null || !this._queue.length || !this.worker || !this.ready) return;
    const job = this._queue.shift();
    this._inFlight = job.id;
    this._pending.set(job.id, job);
    this.worker.postMessage(job.payload);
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

  /** Terminate worker and immediately reject every queued/in-flight/load promise with isDisposed=true. */
  dispose(reason = `${this._name} released from memory`) {
    this._teardownWorker(makeDisposedError(reason), { sendDispose: true });
  }
}

export class E5LargeEngine extends FifoWorkerClient {
  constructor({ workerFactory = null } = {}) {
    super({
      workerFactory,
      url: E5_WORKER_URL,
      name: "Multilingual E5 Large",
    });
    this.dtype = WASM_DTYPE;
    this.sizeMB = WASM_SIZE_MB;
    this.pooling = POOLING;
    this.dim = EMBEDDING_DIM;
    this.maxContextTokens = MAX_CONTEXT_TOKENS;
  }

  _info() {
    return {
      device: this.device,
      dtype: this.dtype,
      sizeMB: this.sizeMB,
      pooling: this.pooling,
      dim: this.dim,
      maxContextTokens: this.maxContextTokens,
    };
  }

  _onMessage(msg) {
    if (!msg) return;
    if (msg.type === "progress") {
      this.onProgress?.(msg.p);
    } else if (msg.type === "ready") {
      this.device = msg.device || "wasm";
      this.dtype = msg.dtype || WASM_DTYPE;
      this.sizeMB = msg.sizeMB ?? WASM_SIZE_MB;
      this.pooling = msg.pooling || POOLING;
      this.dim = msg.dim ?? EMBEDDING_DIM;
      this.maxContextTokens = msg.maxContextTokens ?? MAX_CONTEXT_TOKENS;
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
        truncatedFlags: msg.truncatedFlags || [],
        clsIds: msg.clsIds || [],
        sepIds: msg.sepIds || [],
        unkCounts: msg.unkCounts || [],
        samplePieces: msg.samplePieces || [],
        nanCount: msg.nanCount ?? 0,
        dim: msg.dim ?? this.dim,
        ms: msg.ms ?? 0,
        device: msg.device || this.device,
        dtype: msg.dtype || this.dtype,
        pooling: msg.pooling || this.pooling,
      });
      this._pumpQueue();
    } else if (msg.type === "error") {
      this._handleError(msg);
    }
  }

  /** Embed an array of texts via Mean (default) or CLS pooling + L2 norm (strictly FIFO-serialized). */
  embed(texts, { pooling = POOLING } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Multilingual E5 Large is not initialised yet."));
    }
    const list = Array.isArray(texts) ? texts.map((t) => String(t ?? "")) : [String(texts ?? "")];
    const id = ++this._id;
    return this._enqueue({
      type: "embed",
      id,
      texts: list,
      pooling: pooling === "cls" ? "cls" : "mean",
    });
  }
}

export class BgeRerankerClient extends FifoWorkerClient {
  constructor({ workerFactory = null } = {}) {
    super({
      workerFactory,
      url: RERANK_WORKER_URL,
      name: "BGE Reranker Base",
    });
    this.dtype = STAGE2_DTYPE;
    this.sizeMB = STAGE2_SIZE_MB;
    this.classNames = ["LABEL_0"];
  }

  _info() {
    return {
      device: this.device,
      dtype: this.dtype,
      sizeMB: this.sizeMB,
      classNames: this.classNames,
    };
  }

  _onMessage(msg) {
    if (!msg) return;
    if (msg.type === "progress") {
      this.onProgress?.(msg.p);
    } else if (msg.type === "ready") {
      this.device = msg.device || "wasm";
      this.dtype = msg.dtype || STAGE2_DTYPE;
      this.sizeMB = msg.sizeMB ?? STAGE2_SIZE_MB;
      if (Array.isArray(msg.classNames) && msg.classNames.length) {
        this.classNames = msg.classNames;
      }
      this._resolveReady(this._info());
    } else if (msg.type === "result") {
      if (msg.id == null) return;
      const job = this._pending.get(msg.id);
      if (!job) return;
      this._pending.delete(msg.id);
      if (this._inFlight === msg.id) this._inFlight = null;
      job.resolve({
        query: msg.query || "",
        results: msg.results || [],
        ranked: msg.ranked || [],
        classNames: Array.isArray(msg.classNames) && msg.classNames.length
          ? msg.classNames
          : this.classNames,
        nanCount: msg.nanCount ?? 0,
        ms: msg.ms ?? 0,
        device: msg.device || this.device,
        dtype: msg.dtype || this.dtype,
      });
      this._pumpQueue();
    } else if (msg.type === "error") {
      this._handleError(msg);
    }
  }

  /** Cross-encode (query, passages) pairs strictly FIFO-serialized. */
  rerank(query, passages) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Stage 2 BGE Reranker Base is not initialised yet."));
    }
    const cleanQuery = String(query ?? "").trim();
    const list = Array.isArray(passages) ? passages.map((p) => String(p ?? "")) : [];
    if (!cleanQuery) return Promise.reject(new Error("Provide a query for Stage 2 reranking."));
    if (!list.length) return Promise.reject(new Error("Provide passages for Stage 2 reranking."));
    const id = ++this._id;
    return this._enqueue({
      type: "rerank",
      id,
      query: cleanQuery,
      passages: list,
    });
  }
}

// ── 2. Design-Token Canvas Helpers (Zero Raw Hex Literals) ───────────────────

function readTokens() {
  const s = getComputedStyle(document.documentElement);
  const pick = (name, fallback) => {
    const v = s.getPropertyValue(name).trim();
    return v || fallback;
  };
  return {
    bgRaised: pick("--bg-raised", "rgb(255, 255, 255)"),
    bgSecondary: pick("--bg-secondary", "rgb(242, 239, 232)"),
    border: pick("--border", "rgb(226, 221, 211)"),
    color: pick("--color", "rgb(25, 24, 22)"),
    muted: pick("--muted", "rgb(87, 83, 78)"),
    accent: pick("--accent", "rgb(63, 53, 232)"),
    good: pick("--good", "rgb(21, 108, 50)"),
    bad: pick("--bad", "rgb(180, 35, 24)"),
    warn: pick("--warn", "rgb(138, 90, 0)"),
    fontMono: pick("--font-mono", "ui-monospace, monospace"),
    fontBody: pick("--font-body", "system-ui, sans-serif"),
  };
}

function setupHiDpiCanvas(canvas, cssHeight) {
  const dpr = Math.min(3, Math.max(1, window.devicePixelRatio || 1));
  const w = Math.max(
    260,
    Math.round(canvas.clientWidth || canvas.parentElement?.clientWidth || 320),
  );
  const h = Math.round(cssHeight);
  canvas.width = Math.round(w * dpr);
  canvas.height = Math.round(h * dpr);
  canvas.style.height = `${h}px`;
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}

function truncateTextToFit(ctx, text, maxW) {
  const str = String(text ?? "");
  if (ctx.measureText(str).width <= maxW) return str;
  let end = str.length;
  while (end > 1 && ctx.measureText(`${str.slice(0, end)}…`).width > maxW) {
    end -= 1;
  }
  return `${str.slice(0, Math.max(1, end))}…`;
}

// ── 3. Collision-Free 360px Label Placement + 2D PCA Constellation ───────────

/**
 * Deterministic collision-free label box placement around projected 2D points.
 */
export function computeLabelBoxes(nodes, canvasW, canvasH, { pad = 6, topPad = 26 } = {}) {
  const placed = [];
  const offsets = [
    [10, -14],
    [10, 4],
    [-10, -14],
    [-10, 4],
    [0, -22],
    [0, 14],
    [16, -24],
    [-16, 18],
  ];

  const overlaps = (a, b) =>
    !(a.x + a.w + 3 <= b.x || b.x + b.w + 3 <= a.x || a.y + a.h + 2 <= b.y || b.y + b.h + 2 <= a.y);

  for (const node of nodes) {
    let chosen = null;
    for (const [dx, dy] of offsets) {
      const xRaw = dx < 0 ? node.px + dx - node.w : node.px + dx;
      const x = Math.max(pad, Math.min(canvasW - pad - node.w, xRaw));
      const y = Math.max(topPad, Math.min(canvasH - pad - node.h, node.py + dy));
      const candidate = { x, y, w: node.w, h: node.h };
      if (!placed.some((p) => overlaps(candidate, p))) {
        chosen = candidate;
        break;
      }
    }
    if (!chosen) {
      const x = Math.max(pad, Math.min(canvasW - pad - node.w, node.px + 8));
      let y = Math.max(topPad, Math.min(canvasH - pad - node.h, node.py - 8));
      for (let step = 0; step < 12; step++) {
        const candidate = { x, y, w: node.w, h: node.h };
        if (!placed.some((p) => overlaps(candidate, p))) {
          chosen = candidate;
          break;
        }
        y = Math.min(canvasH - pad - node.h, y + node.h + 3);
      }
      if (!chosen) chosen = { x, y, w: node.w, h: node.h };
    }
    placed.push(chosen);
  }
  return placed;
}

export function renderPcaConstellationCanvas(canvas, items, qPoint, activeIndex = 0) {
  if (!canvas || !items?.length) return;
  const tokens = readTokens();
  const { ctx, w, h } = setupHiDpiCanvas(canvas, wOrMin(canvas, 250));

  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = tokens.bgRaised;
  ctx.fillRect(0, 0, w, h);

  const allPts = qPoint ? [...items.map((d) => d.point), qPoint] : items.map((d) => d.point);
  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;
  for (const pt of allPts) {
    if (pt.x < minX) minX = pt.x;
    if (pt.x > maxX) maxX = pt.x;
    if (pt.y < minY) minY = pt.y;
    if (pt.y > maxY) maxY = pt.y;
  }
  const spanX = Math.max(0.08, maxX - minX);
  const spanY = Math.max(0.08, maxY - minY);
  const padL = 24;
  const padR = 24;
  const padT = 34;
  const padB = 24;
  const toPx = (pt) => ({
    px: padL + ((pt.x - minX) / spanX) * (w - padL - padR),
    py: padT + (1 - (pt.y - minY) / spanY) * (h - padT - padB),
  });

  ctx.strokeStyle = tokens.border;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(padL, padT + (h - padT - padB) / 2);
  ctx.lineTo(w - padR, padT + (h - padT - padB) / 2);
  ctx.moveTo(padL + (w - padL - padR) / 2, padT);
  ctx.lineTo(padL + (w - padL - padR) / 2, h - padB);
  ctx.stroke();

  ctx.fillStyle = tokens.muted;
  ctx.font = `600 10px ${tokens.fontMono}`;
  ctx.fillText("2D PCA semantic constellation (1024-d mean)", 10, 18);

  const nodes = items.map((item, idx) => {
    const pos = toPx(item.point);
    const shortLbl = item.id || `D${idx + 1}`;
    ctx.font = `600 10px ${tokens.fontMono}`;
    const labelW = Math.min(84, Math.ceil(ctx.measureText(shortLbl).width) + 8);
    return { ...pos, w: labelW, h: 15, label: shortLbl, item, idx };
  });
  const qPx = qPoint ? toPx(qPoint) : null;
  if (qPx) {
    nodes.push({ px: qPx.px, py: qPx.py, w: 54, h: 15, label: "Query", isQuery: true });
  }

  const boxes = computeLabelBoxes(nodes, w, h, { pad: 6, topPad: 28 });

  if (qPx) {
    const topPos = toPx(items[0].point);
    ctx.save();
    ctx.setLineDash([4, 3]);
    ctx.strokeStyle = tokens.good;
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(qPx.px, qPx.py);
    ctx.lineTo(topPos.px, topPos.py);
    ctx.stroke();
    ctx.restore();
  }

  nodes.forEach((n, idx) => {
    const box = boxes[idx];
    if (n.isQuery) {
      ctx.fillStyle = tokens.accent;
      ctx.beginPath();
      ctx.moveTo(n.px, n.py - 7);
      ctx.lineTo(n.px + 7, n.py);
      ctx.lineTo(n.px, n.py + 7);
      ctx.lineTo(n.px - 7, n.py);
      ctx.closePath();
      ctx.fill();
    } else {
      const isSelected = n.idx === activeIndex;
      const isTop = n.idx === 0;
      ctx.fillStyle = isTop ? tokens.good : tokens.muted;
      ctx.beginPath();
      ctx.arc(n.px, n.py, isSelected ? 6 : 4.5, 0, Math.PI * 2);
      ctx.fill();
      if (isSelected) {
        ctx.strokeStyle = tokens.accent;
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(n.px, n.py, 9, 0, Math.PI * 2);
        ctx.stroke();
      }
    }

    ctx.fillStyle = n.isQuery ? tokens.accent : tokens.bgSecondary;
    ctx.fillRect(box.x, box.y, box.w, box.h);
    ctx.strokeStyle = n.isQuery ? tokens.accent : tokens.border;
    ctx.lineWidth = 1;
    ctx.strokeRect(box.x, box.y, box.w, box.h);
    ctx.fillStyle = n.isQuery ? tokens.bgRaised : tokens.color;
    ctx.font = `600 10px ${tokens.fontMono}`;
    ctx.fillText(truncateTextToFit(ctx, n.label, box.w - 6), box.x + 3, box.y + 11);
  });
}

function wOrMin(canvas, h) {
  return (canvas.clientWidth || 360) < 420 ? Math.max(220, h - 16) : h;
}

// ── 4. 1024-d Embedding Sparkline + 16-Bin Histogram ─────────────────────────

export function renderVectorSparklineHistogram(canvas, stats, vec) {
  if (!canvas || !vec?.length) return;
  const tokens = readTokens();
  const s = stats || summarizeVector(vec);
  const { ctx, w, h } = setupHiDpiCanvas(canvas, 240);

  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = tokens.bgRaised;
  ctx.fillRect(0, 0, w, h);

  ctx.fillStyle = tokens.muted;
  ctx.font = `600 10px ${tokens.fontMono}`;
  ctx.fillText(`1024-d L2-normalized vector (stride-2 · L2=${s.l2.toFixed(4)})`, 10, 16);

  const sparkTop = 26;
  const sparkH = 74;
  const midY = sparkTop + sparkH / 2;
  const padX = 12;
  const plotW = w - padX * 2;
  const maxAbs = Math.max(0.06, Math.abs(s.min), Math.abs(s.max));

  ctx.strokeStyle = tokens.border;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(padX, midY);
  ctx.lineTo(w - padX, midY);
  ctx.stroke();

  const stride = 2;
  const samples = Math.floor(vec.length / stride);
  const barW = Math.max(1, plotW / samples);
  for (let i = 0; i < samples; i++) {
    const val = Number(vec[i * stride]) || 0;
    const x = padX + (i / samples) * plotW;
    const mag = Math.min(1, Math.abs(val) / maxAbs) * (sparkH / 2 - 4);
    ctx.fillStyle = val >= 0 ? tokens.accent : tokens.warn;
    if (val >= 0) ctx.fillRect(x, midY - mag, Math.max(1, barW * 0.85), Math.max(1, mag));
    else ctx.fillRect(x, midY, Math.max(1, barW * 0.85), Math.max(1, mag));
  }

  const histTop = 122;
  const histH = 82;
  const bins = s.histogram || [];
  const maxBin = Math.max(1, ...bins);
  const binSlot = plotW / Math.max(1, bins.length);

  ctx.fillStyle = tokens.muted;
  ctx.font = `600 10px ${tokens.fontMono}`;
  ctx.fillText(`16-bin distribution (min ${s.min.toFixed(3)} · max ${s.max.toFixed(3)})`, 10, 114);

  bins.forEach((count, idx) => {
    const bh = (count / maxBin) * (histH - 8);
    const bx = padX + idx * binSlot + 2;
    const bw = Math.max(4, binSlot - 4);
    ctx.fillStyle = idx < bins.length / 2 ? tokens.warn : tokens.accent;
    ctx.fillRect(bx, histTop + histH - bh, bw, Math.max(1, bh));
  });

  ctx.fillStyle = tokens.muted;
  ctx.font = `500 9px ${tokens.fontMono}`;
  ctx.fillText(`-${s.histRange.toFixed(2)}`, padX, h - 8);
  ctx.fillText("0.00", padX + plotW / 2 - 12, h - 8);
  ctx.fillText(`+${s.histRange.toFixed(2)}`, w - padX - 30, h - 8);
}

// ── 5. Basics 4-Way E5 Protocol Ablation Chart ──────────────────────────────

export function renderAblationChartCanvas(canvas, comparisons) {
  if (!canvas || !comparisons?.length) return;
  const tokens = readTokens();
  const { ctx, w, h } = setupHiDpiCanvas(canvas, 232);

  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = tokens.bgRaised;
  ctx.fillRect(0, 0, w, h);

  ctx.fillStyle = tokens.muted;
  ctx.font = `600 10px ${tokens.fontMono}`;
  ctx.fillText(
    truncateTextToFit(
      ctx,
      "Retrieval separation margin (Mean Relevant - Mean Foil cosine)",
      w - 20,
    ),
    10,
    18,
  );

  const padL = 38;
  const padR = 14;
  const padT = 34;
  const padB = 42;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;

  const minM = Math.min(-0.04, ...comparisons.map((c) => c.margin - 0.02));
  const maxM = Math.max(0.14, ...comparisons.map((c) => c.margin + 0.04));
  const span = Math.max(0.08, maxM - minM);
  const yOf = (val) => padT + plotH - ((val - minM) / span) * plotH;
  const zeroY = yOf(0);

  ctx.strokeStyle = tokens.border;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(padL, zeroY);
  ctx.lineTo(w - padR, zeroY);
  ctx.stroke();

  const slotW = plotW / comparisons.length;
  comparisons.forEach((c, idx) => {
    const cx = padL + slotW * (idx + 0.5);
    const barW = Math.min(40, Math.max(16, slotW * 0.44));
    const yVal = yOf(c.margin);
    const topY = Math.min(yVal, zeroY);
    const barH = Math.max(3, Math.abs(yVal - zeroY));

    ctx.fillStyle = c.isRecommended ? tokens.good : c.margin > 0 ? tokens.accent : tokens.bad;
    ctx.fillRect(cx - barW / 2, topY, barW, barH);

    ctx.fillStyle = tokens.color;
    ctx.font = `600 10px ${tokens.fontMono}`;
    ctx.textAlign = "center";
    ctx.fillText(
      `${c.margin >= 0 ? "+" : ""}${c.margin.toFixed(3)}`,
      cx,
      c.margin >= 0 ? topY - 5 : topY + barH + 12,
    );

    ctx.fillStyle = tokens.color;
    ctx.fillText(truncateTextToFit(ctx, c.shortLabel, slotW - 6), cx, h - 24);
    ctx.fillStyle = tokens.muted;
    ctx.font = `500 9px ${tokens.fontMono}`;
    ctx.fillText(truncateTextToFit(ctx, c.subLabel || "", slotW - 6), cx, h - 10);
  });
  ctx.textAlign = "start";
}

// ── 6. Wild Stress Probes Margin Chart ───────────────────────────────────────

export function renderAdversarialChartCanvas(canvas, probes) {
  if (!canvas || !probes?.length) return;
  const tokens = readTokens();
  const { ctx, w, h } = setupHiDpiCanvas(canvas, 232);

  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = tokens.bgRaised;
  ctx.fillRect(0, 0, w, h);

  ctx.fillStyle = tokens.muted;
  ctx.font = `600 10px ${tokens.fontMono}`;
  ctx.fillText(
    truncateTextToFit(ctx, "Live separation margin cos(A,B) - cos(A,C)", w - 20),
    10,
    18,
  );

  const padL = 38;
  const padR = 14;
  const padT = 32;
  const padB = 40;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;

  const minM = Math.min(-0.06, ...probes.map((p) => p.margin - 0.02));
  const maxM = Math.max(0.15, ...probes.map((p) => p.margin + 0.04));
  const span = Math.max(0.08, maxM - minM);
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

    ctx.fillStyle = tokens.muted;
    ctx.fillText(`P${idx + 1}`, cx, h - 12);
  });
  ctx.textAlign = "start";
}

// ── 7. Multi-Model Stage 1 E5 Cosine vs Stage 2 BGE Reranker Logit Chart ────

export function renderRerankPipelineCanvas(canvas, rows) {
  if (!canvas || !rows?.length) return;
  const tokens = readTokens();
  const rowCount = rows.length;
  const { ctx, w, h } = setupHiDpiCanvas(canvas, Math.max(196, 60 + rowCount * 44));

  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = tokens.bgRaised;
  ctx.fillRect(0, 0, w, h);

  ctx.fillStyle = tokens.muted;
  ctx.font = `600 10px ${tokens.fontMono}`;
  ctx.fillText(
    truncateTextToFit(
      ctx,
      "Stage 1 E5 cosine vs Stage 2 BGE-reranker sigmoid & logit",
      w - 20,
    ),
    10,
    18,
  );

  const padL = 12;
  const padR = 12;
  const labelW = Math.min(118, Math.max(76, Math.round(w * 0.24)));
  const rightMetaW = 92;
  const maxBarW = Math.max(52, w - padL - padR - labelW - rightMetaW);

  rows.forEach((r, idx) => {
    const y = 34 + idx * 42;
    ctx.font = `600 11px ${tokens.fontMono}`;
    ctx.fillStyle = r.relevant ? tokens.good : tokens.color;
    ctx.fillText(
      truncateTextToFit(ctx, `#${r.stage2Rank} ${r.id} (S1 #${r.stage1Rank})`, labelW - 6),
      padL,
      y + 12,
    );

    const barX = padL + labelW;
    const cosW = Math.max(4, Math.min(maxBarW, Math.max(0, r.e5Cosine) * maxBarW));
    ctx.fillStyle = tokens.bgSecondary;
    ctx.fillRect(barX, y + 2, maxBarW, 10);
    ctx.fillStyle = tokens.accent;
    ctx.fillRect(barX, y + 2, cosW, 10);

    const probW = Math.max(4, Math.min(maxBarW, Math.max(0, r.rerankProb) * maxBarW));
    ctx.fillStyle = tokens.bgSecondary;
    ctx.fillRect(barX, y + 16, maxBarW, 10);
    ctx.fillStyle = r.relevant ? tokens.good : tokens.warn;
    ctx.fillRect(barX, y + 16, probW, 10);

    ctx.textAlign = "right";
    ctx.font = `500 10px ${tokens.fontMono}`;
    ctx.fillStyle = tokens.color;
    ctx.fillText(`cos ${r.e5Cosine.toFixed(3)}`, w - padR, y + 11);
    ctx.fillStyle = r.rerankLogit >= 0 ? tokens.good : tokens.muted;
    ctx.fillText(`logit ${r.rerankLogit.toFixed(2)}`, w - padR, y + 25);
    ctx.textAlign = "start";
  });
}

// ── 8. Yield, File Upload, Drag-Drop (No stopPropagation) & Window Paste ─────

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

export function el(tag, props = {}, children = []) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(props || {})) {
    if (v == null || v === false) continue;
    if (k === "className") node.className = String(v);
    else if (k === "textContent") node.textContent = String(v);
    else if (k === "dataset" && typeof v === "object") {
      for (const [dk, dv] of Object.entries(v)) node.dataset[dk] = String(dv);
    } else if (k.startsWith("on") && typeof v === "function") {
      node.addEventListener(k.slice(2).toLowerCase(), v);
    } else if (v === true) {
      node.setAttribute(k, "");
    } else {
      node.setAttribute(k, String(v));
    }
  }
  const kids = Array.isArray(children) ? children : [children];
  for (const child of kids) {
    if (child == null) continue;
    node.append(typeof child === "string" || typeof child === "number" ? String(child) : child);
  }
  return node;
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
