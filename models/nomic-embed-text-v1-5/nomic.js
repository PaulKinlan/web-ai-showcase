// Browser-side clients + DOM/canvas helpers for the Nomic Embed Text v1.5 suite.
//
// Invariants:
// - Strict outbound FIFO (≤ 1 in-flight op per worker); coalesced load(); worker-identity guards so
//   late messages from a terminated worker are ignored.
// - Fatal "error"/"messageerror" and load-phase errors tear the worker down so Retry starts clean.
// - dispose() rejects queued/in-flight/load promises immediately with err.isDisposed = true, so an
//   intentional Release never flashes a red .status.err.
// - DOM-only node construction (no HTML strings), theme colours read from public/styles.css tokens.

import {
  FULL_DIM,
  POOLING,
  RERANKER_DTYPE,
  RERANKER_SIZE_MB,
  WASM_DTYPE,
  WASM_SIZE_MB,
} from "./nomic-core.mjs";

const NOMIC_WORKER_URL = new URL("./worker.js", import.meta.url);
const RERANKER_WORKER_URL = new URL("./reranker-worker.js", import.meta.url);

function disposedError(reason) {
  const err = new Error(reason);
  err.isDisposed = true;
  return err;
}

class SerialWorkerClient {
  constructor({ url, name, workerFactory = null }) {
    this._url = url;
    this._name = name;
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.info = null;
    this._loading = false;
    this._loadWaiters = [];
    this._pending = new Map();
    this._queue = [];
    this._inFlight = null;
    this._id = 0;
    this.onProgress = null;
    this.onBatch = null;
  }

  _ensureWorker() {
    if (this.worker) return this.worker;
    const worker = this._workerFactory
      ? this._workerFactory(this._url)
      : new Worker(this._url, { type: "module" });
    const fatal = (err) => {
      if (this.worker === worker) this._teardown(err);
    };
    worker.addEventListener("message", (e) => {
      if (this.worker === worker) this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      e?.preventDefault?.();
      fatal(new Error(e?.message || `${this._name} worker crashed or failed to start`));
    });
    worker.addEventListener(
      "messageerror",
      () => fatal(new Error(`${this._name} worker sent an unreadable message`)),
    );
    this.worker = worker;
    return worker;
  }

  _teardown(err, { sendDispose = false } = {}) {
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
    const waiters = this._loadWaiters.splice(0);
    const pending = [...this._pending.values()];
    this._pending.clear();
    this._inFlight = null;
    const queued = this._queue.splice(0);
    for (const x of [...waiters, ...pending, ...queued]) x.reject(err);
  }

  _pump() {
    if (this._inFlight != null || !this._queue.length || !this.worker || !this.ready) return;
    const job = this._queue.shift();
    this._inFlight = job.id;
    this._pending.set(job.id, job);
    this.worker.postMessage(job.payload);
  }

  _settle(id, fn) {
    const job = this._pending.get(id);
    if (!job) return;
    this._pending.delete(id);
    if (this._inFlight === id) this._inFlight = null;
    fn(job);
    this._pump();
  }

  _onMessage(msg) {
    if (!msg) return;
    if (msg.type === "progress") this.onProgress?.(msg.p);
    else if (msg.type === "batch") this._pending.get(msg.id)?.onBatch?.(msg.done, msg.total);
    else if (msg.type === "ready") {
      this.ready = true;
      this._loading = false;
      this.info = { ...msg };
      for (const w of this._loadWaiters.splice(0)) w.resolve(this.info);
      this._pump();
    } else if (msg.type === "result") {
      if (msg.id != null) this._settle(msg.id, (job) => job.resolve(msg));
    } else if (msg.type === "error") {
      const err = new Error(msg.message || `${this._name} worker error`);
      if (msg.id != null && this._pending.has(msg.id)) {
        this._settle(msg.id, (job) => job.reject(err));
      } else if (!this.ready || this._loadWaiters.length) this._teardown(err);
      else if (this._inFlight != null) this._settle(this._inFlight, (job) => job.reject(err));
    }
  }

  /** Coalesced load: concurrent callers share one worker "load" message. */
  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) return Promise.resolve(this.info);
    const worker = this._ensureWorker();
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (!this._loading) {
        this._loading = true;
        worker.postMessage({ type: "load" });
      }
    });
  }

  _request(payload, { onBatch = null } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error(`${this._name} is not initialised yet.`));
    }
    const id = ++this._id;
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload: { ...payload, id }, resolve, reject, onBatch });
      this._pump();
    });
  }

  /** Terminate and reject everything immediately; rejections carry err.isDisposed = true. */
  dispose(reason = `${this._name} released`) {
    this._teardown(disposedError(reason), { sendDispose: true });
  }
}

/** Nomic Embed Text v1.5 worker client (raw mean vectors + optional Matryoshka dim). */
export class NomicEngine extends SerialWorkerClient {
  constructor(opts = {}) {
    super({ url: NOMIC_WORKER_URL, name: "Nomic Embed Text v1.5", ...opts });
    this.info = {
      device: "wasm",
      dtype: WASM_DTYPE,
      sizeMB: WASM_SIZE_MB,
      pooling: POOLING,
      dim: FULL_DIM,
    };
  }

  /** Embed already-prefixed texts. Resolves { raw[], truncated[], rawNorms[], tokenCounts[], nanCount, ms }. */
  embed(texts, { dim = null, onBatch = null } = {}) {
    const list = (Array.isArray(texts) ? texts : [texts]).map((t) => String(t ?? ""));
    return this._request({ type: "embed", texts: list, dim }, { onBatch });
  }
}

/** Stage 2 cross-encoder client (Xenova/ms-marco-MiniLM-L-6-v2). */
export class RerankerClient extends SerialWorkerClient {
  constructor(opts = {}) {
    super({ url: RERANKER_WORKER_URL, name: "ms-marco-MiniLM-L-6-v2 reranker", ...opts });
    this.info = { device: "wasm", dtype: RERANKER_DTYPE, sizeMB: RERANKER_SIZE_MB };
  }

  /** Resolves { logits[], probs[], nanCount, ms } in passage order. */
  rerank(query, passages) {
    return this._request({
      type: "rerank",
      query: String(query ?? ""),
      passages: (passages || []).map(String),
    });
  }
}

// ── DOM helpers ───────────────────────────────────────────────────────────────

/** Tiny createElement helper: el("td", { class, text, title, ...attrs }, ...children). */
export function el(tag, props = null, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(props || {})) {
    if (v == null || v === false) continue;
    if (k === "class") node.className = v;
    else if (k === "text") node.textContent = v;
    else if (k === "style") node.style.cssText = v;
    else node.setAttribute(k, v === true ? "" : String(v));
  }
  for (const c of children.flat()) if (c != null) node.append(c);
  return node;
}

/** Yield to the main thread (scheduler.yield with setTimeout fallback). */
export function yieldToMain() {
  if (globalThis.scheduler?.yield) return globalThis.scheduler.yield();
  return new Promise((r) => setTimeout(r, 0));
}

const pendingDownloads = new Set();
export function triggerBlobDownload(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = el("a", { href: url, download: filename });
  document.body.append(a);
  a.click();
  a.remove();
  const entry = { url, timer: 0 };
  entry.timer = setTimeout(() => {
    pendingDownloads.delete(entry);
    URL.revokeObjectURL(url);
  }, 4000);
  pendingDownloads.add(entry);
}
export function revokePendingDownloads() {
  for (const e of pendingDownloads) {
    clearTimeout(e.timer);
    URL.revokeObjectURL(e.url);
  }
  pendingDownloads.clear();
}

export function readTheme() {
  const s = getComputedStyle(document.documentElement);
  const g = (n, f) => s.getPropertyValue(n).trim() || f;
  return {
    bg: g("--bg-raised", "Canvas"),
    bg2: g("--bg-secondary", "Canvas"),
    border: g("--border", "GrayText"),
    strong: g("--border-strong", "GrayText"),
    color: g("--color", "CanvasText"),
    muted: g("--muted", "GrayText"),
    accent: g("--accent", "LinkText"),
    accentInk: g("--accent-ink", "Canvas"),
    good: g("--good", "CanvasText"),
    bad: g("--bad", "CanvasText"),
    warn: g("--warn", "CanvasText"),
    mono: g("--font-mono", "ui-monospace, monospace"),
  };
}

/** Size a canvas for HiDPI and return { ctx, w, h } in CSS pixels. */
export function setupCanvas(canvas, { aspect = 0.62, min = 240, max = 420 } = {}) {
  const w = Math.max(
    240,
    Math.round(canvas.getBoundingClientRect().width || canvas.clientWidth || 320),
  );
  const h = Math.max(min, Math.min(max, Math.round(w * aspect)));
  const dpr = Math.max(1, Math.min(3, globalThis.devicePixelRatio || 1));
  canvas.width = Math.round(w * dpr);
  canvas.height = Math.round(h * dpr);
  canvas.style.blockSize = `${h}px`;
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}

function groupColors(t) {
  return [t.accent, t.good, t.warn, t.bad, t.strong, t.color];
}

function marker(ctx, x, y, r, shape) {
  ctx.beginPath();
  const s = shape % 4;
  if (s === 0) ctx.arc(x, y, r, 0, Math.PI * 2);
  else if (s === 1) {
    ctx.moveTo(x, y - r - 1);
    ctx.lineTo(x + r + 1, y);
    ctx.lineTo(x, y + r + 1);
    ctx.lineTo(x - r - 1, y);
    ctx.closePath();
  } else if (s === 2) ctx.rect(x - r, y - r, r * 2, r * 2);
  else {
    ctx.moveTo(x, y - r - 1.5);
    ctx.lineTo(x + r + 1.5, y + r);
    ctx.lineTo(x - r - 1.5, y + r);
    ctx.closePath();
  }
}

/**
 * Scatter renderer for PCA constellations. `fixedBounds` keeps the frame stable while morphing.
 * Groups use colour AND shape (never colour alone). Returns pixel positions for hit-testing.
 */
export function renderScatter(
  canvas,
  {
    points = [],
    groups = [],
    labels = [],
    focusIndex = -1,
    queryIndex = -1,
    legend = [],
    caption = "",
    fixedBounds = null,
    aspect = 0.62,
  } = {},
) {
  if (!canvas?.getContext) return [];
  const t = readTheme();
  const { ctx, w, h } = setupCanvas(canvas, { aspect });
  ctx.fillStyle = t.bg;
  ctx.fillRect(0, 0, w, h);
  if (!points.length) {
    ctx.fillStyle = t.muted;
    ctx.font = `12px ${t.mono}`;
    ctx.textAlign = "center";
    ctx.fillText("Run the model to project vectors.", w / 2, h / 2);
    return [];
  }
  const b = fixedBounds || boundsOf(points);
  const pad = w < 420 ? 26 : 36;
  ctx.font = `${w < 360 ? 10 : 11}px ${t.mono}`;
  const legendItems = [];
  let legendRows = 0;
  if (legend.length) {
    let lx = 8;
    const gap = w < 360 ? 18 : 26;
    legend.forEach((name, g) => {
      const tw = ctx.measureText(name).width;
      if (lx > 8 && lx + 14 + tw > w - 8) {
        lx = 8;
        legendRows += 1;
      }
      legendItems.push({ name, g, x: lx, y: 14 + legendRows * 16 });
      lx += 14 + tw + gap;
    });
    legendRows += 1;
  }
  const top = legendRows ? 14 + legendRows * 16 + 4 : 18;
  const sx = (x) => pad + ((x - b.minX) / Math.max(1e-9, b.maxX - b.minX)) * (w - 2 * pad);
  const sy = (y) => h - pad - ((y - b.minY) / Math.max(1e-9, b.maxY - b.minY)) * (h - pad - top);
  ctx.strokeStyle = t.border;
  ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {
    const gx = pad + ((w - 2 * pad) * i) / 4;
    const gy = top + ((h - pad - top) * i) / 4;
    ctx.beginPath();
    ctx.moveTo(gx, top);
    ctx.lineTo(gx, h - pad);
    ctx.moveTo(pad, gy);
    ctx.lineTo(w - pad, gy);
    ctx.stroke();
  }
  const colors = groupColors(t);
  const px = points.map((p) => ({ x: sx(p.x), y: sy(p.y) }));
  points.forEach((_, i) => {
    if (i === queryIndex) return;
    const g = groups[i] ?? 0;
    ctx.fillStyle = colors[g % colors.length];
    ctx.strokeStyle = t.bg;
    ctx.lineWidth = 1.5;
    marker(ctx, px[i].x, px[i].y, i === focusIndex ? 7.5 : 5.5, g);
    ctx.fill();
    ctx.stroke();
  });
  if (queryIndex >= 0 && px[queryIndex]) {
    const q = px[queryIndex];
    ctx.strokeStyle = t.bad;
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    ctx.arc(q.x, q.y, 8, 0, Math.PI * 2);
    ctx.moveTo(q.x - 12, q.y);
    ctx.lineTo(q.x + 12, q.y);
    ctx.moveTo(q.x, q.y - 12);
    ctx.lineTo(q.x, q.y + 12);
    ctx.stroke();
  }
  if (focusIndex >= 0 && px[focusIndex]) {
    const f = px[focusIndex];
    ctx.strokeStyle = t.color;
    ctx.lineWidth = 2;
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.arc(f.x, f.y, 13, 0, Math.PI * 2);
    ctx.stroke();
    ctx.setLineDash([]);
    const text = String(labels[focusIndex] ?? "").slice(0, w < 420 ? 30 : 52);
    if (text) {
      ctx.font = `11px ${t.mono}`;
      const tw = ctx.measureText(text).width + 12;
      let lx = Math.min(w - tw - 6, Math.max(6, f.x - tw / 2));
      let ly = f.y - 34 < top ? f.y + 18 : f.y - 34;
      ctx.fillStyle = t.bg2;
      ctx.strokeStyle = t.strong;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.rect(lx, ly, tw, 18);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = t.color;
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      ctx.fillText(text, lx + 6, ly + 9.5);
    }
  }
  // Legend (colour + shape, wrapped cleanly on narrow viewports).
  ctx.font = `${w < 360 ? 10 : 11}px ${t.mono}`;
  ctx.textBaseline = "middle";
  ctx.textAlign = "left";
  for (const item of legendItems) {
    ctx.fillStyle = colors[item.g % colors.length];
    marker(ctx, item.x + 6, item.y, 4.5, item.g);
    ctx.fill();
    ctx.fillStyle = t.color;
    ctx.fillText(item.name, item.x + 14, item.y + 0.5);
  }
  if (caption) {
    ctx.fillStyle = t.muted;
    ctx.textAlign = "right";
    ctx.fillText(caption, w - 8, h - 10, w - 16);
  }
  return px;
}

export function boundsOf(points) {
  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;
  for (const p of points) {
    minX = Math.min(minX, p.x);
    maxX = Math.max(maxX, p.x);
    minY = Math.min(minY, p.y);
    maxY = Math.max(maxY, p.y);
  }
  const px = (maxX - minX) * 0.06 || 1;
  const py = (maxY - minY) * 0.06 || 1;
  return { minX: minX - px, maxX: maxX + px, minY: minY - py, maxY: maxY + py };
}

/**
 * Retention curve: x = Matryoshka dim (log2 spaced), y = 0..1 for each series; dashed bars show
 * memory as a fraction of 768-d. series = [{ label, values:[…per dim], tone }].
 */
export function drawRetentionChart(canvas, { dims = [], series = [], memory = [] } = {}) {
  if (!canvas?.getContext) return;
  const t = readTheme();
  const { ctx, w, h } = setupCanvas(canvas, { aspect: 0.55, min: 240, max: 360 });
  ctx.fillStyle = t.bg;
  ctx.fillRect(0, 0, w, h);
  const left = 40;
  const right = 12;
  const top = 18 + Math.ceil(series.length / (w < 420 ? 2 : 4)) * 16;
  const bottom = 34;
  const x = (i) => left + (dims.length > 1 ? (i / (dims.length - 1)) * (w - left - right) : 0);
  const y = (v) => h - bottom - Math.max(0, Math.min(1, v)) * (h - top - bottom);
  ctx.font = `10.5px ${t.mono}`;
  ctx.strokeStyle = t.border;
  ctx.fillStyle = t.muted;
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (let i = 0; i <= 4; i++) {
    const v = i / 4;
    ctx.beginPath();
    ctx.moveTo(left, y(v));
    ctx.lineTo(w - right, y(v));
    ctx.stroke();
    ctx.fillText(v.toFixed(2), left - 5, y(v));
  }
  ctx.textAlign = "center";
  dims.forEach((d, i) => {
    ctx.fillStyle = t.muted;
    ctx.fillText(`${d}d`, x(i), h - bottom + 14);
    if (memory[i] != null) {
      const bw = Math.min(26, (w - left - right) / dims.length / 2);
      ctx.fillStyle = t.bg2;
      ctx.strokeStyle = t.strong;
      ctx.setLineDash([3, 2]);
      ctx.fillRect(x(i) - bw / 2, y(memory[i]), bw, h - bottom - y(memory[i]));
      ctx.strokeRect(x(i) - bw / 2, y(memory[i]), bw, h - bottom - y(memory[i]));
      ctx.setLineDash([]);
    }
  });
  ctx.fillStyle = t.muted;
  const xLabel = w < 380
    ? "Matryoshka dims (bars = mem)"
    : "Matryoshka dims (dashed bars = memory vs 768-d)";
  ctx.fillText(xLabel, w / 2, h - 8, w - 12);
  const tones = { accent: t.accent, good: t.good, warn: t.warn, bad: t.bad, color: t.color };
  series.forEach((s, si) => {
    const c = tones[s.tone] || t.accent;
    ctx.strokeStyle = c;
    ctx.fillStyle = c;
    ctx.lineWidth = 2.2;
    ctx.setLineDash(si % 2 ? [6, 3] : []);
    ctx.beginPath();
    s.values.forEach((v, i) => (i ? ctx.lineTo(x(i), y(v)) : ctx.moveTo(x(i), y(v))));
    ctx.stroke();
    ctx.setLineDash([]);
    s.values.forEach((v, i) => {
      marker(ctx, x(i), y(v), 3.6, si);
      ctx.fill();
    });
  });
  // Legend rows.
  ctx.textAlign = "left";
  const perRow = w < 420 ? 2 : 4;
  const colW = (w - 16) / perRow;
  series.forEach((s, si) => {
    const lx = 8 + (si % perRow) * colW;
    const ly = 12 + Math.floor(si / perRow) * 16;
    ctx.fillStyle = tones[s.tone] || t.accent;
    marker(ctx, lx + 5, ly, 4, si);
    ctx.fill();
    ctx.fillStyle = t.color;
    ctx.fillText(s.label.slice(0, w < 420 ? 20 : 30), lx + 13, ly + 0.5);
  });
}

/**
 * Bump chart of rank positions across tiers. items = [{ label, ranks:[r0,r1,r2|null], highlight }].
 * Lines end where an item leaves the funnel (null rank).
 */
export function drawBumpChart(canvas, { tiers = [], items = [], maxRank = 8 } = {}) {
  if (!canvas?.getContext) return;
  const t = readTheme();
  const { ctx, w, h } = setupCanvas(canvas, { aspect: 0.62, min: 280, max: 420 });
  ctx.fillStyle = t.bg;
  ctx.fillRect(0, 0, w, h);
  if (!items.length) {
    ctx.fillStyle = t.muted;
    ctx.font = `12px ${t.mono}`;
    ctx.textAlign = "center";
    ctx.fillText("Run the funnel to see rank shifts.", w / 2, h / 2);
    return;
  }
  const left = 34;
  const right = w < 420 ? 18 : 24;
  const top = 34;
  const bottom = 16;
  const x = (i) => left + (tiers.length > 1 ? (i / (tiers.length - 1)) * (w - left - right) : 0);
  const y = (r) => top + ((r - 1) / Math.max(1, maxRank - 1)) * (h - top - bottom);
  ctx.font = `10.5px ${t.mono}`;
  ctx.textBaseline = "middle";
  tiers.forEach((label, i) => {
    ctx.fillStyle = t.color;
    ctx.textAlign = i === 0 ? "left" : i === tiers.length - 1 ? "right" : "center";
    ctx.fillText(label, i === 0 ? 4 : i === tiers.length - 1 ? w - 4 : x(i), 14);
    ctx.strokeStyle = t.border;
    ctx.beginPath();
    ctx.moveTo(x(i), top - 8);
    ctx.lineTo(x(i), h - bottom + 6);
    ctx.stroke();
  });
  ctx.fillStyle = t.muted;
  ctx.textAlign = "right";
  for (let r = 1; r <= maxRank; r++) ctx.fillText(`#${r}`, left - 8, y(r));
  const colors = groupColors(t);
  items.forEach((it, idx) => {
    const c = it.highlight ? t.bad : colors[idx % colors.length];
    ctx.strokeStyle = c;
    ctx.fillStyle = c;
    ctx.lineWidth = it.highlight ? 3 : 1.8;
    ctx.beginPath();
    let started = false;
    it.ranks.forEach((r, i) => {
      if (r == null || r > maxRank) {
        started = false;
        return;
      }
      if (!started) ctx.moveTo(x(i), y(r));
      else ctx.lineTo(x(i), y(r));
      started = true;
    });
    ctx.stroke();
    it.ranks.forEach((r, i) => {
      if (r == null || r > maxRank) return;
      marker(ctx, x(i), y(r), it.highlight ? 5 : 4, idx);
      ctx.fill();
    });
  });
}
