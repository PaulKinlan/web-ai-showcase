// Lifecycle-safe Web Worker clients + XSS-safe DOM / Canvas helpers for Multi-QA MiniLM-L6-cos-v1.
//
// Invariants:
// - Strict outbound FIFO: at most one in-flight op per worker; later calls queue behind it.
// - Coalesced load(): concurrent callers share one { type: "load" } message.
// - Worker-identity guards: late messages from a terminated worker are ignored.
// - Crash teardown: "error" / "messageerror" / load-phase errors terminate the worker and reject
//   every waiter, so the loader's Retry spawns a clean fresh worker.
// - dispose() rejects queued / in-flight / load promises immediately with err.isDisposed = true,
//   so pages can suppress those on Release from memory instead of flashing a red error.
// - DOM built with createElement + textContent only; colours read from CSS custom properties.

import { DEFAULT_ABSTENTION_THRESHOLD, EMBEDDING_DIM, MAX_TOKENS, placeLabelBoxes, POOLING, QA_SIZE_MB, segmentBySpan, WASM_DTYPE, WASM_SIZE_MB } from "./qa-embed-core.mjs";

const EMBED_WORKER_URL = new URL("./worker.js", import.meta.url);
// Stage 2 reader reuses the published TinyRoBERTa-SQuAD2 worker (zero weight / code duplication).
const READER_WORKER_URL = new URL("../tinyroberta-squad2/worker.js", import.meta.url);

export function makeDisposedError(reason) {
  const err = new Error(reason);
  err.isDisposed = true;
  return err;
}

/** Yield to the event loop between chunks of main-thread work (break-up-long-tasks). */
export async function yieldToMain() {
  if (typeof globalThis.scheduler?.yield === "function") await globalThis.scheduler.yield();
  else await new Promise((r) => setTimeout(r, 0));
}

class FifoWorkerClient {
  constructor({ workerFactory = null, url, name }) {
    this._workerFactory = workerFactory;
    this._url = url;
    this._name = name;
    this.worker = null;
    this.ready = false;
    this.info = null;
    this.onProgress = null;
    this._loading = false;
    this._loadWaiters = [];
    this._pending = new Map();
    this._queue = [];
    this._inFlight = null;
    this._id = 0;
  }

  _ensureWorker() {
    if (this.worker) return this.worker;
    const worker = this._workerFactory ? this._workerFactory(this._url) : new Worker(this._url, { type: "module" });
    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardown(err);
    };
    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      e?.preventDefault?.();
      onFatal(new Error(e?.message || `${this._name} worker crashed or failed to start`));
    });
    worker.addEventListener("messageerror", () => onFatal(new Error(`${this._name} worker sent an unreadable message`)));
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
    const waiters = this._loadWaiters;
    this._loadWaiters = [];
    const pending = [...this._pending.values()];
    this._pending.clear();
    this._inFlight = null;
    const queued = this._queue;
    this._queue = [];
    for (const x of [...waiters, ...pending, ...queued]) x.reject(err);
  }

  _pump() {
    while (this._inFlight == null && this._queue.length && this.worker && this.ready) {
      const job = this._queue.shift();
      this._inFlight = job.id;
      this._pending.set(job.id, job);
      try {
        this.worker.postMessage(job.payload);
        return;
      } catch (err) {
        this._pending.delete(job.id);
        this._inFlight = null;
        job.reject(err instanceof Error ? err : new Error(String(err)));
      }
    }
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
    if (!msg || typeof msg !== "object") return;
    if (msg.type === "progress") this.onProgress?.(msg.p);
    else if (msg.type === "ready") {
      this.ready = true;
      this._loading = false;
      this.info = { ...msg };
      delete this.info.type;
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      for (const w of waiters) w.resolve(this);
      this._pump();
    } else if (msg.type === "result") {
      if (msg.id != null) this._settle(msg.id, (job) => job.resolve(msg));
    } else if (msg.type === "error") {
      const err = new Error(msg.message || `${this._name} worker error`);
      if (msg.id != null) this._settle(msg.id, (job) => job.reject(err));
      else if (!this.ready || this._loadWaiters.length) this._teardown(err);
      else if (this._inFlight != null) this._settle(this._inFlight, (job) => job.reject(err));
    }
  }

  /** Coalesced load(): resolves with this client once the worker reports ready. */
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
    if (!this.worker || !this.ready) return Promise.reject(new Error(`${this._name} is not initialised yet.`));
    const id = ++this._id;
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload: { ...payload, id }, resolve, reject });
      this._pump();
    });
  }

  /** Release: tell the worker to dispose its session, terminate it, reject everything (isDisposed). */
  dispose(reason = `${this._name} released from memory`) {
    this._teardown(makeDisposedError(reason), { sendDispose: true });
  }
}

/** Multi-QA MiniLM-L6-cos-v1 embedding client (./worker.js, WASM q8, 22.97 MB). */
export class QaEmbedEngine extends FifoWorkerClient {
  constructor({ workerFactory = null } = {}) {
    super({ workerFactory, url: EMBED_WORKER_URL, name: "Multi-QA MiniLM" });
    this.info = { device: "wasm", dtype: WASM_DTYPE, sizeMB: WASM_SIZE_MB, pooling: POOLING, dim: EMBEDDING_DIM, maxTokens: MAX_TOKENS };
  }

  /** Embed texts (mean pooling + L2 normalise by default), strictly FIFO-serialised. */
  embed(texts, { maxTokens = null, normalize = true, inspectTokens = false } = {}) {
    const list = (Array.isArray(texts) ? texts : [texts]).map((t) => String(t ?? ""));
    return this._enqueue({ type: "embed", texts: list, maxTokens, normalize, inspectTokens });
  }
}

/** Stage 2 extractive reader: TinyRoBERTa-SQuAD2 (../tinyroberta-squad2/worker.js, 82.14 MB q8). */
export class ReaderStageClient extends FifoWorkerClient {
  constructor({ workerFactory = null } = {}) {
    super({ workerFactory, url: READER_WORKER_URL, name: "TinyRoBERTa-SQuAD2" });
    this.info = { device: "wasm", dtype: "q8", sizeMB: QA_SIZE_MB };
  }

  /** Extract the best answer span from one passage, with SQuAD v2 null-probability abstention. */
  answer({ question, context, topk = 3, threshold = DEFAULT_ABSTENTION_THRESHOLD }) {
    return this._enqueue({ type: "answer", question, context, topk, threshold, includeInternals: false });
  }
}

// ── Tracked Blob downloads ────────────────────────────────────────────────

const pendingDownloads = new Set();

export function triggerBlobDownload(content, filename, mime = "text/plain;charset=utf-8") {
  const blob = content instanceof Blob ? content : new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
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
  for (const entry of pendingDownloads) {
    clearTimeout(entry.timer);
    try {
      URL.revokeObjectURL(entry.url);
    } catch { /* ignore */ }
  }
  pendingDownloads.clear();
}

// ── Files ───────────────────────────────────────────────────────────────────

export async function readTextFile(file, { maxBytes = 1_048_576 } = {}) {
  if (!file) throw new Error("No file selected.");
  if (file.size > maxBytes) {
    throw new Error(`“${file.name}” is ${(file.size / 1024).toFixed(0)} KB — please choose a file under ${Math.round(maxBytes / 1024)} KB.`);
  }
  const text = await file.text();
  if (!text.trim()) throw new Error(`“${file.name}” is empty.`);
  return text;
}

/** Wire drag-and-drop onto a dropzone (the visible label also hosts a full-hitbox file input). */
export function wireDropzone(zone, onFile) {
  if (!zone) return;
  const on = (e) => {
    e.preventDefault();
    zone.classList.add("is-dragover");
  };
  const off = (e) => {
    e.preventDefault();
    zone.classList.remove("is-dragover");
  };
  zone.addEventListener("dragenter", on);
  zone.addEventListener("dragover", on);
  zone.addEventListener("dragleave", off);
  zone.addEventListener("drop", (e) => {
    off(e);
    const file = e.dataTransfer?.files?.[0];
    if (file) onFile(file);
  });
}

// ── DOM builders (createElement + textContent only) ─────────────────────────

export function el(tag, props = {}, children = []) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(props || {})) {
    if (v == null || v === false) continue;
    if (k === "class") node.className = v;
    else if (k === "text") node.textContent = v;
    else if (k === "style") node.style.cssText = v;
    else if (k.startsWith("on") && typeof v === "function") node.addEventListener(k.slice(2), v);
    else if (k in node && typeof v !== "string") node[k] = v;
    else node.setAttribute(k, v === true ? "" : String(v));
  }
  for (const c of [].concat(children)) {
    if (c == null || c === false) continue;
    node.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return node;
}

/**
 * Accessible ranked score list: each row shows rank, a meter-like bar (cosine 0..1 or BM25
 * normalised to the max), the score, and the passage text. Rows below `threshold` are dimmed.
 */
export function renderScoreList(container, rows, { scale = "cos", threshold = null, highlight = null, caption = "" } = {}) {
  const max = scale === "cos" ? 1 : Math.max(1e-9, ...rows.map((r) => r.score));
  const ol = el("ol", { class: "qe-rank", "aria-label": caption || "Ranked passages" });
  rows.forEach((r, i) => {
    const pct = Math.max(0, Math.min(1, r.score / max));
    const below = threshold != null && r.score < threshold;
    const li = el("li", { class: `qe-rank-row${below ? " is-below" : ""}${highlight != null && highlight === r.index ? " is-hit" : ""}` });
    const head = el("div", { class: "qe-rank-head" }, [
      el("span", { class: "qe-rank-n", text: `#${i + 1}` }),
      el("span", { class: "qe-bar", "aria-hidden": "true" }, [el("span", { class: "qe-bar-fill", style: `inline-size:${(pct * 100).toFixed(1)}%` })]),
      el("span", { class: "qe-rank-score", text: scale === "bm25" ? r.score.toFixed(2) : r.score.toFixed(4) }),
    ]);
    li.append(head);
    if (r.title) li.append(el("strong", { class: "qe-rank-title", text: r.title }));
    li.append(el("p", { class: "qe-rank-text", text: r.text }));
    if (r.note) li.append(el("p", { class: "qe-rank-note muted", text: r.note }));
    ol.append(li);
  });
  if (!rows.length) container.replaceChildren(el("p", { class: "muted", text: "No passages to rank yet." }));
  else container.replaceChildren(ol);
}

/** First `count` embedding dimensions as a tinted strip (accent = positive, warn = negative). */
export function renderVectorStrip(container, vec, { count = 96 } = {}) {
  if (!vec?.length) {
    container.replaceChildren(el("p", { class: "muted", text: "Run the model to inspect the 384-d vector." }));
    return;
  }
  const slice = Array.from(vec).slice(0, count);
  const maxAbs = Math.max(1e-9, ...slice.map((v) => Math.abs(v)));
  const frag = document.createDocumentFragment();
  slice.forEach((v, i) => {
    const t = Math.min(1, Math.abs(v) / maxAbs);
    frag.append(
      el("span", {
        class: "qe-vec-cell",
        title: `dim[${i}] = ${v.toFixed(5)}`,
        style: `background:color-mix(in srgb, ${v >= 0 ? "var(--accent)" : "var(--warn)"} ${(t * 90 + 8).toFixed(0)}%, var(--bg-raised))`,
      }),
    );
  });
  container.replaceChildren(frag);
}

/** WordPiece token chips; tokens at positions >= budget are rendered as truncated (struck). */
export function renderTokenChips(container, tokens, { budget = MAX_TOKENS, limit = 160 } = {}) {
  if (!tokens?.length) {
    container.replaceChildren(el("p", { class: "muted", text: "No tokens to show." }));
    return;
  }
  const frag = document.createDocumentFragment();
  tokens.slice(0, limit).forEach((tok, i) => {
    const special = tok.t === "[CLS]" || tok.t === "[SEP]";
    const cut = i >= budget;
    frag.append(
      el("span", {
        class: `qe-tok${special ? " is-special" : ""}${tok.t.startsWith("##") ? " is-sub" : ""}${cut ? " is-cut" : ""}`,
        title: `#${i} · id ${tok.id}${cut ? " · beyond budget (dropped)" : ""}`,
        text: tok.t,
      }),
    );
  });
  if (tokens.length > limit) frag.append(el("span", { class: "qe-tok is-more", text: `… +${tokens.length - limit} more` }));
  container.replaceChildren(frag);
}

/** Passage with the answer span wrapped in <mark>. */
export function renderHighlighted(container, text, start, end) {
  const frag = document.createDocumentFragment();
  for (const seg of segmentBySpan(text, start, end)) {
    frag.append(seg.highlighted ? el("mark", { class: "qe-mark", text: seg.text }) : document.createTextNode(seg.text));
  }
  container.replaceChildren(frag);
}

// ── Canvas: 2-D QA constellation with query compass rays ───────────────────

export function readThemePalette() {
  const fallback = { bg: "Canvas", raised: "Canvas", border: "GrayText", strong: "GrayText", color: "CanvasText", muted: "GrayText", accent: "LinkText", accentInk: "Canvas", good: "CanvasText", bad: "CanvasText", warn: "CanvasText", mono: "ui-monospace, monospace" };
  if (typeof document === "undefined" || typeof getComputedStyle !== "function") return fallback;
  const s = getComputedStyle(document.documentElement);
  const g = (n, f) => s.getPropertyValue(n).trim() || f;
  return {
    bg: g("--bg-secondary", fallback.bg),
    raised: g("--bg-raised", fallback.raised),
    border: g("--border", fallback.border),
    strong: g("--border-strong", fallback.strong),
    color: g("--color", fallback.color),
    muted: g("--muted", fallback.muted),
    accent: g("--accent", fallback.accent),
    accentInk: g("--accent-ink", fallback.accentInk),
    good: g("--good", fallback.good),
    bad: g("--bad", fallback.bad),
    warn: g("--warn", fallback.warn),
    mono: g("--font-mono", fallback.mono),
  };
}

function marker(ctx, x, y, r, shape) {
  ctx.beginPath();
  if (shape === 1) {
    ctx.moveTo(x, y - r - 1);
    ctx.lineTo(x + r + 1, y);
    ctx.lineTo(x, y + r + 1);
    ctx.lineTo(x - r - 1, y);
    ctx.closePath();
  } else if (shape === 2) ctx.rect(x - r, y - r, r * 2, r * 2);
  else if (shape === 3) {
    ctx.moveTo(x, y - r - 1.5);
    ctx.lineTo(x + r + 1.5, y + r);
    ctx.lineTo(x - r - 1.5, y + r);
    ctx.closePath();
  } else ctx.arc(x, y, r, 0, Math.PI * 2);
}

/**
 * Draw passages (group colour + shape), the projected query, compass rays from the query to its
 * top-K passages (width ∝ cosine), an optional rewrite trail, and the keyboard-selected passage.
 * Returns the pixel position of each passage for pointer hit-testing.
 */
export function drawConstellation(canvas, { points = [], groups = [], labels = [], query = null, rays = [], trail = [], selected = -1, explained = 0 } = {}) {
  if (!canvas?.getContext) return [];
  const theme = readThemePalette();
  const cssW = Math.max(260, Math.round(canvas.getBoundingClientRect().width || 340));
  const cssH = Math.max(260, Math.min(460, Math.round(cssW * 0.62)));
  const dpr = Math.min(3, globalThis.devicePixelRatio || 1);
  canvas.width = Math.round(cssW * dpr);
  canvas.height = Math.round(cssH * dpr);
  canvas.style.blockSize = `${cssH}px`;
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.fillStyle = theme.raised;
  ctx.fillRect(0, 0, cssW, cssH);

  const all = [...points, ...(query ? [query] : []), ...trail];
  if (!all.length) {
    ctx.fillStyle = theme.muted;
    ctx.font = `12px ${theme.mono}`;
    ctx.textAlign = "center";
    ctx.fillText("Embed passages to draw the constellation.", cssW / 2, cssH / 2);
    return [];
  }
  const xs = all.map((p) => p.x);
  const ys = all.map((p) => p.y);
  const minX = Math.min(...xs);
  const maxX = Math.max(...xs);
  const minY = Math.min(...ys);
  const maxY = Math.max(...ys);
  const pad = cssW < 420 ? 26 : 40;
  const sx = (x) => pad + ((x - minX) / Math.max(1e-6, maxX - minX)) * (cssW - 2 * pad);
  const sy = (y) => cssH - pad - ((y - minY) / Math.max(1e-6, maxY - minY)) * (cssH - 2 * pad);

  ctx.strokeStyle = theme.border;
  ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {
    const gx = pad + ((cssW - 2 * pad) * i) / 4;
    const gy = pad + ((cssH - 2 * pad) * i) / 4;
    ctx.beginPath();
    ctx.moveTo(gx, pad);
    ctx.lineTo(gx, cssH - pad);
    ctx.moveTo(pad, gy);
    ctx.lineTo(cssW - pad, gy);
    ctx.stroke();
  }
  ctx.fillStyle = theme.muted;
  ctx.font = `10.5px ${theme.mono}`;
  ctx.textAlign = "right";
  const caption = `PC1+PC2 ${(Math.max(0, Math.min(1, explained)) * 100).toFixed(0)}% var`;
  ctx.fillText(caption, cssW - 8, cssH - 8);

  const palette = [theme.accent, theme.good, theme.warn, theme.bad];
  const px = points.map((p) => ({ x: sx(p.x), y: sy(p.y) }));

  if (query) {
    const qx = sx(query.x);
    const qy = sy(query.y);
    const maxRay = Math.max(1e-6, ...rays.map((r) => r.score));
    for (const r of rays) {
      const p = px[r.index];
      if (!p) continue;
      ctx.strokeStyle = theme.accent;
      ctx.globalAlpha = 0.35 + 0.65 * Math.max(0, r.score / maxRay);
      ctx.lineWidth = 1 + 4 * Math.max(0, r.score);
      ctx.setLineDash(r.rank === 0 ? [] : [5, 4]);
      ctx.beginPath();
      ctx.moveTo(qx, qy);
      ctx.lineTo(p.x, p.y);
      ctx.stroke();
    }
    ctx.globalAlpha = 1;
    ctx.setLineDash([]);
  }

  if (trail.length) {
    ctx.fillStyle = theme.strong;
    for (const t of trail) {
      ctx.beginPath();
      ctx.arc(sx(t.x), sy(t.y), 3.2, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  points.forEach((_, i) => {
    const g = groups[i] ?? 0;
    const { x, y } = px[i];
    ctx.fillStyle = palette[g % palette.length];
    ctx.strokeStyle = theme.raised;
    ctx.lineWidth = 1.5;
    marker(ctx, x, y, i === selected ? 7.5 : 5.5, g % 4);
    ctx.fill();
    ctx.stroke();
    if (i === selected) {
      ctx.strokeStyle = theme.color;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(x, y, 12, 0, Math.PI * 2);
      ctx.stroke();
    }
  });

  // Label only the selected passage + the ray targets, collision-free and clamped (legible at 360px).
  const labelled = [...new Set([selected, ...rays.slice(0, 3).map((r) => r.index)])].filter((i) => i >= 0 && px[i] && labels[i]);
  ctx.font = `10.5px ${theme.mono}`;
  ctx.textAlign = "left";
  ctx.textBaseline = "middle";
  const maxChars = cssW < 420 ? 16 : 26;
  const texts = labelled.map((i) => (labels[i].length > maxChars ? `${labels[i].slice(0, maxChars - 1)}…` : labels[i]));
  const captionW = ctx.measureText(caption).width + 8;
  const boxes = placeLabelBoxes(
    labelled.map((i, k) => ({ x: px[i].x, y: px[i].y, w: ctx.measureText(texts[k]).width + 8, h: 16 })),
    cssW,
    cssH,
    { reserved: [{ x: cssW - captionW - 4, y: cssH - 20, w: captionW + 4, h: 18 }] },
  );
  boxes.forEach((b, k) => {
    ctx.fillStyle = theme.raised;
    ctx.globalAlpha = 0.92;
    ctx.fillRect(b.x, b.y, b.w, b.h);
    ctx.globalAlpha = 1;
    ctx.fillStyle = theme.color;
    ctx.fillText(texts[k], b.x + 4, b.y + b.h / 2);
  });

  if (query) {
    const qx = sx(query.x);
    const qy = sy(query.y);
    ctx.fillStyle = theme.accent;
    ctx.strokeStyle = theme.accentInk;
    ctx.lineWidth = 2;
    ctx.beginPath();
    for (let k = 0; k < 10; k++) {
      const ang = (Math.PI / 5) * k - Math.PI / 2;
      const rad = k % 2 ? 4.5 : 10;
      const fx = qx + rad * Math.cos(ang);
      const fy = qy + rad * Math.sin(ang);
      if (k) ctx.lineTo(fx, fy);
      else ctx.moveTo(fx, fy);
    }
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
  }
  return px;
}
