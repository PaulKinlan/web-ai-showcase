// Lifecycle-safe Web Worker clients, HiDPI Canvas 2D visualizers, drag-drop/paste wiring,
// input error clearing, and tracked blob export helpers for multi-qa-mpnet-base-dot-v1.
//
// Invariants:
// - Strict outbound FIFO serialization (<= 1 in-flight op per worker).
// - Worker-identity guards so late messages from a terminated worker never corrupt state.
// - Fatal "error" / "messageerror" and load-phase error teardown so Retry spawns a fresh worker.
// - dispose() rejects waiters/pending/queued with err.isDisposed = true (no .status.err flash).
// - DOM built with createElement + textContent only (no HTML string injection); colors read from tokens.

import {
  EMBEDDING_DIM,
  MAX_SEQ_LENGTH,
  NORMALIZE,
  POOLING,
  STAGE2_DTYPE,
  STAGE2_SIZE_MB,
  WASM_DTYPE,
  WASM_SIZE_MB,
} from "./multi-qa-mpnet-core.mjs";

const EMBED_WORKER_URL = new URL("./worker.js", import.meta.url);
const MARCO_WORKER_URL = new URL("../ms-marco-minilm-l12/worker.js", import.meta.url);

export function makeDisposedError(reason = "Model released from memory") {
  const err = new Error(reason);
  err.isDisposed = true;
  return err;
}

/** Yield to the event loop between chunks of main-thread work (break-up-long-tasks). */
export async function yieldToMain() {
  if (typeof globalThis.scheduler?.yield === "function") {
    await globalThis.scheduler.yield();
  } else {
    await new Promise((r) => setTimeout(r, 0));
  }
}

class WorkerStageBase {
  constructor({ workerUrl, label, defaultMeta = {}, workerFactory = null }) {
    this._workerUrl = workerUrl;
    this._label = label;
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = "wasm";
    this.dtype = defaultMeta.dtype || WASM_DTYPE;
    this.sizeMB = defaultMeta.sizeMB ?? WASM_SIZE_MB;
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
    const worker = this._workerFactory
      ? this._workerFactory(this._workerUrl)
      : new Worker(this._workerUrl, { type: "module" });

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
      onFatal(new Error(e?.message || `${this._label} worker crashed or failed to start`));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error(`${this._label} worker sent an unreadable message`));
    });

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
    if (msg.type === "progress") {
      this.onProgress?.(msg.p);
    } else if (msg.type === "ready") {
      this.ready = true;
      this._loading = false;
      this.device = msg.device || "wasm";
      this.dtype = msg.dtype || this.dtype;
      this.sizeMB = msg.sizeMB ?? this.sizeMB;
      this.info = { ...msg };
      delete this.info.type;
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      for (const w of waiters) w.resolve(this);
      this._pump();
    } else if (msg.type === "result") {
      if (msg.id != null) this._settle(msg.id, (job) => job.resolve(msg));
    } else if (msg.type === "error") {
      const err = new Error(msg.message || `${this._label} worker error`);
      if (msg.id != null) {
        this._settle(msg.id, (job) => job.reject(err));
      } else if (!this.ready || this._loadWaiters.length) {
        this._teardown(err);
      } else if (this._inFlight != null) {
        this._settle(this._inFlight, (job) => job.reject(err));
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
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error(`${this._label} is not initialised yet.`));
    }
    const id = ++this._id;
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload: { ...payload, id }, resolve, reject });
      this._pump();
    });
  }

  dispose(reason = `${this._label} released from memory`) {
    this._teardown(makeDisposedError(reason), { sendDispose: true });
  }
}

export class MultiQaMpnetClient extends WorkerStageBase {
  constructor({ workerFactory = null } = {}) {
    super({
      workerUrl: EMBED_WORKER_URL,
      label: "multi-qa-mpnet-base-dot-v1",
      defaultMeta: { dtype: WASM_DTYPE, sizeMB: WASM_SIZE_MB },
      workerFactory,
    });
    this.dim = EMBEDDING_DIM;
    this.maxTokens = MAX_SEQ_LENGTH;
  }

  embed(
    texts,
    {
      pooling = POOLING,
      normalize = NORMALIZE,
      maxTokens = MAX_SEQ_LENGTH,
      inspectTokens = false,
    } = {},
  ) {
    const list = Array.isArray(texts) ? texts.map((t) => String(t ?? "")) : [String(texts ?? "")];
    return this._enqueue({
      type: "embed",
      texts: list,
      pooling,
      normalize,
      maxTokens,
      inspectTokens,
    });
  }
}

export class MarcoStage2Client extends WorkerStageBase {
  constructor({ workerFactory = null } = {}) {
    super({
      workerUrl: MARCO_WORKER_URL,
      label: "MS MARCO MiniLM-L-12-v2",
      defaultMeta: { dtype: STAGE2_DTYPE, sizeMB: STAGE2_SIZE_MB },
      workerFactory,
    });
    this.maxContextTokens = MAX_SEQ_LENGTH;
  }

  rerank(query, passages, { maxLength = MAX_SEQ_LENGTH, includeTokens = false } = {}) {
    return this._enqueue({
      type: "run",
      query: String(query ?? ""),
      passages: Array.isArray(passages) ? passages.map((p) => String(p ?? "")) : [],
      maxLength,
      includeTokens: Boolean(includeTokens),
    });
  }
}

// ── Design-Token Reader & HiDPI Canvas Helpers ────────────────────────────────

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
    borderStrong: get("--border-strong", "GrayText"),
    accent: get("--accent", "Highlight"),
    accentInk: get("--accent-ink", "HighlightText"),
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
  const cssW = Math.max(240, Math.round(rect.width || canvas.clientWidth || 620));
  const cssH = Math.max(160, Math.round(cssHeight));
  canvas.width = Math.round(cssW * dpr);
  canvas.height = Math.round(cssH * dpr);
  canvas.style.blockSize = `${cssH}px`;
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w: cssW, h: cssH };
}

function truncateText(ctx, text, maxWidth) {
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

/** Draw 2-D PCA projection of 768-d embeddings + optional live query star & Top-3 rays. */
export function renderPcaCanvas(
  canvas,
  { points = [], queryPoint = null, labels = [], groups = [], topIndices = [], explained = 0 } = {},
) {
  if (!canvas) return;
  const tokens = readTokens();
  const { ctx, w, h } = setupHiDpiCanvas(canvas, 290);

  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = tokens.bgRaised;
  ctx.fillRect(0, 0, w, h);

  ctx.fillStyle = tokens.muted;
  ctx.font = `600 11px ${tokens.fontMono}`;
  const header = points.length
    ? `2-D PCA Projection (${Math.round(explained * 100)}% variance retained)`
    : "2-D PCA Projection (run inference to plot 768-d embeddings)";
  ctx.fillText(truncateText(ctx, header, w - 24), 12, 18);

  if (!points.length) {
    ctx.strokeStyle = tokens.border;
    ctx.strokeRect(12, 28, w - 24, h - 40);
    return;
  }

  const allPts = queryPoint ? [...points, queryPoint] : points;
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
  const spanX = Math.max(0.05, maxX - minX);
  const spanY = Math.max(0.05, maxY - minY);
  const padL = 28;
  const padR = 28;
  const padT = 36;
  const padB = 24;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;
  const toX = (x) => padL + ((x - minX) / spanX) * plotW;
  const toY = (y) => padT + plotH - ((y - minY) / spanY) * plotH;

  ctx.strokeStyle = tokens.border;
  ctx.lineWidth = 1;
  ctx.strokeRect(padL, padT, plotW, plotH);

  const palette = [tokens.accent, tokens.good, tokens.warn, tokens.bad];
  const groupList = [];
  if (queryPoint) {
    const qx = toX(queryPoint.x);
    const qy = toY(queryPoint.y);
    ctx.setLineDash([4, 3]);
    topIndices.slice(0, 3).forEach((idx, rank) => {
      const pt = points[idx];
      if (!pt) return;
      ctx.strokeStyle = rank === 0 ? tokens.good : tokens.accent;
      ctx.lineWidth = rank === 0 ? 2 : 1.3;
      ctx.beginPath();
      ctx.moveTo(qx, qy);
      ctx.lineTo(toX(pt.x), toY(pt.y));
      ctx.stroke();
    });
    ctx.setLineDash([]);
  }

  points.forEach((pt, idx) => {
    const px = toX(pt.x);
    const py = toY(pt.y);
    const grp = groups[idx] || "Answer";
    let gIdx = groupList.indexOf(grp);
    if (gIdx === -1) {
      gIdx = groupList.length;
      groupList.push(grp);
    }
    const color = palette[gIdx % palette.length];
    const isTop = topIndices[0] === idx;

    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(px, py, isTop ? 7 : 5.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = tokens.bgRaised;
    ctx.lineWidth = 1.5;
    ctx.stroke();

    ctx.font = `${isTop ? "700" : "500"} 10px ${tokens.fontMono}`;
    ctx.fillStyle = tokens.color;
    const alignRight = px > w - 110;
    const lbl = truncateText(ctx, labels[idx] || `A${idx + 1}`, w < 420 ? 74 : 118);
    ctx.textAlign = alignRight ? "right" : "left";
    ctx.fillText(lbl, alignRight ? px - 9 : px + 9, py + 3);
  });

  if (queryPoint) {
    const qx = toX(queryPoint.x);
    const qy = toY(queryPoint.y);
    ctx.fillStyle = tokens.accent;
    ctx.beginPath();
    ctx.arc(qx, qy, 7.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = tokens.accentInk;
    ctx.lineWidth = 2;
    ctx.stroke();
    ctx.font = `700 10px ${tokens.fontMono}`;
    ctx.fillStyle = tokens.accent;
    ctx.textAlign = qx > w - 90 ? "right" : "left";
    ctx.fillText("★ Query", qx > w - 90 ? qx - 10 : qx + 10, qy - 6);
  }
  ctx.textAlign = "start";
}

/** Draw pairwise N×N dot-product (or cosine) matrix heatmap. */
export function renderHeatmapCanvas(
  canvas,
  { labels = [], matrix = [], mode = "dot" } = {},
) {
  if (!canvas || !matrix.length) return;
  const tokens = readTokens();
  const n = Math.min(8, matrix.length);
  const { ctx, w, h } = setupHiDpiCanvas(canvas, Math.max(220, 68 + n * 28));

  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = tokens.bgRaised;
  ctx.fillRect(0, 0, w, h);

  ctx.fillStyle = tokens.muted;
  ctx.font = `600 11px ${tokens.fontMono}`;
  const title = mode === "cosine"
    ? "Pairwise Cosine Similarity Matrix"
    : "Pairwise Un-normalized Dot-Product Matrix (q · d)";
  ctx.fillText(truncateText(ctx, title, w - 24), 12, 18);

  let minV = Infinity;
  let maxV = -Infinity;
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      const v = Number(matrix[i]?.[j] ?? 0);
      if (v < minV) minV = v;
      if (v > maxV) maxV = v;
    }
  }
  const span = Math.max(1e-6, maxV - minV);

  const labelW = w < 420 ? 54 : 84;
  const padR = 12;
  const topY = 44;
  const cellW = Math.max(26, (w - labelW - padR - 12) / n);
  const cellH = Math.max(22, (h - topY - 14) / n);

  ctx.font = `600 10px ${tokens.fontMono}`;
  for (let i = 0; i < n; i++) {
    const shortLbl = truncateText(ctx, labels[i] || `A${i + 1}`, labelW - 6);
    ctx.fillStyle = tokens.color;
    ctx.textAlign = "right";
    ctx.fillText(shortLbl, labelW - 4, topY + i * cellH + cellH * 0.62);

    ctx.textAlign = "center";
    ctx.fillStyle = tokens.muted;
    ctx.fillText(
      truncateText(ctx, labels[i] || `A${i + 1}`, cellW - 2),
      labelW + 4 + i * cellW + cellW / 2,
      topY - 8,
    );

    for (let j = 0; j < n; j++) {
      const val = Number(matrix[i]?.[j] ?? 0);
      const x = labelW + 4 + j * cellW;
      const y = topY + i * cellH;
      const normIntensity = mode === "cosine"
        ? Math.max(0, Math.min(1, val))
        : Math.max(0, Math.min(1, (val - minV) / span));

      ctx.fillStyle = tokens.bgSecondary;
      ctx.fillRect(x + 1, y + 1, cellW - 2, cellH - 2);

      if (normIntensity > 0.04) {
        ctx.save();
        ctx.globalAlpha = 0.14 + normIntensity * 0.72;
        ctx.fillStyle = i === j
          ? tokens.borderStrong
          : normIntensity >= 0.65
          ? tokens.good
          : tokens.accent;
        ctx.fillRect(x + 1, y + 1, cellW - 2, cellH - 2);
        ctx.restore();
      }
      ctx.fillStyle = tokens.color;
      ctx.font = `600 ${cellW < 38 ? 9 : 10}px ${tokens.fontMono}`;
      const labelTxt = mode === "cosine" ? val.toFixed(2) : val.toFixed(1);
      ctx.fillText(labelTxt, x + cellW / 2, y + cellH * 0.62);
    }
  }
  ctx.textAlign = "start";
}

/** Draw pooling & normalization margin comparison bars on Basics. */
export function renderAblationCanvas(canvas, rows = []) {
  if (!canvas || !rows.length) return;
  const tokens = readTokens();
  const { ctx, w, h } = setupHiDpiCanvas(canvas, 56 + rows.length * 42);

  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = tokens.bgRaised;
  ctx.fillRect(0, 0, w, h);

  ctx.fillStyle = tokens.muted;
  ctx.font = `600 11px ${tokens.fontMono}`;
  ctx.fillText(
    truncateText(
      ctx,
      "Live Separation Margin: score(Q, Positive) − score(Q, Distractor)",
      w - 24,
    ),
    12,
    18,
  );

  const labelW = w < 440 ? 118 : 172;
  const rightW = 74;
  const plotX = labelW + 10;
  const plotW = Math.max(60, w - plotX - rightW);
  const maxAbs = Math.max(0.4, ...rows.map((r) => Math.abs(r.activeMargin)));

  rows.forEach((r, idx) => {
    const cy = 44 + idx * 42;
    ctx.font = `600 10px ${tokens.fontMono}`;
    ctx.fillStyle = tokens.color;
    ctx.textAlign = "start";
    ctx.fillText(truncateText(ctx, r.label, labelW), 12, cy + 4);

    const barW = Math.max(3, (Math.max(0, r.activeMargin) / maxAbs) * plotW);
    ctx.fillStyle = r.isCanonical ? tokens.good : r.activeMargin > 0 ? tokens.accent : tokens.bad;
    ctx.fillRect(plotX, cy - 8, barW, 16);

    ctx.textAlign = "right";
    ctx.fillText(
      `${r.activeMargin >= 0 ? "+" : ""}${r.activeMargin.toFixed(3)}`,
      w - 12,
      cy + 4,
    );
  });
  ctx.textAlign = "start";
}

/** Draw Stage 1 (MPNet CLS Dot Bi-Encoder) -> Stage 2 (MS MARCO MiniLM-L12 Cross-Encoder) Bump Chart. */
export function renderBumpChartCanvas(canvas, rows = []) {
  if (!canvas || !rows.length) return;
  const tokens = readTokens();
  const { ctx, w, h } = setupHiDpiCanvas(canvas, Math.max(210, 68 + rows.length * 34));

  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = tokens.bgRaised;
  ctx.fillRect(0, 0, w, h);

  const narrow = w < 460;
  const padX = narrow ? 14 : 24;
  const col1X = Math.round(w * 0.35);
  const col2X = Math.round(w * 0.65);
  const maxHeaderW = Math.max(70, col1X - padX);

  ctx.font = `700 10px ${tokens.fontMono}`;
  ctx.fillStyle = tokens.muted;
  ctx.fillText(
    truncateText(
      ctx,
      narrow ? "S1: QA-MPNET (DOT)" : "STAGE 1: MULTI-QA-MPNET (CLS DOT)",
      maxHeaderW,
    ),
    padX,
    20,
  );
  ctx.textAlign = "right";
  ctx.fillText(
    truncateText(ctx, narrow ? "S2: MARCO-L12" : "STAGE 2: MS-MARCO-L12 (CROSS)", maxHeaderW),
    w - padX,
    20,
  );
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
    ctx.fillText(
      truncateText(ctx, `#${r.stage1Rank} ${r.id}`, col1X - padX - 8),
      col1X - 10,
      y1 + 4,
    );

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
    ctx.fillStyle = r.rankDelta > 0 ? tokens.good : r.rankDelta < 0 ? tokens.warn : tokens.color;
    ctx.fillText(
      truncateText(ctx, `#${r.stage2Rank} ${r.id}${deltaStr}`, w - col2X - padX - 8),
      col2X + 10,
      y2 + 4,
    );
  }
  ctx.textAlign = "start";
}

// ── DOM, Upload, Error Clear & Blob Helpers ───────────────────────────────────

export function renderTokenPills(
  container,
  tokens = [],
  { halfLimit = 256, maxSeqLimit = 512, maxShow = 140 } = {},
) {
  const frag = document.createDocumentFragment();
  const list = tokens.slice(0, maxShow);
  list.forEach((tk, idx) => {
    const span = document.createElement("span");
    const txt = String(tk?.t ?? tk ?? "");
    const cls = ["mq-tok"];
    if (txt === "<s>" || txt === "</s>" || txt === "<pad>" || txt === "<mask>") {
      cls.push("is-special");
    } else if (idx >= maxSeqLimit) {
      cls.push("is-dropped");
    } else if (idx >= halfLimit) {
      cls.push("is-tail");
    }
    span.className = cls.join(" ");
    span.textContent = txt;
    frag.append(span);
  });
  if (tokens.length > maxShow) {
    const more = document.createElement("span");
    more.className = "mq-tok";
    more.textContent = `… +${tokens.length - maxShow} more`;
    frag.append(more);
  }
  container.replaceChildren(frag);
}

export async function readTextFile(file) {
  if (!file) throw new Error("No file selected.");
  if (file.size > 10 * 1024 * 1024) {
    throw new Error(`File "${file.name}" exceeds the 10 MB browser text import limit.`);
  }
  return file.text();
}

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
      if (!e.relatedTarget || !dropZone.contains(e.relatedTarget)) clearHover();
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
      if (e.defaultPrevented || isLocked()) return;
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
      // Ignore revoke failure.
    }
  }
  pendingBlobUrls.clear();
}
