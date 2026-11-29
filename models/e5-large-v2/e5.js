// Lifecycle-safe Web Worker clients, HiDPI Canvas 2D visualizers, drag-drop/paste wiring,
// input error clearing, and tracked blob export helpers for intfloat/e5-large-v2.
//
// Invariants:
// - Strict outbound FIFO serialization (<= 1 in-flight op per worker).
// - Worker-identity guards so late messages from a terminated worker never corrupt state.
// - Fatal "error" / "messageerror" and load-phase error teardown so Retry spawns a fresh worker.
// - dispose() rejects waiters/pending/queued with err.isDisposed = true (no .status.err flash).
// - DOM built with createElement + textContent only (no innerHTML); colors read from tokens.

import {
  E5_SEQ_LIMIT,
  EMBEDDING_DIM,
  MAX_POSITION_EMBEDDINGS,
  POOLING,
  STAGE2_DTYPE,
  STAGE2_SIZE_MB,
  WASM_DTYPE,
  WASM_SIZE_MB,
} from "./e5-core.mjs";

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

export class E5LargeClient extends WorkerStageBase {
  constructor({ workerFactory = null } = {}) {
    super({
      workerUrl: EMBED_WORKER_URL,
      label: "e5-large-v2",
      defaultMeta: { dtype: WASM_DTYPE, sizeMB: WASM_SIZE_MB },
      workerFactory,
    });
    this.dim = EMBEDDING_DIM;
    this.maxTokens = MAX_POSITION_EMBEDDINGS;
    this.seqLimit = E5_SEQ_LIMIT;
  }

  embed(
    texts,
    {
      pooling = POOLING,
      normalize = true,
      maxTokens = MAX_POSITION_EMBEDDINGS,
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
    this.maxContextTokens = MAX_POSITION_EMBEDDINGS;
  }

  rerank(query, passages, { maxLength = MAX_POSITION_EMBEDDINGS, includeTokens = false } = {}) {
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
  return raw.slice(0, lo) + ell;
}

/**
 * Draw N×N pairwise cosine similarity heatmap calibrated for E5's 0.70–1.00 InfoNCE band
 * (while cleanly handling lower values down to 0).
 */
export function renderHeatmapCanvas(canvas, matrix, labels = []) {
  const n = matrix?.length || 0;
  if (!canvas || n === 0) return;
  const tokens = readTokens();
  const { ctx, w, h } = setupHiDpiCanvas(canvas, Math.max(240, Math.min(340, n * 38 + 66)));

  ctx.fillStyle = tokens.bgRaised;
  ctx.fillRect(0, 0, w, h);

  const labelW = Math.min(96, Math.max(46, Math.round(w * 0.19)));
  const padRight = 14;
  const padTop = 30;
  const padBottom = 16;
  const gridW = Math.max(120, w - labelW - padRight);
  const gridH = Math.max(120, h - padTop - padBottom);
  const cell = Math.min(gridW / n, gridH / n);
  const ox = labelW + (gridW - cell * n) / 2;
  const oy = padTop;

  // Dynamic contrast floor so E5's 0.72-0.96 similarities reveal clear visual structure.
  let minOffDiag = 1;
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      if (i !== j) minOffDiag = Math.min(minOffDiag, Number(matrix[i][j] ?? 0));
    }
  }
  const floor = Math.max(0.5, Math.min(0.75, Math.floor(minOffDiag * 20) / 20));
  const span = Math.max(0.15, 1 - floor);

  ctx.font = `600 11px ${tokens.fontMono}`;
  ctx.textBaseline = "middle";

  for (let i = 0; i < n; i++) {
    const colLabel = labels[i] || `S${i + 1}`;
    ctx.fillStyle = tokens.muted;
    ctx.textAlign = "center";
    ctx.fillText(colLabel, ox + i * cell + cell / 2, oy - 12);

    ctx.textAlign = "right";
    ctx.fillText(colLabel, ox - 8, oy + i * cell + cell / 2);

    for (let j = 0; j < n; j++) {
      const val = Number(matrix[i][j] ?? 0);
      const t = Math.max(0, Math.min(1, (val - floor) / span));
      const x = ox + j * cell;
      const y = oy + i * cell;

      ctx.fillStyle = tokens.bgSecondary;
      ctx.fillRect(x + 1, y + 1, cell - 2, cell - 2);

      if (i === j) {
        ctx.fillStyle = tokens.accent;
        ctx.globalAlpha = 0.85;
      } else if (val >= 0.82) {
        ctx.fillStyle = tokens.good;
        ctx.globalAlpha = 0.18 + t * 0.62;
      } else {
        ctx.fillStyle = tokens.accent;
        ctx.globalAlpha = 0.06 + t * 0.44;
      }
      ctx.fillRect(x + 1, y + 1, cell - 2, cell - 2);
      ctx.globalAlpha = 1;

      ctx.strokeStyle = tokens.border;
      ctx.lineWidth = 1;
      ctx.strokeRect(x + 1, y + 1, cell - 2, cell - 2);

      if (cell >= 32) {
        ctx.fillStyle = i === j ? tokens.accentInk : tokens.color;
        ctx.textAlign = "center";
        ctx.font = `600 ${cell >= 44 ? 11 : 9.5}px ${tokens.fontMono}`;
        ctx.fillText(val.toFixed(2), x + cell / 2, y + cell / 2);
      }
    }
  }
  ctx.textAlign = "start";
}

/** Draw deterministic 2-D PCA scatter plot of query (★) and corpus passages. */
export function renderPcaCanvas(canvas, { queryPoint, docPoints, ranked, explained = 0 }) {
  if (!canvas || !docPoints?.length) return;
  const tokens = readTokens();
  const { ctx, w, h } = setupHiDpiCanvas(canvas, 270);

  ctx.fillStyle = tokens.bgRaised;
  ctx.fillRect(0, 0, w, h);

  const allPts = queryPoint ? [queryPoint, ...docPoints] : [...docPoints];
  const xs = allPts.map((p) => p.x);
  const ys = allPts.map((p) => p.y);
  const minX = Math.min(...xs);
  const maxX = Math.max(...xs);
  const minY = Math.min(...ys);
  const maxY = Math.max(...ys);
  const spanX = Math.max(1e-4, maxX - minX);
  const spanY = Math.max(1e-4, maxY - minY);

  const pad = 34;
  const mapX = (x) => pad + ((x - minX) / spanX) * (w - pad * 2);
  const mapY = (y) => h - pad - ((y - minY) / spanY) * (h - pad * 2);

  // Subtle axes
  ctx.strokeStyle = tokens.border;
  ctx.lineWidth = 1;
  ctx.setLineDash([4, 4]);
  const zx = mapX(0);
  const zy = mapY(0);
  if (zx >= pad && zx <= w - pad) {
    ctx.beginPath();
    ctx.moveTo(zx, pad - 10);
    ctx.lineTo(zx, h - pad + 10);
    ctx.stroke();
  }
  if (zy >= pad && zy <= h - pad) {
    ctx.beginPath();
    ctx.moveTo(pad - 10, zy);
    ctx.lineTo(w - pad + 10, zy);
    ctx.stroke();
  }
  ctx.setLineDash([]);

  // Rays from query to top-3 neighbors
  if (queryPoint && ranked?.length) {
    const qx = mapX(queryPoint.x);
    const qy = mapY(queryPoint.y);
    const topIds = new Set(ranked.slice(0, 3).map((r) => r.index));
    docPoints.forEach((pt, idx) => {
      if (!topIds.has(idx)) return;
      ctx.strokeStyle = tokens.good;
      ctx.lineWidth = 1.5;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(qx, qy);
      ctx.lineTo(mapX(pt.x), mapY(pt.y));
      ctx.stroke();
    });
    ctx.setLineDash([]);
  }

  // Document points
  const top3Set = new Set((ranked || []).slice(0, 3).map((r) => r.index));
  docPoints.forEach((pt, idx) => {
    const x = mapX(pt.x);
    const y = mapY(pt.y);
    const isTop = top3Set.has(idx);
    ctx.fillStyle = isTop ? tokens.good : tokens.accent;
    ctx.beginPath();
    ctx.arc(x, y, isTop ? 6 : 4.8, 0, Math.PI * 2);
    ctx.fill();
    ctx.font = `600 11px ${tokens.fontMono}`;
    ctx.fillStyle = tokens.color;
    ctx.fillText(`P${idx + 1}`, Math.min(w - 28, x + 8), Math.max(16, y + 4));
  });

  // Query star
  if (queryPoint) {
    const qx = mapX(queryPoint.x);
    const qy = mapY(queryPoint.y);
    ctx.fillStyle = tokens.warn;
    ctx.beginPath();
    ctx.arc(qx, qy, 7.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = tokens.color;
    ctx.lineWidth = 1.5;
    ctx.stroke();
    ctx.font = `700 11px ${tokens.fontMono}`;
    ctx.fillStyle = tokens.color;
    ctx.fillText("★ Query", Math.min(w - 58, qx + 10), Math.max(18, qy - 8));
  }

  ctx.font = `600 10.5px ${tokens.fontMono}`;
  ctx.fillStyle = tokens.muted;
  ctx.fillText(`2-D PCA explained variance: ${(explained * 100).toFixed(1)}%`, 12, 16);
}

/** Draw horizontal comparison bars for Basics prefix & pooling ablations. */
export function renderAblationCanvas(canvas, rows) {
  if (!canvas || !rows?.length) return;
  const tokens = readTokens();
  const { ctx, w, h } = setupHiDpiCanvas(canvas, 220);

  ctx.fillStyle = tokens.bgRaised;
  ctx.fillRect(0, 0, w, h);

  const padLeft = Math.min(185, Math.max(115, Math.round(w * 0.34)));
  const padRight = 56;
  const padTop = 28;
  const padBottom = 18;
  const plotW = Math.max(80, w - padLeft - padRight);
  const rowH = (h - padTop - padBottom) / rows.length;
  const maxAbs = Math.max(0.02, ...rows.map((r) => Math.abs(r.margin)));

  ctx.font = `600 11px ${tokens.fontMono}`;
  ctx.fillStyle = tokens.muted;
  ctx.fillText("Discrimination Margin: cos(Q, Positive) − cos(Q, Distractor)", 12, 16);

  rows.forEach((r, idx) => {
    const cy = padTop + idx * rowH + rowH / 2;
    ctx.font = `600 11px ${tokens.fontMono}`;
    ctx.fillStyle = tokens.color;
    ctx.textBaseline = "middle";
    ctx.fillText(truncateText(ctx, r.label, padLeft - 14), 12, cy);

    const barH = Math.min(20, rowH * 0.54);
    const barW = Math.max(4, (Math.abs(r.margin) / maxAbs) * plotW);
    ctx.fillStyle = r.margin >= 0 ? (idx === 0 ? tokens.good : tokens.accent) : tokens.bad;
    ctx.fillRect(padLeft, cy - barH / 2, barW, barH);

    ctx.fillStyle = tokens.color;
    const valStr = `${r.margin >= 0 ? "+" : ""}${r.margin.toFixed(4)}`;
    ctx.fillText(valStr, padLeft + barW + 6, cy);
  });
}

/** Draw Stage 1 (E5-large-v2) -> Stage 2 (MS MARCO MiniLM-L-12-v2) rank-shift bump chart. */
export function renderBumpChartCanvas(canvas, rows) {
  if (!canvas || !rows?.length) return;
  const tokens = readTokens();
  const n = rows.length;
  const { ctx, w, h } = setupHiDpiCanvas(canvas, Math.max(220, 62 + n * 34));

  ctx.fillStyle = tokens.bgRaised;
  ctx.fillRect(0, 0, w, h);

  const narrow = w < 440;
  const padX = narrow ? 16 : 36;
  const labelReserve = narrow ? 92 : 138;
  const col1X = Math.max(padX + labelReserve, Math.round(w * 0.28));
  const col2X = Math.min(w - padX - labelReserve, Math.round(w * 0.72));
  const maxHeaderW = Math.max(80, Math.round(w * 0.44));

  ctx.font = `700 10.5px ${tokens.fontMono}`;
  ctx.fillStyle = tokens.muted;
  ctx.fillText(
    truncateText(ctx, narrow ? "S1: E5-LARGE-V2" : "STAGE 1: E5-LARGE-V2 (1024-d BI)", maxHeaderW),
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
  { seqLimit = 512, bertLimit = 512, maxShow = 140 } = {},
) {
  const frag = document.createDocumentFragment();
  const list = tokens.slice(0, maxShow);
  list.forEach((tk, idx) => {
    const span = document.createElement("span");
    const txt = String(tk?.t ?? tk ?? "");
    const cls = ["e5-tok"];
    if (txt === "[CLS]" || txt === "[SEP]") cls.push("is-special");
    else if (idx >= bertLimit) cls.push("is-dropped");
    else if (idx >= seqLimit) cls.push("is-tail");
    else if (idx === 1 || idx === 2) cls.push("is-prefix");
    span.className = cls.join(" ");
    span.textContent = txt;
    frag.append(span);
  });
  if (tokens.length > maxShow) {
    const more = document.createElement("span");
    more.className = "e5-tok";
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
