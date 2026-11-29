// Front-end lifecycle-safe Web Worker clients, HiDPI Canvas 2D visualizers
// (raw logit spectrum, sigmoid saturation curve, 128->512 WordPiece token budget chart,
// Stage 1 -> Stage 2 Rank-Shift Bump Chart), drag-drop/paste wiring, and DOM/blob helpers
// for cross-encoder/ms-marco-MiniLM-L-12-v2.
//
// Invariants:
// - Strict outbound FIFO serialization (<= 1 in-flight op per worker).
// - Worker-identity guards so late messages from a terminated worker never corrupt state.
// - Fatal "error" / "messageerror" and load-phase error teardown so Retry spawns a clean worker.
// - Immediate-reject dispose() tagged with err.isDisposed = true so Release never flashes .status.err.
// - Tracked Blob URL cleanup on pagehide.
// - Zero raw hex color literals and zero HTML string injection.

import {
  MAX_CONTEXT_TOKENS,
  sigmoid,
  STAGE1_DTYPE,
  STAGE1_SIZE_MB,
  WASM_DTYPE,
  WASM_SIZE_MB,
} from "./marco-core.mjs";

const MARCO_WORKER_URL = new URL("./worker.js", import.meta.url);
const MXBAI_WORKER_URL = new URL("../mxbai-embed-xsmall-v1/worker.js", import.meta.url);

function makeDisposedError(reason) {
  const err = new Error(reason);
  err.isDisposed = true;
  return err;
}

/**
 * Shared FIFO + worker-identity + epoch-safe disposal base for module Web Worker clients.
 */
class WorkerStageBase {
  constructor({ workerUrl, label, defaultMeta = {}, workerFactory = null }) {
    this._workerUrl = workerUrl;
    this._label = label;
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = "wasm";
    this.dtype = defaultMeta.dtype || "q8";
    this.sizeMB = defaultMeta.sizeMB ?? 0;
    this._loading = false;
    this._loadWaiters = [];
    this._pending = new Map();
    this._queue = [];
    this._inFlight = null;
    this._id = 0;
    this.onProgress = null;
  }

  _readyPayload(msg) {
    return {
      device: msg?.device || this.device,
      dtype: msg?.dtype || this.dtype,
      sizeMB: msg?.sizeMB ?? this.sizeMB,
    };
  }

  _resultPayload(msg) {
    return msg;
  }

  _ensureWorker() {
    if (this.worker) return this.worker;
    const worker = this._workerFactory
      ? this._workerFactory(this._workerUrl)
      : new Worker(this._workerUrl, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || `${this._label} worker crashed or failed to start`));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error(`${this._label} worker sent an unreadable message`));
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
      this.dtype = msg.dtype || this.dtype;
      this.sizeMB = msg.sizeMB ?? this.sizeMB;
      const info = this._readyPayload(msg);
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      for (const w of waiters) w.resolve(info);
      this._pumpQueue();
    } else if (msg.type === "result" || msg.type === "budget_result") {
      if (msg.id == null) return;
      const job = this._pending.get(msg.id);
      if (!job) return;
      this._pending.delete(msg.id);
      if (this._inFlight === msg.id) this._inFlight = null;
      job.resolve(this._resultPayload(msg));
      this._pumpQueue();
    } else if (msg.type === "error") {
      const err = new Error(msg.message || `${this._label} worker error`);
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
      return Promise.resolve(this._readyPayload());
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

  _enqueue(buildPayload) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error(`${this._label} is not initialised yet.`));
    }
    const id = ++this._id;
    const payload = buildPayload(id);
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, resolve, reject });
      this._pumpQueue();
    });
  }

  dispose(reason = `${this._label} released from memory`) {
    this._teardownWorker(makeDisposedError(reason), { sendDispose: true });
  }
}

export class MarcoRerankerClient extends WorkerStageBase {
  constructor({ workerFactory = null } = {}) {
    super({
      workerUrl: MARCO_WORKER_URL,
      label: "MS MARCO MiniLM-L-12-v2",
      defaultMeta: { dtype: WASM_DTYPE, sizeMB: WASM_SIZE_MB },
      workerFactory,
    });
    this.maxContextTokens = MAX_CONTEXT_TOKENS;
  }

  _readyPayload(msg) {
    if (msg?.maxContextTokens) this.maxContextTokens = msg.maxContextTokens;
    return {
      ...super._readyPayload(msg),
      maxContextTokens: this.maxContextTokens,
    };
  }

  _resultPayload(msg) {
    if (msg.type === "budget_result") {
      return {
        query: msg.query || "",
        untruncatedTokens: msg.untruncatedTokens ?? 0,
        rows: msg.rows || [],
        nanCount: msg.nanCount ?? 0,
        ms: msg.ms ?? 0,
        device: msg.device || this.device,
        dtype: msg.dtype || this.dtype,
      };
    }
    return {
      query: msg.query || "",
      results: msg.results || [],
      totalTokens: msg.totalTokens ?? 0,
      nanCount: msg.nanCount ?? 0,
      ms: msg.ms ?? 0,
      perPairMs: msg.perPairMs ?? 0,
      device: msg.device || this.device,
      dtype: msg.dtype || this.dtype,
      maxLength: msg.maxLength ?? this.maxContextTokens,
    };
  }

  rerank(query, passages, { maxLength = MAX_CONTEXT_TOKENS, includeTokens = false } = {}) {
    return this._enqueue((id) => ({
      type: "run",
      id,
      query: String(query ?? ""),
      passages: Array.isArray(passages) ? passages.map((p) => String(p ?? "")) : [],
      maxLength,
      includeTokens: Boolean(includeTokens),
    }));
  }

  auditBudgets(query, passage, budgets = [128, 256, 384, 512]) {
    return this._enqueue((id) => ({
      type: "budget_audit",
      id,
      query: String(query ?? ""),
      passage: String(passage ?? ""),
      budgets,
    }));
  }
}

export class MxbaiEmbedStageClient extends WorkerStageBase {
  constructor({ workerFactory = null } = {}) {
    super({
      workerUrl: MXBAI_WORKER_URL,
      label: "Mixedbread mxbai-embed-xsmall-v1",
      defaultMeta: { dtype: STAGE1_DTYPE, sizeMB: STAGE1_SIZE_MB },
      workerFactory,
    });
    this.dim = 384;
  }

  _readyPayload(msg) {
    if (msg?.dim) this.dim = msg.dim;
    return {
      ...super._readyPayload(msg),
      dim: this.dim,
    };
  }

  _resultPayload(msg) {
    return {
      texts: msg.texts || [],
      embeddings: msg.embeddings || [],
      postNorms: msg.postNorms || [],
      tokenCounts: msg.tokenCounts || [],
      nanCount: msg.nanCount ?? 0,
      dim: msg.dim ?? this.dim,
      ms: msg.ms ?? 0,
      device: msg.device || this.device,
      dtype: msg.dtype || this.dtype,
    };
  }

  embed(texts) {
    const list = Array.isArray(texts) ? texts.map((t) => String(t ?? "")) : [String(texts ?? "")];
    return this._enqueue((id) => ({
      type: "embed",
      id,
      texts: list,
    }));
  }
}

// ── Design-Token Reader & HiDPI Canvas Setup ─────────────────────────────────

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
  const cssH = Math.max(150, Math.round(cssHeight));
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

// ── Canvas 1: Raw Unbound Logit Spectrum (Overview) ──────────────────────────

export function renderLogitSpectrumCanvas(canvas, ranked) {
  if (!canvas || !ranked?.length) return;
  const tokens = readTokens();
  const rows = ranked.slice(0, 8);
  const { ctx, w, h } = setupHiDpiCanvas(canvas, Math.max(190, 56 + rows.length * 30));

  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = tokens.bgRaised;
  ctx.fillRect(0, 0, w, h);

  ctx.fillStyle = tokens.muted;
  ctx.font = `600 11px ${tokens.fontMono}`;
  ctx.fillText(
    truncateTextToFit(ctx, "Raw Cross-Encoder Logit Spectrum (0.0 threshold)", w - 24),
    12,
    18,
  );

  const narrow = w < 440;
  const labelW = narrow ? 78 : 138;
  const rightPad = narrow ? 62 : 96;
  const plotX = labelW + 14;
  const plotW = Math.max(80, w - plotX - rightPad);

  const logits = rows.map((r) => r.logit);
  const minZ = Math.min(-12, ...logits, 0);
  const maxZ = Math.max(4, ...logits, 0);
  const span = Math.max(1, maxZ - minZ);
  const xOf = (z) => plotX + ((z - minZ) / span) * plotW;
  const zeroX = xOf(0);

  ctx.strokeStyle = tokens.border;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(zeroX, 28);
  ctx.lineTo(zeroX, h - 14);
  ctx.stroke();

  ctx.font = `500 9px ${tokens.fontMono}`;
  ctx.fillStyle = tokens.muted;
  ctx.textAlign = "center";
  ctx.fillText("0.0", zeroX, h - 4);
  ctx.textAlign = "start";

  rows.forEach((r, idx) => {
    const cy = 42 + idx * 30;
    const barH = 16;
    const barY = cy - barH / 2;
    const targetX = xOf(r.logit);
    const barX = Math.min(zeroX, targetX);
    const barW = Math.max(3, Math.abs(targetX - zeroX));

    ctx.fillStyle = r.logit >= 0 ? tokens.good : idx === 0 ? tokens.accent : tokens.bad;
    ctx.fillRect(barX, barY, barW, barH);

    ctx.font = `600 10px ${tokens.fontMono}`;
    ctx.fillStyle = tokens.color;
    ctx.textAlign = "start";
    ctx.fillText(truncateTextToFit(ctx, `#${r.rank} ${r.id}`, labelW), 12, cy + 4);

    ctx.textAlign = "right";
    const valStr = narrow
      ? `${r.logit >= 0 ? "+" : ""}${r.logit.toFixed(2)}`
      : `${r.logit >= 0 ? "+" : ""}${r.logit.toFixed(2)} (${(r.prob * 100).toFixed(1)}%)`;
    ctx.fillText(valStr, w - 12, cy + 4);
  });
  ctx.textAlign = "start";
}

// ── Canvas 2: Sigmoid Saturation Curve z in [-12, +6] (Basics) ───────────────

export function renderSigmoidCurveCanvas(canvas, livePoints = []) {
  if (!canvas) return;
  const tokens = readTokens();
  const { ctx, w, h } = setupHiDpiCanvas(canvas, 238);

  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = tokens.bgRaised;
  ctx.fillRect(0, 0, w, h);

  ctx.fillStyle = tokens.muted;
  ctx.font = `600 11px ${tokens.fontMono}`;
  ctx.fillText(
    truncateTextToFit(ctx, "Sigmoid Calibration σ(z) vs Raw Logit z ∈ [-12, +6]", w - 24),
    12,
    18,
  );

  const padL = 42;
  const padR = 18;
  const padT = 30;
  const padB = 34;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;
  const minZ = -12;
  const maxZ = 6;
  const xOf = (z) => padL + ((Math.max(minZ, Math.min(maxZ, z)) - minZ) / (maxZ - minZ)) * plotW;
  const yOf = (p) => padT + plotH - p * plotH;

  // Grid lines
  ctx.strokeStyle = tokens.border;
  ctx.lineWidth = 1;
  for (const p of [0, 0.5, 1]) {
    const y = yOf(p);
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(w - padR, y);
    ctx.stroke();
    ctx.fillStyle = tokens.muted;
    ctx.font = `500 9px ${tokens.fontMono}`;
    ctx.textAlign = "right";
    ctx.fillText(`${Math.round(p * 100)}%`, padL - 6, y + 3);
  }
  ctx.textAlign = "center";
  for (const zTick of [-12, -8, -4, 0, 4, 6]) {
    const x = xOf(zTick);
    ctx.fillStyle = tokens.muted;
    ctx.fillText(String(zTick), x, h - 12);
  }

  // Zero vertical axis
  ctx.setLineDash([4, 3]);
  ctx.strokeStyle = tokens.warn;
  ctx.beginPath();
  ctx.moveTo(xOf(0), padT);
  ctx.lineTo(xOf(0), padT + plotH);
  ctx.stroke();
  ctx.setLineDash([]);

  // Sigmoid curve
  ctx.strokeStyle = tokens.accent;
  ctx.lineWidth = 2.4;
  ctx.beginPath();
  for (let i = 0; i <= 120; i++) {
    const z = minZ + (i / 120) * (maxZ - minZ);
    const p = sigmoid(z);
    const x = xOf(z);
    const y = yOf(p);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.stroke();

  // Live points
  for (const pt of livePoints) {
    const px = xOf(pt.logit);
    const py = yOf(pt.prob ?? sigmoid(pt.logit));
    ctx.fillStyle = pt.tone === "good" ? tokens.good : pt.tone === "bad" ? tokens.bad : tokens.warn;
    ctx.beginPath();
    ctx.arc(px, py, 5.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = tokens.bgRaised;
    ctx.lineWidth = 1.5;
    ctx.stroke();

    ctx.font = `600 9px ${tokens.fontMono}`;
    ctx.fillStyle = tokens.color;
    const lbl = `${pt.label} (${pt.logit >= 0 ? "+" : ""}${pt.logit.toFixed(1)})`;
    const anchorRight = px > w - 110;
    ctx.textAlign = anchorRight ? "right" : "left";
    const dy = py < padT + 22 ? 14 : -9;
    ctx.fillText(lbl, anchorRight ? px - 8 : px + 8, py + dy);
  }
  ctx.textAlign = "start";
}

// ── Canvas 3: Token Budget Audit Chart (128 -> 512, Basics) ───────────────────

export function renderTokenBudgetCanvas(canvas, rows) {
  if (!canvas || !rows?.length) return;
  const tokens = readTokens();
  const { ctx, w, h } = setupHiDpiCanvas(canvas, 224);

  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = tokens.bgRaised;
  ctx.fillRect(0, 0, w, h);

  ctx.fillStyle = tokens.muted;
  ctx.font = `600 11px ${tokens.fontMono}`;
  ctx.fillText(
    truncateTextToFit(ctx, "Live Logit Shift Across 128 → 512 Token Ceiling", w - 24),
    12,
    18,
  );

  const padL = 42;
  const padR = 16;
  const padT = 32;
  const padB = 42;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;

  const minZ = Math.min(-12, ...rows.map((r) => r.logit));
  const maxZ = Math.max(6, ...rows.map((r) => r.logit));
  const span = Math.max(2, maxZ - minZ);
  const yOf = (z) => padT + plotH - ((z - minZ) / span) * plotH;
  const zeroY = yOf(0);

  ctx.strokeStyle = tokens.border;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(padL, zeroY);
  ctx.lineTo(w - padR, zeroY);
  ctx.stroke();

  ctx.fillStyle = tokens.muted;
  ctx.font = `500 9px ${tokens.fontMono}`;
  ctx.textAlign = "right";
  ctx.fillText("0.0", padL - 6, zeroY + 3);

  const slotW = plotW / rows.length;
  rows.forEach((r, idx) => {
    const cx = padL + slotW * (idx + 0.5);
    const barW = Math.min(38, Math.max(18, slotW * 0.44));
    const topY = yOf(Math.max(0, r.logit));
    const botY = r.logit >= 0 ? zeroY : yOf(r.logit);
    const barH = Math.max(3, Math.abs(botY - topY));

    ctx.fillStyle = r.logit >= 0 ? tokens.good : r.truncated ? tokens.warn : tokens.bad;
    ctx.fillRect(cx - barW / 2, r.logit >= 0 ? topY : zeroY, barW, barH);

    ctx.fillStyle = tokens.color;
    ctx.font = `600 10px ${tokens.fontMono}`;
    ctx.textAlign = "center";
    ctx.fillText(
      `${r.logit >= 0 ? "+" : ""}${r.logit.toFixed(2)}`,
      cx,
      r.logit >= 0 ? Math.max(padT + 10, topY - 5) : Math.min(h - padB - 4, botY + 11),
    );
    ctx.fillText(`${r.maxLength} tok`, cx, h - 22);
    ctx.fillStyle = tokens.muted;
    ctx.font = `500 9px ${tokens.fontMono}`;
    ctx.fillText(r.droppedTokens > 0 ? `-${r.droppedTokens} drop` : "full fit", cx, h - 9);
  });
  ctx.textAlign = "start";
}

// ── Canvas 4: Stage 1 -> Stage 2 Rank-Shift Bump Chart (Multi-Model) ─────────

export function renderBumpChartCanvas(canvas, rows) {
  if (!canvas || !rows?.length) return;
  const tokens = readTokens();
  const rowCount = rows.length;
  const { ctx, w, h } = setupHiDpiCanvas(canvas, Math.max(210, 68 + rowCount * 34));

  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = tokens.bgRaised;
  ctx.fillRect(0, 0, w, h);

  const narrow = w < 460;
  const padX = narrow ? 14 : 24;
  const col1X = narrow ? Math.round(w * 0.34) : Math.round(w * 0.35);
  const col2X = narrow ? Math.round(w * 0.66) : Math.round(w * 0.65);
  const maxHeaderW = Math.max(70, col1X - padX);

  const leftHeader = narrow ? "S1: MXBAI" : "STAGE 1: MXBAI-XSMALL";
  const rightHeader = narrow ? "S2: MARCO-L12" : "STAGE 2: MS MARCO L-12";

  ctx.font = `700 10px ${tokens.fontMono}`;
  ctx.fillStyle = tokens.muted;
  ctx.fillText(truncateTextToFit(ctx, leftHeader, maxHeaderW), padX, 20);
  ctx.textAlign = "right";
  ctx.fillText(truncateTextToFit(ctx, rightHeader, maxHeaderW), w - padX, 20);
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
    const leftTxt = truncateTextToFit(ctx, `#${r.stage1Rank} ${r.id}`, col1X - padX - 8);
    ctx.fillText(leftTxt, col1X - 10, y1 + 4);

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
    const rightTxt = truncateTextToFit(
      ctx,
      `#${r.stage2Rank} ${r.id}${deltaStr}`,
      w - col2X - padX - 8,
    );
    ctx.fillStyle = r.rankDelta > 0 ? tokens.good : r.rankDelta < 0 ? tokens.warn : tokens.color;
    ctx.fillText(rightTxt, col2X + 10, y2 + 4);
  }
  ctx.textAlign = "start";
}

// ── DOM, Drag-Drop, Paste, Yield & Tracked Blob Helpers ──────────────────────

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
 * and window paste (respecting e.defaultPrevented and editable controls) for passage routes.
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
