// Front-end lifecycle-safe Web Worker clients, HiDPI Canvas 2D visualizers
// (1024-d [CLS] sparkline + 256-d MRL cutoff + 16-bin histogram, pairwise similarity heatmap,
// 2D PCA semantic constellation with collision-free labels, Matryoshka dimensionality sweep +
// prefix ablation chart, cross-lingual/long-context stress chart, and Stage 1 Arctic-L v2.0 ->
// Stage 2 Arctic-M v2.0 rank-shift bump chart), drag-drop/paste wiring, and DOM helpers.
//
// Invariants:
// - Strict outbound FIFO serialization (<= 1 in-flight op per worker) for both workers.
// - Worker-identity guards so late messages from a terminated worker never corrupt state.
// - Fatal "error" / "messageerror" and load-phase error teardown so Retry spawns a clean worker.
// - Immediate-reject dispose() tagged with err.isDisposed = true so Release never flashes .status.err.
// - Tracked Blob URL cleanup on pagehide.
// - DOM-only node construction and zero raw hex color literals anywhere.

import {
  countNonFinite,
  EMBEDDING_DIM,
  MAX_CONTEXT_TOKENS,
  MRL_DIM,
  POOLING,
  STAGE2_DIM,
  STAGE2_DTYPE,
  STAGE2_SIZE_MB,
  WASM_DTYPE,
  WASM_SIZE_MB,
} from "./arctic-l-core.mjs";

const ARCTIC_L_WORKER_URL = new URL("./worker.js", import.meta.url);
const ARCTIC_M_WORKER_URL = new URL("../arctic-embed-v2/worker.js", import.meta.url);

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

// ── 2. Snowflake/snowflake-arctic-embed-l-v2.0 Worker Client ─────────────────

export class ArcticLV2Engine extends FifoWorkerClient {
  constructor({ workerFactory = null } = {}) {
    super({
      workerFactory,
      url: ARCTIC_L_WORKER_URL,
      name: "Arctic-Embed-L-v2.0",
    });
    this.device = "wasm";
    this.dtype = WASM_DTYPE;
    this.sizeMB = WASM_SIZE_MB;
    this.pooling = POOLING;
    this.dim = EMBEDDING_DIM;
    this.maxContextTokens = MAX_CONTEXT_TOKENS;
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
      this._resolveReady({
        device: this.device,
        dtype: this.dtype,
        sizeMB: this.sizeMB,
        pooling: this.pooling,
        dim: this.dim,
        maxContextTokens: this.maxContextTokens,
      });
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
        truncatedAt512: msg.truncatedAt512 || [],
        truncatedAt8192: msg.truncatedAt8192 || [],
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
        seqLimit: msg.seqLimit ?? this.maxContextTokens,
      });
      this._pumpQueue();
    } else if (msg.type === "error") {
      this._handleError(msg);
    }
  }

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

  embed(texts, { pooling = POOLING, seqLimit = MAX_CONTEXT_TOKENS } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Arctic-Embed-L v2.0 is not initialised yet."));
    }
    const list = Array.isArray(texts) ? texts.map((t) => String(t ?? "")) : [String(texts ?? "")];
    const id = ++this._id;
    return this._enqueue({
      type: "embed",
      id,
      texts: list,
      pooling: pooling === "mean" ? "mean" : "cls",
      seqLimit,
    });
  }
}

// ── 3. Stage 2 Sibling Client (../arctic-embed-v2/worker.js) ─────────────────

export class ArcticMV2Stage2Client extends FifoWorkerClient {
  constructor({ workerFactory = null } = {}) {
    super({
      workerFactory,
      url: ARCTIC_M_WORKER_URL,
      name: "Arctic-Embed-M-v2.0",
    });
    this.device = "wasm";
    this.dtype = STAGE2_DTYPE;
    this.sizeMB = STAGE2_SIZE_MB;
    this.dim = STAGE2_DIM;
  }

  _onMessage(msg) {
    if (!msg) return;
    if (msg.type === "progress") {
      this.onProgress?.(msg.p);
    } else if (msg.type === "ready") {
      this.device = msg.device || "wasm";
      this._resolveReady({
        device: this.device,
        dtype: this.dtype,
        sizeMB: this.sizeMB,
        dim: this.dim,
      });
    } else if (msg.type === "result") {
      if (msg.id == null) return;
      const job = this._pending.get(msg.id);
      if (!job) return;
      this._pending.delete(msg.id);
      if (this._inFlight === msg.id) this._inFlight = null;
      const embeddings = msg.embeddings || [];
      job.resolve({
        texts: msg.texts || [],
        embeddings,
        norms: msg.norms || [],
        tokens: msg.tokens || [],
        dim: msg.dim ?? this.dim,
        ms: msg.ms ?? 0,
        device: msg.device || this.device,
        nanCount: countNonFinite(...embeddings),
      });
      this._pumpQueue();
    } else if (msg.type === "error") {
      this._handleError(msg);
    }
  }

  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) {
      return Promise.resolve({
        device: this.device,
        dtype: this.dtype,
        sizeMB: this.sizeMB,
        dim: this.dim,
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

  /** Protocol matches models/arctic-embed-v2/worker.js: { type: "run", id, texts }. */
  embed(texts) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Stage 2 Arctic-Embed-M v2.0 is not initialised yet."));
    }
    const list = Array.isArray(texts) ? texts.map((t) => String(t ?? "")) : [String(texts ?? "")];
    const id = ++this._id;
    return this._enqueue({ type: "run", id, texts: list });
  }

  dispose(reason = "Stage 2 (Arctic-Embed-M v2.0) released from memory") {
    this._teardownWorker(makeDisposedError(reason), { sendDispose: false });
  }
}

// ── 4. Cooperative Yield, File IO, Drop/Paste & Tracked Blob Downloads ───────

export async function yieldToMain() {
  if (typeof globalThis.scheduler?.yield === "function") {
    await globalThis.scheduler.yield();
    return;
  }
  await new Promise((resolve) => setTimeout(resolve, 0));
}

export async function readTextFile(file) {
  if (!file) throw new Error("No file selected.");
  if (file.size > 4 * 1024 * 1024) {
    throw new Error(`File "${file.name}" exceeds the 4 MB browser text limit.`);
  }
  return await file.text();
}

export function wireDocumentDropAndPaste({
  input,
  dropZone,
  onFiles,
  onTextPaste,
  isLocked,
  onError,
}) {
  const prevent = (e) => {
    e.preventDefault();
  };

  if (dropZone) {
    for (const ev of ["dragenter", "dragover"]) {
      dropZone.addEventListener(ev, (e) => {
        prevent(e);
        if (!isLocked?.()) dropZone.classList.add("is-dragover");
      });
    }
    for (const ev of ["dragleave", "dragend"]) {
      dropZone.addEventListener(ev, () => dropZone.classList.remove("is-dragover"));
    }
    dropZone.addEventListener("drop", (e) => {
      prevent(e);
      dropZone.classList.remove("is-dragover");
      if (isLocked?.()) return;
      const files = e.dataTransfer?.files;
      if (files && files.length > 0) {
        Promise.resolve(onFiles?.(files)).catch((err) => onError?.(err?.message || String(err)));
        return;
      }
      const txt = e.dataTransfer?.getData("text/plain");
      if (txt && txt.trim()) {
        Promise.resolve(onTextPaste?.(txt)).catch((err) => onError?.(err?.message || String(err)));
      }
    });
  }

  if (input) {
    input.addEventListener("change", () => {
      const files = input.files;
      if (files && files.length > 0 && !isLocked?.()) {
        Promise.resolve(onFiles?.(files)).catch((err) => onError?.(err?.message || String(err)));
      }
      input.value = "";
    });
  }

  window.addEventListener("dragover", prevent, true);
  window.addEventListener(
    "drop",
    (e) => {
      prevent(e);
      dropZone?.classList.remove("is-dragover");
    },
    true,
  );
  window.addEventListener("paste", (e) => {
    if (e.defaultPrevented || isLocked?.()) return;
    const active = document.activeElement;
    if (
      active &&
      (active.tagName === "INPUT" || active.tagName === "TEXTAREA" || active.isContentEditable)
    ) {
      return;
    }
    const files = e.clipboardData?.files;
    if (files && files.length > 0) {
      e.preventDefault();
      Promise.resolve(onFiles?.(files)).catch((err) => onError?.(err?.message || String(err)));
      return;
    }
    const txt = e.clipboardData?.getData("text/plain");
    if (txt && txt.trim()) {
      e.preventDefault();
      Promise.resolve(onTextPaste?.(txt)).catch((err) => onError?.(err?.message || String(err)));
    }
  });
}

const pendingBlobUrls = new Set();

export function triggerBlobDownload(filename, content, mimeType) {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  pendingBlobUrls.add(url);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => {
    if (pendingBlobUrls.has(url)) {
      URL.revokeObjectURL(url);
      pendingBlobUrls.delete(url);
    }
  }, 1500);
}

export function revokePendingDownloads() {
  for (const url of pendingBlobUrls) {
    URL.revokeObjectURL(url);
  }
  pendingBlobUrls.clear();
}

// ── 5. Theme Token Reader & HiDPI Canvas Setup (Zero Raw Hex) ────────────────

function themeTokens() {
  const cs = getComputedStyle(document.documentElement);
  const pick = (name, fb) => cs.getPropertyValue(name).trim() || fb;
  return {
    bgRaised: pick("--bg-raised", "Canvas"),
    bgSecondary: pick("--bg-secondary", "Canvas"),
    color: pick("--color", "CanvasText"),
    muted: pick("--muted", "GrayText"),
    border: pick("--border", "GrayText"),
    borderStrong: pick("--border-strong", "GrayText"),
    accent: pick("--accent", "Highlight"),
    good: pick("--good", "Highlight"),
    bad: pick("--bad", "Mark"),
    warn: pick("--warn", "Mark"),
    fontBody: pick("--font-body", "system-ui, sans-serif"),
    fontMono: pick("--font-mono", "ui-monospace, monospace"),
  };
}

function setupCanvas(canvas, logicalHeight = 250) {
  if (!canvas) return null;
  const rect = canvas.getBoundingClientRect();
  const width = Math.max(260, Math.round(rect.width || canvas.clientWidth || 520));
  const height = Math.max(180, logicalHeight);
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  canvas.width = Math.round(width * dpr);
  canvas.height = Math.round(height * dpr);
  canvas.style.height = `${height}px`;
  const ctx = canvas.getContext("2d");
  if (!ctx) return null;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, width, height);
  return { ctx, width, height, tok: themeTokens() };
}

/** Collision-free greedy 2D label box layout. */
export function computeLabelBoxes(items, width, height, pad = 6) {
  const placed = [];
  return (items || []).map((it) => {
    const w = Math.max(26, it.w || 46);
    const h = Math.max(14, it.h || 16);
    const candidates = [
      { x: it.px + 8, y: it.py - h / 2 },
      { x: it.px - w - 8, y: it.py - h / 2 },
      { x: it.px - w / 2, y: it.py - h - 8 },
      { x: it.px - w / 2, y: it.py + 8 },
      { x: it.px + 8, y: it.py + 8 },
      { x: it.px - w - 8, y: it.py - h - 8 },
    ];
    let chosen = candidates[0];
    for (const c of candidates) {
      const cx = Math.max(pad, Math.min(width - w - pad, c.x));
      const cy = Math.max(pad, Math.min(height - h - pad, c.y));
      const overlaps = placed.some(
        (p) => cx < p.x + p.w + 3 && cx + w + 3 > p.x && cy < p.y + p.h + 2 && cy + h + 2 > p.y,
      );
      if (!overlaps) {
        chosen = { x: cx, y: cy };
        break;
      }
      chosen = { x: cx, y: cy };
    }
    const box = { x: chosen.x, y: chosen.y, w, h };
    placed.push(box);
    return box;
  });
}

// ── 6. Shared HiDPI Canvas 2D Renderers ──────────────────────────────────────

/** Render 1024-d [CLS] sparkline with 256-d MRL cutoff marker and 16-bin histogram. */
export function renderVectorSparklineCanvas(canvas, summary, vec, mrlCutoff = MRL_DIM) {
  const setup = setupCanvas(canvas, 250);
  if (!setup || !vec || !vec.length) return;
  const { ctx, width, height, tok } = setup;

  ctx.fillStyle = tok.bgRaised;
  ctx.fillRect(0, 0, width, height);

  const padL = 14;
  const padR = 14;
  const sparkTop = 26;
  const sparkH = 104;
  const sparkMid = sparkTop + sparkH / 2;
  const plotW = width - padL - padR;

  ctx.fillStyle = tok.muted;
  ctx.font = `11px ${tok.fontMono}`;
  const sparkTitle = width < 360
    ? `1024-d [CLS] (MRL 0..${mrlCutoff - 1})`
    : `1024-d [CLS] vector (MRL prefix 0..${mrlCutoff - 1} highlighted)`;
  ctx.fillText(sparkTitle, padL, 16);

  // Baseline
  ctx.strokeStyle = tok.border;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(padL, sparkMid);
  ctx.lineTo(padL + plotW, sparkMid);
  ctx.stroke();

  const scale = Math.max(0.08, summary?.histRange || 0.15);
  const cutoffX = padL + (Math.min(vec.length, mrlCutoff) / vec.length) * plotW;

  // MRL region background
  ctx.save();
  ctx.globalAlpha = 0.08;
  ctx.fillStyle = tok.accent;
  ctx.fillRect(padL, sparkTop, cutoffX - padL, sparkH);
  ctx.restore();

  // Bars
  const barW = Math.max(1, plotW / vec.length);
  for (let i = 0; i < vec.length; i++) {
    const x = padL + (i / vec.length) * plotW;
    const v = Math.max(-scale, Math.min(scale, vec[i]));
    const bh = (Math.abs(v) / scale) * (sparkH * 0.45);
    ctx.fillStyle = v >= 0 ? tok.accent : tok.warn;
    if (i >= mrlCutoff) ctx.globalAlpha = 0.45;
    else ctx.globalAlpha = 0.92;
    ctx.fillRect(x, v >= 0 ? sparkMid - bh : sparkMid, Math.max(1, barW), Math.max(1, bh));
  }
  ctx.globalAlpha = 1;

  // MRL cutoff line
  ctx.strokeStyle = tok.good;
  ctx.lineWidth = 1.5;
  ctx.setLineDash([4, 3]);
  ctx.beginPath();
  ctx.moveTo(cutoffX, sparkTop);
  ctx.lineTo(cutoffX, sparkTop + sparkH);
  ctx.stroke();
  ctx.setLineDash([]);
  ctx.fillStyle = tok.good;
  ctx.fillText(`MRL ${mrlCutoff}-d`, Math.min(width - 72, cutoffX + 4), sparkTop + 12);

  // 16-bin histogram below
  const histTop = sparkTop + sparkH + 26;
  const histH = height - histTop - 22;
  ctx.fillStyle = tok.muted;
  ctx.fillText("16-bin coordinate value histogram", padL, histTop - 8);

  const bins = summary?.histogram || [];
  const maxBin = Math.max(1, ...bins);
  const bw = plotW / Math.max(1, bins.length);
  bins.forEach((cnt, idx) => {
    const bh = (cnt / maxBin) * histH;
    const x = padL + idx * bw + 2;
    const y = histTop + histH - bh;
    ctx.fillStyle = idx >= 8 ? tok.accent : tok.warn;
    ctx.fillRect(x, y, Math.max(4, bw - 4), Math.max(2, bh));
  });
}

/** Render pairwise N x N cosine similarity heatmap. */
export function renderSimilarityMatrixCanvas(canvas, matrix, labels) {
  const setup = setupCanvas(canvas, 256);
  if (!setup || !matrix || !matrix.length) return;
  const { ctx, width, height, tok } = setup;

  ctx.fillStyle = tok.bgRaised;
  ctx.fillRect(0, 0, width, height);

  const n = matrix.length;
  const padL = width < 360 ? 50 : 62;
  const padT = 26;
  const padR = 12;
  const padB = 14;
  const cellW = Math.max(14, (width - padL - padR) / n);
  const cellH = Math.max(14, (height - padT - padB) / n);

  ctx.font = `${cellW < 28 ? 9 : 10}px ${tok.fontMono}`;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";

  for (let i = 0; i < n; i++) {
    const lbl = String(labels?.[i] ?? `#${i + 1}`).slice(0, 8);
    ctx.fillStyle = tok.muted;
    ctx.textAlign = "right";
    ctx.fillText(lbl, padL - 6, padT + i * cellH + cellH / 2);
    ctx.textAlign = "center";
    const colLbl = cellW < 28 ? lbl.replace(/^[A-Za-z]+-/, "#").slice(0, 3) : lbl.slice(0, 6);
    ctx.fillText(colLbl, padL + i * cellW + cellW / 2, padT - 10);

    for (let j = 0; j < n; j++) {
      const val = matrix[i][j] ?? 0;
      const x = padL + j * cellW;
      const y = padT + i * cellH;
      const alpha = Math.max(0.06, Math.min(0.95, Math.abs(val)));
      ctx.save();
      ctx.globalAlpha = alpha;
      ctx.fillStyle = val >= 0 ? tok.accent : tok.bad;
      ctx.fillRect(x + 1, y + 1, cellW - 2, cellH - 2);
      ctx.restore();

      if (cellW >= 26 && cellH >= 18) {
        ctx.fillStyle = alpha > 0.55 ? tok.bgRaised : tok.color;
        ctx.fillText(val.toFixed(2), x + cellW / 2, y + cellH / 2);
      }
    }
  }
}

/** Render 2D PCA semantic constellation (query diamond + top-3 rays + collision-free labels). */
export function renderPcaConstellationCanvas(
  canvas,
  points,
  labels,
  { queryIndex = 0, relevantSet = null } = {},
) {
  const setup = setupCanvas(canvas, 260);
  if (!setup || !points || points.length < 2) return;
  const { ctx, width, height, tok } = setup;

  ctx.fillStyle = tok.bgRaised;
  ctx.fillRect(0, 0, width, height);

  const pad = 28;
  const xs = points.map((p) => p.x);
  const ys = points.map((p) => p.y);
  const minX = Math.min(...xs);
  const maxX = Math.max(...xs);
  const minY = Math.min(...ys);
  const maxY = Math.max(...ys);
  const spanX = Math.max(1e-6, maxX - minX);
  const spanY = Math.max(1e-6, maxY - minY);

  const mapped = points.map((p, idx) => ({
    idx,
    px: pad + ((p.x - minX) / spanX) * (width - 2 * pad),
    py: height - pad - ((p.y - minY) / spanY) * (height - 2 * pad),
    label: String(labels?.[idx] ?? `P${idx}`).slice(0, 12),
    w: 58,
    h: 15,
  }));

  // Draw dashed rays from query point to all points
  const qPt = mapped[queryIndex] || mapped[0];
  ctx.save();
  ctx.strokeStyle = tok.borderStrong;
  ctx.lineWidth = 1;
  ctx.setLineDash([3, 3]);
  mapped.forEach((m) => {
    if (m.idx === qPt.idx) return;
    ctx.beginPath();
    ctx.moveTo(qPt.px, qPt.py);
    ctx.lineTo(m.px, m.py);
    ctx.stroke();
  });
  ctx.restore();

  const boxes = computeLabelBoxes(mapped, width, height, 6);
  ctx.font = `11px ${tok.fontMono}`;
  mapped.forEach((m, idx) => {
    const isQ = idx === queryIndex;
    const isRel = relevantSet ? relevantSet.has(idx) : false;
    ctx.fillStyle = isQ ? tok.accent : isRel ? tok.good : tok.muted;
    ctx.beginPath();
    if (isQ) {
      ctx.moveTo(m.px, m.py - 7);
      ctx.lineTo(m.px + 7, m.py);
      ctx.lineTo(m.px, m.py + 7);
      ctx.lineTo(m.px - 7, m.py);
      ctx.closePath();
    } else {
      ctx.arc(m.px, m.py, isRel ? 5.5 : 4.5, 0, Math.PI * 2);
    }
    ctx.fill();

    const box = boxes[idx];
    ctx.fillStyle = tok.color;
    ctx.fillText(m.label, box.x, box.y + 11);
  });
}

/** Render Matryoshka dimensionality sweep + prefix ablation chart on Basics. */
export function renderMrlSweepCanvas(canvas, curve, prefixAblation = null) {
  const setup = setupCanvas(canvas, 250);
  if (!setup || !curve || !curve.length) return;
  const { ctx, width, height, tok } = setup;

  ctx.fillStyle = tok.bgRaised;
  ctx.fillRect(0, 0, width, height);

  const compact = width < 360;
  const padL = compact ? 14 : 52;
  const padR = compact ? 14 : 18;
  const padT = 30;
  const padB = 36;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  const bars = curve.map((c) => ({
    label: compact ? String(c.dim) : `${c.dim}-d`,
    value: c.margin,
    sub: compact ? `ρ${c.spearmanRho.toFixed(2)}` : `ρ ${c.spearmanRho.toFixed(2)}`,
    isGood: c.top1Hit,
  }));
  if (prefixAblation) {
    bars.push({
      label: compact ? "Bare" : "No Prefix",
      value: prefixAblation.bareMargin,
      sub: compact ? "no-pref" : "1024-d bare",
      isGood: prefixAblation.bareMargin > 0,
      isBare: true,
    });
  }

  const maxAbs = Math.max(0.15, ...bars.map((b) => Math.abs(b.value)));
  const zeroY = padT + plotH * 0.72;

  ctx.strokeStyle = tok.borderStrong;
  ctx.beginPath();
  ctx.moveTo(padL, zeroY);
  ctx.lineTo(padL + plotW, zeroY);
  ctx.stroke();

  ctx.font = `${compact ? 10 : 11}px ${tok.fontMono}`;
  ctx.fillStyle = tok.muted;
  ctx.fillText(
    compact
      ? "Margin (Best Rel - Best Dist)"
      : "Separation Margin (Best Relevant - Best Distractor)",
    padL,
    16,
  );

  const step = plotW / bars.length;
  const bw = Math.min(54, step * 0.56);
  ctx.font = `${compact ? 9.5 : 11}px ${tok.fontMono}`;
  bars.forEach((b, i) => {
    const cx = padL + i * step + step / 2;
    const h = (Math.abs(b.value) / maxAbs) * (plotH * 0.62);
    const y = b.value >= 0 ? zeroY - h : zeroY;
    ctx.fillStyle = b.isBare ? tok.warn : b.isGood ? tok.good : tok.bad;
    ctx.fillRect(cx - bw / 2, y, bw, Math.max(3, h));

    ctx.textAlign = "center";
    ctx.fillStyle = tok.color;
    ctx.fillText(
      (b.value >= 0 ? "+" : "") + b.value.toFixed(compact ? 2 : 3),
      cx,
      b.value >= 0 ? y - 6 : y + h + 13,
    );
    ctx.fillStyle = tok.muted;
    ctx.fillText(b.label, cx, height - 19);
    ctx.fillText(b.sub, cx, height - 6);
  });
}

/** Render 6-probe stress margin bar chart on Wild. */
export function renderStressChartCanvas(canvas, rows) {
  const setup = setupCanvas(canvas, 250);
  if (!setup || !rows || !rows.length) return;
  const { ctx, width, height, tok } = setup;

  ctx.fillStyle = tok.bgRaised;
  ctx.fillRect(0, 0, width, height);

  const compact = width < 360;
  const padL = compact ? 16 : 48;
  const padR = 16;
  const padT = 26;
  const padB = 34;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;
  const maxAbs = Math.max(0.15, ...rows.map((r) => Math.abs(r.margin)));
  const zeroY = padT + plotH * 0.68;

  ctx.strokeStyle = tok.borderStrong;
  ctx.beginPath();
  ctx.moveTo(padL, zeroY);
  ctx.lineTo(padL + plotW, zeroY);
  ctx.stroke();

  ctx.font = `${compact ? 10 : 11}px ${tok.fontMono}`;
  const step = plotW / rows.length;
  const bw = Math.min(48, step * 0.55);

  rows.forEach((r, i) => {
    const cx = padL + i * step + step / 2;
    const h = (Math.abs(r.margin) / maxAbs) * (plotH * 0.58);
    const y = r.margin >= 0 ? zeroY - h : zeroY;
    ctx.fillStyle = r.margin > 0 ? tok.good : tok.bad;
    ctx.fillRect(cx - bw / 2, y, bw, Math.max(3, h));

    ctx.textAlign = "center";
    ctx.fillStyle = tok.color;
    ctx.fillText(
      (r.margin >= 0 ? "+" : "") + r.margin.toFixed(compact ? 2 : 3),
      cx,
      r.margin >= 0 ? y - 6 : y + h + 13,
    );
    ctx.fillStyle = tok.muted;
    ctx.fillText(`P${i + 1}`, cx, height - 14);
  });
}

/** Render Stage 1 Arctic-L v2.0 (1024-d) vs Stage 2 Arctic-M v2.0 (768-d) rank-shift bump chart. */
export function renderComparisonBumpCanvas(canvas, rows) {
  const setup = setupCanvas(canvas, 250);
  if (!setup || !rows || !rows.length) return;
  const { ctx, width, height, tok } = setup;

  ctx.fillStyle = tok.bgRaised;
  ctx.fillRect(0, 0, width, height);

  const n = rows.length;
  const compact = width < 400;
  const leftX = compact ? Math.max(78, Math.round(width * 0.34)) : 110;
  const rightX = width - leftX;
  const padT = 32;
  const padB = 22;
  const stepY = n > 1 ? (height - padT - padB) / (n - 1) : 0;

  ctx.font = `${compact ? 10 : 11}px ${tok.fontMono}`;
  ctx.fillStyle = tok.muted;
  if (compact) {
    ctx.textAlign = "left";
    ctx.fillText("Arctic-L (1024-d)", 8, 16);
    ctx.textAlign = "right";
    ctx.fillText("Arctic-M (768-d)", width - 8, 16);
  } else {
    ctx.textAlign = "center";
    ctx.fillText("Arctic-L v2.0 (1024-d)", leftX, 16);
    ctx.fillText("Arctic-M v2.0 (768-d)", rightX, 16);
  }

  rows.forEach((r) => {
    const y1 = padT + (r.lRank - 1) * stepY;
    const y2 = padT + (r.mRank - 1) * stepY;
    ctx.strokeStyle = r.relevant ? tok.good : tok.borderStrong;
    ctx.lineWidth = r.relevant ? 2.5 : 1.5;
    ctx.beginPath();
    ctx.moveTo(leftX, y1);
    ctx.bezierCurveTo((leftX + rightX) / 2, y1, (leftX + rightX) / 2, y2, rightX, y2);
    ctx.stroke();

    ctx.fillStyle = r.relevant ? tok.good : tok.muted;
    ctx.beginPath();
    ctx.arc(leftX, y1, 5, 0, Math.PI * 2);
    ctx.arc(rightX, y2, 5, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = tok.color;
    ctx.textAlign = "right";
    ctx.fillText(`#${r.lRank} ${r.id}`, leftX - 8, y1 + 4);
    ctx.textAlign = "left";
    ctx.fillText(`#${r.mRank} ${r.id}`, rightX + 8, y2 + 4);
  });
}
