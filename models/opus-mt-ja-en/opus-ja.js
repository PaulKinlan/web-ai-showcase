// Front-end controller & HiDPI Canvas 2D helpers for Helsinki-NLP/opus-mt-ja-en (Xenova/opus-mt-ja-en):
//   - OpusJaEngine: strictly FIFO-serialized outbound queue, worker-identity guards, error/messageerror
//     and load-phase error teardown for Retry, coalesced load(), streaming + batch progress callbacks,
//     and immediate-reject dispose() (tagged err.isDisposed = true so user Release never flashes .err).
//   - ZeroShotTriageClient: lifecycle-safe FIFO Stage 2 client reusing ../zero-shot-text/worker.js
//     (Xenova/nli-deberta-v3-xsmall, 87.3 MB q8 WASM, MIT) with zero weight duplication.
//   - Theme-aware HiDPI Canvas 2D visualizations (zero raw hex literals, pure DOM builders).
//   - yieldToMain() using scheduler.yield() with setTimeout(0) fallback (modern-web-guidance).
//   - Tracked ObjectURL download lifecycle (revokePendingDownloads on pagehide).

import { STAGE2_DTYPE, STAGE2_SIZE_MB } from "./opus-ja-core.mjs";

const OPUS_WORKER_URL = new URL("./worker.js", import.meta.url);
const ZERO_SHOT_WORKER_URL = new URL("../zero-shot-text/worker.js", import.meta.url);

function makeDisposedError(reason) {
  const err = new Error(reason);
  err.isDisposed = true;
  return err;
}

/**
 * Cooperative main-thread yield per modern-web-guidance (break-up-long-tasks).
 * Uses scheduler.yield() when available and falls back cleanly to setTimeout(0).
 */
export async function yieldToMain() {
  if (typeof globalThis.scheduler?.yield === "function") {
    await globalThis.scheduler.yield();
  } else {
    await new Promise((resolve) => setTimeout(resolve, 0));
  }
}

/**
 * Lifecycle-safe FIFO client for OPUS-MT JA→EN worker.js.
 */
export class OpusJaEngine {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = "wasm";
    this.meta = null;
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
      ? this._workerFactory(OPUS_WORKER_URL)
      : new Worker(OPUS_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "Opus-MT JA→EN worker failed to start or crashed"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("Opus-MT JA→EN worker message deserialization failed"));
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
          // Worker already closed.
        }
      }
      try {
        w.terminate();
      } catch {
        // Worker already terminated.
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
    if (!msg || typeof msg !== "object") return;
    if (msg.type === "progress") {
      this.onProgress?.(msg.p);
    } else if (msg.type === "ready") {
      this.ready = true;
      this._loading = false;
      this.device = msg.device || "wasm";
      this.meta = {
        vocabSize: msg.vocabSize || 60716,
        maxLength: msg.maxLength || 512,
        encoderBytes: msg.encoderBytes || 50705822,
        decoderBytes: msg.decoderBytes || 58001744,
        totalBytes: msg.totalBytes || 108707566,
      };
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      for (const w of waiters) w.resolve(this);
      this._pumpQueue();
    } else if (msg.type === "stream") {
      if (msg.id != null && this._pending.has(msg.id)) {
        this._pending.get(msg.id).onStream?.(msg.text);
      }
    } else if (msg.type === "batchProgress") {
      if (msg.id != null && this._pending.has(msg.id)) {
        this._pending.get(msg.id).onStep?.(msg);
      }
    } else if (msg.type === "result") {
      if (msg.id != null) {
        const job = this._pending.get(msg.id);
        if (!job) return;
        this._pending.delete(msg.id);
        if (this._inFlight === msg.id) this._inFlight = null;
        job.resolve(msg);
        this._pumpQueue();
      }
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "Opus-MT JA→EN worker error");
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

  /** Coalesced load(): concurrent callers share one { type: "load" } message. */
  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) return Promise.resolve(this);
    const worker = this._ensureWorker();
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (this._loadWaiters.length === 1 && !this._loading) {
        this._loading = true;
        worker.postMessage({ type: "load" });
      }
    });
  }

  /** Translate Japanese text (optionally sentence-segmented, FIFO-serialized). */
  translate(payload, { onStream = null, onStep = null } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Opus-MT JA→EN model is not initialised yet."));
    }
    const id = ++this._id;
    const msg = { type: "translate", id, payload };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload: msg, resolve, reject, onStream, onStep });
      this._pumpQueue();
    });
  }

  /** Compare Beam 1 vs Beam 2 vs Beam 4 sequentially in-worker (FIFO-serialized). */
  compareBeams3(payload) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Opus-MT JA→EN model is not initialised yet."));
    }
    const id = ++this._id;
    const msg = { type: "compareBeams3", id, payload };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload: msg, resolve, reject });
      this._pumpQueue();
    });
  }

  /** Translate an array of Japanese lines sequentially off-thread with step callbacks & cancel support. */
  translateBatch(payload, { onStep = null } = {}) {
    if (!this.worker || !this.ready) {
      return {
        jobId: 0,
        promise: Promise.reject(new Error("Opus-MT JA→EN model is not initialised yet.")),
      };
    }
    const id = ++this._id;
    const msg = { type: "translateBatch", id, payload };
    const promise = new Promise((resolve, reject) => {
      this._queue.push({ id, payload: msg, resolve, reject, onStep });
      this._pumpQueue();
    });
    return { jobId: id, promise };
  }

  /** Cancel a queued or active batch translation cleanly. */
  cancelBatch(jobId) {
    const idx = this._queue.findIndex((j) => j.id === jobId);
    if (idx >= 0) {
      const [removed] = this._queue.splice(idx, 1);
      removed.resolve({
        type: "result",
        mode: "translateBatch",
        id: jobId,
        results: [],
        completed: 0,
        total: removed.payload?.payload?.items?.length || 0,
        totalInTokens: 0,
        totalOutTokens: 0,
        nanCount: 0,
        totalMs: 0,
        cancelled: true,
        device: this.device,
      });
      return;
    }
    if (this.worker && this._inFlight === jobId) {
      try {
        this.worker.postMessage({ type: "cancel", id: jobId });
      } catch {
        // Worker already closed.
      }
    }
  }

  /** Dispose pipeline and terminate worker cleanly (rejects active callers with err.isDisposed = true). */
  dispose(reason = "Opus-MT JA→EN released from memory") {
    this._teardownWorker(makeDisposedError(reason), { sendDispose: true });
  }
}

/**
 * Lifecycle-safe FIFO Stage 2 client reusing ../zero-shot-text/worker.js
 * (Xenova/nli-deberta-v3-xsmall, 87.3 MB q8 WASM, MIT) with zero weight duplication.
 */
export class ZeroShotTriageClient {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = "wasm";
    this.dtype = STAGE2_DTYPE;
    this.sizeMB = STAGE2_SIZE_MB;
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
      ? this._workerFactory(ZERO_SHOT_WORKER_URL)
      : new Worker(ZERO_SHOT_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "Zero-Shot NLI worker failed to start or crashed"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("Zero-Shot NLI worker message deserialization failed"));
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
      } catch {
        // Worker already terminated.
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
    if (!msg || typeof msg !== "object") return;
    if (msg.type === "progress") {
      this.onProgress?.(msg.p);
    } else if (msg.type === "ready") {
      this.ready = true;
      this._loading = false;
      this.device = msg.device || "wasm";
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      for (const w of waiters) {
        w.resolve({ device: this.device, dtype: this.dtype, sizeMB: this.sizeMB });
      }
      this._pumpQueue();
    } else if (msg.type === "result") {
      if (msg.id == null) return;
      const job = this._pending.get(msg.id);
      if (!job) return;
      this._pending.delete(msg.id);
      if (this._inFlight === msg.id) this._inFlight = null;
      job.resolve(msg);
      this._pumpQueue();
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "Zero-Shot NLI worker error");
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

  classify(text, labels, { multiLabel = true } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("DeBERTa-v3 Zero-Shot NLI stage is not initialised yet."));
    }
    const cleanLabels = (Array.isArray(labels) ? labels : []).map((l) => String(l ?? "").trim())
      .filter(Boolean);
    if (!cleanLabels.length) {
      return Promise.reject(new Error("Enter at least one routing queue label."));
    }
    const id = ++this._id;
    const payload = {
      type: "run",
      id,
      text: String(text ?? ""),
      labels: cleanLabels,
      multiLabel: Boolean(multiLabel),
    };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, resolve, reject });
      this._pumpQueue();
    });
  }

  dispose(reason = "DeBERTa-v3 Zero-Shot NLI stage released from memory") {
    this._teardownWorker(makeDisposedError(reason));
  }
}

// ── Tracked ObjectURL Downloads ──────────────────────────────────────────────

const pendingDownloadUrls = new Set();

export function revokePendingDownloads() {
  for (const url of pendingDownloadUrls) {
    try {
      URL.revokeObjectURL(url);
    } catch {
      // Ignore already-revoked URL.
    }
  }
  pendingDownloadUrls.clear();
}

export function triggerBlobDownload(content, filename, mimeType = "text/plain;charset=utf-8") {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  pendingDownloadUrls.add(url);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.style.display = "none";
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => {
    pendingDownloadUrls.delete(url);
    try {
      URL.revokeObjectURL(url);
    } catch {
      // Ignore.
    }
  }, 60_000);
}

if (typeof window !== "undefined") {
  window.addEventListener("pagehide", revokePendingDownloads);
}

// ── Pure DOM Builders & Theme-Aware HiDPI Canvas 2D Helpers ──────────────────

export function readThemeTokens() {
  const cs = getComputedStyle(document.documentElement);
  const get = (name, fb) => cs.getPropertyValue(name).trim() || fb;
  return {
    bgRaised: get("--bg-raised", "Canvas"),
    bgSecondary: get("--bg-secondary", "Canvas"),
    color: get("--color", "CanvasText"),
    muted: get("--muted", "GrayText"),
    border: get("--border", "GrayText"),
    accent: get("--accent", "Highlight"),
    accentInk: get("--accent-ink", "HighlightText"),
    good: get("--good", "Highlight"),
    warn: get("--warn", "Highlight"),
    bad: get("--bad", "Highlight"),
    fontBody: get("--font-body", "system-ui, sans-serif"),
    fontMono: get("--font-mono", "ui-monospace, monospace"),
  };
}

/**
 * Pure DOM builder for SentencePiece token chips with script classification tags (zero innerHTML).
 */
export function renderTokenChips(container, tokens, { maxVisible = 72 } = {}) {
  container.textContent = "";
  if (!Array.isArray(tokens) || tokens.length === 0) {
    const empty = document.createElement("p");
    empty.className = "muted";
    empty.textContent = "Run a translation to inspect real MarianTokenizer SentencePiece subwords.";
    container.append(empty);
    return;
  }
  const frag = document.createDocumentFragment();
  const visible = tokens.slice(0, maxVisible);
  for (const tok of visible) {
    const chip = document.createElement("span");
    const scriptCls = tok.script ? `is-${tok.script}` : "";
    chip.className = `ja-tok-chip ${scriptCls}`.trim();

    const pieceSpan = document.createElement("span");
    pieceSpan.textContent = tok.piece;

    const idSpan = document.createElement("span");
    idSpan.className = "ja-tok-id";
    idSpan.textContent = String(tok.id);

    const scriptSpan = document.createElement("span");
    scriptSpan.className = "ja-tok-script";
    scriptSpan.textContent = tok.script || "";

    chip.append(pieceSpan, idSpan, scriptSpan);
    frag.append(chip);
  }
  if (tokens.length > maxVisible) {
    const more = document.createElement("span");
    more.className = "ja-tok-chip is-special";
    more.textContent = `+${tokens.length - maxVisible} more`;
    frag.append(more);
  }
  container.append(frag);
}

/**
 * Pure DOM builder for word-level diff spans (zero innerHTML).
 */
export function renderDiffWords(container, diffTokens) {
  container.textContent = "";
  if (!Array.isArray(diffTokens) || diffTokens.length === 0) {
    container.textContent = "—";
    return;
  }
  const frag = document.createDocumentFragment();
  for (let i = 0; i < diffTokens.length; i++) {
    const tok = diffTokens[i];
    if (i > 0) frag.append(document.createTextNode(" "));
    if (tok.kind === "changed") {
      const mark = document.createElement("mark");
      mark.className = "ja-diff-mark";
      mark.textContent = tok.text;
      frag.append(mark);
    } else {
      frag.append(document.createTextNode(tok.text));
    }
  }
  container.append(frag);
}

/**
 * HiDPI theme-aware bar chart comparing Beam 1 vs Beam 2 vs Beam 4 latency & throughput.
 */
export function drawBeamCompareCanvas(canvas, runs = []) {
  if (!canvas || !Array.isArray(runs) || runs.length === 0) return;
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const cssW = Math.max(260, Math.round(canvas.clientWidth || canvas.width || 520));
  const cssH = Math.max(176, Math.round(canvas.clientHeight || canvas.height || 184));
  canvas.width = Math.round(cssW * dpr);
  canvas.height = Math.round(cssH * dpr);

  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  const t = readThemeTokens();

  ctx.fillStyle = t.bgRaised;
  ctx.fillRect(0, 0, cssW, cssH);

  const padL = 14;
  const padR = 14;
  const padT = 14;
  const rowStep = 54;
  const barH = 22;
  const maxMs = Math.max(1, ...runs.map((r) => r?.ms || 0));
  const fills = [t.good, t.accent, t.warn];
  const trackW = Math.max(80, cssW - padL - padR);

  runs.forEach((r, idx) => {
    const yBase = padT + idx * rowStep;
    const label = `Beam ${r.numBeams}${
      r.numBeams === 1 ? " (Greedy)" : ""
    } · ${r.outTokens} tok · ${r.metrics?.tokensPerSec ?? 0} tok/s`;
    ctx.fillStyle = t.color;
    ctx.font = `600 12px ${t.fontMono}`;
    ctx.textBaseline = "top";
    ctx.fillText(label, padL, yBase, trackW);

    const barY = yBase + 18;
    ctx.fillStyle = t.bgSecondary;
    ctx.fillRect(padL, barY, trackW, barH);
    ctx.strokeStyle = t.border;
    ctx.lineWidth = 1;
    ctx.strokeRect(padL + 0.5, barY + 0.5, trackW - 1, barH - 1);

    const fillW = Math.max(6, Math.round(((r.ms || 0) / maxMs) * trackW));
    ctx.fillStyle = fills[idx % fills.length];
    ctx.fillRect(padL, barY, fillW, barH);

    const msText = `${Math.round(r.ms || 0)} ms`;
    ctx.font = `700 11px ${t.fontMono}`;
    const textW = ctx.measureText(msText).width;
    const inside = fillW >= textW + 14;
    ctx.fillStyle = inside ? t.accentInk : t.color;
    ctx.textBaseline = "middle";
    ctx.fillText(
      msText,
      inside ? padL + fillW - textW - 8 : Math.min(padL + fillW + 8, cssW - textW - 8),
      barY + barH / 2,
    );
  });
}

/**
 * Pure DOM helper for creating elements cleanly (zero innerHTML).
 */
export function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === undefined || v === null) continue;
    if (k === "className") node.className = v;
    else if (k === "textContent") node.textContent = v;
    else if (k === "dataset") Object.assign(node.dataset, v);
    else if (k === "style" && typeof v === "object") Object.assign(node.style, v);
    else node.setAttribute(k, String(v));
  }
  for (const ch of children) {
    if (ch == null) continue;
    node.append(ch);
  }
  return node;
}
