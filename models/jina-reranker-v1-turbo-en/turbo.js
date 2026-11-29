// Front-end lifecycle-safe Web Worker clients, HiDPI Canvas 2D visualizers
// (sigmoid calibration curve, ALiBi token scaling chart, bi-encoder vs cross-encoder rank slope),
// drag-drop/paste wiring, and XSS-safe DOM/download helpers for Jina Reranker v1 Turbo EN.
//
// Invariants:
// - Strict outbound FIFO serialization (<= 1 in-flight op per worker).
// - Worker-identity guards so late messages from a terminated worker never corrupt state.
// - Fatal "error" / "messageerror" and load-phase error teardown so Retry spawns a clean worker.
// - Immediate-reject dispose() tagged with err.isDisposed = true so Release never flashes .status.err.
// - Tracked Blob URL cleanup on pagehide.
// - DOM-only node construction (zero HTML string injection) and zero raw hex color literals.

import {
  MAX_CONTEXT_TOKENS,
  sigmoid,
  STAGE1_DTYPE,
  STAGE1_SIZE_MB,
  WASM_DTYPE,
  WASM_MEASURED_CEILING,
  WASM_SIZE_MB,
} from "./turbo-core.mjs";

const TURBO_WORKER_URL = new URL("./worker.js", import.meta.url);
const JINA_EMBED_WORKER_URL = new URL("../jina-embeddings-v2-small-en/worker.js", import.meta.url);

function makeDisposedError(reason) {
  const err = new Error(reason);
  err.isDisposed = true;
  return err;
}

// ── 1. Shared FIFO Worker Client Base ────────────────────────────────────────

class BaseFifoWorkerClient {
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
          // Ignore postMessage error during teardown.
        }
      }
      try {
        w.terminate();
      } catch {
        // Ignore terminate error.
      }
    }

    const waiters = this._loadWaiters;
    this._loadWaiters = [];
    for (const lw of waiters) lw.reject(err);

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
}

// ── 2. Jina Reranker v1 Turbo EN Worker Client ───────────────────────────────

export class TurboRerankerClient extends BaseFifoWorkerClient {
  constructor({ workerFactory = null } = {}) {
    super({
      workerFactory,
      url: TURBO_WORKER_URL,
      name: "Jina Reranker v1 Turbo EN",
    });
    this.device = "wasm";
    this.dtype = WASM_DTYPE;
    this.sizeMB = WASM_SIZE_MB;
    this.maxContextTokens = MAX_CONTEXT_TOKENS;
    this.wasmCeiling = WASM_MEASURED_CEILING;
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
      this.maxContextTokens = msg.maxContextTokens ?? MAX_CONTEXT_TOKENS;
      this.wasmCeiling = msg.wasmCeiling ?? WASM_MEASURED_CEILING;
      const info = {
        device: this.device,
        dtype: this.dtype,
        sizeMB: this.sizeMB,
        maxContextTokens: this.maxContextTokens,
        wasmCeiling: this.wasmCeiling,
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
        query: msg.query || "",
        results: msg.results || [],
        ranked: msg.ranked || [],
        top1MarginVs2: msg.top1MarginVs2 ?? 0,
        pairTokens: msg.pairTokens || [],
        sampleTokens: msg.sampleTokens || [],
        paddedCols: msg.paddedCols ?? 0,
        totalTokens: msg.totalTokens ?? 0,
        nanCount: msg.nanCount ?? 0,
        ms: msg.ms ?? 0,
        perPairMs: msg.perPairMs ?? 0,
        maxLength: msg.maxLength ?? this.wasmCeiling,
        device: msg.device || this.device,
        dtype: msg.dtype || this.dtype,
      });
      this._pumpQueue();
    } else if (msg.type === "error") {
      this._handleError(msg);
    }
  }

  /** Coalesced load() for Jina Reranker v1 Turbo EN (38.30 MB q8 WASM). */
  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) {
      return Promise.resolve({
        device: this.device,
        dtype: this.dtype,
        sizeMB: this.sizeMB,
        maxContextTokens: this.maxContextTokens,
        wasmCeiling: this.wasmCeiling,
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

  /** Score (query, passages) jointly via FIFO queue. */
  rerank(query, passages, { maxLength = WASM_MEASURED_CEILING } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Jina Reranker v1 Turbo EN is not initialised yet."));
    }
    const list = Array.isArray(passages) ? passages : [];
    const id = ++this._id;
    const payload = {
      type: "run",
      id,
      query: String(query ?? ""),
      passages: list,
      maxLength,
    };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, resolve, reject });
      this._pumpQueue();
    });
  }

  /** Terminate worker and immediately reject every queued/in-flight/load promise with isDisposed=true. */
  dispose(reason = "Jina Reranker v1 Turbo EN released from memory") {
    this._teardownWorker(makeDisposedError(reason), { sendDispose: true });
  }
}

// ── 3. Multi-Model Stage 1 Client (Jina Embeddings v2 Small EN) ──────────────

export class JinaEmbedStageClient extends BaseFifoWorkerClient {
  constructor({ workerFactory = null } = {}) {
    super({
      workerFactory,
      url: JINA_EMBED_WORKER_URL,
      name: "Jina Embeddings v2 Small EN",
    });
    this.device = "wasm";
    this.dtype = STAGE1_DTYPE;
    this.sizeMB = STAGE1_SIZE_MB;
  }

  _onMessage(msg) {
    if (!msg) return;
    if (msg.type === "progress") {
      this.onProgress?.(msg.p);
    } else if (msg.type === "ready") {
      this.ready = true;
      this._loading = false;
      this.device = msg.device || "wasm";
      this.dtype = msg.dtype || STAGE1_DTYPE;
      this.sizeMB = msg.sizeMB ?? STAGE1_SIZE_MB;
      const info = {
        device: this.device,
        dtype: this.dtype,
        sizeMB: this.sizeMB,
        dim: msg.dim ?? 512,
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
        nanCount: msg.nanCount ?? 0,
        tokenCounts: msg.tokenCounts || [],
        usedTokenCounts: msg.usedTokenCounts || [],
        ms: msg.ms ?? 0,
        device: msg.device || this.device,
        dtype: msg.dtype || this.dtype,
      });
      this._pumpQueue();
    } else if (msg.type === "error") {
      this._handleError(msg);
    }
  }

  /** Coalesced load() for Stage 1 Jina Embeddings v2 Small EN (32.77 MB q8 WASM). */
  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) {
      return Promise.resolve({
        device: this.device,
        dtype: this.dtype,
        sizeMB: this.sizeMB,
        dim: 512,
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

  /** Embed texts in FIFO order for Stage 1 Top-K candidate retrieval. */
  embed(texts, { maxTokens = null } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Stage 1 Jina v2 Small EN is not initialised yet."));
    }
    const list = Array.isArray(texts) ? texts.map((t) => String(t ?? "")) : [String(texts ?? "")];
    const id = ++this._id;
    const payload = { type: "embed", id, texts: list, maxTokens };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, resolve, reject });
      this._pumpQueue();
    });
  }

  /** Terminate worker and immediately reject pending promises with isDisposed=true. */
  dispose(reason = "Stage 1 Jina v2 Small EN released from memory") {
    this._teardownWorker(makeDisposedError(reason), { sendDispose: true });
  }
}

// ── 4. Theme Tokens & HiDPI Canvas Visualizers (Zero Raw Hex) ────────────────

export function readThemeTokens() {
  if (typeof window === "undefined" || typeof document === "undefined") {
    return {
      bg: "Canvas",
      bgSecondary: "Canvas",
      bgRaised: "Canvas",
      color: "CanvasText",
      muted: "GrayText",
      border: "GrayText",
      borderStrong: "CanvasText",
      accent: "LinkText",
      accentInk: "Canvas",
      good: "CanvasText",
      bad: "CanvasText",
      warn: "CanvasText",
      fontBody: "sans-serif",
      fontMono: "monospace",
    };
  }
  const s = getComputedStyle(document.documentElement);
  const g = (prop, fallback) => s.getPropertyValue(prop).trim() || fallback;
  return {
    bg: g("--background", "Canvas"),
    bgSecondary: g("--bg-secondary", "Canvas"),
    bgRaised: g("--bg-raised", "Canvas"),
    color: g("--color", "CanvasText"),
    muted: g("--muted", "GrayText"),
    border: g("--border", "GrayText"),
    borderStrong: g("--border-strong", "CanvasText"),
    accent: g("--accent", "LinkText"),
    accentInk: g("--accent-ink", "Canvas"),
    good: g("--good", "CanvasText"),
    bad: g("--bad", "CanvasText"),
    warn: g("--warn", "CanvasText"),
    fontBody: g("--font-body", "system-ui, sans-serif"),
    fontMono: g("--font-mono", "ui-monospace, monospace"),
  };
}

function setupHiDpiCanvas(canvas, cssHeight) {
  const rect = canvas.getBoundingClientRect();
  const width = Math.max(260, Math.round(rect.width || canvas.clientWidth || 640));
  const height = Math.max(150, Math.round(cssHeight || rect.height || 220));
  const dpr = Math.min(
    2.5,
    Math.max(1, (typeof window !== "undefined" ? window.devicePixelRatio : 1) || 1),
  );
  canvas.width = Math.round(width * dpr);
  canvas.height = Math.round(height * dpr);
  canvas.style.blockSize = `${height}px`;
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, width, height };
}

function truncateTextToFit(ctx, text, maxWidth) {
  const str = String(text ?? "");
  if (ctx.measureText(str).width <= maxWidth) return str;
  const ell = "…";
  let lo = 0;
  let hi = str.length;
  while (lo < hi) {
    const mid = Math.ceil((lo + hi) / 2);
    if (ctx.measureText(str.slice(0, mid) + ell).width <= maxWidth) lo = mid;
    else hi = mid - 1;
  }
  return str.slice(0, Math.max(1, lo)) + ell;
}

/**
 * Plot logistic sigmoid calibration curve σ(z) for z in [-6, +6] and overlay live passages.
 */
export function renderSigmoidCalibrationCanvas(
  canvas,
  ranked = [],
  { title = "Logit → Sigmoid σ(z) Score Calibration" } = {},
) {
  if (!canvas) return;
  const tokens = readThemeTokens();
  const isNarrow = (canvas.getBoundingClientRect().width || 640) < 440;
  const { ctx, width, height } = setupHiDpiCanvas(canvas, isNarrow ? 210 : 225);

  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = tokens.bgRaised;
  ctx.fillRect(0, 0, width, height);

  const padL = 40;
  const padR = 16;
  const padT = 30;
  const padB = 30;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  const logits = ranked.map((r) => r.logit).filter(Number.isFinite);
  const minZ = Math.min(-5, ...(logits.length ? logits.map((z) => Math.floor(z) - 0.5) : [-5]));
  const maxZ = Math.max(5, ...(logits.length ? logits.map((z) => Math.ceil(z) + 0.5) : [5]));

  const xOf = (z) => padL + ((z - minZ) / Math.max(1, maxZ - minZ)) * plotW;
  const yOf = (p) => padT + (1 - p) * plotH;

  ctx.font = `600 11px ${tokens.fontMono}`;
  ctx.fillStyle = tokens.muted;
  ctx.textBaseline = "top";
  ctx.fillText(truncateTextToFit(ctx, title, width - 20), 10, 8);

  // Axes + decision boundary z = 0 (σ = 0.5)
  ctx.strokeStyle = tokens.border;
  ctx.lineWidth = 1;
  ctx.strokeRect(padL, padT, plotW, plotH);

  const x0 = xOf(0);
  const yHalf = yOf(0.5);
  ctx.setLineDash([4, 4]);
  ctx.beginPath();
  ctx.moveTo(x0, padT);
  ctx.lineTo(x0, padT + plotH);
  ctx.moveTo(padL, yHalf);
  ctx.lineTo(padL + plotW, yHalf);
  ctx.stroke();
  ctx.setLineDash([]);

  // Sigmoid curve
  ctx.strokeStyle = tokens.accent;
  ctx.lineWidth = 2.2;
  ctx.beginPath();
  const steps = 80;
  for (let i = 0; i <= steps; i++) {
    const z = minZ + (i / steps) * (maxZ - minZ);
    const x = xOf(z);
    const y = yOf(sigmoid(z));
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.stroke();

  // Y ticks
  ctx.font = `500 10px ${tokens.fontMono}`;
  ctx.fillStyle = tokens.muted;
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  [0, 0.5, 1].forEach((p) => {
    ctx.fillText(`${Math.round(p * 100)}%`, padL - 6, yOf(p));
  });

  // X ticks
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  [Math.round(minZ), 0, Math.round(maxZ)].forEach((z) => {
    ctx.fillText(`z=${z}`, xOf(z), padT + plotH + 8);
  });
  ctx.textAlign = "start";

  // Plot candidate dots
  ranked.forEach((r, idx) => {
    const cx = xOf(r.logit);
    const cy = yOf(r.prob);
    const col = idx === 0 ? tokens.good : r.logit >= 0 ? tokens.accent : tokens.warn;
    ctx.fillStyle = col;
    ctx.beginPath();
    ctx.arc(cx, cy, idx === 0 ? 6.5 : 5, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = tokens.bgRaised;
    ctx.lineWidth = 1.5;
    ctx.stroke();

    if (idx < 3) {
      ctx.font = `600 10px ${tokens.fontMono}`;
      ctx.fillStyle = col;
      ctx.textAlign = cx > padL + plotW * 0.72 ? "right" : "left";
      ctx.textBaseline = cy < padT + 22 ? "top" : "bottom";
      const dx = cx > padL + plotW * 0.72 ? -8 : 8;
      const dy = cy < padT + 22 ? 6 : -6;
      ctx.fillText(`#${r.rank}`, cx + dx, cy + dy);
    }
  });
  ctx.textAlign = "start";
}

/**
 * Plot live WASM cross-encoder latency across sequence lengths (128 -> 2,048+ tokens).
 */
export function renderTokenScalingCanvas(canvas, rows = []) {
  if (!canvas || !rows || !rows.length) return;
  const tokens = readThemeTokens();
  const { ctx, width, height } = setupHiDpiCanvas(canvas, 215);

  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = tokens.bgRaised;
  ctx.fillRect(0, 0, width, height);

  const padL = 14;
  const padR = 14;
  const padT = 28;
  const padB = 34;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  ctx.font = `600 11px ${tokens.fontMono}`;
  ctx.fillStyle = tokens.muted;
  ctx.textBaseline = "top";
  ctx.fillText(
    truncateTextToFit(ctx, "Live WASM pair latency across ALiBi context lengths (ms)", plotW),
    padL,
    8,
  );

  const maxMs = Math.max(50, ...rows.map((r) => r.ms || 0));
  const slotW = plotW / rows.length;
  const barW = Math.min(48, Math.max(18, slotW * 0.56));

  ctx.strokeStyle = tokens.border;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(padL, padT + plotH);
  ctx.lineTo(padL + plotW, padT + plotH);
  ctx.stroke();

  rows.forEach((row, idx) => {
    const cx = padL + slotW * (idx + 0.5);
    const bh = Math.max(4, ((row.ms || 0) / maxMs) * (plotH - 20));
    const bx = cx - barW / 2;
    const by = padT + plotH - bh;
    ctx.fillStyle = row.actualTokens > 512 ? tokens.good : tokens.accent;
    ctx.globalAlpha = 0.88;
    ctx.fillRect(bx, by, barW, bh);
    ctx.globalAlpha = 1;

    ctx.font = `600 10px ${tokens.fontMono}`;
    ctx.fillStyle = tokens.color;
    ctx.textAlign = "center";
    ctx.textBaseline = "bottom";
    ctx.fillText(`${row.ms}ms`, cx, by - 3);

    ctx.fillStyle = tokens.muted;
    ctx.textBaseline = "top";
    ctx.fillText(`${row.actualTokens}t`, cx, padT + plotH + 6);
  });
  ctx.textAlign = "start";
}

// ── 5. Main-Thread Yield, File Drop/Paste & Tracked Blob Downloads ───────────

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
 * Wire accessible full-hitbox file input, drag-and-drop (no stopPropagation + capture-phase
 * window cleanup), and window paste (checking e.defaultPrevented & editable targets).
 */
export function wireDocumentDropAndPaste({
  input,
  dropZone,
  allowedExts = [".txt", ".md", ".csv", ".json"],
  onFiles,
  onTextPaste = null,
  isLocked = () => false,
  onError = () => {},
}) {
  const clearHover = () => {
    dropZone?.classList.remove("is-dragover");
  };

  const isAllowedFile = (file) => {
    if (!allowedExts || !allowedExts.length) return true;
    const lower = String(file?.name || "").toLowerCase();
    return allowedExts.some((ext) => lower.endsWith(ext));
  };

  const dispatchFiles = async (files, source) => {
    if (!files.length) return;
    if (!isAllowedFile(files[0])) {
      onError(
        `Unsupported file "${files[0].name}". Accepted formats: ${allowedExts.join(", ")}.`,
      );
      return;
    }
    await onFiles(files, source);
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
      await dispatchFiles(files, "file");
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
      await dispatchFiles(files, "drop");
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
        await dispatchFiles(files, "paste");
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
