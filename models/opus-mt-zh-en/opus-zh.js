// Front-end controller & HiDPI Canvas 2D helpers for Helsinki-NLP/opus-mt-zh-en (Xenova/opus-mt-zh-en):
//   - OpusZhEngine: strictly FIFO-serialized outbound queue, worker-identity guards, error/messageerror
//     and load-phase error teardown for Retry, coalesced load(), streaming + batch progress callbacks,
//     and immediate-reject dispose() (tagged err.isDisposed = true so user Release never flashes .err).
//   - PpOcrStageClient: lifecycle-safe FIFO client reusing models/pp-ocrv5-mobile/worker.js
//     (PaddlePaddle/PP-OCRv5_mobile_det_onnx + rec_onnx, 21.5 MB fp32 WASM, Apache-2.0) with zero
//     weight duplication and clean ImageBitmap transfer/cleanup.
//   - Theme-aware HiDPI Canvas 2D visualizations (strictly zero raw hex literals, pure DOM builders).
//   - yieldToMain() using scheduler.yield() with setTimeout(0) fallback (modern-web-guidance).
//   - Tracked ObjectURL download lifecycle (revokePendingDownloads on pagehide).

const OPUS_WORKER_URL = new URL("./worker.js", import.meta.url);
const PP_OCR_WORKER_URL = new URL("../pp-ocrv5-mobile/worker.js", import.meta.url);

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
 * Lifecycle-safe FIFO client for OPUS-MT ZH→EN worker.js.
 */
export class OpusZhEngine {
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
      onFatal(new Error(e?.message || "Opus-MT ZH→EN worker failed to start or crashed"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("Opus-MT ZH→EN worker message deserialization failed"));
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
        vocabSize: msg.vocabSize || 65001,
        maxLength: msg.maxLength || 512,
        encoderBytes: msg.encoderBytes || 52899742,
        decoderBytes: msg.decoderBytes || 60212804,
        totalBytes: msg.totalBytes || 113112546,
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
      const err = new Error(msg.message || "Opus-MT ZH→EN worker error");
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

  /** Translate Chinese text (optionally sentence-segmented, FIFO-serialized). */
  translate(payload, { onStream = null, onStep = null } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Opus-MT ZH→EN model is not initialised yet."));
    }
    const id = ++this._id;
    const msg = { type: "translate", id, payload };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload: msg, resolve, reject, onStream, onStep });
      this._pumpQueue();
    });
  }

  /** Compare Greedy (num_beams=1) vs Beam Search (num_beams=N) in-worker (FIFO-serialized). */
  compareBeams(payload) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Opus-MT ZH→EN model is not initialised yet."));
    }
    const id = ++this._id;
    const msg = { type: "compareBeams", id, payload };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload: msg, resolve, reject });
      this._pumpQueue();
    });
  }

  /** Translate an array of Chinese lines sequentially off-thread with step callbacks & cancel support. */
  translateBatch(payload, { onStep = null } = {}) {
    if (!this.worker || !this.ready) {
      return {
        jobId: 0,
        promise: Promise.reject(new Error("Opus-MT ZH→EN model is not initialised yet.")),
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
  dispose(reason = "Opus-MT ZH→EN released from memory") {
    this._teardownWorker(makeDisposedError(reason), { sendDispose: true });
  }
}

/**
 * Lifecycle-safe FIFO client reusing models/pp-ocrv5-mobile/worker.js (zero weight duplication).
 * Exact worker protocol:
 *   load    -> { type: "ready", device, dictSize }
 *   run     -> { type: "run", id, bitmap, opts } [bitmap transferred] -> { type: "result", id, lines, ... }
 *   dispose -> { type: "dispose" } -> { type: "disposed" }
 */
export class PpOcrStageClient {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = "wasm";
    this.dictSize = 18383;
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
      ? this._workerFactory(PP_OCR_WORKER_URL)
      : new Worker(PP_OCR_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "PP-OCRv5 Mobile worker failed to start or crashed"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("PP-OCRv5 Mobile worker message deserialization failed"));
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
    for (const q of queued) {
      try {
        q.bitmap?.close?.();
      } catch {
        // Ignore already-closed bitmap.
      }
      q.reject(err);
    }
  }

  _pumpQueue() {
    if (this._inFlight != null || !this._queue.length || !this.worker || !this.ready) return;
    const job = this._queue.shift();
    this._inFlight = job.id;
    this._pending.set(job.id, job);
    const bitmap = job.bitmap;
    const transfer = bitmap ? [bitmap] : [];
    job.bitmap = null;
    try {
      this.worker.postMessage({ type: "run", id: job.id, bitmap, opts: job.opts }, transfer);
    } catch (err) {
      this._pending.delete(job.id);
      if (this._inFlight === job.id) this._inFlight = null;
      try {
        bitmap?.close?.();
      } catch {
        // Ignore already-closed bitmap.
      }
      job.reject(err instanceof Error ? err : new Error(String(err)));
      this._pumpQueue();
    }
  }

  _onMessage(msg) {
    if (!msg || typeof msg !== "object") return;
    if (msg.type === "progress") {
      this.onProgress?.(msg.p);
    } else if (msg.type === "ready") {
      this.ready = true;
      this._loading = false;
      this.device = msg.device || "wasm";
      if (msg.dictSize) this.dictSize = msg.dictSize;
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      for (const w of waiters) w.resolve(this);
      this._pumpQueue();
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
      const err = new Error(msg.message || "PP-OCRv5 Mobile worker error");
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

  recognize(bitmap, opts = {}) {
    if (!this.worker || !this.ready) {
      try {
        bitmap?.close?.();
      } catch {
        // Ignore already-closed bitmap.
      }
      return Promise.reject(new Error("PP-OCRv5 Mobile is not initialised yet."));
    }
    const id = ++this._id;
    return new Promise((resolve, reject) => {
      this._queue.push({ id, bitmap, opts, resolve, reject });
      this._pumpQueue();
    });
  }

  dispose(reason = "PP-OCRv5 Mobile released from memory") {
    this._teardownWorker(makeDisposedError(reason), { sendDispose: true });
  }
}

// ── Tracked ObjectURL Downloads ──────────────────────────────────────────────

const pendingDownloadUrls = new Set();

export function revokePendingDownloads() {
  for (const url of pendingDownloadUrls) {
    try {
      URL.revokeObjectURL(url);
    } catch {
      // Ignore revoke errors.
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
  a.rel = "noopener";
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => {
    if (pendingDownloadUrls.has(url)) {
      URL.revokeObjectURL(url);
      pendingDownloadUrls.delete(url);
    }
  }, 5000);
}

if (typeof window !== "undefined") {
  window.addEventListener("pagehide", revokePendingDownloads);
}

// ── Theme-Aware CSS Token Reader (Zero Raw Hex) ──────────────────────────────

function readThemeTokens() {
  const cs = getComputedStyle(document.documentElement);
  const get = (name, fallback) => cs.getPropertyValue(name).trim() || fallback;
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
 * Pure DOM builder for SentencePiece token chips (zero innerHTML).
 */
export function renderTokenChips(container, tokens, { maxVisible = 64 } = {}) {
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
    chip.className = "zh-tok-chip";
    if (tok.piece === "</s>" || tok.piece === "<pad>" || tok.piece === "<unk>") {
      chip.classList.add("is-special");
    }
    const pieceSpan = document.createElement("span");
    pieceSpan.className = "zh-tok-piece";
    pieceSpan.textContent = tok.piece;

    const idSpan = document.createElement("span");
    idSpan.className = "zh-tok-id";
    idSpan.textContent = String(tok.id);

    chip.append(pieceSpan, idSpan);
    frag.append(chip);
  }
  if (tokens.length > maxVisible) {
    const more = document.createElement("span");
    more.className = "zh-tok-chip is-special";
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
      mark.className = "zh-diff-mark";
      mark.textContent = tok.text;
      frag.append(mark);
    } else {
      frag.append(document.createTextNode(tok.text));
    }
  }
  container.append(frag);
}

/**
 * HiDPI theme-aware bar chart comparing Greedy (num_beams=1) vs Beam Search latency & throughput.
 */
export function drawLatencyCompareCanvas(canvas, greedy, beam, beamWidth = 3) {
  if (!canvas) return;
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const cssW = Math.max(260, Math.round(canvas.clientWidth || canvas.width || 480));
  const cssH = Math.max(150, Math.round(canvas.clientHeight || canvas.height || 170));
  canvas.width = Math.round(cssW * dpr);
  canvas.height = Math.round(cssH * dpr);

  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  const t = readThemeTokens();

  ctx.fillStyle = t.bgRaised;
  ctx.fillRect(0, 0, cssW, cssH);

  const padL = 14;
  const padR = 14;
  const padT = 22;
  const barH = 26;
  const maxMs = Math.max(1, greedy?.ms || 0, beam?.ms || 0);
  const rows = [
    {
      label: `Greedy (num_beams=1) · ${greedy?.outTokens ?? 0} tok · ${greedy?.metrics?.tokensPerSec ?? 0} tok/s`,
      ms: greedy?.ms || 0,
      fill: t.good,
    },
    {
      label: `Beam Search (num_beams=${beamWidth}) · ${beam?.outTokens ?? 0} tok · ${beam?.metrics?.tokensPerSec ?? 0} tok/s`,
      ms: beam?.ms || 0,
      fill: t.accent,
    },
  ];

  const trackW = Math.max(80, cssW - padL - padR);
  rows.forEach((row, idx) => {
    const yBase = padT + idx * 66;
    ctx.fillStyle = t.color;
    ctx.font = `600 12px ${t.fontMono}`;
    ctx.textBaseline = "top";
    ctx.fillText(row.label, padL, yBase, trackW);

    const barY = yBase + 20;
    ctx.fillStyle = t.bgSecondary;
    ctx.fillRect(padL, barY, trackW, barH);
    ctx.strokeStyle = t.border;
    ctx.lineWidth = 1;
    ctx.strokeRect(padL + 0.5, barY + 0.5, trackW - 1, barH - 1);

    const fillW = Math.max(6, Math.round((row.ms / maxMs) * trackW));
    ctx.fillStyle = row.fill;
    ctx.fillRect(padL, barY, fillW, barH);

    const msText = `${Math.round(row.ms)} ms`;
    ctx.font = `700 12px ${t.fontMono}`;
    const textW = ctx.measureText(msText).width;
    const inside = fillW >= textW + 14;
    ctx.fillStyle = inside ? t.accentInk : t.color;
    ctx.textBaseline = "middle";
    ctx.fillText(msText, inside ? padL + fillW - textW - 8 : Math.min(padL + fillW + 8, cssW - textW - 8), barY + barH / 2);
  });
}

// ── Procedural High-Contrast Chinese OCR Cards (Zero Bundled Images, Zero Raw Hex) ──

/**
 * Render a crisp high-contrast Chinese sign / menu / parcel card onto an offscreen HTMLCanvasElement
 * so PP-OCRv5 Mobile (18,383-char CJK vocab) can detect and transcribe real Chinese text lines
 * reliably in both light and dark themes without bundling any unledgered raster image.
 */
export function renderChineseSignCanvas(presetId) {
  const c = document.createElement("canvas");
  const cjkFont = '"PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", "Noto Sans CJK SC", system-ui, sans-serif';

  if (presetId === "zh-teahouse-menu") {
    c.width = 720;
    c.height = 460;
    const ctx = c.getContext("2d");
    ctx.fillStyle = "rgb(252, 249, 242)";
    ctx.fillRect(0, 0, c.width, c.height);
    ctx.strokeStyle = "rgb(148, 52, 34)";
    ctx.lineWidth = 4;
    ctx.strokeRect(18, 18, c.width - 36, c.height - 36);

    ctx.fillStyle = "rgb(148, 52, 34)";
    ctx.fillRect(36, 36, c.width - 72, 74);
    ctx.fillStyle = "rgb(255, 255, 255)";
    ctx.font = `700 34px ${cjkFont}`;
    ctx.fillText("西湖茶馆精选菜单", 62, 85);

    ctx.fillStyle = "rgb(24, 24, 24)";
    ctx.font = `600 32px ${cjkFont}`;
    ctx.fillText("明前龙井绿茶 三十八元", 62, 178);
    ctx.fillText("招牌红烧牛肉面 四十五元", 62, 252);
    ctx.fillText("鲜肉小笼包一笼 二十八元", 62, 326);

    ctx.fillStyle = "rgb(66, 56, 46)";
    ctx.font = `600 28px ${cjkFont}`;
    ctx.fillText("欢迎光临 请扫码点餐", 62, 398);
    return c;
  }

  if (presetId === "zh-parcel-receipt") {
    c.width = 720;
    c.height = 460;
    const ctx = c.getContext("2d");
    ctx.fillStyle = "rgb(255, 255, 255)";
    ctx.fillRect(0, 0, c.width, c.height);
    ctx.strokeStyle = "rgb(36, 39, 46)";
    ctx.lineWidth = 3;
    ctx.strokeRect(18, 18, c.width - 36, c.height - 36);

    ctx.fillStyle = "rgb(24, 26, 32)";
    ctx.font = `700 34px ${cjkFont}`;
    ctx.fillText("国内快递电子运单", 54, 84);

    ctx.strokeStyle = "rgb(160, 164, 172)";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(48, 108);
    ctx.lineTo(c.width - 48, 108);
    ctx.stroke();

    ctx.fillStyle = "rgb(24, 26, 32)";
    ctx.font = `600 30px ${cjkFont}`;
    ctx.fillText("收件人：北京市海淀区中关村", 54, 176);
    ctx.fillText("物品名称：无线机械键盘一套", 54, 250);
    ctx.fillText("配送方式：次日达冷链保护", 54, 324);

    ctx.fillStyle = "rgb(38, 48, 138)";
    ctx.font = `700 30px ${cjkFont}`;
    ctx.fillText("实付金额：人民币二百九十九元", 54, 398);
    return c;
  }

  // Default: zh-metro-sign
  c.width = 720;
  c.height = 460;
  const ctx = c.getContext("2d");
  ctx.fillStyle = "rgb(246, 248, 252)";
  ctx.fillRect(0, 0, c.width, c.height);

  ctx.fillStyle = "rgb(28, 44, 102)";
  ctx.fillRect(24, 24, c.width - 48, 86);
  ctx.fillStyle = "rgb(255, 255, 255)";
  ctx.font = `700 36px ${cjkFont}`;
  ctx.fillText("北京南站 高铁候车室", 56, 80);

  ctx.fillStyle = "rgb(20, 24, 34)";
  ctx.font = `700 32px ${cjkFont}`;
  ctx.fillText("前方右转进入二号检票口", 56, 176);
  ctx.fillText("请保管好您的随身行李物品", 56, 252);
  ctx.fillText("地铁换乘通道位于地下一层", 56, 328);

  ctx.fillStyle = "rgb(42, 54, 140)";
  ctx.font = `600 28px ${cjkFont}`;
  ctx.fillText("每日营业时间 上午六点至晚上十一点", 56, 404);
  return c;
}

/**
 * Paint the source image/card + Stage 1 PP-OCRv5 bounding quads + Stage 2 translated English overlays.
 * Uses CSS design tokens strictly (zero raw hex literals).
 */
export function drawOcrTranslationOverlay(canvas, sourceDrawable, items = [], { mode = "overlay" } = {}) {
  if (!canvas || !sourceDrawable) return;
  const srcW = Number(sourceDrawable.naturalWidth || sourceDrawable.width || 0);
  const srcH = Number(sourceDrawable.naturalHeight || sourceDrawable.height || 0);
  if (!Number.isFinite(srcW) || !Number.isFinite(srcH) || srcW <= 0 || srcH <= 0) return;
  const maxW = 760;
  const scale = Math.min(1, maxW / srcW);
  const outW = Math.max(1, Math.round(srcW * scale));
  const outH = Math.max(1, Math.round(srcH * scale));
  canvas.width = outW;
  canvas.height = outH;

  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, outW, outH);
  ctx.drawImage(sourceDrawable, 0, 0, outW, outH);

  if (!Array.isArray(items) || items.length === 0) return;

  const t = readThemeTokens();
  for (let i = 0; i < items.length; i++) {
    const it = items[i];
    const pts = it.points;
    const box = it.box;
    if (!box) continue;

    const x0 = box.x0 * scale;
    const y0 = box.y0 * scale;
    const x1 = box.x1 * scale;
    const y1 = box.y1 * scale;
    const bw = Math.max(24, x1 - x0);
    const bh = Math.max(18, y1 - y0);

    // Draw Stage 1 OCR polygon
    ctx.save();
    ctx.strokeStyle = t.accent;
    ctx.lineWidth = 2;
    if (Array.isArray(pts) && pts.length === 4) {
      ctx.beginPath();
      ctx.moveTo(pts[0].x * scale, pts[0].y * scale);
      for (let k = 1; k < 4; k++) ctx.lineTo(pts[k].x * scale, pts[k].y * scale);
      ctx.closePath();
      ctx.stroke();
    } else {
      ctx.strokeRect(x0, y0, bw, bh);
    }

    const label = String(it.translation || "").trim();
    if (mode === "overlay" && label) {
      // Paint clean translated English banner over the detected line box
      ctx.fillStyle = t.bgRaised;
      ctx.globalAlpha = 0.94;
      ctx.fillRect(x0, y0, Math.min(outW - x0 - 4, Math.max(bw, 160)), Math.max(bh, 26));
      ctx.globalAlpha = 1;
      ctx.strokeStyle = t.accent;
      ctx.lineWidth = 1.5;
      ctx.strokeRect(x0, y0, Math.min(outW - x0 - 4, Math.max(bw, 160)), Math.max(bh, 26));

      const boxW = Math.min(outW - x0 - 4, Math.max(bw, 160));
      const boxH = Math.max(bh, 26);
      const fontSize = Math.max(11, Math.min(18, Math.round(boxH * 0.56)));
      ctx.font = `600 ${fontSize}px ${t.fontBody}`;
      ctx.fillStyle = t.color;
      ctx.textBaseline = "middle";
      ctx.fillText(label, x0 + 6, y0 + boxH / 2, Math.max(30, boxW - 12));
    } else if (mode === "bilingual" && label) {
      // Paint compact English translation pill anchored just below or above the Chinese box
      const fontSize = 12;
      ctx.font = `600 ${fontSize}px ${t.fontBody}`;
      const pillW = Math.min(outW - 12, ctx.measureText(label).width + 18);
      const pillH = 22;
      const px = Math.max(6, Math.min(x0, outW - pillW - 6));
      const py = y1 + pillH + 4 <= outH ? y1 + 3 : Math.max(4, y0 - pillH - 3);
      ctx.fillStyle = t.accent;
      ctx.fillRect(px, py, pillW, pillH);
      ctx.fillStyle = t.accentInk;
      ctx.textBaseline = "middle";
      ctx.fillText(label, px + 9, py + pillH / 2, pillW - 18);
    } else {
      // Boxes only: draw small line index badge
      const badge = `#${i + 1}`;
      ctx.font = `700 11px ${t.fontMono}`;
      const tw = ctx.measureText(badge).width + 10;
      ctx.fillStyle = t.accent;
      ctx.fillRect(x0, Math.max(0, y0 - 18), tw, 18);
      ctx.fillStyle = t.accentInk;
      ctx.textBaseline = "middle";
      ctx.fillText(badge, x0 + 5, Math.max(9, y0 - 9));
    }
    ctx.restore();
  }
}
