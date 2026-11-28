// Front-end controller & HiDPI Canvas 2D visualizations for NVIDIA Kumo Tabular Small routes:
//   - KumoEngine: strictly FIFO-serialized outbound queue, worker-identity guards,
//     error/messageerror + load-phase error teardown for Retry, coalesced load(), and
//     immediate-reject dispose() (tagged err.isDisposed = true so user Release never flashes .err).
//   - ZeroShotRiskStageClient: lifecycle-safe FIFO client reusing models/zero-shot-text/worker.js
//     (Xenova/nli-deberta-v3-xsmall, 70 MB q8 WASM, MIT) with zero weight duplication.
//   - Theme-aware HiDPI Canvas 2D renderers strictly reading public/styles.css CSS tokens
//     (ZERO raw hex literals, pure DOM builders only, collision-free labels at 360px mobile).
//   - yieldToMain() using scheduler.yield() with setTimeout(0) fallback (modern-web-guidance).
//   - Tracked ObjectURL download lifecycle (revokePendingDownloads on pagehide).

const KUMO_WORKER_URL = new URL("./worker.js", import.meta.url);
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
 * Lifecycle-safe client for Kumo Tabular Small worker.js.
 * Guarantees <= 1 in-flight request per worker via a FIFO outbound queue, ignores stale
 * response IDs, tears down dead/failed workers so Retry always spawns a fresh worker, and
 * rejects all queued/in-flight promises immediately on dispose().
 */
export class KumoEngine {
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
      ? this._workerFactory(KUMO_WORKER_URL)
      : new Worker(KUMO_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "Kumo Tabular worker failed to start or crashed"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("Kumo Tabular worker message deserialization failed"));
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
    this.worker.postMessage(job.payload, job.transfer || []);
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
        inputNames: msg.inputNames || ["x", "y_context", "categorical_mask"],
        outputNames: msg.outputNames || ["logits"],
        totalBytes: msg.totalBytes || 115813788,
      };
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      for (const w of waiters) w.resolve(this);
      this._pumpQueue();
    } else if (msg.type === "batchProgress") {
      if (msg.id != null && this._pending.has(msg.id)) {
        const job = this._pending.get(msg.id);
        job.onStep?.(msg);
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
      const err = new Error(msg.message || "Kumo Tabular worker error");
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

  /** Run a single-pass Kumo Tabular classification (FIFO-serialized). */
  classify(payload) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Kumo Tabular model is not initialised yet."));
    }
    const id = ++this._id;
    const msg = { type: "classify", id, payload };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload: msg, resolve, reject });
      this._pumpQueue();
    });
  }

  /** Run a single-pass 2D contour grid evaluation (FIFO-serialized). */
  contourGrid(payload) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Kumo Tabular model is not initialised yet."));
    }
    const id = ++this._id;
    const msg = { type: "contourGrid", id, payload };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload: msg, resolve, reject });
      this._pumpQueue();
    });
  }

  /**
   * Run baseline + leave-one-column-out feature ablation inside the worker (cancellable).
   * Returns { jobId, promise }.
   */
  ablate(payload, onStep = null) {
    if (!this.worker || !this.ready) {
      return {
        jobId: 0,
        promise: Promise.reject(new Error("Kumo Tabular model is not initialised yet.")),
      };
    }
    const id = ++this._id;
    const msg = { type: "ablate", id, payload };
    const promise = new Promise((resolve, reject) => {
      this._queue.push({ id, payload: msg, onStep, resolve, reject });
      this._pumpQueue();
    });
    return { jobId: id, promise };
  }

  cancelBatch(jobId) {
    if (!jobId) return;
    const qIdx = this._queue.findIndex((j) => j.id === jobId);
    if (qIdx >= 0) {
      const [removed] = this._queue.splice(qIdx, 1);
      removed.resolve({ type: "result", mode: "ablate", id: jobId, ranking: [], totalMs: 0, cancelled: true, device: this.device });
      return;
    }
    if (this.worker && this._inFlight === jobId) {
      try {
        this.worker.postMessage({ type: "cancel", id: jobId });
      } catch { /* ignore */ }
    }
  }

  /** Terminate the worker and immediately reject every queued and in-flight promise cleanly. */
  dispose(reason = "Kumo Tabular engine released from memory") {
    this._teardownWorker(makeDisposedError(reason), { sendDispose: true });
  }
}

/**
 * Lifecycle-safe Stage 2 client reusing models/zero-shot-text/worker.js
 * (Xenova/nli-deberta-v3-xsmall, 70 MB q8 WASM, MIT) with ZERO weight duplication.
 */
export class ZeroShotRiskStageClient {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = "wasm";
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

  classify(text, labels, multiLabel = true) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("DeBERTa-v3 Zero-Shot NLI model is not initialised yet."));
    }
    const id = ++this._id;
    const payload = {
      type: "run",
      id,
      text: String(text || ""),
      labels: [...labels],
      multiLabel: Boolean(multiLabel),
    };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, resolve, reject });
      this._pumpQueue();
    });
  }

  dispose(reason = "DeBERTa-v3 Zero-Shot NLI released from memory") {
    this._teardownWorker(makeDisposedError(reason));
  }
}

// ── Safe DOM builders & tracked Blob downloads (pure DOM nodes only) ──

export function clearEl(node) {
  while (node && node.firstChild) {
    node.removeChild(node.firstChild);
  }
}

export function el(tag, attrs = {}, children = []) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null || v === false) continue;
    if (k === "text") node.textContent = String(v);
    else if (k === "className") node.className = String(v);
    else if (k === "dataset" && typeof v === "object") {
      for (const [dk, dv] of Object.entries(v)) node.dataset[dk] = String(dv);
    } else if (v === true) node.setAttribute(k, "");
    else node.setAttribute(k, String(v));
  }
  for (const child of Array.isArray(children) ? children : [children]) {
    if (child == null) continue;
    node.appendChild(typeof child === "string" ? document.createTextNode(child) : child);
  }
  return node;
}

const activeDownloadUrls = new Set();

export function triggerBlobDownload(blob, filename) {
  const url = URL.createObjectURL(blob);
  activeDownloadUrls.add(url);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => {
    URL.revokeObjectURL(url);
    activeDownloadUrls.delete(url);
  }, 15000);
}

export function revokePendingDownloads() {
  for (const url of activeDownloadUrls) {
    try {
      URL.revokeObjectURL(url);
    } catch { /* ignore */ }
  }
  activeDownloadUrls.clear();
}

// ── Design-System Token Reader & RGB Resolver (ZERO raw hex literals!) ──

let colorProbeCtx = null;

function cssColorToRgb(colorStr) {
  if (!colorProbeCtx && typeof document !== "undefined") {
    const c = document.createElement("canvas");
    c.width = 1;
    c.height = 1;
    colorProbeCtx = c.getContext("2d", { willReadFrequently: true });
  }
  if (!colorProbeCtx) return [64, 80, 210];
  colorProbeCtx.clearRect(0, 0, 1, 1);
  colorProbeCtx.fillStyle = colorStr;
  colorProbeCtx.fillRect(0, 0, 1, 1);
  const d = colorProbeCtx.getImageData(0, 0, 1, 1).data;
  return [d[0], d[1], d[2]];
}

export function readThemeTokens() {
  const cs = getComputedStyle(document.documentElement);
  const get = (name, fallback) => cs.getPropertyValue(name).trim() || fallback;
  const dark = typeof window !== "undefined" &&
    window.matchMedia?.("(prefers-color-scheme: dark)")?.matches;
  const palette = [
    get("--accent", "hsl(243 79% 56%)"),
    get("--good", "hsl(140 67% 26%)"),
    get("--warn", "hsl(39 100% 27%)"),
    get("--bad", "hsl(4 76% 40%)"),
    dark ? "hsl(292 68% 72%)" : "hsl(292 56% 42%)",
    dark ? "hsl(186 72% 64%)" : "hsl(186 76% 32%)",
    dark ? "hsl(22 86% 68%)" : "hsl(22 82% 40%)",
    dark ? "hsl(84 62% 64%)" : "hsl(84 60% 30%)",
    dark ? "hsl(338 78% 72%)" : "hsl(338 70% 42%)",
    dark ? "hsl(206 76% 68%)" : "hsl(206 78% 36%)",
  ];
  return {
    dark,
    bg: get("--bg-raised", "Canvas"),
    bgSubtle: get("--bg-secondary", "Canvas"),
    fg: get("--color", "CanvasText"),
    muted: get("--muted", "GrayText"),
    border: get("--border", "GrayText"),
    borderStrong: get("--border-strong", "GrayText"),
    accent: palette[0],
    accentInk: get("--accent-ink", "Canvas"),
    good: palette[1],
    warn: palette[2],
    bad: palette[3],
    palette,
    fontMono: get("--font-mono", "ui-monospace, monospace"),
    fontBody: get("--font-body", "system-ui, sans-serif"),
  };
}

function setupHiDpiCanvas(canvas) {
  const rect = canvas.getBoundingClientRect();
  const cssW = Math.max(240, Math.round(rect.width || canvas.width || 640));
  const cssH = Math.max(120, Math.round(rect.height || canvas.height || 240));
  const dpr = Math.min(window.devicePixelRatio || 1, 2.5);
  const targetW = Math.round(cssW * dpr);
  const targetH = Math.round(cssH * dpr);
  if (canvas.width !== targetW || canvas.height !== targetH) {
    canvas.width = targetW;
    canvas.height = targetH;
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w: cssW, h: cssH };
}

function truncateText(ctx, text, maxW) {
  const s = String(text ?? "");
  if (ctx.measureText(s).width <= maxW) return s;
  let cut = s;
  while (cut.length > 2 && ctx.measureText(cut + "…").width > maxW) {
    cut = cut.slice(0, -1);
  }
  return cut + "…";
}

function fillRoundedRect(ctx, x, y, w, h, r) {
  const rad = Math.min(r, w / 2, h / 2);
  ctx.beginPath();
  ctx.moveTo(x + rad, y);
  ctx.arcTo(x + w, y, x + w, y + h, rad);
  ctx.arcTo(x + w, y + h, x, y + h, rad);
  ctx.arcTo(x, y + h, x, y, rad);
  ctx.arcTo(x, y, x + w, y, rad);
  ctx.closePath();
  ctx.fill();
}

/**
 * Draw horizontal class probability bars (Overview, Basics, Multi-model).
 * Collision-free down to 360px mobile viewports.
 */
export function drawProbabilityBarsChart(canvas, items = [], { highlightIndex = 0 } = {}) {
  const { ctx, w, h } = setupHiDpiCanvas(canvas);
  const t = readThemeTokens();

  ctx.fillStyle = t.bg;
  ctx.fillRect(0, 0, w, h);

  if (!items.length) {
    ctx.fillStyle = t.muted;
    ctx.font = `13px ${t.fontBody}`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText("Run Kumo Tabular to view live class probabilities.", w / 2, h / 2);
    return;
  }

  const narrow = w < 420;
  const padL = narrow ? 10 : 14;
  const padR = narrow ? 54 : 62;
  const padT = 14;
  const padB = 12;
  const labelW = narrow ? Math.min(108, Math.round(w * 0.34)) : Math.min(155, Math.round(w * 0.30));
  const barX = padL + labelW + 8;
  const barMaxW = Math.max(60, w - barX - padR);
  const rowH = Math.max(24, (h - padT - padB) / items.length);
  const barH = Math.min(18, Math.max(10, rowH - 12));

  for (let i = 0; i < items.length; i++) {
    const item = items[i];
    const score = Math.max(0, Math.min(1, Number(item.prob ?? item.score ?? 0)));
    const cy = padT + i * rowH + rowH / 2;
    const isTop = i === highlightIndex;

    ctx.font = `${isTop ? "600 " : ""}${narrow ? 11 : 12}px ${t.fontMono}`;
    ctx.fillStyle = isTop ? t.fg : t.muted;
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.fillText(truncateText(ctx, item.label, labelW), padL, cy);

    ctx.fillStyle = t.bgSubtle;
    fillRoundedRect(ctx, barX, cy - barH / 2, barMaxW, barH, 4);

    const fillW = Math.max(score > 0.002 ? 4 : 0, score * barMaxW);
    ctx.fillStyle = t.palette[item.colorIndex != null ? item.colorIndex % t.palette.length : i % t.palette.length];
    ctx.globalAlpha = isTop ? 0.94 : 0.62;
    if (fillW > 0) fillRoundedRect(ctx, barX, cy - barH / 2, fillW, barH, 4);
    ctx.globalAlpha = 1;

    ctx.font = `600 ${narrow ? 11 : 12}px ${t.fontMono}`;
    ctx.fillStyle = isTop ? t.fg : t.muted;
    ctx.textAlign = "right";
    ctx.fillText(`${(score * 100).toFixed(1)}%`, w - 10, cy);
  }
}

/**
 * Draw HiDPI Confusion Matrix heatmap with cell counts & row-normalized intensities.
 * Adapts axis label width cleanly at 360px mobile so labels never collide.
 */
export function drawConfusionMatrixChart(canvas, matrix = [], classes = []) {
  const { ctx, w, h } = setupHiDpiCanvas(canvas);
  const t = readThemeTokens();

  ctx.fillStyle = t.bg;
  ctx.fillRect(0, 0, w, h);

  const k = classes.length;
  if (!k || !matrix.length) {
    ctx.fillStyle = t.muted;
    ctx.font = `13px ${t.fontBody}`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText("Run holdout evaluation to plot the confusion matrix.", w / 2, h / 2);
    return;
  }

  const narrow = w < 420;
  const padL = narrow ? 74 : 108;
  const padT = narrow ? 44 : 50;
  const padR = 14;
  const padB = 22;
  const gridW = Math.max(120, w - padL - padR);
  const gridH = Math.max(100, h - padT - padB);
  const cellW = gridW / k;
  const cellH = gridH / k;

  // Axis titles
  ctx.fillStyle = t.muted;
  ctx.font = `600 ${narrow ? 10 : 11}px ${t.fontMono}`;
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  ctx.fillText("PREDICTED CLASS", padL + gridW / 2, 6);

  ctx.save();
  ctx.translate(10, padT + gridH / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  ctx.fillText("ACTUAL", 0, 0);
  ctx.restore();

  const goodRgb = cssColorToRgb(t.good);
  const badRgb = cssColorToRgb(t.bad);
  const bgRgb = cssColorToRgb(t.bgSubtle);

  for (let c = 0; c < k; c++) {
    const cx = padL + c * cellW + cellW / 2;
    ctx.fillStyle = t.fg;
    ctx.font = `${narrow ? 10 : 11}px ${t.fontMono}`;
    ctx.textAlign = "center";
    ctx.textBaseline = "bottom";
    ctx.fillText(truncateText(ctx, classes[c], Math.max(28, cellW - 6)), cx, padT - 6);
  }

  for (let r = 0; r < k; r++) {
    const row = matrix[r] || [];
    const rowSum = row.reduce((a, b) => a + b, 0) || 1;
    const cy = padT + r * cellH + cellH / 2;

    ctx.fillStyle = t.fg;
    ctx.font = `${narrow ? 10 : 11}px ${t.fontMono}`;
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    ctx.fillText(truncateText(ctx, classes[r], padL - 26), padL - 8, cy);

    for (let c = 0; c < k; c++) {
      const count = row[c] || 0;
      const frac = count / rowSum;
      const x = padL + c * cellW + 2;
      const y = padT + r * cellH + 2;
      const cw = Math.max(6, cellW - 4);
      const ch = Math.max(6, cellH - 4);

      const targetRgb = r === c ? goodRgb : badRgb;
      const alpha = count === 0 ? 0.04 : 0.14 + 0.62 * frac;
      const rr = Math.round(bgRgb[0] * (1 - alpha) + targetRgb[0] * alpha);
      const gg = Math.round(bgRgb[1] * (1 - alpha) + targetRgb[1] * alpha);
      const bb = Math.round(bgRgb[2] * (1 - alpha) + targetRgb[2] * alpha);

      ctx.fillStyle = `rgb(${rr} ${gg} ${bb})`;
      fillRoundedRect(ctx, x, y, cw, ch, 5);

      ctx.strokeStyle = t.border;
      ctx.lineWidth = 1;
      ctx.strokeRect(x, y, cw, ch);

      const lum = (0.299 * rr + 0.587 * gg + 0.114 * bb) / 255;
      ctx.fillStyle = lum > 0.52 ? "rgb(20 20 20)" : "rgb(245 245 245)";
      ctx.font = `700 ${narrow ? 11 : 13}px ${t.fontMono}`;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(String(count), x + cw / 2, y + ch / 2 - (ch >= 42 ? 7 : 0));

      if (ch >= 42) {
        ctx.font = `${narrow ? 9 : 10}px ${t.fontMono}`;
        ctx.globalAlpha = 0.85;
        ctx.fillText(`${Math.round(frac * 100)}%`, x + cw / 2, y + ch / 2 + 9);
        ctx.globalAlpha = 1;
      }
    }
  }
}

/**
 * Draw Context-Size Ablation Learning Curve (Accuracy % + Normalized Entropy vs Context Rows).
 */
export function drawLearningCurveChart(canvas, points = []) {
  const { ctx, w, h } = setupHiDpiCanvas(canvas);
  const t = readThemeTokens();

  ctx.fillStyle = t.bg;
  ctx.fillRect(0, 0, w, h);

  if (!points.length) {
    ctx.fillStyle = t.muted;
    ctx.font = `13px ${t.fontBody}`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText("Slide context size or run the 10 → 60 learning curve sweep.", w / 2, h / 2);
    return;
  }

  const narrow = w < 420;
  const padL = narrow ? 40 : 48;
  const padR = narrow ? 16 : 22;
  const padT = 22;
  const padB = 34;
  const plotW = Math.max(100, w - padL - padR);
  const plotH = Math.max(80, h - padT - padB);

  const sorted = [...points].sort((a, b) => a.contextCount - b.contextCount);
  const minX = Math.min(10, sorted[0].contextCount);
  const maxX = Math.max(60, sorted[sorted.length - 1].contextCount);
  const spanX = Math.max(1, maxX - minX);

  const xOf = (c) => padL + ((c - minX) / spanX) * plotW;
  const yOf = (frac) => padT + (1 - Math.max(0, Math.min(1, frac))) * plotH;

  // Horizontal grid lines (0%, 25%, 50%, 75%, 100%)
  ctx.strokeStyle = t.border;
  ctx.lineWidth = 1;
  ctx.font = `${narrow ? 10 : 11}px ${t.fontMono}`;
  ctx.fillStyle = t.muted;
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (const pct of [0, 0.25, 0.5, 0.75, 1]) {
    const y = yOf(pct);
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(padL + plotW, y);
    ctx.stroke();
    ctx.fillText(`${Math.round(pct * 100)}%`, padL - 6, y);
  }

  // X ticks (spaced cleanly to prevent overlap on 360px)
  const tickCount = narrow ? 4 : 6;
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  for (let i = 0; i < tickCount; i++) {
    const val = Math.round(minX + (i / (tickCount - 1)) * spanX);
    ctx.fillText(`${val}r`, xOf(val), padT + plotH + 8);
  }

  // Entropy uncertainty curve (dashed warn)
  if (sorted.length >= 2) {
    ctx.save();
    ctx.strokeStyle = t.warn;
    ctx.lineWidth = 2;
    ctx.setLineDash([5, 4]);
    ctx.beginPath();
    sorted.forEach((pt, idx) => {
      const x = xOf(pt.contextCount);
      const y = yOf(pt.meanEntropyNorm ?? 0);
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
    ctx.restore();
  }

  // Accuracy curve (solid accent)
  if (sorted.length >= 2) {
    ctx.strokeStyle = t.accent;
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    sorted.forEach((pt, idx) => {
      const x = xOf(pt.contextCount);
      const y = yOf(pt.accuracy ?? 0);
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
  }

  // Point markers
  for (const pt of sorted) {
    const x = xOf(pt.contextCount);
    const yAcc = yOf(pt.accuracy ?? 0);
    const yEnt = yOf(pt.meanEntropyNorm ?? 0);

    ctx.fillStyle = t.warn;
    ctx.beginPath();
    ctx.arc(x, yEnt, 3.5, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = t.accent;
    ctx.beginPath();
    ctx.arc(x, yAcc, 4.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = t.bg;
    ctx.lineWidth = 1.5;
    ctx.stroke();
  }

  // Legend top-left
  ctx.font = `600 ${narrow ? 10 : 11}px ${t.fontMono}`;
  ctx.textAlign = "left";
  ctx.textBaseline = "top";
  ctx.fillStyle = t.accent;
  ctx.fillText("● Accuracy", padL + 6, 5);
  ctx.fillStyle = t.warn;
  ctx.fillText("┄ Uncertainty (H/Hmax)", padL + (narrow ? 84 : 102), 5);
}

/**
 * Draw distinct colorblind-accessible point shapes (circle, square, triangle, diamond, cross).
 */
function drawClassMarker(ctx, x, y, classIdx, fill, stroke, radius = 6.5) {
  ctx.save();
  ctx.fillStyle = fill;
  ctx.strokeStyle = stroke;
  ctx.lineWidth = 2;
  ctx.beginPath();
  const shape = classIdx % 5;
  if (shape === 0) {
    ctx.arc(x, y, radius, 0, Math.PI * 2);
  } else if (shape === 1) {
    ctx.rect(x - radius * 0.85, y - radius * 0.85, radius * 1.7, radius * 1.7);
  } else if (shape === 2) {
    ctx.moveTo(x, y - radius * 1.15);
    ctx.lineTo(x + radius * 1.05, y + radius * 0.85);
    ctx.lineTo(x - radius * 1.05, y + radius * 0.85);
    ctx.closePath();
  } else if (shape === 3) {
    ctx.moveTo(x, y - radius * 1.15);
    ctx.lineTo(x + radius * 1.05, y);
    ctx.lineTo(x, y + radius * 1.15);
    ctx.lineTo(x - radius * 1.05, y);
    ctx.closePath();
  } else {
    const rOuter = radius * 1.15;
    const rInner = radius * 0.5;
    for (let i = 0; i < 10; i++) {
      const a = -Math.PI / 2 + (i * Math.PI) / 5;
      const r = i % 2 === 0 ? rOuter : rInner;
      const px = x + Math.cos(a) * r;
      const py = y + Math.sin(a) * r;
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.closePath();
  }
  ctx.fill();
  ctx.stroke();
  ctx.restore();
}

/**
 * Draw the live 2D Decision-Boundary Painter canvas (wild/).
 * NEVER relies on object-fit: contain — returns exact CSS coordinate mappers for zero-offset pointer painting.
 */
export function drawDecisionBoundaryCanvas(canvas, {
  points = [],
  classes = ["Class A", "Class B"],
  classIndices = null,
  gridSize = 0,
  probsFlat = null,
  predIndices = null,
  bounds = { minX: -1, maxX: 1, minY: -1, maxY: 1 },
  showEntropy = false,
  cursorCoord = null,
} = {}) {
  const { ctx, w, h } = setupHiDpiCanvas(canvas);
  const t = readThemeTokens();

  ctx.fillStyle = t.bg;
  ctx.fillRect(0, 0, w, h);

  const narrow = w < 420;
  const padL = narrow ? 32 : 40;
  const padR = 14;
  const padT = 14;
  const padB = 28;
  const plotW = Math.max(120, w - padL - padR);
  const plotH = Math.max(120, h - padT - padB);

  const toCanvas = (x1, x2) => ({
    x: padL + ((x1 - bounds.minX) / (bounds.maxX - bounds.minX)) * plotW,
    y: padT + ((bounds.maxY - x2) / (bounds.maxY - bounds.minY)) * plotH,
  });

  const toData = (cssX, cssY) => ({
    x1: bounds.minX + Math.max(0, Math.min(1, (cssX - padL) / plotW)) * (bounds.maxX - bounds.minX),
    x2: bounds.maxY - Math.max(0, Math.min(1, (cssY - padT) / plotH)) * (bounds.maxY - bounds.minY),
    inside: cssX >= padL && cssX <= padL + plotW && cssY >= padT && cssY <= padT + plotH,
  });

  // 1) Smooth bilinear-upscaled probability / entropy heatmap
  const k = classes.length;
  const resolvedIdx = (idx) => (Array.isArray(classIndices) && classIndices[idx] != null ? classIndices[idx] : idx);
  if (gridSize >= 4 && probsFlat && probsFlat.length >= gridSize * gridSize * k) {
    const off = document.createElement("canvas");
    off.width = gridSize;
    off.height = gridSize;
    const octx = off.getContext("2d");
    const img = octx.createImageData(gridSize, gridSize);
    const data = img.data;
    const classRgbs = classes.map((_, idx) => cssColorToRgb(t.palette[resolvedIdx(idx) % t.palette.length]));
    const bgRgb = cssColorToRgb(t.bg);
    const warnRgb = cssColorToRgb(t.warn);
    const maxH = Math.log2(Math.max(2, k));

    for (let gy = 0; gy < gridSize; gy++) {
      for (let gx = 0; gx < gridSize; gx++) {
        const idx = gy * gridSize + gx;
        const pBase = idx * k;
        let r = 0;
        let g = 0;
        let b = 0;

        if (showEntropy) {
          let ent = 0;
          for (let c = 0; c < k; c++) {
            const p = probsFlat[pBase + c];
            if (p > 1e-12) ent -= p * Math.log2(p);
          }
          const normH = Math.max(0, Math.min(1, ent / maxH));
          const mix = 0.08 + 0.78 * normH;
          r = bgRgb[0] * (1 - mix) + warnRgb[0] * mix;
          g = bgRgb[1] * (1 - mix) + warnRgb[1] * mix;
          b = bgRgb[2] * (1 - mix) + warnRgb[2] * mix;
        } else {
          // Probability-weighted color field blended gently over canvas background
          let topP = 0;
          for (let c = 0; c < k; c++) {
            const p = probsFlat[pBase + c];
            if (p > topP) topP = p;
            r += classRgbs[c][0] * p;
            g += classRgbs[c][1] * p;
            b += classRgbs[c][2] * p;
          }
          const strength = 0.22 + 0.34 * Math.max(0, Math.min(1, (topP - 1 / k) / (1 - 1 / k)));
          r = bgRgb[0] * (1 - strength) + r * strength;
          g = bgRgb[1] * (1 - strength) + g * strength;
          b = bgRgb[2] * (1 - strength) + b * strength;
        }

        const outIdx = idx * 4;
        data[outIdx] = Math.round(r);
        data[outIdx + 1] = Math.round(g);
        data[outIdx + 2] = Math.round(b);
        data[outIdx + 3] = 255;
      }
    }
    octx.putImageData(img, 0, 0);
    ctx.save();
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(off, padL, padT, plotW, plotH);
    ctx.restore();

    // 2) Crisp decision-boundary isoline segments where neighboring grid argmax classes differ
    if (predIndices && predIndices.length >= gridSize * gridSize) {
      const cellW = plotW / gridSize;
      const cellH = plotH / gridSize;
      ctx.save();
      ctx.strokeStyle = t.fg;
      ctx.globalAlpha = 0.42;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      for (let gy = 0; gy < gridSize; gy++) {
        for (let gx = 0; gx < gridSize; gx++) {
          const cur = predIndices[gy * gridSize + gx];
          if (gx + 1 < gridSize && predIndices[gy * gridSize + (gx + 1)] !== cur) {
            const x = padL + (gx + 1) * cellW;
            ctx.moveTo(x, padT + gy * cellH);
            ctx.lineTo(x, padT + (gy + 1) * cellH);
          }
          if (gy + 1 < gridSize && predIndices[(gy + 1) * gridSize + gx] !== cur) {
            const y = padT + (gy + 1) * cellH;
            ctx.moveTo(padL + gx * cellW, y);
            ctx.lineTo(padL + (gx + 1) * cellW, y);
          }
        }
      }
      ctx.stroke();
      ctx.restore();
    }
  } else {
    ctx.fillStyle = t.bgSubtle;
    ctx.fillRect(padL, padT, plotW, plotH);
  }

  // 3) Axes & light coordinate crosshairs
  ctx.strokeStyle = t.border;
  ctx.lineWidth = 1;
  ctx.strokeRect(padL, padT, plotW, plotH);
  const origin = toCanvas(0, 0);
  ctx.save();
  ctx.setLineDash([4, 4]);
  ctx.beginPath();
  ctx.moveTo(origin.x, padT);
  ctx.lineTo(origin.x, padT + plotH);
  ctx.moveTo(padL, origin.y);
  ctx.lineTo(padL + plotW, origin.y);
  ctx.stroke();
  ctx.restore();

  ctx.fillStyle = t.muted;
  ctx.font = `${narrow ? 10 : 11}px ${t.fontMono}`;
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  ctx.fillText("-1", padL, padT + plotH + 6);
  ctx.fillText("x₁ = 0", origin.x, padT + plotH + 6);
  ctx.fillText("+1", padL + plotW, padT + plotH + 6);

  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  ctx.fillText("+1", padL - 6, padT + 6);
  ctx.fillText("0", padL - 6, origin.y);
  ctx.fillText("-1", padL - 6, padT + plotH - 4);

  // 4) Painted labeled context points
  const classToIdx = new Map(classes.map((c, idx) => [c, resolvedIdx(idx)]));
  for (const pt of points) {
    const cIdx = classToIdx.get(pt.label) ?? 0;
    const pos = toCanvas(pt.x1, pt.x2);
    drawClassMarker(ctx, pos.x, pos.y, cIdx, t.palette[cIdx % t.palette.length], t.bg, narrow ? 5.8 : 6.8);
  }

  // 5) Optional keyboard cursor reticle for accessible point placement
  if (cursorCoord) {
    const pos = toCanvas(cursorCoord.x1, cursorCoord.x2);
    ctx.save();
    ctx.strokeStyle = t.fg;
    ctx.lineWidth = 1.75;
    ctx.beginPath();
    ctx.arc(pos.x, pos.y, 11, 0, Math.PI * 2);
    ctx.moveTo(pos.x - 15, pos.y);
    ctx.lineTo(pos.x + 15, pos.y);
    ctx.moveTo(pos.x, pos.y - 15);
    ctx.lineTo(pos.x, pos.y + 15);
    ctx.stroke();
    ctx.restore();
  }

  return { plotX: padL, plotY: padT, plotW, plotH, bounds, toData, toCanvas };
}

/**
 * Draw leave-one-column-out feature ablation bar chart (multi-model/).
 */
export function drawAblationBarsChart(canvas, ranking = []) {
  const { ctx, w, h } = setupHiDpiCanvas(canvas);
  const t = readThemeTokens();

  ctx.fillStyle = t.bg;
  ctx.fillRect(0, 0, w, h);

  if (!ranking.length) {
    ctx.fillStyle = t.muted;
    ctx.font = `13px ${t.fontBody}`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText("Run Stage 1 ablation to measure each feature's live impact.", w / 2, h / 2);
    return;
  }

  const rows = ranking.slice(0, 6);
  const maxVal = Math.max(0.05, ...rows.map((r) => r.tvDistance || 0));
  const narrow = w < 420;
  const padL = 10;
  const padR = narrow ? 58 : 72;
  const padT = 12;
  const padB = 10;
  const labelW = narrow ? Math.min(110, Math.round(w * 0.36)) : Math.min(150, Math.round(w * 0.34));
  const barX = padL + labelW + 8;
  const barMaxW = Math.max(54, w - barX - padR);
  const rowH = Math.max(24, (h - padT - padB) / rows.length);
  const barH = Math.min(16, Math.max(10, rowH - 12));

  for (let i = 0; i < rows.length; i++) {
    const r = rows[i];
    const cy = padT + i * rowH + rowH / 2;
    const frac = Math.max(0, Math.min(1, (r.tvDistance || 0) / maxVal));

    ctx.font = `${i === 0 ? "600 " : ""}${narrow ? 10.5 : 11.5}px ${t.fontMono}`;
    ctx.fillStyle = i === 0 ? t.fg : t.muted;
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.fillText(truncateText(ctx, r.column, labelW), padL, cy);

    ctx.fillStyle = t.bgSubtle;
    fillRoundedRect(ctx, barX, cy - barH / 2, barMaxW, barH, 4);

    ctx.fillStyle = r.flipped ? t.bad : i === 0 ? t.accent : t.warn;
    ctx.globalAlpha = i === 0 || r.flipped ? 0.92 : 0.68;
    const fillW = Math.max(frac > 0.005 ? 4 : 0, frac * barMaxW);
    if (fillW > 0) fillRoundedRect(ctx, barX, cy - barH / 2, fillW, barH, 4);
    ctx.globalAlpha = 1;

    ctx.font = `600 ${narrow ? 10.5 : 11.5}px ${t.fontMono}`;
    ctx.fillStyle = r.flipped ? t.bad : t.fg;
    ctx.textAlign = "right";
    ctx.fillText(`Δ${((r.tvDistance || 0) * 100).toFixed(1)}%${r.flipped ? "!" : ""}`, w - 8, cy);
  }
}

/**
 * Draw Stage 2 Zero-Shot NLI risk-posture bar chart (multi-model/).
 */
export function drawRiskBarsChart(canvas, scored = []) {
  const items = (scored || []).slice(0, 6).map((s, idx) => ({
    label: s.label,
    prob: s.score,
    colorIndex: idx === 0 ? 0 : idx,
  }));
  drawProbabilityBarsChart(canvas, items, { highlightIndex: 0 });
}
