// Front-end controller & theme-aware HiDPI Canvas 2D renderers for DeBERTa-v3-Small Zero-Shot NLI:
//   - NliDebertaEngine: FIFO-serialized worker client, worker-identity guards, fatal teardown for
//     Retry recovery, coalesced load(), cancellable batch operations, and immediate-reject dispose()
//     with err.isDisposed = true so intentional user Release never flashes .status.err.
//   - MiniLmEmbeddingStageClient: lifecycle-safe FIFO client reusing ../minilm-embeddings/worker.js
//     (Xenova/all-MiniLM-L6-v2, 25 MB q8 WASM) with per-session category embedding cache and
//     independent worker termination on dispose().
//   - Pure DOM builders (DOM nodes only) + Canvas 2D charts reading ONLY public/styles.css tokens.
//   - yieldToMain() using scheduler.yield() with setTimeout(0) fallback (modern-web-guidance).
//   - Tracked ObjectURL download lifecycle (revokePendingDownloads on pagehide).

const NLI_WORKER_URL = new URL("./worker.js", import.meta.url);
const MINILM_WORKER_URL = new URL("../minilm-embeddings/worker.js", import.meta.url);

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
 * Lifecycle-safe FIFO client for models/nli-deberta-v3-small/worker.js.
 */
export class NliDebertaEngine {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = "wasm";
    this.classNames = ["contradiction", "entailment", "neutral"];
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
      ? this._workerFactory(NLI_WORKER_URL)
      : new Worker(NLI_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "DeBERTa-v3-Small worker failed to start or crashed"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("DeBERTa-v3-Small worker message deserialization failed"));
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
      if (Array.isArray(msg.classNames) && msg.classNames.length) {
        this.classNames = msg.classNames;
      }
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      for (const w of waiters) w.resolve(this);
      this._pumpQueue();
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
      const err = new Error(msg.message || "DeBERTa-v3-Small worker error");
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

  _enqueue(type, payload, onStep = null) {
    if (!this.worker || !this.ready) {
      return {
        jobId: 0,
        promise: Promise.reject(new Error("DeBERTa-v3-Small model is not initialised yet.")),
      };
    }
    const id = ++this._id;
    const msg = { type, id, payload };
    const promise = new Promise((resolve, reject) => {
      this._queue.push({ id, payload: msg, onStep, resolve, reject });
      this._pumpQueue();
    });
    return { jobId: id, promise };
  }

  classify(payload) {
    return this._enqueue("classify", payload).promise;
  }

  compareModes(payload) {
    return this._enqueue("compareModes", payload).promise;
  }

  compareTemplates(payload, onStep = null) {
    return this._enqueue("compareTemplates", payload, onStep);
  }

  scoreNliPairs(payload, onStep = null) {
    return this._enqueue("scoreNliPairs", payload, onStep);
  }

  bulkClassify(payload, onStep = null) {
    return this._enqueue("bulkClassify", payload, onStep);
  }

  cancelBatch(jobId) {
    if (!jobId) return;
    const qIdx = this._queue.findIndex((j) => j.id === jobId);
    if (qIdx >= 0) {
      const [removed] = this._queue.splice(qIdx, 1);
      removed.resolve({
        type: "result",
        mode: removed.payload.type,
        id: jobId,
        items: [],
        results: [],
        runs: [],
        cancelled: true,
        nanCount: 0,
        ms: 0,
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

  dispose(reason = "DeBERTa-v3-Small released from memory") {
    this._teardownWorker(makeDisposedError(reason), { sendDispose: true });
  }
}

/**
 * Lifecycle-safe FIFO client reusing ../minilm-embeddings/worker.js (Xenova/all-MiniLM-L6-v2).
 * Caches category embeddings per loaded worker instance so query switching runs in ~15-25 ms.
 */
export class MiniLmEmbeddingStageClient {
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
    this._taxonomyCacheKey = "";
    this._taxonomyEmbeddings = null;
  }

  _ensureWorker() {
    if (this.worker) return this.worker;
    const worker = this._workerFactory
      ? this._workerFactory(MINILM_WORKER_URL)
      : new Worker(MINILM_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "all-MiniLM-L6-v2 worker failed to start or crashed"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("all-MiniLM-L6-v2 worker message deserialization failed"));
    });

    this.worker = worker;
    return worker;
  }

  _teardownWorker(err) {
    this.ready = false;
    this._loading = false;
    this._taxonomyCacheKey = "";
    this._taxonomyEmbeddings = null;
    const w = this.worker;
    this.worker = null;
    if (w) {
      try {
        w.terminate();
      } catch {
        // Worker already terminated.
      }
    }
    const waiters = this._loadWaiters;
    this._loadWaiters = [];
    for (const item of waiters) item.reject(err);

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
      const err = new Error(msg.message || "all-MiniLM-L6-v2 worker error");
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

  embed(texts) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("all-MiniLM-L6-v2 model is not initialised yet."));
    }
    const id = ++this._id;
    const msg = { type: "run", id, texts };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload: msg, resolve, reject });
      this._pumpQueue();
    });
  }

  async embedTaxonomyCached(labels) {
    const key = labels.join("\u001f");
    if (this._taxonomyCacheKey === key && this._taxonomyEmbeddings) {
      return { embeddings: this._taxonomyEmbeddings, ms: 0, cached: true };
    }
    const res = await this.embed(labels);
    this._taxonomyCacheKey = key;
    this._taxonomyEmbeddings = res.embeddings;
    return { embeddings: res.embeddings, ms: res.ms, cached: false };
  }

  dispose(reason = "all-MiniLM-L6-v2 released from memory") {
    this._teardownWorker(makeDisposedError(reason));
  }
}

// ── Pure DOM helpers ────────────────────────────────────────────────────────

export function clearEl(node) {
  while (node && node.firstChild) node.removeChild(node.firstChild);
}

export function el(tag, attrs = null, ...children) {
  const node = document.createElement(tag);
  if (attrs) {
    for (const [k, v] of Object.entries(attrs)) {
      if (v == null || v === false) continue;
      if (k === "class") node.className = String(v);
      else if (k === "text") node.textContent = String(v);
      else if (k === "dataset" && typeof v === "object") {
        for (const [dk, dv] of Object.entries(v)) node.dataset[dk] = String(dv);
      } else if (k.startsWith("on") && typeof v === "function") {
        node.addEventListener(k.slice(2).toLowerCase(), v);
      } else if (v === true) {
        node.setAttribute(k, "");
      } else {
        node.setAttribute(k, String(v));
      }
    }
  }
  for (const child of children) {
    if (child == null || child === false) continue;
    if (typeof child === "string" || typeof child === "number") {
      node.appendChild(document.createTextNode(String(child)));
    } else {
      node.appendChild(child);
    }
  }
  return node;
}

// ── Tracked Blob downloads (clean revoke on pagehide) ───────────────────────

const pendingDownloadUrls = new Map();

export function triggerBlobDownload(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.style.display = "none";
  document.body.appendChild(a);
  a.click();
  a.remove();
  const timer = setTimeout(() => {
    URL.revokeObjectURL(url);
    pendingDownloadUrls.delete(url);
  }, 60_000);
  pendingDownloadUrls.set(url, timer);
}

export function revokePendingDownloads() {
  for (const [url, timer] of pendingDownloadUrls.entries()) {
    clearTimeout(timer);
    URL.revokeObjectURL(url);
  }
  pendingDownloadUrls.clear();
}

// ── Theme-aware HiDPI Canvas 2D charts (design tokens ONLY, zero raw hex) ───

function readThemeTokens() {
  const cs = getComputedStyle(document.documentElement);
  const get = (name) => cs.getPropertyValue(name).trim();
  return {
    bgRaised: get("--bg-raised"),
    bgSecondary: get("--bg-secondary"),
    border: get("--border"),
    borderStrong: get("--border-strong"),
    color: get("--color"),
    muted: get("--muted"),
    accent: get("--accent"),
    good: get("--good"),
    bad: get("--bad"),
    warn: get("--warn"),
    fontBody: get("--font-body") || "sans-serif",
    fontMono: get("--font-mono") || "monospace",
  };
}

function setupHiDpiCanvas(canvas, cssHeight) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const rect = canvas.getBoundingClientRect();
  const w = Math.max(240, Math.round(rect.width || canvas.clientWidth || 320));
  const h = Math.max(120, Math.round(cssHeight || rect.height || 180));
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}

function truncateText(ctx, text, maxWidth) {
  const s = String(text ?? "");
  if (ctx.measureText(s).width <= maxWidth) return s;
  let lo = 0;
  let hi = s.length;
  while (lo < hi) {
    const mid = Math.ceil((lo + hi) / 2);
    if (ctx.measureText(`${s.slice(0, mid)}…`).width <= maxWidth) lo = mid;
    else hi = mid - 1;
  }
  return `${s.slice(0, Math.max(1, lo))}…`;
}

/**
 * Draw horizontal score bars (Zero-Shot probabilities, routing distribution, or template shifts).
 */
export function drawScoreBarsChart(canvas, items, opts = {}) {
  if (!canvas) return;
  const t = readThemeTokens();
  const list = items || [];
  const rowH = 34;
  const padTop = 18;
  const padBot = opts.threshold != null ? 26 : 14;
  const desiredH = Math.max(150, padTop + Math.max(1, list.length) * rowH + padBot);
  canvas.style.blockSize = `${desiredH}px`;
  const { ctx, w, h } = setupHiDpiCanvas(canvas, desiredH);

  ctx.fillStyle = t.bgRaised;
  ctx.fillRect(0, 0, w, h);

  if (!list.length) {
    ctx.fillStyle = t.muted;
    ctx.font = `13px ${t.fontBody}`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(opts.emptyText || "Run inference to view live scores.", w / 2, h / 2);
    return;
  }

  const labelW = Math.min(185, Math.max(95, Math.round(w * 0.34)));
  const valW = 54;
  const padX = 12;
  const barX = padX + labelW + 8;
  const barW = Math.max(60, w - barX - valW - padX);

  list.forEach((item, idx) => {
    const y = padTop + idx * rowH;
    const score = Math.max(0, Math.min(1, Number(item.score) || 0));
    const fillW = Math.max(2, score * barW);

    ctx.fillStyle = t.color;
    ctx.font = `500 12px ${t.fontBody}`;
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    ctx.fillText(truncateText(ctx, item.label, labelW), barX - 8, y + 12);

    ctx.fillStyle = t.bgSecondary;
    ctx.fillRect(barX, y + 3, barW, 18);

    ctx.fillStyle = item.tone === "warn"
      ? t.warn
      : item.tone === "bad"
      ? t.bad
      : item.tone === "good" || idx === 0
      ? t.accent
      : t.borderStrong;
    ctx.fillRect(barX, y + 3, fillW, 18);

    ctx.fillStyle = t.color;
    ctx.font = `600 11.5px ${t.fontMono}`;
    ctx.textAlign = "left";
    ctx.fillText(item.valueText || `${(score * 100).toFixed(1)}%`, barX + barW + 8, y + 12);
  });

  if (opts.threshold != null && Number.isFinite(opts.threshold)) {
    const tx = barX + Math.max(0, Math.min(1, opts.threshold)) * barW;
    ctx.save();
    ctx.strokeStyle = t.warn;
    ctx.lineWidth = 1.5;
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    ctx.moveTo(tx, padTop - 4);
    ctx.lineTo(tx, h - padBot + 4);
    ctx.stroke();
    ctx.restore();

    ctx.fillStyle = t.warn;
    ctx.font = `600 10.5px ${t.fontMono}`;
    ctx.textAlign = tx > w - 80 ? "right" : "center";
    ctx.textBaseline = "bottom";
    ctx.fillText(`threshold ${(opts.threshold * 100).toFixed(0)}%`, tx, h - 5);
  }
}

/**
 * Draw side-by-side grouped horizontal bars comparing Single-Label Softmax vs Multi-Label Sigmoid.
 */
export function drawDualComparisonChart(canvas, labels, singleScores, multiScores) {
  if (!canvas) return;
  const t = readThemeTokens();
  const list = labels || [];
  const rowH = 44;
  const approxW = canvas.getBoundingClientRect().width || canvas.clientWidth || 320;
  const stackedLegend = approxW < 360;
  const padTop = stackedLegend ? 46 : 32;
  const padBot = 14;
  const desiredH = Math.max(180, padTop + Math.max(1, list.length) * rowH + padBot);
  canvas.style.blockSize = `${desiredH}px`;
  const { ctx, w, h } = setupHiDpiCanvas(canvas, desiredH);

  ctx.fillStyle = t.bgRaised;
  ctx.fillRect(0, 0, w, h);

  // Measure/wrap legend cleanly so 360px mobile never clips text.
  ctx.font = `600 11px ${t.fontMono}`;
  ctx.textBaseline = "middle";
  ctx.textAlign = "left";
  const legendItems = [
    { label: "Single-label softmax", color: t.accent },
    { label: "Multi-label sigmoid", color: t.good },
  ];
  let lx = 12;
  let ly = 14;
  for (const item of legendItems) {
    const itemW = 16 + ctx.measureText(item.label).width + 14;
    if (lx > 12 && lx + itemW > w - 8) {
      lx = 12;
      ly += 16;
    }
    ctx.fillStyle = item.color;
    ctx.fillRect(lx, ly - 5, 11, 10);
    ctx.fillStyle = t.color;
    ctx.fillText(truncateText(ctx, item.label, Math.max(80, w - lx - 24)), lx + 15, ly);
    lx += itemW;
  }

  if (!list.length) return;

  const singleMap = new Map((singleScores || []).map((s) => [s.label, s.score]));
  const multiMap = new Map((multiScores || []).map((s) => [s.label, s.score]));

  const labelW = Math.min(170, Math.max(90, Math.round(w * 0.32)));
  const valW = 54;
  const padX = 12;
  const barX = padX + labelW + 8;
  const barW = Math.max(60, w - barX - valW - padX);

  list.forEach((label, idx) => {
    const y = padTop + idx * rowH;
    const sVal = Math.max(0, Math.min(1, Number(singleMap.get(label)) || 0));
    const mVal = Math.max(0, Math.min(1, Number(multiMap.get(label)) || 0));

    ctx.fillStyle = t.color;
    ctx.font = `500 12px ${t.fontBody}`;
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    ctx.fillText(truncateText(ctx, label, labelW), barX - 8, y + 17);

    // Single-label bar
    ctx.fillStyle = t.bgSecondary;
    ctx.fillRect(barX, y + 4, barW, 12);
    ctx.fillStyle = t.accent;
    ctx.fillRect(barX, y + 4, Math.max(2, sVal * barW), 12);

    ctx.fillStyle = t.color;
    ctx.font = `600 10.5px ${t.fontMono}`;
    ctx.textAlign = "left";
    ctx.fillText(`${(sVal * 100).toFixed(1)}%`, barX + barW + 6, y + 10);

    // Multi-label bar
    ctx.fillStyle = t.bgSecondary;
    ctx.fillRect(barX, y + 20, barW, 12);
    ctx.fillStyle = t.good;
    ctx.fillRect(barX, y + 20, Math.max(2, mVal * barW), 12);

    ctx.fillStyle = t.good;
    ctx.fillText(`${(mVal * 100).toFixed(1)}%`, barX + barW + 6, y + 26);
  });
}

/**
 * Draw stacked 3-way NLI probability bars (Entailment / Neutral / Contradiction).
 */
export function drawNliTripletChart(canvas, rows) {
  if (!canvas) return;
  const t = readThemeTokens();
  const list = rows || [];
  const rowH = 34;
  const padTop = 32;
  const padBot = 14;
  const desiredH = Math.max(165, padTop + Math.max(1, list.length) * rowH + padBot);
  canvas.style.blockSize = `${desiredH}px`;
  const { ctx, w, h } = setupHiDpiCanvas(canvas, desiredH);

  ctx.fillStyle = t.bgRaised;
  ctx.fillRect(0, 0, w, h);

  // Legend
  ctx.font = `600 11px ${t.fontMono}`;
  ctx.textBaseline = "middle";
  ctx.textAlign = "left";
  const legendItems = [
    { label: "Entail", color: t.good },
    { label: "Neutral", color: t.warn },
    { label: "Contradict", color: t.bad },
  ];
  let lx = 14;
  for (const item of legendItems) {
    ctx.fillStyle = item.color;
    ctx.fillRect(lx, 10, 11, 10);
    ctx.fillStyle = t.color;
    ctx.fillText(item.label, lx + 15, 15);
    lx += ctx.measureText(item.label).width + 32;
  }

  if (!list.length) return;

  const labelW = Math.min(175, Math.max(90, Math.round(w * 0.34)));
  const valW = 68;
  const padX = 12;
  const barX = padX + labelW + 8;
  const barW = Math.max(60, w - barX - valW - padX);

  list.forEach((row, idx) => {
    const y = padTop + idx * rowH;
    const pEnt = Math.max(0, Math.min(1, Number(row.entailment) || 0));
    const pNeu = Math.max(0, Math.min(1, Number(row.neutral) || 0));
    const pCon = Math.max(0, Math.min(1, Number(row.contradiction) || 0));

    ctx.fillStyle = t.color;
    ctx.font = `500 12px ${t.fontBody}`;
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    ctx.fillText(truncateText(ctx, row.title || row.label, labelW), barX - 8, y + 12);

    const wEnt = pEnt * barW;
    const wNeu = pNeu * barW;
    const wCon = Math.max(0, barW - wEnt - wNeu);

    ctx.fillStyle = t.good;
    ctx.fillRect(barX, y + 3, wEnt, 18);
    ctx.fillStyle = t.warn;
    ctx.fillRect(barX + wEnt, y + 3, wNeu, 18);
    ctx.fillStyle = t.bad;
    ctx.fillRect(barX + wEnt + wNeu, y + 3, wCon, 18);

    ctx.fillStyle = row.verdict === "entailment" ? t.good : row.verdict === "contradiction" ? t.bad : t.warn;
    ctx.font = `600 10.5px ${t.fontMono}`;
    ctx.textAlign = "left";
    ctx.fillText(`${(row.verdict || "").slice(0, 6)} ${(Math.max(pEnt, pNeu, pCon) * 100).toFixed(0)}%`, barX + barW + 6, y + 12);
  });
}

/**
 * Draw Stage 1 MiniLM Cosine vs Stage 2 DeBERTa-v3 NLI comparison bars for multi-model route.
 */
export function drawRankComparisonChart(canvas, comparisonRows) {
  if (!canvas) return;
  const t = readThemeTokens();
  const list = comparisonRows || [];
  const rowH = 44;
  const approxW = canvas.getBoundingClientRect().width || canvas.clientWidth || 320;
  const stackedLegend = approxW < 360;
  const padTop = stackedLegend ? 46 : 32;
  const padBot = 14;
  const desiredH = Math.max(185, padTop + Math.max(1, list.length) * rowH + padBot);
  canvas.style.blockSize = `${desiredH}px`;
  const { ctx, w, h } = setupHiDpiCanvas(canvas, desiredH);

  ctx.fillStyle = t.bgRaised;
  ctx.fillRect(0, 0, w, h);

  ctx.font = `600 11px ${t.fontMono}`;
  ctx.textBaseline = "middle";
  ctx.textAlign = "left";
  const legendItems = [
    { label: "Stage 1 MiniLM cos", color: t.borderStrong },
    { label: "Stage 2 DeBERTa NLI", color: t.accent },
  ];
  let lx = 12;
  let ly = 14;
  for (const item of legendItems) {
    const itemW = 16 + ctx.measureText(item.label).width + 14;
    if (lx > 12 && lx + itemW > w - 8) {
      lx = 12;
      ly += 16;
    }
    ctx.fillStyle = item.color;
    ctx.fillRect(lx, ly - 5, 11, 10);
    ctx.fillStyle = t.color;
    ctx.fillText(truncateText(ctx, item.label, Math.max(80, w - lx - 24)), lx + 15, ly);
    lx += itemW;
  }

  if (!list.length) {
    ctx.fillStyle = t.muted;
    ctx.font = `13px ${t.fontBody}`;
    ctx.textAlign = "center";
    ctx.fillText("Run Stage 1 + Stage 2 to compare Cosine vs NLI ranks.", w / 2, h / 2);
    return;
  }

  const labelW = Math.min(185, Math.max(92, Math.round(w * 0.34)));
  const valW = 58;
  const padX = 12;
  const barX = padX + labelW + 8;
  const barW = Math.max(60, w - barX - valW - padX);

  list.forEach((row, idx) => {
    const y = padTop + idx * rowH;
    const cosClamped = Math.max(0, Math.min(1, Number(row.cosine) || 0));
    const nliScore = Math.max(0, Math.min(1, Number(row.nliScore) || 0));

    ctx.fillStyle = t.color;
    ctx.font = `500 11.5px ${t.fontBody}`;
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    ctx.fillText(truncateText(ctx, row.label, labelW), barX - 8, y + 17);

    // Stage 1 cosine bar
    ctx.fillStyle = t.bgSecondary;
    ctx.fillRect(barX, y + 4, barW, 12);
    ctx.fillStyle = t.borderStrong;
    ctx.fillRect(barX, y + 4, Math.max(2, cosClamped * barW), 12);

    ctx.fillStyle = t.muted;
    ctx.font = `600 10.5px ${t.fontMono}`;
    ctx.textAlign = "left";
    ctx.fillText(`#${row.embeddingRank} ${row.cosine.toFixed(2)}`, barX + barW + 6, y + 10);

    // Stage 2 NLI bar
    ctx.fillStyle = t.bgSecondary;
    ctx.fillRect(barX, y + 20, barW, 12);
    ctx.fillStyle = idx === 0 ? t.accent : t.good;
    ctx.fillRect(barX, y + 20, Math.max(2, nliScore * barW), 12);

    ctx.fillStyle = idx === 0 ? t.accent : t.good;
    ctx.fillText(`#${row.nliRank} ${(nliScore * 100).toFixed(0)}%`, barX + barW + 6, y + 26);
  });
}
