// Front-end lifecycle-safe Web Worker clients and DOM-only rendering helpers for
// DistilBERT SST-2 English (67.58 MB q8 WASM) and Stage 2 DeBERTa-v3 Zero-Shot NLI (87.25 MB q8 WASM).
//
// Invariants:
//   - Strict outbound FIFO serialization (<= 1 in-flight op per worker) on both clients.
//   - Worker-identity guards so late messages from terminated workers never corrupt state.
//   - Fatal "error" / "messageerror" and load-phase error teardown so Retry spawns a fresh worker.
//   - Immediate-reject dispose() tagged with err.isDisposed = true so Release never flashes .status.err.
//   - ZERO HTML string injection (DOM-only element creation and SVG createElementNS).
//   - Tracked Blob URL cleanup on pagehide.

import {
  ID2LABEL,
  LABEL_META,
  LABEL_ORDER,
  STAGE2_DTYPE,
  STAGE2_SIZE_MB,
  WASM_DTYPE,
  WASM_SIZE_MB,
} from "./sst2-core.mjs";

const SST2_WORKER_URL = new URL("./worker.js", import.meta.url);
const ZERO_SHOT_WORKER_URL = new URL("../zero-shot-text/worker.js", import.meta.url);

function makeDisposedError(message) {
  const err = new Error(message || "Model released from memory");
  err.isDisposed = true;
  return err;
}

export function isDisposedError(err) {
  return Boolean(err && err.isDisposed === true);
}

// ── 1. DistilBERT SST-2 Worker Client ────────────────────────────────────────

export class DistilBertSst2Engine {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = "wasm";
    this.dtype = WASM_DTYPE;
    this.sizeMB = WASM_SIZE_MB;
    this.id2label = ID2LABEL;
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
      ? this._workerFactory(SST2_WORKER_URL)
      : new Worker(SST2_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "DistilBERT SST-2 worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("DistilBERT SST-2 worker sent an unreadable message"));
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
          // Worker already closing.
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
      this.dtype = msg.dtype || WASM_DTYPE;
      this.sizeMB = msg.sizeMB ?? WASM_SIZE_MB;
      if (msg.id2label) this.id2label = msg.id2label;

      const info = {
        device: this.device,
        dtype: this.dtype,
        sizeMB: this.sizeMB,
        id2label: this.id2label,
      };
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      for (const w of waiters) w.resolve(info);
      this._pumpQueue();
    } else if (msg.type === "result" || msg.type === "batchResult") {
      if (msg.id == null) return;
      const job = this._pending.get(msg.id);
      if (!job) return;
      this._pending.delete(msg.id);
      if (this._inFlight === msg.id) this._inFlight = null;
      job.resolve(msg);
      this._pumpQueue();
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "DistilBERT SST-2 worker error");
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

  /** Coalesced load() for DistilBERT SST-2 English (67.58 MB WASM q8). */
  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) {
      return Promise.resolve({
        device: this.device,
        dtype: this.dtype,
        sizeMB: this.sizeMB,
        id2label: this.id2label,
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

  /** Run off-main-thread binary SST-2 sentiment classification in FIFO order. */
  classify(text, { includeTokens = true, includeLogits = true } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(
        new Error("DistilBERT SST-2 model is not initialised yet."),
      );
    }
    const id = ++this._id;
    const payload = {
      type: "classify",
      id,
      text: String(text ?? ""),
      includeTokens: Boolean(includeTokens),
      includeLogits: Boolean(includeLogits),
    };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, resolve, reject });
      this._pumpQueue();
    });
  }

  /** Run off-main-thread batch classification in FIFO order inside the worker. */
  classifyBatch(items, { includeLogits = false, includeTokens = false } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(
        new Error("DistilBERT SST-2 model is not initialised yet."),
      );
    }
    const id = ++this._id;
    const payload = {
      type: "classifyBatch",
      id,
      items: Array.isArray(items) ? items : [],
      includeLogits: Boolean(includeLogits),
      includeTokens: Boolean(includeTokens),
    };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, resolve, reject });
      this._pumpQueue();
    });
  }

  /** Terminate the worker and immediately reject pending promises with isDisposed=true. */
  dispose(reason = "DistilBERT SST-2 released from memory") {
    this._teardownWorker(makeDisposedError(reason), { sendDispose: true });
  }
}

// ── 2. Reused Zero-Shot NLI Verification Client (Multi-Model Stage 2) ────────

/**
 * Lifecycle-safe FIFO Stage 2 client reusing ../zero-shot-text/worker.js
 * (Xenova/nli-deberta-v3-xsmall, 87.25 MB q8 WASM, MIT) for Neutrality & Entailment Verification.
 */
export class ZeroShotNliClient {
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
      onFatal(new Error(e?.message || "Zero-Shot NLI worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("Zero-Shot NLI worker sent an unreadable message"));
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

  /** Coalesced load() for Stage 2 DeBERTa-v3 NLI (87.25 MB WASM q8). */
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

  /** Run zero-shot NLI hypothesis scoring against custom candidate labels in FIFO order. */
  classify(text, labels, multiLabel = false) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Zero-Shot NLI model is not initialised yet."));
    }
    const id = ++this._id;
    const cleanLabels = (Array.isArray(labels) ? labels : []).map((l) => String(l).trim()).filter(
      Boolean,
    );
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

  /** Terminate the Stage 2 worker and immediately reject pending promises with isDisposed=true. */
  dispose(reason = "Zero-Shot NLI released from memory") {
    this._teardownWorker(makeDisposedError(reason));
  }
}

// ── 3. DOM-Only Rendering & File/Export Helpers ──────────────────────────────

export function el(tag, props = {}, children = []) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (v === undefined || v === null) continue;
    if (k === "className") node.className = String(v);
    else if (k === "textContent") node.textContent = String(v);
    else if (k === "dataset" && typeof v === "object") {
      for (const [dk, dv] of Object.entries(v)) node.dataset[dk] = String(dv);
    } else if (k === "style" && typeof v === "object") {
      Object.assign(node.style, v);
    } else if (k in node && k !== "list") {
      node[k] = v;
    } else {
      node.setAttribute(k, String(v));
    }
  }
  for (const ch of Array.isArray(children) ? children : [children]) {
    if (ch !== null && ch !== undefined) node.append(ch);
  }
  return node;
}

export function isEditableTarget(target) {
  if (!target || typeof target !== "object") return false;
  if (target.isContentEditable) return true;
  const tag = String(target.tagName || "").toUpperCase();
  return tag === "TEXTAREA" || tag === "INPUT" || tag === "SELECT";
}

export function renderProbabilityBars(container, byLabel) {
  container.replaceChildren();
  for (const key of LABEL_ORDER) {
    const score = Number(byLabel?.[key] ?? 0);
    const pct = Math.max(0, Math.min(100, score * 100));
    const meta = LABEL_META[key];
    const row = el("div", { className: "sst-bar-row" }, [
      el("span", { className: `sst-bar-name ${meta.badgeClass}`, textContent: meta.short }),
      el("div", { className: "sst-bar-track" }, [
        el("div", {
          className: `sst-bar-fill ${meta.badgeClass}`,
          style: { inlineSize: `${pct.toFixed(1)}%` },
        }),
      ]),
      el("span", { className: "sst-bar-val", textContent: `${pct.toFixed(1)}%` }),
    ]);
    container.append(row);
  }
}

export function renderTokenChips(container, pieces, totalCount = 0) {
  container.replaceChildren();
  const list = Array.isArray(pieces) ? pieces : [];
  if (!list.length) {
    container.append(
      el("span", {
        className: "muted",
        textContent: "Run inference to inspect uncased DistilBERT WordPiece tokens.",
      }),
    );
    return;
  }

  for (const p of list) {
    const cls = p.isSpecial
      ? "sst-tok special"
      : p.isUnknown
      ? "sst-tok unk"
      : p.isSubword
      ? "sst-tok sub"
      : "sst-tok";
    container.append(
      el("span", { className: cls, title: `Vocab ID ${p.id}` }, [
        el("span", { textContent: p.token }),
        el("span", { className: "sst-tok-id", textContent: `#${p.id}` }),
      ]),
    );
  }
  if (totalCount > list.length) {
    container.append(
      el("span", {
        className: "muted sst-mono",
        textContent: `+${totalCount - list.length} more tokens`,
      }),
    );
  }
}

/**
 * Render an accessible SVG sparkline of batch Net Polarity (-1 to +1) via createElementNS (ZERO innerHTML).
 */
export function renderSparklineSvg(container, rows) {
  container.replaceChildren();
  const list = Array.isArray(rows) ? rows : [];
  if (!list.length) {
    container.append(
      el("span", {
        className: "muted",
        textContent: "Run a batch to plot the binary polarity timeline.",
      }),
    );
    return;
  }

  const NS = "http://www.w3.org/2000/svg";
  const width = 640;
  const height = 110;
  const padX = 18;
  const padY = 14;
  const plotW = width - padX * 2;
  const plotH = height - padY * 2;
  const midY = padY + plotH / 2;

  const svg = document.createElementNS(NS, "svg");
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  svg.setAttribute("class", "sst-sparkline-svg");
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", `Net sentiment polarity sparkline across ${list.length} items`);

  const zeroLine = document.createElementNS(NS, "line");
  zeroLine.setAttribute("x1", String(padX));
  zeroLine.setAttribute("x2", String(width - padX));
  zeroLine.setAttribute("y1", String(midY));
  zeroLine.setAttribute("y2", String(midY));
  zeroLine.setAttribute("class", "sst-spark-zero");
  svg.append(zeroLine);

  const points = list.map((r, idx) => {
    const x = list.length === 1 ? width / 2 : padX + (idx / (list.length - 1)) * plotW;
    const net = Math.max(-1, Math.min(1, Number(r.netPolarity ?? 0)));
    const y = midY - net * (plotH / 2);
    return { x, y, net, row: r, idx };
  });

  if (points.length >= 2) {
    const poly = document.createElementNS(NS, "polyline");
    poly.setAttribute(
      "points",
      points.map((p) => `${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(" "),
    );
    poly.setAttribute("class", "sst-spark-line");
    svg.append(poly);
  }

  for (const pt of points) {
    const dot = document.createElementNS(NS, "circle");
    dot.setAttribute("cx", pt.x.toFixed(1));
    dot.setAttribute("cy", pt.y.toFixed(1));
    dot.setAttribute("r", "4.5");
    const cls = pt.row.lowMarginAmbiguous
      ? "warn"
      : pt.row.topLabel === "POSITIVE"
      ? "good"
      : "bad";
    dot.setAttribute("class", `sst-spark-dot ${cls}`);
    const title = document.createElementNS(NS, "title");
    title.textContent = `#${pt.idx + 1} (${pt.row.topLabel}, net ${(pt.net * 100).toFixed(1)} pts)`;
    dot.append(title);
    svg.append(dot);
  }

  container.append(svg);
}

export function yieldToMain() {
  if (typeof globalThis.scheduler?.yield === "function") {
    return globalThis.scheduler.yield();
  }
  return new Promise((resolve) => setTimeout(resolve, 0));
}

export function readTextFile(file) {
  return new Promise((resolve, reject) => {
    if (!file) {
      reject(new Error("No file selected"));
      return;
    }
    if (file.size > 4 * 1024 * 1024) {
      reject(new Error(`File ${file.name} exceeds 4 MB local browser text limit`));
      return;
    }
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result ?? ""));
    reader.onerror = () => reject(reader.error || new Error(`Failed to read ${file.name}`));
    reader.readAsText(file);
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
  a.style.display = "none";
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => {
    pendingBlobUrls.delete(url);
    URL.revokeObjectURL(url);
  }, 1500);
}

export function revokePendingDownloads() {
  for (const url of pendingBlobUrls) {
    URL.revokeObjectURL(url);
  }
  pendingBlobUrls.clear();
}
