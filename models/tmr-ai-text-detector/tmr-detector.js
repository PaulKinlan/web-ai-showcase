// Front-end lifecycle-safe Web Worker clients and DOM-only rendering helpers for
// TMR AI-Text Detector (125.86 MB q8 WASM) and Stage 2 Zero-Shot Register NLI (87.3 MB q8 WASM).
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
} from "./tmr-detector-core.mjs";

const TMR_WORKER_URL = new URL("./worker.js", import.meta.url);
const ZERO_SHOT_WORKER_URL = new URL("../zero-shot-text/worker.js", import.meta.url);

function makeDisposedError(message) {
  const err = new Error(message || "Model released from memory");
  err.isDisposed = true;
  return err;
}

export function isDisposedError(err) {
  return Boolean(err && err.isDisposed === true);
}

// ── 1. TMR AI-Text Detector Worker Client ────────────────────────────────────

export class TmrDetectorEngine {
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
      ? this._workerFactory(TMR_WORKER_URL)
      : new Worker(TMR_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "TMR AI-Text Detector worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("TMR AI-Text Detector worker sent an unreadable message"));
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
    } else if (msg.type === "result") {
      if (msg.id == null) return;
      const job = this._pending.get(msg.id);
      if (!job) return;
      this._pending.delete(msg.id);
      if (this._inFlight === msg.id) this._inFlight = null;
      job.resolve(msg);
      this._pumpQueue();
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "TMR AI-Text Detector worker error");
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

  /** Coalesced load() for TMR AI-Text Detector (125.86 MB WASM q8). */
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

  /** Run off-main-thread 2-class AI vs Human classification in strict FIFO order. */
  classify(text) {
    if (!this.worker || !this.ready) {
      return Promise.reject(
        new Error("TMR AI-Text Detector model is not initialised yet."),
      );
    }
    const id = ++this._id;
    const payload = { type: "classify", id, text: String(text ?? "") };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, resolve, reject });
      this._pumpQueue();
    });
  }

  /** Terminate the worker and immediately reject every queued/in-flight/load promise with isDisposed=true. */
  dispose(reason = "TMR AI-Text Detector released from memory") {
    this._teardownWorker(makeDisposedError(reason), { sendDispose: true });
  }
}

// ── 2. Reused Zero-Shot NLI Register Classifier (Multi-Model Stage 2) ────────

/**
 * Lifecycle-safe FIFO Stage 2 client reusing ../zero-shot-text/worker.js
 * (Xenova/nli-deberta-v3-xsmall, 87.3 MB q8 WASM, MIT) with zero weight duplication.
 */
export class ZeroShotRegisterClient {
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
      onFatal(new Error(e?.message || "Zero-Shot Register NLI worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("Zero-Shot Register NLI worker sent an unreadable message"));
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
      const err = new Error(msg.message || "Zero-Shot Register NLI worker error");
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

  /** Coalesced load() for Stage 2 DeBERTa-v3 NLI (87.3 MB WASM q8). */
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

  /** Run zero-shot NLI register scoring against custom candidate labels in FIFO order. */
  classify(text, labels, multiLabel = false) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Zero-Shot Register NLI model is not initialised yet."));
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
  dispose(reason = "Zero-Shot Register NLI released from memory") {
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

export function renderProbabilityBars(container, byLabel) {
  container.replaceChildren();
  for (const key of LABEL_ORDER) {
    const score = Number(byLabel?.[key] ?? 0);
    const pct = Math.max(0, Math.min(100, score * 100));
    const meta = LABEL_META[key];
    const row = el("div", { className: "tmr-bar-row" }, [
      el("span", { className: `tmr-bar-name ${meta.badgeClass}`, textContent: meta.label }),
      el("div", { className: "tmr-bar-track" }, [
        el("div", {
          className: `tmr-bar-fill ${meta.badgeClass}`,
          style: { inlineSize: `${pct.toFixed(1)}%` },
        }),
      ]),
      el("span", { className: "tmr-bar-val", textContent: `${pct.toFixed(1)}%` }),
    ]);
    container.append(row);
  }
}

/**
 * Render an accessible SVG scaling curve of P(AI) [0..100%] and Shannon Entropy [0..1 bit]
 * across cumulative word prefixes via createElementNS (ZERO innerHTML).
 */
export function renderScalingCurveSvg(container, pointsData) {
  container.replaceChildren();
  const list = Array.isArray(pointsData) ? pointsData : [];
  if (!list.length) {
    container.append(
      el("span", {
        className: "muted",
        textContent: "Run the prefix scaling curve to plot P(AI) and entropy vs word length.",
      }),
    );
    return;
  }

  const NS = "http://www.w3.org/2000/svg";
  const width = 640;
  const height = 148;
  const padL = 36;
  const padR = 24;
  const padT = 16;
  const padB = 26;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;
  const midY = padT + plotH * 0.5;

  const svg = document.createElementNS(NS, "svg");
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  svg.setAttribute("class", "tmr-curve-svg");
  svg.setAttribute("role", "img");
  svg.setAttribute(
    "aria-label",
    `Prefix scaling curve across ${list.length} cumulative word checkpoints`,
  );

  // 50% boundary dashed line
  const halfLine = document.createElementNS(NS, "line");
  halfLine.setAttribute("x1", String(padL));
  halfLine.setAttribute("x2", String(width - padR));
  halfLine.setAttribute("y1", String(midY));
  halfLine.setAttribute("y2", String(midY));
  halfLine.setAttribute("class", "tmr-curve-zero");
  svg.append(halfLine);

  const label50 = document.createElementNS(NS, "text");
  label50.setAttribute("x", String(padL - 6));
  label50.setAttribute("y", String(midY + 3));
  label50.setAttribute("text-anchor", "end");
  label50.setAttribute("class", "tmr-curve-axis");
  label50.textContent = "50%";
  svg.append(label50);

  const pts = list.map((row, idx) => {
    const x = list.length === 1 ? padL + plotW / 2 : padL + (idx / (list.length - 1)) * plotW;
    const pAi = Math.max(0, Math.min(1, Number(row.aiProb ?? 0)));
    const ent = Math.max(0, Math.min(1, Number(row.entropyBits ?? 0)));
    const yAi = padT + (1 - pAi) * plotH;
    const yEnt = padT + (1 - ent) * plotH;
    return { x, yAi, yEnt, pAi, ent, row };
  });

  if (pts.length >= 2) {
    const entLine = document.createElementNS(NS, "polyline");
    entLine.setAttribute(
      "points",
      pts.map((p) => `${p.x.toFixed(1)},${p.yEnt.toFixed(1)}`).join(" "),
    );
    entLine.setAttribute("class", "tmr-curve-entropy");
    svg.append(entLine);

    const aiLine = document.createElementNS(NS, "polyline");
    aiLine.setAttribute(
      "points",
      pts.map((p) => `${p.x.toFixed(1)},${p.yAi.toFixed(1)}`).join(" "),
    );
    aiLine.setAttribute("class", "tmr-curve-ai");
    svg.append(aiLine);
  }

  for (const pt of pts) {
    const xLbl = document.createElementNS(NS, "text");
    xLbl.setAttribute("x", pt.x.toFixed(1));
    xLbl.setAttribute("y", String(height - 6));
    xLbl.setAttribute("text-anchor", "middle");
    xLbl.setAttribute("class", "tmr-curve-axis");
    xLbl.textContent = pt.row.label;
    svg.append(xLbl);

    const dot = document.createElementNS(NS, "circle");
    dot.setAttribute("cx", pt.x.toFixed(1));
    dot.setAttribute("cy", pt.yAi.toFixed(1));
    dot.setAttribute("r", "4.5");
    dot.setAttribute("class", `tmr-curve-dot ${pt.pAi >= 0.5 ? "bad" : "good"}`);
    const title = document.createElementNS(NS, "title");
    title.textContent = `${pt.row.label}: P(AI) ${(pt.pAi * 100).toFixed(1)}%, entropy ${
      pt.ent.toFixed(3)
    } b`;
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

export async function copyToClipboard(text) {
  if (navigator.clipboard?.writeText) {
    await navigator.clipboard.writeText(String(text ?? ""));
    return;
  }
  const ta = document.createElement("textarea");
  ta.value = String(text ?? "");
  ta.setAttribute("readonly", "");
  ta.style.position = "fixed";
  ta.style.opacity = "0";
  document.body.append(ta);
  ta.select();
  const ok = document.execCommand("copy");
  ta.remove();
  if (!ok) throw new Error("Clipboard copy unavailable");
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
