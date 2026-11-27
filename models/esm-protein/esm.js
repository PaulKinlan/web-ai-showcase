// Front-end helpers for the ESM-2 protein pages: lifecycle-safe worker clients (8M + 35M),
// sequence sanitization, safe DOM residue-track rendering, and shared token-only styles.
// All inference lives in Web Workers (off the main thread).

const WORKER_8M_URL = new URL("./worker.js", import.meta.url);
const WORKER_35M_URL = new URL("../protein-mutation-oracle/worker.js", import.meta.url);

export class EsmEngine {
  constructor({ workerUrl = WORKER_8M_URL } = {}) {
    this._workerUrl = workerUrl;
    this.worker = null;
    this.ready = false;
    this._loadWaiters = [];
    this._pending = new Map();
    this._id = 0;
    this.onProgress = null;
    this.device = "wasm";
  }

  _ensureWorker() {
    if (this.worker) return this.worker;
    const worker = new Worker(this._workerUrl, { type: "module" });
    this.worker = worker;
    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      if (this.worker !== worker) return;
      this._terminateAndReject(new Error(e?.message || "ESM-2 worker failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      if (this.worker !== worker) return;
      this._terminateAndReject(new Error("ESM-2 worker message deserialization failed"));
    });
    return worker;
  }

  _terminateAndReject(err) {
    const w = this.worker;
    this.worker = null;
    this.ready = false;
    try {
      w?.terminate();
    } catch { /* ignore */ }
    const waiters = this._loadWaiters;
    this._loadWaiters = [];
    for (const waiter of waiters) waiter.reject(err);
    const pending = [...this._pending.values()];
    this._pending.clear();
    for (const req of pending) req.reject(err);
  }

  _onMessage(msg) {
    if (!msg || typeof msg !== "object") return;
    if (msg.type === "progress") {
      if (!this.ready) this.onProgress?.(msg.p);
    } else if (msg.type === "scanProgress") {
      const req = this._pending.get(msg.id);
      req?.onProgress?.(msg);
    } else if (msg.type === "ready") {
      this.ready = true;
      this.device = msg.device || "wasm";
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      for (const waiter of waiters) waiter.resolve(this.device);
    } else if (
      msg.type === "predict" ||
      msg.type === "scan" ||
      msg.type === "scanMatrix"
    ) {
      const req = this._pending.get(msg.id);
      if (req) {
        this._pending.delete(msg.id);
        req.resolve(msg);
      }
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "ESM-2 worker error");
      if (msg.id != null && this._pending.has(msg.id)) {
        const req = this._pending.get(msg.id);
        this._pending.delete(msg.id);
        req.reject(err);
      } else if (!this.ready || this._loadWaiters.length > 0) {
        this._terminateAndReject(err);
      }
    }
  }

  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) return Promise.resolve(this.device);
    const worker = this._ensureWorker();
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (this._loadWaiters.length === 1) {
        worker.postMessage({ type: "load" });
      }
    });
  }

  /** Mask residue `pos` → { pos, truth, top:[{aa,prob,logProb}], probs, logProbs, device, ms }. */
  predict(seq, pos, topK = 6, { insertMask = false } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("ESM-2 8M model is not loaded"));
    }
    const maxPos = insertMask ? seq?.length : (seq?.length ?? 0) - 1;
    if (!seq || !Number.isInteger(pos) || pos < 0 || pos > maxPos) {
      return Promise.reject(new Error("Invalid sequence or residue position"));
    }
    const id = ++this._id;
    return new Promise((resolve, reject) => {
      this._pending.set(id, { resolve, reject });
      this.worker.postMessage({ type: "predict", id, seq, pos, topK, insertMask });
    });
  }

  /** Per-residue conservation (masked-marginal prob of the true residue) → { conf:number[], ms }. */
  scan(seq, onScanProgress = null) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("ESM-2 8M model is not loaded"));
    }
    const id = ++this._id;
    return new Promise((resolve, reject) => {
      this._pending.set(id, { resolve, reject, onProgress: onScanProgress });
      this.worker.postMessage({ type: "scan", id, seq });
    });
  }

  /** Windowed DMS scan over [start, end) → { start, end, rows:[{pos,wt,probs,logProbs}], ms }. */
  scanMatrix(seq, start = 0, end = seq.length, onScanProgress = null) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("ESM-2 8M model is not loaded"));
    }
    const id = ++this._id;
    return new Promise((resolve, reject) => {
      this._pending.set(id, { resolve, reject, onProgress: onScanProgress });
      this.worker.postMessage({ type: "scanMatrix", id, seq, start, end });
    });
  }

  /** Terminate the worker and immediately reject all in-flight promises cleanly. */
  dispose(reason = "ESM-2 8M engine disposed") {
    this._terminateAndReject(new Error(reason));
  }
}

/**
 * Lifecycle-safe client for Stage 2 (`models/protein-mutation-oracle/worker.js`, Xenova/esm2_t12_35M_UR50D).
 * Reuses the existing 35M ESM-2 worker with zero weight duplication, strict client-side scan
 * serialization (so ONNX Session.run never overlaps), and clean worker respawn on error/Retry.
 */
export class Esm35mEngine {
  constructor({ workerUrl = WORKER_35M_URL } = {}) {
    this._workerUrl = workerUrl;
    this.worker = null;
    this.ready = false;
    this._loadWaiters = [];
    this._pending = new Map();
    this._scanQueue = [];
    this._scanInFlight = false;
    this._id = 0;
    this.onProgress = null;
    this.device = "wasm";
  }

  _ensureWorker() {
    if (this.worker) return this.worker;
    const worker = new Worker(this._workerUrl, { type: "module" });
    this.worker = worker;
    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      if (this.worker !== worker) return;
      this._terminateAndReject(new Error(e?.message || "ESM-2 35M worker failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      if (this.worker !== worker) return;
      this._terminateAndReject(new Error("ESM-2 35M worker message deserialization failed"));
    });
    return worker;
  }

  _terminateAndReject(err) {
    const w = this.worker;
    this.worker = null;
    this.ready = false;
    this._scanInFlight = false;
    try {
      w?.terminate();
    } catch { /* ignore */ }
    const waiters = this._loadWaiters;
    this._loadWaiters = [];
    for (const waiter of waiters) waiter.reject(err);
    const pending = [...this._pending.values()];
    this._pending.clear();
    for (const req of pending) req.reject(err);
    const queued = this._scanQueue;
    this._scanQueue = [];
    for (const item of queued) item.reject(err);
  }

  _drainScanQueue() {
    if (this._scanInFlight || !this._scanQueue.length || !this.worker || !this.ready) return;
    const next = this._scanQueue.shift();
    this._scanInFlight = true;
    const id = ++this._id;
    this._pending.set(id, { resolve: next.resolve, reject: next.reject });
    this.worker.postMessage({ type: "scan", id, seq: next.seq, pos: next.pos });
  }

  _onMessage(msg) {
    if (!msg || typeof msg !== "object") return;
    if (msg.type === "progress") {
      if (!this.ready) this.onProgress?.(msg.p);
    } else if (msg.type === "ready") {
      this.ready = true;
      this.device = msg.device || "wasm";
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      for (const waiter of waiters) waiter.resolve(this.device);
      this._drainScanQueue();
    } else if (msg.type === "result") {
      const req = this._pending.get(msg.id);
      if (req) {
        this._pending.delete(msg.id);
        this._scanInFlight = false;
        req.resolve(msg);
        this._drainScanQueue();
      }
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "ESM-2 35M worker error");
      if (msg.id != null && this._pending.has(msg.id)) {
        const req = this._pending.get(msg.id);
        this._pending.delete(msg.id);
        this._scanInFlight = false;
        req.reject(err);
        this._drainScanQueue();
      } else if (!this.ready || this._loadWaiters.length > 0) {
        this._terminateAndReject(err);
      }
    }
  }

  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) return Promise.resolve(this.device);
    const worker = this._ensureWorker();
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (this._loadWaiters.length === 1) {
        worker.postMessage({ type: "load" });
      }
    });
  }

  /** Mask position `pos` in pure 20-AA sequence `seq` → { pos, wtAA, probs, ms, device }. */
  scan(seq, pos) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("ESM-2 35M model is not loaded"));
    }
    if (!seq || !Number.isInteger(pos) || pos < 0 || pos >= seq.length) {
      return Promise.reject(new Error("Invalid sequence or residue position"));
    }
    return new Promise((resolve, reject) => {
      this._scanQueue.push({ seq, pos, resolve, reject });
      this._drainScanQueue();
    });
  }

  /** Terminate the Stage 2 worker and immediately reject all in-flight and queued promises cleanly. */
  dispose(reason = "ESM-2 35M engine disposed") {
    this._terminateAndReject(new Error(reason));
  }
}

export function escapeHTML(s) {
  return String(s).replace(
    /[&<>"']/g,
    (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]),
  );
}

/** Keep only valid amino-acid letters, uppercase. */
export function cleanSeq(s) {
  return String(s).toUpperCase().replace(/[^ACDEFGHIKLMNPQRSTVWY]/g, "");
}

/** Read a resolved CSS custom property value from :root for Canvas 2D drawing. */
export function getTokenColor(tokenName) {
  return getComputedStyle(document.documentElement).getPropertyValue(tokenName).trim();
}

/** Trigger a client-side file download from a Blob with clean URL revocation. */
export function triggerBlobDownload(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 4000);
}

// Low confidence (variable) = warm amber token tint, high (conserved) = good green token tint.
// Uses design-system tokens so text contrast stays WCAG AA in both light and dark modes.
export function confColor(c) {
  const clamped = Math.max(0, Math.min(1, Number(c) || 0));
  const goodPct = Math.round(clamped * 34);
  const warnPct = Math.round((1 - clamped) * 26);
  return `color-mix(in srgb, var(--good) ${goodPct}%, color-mix(in srgb, var(--warn) ${warnPct}%, var(--bg-raised)))`;
}

/**
 * Render a protein sequence as a grid of clickable >=44px residue cells using safe DOM construction.
 * If `conf` is given, each cell is tinted by its conservation score via inline background style.
 */
export function renderSequence(container, seq, conf, selected) {
  const frag = document.createDocumentFragment();
  for (let i = 0; i < seq.length; i++) {
    const aa = seq[i];
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = i === selected ? "esm-res sel" : "esm-res";
    btn.dataset.i = String(i);
    if (conf && Number.isFinite(conf[i])) {
      btn.setAttribute("style", `background:${confColor(conf[i])}`);
      const pct = (conf[i] * 100) | 0;
      btn.title = `pos ${i + 1} · ${aa} · fit ${pct}%`;
      btn.setAttribute("aria-label", `Position ${i + 1}, ${aa}, conservation fit ${pct}%`);
    } else {
      btn.title = `pos ${i + 1} · ${aa}`;
      btn.setAttribute("aria-label", `Position ${i + 1}, ${aa}`);
    }
    btn.setAttribute("aria-pressed", String(i === selected));
    btn.textContent = aa;
    frag.append(btn);
  }
  container.replaceChildren(frag);
}

export const ESM_CSS = `
  .esm-field { margin: 0.55rem 0; }
  .esm-field label { display: block; font-size: 0.85rem; margin-bottom: 0.25rem; color: var(--muted); }
  .esm-field textarea { width: 100%; box-sizing: border-box; padding: 0.55rem 0.7rem; border-radius: var(--radius-sm); border: 1px solid var(--border); background: var(--bg-raised); color: var(--color); font-family: var(--font-mono); font-size: 0.9rem; min-block-size: 4rem; resize: vertical; word-break: break-all; }
  .esm-chips { display: flex; flex-wrap: wrap; gap: 0.45rem; margin: 0.55rem 0; }
  .esm-chips .chip, .esm-controls .chip, .model-loader button { min-block-size: 44px; min-inline-size: 44px; }
  .model-loader summary { display: inline-flex; align-items: center; min-block-size: 44px; }
  .esm-chips .chip { background: var(--bg-raised); color: var(--color); border-color: var(--border); box-shadow: var(--shadow-sm); }
  .esm-chips .chip:hover { border-color: var(--accent); color: var(--accent); background: var(--bg-raised); }
  .esm-chips .chip[aria-pressed="true"] { border-color: var(--accent); background: color-mix(in srgb, var(--accent) 12%, var(--bg-raised)); color: var(--accent); font-weight: 600; }
  .esm-controls { display: flex; flex-wrap: wrap; gap: 0.65rem; align-items: center; margin: 0.6rem 0; }
  .esm-seq { display: flex; flex-wrap: wrap; gap: 4px; margin: 0.75rem 0; font-family: var(--font-mono); content-visibility: auto; contain-intrinsic-size: auto 220px; }
  @supports not (content-visibility: auto) { .esm-seq { contain: layout style paint; } }
  .esm-res { inline-size: 2.75rem; block-size: 2.75rem; min-inline-size: 44px; min-block-size: 44px; border: 1px solid var(--border); border-radius: 6px; background: var(--bg-raised); color: var(--color); font: inherit; font-weight: 600; cursor: pointer; padding: 0; box-shadow: none; }
  .esm-res:hover { border-color: var(--accent); background: color-mix(in srgb, var(--accent) 10%, var(--bg-raised)); color: var(--color); transform: none; box-shadow: none; }
  .esm-res.sel { border: 2px solid var(--accent); box-shadow: 0 0 0 2px color-mix(in srgb, var(--accent) 30%, transparent); }
  .esm-legend { display: flex; flex-wrap: wrap; gap: 0.4rem 0.75rem; font-size: 0.78rem; margin: 0.2rem 0; align-items: center; color: var(--muted); }
  .esm-legend i { display: inline-block; inline-size: 5rem; block-size: 0.7rem; border-radius: 3px; border: 1px solid var(--border); background: linear-gradient(90deg, color-mix(in srgb, var(--warn) 26%, var(--bg-raised)), color-mix(in srgb, var(--good) 34%, var(--bg-raised))); vertical-align: middle; }
  .esm-pred { display: flex; flex-wrap: wrap; gap: 0.4rem; margin: 0.6rem 0; }
  .esm-pbar { font-family: var(--font-mono); font-size: 0.85rem; padding: 0.25rem 0.6rem; border-radius: 6px; background: color-mix(in srgb, var(--accent) 10%, var(--bg-raised)); border: 1px solid color-mix(in srgb, var(--accent) 32%, var(--border)); color: var(--color); }
  .esm-pbar.hit { background: color-mix(in srgb, var(--good) 16%, var(--bg-raised)); border-color: var(--good); color: var(--good); font-weight: 700; }
  .esm-status { font-family: var(--font-mono); font-size: 0.88rem; margin: 0.5rem 0; }
  .esm-status.err { color: var(--bad); }
`;
