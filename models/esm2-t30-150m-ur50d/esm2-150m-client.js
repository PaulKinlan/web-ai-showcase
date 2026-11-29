// Lifecycle-safe Web Worker clients and DOM-only rendering helpers for
// ESM-2 t30 150M (151.64 MB q8 WASM) and Stage 1 ESM-2 t6 8M (8.06 MB q8 WASM, reusing ../esm-protein/worker.js).
//
// Invariants:
//   - Strict outbound FIFO serialization (<= 1 in-flight op per worker) on both clients.
//   - Worker-identity guards so late messages from terminated workers never corrupt state.
//   - Fatal "error" / "messageerror" teardown so Retry spawns a fresh worker.
//   - Immediate-reject dispose() tagged with err.isDisposed = true so Release never flashes .status.err.
//   - ZERO HTML string injection (DOM-only element creation) and ZERO raw hex colors.
//   - Tracked Blob URL cleanup on pagehide.

import {
  AA_META,
  STAGE1_DTYPE,
  STAGE1_SIZE_MB,
  VOCAB_SIZE,
  WASM_DTYPE,
  WASM_SIZE_MB,
} from "./esm2-150m-core.mjs";

const ESM2_150M_WORKER_URL = new URL("./worker.js", import.meta.url);
const ESM2_8M_WORKER_URL = new URL("../esm-protein/worker.js", import.meta.url);

function makeDisposedError(message) {
  const err = new Error(message || "Model released from memory");
  err.isDisposed = true;
  return err;
}

function makeCancelledError(message) {
  const err = new Error(message || "Scan cancelled");
  err.isCancelled = true;
  return err;
}

export function isDisposedError(err) {
  return Boolean(err && err.isDisposed === true);
}

// ── 1. ESM-2 t30 150M Worker Client ──────────────────────────────────────────

export class Esm2150mEngine {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = "wasm";
    this.dtype = WASM_DTYPE;
    this.sizeMB = WASM_SIZE_MB;
    this.vocabSize = VOCAB_SIZE;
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
      ? this._workerFactory(ESM2_150M_WORKER_URL)
      : new Worker(ESM2_150M_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "ESM-2 150M worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("ESM-2 150M worker sent an unreadable message"));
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
    } else if (msg.type === "scanProgress") {
      const job = this._pending.get(msg.id);
      job?.onScanProgress?.(msg);
    } else if (msg.type === "ready") {
      this.ready = true;
      this._loading = false;
      this.device = msg.device || "wasm";
      this.dtype = msg.dtype || WASM_DTYPE;
      this.sizeMB = msg.sizeMB ?? WASM_SIZE_MB;
      this.vocabSize = msg.vocabSize ?? VOCAB_SIZE;
      const info = {
        device: this.device,
        dtype: this.dtype,
        sizeMB: this.sizeMB,
        vocabSize: this.vocabSize,
      };
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      for (const w of waiters) w.resolve(info);
      this._pumpQueue();
    } else if (
      msg.type === "predict" ||
      msg.type === "scanPositions" ||
      msg.type === "scanMatrix"
    ) {
      if (msg.id == null) return;
      const job = this._pending.get(msg.id);
      if (!job) return;
      this._pending.delete(msg.id);
      if (this._inFlight === msg.id) this._inFlight = null;
      job.resolve(msg);
      this._pumpQueue();
    } else if (msg.type === "cancelled") {
      const job = msg.id != null ? this._pending.get(msg.id) : null;
      if (job) {
        this._pending.delete(msg.id);
        if (this._inFlight === msg.id) this._inFlight = null;
        job.reject(makeCancelledError(msg.message || "Scan cancelled"));
      } else {
        this._inFlight = null;
      }
      this._pumpQueue();
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "ESM-2 150M worker error");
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

  /** Coalesced load() for Xenova/esm2_t30_150M_UR50D (151.64 MB WASM q8). */
  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) {
      return Promise.resolve({
        device: this.device,
        dtype: this.dtype,
        sizeMB: this.sizeMB,
        vocabSize: this.vocabSize,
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

  predict(seq, pos = 0, { topK = 20, insertMask = false, rawTokenSequence = null } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("ESM-2 150M model is not initialised yet."));
    }
    const id = ++this._id;
    const payload = {
      type: "predict",
      id,
      seq: String(seq ?? ""),
      pos: Number(pos) || 0,
      topK: Number(topK) || 20,
      insertMask: Boolean(insertMask),
      rawTokenSequence,
    };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, resolve, reject });
      this._pumpQueue();
    });
  }

  scanPositions(seq, positions, onScanProgress = null) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("ESM-2 150M model is not initialised yet."));
    }
    const id = ++this._id;
    const payload = {
      type: "scanPositions",
      id,
      seq: String(seq ?? ""),
      positions: Array.isArray(positions) ? [...positions] : [],
    };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, resolve, reject, onScanProgress });
      this._pumpQueue();
    });
  }

  scanMatrix(seq, start = 0, end = seq.length, onScanProgress = null) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("ESM-2 150M model is not initialised yet."));
    }
    const id = ++this._id;
    const payload = {
      type: "scanMatrix",
      id,
      seq: String(seq ?? ""),
      start: Number(start) || 0,
      end: Number(end) || 0,
    };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, resolve, reject, onScanProgress });
      this._pumpQueue();
    });
  }

  cancelScan() {
    if (!this.worker) return;
    const queued = this._queue;
    this._queue = [];
    for (const q of queued) {
      q.reject(makeCancelledError("Scan cancelled"));
    }
    try {
      this.worker.postMessage({ type: "cancelScan" });
    } catch {
      // Ignore if worker already terminated.
    }
  }

  dispose(reason = "ESM-2 150M released from memory") {
    this._teardownWorker(makeDisposedError(reason), { sendDispose: true });
  }
}

// ── 2. Reused ESM-2 t6 8M Stage 1 Client (../esm-protein/worker.js) ─────────

/**
 * Lifecycle-safe FIFO Stage 1 client reusing ../esm-protein/worker.js
 * (Xenova/esm2_t6_8M_UR50D, 8.06 MB q8 WASM, MIT, 6 layers / 320 hidden).
 */
export class Esm28mStage1Client {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = "wasm";
    this.dtype = STAGE1_DTYPE;
    this.sizeMB = STAGE1_SIZE_MB;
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
      ? this._workerFactory(ESM2_8M_WORKER_URL)
      : new Worker(ESM2_8M_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "ESM-2 8M Stage 1 worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("ESM-2 8M Stage 1 worker sent an unreadable message"));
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
      const info = { device: this.device, dtype: this.dtype, sizeMB: this.sizeMB };
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      for (const w of waiters) w.resolve(info);
      this._pumpQueue();
    } else if (msg.type === "predict") {
      if (msg.id == null) return;
      const job = this._pending.get(msg.id);
      if (!job) return;
      this._pending.delete(msg.id);
      if (this._inFlight === msg.id) this._inFlight = null;
      job.resolve(msg);
      this._pumpQueue();
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "ESM-2 8M Stage 1 worker error");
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

  predict(seq, pos = 0, topK = 20) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("ESM-2 8M Stage 1 model is not initialised yet."));
    }
    const id = ++this._id;
    const payload = {
      type: "predict",
      id,
      seq: String(seq ?? ""),
      pos: Number(pos) || 0,
      topK: Number(topK) || 20,
      insertMask: false,
    };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, resolve, reject });
      this._pumpQueue();
    });
  }

  dispose(reason = "ESM-2 8M Stage 1 released from memory") {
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

export function getTokenColor(tokenName) {
  return getComputedStyle(document.documentElement).getPropertyValue(tokenName).trim();
}

export function renderResidueRibbon(
  container,
  seq,
  selectedPos,
  { onSelect, maxDisplay = 150 } = {},
) {
  container.replaceChildren();
  const s = String(seq ?? "");
  if (!s.length) {
    container.append(
      el("span", { className: "muted", textContent: "Enter a protein sequence above." }),
    );
    return;
  }
  const limit = Math.min(s.length, maxDisplay);
  const frag = document.createDocumentFragment();
  for (let i = 0; i < limit; i++) {
    const aa = s[i];
    const meta = AA_META[aa];
    const grpClass = meta ? `grp-${meta.group}` : "grp-special";
    const btn = el(
      "button",
      {
        type: "button",
        className: `esm-tile ${grpClass}`,
        "aria-pressed": String(i === selectedPos),
        "aria-label": `Position ${i + 1}, residue ${meta ? `${meta.name} (${aa})` : aa}`,
        dataset: { pos: String(i) },
      },
      [
        el("span", { className: "tile-idx", textContent: String(i + 1) }),
        el("span", { className: "tile-aa", textContent: aa }),
      ],
    );
    if (onSelect) btn.addEventListener("click", () => onSelect(i));
    frag.append(btn);
  }
  if (s.length > limit) {
    frag.append(
      el("span", {
        className: "muted esm-mono",
        style: { alignSelf: "center", padding: "0.35rem" },
        textContent: `+${s.length - limit} more residues (up to 1024 scored)`,
      }),
    );
  }
  container.append(frag);
}

export function renderAminoBarList(container, scored, { truthAA = null, onSelect = null } = {}) {
  container.replaceChildren();
  const list = Array.isArray(scored) ? scored : [];
  if (!list.length) {
    container.append(el("span", { className: "muted", textContent: "Awaiting live inference…" }));
    return;
  }
  const maxProb = Math.max(1e-6, ...list.map((p) => Number(p?.prob ?? 0)));
  for (let i = 0; i < list.length; i++) {
    const p = list[i];
    const aa = p.aa;
    const meta = AA_META[aa];
    const pct = Math.max(0, Math.min(100, Number(p?.prob ?? 0) * 100));
    const fillPct = Math.max(2, (Number(p?.prob ?? 0) / maxProb) * 100);
    const isWt = truthAA != null && aa === truthAA;
    const tag = onSelect ? "button" : "div";
    const rowProps = {
      className: `esm-pred-row${onSelect ? " is-clickable" : ""}${isWt ? " is-wt" : ""}`,
    };
    if (onSelect) rowProps.type = "button";

    const row = el(tag, rowProps, [
      el("span", { className: "esm-pred-rank", textContent: `#${i + 1}` }),
      el("span", {
        className: "esm-pred-aa",
        title: meta ? `${meta.name} (${meta.code3}) · ${meta.group}` : aa,
        textContent: `${aa}${meta ? ` · ${meta.code3}` : ""}${isWt ? " (WT)" : ""}`,
      }),
      el("span", { className: "esm-bar-track" }, [
        el("span", {
          className: `esm-bar-fill${isWt ? " is-wt" : ""}`,
          style: { inlineSize: `${fillPct.toFixed(1)}%` },
        }),
      ]),
      el("span", { className: "esm-pred-prob", textContent: `${pct.toFixed(1)}%` }),
      el("span", {
        className: "esm-pred-logit",
        textContent: Number.isFinite(p.rawLogit) ? `z ${p.rawLogit.toFixed(2)}` : "–",
      }),
    ]);
    if (onSelect) row.addEventListener("click", () => onSelect(p));
    container.append(row);
  }
}

export function renderTokenChips(container, chips, { maxChips = 90 } = {}) {
  container.replaceChildren();
  const list = Array.isArray(chips) ? chips : [];
  if (!list.length) {
    container.append(
      el("span", {
        className: "muted",
        textContent: "Run inference to inspect 33-vocab ESM tokens.",
      }),
    );
    return;
  }
  const shown = list.slice(0, maxChips);
  for (const c of shown) {
    const cls = c.isMask
      ? "esm-tok-chip is-mask"
      : c.isUnknown
      ? "esm-tok-chip is-unk"
      : c.isSpecial
      ? "esm-tok-chip is-special"
      : c.isNonCanonical
      ? "esm-tok-chip is-noncanon"
      : "esm-tok-chip is-aa";
    container.append(
      el("span", {
        className: cls,
        title: `Token #${c.index} · "${c.piece}" · ID ${c.id}`,
      }, [
        el("span", { className: "esm-tok-piece", textContent: c.piece }),
        el("span", { className: "esm-tok-id", textContent: String(c.id) }),
      ]),
    );
  }
  if (list.length > shown.length) {
    container.append(
      el("span", {
        className: "muted esm-mono",
        style: { alignSelf: "center", padding: "0.2rem 0.4rem" },
        textContent: `… +${list.length - shown.length} more tokens (${list.length} total)`,
      }),
    );
  }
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
