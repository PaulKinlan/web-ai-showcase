// Front-end lifecycle-safe Web Worker clients, effortless input handlers, HiDPI Canvas 2D
// charts (using CSS design tokens resolved via 1x1 canvas), and XSS-safe DOM helpers for
// DeBERTa-v3-Large Zero-Shot v2.0 (onnx-community/deberta-v3-large-zeroshot-v2.0-ONNX) +
// DeBERTa-v3-XSmall Zero-Shot sibling stage.
//
// Invariants:
// - Strict outbound FIFO serialization (<= 1 in-flight op per worker) on both clients.
// - Worker-identity guards so late messages from terminated workers never corrupt state.
// - Fatal "error" / "messageerror" and load-phase error teardown so Retry spawns a clean worker.
// - Immediate-reject dispose() tagged with err.isDisposed = true so Release never flashes .status.err.
// - Tracked Blob URL cleanup on pagehide.
// - ZERO HTML string injection (DOM builders only) and ZERO raw hex color literals anywhere.

import {
  DEFAULT_HYPOTHESIS_TEMPLATE,
  DEFAULT_ID2LABEL,
  MAX_POSITION_EMBEDDINGS,
  SIBLING_XSMALL_DTYPE,
  SIBLING_XSMALL_SIZE_MB,
  WASM_DTYPE,
  WASM_SIZE_MB,
} from "./deberta-v3-large-zs-core.mjs";

const LARGE_WORKER_URL = new URL("./worker.js", import.meta.url);
const XSMALL_WORKER_URL = new URL(
  "../deberta-v3-xsmall-zeroshot-v1-1-all-33/worker.js",
  import.meta.url,
);

function makeDisposedError(reason) {
  const err = new Error(reason || "Model released from memory");
  err.isDisposed = true;
  return err;
}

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

  _enqueue(payload, extraMeta = {}) {
    return new Promise((resolve, reject) => {
      this._queue.push({ id: payload.id, payload, resolve, reject, ...extraMeta });
      this._pumpQueue();
    });
  }

  dispose(reason = `${this._name} released from memory`) {
    this._teardownWorker(makeDisposedError(reason), { sendDispose: true });
  }
}

function normalizeClassificationMsg(msg, client) {
  return {
    text: msg.text ?? "",
    hypothesisTemplate: msg.hypothesisTemplate ?? DEFAULT_HYPOTHESIS_TEMPLATE,
    multiLabel: Boolean(msg.multiLabel),
    premiseTokens: Number(msg.premiseTokens ?? 0),
    tokenCount: Number(msg.tokenCount ?? 0),
    usedTokens: Number(msg.usedTokens ?? 0),
    truncated: Boolean(msg.truncated),
    tokenPreview: msg.tokenPreview || null,
    id2label: msg.id2label || client.id2label,
    scored: Array.isArray(msg.scored) ? msg.scored : [],
    nli: Array.isArray(msg.nli) ? msg.nli : [],
    classNames: Array.isArray(msg.classNames) ? msg.classNames : [],
    indices: msg.indices || { entailmentIdx: 0, notEntailmentIdx: 1 },
    nanCount: Number(msg.nanCount ?? 0),
    ms: Number(msg.ms ?? 0),
    device: msg.device || client.device,
    dtype: msg.dtype || client.dtype,
  };
}

// ── 1. DeBERTa-v3-Large Zero-Shot v2.0 Worker Client ─────────────────────────

export class DebertaLargeZeroshotEngine extends FifoWorkerClient {
  constructor({ workerFactory = null } = {}) {
    super({ workerFactory, url: LARGE_WORKER_URL, name: "DeBERTa-v3-Large Zero-Shot v2.0" });
    this.device = "wasm";
    this.dtype = WASM_DTYPE;
    this.sizeMB = WASM_SIZE_MB;
    this.id2label = DEFAULT_ID2LABEL;
    this.maxPositionEmbeddings = MAX_POSITION_EMBEDDINGS;
  }

  _info() {
    return {
      device: this.device,
      dtype: this.dtype,
      sizeMB: this.sizeMB,
      id2label: this.id2label,
      maxPositionEmbeddings: this.maxPositionEmbeddings,
    };
  }

  _onMessage(msg) {
    if (!msg || typeof msg !== "object") return;
    if (msg.type === "progress") {
      this.onProgress?.(msg.p);
    } else if (msg.type === "ready") {
      this.device = msg.device || "wasm";
      this.dtype = msg.dtype || WASM_DTYPE;
      this.sizeMB = msg.sizeMB ?? WASM_SIZE_MB;
      if (msg.id2label) this.id2label = msg.id2label;
      this.maxPositionEmbeddings = msg.maxPositionEmbeddings ?? MAX_POSITION_EMBEDDINGS;
      this._resolveReady(this._info());
    } else if (msg.type === "classify-progress") {
      const job = this._pending.get(msg.id);
      job?.onItemProgress?.({
        done: msg.done,
        total: msg.total,
        label: msg.label,
        usedTokens: msg.usedTokens,
      });
    } else if (msg.type === "result") {
      if (msg.id == null) return;
      const job = this._pending.get(msg.id);
      if (!job) return;
      this._pending.delete(msg.id);
      if (this._inFlight === msg.id) this._inFlight = null;
      if (msg.parity) {
        job.resolve(msg.parity);
      } else if (msg.calibration) {
        job.resolve(msg.calibration);
      } else {
        job.resolve(normalizeClassificationMsg(msg, this));
      }
      this._pumpQueue();
    } else if (msg.type === "error") {
      this._handleError(msg);
    }
  }

  /** Coalesced load() for onnx-community/deberta-v3-large-zeroshot-v2.0-ONNX (538.8 MB WASM int8). */
  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) return Promise.resolve(this._info());
    const worker = this._ensureWorker();
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (this._loadWaiters.length === 1 && !this._loading) {
        this._loading = true;
        worker.postMessage({ type: "load" });
      }
    });
  }

  /** Run 2-class zero-shot NLI classification off the main thread in strict FIFO order. */
  classify(
    text,
    labels,
    {
      hypothesisTemplate = DEFAULT_HYPOTHESIS_TEMPLATE,
      multiLabel = false,
      captureTokens = true,
      onItemProgress = null,
    } = {},
  ) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("DeBERTa-v3-Large Zero-Shot v2.0 is not initialised yet."));
    }
    const cleanText = String(text ?? "");
    const cleanLabels = (Array.isArray(labels) ? labels : [])
      .map((l) => String(l ?? "").trim())
      .filter(Boolean);
    if (!cleanText.trim()) {
      return Promise.reject(new Error("Provide input text to classify."));
    }
    if (!cleanLabels.length) {
      return Promise.reject(new Error("Provide at least one candidate label."));
    }
    const id = ++this._id;
    return this._enqueue(
      {
        type: "classify",
        id,
        text: cleanText,
        labels: cleanLabels,
        hypothesisTemplate,
        multiLabel: Boolean(multiLabel),
        captureTokens: Boolean(captureTokens),
      },
      { onItemProgress },
    );
  }

  /** Compare single-label softmax vs multi-label 2-class P(entailment) from one NLI pass. */
  calibrate(
    text,
    labels,
    { hypothesisTemplate = DEFAULT_HYPOTHESIS_TEMPLATE } = {},
  ) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("DeBERTa-v3-Large Zero-Shot v2.0 is not initialised yet."));
    }
    const cleanText = String(text ?? "");
    const cleanLabels = (Array.isArray(labels) ? labels : [])
      .map((l) => String(l ?? "").trim())
      .filter(Boolean);
    if (!cleanText.trim()) return Promise.reject(new Error("Provide input text to calibrate."));
    if (!cleanLabels.length) return Promise.reject(new Error("Provide candidate labels."));
    const id = ++this._id;
    return this._enqueue({
      type: "calibrate",
      id,
      text: cleanText,
      labels: cleanLabels,
      hypothesisTemplate,
    });
  }

  /** Verify stock pipeline("zero-shot-classification") output matches 2-class NLI math. */
  parity(
    text,
    labels,
    { hypothesisTemplate = DEFAULT_HYPOTHESIS_TEMPLATE, multiLabel = false } = {},
  ) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("DeBERTa-v3-Large Zero-Shot v2.0 is not initialised yet."));
    }
    const id = ++this._id;
    return this._enqueue({
      type: "parity",
      id,
      text: String(text ?? ""),
      labels: (Array.isArray(labels) ? labels : []).map((l) => String(l ?? "").trim()).filter(
        Boolean,
      ),
      hypothesisTemplate,
      multiLabel: Boolean(multiLabel),
    });
  }
}

// ── 2. Lightweight Sibling Client (../deberta-v3-xsmall-zeroshot-v1-1-all-33/worker.js) ──

export class DebertaXsmallSiblingClient extends FifoWorkerClient {
  constructor({ workerFactory = null } = {}) {
    super({ workerFactory, url: XSMALL_WORKER_URL, name: "DeBERTa-v3-XSmall Zero-Shot" });
    this.device = "wasm";
    this.dtype = SIBLING_XSMALL_DTYPE;
    this.sizeMB = SIBLING_XSMALL_SIZE_MB;
    this.id2label = DEFAULT_ID2LABEL;
    this.maxPositionEmbeddings = MAX_POSITION_EMBEDDINGS;
  }

  _info() {
    return {
      device: this.device,
      dtype: this.dtype,
      sizeMB: this.sizeMB,
      id2label: this.id2label,
      maxPositionEmbeddings: this.maxPositionEmbeddings,
    };
  }

  _onMessage(msg) {
    if (!msg || typeof msg !== "object") return;
    if (msg.type === "progress") {
      this.onProgress?.(msg.p);
    } else if (msg.type === "ready") {
      this.device = msg.device || "wasm";
      this.dtype = msg.dtype || SIBLING_XSMALL_DTYPE;
      this.sizeMB = msg.sizeMB ?? SIBLING_XSMALL_SIZE_MB;
      if (msg.id2label) this.id2label = msg.id2label;
      this.maxPositionEmbeddings = msg.maxPositionEmbeddings ?? MAX_POSITION_EMBEDDINGS;
      this._resolveReady(this._info());
    } else if (msg.type === "classify-progress") {
      const job = this._pending.get(msg.id);
      job?.onItemProgress?.({
        done: msg.done,
        total: msg.total,
        label: msg.label,
        usedTokens: msg.usedTokens,
      });
    } else if (msg.type === "result") {
      if (msg.id == null) return;
      const job = this._pending.get(msg.id);
      if (!job) return;
      this._pending.delete(msg.id);
      if (this._inFlight === msg.id) this._inFlight = null;
      job.resolve(normalizeClassificationMsg(msg, this));
      this._pumpQueue();
    } else if (msg.type === "error") {
      this._handleError(msg);
    }
  }

  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) return Promise.resolve(this._info());
    const worker = this._ensureWorker();
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (this._loadWaiters.length === 1 && !this._loading) {
        this._loading = true;
        worker.postMessage({ type: "load" });
      }
    });
  }

  classify(
    text,
    labels,
    {
      hypothesisTemplate = DEFAULT_HYPOTHESIS_TEMPLATE,
      multiLabel = false,
      onItemProgress = null,
    } = {},
  ) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("DeBERTa-v3-XSmall Zero-Shot is not initialised yet."));
    }
    const cleanText = String(text ?? "");
    const cleanLabels = (Array.isArray(labels) ? labels : [])
      .map((l) => String(l ?? "").trim())
      .filter(Boolean);
    if (!cleanText.trim()) return Promise.reject(new Error("Provide input text to classify."));
    if (!cleanLabels.length) {
      return Promise.reject(new Error("Provide at least one candidate label."));
    }
    const id = ++this._id;
    return this._enqueue(
      {
        type: "classify",
        id,
        text: cleanText,
        labels: cleanLabels,
        hypothesisTemplate,
        multiLabel: Boolean(multiLabel),
      },
      { onItemProgress },
    );
  }
}

// ── 3. DOM-Only Helpers, Effortless File/Drop/Paste & Tracked Downloads ──────

export function el(tag, props = {}, children = []) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(props || {})) {
    if (v == null || v === false) continue;
    if (k === "className") node.className = String(v);
    else if (k === "textContent") node.textContent = String(v);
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
  const kids = Array.isArray(children) ? children : [children];
  for (const child of kids) {
    if (child == null) continue;
    node.append(typeof child === "string" || typeof child === "number" ? String(child) : child);
  }
  return node;
}

const ACCEPTED_EXT_RE = /\.(txt|md|markdown|csv|jsonl|ndjson|json)$/i;
const ACCEPTED_MIME_RE = /^(text\/(plain|markdown|csv)|application\/(json|x-ndjson))$/i;

export function isAcceptedTextFile(file) {
  if (!file) return false;
  if (ACCEPTED_EXT_RE.test(String(file.name || ""))) return true;
  if (file.type && ACCEPTED_MIME_RE.test(file.type)) return true;
  return false;
}

/**
 * Wire a full-hitbox <input type="file"> + drag-and-drop zone WITHOUT stopPropagation(),
 * clearing hover state via capture-phase window drop/dragend listeners.
 */
export function wireFileAndDrop(
  zone,
  input,
  onFiles,
  {
    onReject = null,
    isBusy = () => false,
    multiple = false,
    win = typeof window !== "undefined" ? window : null,
  } = {},
) {
  if (!zone || !input) return () => {};
  const clearDrag = () => zone.classList.remove("is-drag");
  const onOver = (e) => {
    e.preventDefault();
    if (!input.disabled && !isBusy()) zone.classList.add("is-drag");
  };
  const onLeave = () => clearDrag();
  const onDrop = (e) => {
    e.preventDefault();
    clearDrag();
    if (input.disabled || isBusy()) return;
    const raw = [...(e.dataTransfer?.files || [])];
    const valid = raw.filter(isAcceptedTextFile);
    if (valid.length) {
      onFiles(multiple ? valid : valid.slice(0, 1));
    } else if (raw.length && onReject) {
      onReject(
        `Unsupported file "${raw[0].name || raw[0].type}". Use .txt, .md, .csv, .jsonl, or .json.`,
      );
    }
  };
  const onChange = () => {
    clearDrag();
    const raw = [...(input.files || [])];
    input.value = "";
    if (!raw.length || isBusy()) return;
    const valid = raw.filter(isAcceptedTextFile);
    if (valid.length) {
      onFiles(multiple ? valid : valid.slice(0, 1));
    } else if (onReject) {
      onReject(
        `Unsupported file "${raw[0].name || raw[0].type}". Use .txt, .md, .csv, .jsonl, or .json.`,
      );
    }
  };

  zone.addEventListener("dragover", onOver);
  zone.addEventListener("dragleave", onLeave);
  zone.addEventListener("drop", onDrop);
  input.addEventListener("change", onChange);
  if (win && typeof win.addEventListener === "function") {
    win.addEventListener("drop", clearDrag, true);
    win.addEventListener("dragend", clearDrag, true);
  }
  return () => {
    zone.removeEventListener("dragover", onOver);
    zone.removeEventListener("dragleave", onLeave);
    zone.removeEventListener("drop", onDrop);
    input.removeEventListener("change", onChange);
    if (win && typeof win.removeEventListener === "function") {
      win.removeEventListener("drop", clearDrag, true);
      win.removeEventListener("dragend", clearDrag, true);
    }
  };
}

/**
 * Window paste handler checking e.defaultPrevented, isBusy(), and editable targets.
 * Accepts pasted .txt/.md/.csv/.jsonl/.json files OR pasted plain text when outside inputs/textareas.
 */
export function wireWindowPaste(
  { onFiles = null, onText = null } = {},
  {
    isBusy = () => false,
    multiple = false,
    win = typeof window !== "undefined" ? window : null,
    doc = typeof document !== "undefined" ? document : null,
  } = {},
) {
  const target = win && typeof win.addEventListener === "function" ? win : doc;
  if (!target || typeof target.addEventListener !== "function") return () => {};

  const onPaste = (e) => {
    if (e.defaultPrevented || isBusy()) return;
    const active = doc?.activeElement;
    if (
      active &&
      (active.tagName === "INPUT" ||
        active.tagName === "TEXTAREA" ||
        active.tagName === "SELECT" ||
        active.isContentEditable) &&
      active.type !== "file"
    ) {
      return;
    }
    const cd = e.clipboardData;
    if (!cd) return;
    const files = [];
    if (cd.items && cd.items.length) {
      for (const item of cd.items) {
        if (item.kind === "file") {
          const f = item.getAsFile?.();
          if (f && isAcceptedTextFile(f)) files.push(f);
        }
      }
    }
    if (!files.length && cd.files && cd.files.length) {
      for (const f of cd.files) {
        if (isAcceptedTextFile(f)) files.push(f);
      }
    }
    if (files.length && onFiles) {
      e.preventDefault();
      onFiles(multiple ? files : files.slice(0, 1));
      return;
    }
    const text = cd.getData?.("text/plain");
    if (text && text.trim() && onText) {
      e.preventDefault();
      onText(text);
    }
  };

  target.addEventListener("paste", onPaste);
  return () => target.removeEventListener("paste", onPaste);
}

const pendingDownloadUrls = new Set();

export function revokePendingDownloads() {
  for (const url of pendingDownloadUrls) {
    try {
      URL.revokeObjectURL(url);
    } catch {
      // ignore
    }
  }
  pendingDownloadUrls.clear();
}

export function triggerTextDownload(text, filename, mime = "text/plain;charset=utf-8") {
  const blob = new Blob([text], { type: mime });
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
    if (pendingDownloadUrls.delete(url)) {
      try {
        URL.revokeObjectURL(url);
      } catch {
        // ignore
      }
    }
  }, 60_000);
}

export async function yieldToMain() {
  if (typeof globalThis.scheduler?.yield === "function") await globalThis.scheduler.yield();
  else await new Promise((resolve) => setTimeout(resolve, 0));
}

// ── 4. Shared Score, SentencePiece Token & 2-Class NLI Renderers ─────────────

/** Render ranked probability bars cleanly via DOM nodes (DOM builders only). */
export function renderScoreBars(container, scored = [], { multiLabel = false } = {}) {
  if (!container) return;
  if (!scored.length) {
    container.replaceChildren(
      el("p", { className: "muted", textContent: "Run classification to inspect label scores." }),
    );
    return;
  }
  const frag = document.createDocumentFragment();
  scored.forEach((row, idx) => {
    const pct = Math.max(0, Math.min(100, row.score * 100));
    const item = el("li", { className: `nli-bar-item${idx === 0 ? " is-top" : ""}` }, [
      el("div", { className: "nli-bar-head" }, [
        el("span", { className: "nli-bar-label" }, [
          el("span", { className: "nli-rank-pill", textContent: `#${idx + 1}` }),
          document.createTextNode(` ${row.label}`),
        ]),
        el("span", {
          className: "nli-bar-score",
          textContent: `${pct.toFixed(1)}%${multiLabel ? " P(entail)" : ""}`,
        }),
      ]),
      el("div", { className: "nli-bar-track" }, [
        el("div", {
          className: "nli-bar-fill",
          style: `inline-size: ${Math.max(1.5, pct).toFixed(2)}%`,
        }),
      ]),
      row.hypothesis
        ? el("p", {
          className: "nli-bar-hyp",
          textContent: `Hypothesis: "${row.hypothesis}" · ${row.usedTokens || 0} tok${
            row.truncated ? " (truncated at 512)" : ""
          }`,
        })
        : null,
    ]);
    frag.append(item);
  });
  container.replaceChildren(el("ul", { className: "nli-bar-list" }, [frag]));
}

/** Render raw DeBERTa SentencePiece token pieces ([CLS], ▁pieces, [SEP]) cleanly. */
export function renderTokenPieces(container, tokenPreview) {
  if (!container) return;
  const pieces = Array.isArray(tokenPreview?.pieces) ? tokenPreview.pieces : [];
  if (!pieces.length) {
    container.replaceChildren(
      el("p", {
        className: "muted",
        textContent: "Run classification above to inspect raw DeBERTa SentencePiece tokens.",
      }),
    );
    return;
  }
  const frag = document.createDocumentFragment();
  for (const item of pieces) {
    const tok = String(item.token || "");
    const isSpecial = tok === "[CLS]" || tok === "[SEP]" || tok === "[PAD]" || tok === "[UNK]" ||
      tok === "[MASK]";
    const isWordStart = tok.startsWith("▁");
    const cls = isSpecial ? "nli-tok is-special" : isWordStart ? "nli-tok is-wordstart" : "nli-tok";
    frag.append(
      el("span", { className: cls }, [
        el("span", { textContent: tok }),
        el("span", { className: "nli-tok-id", textContent: `#${item.id}` }),
      ]),
    );
  }
  if (tokenPreview.truncatedPreview) {
    frag.append(
      el("span", {
        className: "nli-tok is-special",
        textContent: `… (${tokenPreview.totalIds} total pair tokens)`,
      }),
    );
  }
  container.replaceChildren(el("div", { className: "nli-tokens" }, [frag]));
}

/** Render the 2-class NLI logits table (`entailment` vs `not_entailment`) per candidate label. */
export function renderBinaryNliTable(
  tbody,
  nliRows = [],
  indices = { entailmentIdx: 0, notEntailmentIdx: 1 },
) {
  if (!tbody) return;
  if (!nliRows.length) {
    tbody.replaceChildren(
      el("tr", {}, [
        el("td", {
          colspan: "6",
          className: "muted",
          textContent: "Run classification above to inspect raw 2-class NLI logits.",
        }),
      ]),
    );
    return;
  }

  const eIdx = indices?.entailmentIdx ?? 0;
  const nIdx = indices?.notEntailmentIdx ?? 1;
  const frag = document.createDocumentFragment();

  nliRows.forEach((row) => {
    const eProb = (row.entailmentProb ?? row.probs?.[eIdx] ?? 0) * 100;
    const nProb = (row.notEntailmentProb ?? row.probs?.[nIdx] ?? 0) * 100;
    const eLogit = row.entailmentLogit ?? row.logits?.[eIdx] ?? 0;
    const nLogit = row.notEntailmentLogit ?? row.logits?.[nIdx] ?? 0;
    const margin = row.logitMargin ?? eLogit - nLogit;

    const tr = el("tr", {}, [
      el("td", {}, [el("strong", { textContent: row.label })]),
      el("td", {
        className: "num is-good",
        textContent: `${eProb.toFixed(1)}% (${eLogit.toFixed(2)})`,
      }),
      el("td", {
        className: "num is-bad",
        textContent: `${nProb.toFixed(1)}% (${nLogit.toFixed(2)})`,
      }),
      el("td", {
        className: `num ${margin >= 0 ? "is-good" : "is-bad"}`,
        textContent: `${margin >= 0 ? "+" : ""}${margin.toFixed(2)}`,
      }),
      el("td", {}, [
        el("div", {
          className: "nli-tri-bar",
          role: "img",
          "aria-label": `${row.label}: ${eProb.toFixed(1)}% entailment, ${
            nProb.toFixed(1)
          }% not_entailment`,
        }, [
          el("span", { className: "seg-entail", style: `inline-size:${eProb.toFixed(1)}%` }),
          el("span", { className: "seg-contra", style: `inline-size:${nProb.toFixed(1)}%` }),
        ]),
      ]),
      el("td", {
        className: "num",
        textContent: `${row.usedTokens || 0}${
          row.tokenCount > row.usedTokens ? ` / ${row.tokenCount}` : ""
        }`,
      }),
    ]);
    frag.append(tr);
  });
  tbody.replaceChildren(frag);
}

let tokenProbeCtx = null;
export function resolveCssColor(varName, fallbackCss) {
  if (typeof document === "undefined") return fallbackCss;
  const raw = getComputedStyle(document.documentElement).getPropertyValue(varName).trim();
  const val = raw || fallbackCss;
  if (!tokenProbeCtx) {
    const c = document.createElement("canvas");
    c.width = 1;
    c.height = 1;
    tokenProbeCtx = c.getContext("2d");
  }
  if (!tokenProbeCtx) return val;
  tokenProbeCtx.fillStyle = fallbackCss;
  tokenProbeCtx.fillStyle = val;
  return tokenProbeCtx.fillStyle || fallbackCss;
}

/**
 * Draw a HiDPI Canvas 2D grouped bar chart comparing Single-Label Softmax vs Multi-Label 2-Class
 * P(entailment) across candidate labels (used in Basics Calibration Lab).
 */
export function drawCalibrationCanvas(canvas, rows = []) {
  if (!canvas) return;
  const cssW = Math.max(280, Math.round(canvas.clientWidth || 640));
  const cssH = 220;
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  if (canvas.width !== cssW * dpr || canvas.height !== cssH * dpr) {
    canvas.width = cssW * dpr;
    canvas.height = cssH * dpr;
  }
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  const bg = resolveCssColor("--bg-raised", "rgb(255, 255, 255)");
  const border = resolveCssColor("--border", "rgb(226, 221, 211)");
  const muted = resolveCssColor("--muted", "rgb(87, 83, 78)");
  const color = resolveCssColor("--color", "rgb(25, 24, 22)");
  const accent = resolveCssColor("--accent", "rgb(63, 53, 232)");
  const good = resolveCssColor("--good", "rgb(21, 108, 50)");

  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, cssW, cssH);

  const padL = 42;
  const padR = 16;
  const padT = 28;
  const padB = 42;
  const cw = cssW - padL - padR;
  const ch = cssH - padT - padB;

  ctx.strokeStyle = border;
  ctx.lineWidth = 1;
  ctx.font = "500 10px ui-monospace, monospace";
  ctx.fillStyle = muted;
  ctx.textAlign = "right";
  for (const pct of [0, 25, 50, 75, 100]) {
    const y = padT + ch - (pct / 100) * ch;
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(padL + cw, y);
    ctx.stroke();
    ctx.fillText(`${pct}%`, padL - 6, y + 3);
  }

  if (!rows.length) {
    ctx.textAlign = "center";
    ctx.fillStyle = muted;
    ctx.font = "500 12px system-ui, sans-serif";
    ctx.fillText(
      "Run Calibration Comparison to plot single-label softmax vs 2-class P(entailment).",
      padL + cw / 2,
      padT + ch / 2,
    );
    return;
  }

  const groupW = cw / rows.length;
  const barW = Math.max(10, Math.min(28, (groupW - 14) / 2));

  rows.forEach((r, idx) => {
    const cx = padL + idx * groupW + groupW / 2;
    const sH = Math.max(2, Math.min(1, r.singleScore ?? 0) * ch);
    const mH = Math.max(2, Math.min(1, r.multiScore ?? 0) * ch);

    ctx.fillStyle = accent;
    ctx.fillRect(cx - barW - 2, padT + ch - sH, barW, sH);

    ctx.fillStyle = good;
    ctx.fillRect(cx + 2, padT + ch - mH, barW, mH);

    ctx.fillStyle = color;
    ctx.textAlign = "center";
    ctx.font = "600 10px ui-monospace, monospace";
    const shortLbl = r.label.length > 14 ? `${r.label.slice(0, 12)}…` : r.label;
    ctx.fillText(shortLbl, cx, cssH - 16);
  });

  ctx.textAlign = "left";
  ctx.font = "600 10px ui-monospace, monospace";
  ctx.fillStyle = accent;
  ctx.fillText("■ Single-label softmax (Σ=100%)", padL, 15);
  ctx.fillStyle = good;
  ctx.fillText("■ Multi-label 2-class P(entailment)", padL + 205, 15);
}

/**
 * Draw a HiDPI Canvas 2D grouped bar chart comparing DeBERTa-v3-XSmall (95.9 MB) vs
 * DeBERTa-v3-Large v2.0 (538.8 MB) head-to-head on ambiguous zero-shot taxonomies.
 */
export function drawHeadToHeadCanvas(canvas, rows = []) {
  if (!canvas) return;
  const cssW = Math.max(280, Math.round(canvas.clientWidth || 640));
  const cssH = 220;
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  if (canvas.width !== cssW * dpr || canvas.height !== cssH * dpr) {
    canvas.width = cssW * dpr;
    canvas.height = cssH * dpr;
  }
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  const bg = resolveCssColor("--bg-raised", "rgb(255, 255, 255)");
  const border = resolveCssColor("--border", "rgb(226, 221, 211)");
  const muted = resolveCssColor("--muted", "rgb(87, 83, 78)");
  const color = resolveCssColor("--color", "rgb(25, 24, 22)");
  const accent = resolveCssColor("--accent", "rgb(63, 53, 232)");
  const good = resolveCssColor("--good", "rgb(21, 108, 50)");

  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, cssW, cssH);

  const padL = 42;
  const padR = 16;
  const padT = 28;
  const padB = 42;
  const cw = cssW - padL - padR;
  const ch = cssH - padT - padB;

  ctx.strokeStyle = border;
  ctx.lineWidth = 1;
  ctx.font = "500 10px ui-monospace, monospace";
  ctx.fillStyle = muted;
  ctx.textAlign = "right";
  for (const pct of [0, 25, 50, 75, 100]) {
    const y = padT + ch - (pct / 100) * ch;
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(padL + cw, y);
    ctx.stroke();
    ctx.fillText(`${pct}%`, padL - 6, y + 3);
  }

  if (!rows.length) {
    ctx.textAlign = "center";
    ctx.fillStyle = muted;
    ctx.font = "500 12px system-ui, sans-serif";
    ctx.fillText(
      "Run both models above to compare DeBERTa-v3-XSmall vs Large v2.0.",
      padL + cw / 2,
      padT + ch / 2,
    );
    return;
  }

  const groupW = cw / rows.length;
  const barW = Math.max(10, Math.min(26, (groupW - 14) / 2));

  rows.forEach((r, idx) => {
    const cx = padL + idx * groupW + groupW / 2;
    const xsScore = Math.max(0, Math.min(1, r.xsmallScore ?? 0));
    const lgScore = Math.max(0, Math.min(1, r.largeScore ?? 0));
    const xH = Math.max(2, xsScore * ch);
    const lH = Math.max(2, lgScore * ch);

    ctx.fillStyle = accent;
    ctx.fillRect(cx - barW - 2, padT + ch - xH, barW, xH);

    ctx.fillStyle = good;
    ctx.fillRect(cx + 2, padT + ch - lH, barW, lH);

    ctx.fillStyle = color;
    ctx.textAlign = "center";
    ctx.font = "600 10px ui-monospace, monospace";
    const shortLbl = r.label.length > 14 ? `${r.label.slice(0, 12)}…` : r.label;
    ctx.fillText(shortLbl, cx, cssH - 16);
  });

  ctx.textAlign = "left";
  ctx.font = "600 10px ui-monospace, monospace";
  ctx.fillStyle = accent;
  ctx.fillText("■ Stage 1 XSmall (95.9 MB)", padL, 15);
  ctx.fillStyle = good;
  ctx.fillText("■ Stage 2 Large v2.0 (538.8 MB)", padL + 175, 15);
}
