// Front-end lifecycle-safe Web Worker clients, effortless input handlers, HiDPI Canvas 2D
// charts (using CSS design tokens resolved via 1x1 canvas), and XSS-safe DOM helpers for
// ModernBERT-Base NLI (onnx-community/ModernBERT-base-nli-ONNX) + Rampart PII Stage 1.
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
  MEASURED_TOKEN_CEILING,
  RAMPART_DTYPE,
  RAMPART_SIZE_MB,
  WASM_DTYPE,
  WASM_SIZE_MB,
} from "./modernbert-nli-core.mjs";

const NLI_WORKER_URL = new URL("./worker.js", import.meta.url);
const RAMPART_WORKER_URL = new URL("../rampart-pii/worker.js", import.meta.url);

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

// ── 1. ModernBERT-Base NLI Worker Client ─────────────────────────────────────

export class ModernBertNliEngine extends FifoWorkerClient {
  constructor({ workerFactory = null } = {}) {
    super({ workerFactory, url: NLI_WORKER_URL, name: "ModernBERT-Base NLI" });
    this.device = "wasm";
    this.dtype = WASM_DTYPE;
    this.sizeMB = WASM_SIZE_MB;
    this.id2label = DEFAULT_ID2LABEL;
    this.maxPositionEmbeddings = MAX_POSITION_EMBEDDINGS;
    this.measuredCeiling = MEASURED_TOKEN_CEILING;
  }

  _info() {
    return {
      device: this.device,
      dtype: this.dtype,
      sizeMB: this.sizeMB,
      id2label: this.id2label,
      maxPositionEmbeddings: this.maxPositionEmbeddings,
      measuredCeiling: this.measuredCeiling,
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
      this.measuredCeiling = msg.measuredCeiling ?? MEASURED_TOKEN_CEILING;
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
      } else {
        job.resolve({
          text: msg.text ?? "",
          hypothesisTemplate: msg.hypothesisTemplate ?? DEFAULT_HYPOTHESIS_TEMPLATE,
          multiLabel: Boolean(msg.multiLabel),
          maxLength: msg.maxLength ?? null,
          premiseTokens: Number(msg.premiseTokens ?? 0),
          tokenCount: Number(msg.tokenCount ?? 0),
          usedTokens: Number(msg.usedTokens ?? 0),
          truncated: Boolean(msg.truncated),
          scored: Array.isArray(msg.scored) ? msg.scored : [],
          nli: Array.isArray(msg.nli) ? msg.nli : [],
          classNames: Array.isArray(msg.classNames) ? msg.classNames : [],
          indices: msg.indices || { entailmentIdx: 0, neutralIdx: 1, contradictionIdx: 2 },
          nanCount: Number(msg.nanCount ?? 0),
          ms: Number(msg.ms ?? 0),
          device: msg.device || this.device,
          dtype: msg.dtype || this.dtype,
        });
      }
      this._pumpQueue();
    } else if (msg.type === "error") {
      this._handleError(msg);
    }
  }

  /** Coalesced load() for onnx-community/ModernBERT-base-nli-ONNX (150.87 MB WASM q8). */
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

  /**
   * Run zero-shot NLI classification off the main thread in strict FIFO order.
   */
  classify(
    text,
    labels,
    {
      hypothesisTemplate = DEFAULT_HYPOTHESIS_TEMPLATE,
      multiLabel = false,
      maxLength = null,
      onItemProgress = null,
    } = {},
  ) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("ModernBERT-Base NLI is not initialised yet."));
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
        maxLength: maxLength ?? null,
      },
      { onItemProgress },
    );
  }

  /** Verify stock pipeline("zero-shot-classification") output matches single-pass NLI math. */
  parity(
    text,
    labels,
    { hypothesisTemplate = DEFAULT_HYPOTHESIS_TEMPLATE, multiLabel = false } = {},
  ) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("ModernBERT-Base NLI is not initialised yet."));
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

// ── 2. Reused Stage 1 Rampart PII Client (../rampart-pii/worker.js) ──────────

export class RampartPiiClient extends FifoWorkerClient {
  constructor({ workerFactory = null } = {}) {
    super({ workerFactory, url: RAMPART_WORKER_URL, name: "Rampart PII" });
    this.device = "wasm";
    this.dtype = RAMPART_DTYPE;
    this.sizeMB = RAMPART_SIZE_MB;
    this.numLabels = 35;
  }

  _info() {
    return {
      device: this.device,
      dtype: this.dtype,
      sizeMB: this.sizeMB,
      numLabels: this.numLabels,
    };
  }

  _onMessage(msg) {
    if (!msg || typeof msg !== "object") return;
    if (msg.type === "progress") {
      this.onProgress?.(msg.p);
    } else if (msg.type === "ready") {
      this.device = msg.device || "wasm";
      this.dtype = msg.dtype || RAMPART_DTYPE;
      this.sizeMB = msg.sizeMB ?? RAMPART_SIZE_MB;
      this.numLabels = msg.numLabels ?? 35;
      this._resolveReady(this._info());
    } else if (msg.type === "result") {
      if (msg.id == null) return;
      const job = this._pending.get(msg.id);
      if (!job) return;
      this._pending.delete(msg.id);
      if (this._inFlight === msg.id) this._inFlight = null;
      job.resolve(msg);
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

  analyze(text, { minScore = 0.5 } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Rampart PII is not initialised yet."));
    }
    const id = ++this._id;
    return this._enqueue({
      type: "analyze",
      id,
      text: String(text ?? ""),
      minScore,
    });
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

const ACCEPTED_EXT_RE = /\.(txt|md|markdown|csv|json)$/i;
const ACCEPTED_MIME_RE = /^(text\/(plain|markdown|csv)|application\/json)$/i;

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
      onReject(`Unsupported file "${raw[0].name || raw[0].type}". Use .txt, .md, .csv, or .json.`);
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
      onReject(`Unsupported file "${raw[0].name || raw[0].type}". Use .txt, .md, .csv, or .json.`);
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
 * Accepts pasted .txt/.md/.csv/.json files OR pasted plain text when outside inputs/textareas.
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

// ── 4. Shared Score / NLI Logit Renderers + Design-Token Canvas Charts ───────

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
          textContent: `${pct.toFixed(1)}%${multiLabel ? " indep." : ""}`,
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
            row.truncated ? " (truncated)" : ""
          }`,
        })
        : null,
    ]);
    frag.append(item);
  });
  container.replaceChildren(el("ul", { className: "nli-bar-list" }, [frag]));
}

/** Render the 3-way NLI logits table / stacked bars per candidate label. */
export function renderNliTable(
  tbody,
  nliRows = [],
  classNames = ["entailment", "neutral", "contradiction"],
) {
  if (!tbody) return;
  if (!nliRows.length) {
    tbody.replaceChildren(
      el("tr", {}, [
        el("td", {
          colspan: "6",
          className: "muted",
          textContent: "Run classification above to inspect raw 3-way NLI logits.",
        }),
      ]),
    );
    return;
  }

  const frag = document.createDocumentFragment();
  const entailIdx = Math.max(0, classNames.findIndex((c) => c.includes("entail")));
  const neutralIdx = Math.max(0, classNames.findIndex((c) => c.includes("neutr")));
  const contraIdx = Math.max(0, classNames.findIndex((c) => c.includes("contra")));

  nliRows.forEach((row) => {
    const eProb = (row.entailmentProb ?? row.probs?.[entailIdx] ?? 0) * 100;
    const nProb = (row.neutralProb ?? row.probs?.[neutralIdx] ?? 0) * 100;
    const cProb = (row.contradictionProb ?? row.probs?.[contraIdx] ?? 0) * 100;
    const eLogit = row.logits?.[entailIdx] ?? 0;
    const nLogit = row.logits?.[neutralIdx] ?? 0;
    const cLogit = row.logits?.[contradictionIndexOr(contraIdx, row.logits)] ?? 0;

    const tr = el("tr", {}, [
      el("td", {}, [el("strong", { textContent: row.label })]),
      el("td", {
        className: "num is-good",
        textContent: `${eProb.toFixed(1)}% (${eLogit.toFixed(2)})`,
      }),
      el("td", { className: "num", textContent: `${nProb.toFixed(1)}% (${nLogit.toFixed(2)})` }),
      el("td", {
        className: "num is-bad",
        textContent: `${cProb.toFixed(1)}% (${cLogit.toFixed(2)})`,
      }),
      el("td", {}, [
        el("div", {
          className: "nli-tri-bar",
          role: "img",
          "aria-label": `${row.label}: ${eProb.toFixed(1)}% entailment, ${
            nProb.toFixed(1)
          }% neutral, ${cProb.toFixed(1)}% contradiction`,
        }, [
          el("span", { className: "seg-entail", style: `inline-size:${eProb.toFixed(1)}%` }),
          el("span", { className: "seg-neutral", style: `inline-size:${nProb.toFixed(1)}%` }),
          el("span", { className: "seg-contra", style: `inline-size:${cProb.toFixed(1)}%` }),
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

function contradictionIndexOr(contraIdx, logits) {
  if (Number.isFinite(logits?.[contraIdx])) return contraIdx;
  return Math.max(0, (logits?.length || 1) - 1);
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
 * Draw a HiDPI Canvas 2D line/bar chart comparing Full ModernBERT RoPE vs 512-tok BERT clip
 * across premise token lengths (used in Basics Length Audit).
 */
export function drawLengthAuditCanvas(canvas, rows = []) {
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
  const good = resolveCssColor("--good", "rgb(21, 108, 50)");
  const bad = resolveCssColor("--bad", "rgb(180, 35, 24)");
  const accent = resolveCssColor("--accent", "rgb(63, 53, 232)");

  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, cssW, cssH);

  const padL = 44;
  const padR = 18;
  const padT = 26;
  const padB = 34;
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
      "Run the Length Audit to plot ModernBERT RoPE vs 512-tok clip.",
      padL + cw / 2,
      padT + ch / 2,
    );
    return;
  }

  const xFor = (i) => padL + (rows.length > 1 ? (i / (rows.length - 1)) * cw : cw / 2);
  const yFor = (score) => padT + ch - Math.max(0, Math.min(1, score)) * ch;

  // 512-clip line
  ctx.strokeStyle = bad;
  ctx.lineWidth = 2;
  ctx.setLineDash([5, 4]);
  ctx.beginPath();
  rows.forEach((r, i) => {
    const x = xFor(i);
    const y = yFor(r.clipTargetScore ?? 0);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();
  ctx.setLineDash([]);

  // Full-context line
  ctx.strokeStyle = good;
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  rows.forEach((r, i) => {
    const x = xFor(i);
    const y = yFor(r.fullTargetScore ?? 0);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();

  // Points + x labels
  ctx.textAlign = "center";
  rows.forEach((r, i) => {
    const x = xFor(i);
    const yf = yFor(r.fullTargetScore ?? 0);
    const yc = yFor(r.clipTargetScore ?? 0);

    ctx.fillStyle = bad;
    ctx.beginPath();
    ctx.arc(x, yc, 4, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = good;
    ctx.beginPath();
    ctx.arc(x, yf, 5, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = color;
    ctx.font = "600 10px ui-monospace, monospace";
    ctx.fillText(`${r.fullTokens} tok`, x, cssH - 12);

    ctx.fillStyle = accent;
    ctx.font = "500 9px ui-monospace, monospace";
    ctx.fillText(`${(r.fullMs / 1000).toFixed(1)}s`, x, Math.max(12, yf - 9));
  });

  // Compact legend
  ctx.textAlign = "left";
  ctx.font = "600 10px ui-monospace, monospace";
  ctx.fillStyle = good;
  ctx.fillText("— Full RoPE context", padL, 14);
  ctx.fillStyle = bad;
  ctx.fillText("-- 512-tok clip", padL + 140, 14);
}
