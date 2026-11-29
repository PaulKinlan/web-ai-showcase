// Front-end lifecycle-safe Web Worker clients, effortless file/drop/paste handlers,
// HiDPI Canvas 2D visualizers (raw logit spectrum, sigmoid calibration curve,
// 128->512 SentencePiece budget chart, Stage 1 -> Stage 2 Rank-Shift Waterfall),
// and DOM-only renderers for BAAI/bge-reranker-large -> Xenova/bge-reranker-large.
//
// Invariants:
// - Strict outbound FIFO serialization (<= 1 in-flight op per worker).
// - Worker-identity guards so late messages from terminated workers never corrupt state.
// - Fatal "error" / "messageerror" and load-phase error teardown so Retry spawns a clean worker.
// - Immediate-reject dispose() tagged with err.isDisposed = true so Release never flashes .status.err.
// - Tracked Blob URL cleanup on pagehide.
// - ZERO HTML string injection and ZERO raw hex color literals anywhere.

import {
  countNonFinite,
  DEFAULT_ID2LABEL,
  MAX_CONTEXT_TOKENS,
  resolveId2LabelNames,
  sigmoid,
  STAGE1_DTYPE,
  STAGE1_SIZE_MB,
  WASM_DTYPE,
  WASM_SIZE_MB,
} from "./bge-reranker-large-core.mjs";

const RERANKER_WORKER_URL = new URL("./worker.js", import.meta.url);
const E5_WORKER_URL = new URL("../multilingual-e5-small/worker.js", import.meta.url);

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

  _enqueue(payload) {
    return new Promise((resolve, reject) => {
      this._queue.push({ id: payload.id, payload, resolve, reject });
      this._pumpQueue();
    });
  }

  dispose(reason = `${this._name} released from memory`) {
    this._teardownWorker(makeDisposedError(reason), { sendDispose: true });
  }
}

// ── 1. BGE-reranker-large Cross-Encoder Worker Client ────────────────────────

export class BgeRerankerLargeClient extends FifoWorkerClient {
  constructor({ workerFactory = null } = {}) {
    super({ workerFactory, url: RERANKER_WORKER_URL, name: "BGE-reranker-large" });
    this.device = "wasm";
    this.dtype = WASM_DTYPE;
    this.sizeMB = WASM_SIZE_MB;
    this.id2label = DEFAULT_ID2LABEL;
    this.classNames = resolveId2LabelNames(DEFAULT_ID2LABEL);
    this.maxContextTokens = MAX_CONTEXT_TOKENS;
  }

  _info() {
    return {
      device: this.device,
      dtype: this.dtype,
      sizeMB: this.sizeMB,
      id2label: this.id2label,
      classNames: this.classNames,
      maxContextTokens: this.maxContextTokens,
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
      this.classNames = Array.isArray(msg.classNames)
        ? msg.classNames
        : resolveId2LabelNames(this.id2label);
      this.maxContextTokens = msg.maxContextTokens ?? MAX_CONTEXT_TOKENS;
      this._resolveReady(this._info());
    } else if (msg.type === "result" || msg.type === "budget_result") {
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

  /** Coalesced load() for Xenova/bge-reranker-large (580.04 MB WASM q8). */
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

  /** Score (query, passage) pairs off the main thread in strict FIFO order. */
  rerank(query, passages, { maxLength = MAX_CONTEXT_TOKENS, includeTokens = true } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("BGE-reranker-large is not initialised yet."));
    }
    const q = String(query ?? "");
    const list = (Array.isArray(passages) ? passages : []).map((p) => String(p ?? "").trim())
      .filter(
        Boolean,
      );
    if (!q.trim()) return Promise.reject(new Error("Enter a search query before reranking."));
    if (list.length < 2) {
      return Promise.reject(new Error("Provide at least 2 candidate passages to rerank."));
    }
    const id = ++this._id;
    return this._enqueue({
      type: "run",
      id,
      query: q,
      passages: list,
      maxLength,
      includeTokens: Boolean(includeTokens),
    });
  }

  /** Measure raw logit shift across 128->512 SentencePiece max_length budgets. */
  budgetAudit(query, passage, { budgets = [128, 256, 384, 512] } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("BGE-reranker-large is not initialised yet."));
    }
    const q = String(query ?? "");
    const p = String(passage ?? "");
    if (!q.trim() || !p.trim()) {
      return Promise.reject(new Error("Provide both a query and a passage for the budget audit."));
    }
    const id = ++this._id;
    return this._enqueue({
      type: "budget_audit",
      id,
      query: q,
      passage: p,
      budgets,
    });
  }
}

// ── 2. Reused Stage 1 Multilingual E5-small Retriever Client ─────────────────

export class MultilingualE5Client extends FifoWorkerClient {
  constructor({ workerFactory = null } = {}) {
    super({ workerFactory, url: E5_WORKER_URL, name: "Multilingual E5-small" });
    this.device = "wasm";
    this.dtype = STAGE1_DTYPE;
    this.sizeMB = STAGE1_SIZE_MB;
  }

  _info() {
    return {
      device: this.device,
      dtype: this.dtype,
      sizeMB: this.sizeMB,
    };
  }

  _onMessage(msg) {
    if (!msg || typeof msg !== "object") return;
    if (msg.type === "progress") {
      this.onProgress?.(msg.p);
    } else if (msg.type === "ready") {
      this.device = msg.device || "wasm";
      this._resolveReady(this._info());
    } else if (msg.type === "embed" || msg.type === "result") {
      if (msg.id == null) return;
      const job = this._pending.get(msg.id);
      if (!job) return;
      this._pending.delete(msg.id);
      if (this._inFlight === msg.id) this._inFlight = null;
      const vectors = Array.isArray(msg.vectors) ? msg.vectors : [];
      let nanCount = 0;
      for (const vec of vectors) nanCount += countNonFinite(vec);
      job.resolve({
        vectors,
        sims: Array.isArray(msg.sims) ? msg.sims : [],
        ms: Number(msg.ms ?? 0),
        device: msg.device || this.device,
        nanCount,
      });
      this._pumpQueue();
    } else if (msg.type === "error") {
      this._handleError(msg);
    }
  }

  /** Coalesced load() reusing ../multilingual-e5-small/worker.js. */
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

  /** Embed query + passage items with E5's mandatory query:/passage: prefixes. */
  embed(items) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Multilingual E5-small is not initialised yet."));
    }
    const clean = (Array.isArray(items) ? items : [])
      .map((it) => ({
        text: String(it?.text ?? "").trim(),
        kind: it?.kind === "passage" ? "passage" : "query",
      }))
      .filter((it) => it.text);
    if (!clean.length) {
      return Promise.reject(new Error("Provide texts to embed with Stage 1."));
    }
    const id = ++this._id;
    return this._enqueue({
      type: "embed",
      id,
      items: clean,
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

export function isAcceptedCorpusFile(file) {
  if (!file) return false;
  if (ACCEPTED_EXT_RE.test(String(file.name || ""))) return true;
  if (file.type && ACCEPTED_MIME_RE.test(file.type)) return true;
  return false;
}

/**
 * Wire a full-hitbox <input type="file"> + drag-and-drop zone WITHOUT stopPropagation(),
 * clearing drag state via capture-phase window drop/dragend listeners.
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
    const valid = raw.filter(isAcceptedCorpusFile);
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
    const valid = raw.filter(isAcceptedCorpusFile);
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
          if (f && isAcceptedCorpusFile(f)) files.push(f);
        }
      }
    }
    if (!files.length && cd.files && cd.files.length) {
      for (const f of cd.files) {
        if (isAcceptedCorpusFile(f)) files.push(f);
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

// ── 4. Shared DOM Renderers & HiDPI Canvas 2D Visualizers ────────────────────

/** Render reranked passages via DOM builders only (raw logit, sigmoid, softmax, lexical overlap). */
export function renderRankedPassages(container, ranked = []) {
  if (!container) return;
  if (!ranked.length) {
    container.replaceChildren(
      el("p", {
        className: "muted",
        textContent: "Run reranking above to inspect raw relevance logits and probabilities.",
      }),
    );
    return;
  }
  const logits = ranked.map((r) => r.logit);
  const lo = Math.min(...logits);
  const hi = Math.max(...logits);
  const span = hi - lo || 1;

  const frag = document.createDocumentFragment();
  ranked.forEach((r, idx) => {
    const relPct = Math.max(4, Math.min(100, ((r.logit - lo) / span) * 100));
    const moved = r.idx !== idx;
    const moveLabel = moved ? `was #${r.idx + 1}` : "unchanged";
    const card = el("li", { className: `rr-card${idx === 0 ? " is-top" : ""}` }, [
      el("div", { className: "rr-head" }, [
        el("span", { className: "rr-rank" }, [
          el("span", { className: "rr-pill", textContent: `#${idx + 1}` }),
          document.createTextNode(` ${moveLabel}`),
        ]),
        el("span", {
          className: `rr-logit ${r.logit >= 0 ? "is-good" : "is-muted"}`,
          textContent: `logit ${r.logit >= 0 ? "+" : ""}${r.logit.toFixed(3)} · σ ${
            (r.prob * 100).toFixed(1)
          }%`,
        }),
      ]),
      el("p", { className: "rr-passage", dir: "auto", textContent: r.passage }),
      el("div", { className: "rr-bar-track" }, [
        el("div", { className: "rr-bar-fill", style: `inline-size:${relPct.toFixed(1)}%` }),
      ]),
      el("p", {
        className: "rr-meta",
        textContent: `softmax ${((r.softmaxProb ?? 0) * 100).toFixed(1)}% · lexical overlap ${
          (r.lexical * 100).toFixed(0)
        }% · pair ${r.keptTokens ?? 0}/${r.untruncatedTokens ?? 0} tok${
          r.truncated ? ` (${r.droppedTokens} truncated)` : ""
        }`,
      }),
    ]);
    frag.append(card);
  });
  container.replaceChildren(el("ul", { className: "rr-list" }, [frag]));
}

/** Render side-by-side Before/After and Cross-Encoder vs Lexical-Overlap comparisons. */
export function renderBeforeAfterAndContrast(
  beforeAfterEl,
  contrastEl,
  original = [],
  ranked = [],
) {
  const shorten = (s) => (s.length > 58 ? s.slice(0, 57) + "…" : s);
  const rankOf = new Map(ranked.map((r, i) => [r.idx, i]));

  if (beforeAfterEl) {
    const beforeCol = el("div", { className: "rr-comp-col" }, [
      el("h4", { textContent: "Before — original candidate order" }),
      ...original.map((r, i) => {
        const to = rankOf.get(r.idx) ?? i;
        const delta = i - to;
        const tag = delta > 0 ? `↑ #${to + 1}` : delta < 0 ? `↓ #${to + 1}` : "–";
        const cls = delta > 0 ? "rr-move is-good" : "rr-move";
        return el("div", { className: "rr-comp-item" }, [
          el("span", { className: "rr-comp-idx", textContent: `#${i + 1}` }),
          el("span", { className: "rr-comp-txt", dir: "auto", textContent: shorten(r.passage) }),
          el("span", { className: cls, textContent: tag }),
        ]);
      }),
    ]);
    const afterCol = el("div", { className: "rr-comp-col" }, [
      el("h4", { textContent: "After — bge-reranker-large cross-encoder" }),
      ...ranked.map((r, i) =>
        el("div", { className: `rr-comp-item${i === 0 ? " is-top" : ""}` }, [
          el("span", { className: "rr-comp-idx", textContent: `#${i + 1}` }),
          el("span", { className: "rr-comp-txt", dir: "auto", textContent: shorten(r.passage) }),
          el("span", {
            className: "rr-move",
            textContent: r.idx !== i ? `was #${r.idx + 1}` : "–",
          }),
        ])
      ),
    ]);
    beforeAfterEl.replaceChildren(beforeCol, afterCol);
  }

  if (contrastEl) {
    const byLex = [...ranked].sort((a, b) => (b.lexical - a.lexical) || (b.logit - a.logit));
    const ceCol = el("div", { className: "rr-comp-col" }, [
      el("h4", { textContent: "Cross-encoder rank (raw logit)" }),
      ...ranked.map((r, i) =>
        el("div", { className: `rr-comp-item${i === 0 ? " is-top" : ""}` }, [
          el("span", { className: "rr-comp-idx", textContent: `#${i + 1}` }),
          el("span", { className: "rr-comp-txt", dir: "auto", textContent: shorten(r.passage) }),
          el("span", {
            className: "rr-move",
            textContent: `${r.logit >= 0 ? "+" : ""}${r.logit.toFixed(2)}`,
          }),
        ])
      ),
    ]);
    const lexCol = el("div", { className: "rr-comp-col" }, [
      el("h4", { textContent: "Naive lexical-overlap rank" }),
      ...byLex.map((r, i) =>
        el("div", { className: "rr-comp-item" }, [
          el("span", { className: "rr-comp-idx", textContent: `#${i + 1}` }),
          el("span", { className: "rr-comp-txt", dir: "auto", textContent: shorten(r.passage) }),
          el("span", { className: "rr-move", textContent: `${(r.lexical * 100).toFixed(0)}%` }),
        ])
      ),
    ]);
    contrastEl.replaceChildren(ceCol, lexCol);
  }
}

/** Render 250k XLM-RoBERTa SentencePiece joint-pair tokens ([<s> query </s></s> passage </s>]). */
export function renderSentencePieceChips(container, pieces = []) {
  if (!container) return;
  if (!pieces.length) {
    container.replaceChildren(
      el("span", {
        className: "muted",
        textContent: "Run reranking above to inspect the joint SentencePiece pair tokens.",
      }),
    );
    return;
  }
  const frag = document.createDocumentFragment();
  for (const p of pieces) {
    const cls = p.isSpecial
      ? "rr-sp-chip is-special"
      : p.isUnknown
      ? "rr-sp-chip is-unk"
      : "rr-sp-chip";
    frag.append(
      el("span", {
        className: cls,
        title: `pos=${p.index} · id=${p.id} · token=${p.token}`,
        textContent: p.token,
      }),
    );
  }
  container.replaceChildren(frag);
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

/** HiDPI Canvas 2D horizontal raw-logit spectrum showing positive vs negative margin around z=0. */
export function drawLogitSpectrumCanvas(canvas, ranked = []) {
  if (!canvas) return;
  const cssW = Math.max(280, Math.round(canvas.clientWidth || 640));
  const rowH = 26;
  const padT = 26;
  const padB = 26;
  const cssH = Math.max(150, padT + padB + Math.max(2, ranked.length) * rowH);
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  if (canvas.width !== cssW * dpr || canvas.height !== cssH * dpr) {
    canvas.width = cssW * dpr;
    canvas.height = cssH * dpr;
  }
  canvas.style.blockSize = `${cssH}px`;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  const bg = resolveCssColor("--bg-raised", "rgb(255, 255, 255)");
  const border = resolveCssColor("--border", "rgb(226, 221, 211)");
  const muted = resolveCssColor("--muted", "rgb(87, 83, 78)");
  const color = resolveCssColor("--color", "rgb(25, 24, 22)");
  const good = resolveCssColor("--good", "rgb(21, 108, 50)");
  const bad = resolveCssColor("--bad", "rgb(185, 28, 28)");

  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, cssW, cssH);

  if (!ranked.length) {
    ctx.fillStyle = muted;
    ctx.font = "500 12px system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("Run reranking to plot the raw logit spectrum around z = 0.", cssW / 2, cssH / 2);
    return;
  }

  const padL = 56;
  const padR = 74;
  const cw = Math.max(80, cssW - padL - padR);
  const absMax = Math.max(3, ...ranked.map((r) => Math.abs(r.logit))) * 1.15;
  const zeroX = padL + cw / 2;

  ctx.strokeStyle = border;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(zeroX, padT - 6);
  ctx.lineTo(zeroX, cssH - padB + 4);
  ctx.stroke();

  ctx.font = "600 10px ui-monospace, monospace";
  ctx.fillStyle = muted;
  ctx.textAlign = "center";
  ctx.fillText("z = 0 (σ = 50%)", zeroX, 14);
  ctx.textAlign = "left";
  ctx.fillText(`-${absMax.toFixed(1)}`, padL, cssH - 8);
  ctx.textAlign = "right";
  ctx.fillText(`+${absMax.toFixed(1)}`, padL + cw, cssH - 8);

  ranked.forEach((r, idx) => {
    const y = padT + idx * rowH + 4;
    const barH = 16;
    const norm = Math.max(-1, Math.min(1, r.logit / absMax));
    const dx = norm * (cw / 2);
    ctx.fillStyle = color;
    ctx.font = "600 11px ui-monospace, monospace";
    ctx.textAlign = "right";
    ctx.fillText(`#${idx + 1}`, padL - 8, y + 12);

    ctx.fillStyle = r.logit >= 0 ? good : bad;
    const rx = dx >= 0 ? zeroX : zeroX + dx;
    const rw = Math.max(2, Math.abs(dx));
    ctx.fillRect(rx, y, rw, barH);

    ctx.fillStyle = color;
    ctx.textAlign = "left";
    ctx.font = "500 10px ui-monospace, monospace";
    ctx.fillText(`${r.logit >= 0 ? "+" : ""}${r.logit.toFixed(2)}`, padL + cw + 8, y + 12);
  });
}

/** HiDPI Canvas 2D logistic sigmoid curve showing where current candidates sit on sigma(z). */
export function drawSigmoidCurveCanvas(canvas, ranked = []) {
  if (!canvas) return;
  const cssW = Math.max(280, Math.round(canvas.clientWidth || 640));
  const cssH = 210;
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
  const bad = resolveCssColor("--bad", "rgb(185, 28, 28)");

  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, cssW, cssH);

  const padL = 46;
  const padR = 20;
  const padT = 22;
  const padB = 30;
  const cw = cssW - padL - padR;
  const ch = cssH - padT - padB;
  const zMin = -12;
  const zMax = 12;
  const toX = (z) => padL + ((Math.max(zMin, Math.min(zMax, z)) - zMin) / (zMax - zMin)) * cw;
  const toY = (p) => padT + (1 - p) * ch;

  ctx.strokeStyle = border;
  ctx.lineWidth = 1;
  ctx.font = "500 10px ui-monospace, monospace";
  ctx.fillStyle = muted;
  ctx.textAlign = "right";
  for (const pct of [0, 0.5, 1]) {
    const y = toY(pct);
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(padL + cw, y);
    ctx.stroke();
    ctx.fillText(`${Math.round(pct * 100)}%`, padL - 6, y + 3);
  }
  ctx.textAlign = "center";
  for (const zTick of [-12, -6, 0, 6, 12]) {
    const x = toX(zTick);
    ctx.beginPath();
    ctx.moveTo(x, padT);
    ctx.lineTo(x, padT + ch);
    ctx.stroke();
    ctx.fillText(String(zTick), x, cssH - 10);
  }

  ctx.strokeStyle = accent;
  ctx.lineWidth = 2;
  ctx.beginPath();
  for (let i = 0; i <= 80; i++) {
    const z = zMin + ((zMax - zMin) * i) / 80;
    const x = toX(z);
    const y = toY(sigmoid(z));
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.stroke();

  ranked.forEach((r, idx) => {
    const x = toX(r.logit);
    const y = toY(r.prob);
    ctx.fillStyle = idx === 0 ? good : bad;
    ctx.beginPath();
    ctx.arc(x, y, idx === 0 ? 5.5 : 4, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = color;
    ctx.font = "600 10px ui-monospace, monospace";
    ctx.textAlign = "center";
    ctx.fillText(`#${idx + 1}`, x, Math.max(padT + 10, y - 9));
  });
}

/** HiDPI Canvas 2D bar chart plotting raw logit across 128->512 SentencePiece budgets. */
export function drawBudgetAuditCanvas(canvas, rows = []) {
  if (!canvas) return;
  const cssW = Math.max(280, Math.round(canvas.clientWidth || 640));
  const cssH = 210;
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
  const bad = resolveCssColor("--bad", "rgb(185, 28, 28)");

  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, cssW, cssH);

  const padL = 48;
  const padR = 16;
  const padT = 24;
  const padB = 34;
  const cw = cssW - padL - padR;
  const ch = cssH - padT - padB;

  if (!rows.length) {
    ctx.fillStyle = muted;
    ctx.font = "500 12px system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(
      "Run the 128 → 512 SentencePiece budget audit to plot truncation drift.",
      cssW / 2,
      cssH / 2,
    );
    return;
  }

  const maxAbs = Math.max(4, ...rows.map((r) => Math.abs(r.logit))) * 1.2;
  const zeroY = padT + ch / 2;
  ctx.strokeStyle = border;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(padL, zeroY);
  ctx.lineTo(padL + cw, zeroY);
  ctx.stroke();

  ctx.font = "500 10px ui-monospace, monospace";
  ctx.fillStyle = muted;
  ctx.textAlign = "right";
  ctx.fillText(`+${maxAbs.toFixed(0)}`, padL - 6, padT + 6);
  ctx.fillText("0", padL - 6, zeroY + 3);
  ctx.fillText(`-${maxAbs.toFixed(0)}`, padL - 6, padT + ch);

  const slotW = cw / rows.length;
  const barW = Math.max(18, Math.min(48, slotW * 0.45));
  rows.forEach((r, idx) => {
    const cx = padL + idx * slotW + slotW / 2;
    const h = (Math.abs(r.logit) / maxAbs) * (ch / 2);
    const y = r.logit >= 0 ? zeroY - h : zeroY;
    ctx.fillStyle = r.logit >= 0 ? good : bad;
    ctx.fillRect(cx - barW / 2, y, barW, Math.max(3, h));

    ctx.fillStyle = color;
    ctx.textAlign = "center";
    ctx.font = "600 10px ui-monospace, monospace";
    ctx.fillText(
      `${r.logit >= 0 ? "+" : ""}${r.logit.toFixed(2)}`,
      cx,
      r.logit >= 0 ? y - 6 : y + h + 12,
    );
    ctx.fillStyle = muted;
    ctx.fillText(`${r.maxLength} tok`, cx, cssH - 10);
  });
}

/** HiDPI Canvas 2D bump/waterfall chart showing Stage 1 (E5) -> Stage 2 (BGE) rank shifts. */
export function drawRankShiftWaterfallCanvas(canvas, rows = []) {
  if (!canvas) return;
  const cssW = Math.max(280, Math.round(canvas.clientWidth || 640));
  const rowStep = 30;
  const padT = 30;
  const padB = 22;
  const cssH = Math.max(190, padT + padB + Math.max(2, rows.length) * rowStep);
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  if (canvas.width !== cssW * dpr || canvas.height !== cssH * dpr) {
    canvas.width = cssW * dpr;
    canvas.height = cssH * dpr;
  }
  canvas.style.blockSize = `${cssH}px`;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  const bg = resolveCssColor("--bg-raised", "rgb(255, 255, 255)");
  const muted = resolveCssColor("--muted", "rgb(87, 83, 78)");
  const color = resolveCssColor("--color", "rgb(25, 24, 22)");
  const accent = resolveCssColor("--accent", "rgb(63, 53, 232)");
  const good = resolveCssColor("--good", "rgb(21, 108, 50)");
  const warn = resolveCssColor("--warn", "rgb(161, 98, 7)");

  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, cssW, cssH);

  if (!rows.length) {
    ctx.fillStyle = muted;
    ctx.font = "500 12px system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(
      "Run Stage 1 → Stage 2 above to plot the rank-shift waterfall.",
      cssW / 2,
      cssH / 2,
    );
    return;
  }

  const leftX = Math.round(cssW * 0.24);
  const rightX = Math.round(cssW * 0.76);
  ctx.font = "600 10px ui-monospace, monospace";
  ctx.fillStyle = muted;
  ctx.textAlign = "right";
  ctx.fillText("Stage 1 (E5)", leftX - 8, 16);
  ctx.textAlign = "left";
  ctx.fillText("Stage 2 (BGE-large)", rightX + 8, 16);

  for (const r of rows) {
    const y1 = padT + (r.stage1Rank - 1) * rowStep + 10;
    const y2 = padT + (r.stage2Rank - 1) * rowStep + 10;
    const stroke = r.rankDelta > 0 ? good : r.rankDelta < 0 ? warn : accent;

    ctx.strokeStyle = stroke;
    ctx.lineWidth = r.rankDelta !== 0 ? 2.4 : 1.5;
    ctx.beginPath();
    ctx.moveTo(leftX, y1);
    const midX = (leftX + rightX) / 2;
    ctx.bezierCurveTo(midX, y1, midX, y2, rightX, y2);
    ctx.stroke();

    ctx.fillStyle = stroke;
    ctx.beginPath();
    ctx.arc(leftX, y1, 4, 0, Math.PI * 2);
    ctx.arc(rightX, y2, 4, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = color;
    ctx.font = "600 10px ui-monospace, monospace";
    ctx.textAlign = "right";
    ctx.fillText(`#${r.stage1Rank} ${r.id}`, leftX - 10, y1 + 3);
    ctx.textAlign = "left";
    const deltaTxt = r.rankDelta > 0
      ? ` (+${r.rankDelta})`
      : r.rankDelta < 0
      ? ` (${r.rankDelta})`
      : "";
    ctx.fillText(`#${r.stage2Rank} ${r.id}${deltaTxt}`, rightX + 10, y2 + 3);
  }
}
