// Front-end lifecycle-safe Web Worker clients and DOM-only rendering helpers for
// NeuroBERT-NER (10.4 MB q8 WASM, Transformers.js 3.7.5) and Stage 2 MS MARCO MiniLM
// Cross-Encoder Reranker (reusing built ../ms-marco-reranker/worker.js).
//
// Invariants:
//   - Strict outbound FIFO serialization (<= 1 in-flight op per worker).
//   - Worker-identity guards so late messages from terminated workers never corrupt state.
//   - Fatal "error" / "messageerror" teardown so Retry spawns a fresh worker cleanly.
//   - Immediate-reject dispose() tagged with err.isDisposed = true and err.cancelledByEpoch = true
//     so Release from memory never flashes .status.err.
//   - Pure DOM-only node creation (zero HTML string injection) and zero raw hex colors.
//   - Cooperative yieldToMain() (modern-web-guidance: break-up-long-tasks).
//   - Tracked Blob URL cleanup on pagehide.

import {
  buildAnnotatedSegments,
  DEVICE,
  DTYPE,
  SIZE_MB,
  STAGE2_DTYPE,
  STAGE2_SIZE_MB,
} from "./neurobert-core.mjs";

const NEUROBERT_WORKER_URL = new URL("./worker.js", import.meta.url);
const MSMARCO_WORKER_URL = new URL("../ms-marco-reranker/worker.js", import.meta.url);

function makeDisposedError(message) {
  const err = new Error(message || "Model released from memory");
  err.isDisposed = true;
  err.cancelledByEpoch = true;
  return err;
}

export function isDisposedError(err) {
  return Boolean(err && (err.isDisposed === true || err.cancelledByEpoch === true));
}

/** Cooperative main-thread yield (modern-web-guidance: break-up-long-tasks). */
export async function yieldToMain() {
  if (typeof globalThis.scheduler?.yield === "function") {
    await globalThis.scheduler.yield();
    return;
  }
  await new Promise((resolve) => setTimeout(resolve, 0));
}

// ── 1. NeuroBERT-NER Worker Client (Stage 1) ────────────────────────────────

export class NeuroBertEngine {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = DEVICE;
    this.dtype = DTYPE;
    this.sizeMB = SIZE_MB;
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
      ? this._workerFactory(NEUROBERT_WORKER_URL)
      : new Worker(NEUROBERT_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "NeuroBERT-NER worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("NeuroBERT-NER worker sent an unreadable message"));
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
    try {
      this.worker.postMessage(job.payload);
    } catch (err) {
      this._pending.delete(job.id);
      if (this._inFlight === job.id) this._inFlight = null;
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
      this.device = msg.device || DEVICE;
      this.dtype = msg.dtype || DTYPE;
      this.sizeMB = msg.sizeMB ?? SIZE_MB;

      const info = {
        device: this.device,
        dtype: this.dtype,
        sizeMB: this.sizeMB,
        loadMs: msg.loadMs ?? 0,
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
      const err = new Error(msg.message || "NeuroBERT-NER worker error");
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

  /** Coalesced load() for onnx-community/NeuroBERT-NER-ONNX (10.4 MB WASM q8). */
  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) {
      return Promise.resolve({
        device: this.device,
        dtype: this.dtype,
        sizeMB: this.sizeMB,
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

  /** Extract entities off the main thread in strict FIFO order. */
  extract(
    text,
    {
      includeAllTokens = false,
      threshold = 0,
      aggregation = "mean",
      mode = "bio-merged",
      promoteOrphanI = true,
    } = {},
  ) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("NeuroBERT-NER is not initialised yet."));
    }
    const id = ++this._id;
    const payload = {
      type: "extract",
      id,
      text: String(text ?? ""),
      includeAllTokens: Boolean(includeAllTokens),
      threshold: Number(threshold) || 0,
      aggregation,
      mode,
      promoteOrphanI: Boolean(promoteOrphanI),
    };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, resolve, reject });
      this._pumpQueue();
    });
  }

  /** Terminate the worker and immediately reject pending ops with isDisposed=true. */
  dispose(reason = "NeuroBERT-NER released from memory") {
    this._teardownWorker(makeDisposedError(reason), { sendDispose: true });
  }
}

// ── 2. Stage 2 MS MARCO MiniLM Reranker Client (reuses built worker.js) ─────

export class MsMarcoStageClient {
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
      ? this._workerFactory(MSMARCO_WORKER_URL)
      : new Worker(MSMARCO_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "MS MARCO reranker worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("MS MARCO reranker worker sent an unreadable message"));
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
    try {
      this.worker.postMessage(job.payload);
    } catch (err) {
      this._pending.delete(job.id);
      if (this._inFlight === job.id) this._inFlight = null;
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
      const info = { device: this.device, dtype: this.dtype, sizeMB: this.sizeMB };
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
      const err = new Error(msg.message || "MS MARCO reranker worker error");
      if (msg.id != null) {
        const job = this._pending.get(msg.id);
        if (!job) return;
        this._pending.delete(msg.id);
        if (this._inFlight === msg.id) this._inFlight = null;
        job.reject(err);
        this._pumpQueue();
      } else {
        this._teardownWorker(err);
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

  rerank(query, passages) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("MS MARCO reranker is not initialised yet."));
    }
    const id = ++this._id;
    const payload = {
      type: "run",
      id,
      query: String(query ?? ""),
      passages: Array.isArray(passages) ? passages.map((p) => String(p ?? "")) : [],
    };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, resolve, reject });
      this._pumpQueue();
    });
  }

  dispose(reason = "MS MARCO reranker released from memory") {
    this._teardownWorker(makeDisposedError(reason));
  }
}

// ── 3. Safe DOM Construction Helpers (DOM-only node creation) ────────────────

export function el(tag, attrs = null, ...children) {
  const node = document.createElement(tag);
  if (attrs && typeof attrs === "object") {
    for (const [key, val] of Object.entries(attrs)) {
      if (val == null || val === false) continue;
      if (key === "className") {
        node.className = String(val);
      } else if (key === "textContent") {
        node.textContent = String(val);
      } else if (key === "style" && typeof val === "object") {
        Object.assign(node.style, val);
      } else if (key.startsWith("on") && typeof val === "function") {
        node.addEventListener(key.slice(2).toLowerCase(), val);
      } else if (val === true) {
        node.setAttribute(key, "");
      } else {
        node.setAttribute(key, String(val));
      }
    }
  }
  for (const child of children) {
    if (child == null || child === false) continue;
    if (Array.isArray(child)) {
      for (const nested of child) {
        if (nested != null && nested !== false) {
          node.append(typeof nested === "string" ? document.createTextNode(nested) : nested);
        }
      }
    } else {
      node.append(typeof child === "string" ? document.createTextNode(child) : child);
    }
  }
  return node;
}

/**
 * Render annotated document text with interactive, keyboard-accessible entity spans.
 * Uses pure DOM creation (zero HTML string injection).
 */
export function renderAnnotatedDocument(
  container,
  text,
  spans,
  { selectedId = null, onSelect = null, emptyMessage = "Run inference to highlight entities." } =
    {},
) {
  const src = String(text ?? "");
  if (!src.trim()) {
    container.replaceChildren(el("span", { className: "muted" }, emptyMessage));
    return;
  }
  const segments = buildAnnotatedSegments(src, spans);
  const frag = document.createDocumentFragment();

  for (const seg of segments) {
    if (seg.kind === "text") {
      frag.append(document.createTextNode(seg.text));
      continue;
    }
    const s = seg.span;
    const isSelected = selectedId && s.id === selectedId;
    const labelText = `${s.text} — ${s.type} (${(s.score * 100).toFixed(1)}%)`;

    if (typeof onSelect === "function") {
      const btn = el(
        "button",
        {
          type: "button",
          className: `nb-entity nb-grp-${s.group}${isSelected ? " is-selected" : ""}`,
          "data-span-id": s.id,
          "aria-pressed": isSelected ? "true" : "false",
          "aria-label": labelText,
          onClick: () => onSelect(s),
        },
        el("span", { className: "nb-entity-text" }, seg.text),
        el("span", { className: "nb-entity-tag", "aria-hidden": "true" }, s.type),
      );
      frag.append(btn);
    } else {
      const mark = el(
        "mark",
        {
          className: `nb-entity nb-entity-static nb-grp-${s.group}`,
          title: labelText,
        },
        el("span", { className: "nb-entity-text" }, seg.text),
        el("span", { className: "nb-entity-tag" }, s.type),
      );
      frag.append(mark);
    }
  }

  container.replaceChildren(frag);
}

/** Render a compact horizontal OntoNotes class frequency bar chart using design tokens. */
export function renderClassBars(
  container,
  distribution,
  { emptyText = "No entities above threshold." } = {},
) {
  const rows = (Array.isArray(distribution) ? distribution : []).filter((d) => d.count > 0);
  if (!rows.length) {
    container.replaceChildren(el("p", { className: "muted", style: { margin: "0" } }, emptyText));
    return;
  }
  const maxCount = Math.max(...rows.map((r) => r.count), 1);
  const list = el(
    "div",
    { className: "nb-dist-list" },
    ...rows.map((r) => {
      const pct = Math.max(4, Math.round((r.count / maxCount) * 100));
      return el(
        "div",
        { className: "nb-dist-row" },
        el(
          "div",
          { className: "nb-dist-head" },
          el(
            "span",
            { className: `nb-type-code nb-grp-${r.group}` },
            r.type,
          ),
          el(
            "span",
            { className: "nb-mono muted" },
            `${r.count} (${r.sharePct.toFixed(1)}%) · avg ${(r.meanScore * 100).toFixed(1)}%`,
          ),
        ),
        el(
          "div",
          { className: "nb-bar-track", "aria-hidden": "true" },
          el("span", {
            className: `nb-bar-fill nb-grp-${r.group}`,
            style: { inlineSize: `${pct}%` },
          }),
        ),
      );
    }),
  );
  container.replaceChildren(list);
}

/** Render a table body of per-token BIO detections (subwords, tags, scores, offsets). */
export function renderBioTokenRows(
  tbody,
  tokens,
  { emptyCols = 6, emptyText = "Run inference to inspect tokens." } = {},
) {
  const list = Array.isArray(tokens) ? tokens : [];
  if (!list.length) {
    tbody.replaceChildren(
      el("tr", null, el("td", { colspan: String(emptyCols), className: "muted" }, emptyText)),
    );
    return;
  }
  const frag = document.createDocumentFragment();
  for (const tok of list) {
    const scoreStr = Number.isFinite(tok.score) ? `${(tok.score * 100).toFixed(1)}%` : "NaN";
    const offsetStr = tok.start !== null && tok.end !== null ? `${tok.start}..${tok.end}` : "–";
    const groupClass = tok.type ? `nb-grp-${tok.type ? getGroupForToken(tok.type) : "actors"}` : "";
    frag.append(
      el(
        "tr",
        { className: tok.isSubword ? "nb-row-subword" : "" },
        el("td", { className: "nb-mono" }, String(tok.index)),
        el("td", { className: "nb-mono" }, tok.word),
        el(
          "td",
          null,
          el(
            "span",
            { className: tok.entity === "O" ? "nb-tag-o" : `nb-type-code ${groupClass}` },
            tok.entity,
          ),
        ),
        el("td", { className: "nb-mono" }, scoreStr),
        el("td", { className: "nb-mono" }, tok.isSubword ? "yes (##)" : "no"),
        el("td", { className: "nb-mono" }, offsetStr),
      ),
    );
  }
  tbody.replaceChildren(frag);
}

function getGroupForToken(type) {
  if (["PERSON", "ORG", "NORP"].includes(type)) return "actors";
  if (["GPE", "LOC", "FAC"].includes(type)) return "places";
  if (["MONEY", "PERCENT", "QUANTITY", "CARDINAL", "ORDINAL"].includes(type)) return "values";
  if (["DATE", "TIME", "EVENT"].includes(type)) return "temporal";
  return "artifacts";
}

// ── 4. Safe File Upload & Tracked Blob Download Cleanup ─────────────────────

const pendingDownloadUrls = new Set();

export function triggerBlobDownload(content, filename, mimeType = "text/plain;charset=utf-8") {
  const blob = new Blob([content], { type: mimeType });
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
    if (pendingDownloadUrls.has(url)) {
      URL.revokeObjectURL(url);
      pendingDownloadUrls.delete(url);
    }
  }, 15_000);
  return blob.size;
}

export function revokePendingDownloads() {
  for (const url of pendingDownloadUrls) {
    try {
      URL.revokeObjectURL(url);
    } catch {
      // Ignore revoke error during teardown.
    }
  }
  pendingDownloadUrls.clear();
}

export async function readTextFile(file, { maxBytes = 2 * 1024 * 1024 } = {}) {
  if (!file) throw new Error("No file selected.");
  if (file.size > maxBytes) {
    throw new Error(
      `File "${file.name}" is ${(file.size / (1024 * 1024)).toFixed(1)} MB (limit ${
        (maxBytes / (1024 * 1024)).toFixed(0)
      } MB).`,
    );
  }
  return await file.text();
}

export function wireTextFileDrop({ dropZone, fileInput, onFiles }) {
  if (fileInput) {
    fileInput.addEventListener("change", async () => {
      const files = Array.from(fileInput.files || []);
      fileInput.value = "";
      if (files.length) await onFiles(files);
    });
  }
  if (!dropZone) return;
  const prevent = (e) => {
    e.preventDefault();
    e.stopPropagation();
  };
  dropZone.addEventListener("dragenter", (e) => {
    prevent(e);
    dropZone.classList.add("is-dragover");
  });
  dropZone.addEventListener("dragover", (e) => {
    prevent(e);
    dropZone.classList.add("is-dragover");
  });
  dropZone.addEventListener("dragleave", (e) => {
    prevent(e);
    if (!dropZone.contains(e.relatedTarget)) {
      dropZone.classList.remove("is-dragover");
    }
  });
  dropZone.addEventListener("drop", async (e) => {
    prevent(e);
    dropZone.classList.remove("is-dragover");
    const files = Array.from(e.dataTransfer?.files || []);
    if (files.length) await onFiles(files);
  });
}
