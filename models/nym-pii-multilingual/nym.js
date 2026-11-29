// Lifecycle-safe Web Worker clients, drag-drop/paste wiring, and XSS-safe DOM helpers
// for Nym Multilingual ModernBERT PII Detection & Redaction.
//
// Invariants:
// - Strict outbound FIFO serialization (<= 1 in-flight op per worker) on both clients.
// - Worker-identity guards so late messages from terminated workers never corrupt state.
// - Crash teardown on "error" / "messageerror" / load-phase failure so Retry spawns cleanly.
// - dispose() rejects waiters immediately with err.isDisposed = true so Release never flashes .status.err.
// - Zero HTML string injection anywhere; pure document.createElement + textContent.

import {
  DEFAULT_CONFIDENCE_THRESHOLD,
  ENTITY_TYPE_MAP,
  ID2LABEL,
  MAX_TOKENS,
  NUM_LABELS,
  STAGE2_DTYPE,
  STAGE2_SIZE_MB,
  WASM_DTYPE,
  WASM_SIZE_MB,
} from "./nym-core.mjs";

const NYM_WORKER_URL = new URL("./worker.js", import.meta.url);
const ZERO_SHOT_WORKER_URL = new URL("../zero-shot-text/worker.js", import.meta.url);

export function makeDisposedError(message = "Model released from memory") {
  const err = new Error(message);
  err.isDisposed = true;
  return err;
}

class FifoWorkerClient {
  constructor({ workerFactory = null, url, name, defaultMeta = {} }) {
    this._workerFactory = workerFactory;
    this._url = url;
    this._name = name;
    this.worker = null;
    this.ready = false;
    this.device = "wasm";
    this.dtype = defaultMeta.dtype || "wasm";
    this.sizeMB = defaultMeta.sizeMB ?? 0;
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
      this._teardown(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      e?.preventDefault?.();
      onFatal(new Error(e?.message || `${this._name} worker crashed or failed to start`));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error(`${this._name} worker sent an unreadable message`));
    });

    this.worker = worker;
    return worker;
  }

  _teardown(err, { sendDispose = false } = {}) {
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

    const waiters = this._loadWaiters;
    this._loadWaiters = [];
    const pending = [...this._pending.values()];
    this._pending.clear();
    this._inFlight = null;
    const queued = this._queue;
    this._queue = [];
    for (const item of [...waiters, ...pending, ...queued]) {
      item.reject(err);
    }
  }

  _pumpQueue() {
    while (this._inFlight == null && this._queue.length && this.worker && this.ready) {
      const job = this._queue.shift();
      this._inFlight = job.id;
      this._pending.set(job.id, job);
      try {
        this.worker.postMessage(job.payload);
        return;
      } catch (err) {
        this._pending.delete(job.id);
        this._inFlight = null;
        job.reject(err instanceof Error ? err : new Error(String(err)));
      }
    }
  }

  _settle(id, fn) {
    const job = this._pending.get(id);
    if (!job) return;
    this._pending.delete(id);
    if (this._inFlight === id) this._inFlight = null;
    fn(job);
    this._pumpQueue();
  }

  _readyPayload(msg) {
    return {
      device: this.device,
      dtype: this.dtype,
      sizeMB: this.sizeMB,
      ...(msg || {}),
    };
  }

  _onMessage(msg) {
    if (!msg || typeof msg !== "object") return;
    if (msg.type === "progress") {
      this.onProgress?.(msg.p);
      return;
    }
    if (msg.type === "ready") {
      this.ready = true;
      this._loading = false;
      this.device = msg.device || this.device;
      this.dtype = msg.dtype || this.dtype;
      this.sizeMB = msg.sizeMB ?? this.sizeMB;
      const info = this._readyPayload(msg);
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      for (const w of waiters) w.resolve(info);
      this._pumpQueue();
      return;
    }
    if (msg.type === "result" || msg.type === "batchResult") {
      if (msg.id != null) this._settle(msg.id, (job) => job.resolve(msg));
      return;
    }
    if (msg.type === "error") {
      const err = new Error(msg.message || `${this._name} worker error`);
      if (msg.id != null) {
        this._settle(msg.id, (job) => job.reject(err));
      } else if (!this.ready || this._loadWaiters.length > 0) {
        this._teardown(err);
      } else if (this._inFlight != null) {
        this._settle(this._inFlight, (job) => job.reject(err));
      }
    }
  }

  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) {
      return Promise.resolve(this._readyPayload());
    }
    const worker = this._ensureWorker();
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (!this._loading) {
        this._loading = true;
        worker.postMessage({ type: "load" });
      }
    });
  }

  _enqueue(payload) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error(`${this._name} is not initialised yet.`));
    }
    const id = ++this._id;
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload: { ...payload, id }, resolve, reject });
      this._pumpQueue();
    });
  }

  dispose(reason = `${this._name} released from memory`) {
    this._teardown(makeDisposedError(reason), { sendDispose: true });
  }
}

export class NymPiiEngine extends FifoWorkerClient {
  constructor({ workerFactory = null } = {}) {
    super({
      workerFactory,
      url: NYM_WORKER_URL,
      name: "Nym Multilingual PII",
      defaultMeta: { dtype: WASM_DTYPE, sizeMB: WASM_SIZE_MB },
    });
    this.numLabels = NUM_LABELS;
    this.maxTokens = MAX_TOKENS;
    this.id2label = ID2LABEL;
  }

  _readyPayload(msg) {
    if (msg?.numLabels) this.numLabels = msg.numLabels;
    if (msg?.maxTokens) this.maxTokens = msg.maxTokens;
    if (msg?.id2label) this.id2label = msg.id2label;
    return {
      ...super._readyPayload(msg),
      numLabels: this.numLabels,
      maxTokens: this.maxTokens,
      id2label: this.id2label,
    };
  }

  analyze(text, { minScore = DEFAULT_CONFIDENCE_THRESHOLD, aggregationStrategy = "simple" } = {}) {
    return this._enqueue({
      type: "analyze",
      text: String(text ?? ""),
      minScore,
      aggregationStrategy,
    });
  }

  analyzeBatch(
    texts,
    { minScore = DEFAULT_CONFIDENCE_THRESHOLD, aggregationStrategy = "simple" } = {},
  ) {
    const list = (Array.isArray(texts) ? texts : [texts]).map((t) => String(t ?? ""));
    return this._enqueue({
      type: "analyzeBatch",
      texts: list,
      minScore,
      aggregationStrategy,
    });
  }
}

export class ZeroShotComplianceClient extends FifoWorkerClient {
  constructor({ workerFactory = null } = {}) {
    super({
      workerFactory,
      url: ZERO_SHOT_WORKER_URL,
      name: "DeBERTa-v3 Zero-Shot NLI",
      defaultMeta: { dtype: STAGE2_DTYPE, sizeMB: STAGE2_SIZE_MB },
    });
  }

  classify(text, labels, multiLabel = true) {
    const cleanLabels = (Array.isArray(labels) ? labels : String(labels ?? "").split(","))
      .map((l) => String(l ?? "").trim())
      .filter(Boolean);
    if (!cleanLabels.length) {
      return Promise.reject(new Error("Provide at least one compliance candidate label."));
    }
    return this._enqueue({
      type: "run",
      text: String(text ?? ""),
      labels: cleanLabels,
      multiLabel: Boolean(multiLabel),
    });
  }
}

// ── DOM-only rendering helpers ───────────────────────────────────────────────

export function el(tag, props = {}, children = []) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(props || {})) {
    if (v == null || v === false) continue;
    if (k === "className") node.className = String(v);
    else if (k === "textContent") node.textContent = String(v);
    else if (k === "dataset" && typeof v === "object") {
      for (const [dk, dv] of Object.entries(v)) {
        if (dv != null) node.dataset[dk] = String(dv);
      }
    } else if (k === "style" && typeof v === "object") {
      for (const [sk, sv] of Object.entries(v)) {
        if (sv != null) node.style[sk] = String(sv);
      }
    } else if (k.startsWith("on") && typeof v === "function") {
      node.addEventListener(k.slice(2), v);
    } else if (k in node && !k.includes("-") && k !== "list" && k !== "role") {
      node[k] = v;
    } else {
      node.setAttribute(k, v === true ? "" : String(v));
    }
  }
  const list = Array.isArray(children) ? children : [children];
  for (const child of list) {
    if (child == null || child === false) continue;
    if (typeof child === "string" || typeof child === "number") {
      node.append(document.createTextNode(String(child)));
    } else {
      node.append(child);
    }
  }
  return node;
}

/**
 * Render source text with semantic <mark> PII highlights using pure DOM nodes.
 */
export function renderHighlightedText(container, text, spans, { showTags = true } = {}) {
  const src = String(text ?? "");
  const sorted = (Array.isArray(spans) ? spans : [])
    .filter((s) => s && typeof s.start === "number" && typeof s.end === "number" && s.end > s.start)
    .slice()
    .sort((a, b) => a.start - b.start);

  const frag = document.createDocumentFragment();
  let cursor = 0;

  for (const span of sorted) {
    if (span.start < cursor) continue;
    if (span.start > cursor) {
      frag.append(document.createTextNode(src.slice(cursor, span.start)));
    }
    const meta = ENTITY_TYPE_MAP[span.type];
    const group = span.group || meta?.group || "identity";
    const scorePct = Math.round((span.score ?? 0) * 100);

    const mark = el(
      "mark",
      {
        className: `ny-mark ny-g-${group}`,
        title: `${span.type} (${scorePct}% confidence)`,
        dataset: { type: span.type, group },
      },
      [document.createTextNode(src.slice(span.start, span.end))],
    );
    if (showTags) {
      mark.append(
        el("span", {
          className: "ny-tag",
          textContent: span.type,
        }),
      );
    }
    frag.append(mark);
    cursor = span.end;
  }

  if (cursor < src.length) {
    frag.append(document.createTextNode(src.slice(cursor)));
  }

  if (!src.length) {
    frag.append(
      el("span", {
        className: "muted",
        textContent: "Enter, paste, or upload text above to scan for PII.",
      }),
    );
  }

  container.replaceChildren(frag);
}

/**
 * Render redacted output with semantic <ins> replacement badges using pure DOM nodes.
 */
export function renderRedactedPreview(container, redactedResult) {
  const frag = document.createDocumentFragment();
  const text = String(redactedResult?.redactedText ?? "");
  const reps = Array.isArray(redactedResult?.replacements) ? redactedResult.replacements : [];

  if (!text.length) {
    frag.append(
      el("span", { className: "muted", textContent: "Redacted output will appear here." }),
    );
    container.replaceChildren(frag);
    return;
  }

  let cursor = 0;
  for (const rep of reps) {
    if (rep.redactedStart < cursor) continue;
    if (rep.redactedStart > cursor) {
      frag.append(document.createTextNode(text.slice(cursor, rep.redactedStart)));
    }
    frag.append(
      el("ins", {
        className: `ny-redact ny-g-${rep.group || "identity"}`,
        title: `Replaced ${rep.type} (${Math.round((rep.score ?? 0) * 100)}%)`,
        textContent: rep.replacement,
      }),
    );
    cursor = rep.redactedEnd;
  }

  if (cursor < text.length) {
    frag.append(document.createTextNode(text.slice(cursor)));
  }

  container.replaceChildren(frag);
}

/**
 * Render per-token SentencePiece BIO pills cleanly using DOM nodes.
 */
export function renderTokenStream(container, tokens, { includeO = false, maxDisplay = 160 } = {}) {
  const filtered = includeO ? (tokens || []) : (tokens || []).filter((t) => t.entityType !== "O");

  if (!filtered.length) {
    container.replaceChildren(
      el("p", { className: "muted", textContent: "No non-O BIO tokens predicted." }),
    );
    return;
  }

  const shown = filtered.slice(0, maxDisplay);
  const frag = document.createDocumentFragment();
  for (const t of shown) {
    const isO = t.entityType === "O";
    const grp = isO ? "" : ENTITY_TYPE_MAP[t.entityType]?.group || "identity";
    const displayWord = t.isWhitespaceOnly ? "␠" : t.word.replace(/^ /, "▁");
    frag.append(
      el(
        "span",
        {
          className: isO ? "ny-tok" : `ny-tok ny-g-${grp}`,
          title: `${displayWord} -> ${t.entity} (${(t.score * 100).toFixed(1)}%)`,
        },
        [
          el("span", { className: "ny-tok-w", textContent: displayWord }),
          el("span", { className: "ny-tok-e", textContent: t.entity }),
          el("span", { className: "ny-tok-s", textContent: `${(t.score * 100).toFixed(0)}%` }),
        ],
      ),
    );
  }
  if (filtered.length > shown.length) {
    frag.append(
      el("span", { className: "ny-tok", textContent: `+${filtered.length - shown.length} more` }),
    );
  }
  container.replaceChildren(frag);
}

// ── File Upload, Drag-Drop (no stopPropagation + capture-phase cleanup) & Paste ──

export async function yieldToMain() {
  if (typeof globalThis.scheduler?.yield === "function") {
    await globalThis.scheduler.yield();
  } else {
    await new Promise((resolve) => setTimeout(resolve, 0));
  }
}

export async function readTextFile(file, maxBytes = 4 * 1024 * 1024) {
  if (!file) throw new Error("No file selected.");
  if (file.size > maxBytes) {
    throw new Error(
      `File "${file.name}" is ${(file.size / 1_000_000).toFixed(2)} MB — keep local uploads under ${
        (maxBytes / 1_000_000).toFixed(1)
      } MB.`,
    );
  }
  const text = await file.text();
  if (!text.trim()) throw new Error(`File "${file.name}" is empty.`);
  return text;
}

/**
 * Wire accessible file input, drag-and-drop (NO stopPropagation() + capture-phase window
 * drop/dragend cleanup), and window paste (checking e.defaultPrevented & editable targets).
 */
export function wireDocumentDropAndPaste({
  input,
  dropZone,
  onFiles,
  onTextPaste = null,
  isLocked = () => false,
  onError = () => {},
}) {
  const clearHover = () => {
    dropZone?.classList.remove("is-dragover");
  };

  if (input) {
    input.addEventListener("change", async () => {
      const files = [...(input.files || [])];
      input.value = "";
      if (!files.length) return;
      if (isLocked()) {
        onError("Wait for the active run or file read to finish before uploading.");
        return;
      }
      await onFiles(files, "file");
    });
  }

  if (dropZone) {
    dropZone.addEventListener("dragover", (e) => {
      e.preventDefault();
      if (!isLocked()) dropZone.classList.add("is-dragover");
    });
    dropZone.addEventListener("dragleave", (e) => {
      if (!e.relatedTarget || !dropZone.contains(e.relatedTarget)) {
        clearHover();
      }
    });
    dropZone.addEventListener("drop", async (e) => {
      e.preventDefault();
      clearHover();
      if (isLocked()) {
        onError("Wait for the active run or file read to finish before dropping files.");
        return;
      }
      const files = [...(e.dataTransfer?.files || [])];
      if (files.length) await onFiles(files, "drop");
    });
  }

  if (typeof window !== "undefined") {
    window.addEventListener("dragend", clearHover, true);
    window.addEventListener("drop", clearHover, true);
    window.addEventListener("paste", async (e) => {
      if (e.defaultPrevented) return;
      if (isLocked()) return;

      const target = e.target;
      const isEditable = target instanceof HTMLElement &&
        (target.tagName === "INPUT" ||
          target.tagName === "TEXTAREA" ||
          target.tagName === "SELECT" ||
          target.isContentEditable);
      if (isEditable) return;

      const files = [...(e.clipboardData?.files || [])];
      if (files.length) {
        e.preventDefault();
        await onFiles(files, "paste");
        return;
      }

      if (!onTextPaste) return;
      const txt = e.clipboardData?.getData("text/plain") || "";
      if (txt.trim()) {
        e.preventDefault();
        await onTextPaste(txt);
      }
    });
  }
}

export async function copyToClipboard(text) {
  if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
    await navigator.clipboard.writeText(String(text ?? ""));
    return true;
  }
  throw new Error("Clipboard API is unavailable in this browser context.");
}

const pendingBlobUrls = new Set();

export function triggerBlobDownload(filename, content, mimeType = "text/plain;charset=utf-8") {
  const blob = content instanceof Blob ? content : new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  pendingBlobUrls.add(url);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.rel = "noopener";
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => {
    if (pendingBlobUrls.has(url)) {
      URL.revokeObjectURL(url);
      pendingBlobUrls.delete(url);
    }
  }, 60_000);
}

export function revokePendingDownloads() {
  for (const url of pendingBlobUrls) {
    try {
      URL.revokeObjectURL(url);
    } catch {
      // Ignore revoke errors.
    }
  }
  pendingBlobUrls.clear();
}
