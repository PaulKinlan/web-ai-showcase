// Front-end helpers for the GLiNER zero-shot NER pages: lifecycle-safe worker handshakes
// (GlinerEngine + SentimentStageClient with FIFO outbound serialization), entity-type parsing,
// XSS-safe DOM highlighted-text rendering (flat + nested), and download helpers with ObjectURL
// revocation on pagehide. All inference runs in Web Workers.

import {
  chunkTextWithOffsets,
  mergeChunkSpans,
  parseEntityLabels,
} from "./gliner-core.mjs";

const GLINER_WORKER_URL = new URL("./worker.js", import.meta.url);
const SENTIMENT_WORKER_URL = new URL("../sentiment-classifier/worker.js", import.meta.url);

export class GlinerEngine {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this._loading = false;
    this._loadWaiters = [];
    this._pending = new Map();
    this._queue = [];
    this._inFlight = null;
    this._id = 0;
    this.onProgress = null;
    this.device = "wasm";
  }

  _ensureWorker() {
    if (this.worker) return this.worker;
    const worker = this._workerFactory
      ? this._workerFactory(GLINER_WORKER_URL)
      : new Worker(GLINER_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "GLiNER worker failed to start or crashed"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("GLiNER worker message deserialization failed"));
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
        } catch { /* ignore */ }
      }
      try {
        w.terminate();
      } catch { /* ignore */ }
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
    if (!msg) return;
    if (msg.type === "progress") {
      this.onProgress?.(msg.p);
    } else if (msg.type === "ready") {
      this.ready = true;
      this._loading = false;
      this.device = msg.device || "wasm";
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      for (const w of waiters) w.resolve(this.device);
      this._pumpQueue();
    } else if (msg.type === "result") {
      if (msg.id != null) {
        const p = this._pending.get(msg.id);
        if (!p) return; // Unmatched/stale response id — ignore cleanly
        this._pending.delete(msg.id);
        if (this._inFlight === msg.id) this._inFlight = null;
        p.resolve(msg);
        this._pumpQueue();
      } else {
        const firstKey = this._pending.keys().next().value;
        if (firstKey != null) {
          const p = this._pending.get(firstKey);
          this._pending.delete(firstKey);
          if (this._inFlight === firstKey) this._inFlight = null;
          p.resolve(msg);
          this._pumpQueue();
        }
      }
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "GLiNER worker error");
      if (msg.id != null) {
        const p = this._pending.get(msg.id);
        if (!p) return; // Unmatched/stale error id — ignore cleanly
        this._pending.delete(msg.id);
        if (this._inFlight === msg.id) this._inFlight = null;
        p.reject(err);
        this._pumpQueue();
      } else if (!this.ready || this._loadWaiters.length > 0) {
        // Load-phase worker error: terminate & null worker so Retry spawns a clean fresh worker.
        this._teardownWorker(err);
      } else {
        const firstKey = this._pending.keys().next().value;
        if (firstKey != null) {
          const p = this._pending.get(firstKey);
          this._pending.delete(firstKey);
          if (this._inFlight === firstKey) this._inFlight = null;
          p.reject(err);
          this._pumpQueue();
        }
      }
    }
  }

  /** Coalesced worker load; safe to call concurrently and after dispose/crash retries. */
  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) return Promise.resolve(this.device);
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
   * Extract entities of the given types from text (strictly FIFO-serialized per worker).
   * Returns { spans, rawSpans?, ms, wordCount, tokenCount, numSpans, device }.
   */
  extract(text, entities, threshold = 0.5, { flatNer = true, rawThreshold = null } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("GLiNER model is not initialised yet."));
    }
    const id = ++this._id;
    const payload = {
      type: "extract",
      id,
      text,
      entities,
      threshold,
      flatNer,
      rawThreshold,
    };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, resolve, reject });
      this._pumpQueue();
    });
  }

  /**
   * Run chunked extraction over multi-paragraph documents, realigning all offsets back onto the
   * full input text and deduplicating spans across overlapping chunk windows.
   */
  async extractChunked(
    text,
    entities,
    {
      threshold = 0.5,
      flatNer = true,
      maxWords = 110,
      overlapWords = 15,
      onChunkProgress = null,
      isCancelled = null,
    } = {},
  ) {
    const chunks = chunkTextWithOffsets(text, { maxWords, overlapWords });
    if (!chunks.length) {
      return { spans: [], chunks: [], totalMs: 0, wordCount: 0, tokenCount: 0 };
    }
    const chunkResults = [];
    let totalMs = 0;
    let tokenCount = 0;
    let wordCount = 0;

    for (let i = 0; i < chunks.length; i++) {
      if (isCancelled?.()) return null;
      const chunk = chunks[i];
      onChunkProgress?.(i + 1, chunks.length, chunk);
      const res = await this.extract(chunk.text, entities, threshold, { flatNer });
      if (isCancelled?.()) return null;
      totalMs += res.ms || 0;
      tokenCount += res.tokenCount || 0;
      wordCount = Math.max(wordCount, chunk.wordEnd);
      chunkResults.push({ charStart: chunk.charStart, spans: res.spans || [] });
    }

    const spans = mergeChunkSpans(chunkResults, { fullText: text, threshold, flatNer });
    return { spans, chunks, totalMs, wordCount, tokenCount };
  }

  /** Terminate the worker and immediately reject every queued and in-flight promise cleanly. */
  dispose(reason = "GLiNER engine disposed") {
    this._teardownWorker(new Error(reason), { sendDispose: true });
  }
}

/**
 * Lifecycle-safe Stage 2 client reusing models/sentiment-classifier/worker.js (DistilBERT SST-2,
 * zero weight duplication). Enforces FIFO outbound serialization (<= 1 in-flight request per
 * worker), coalesced load(), worker-identity guards, error/messageerror + load-error worker
 * teardown for clean Retry recovery, and immediate-reject dispose().
 */
export class SentimentStageClient {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this._loading = false;
    this._loadWaiters = [];
    this._pending = new Map();
    this._queue = [];
    this._inFlight = null;
    this._id = 0;
    this.onProgress = null;
    this.device = "wasm";
  }

  _ensureWorker() {
    if (this.worker) return this.worker;
    const worker = this._workerFactory
      ? this._workerFactory(SENTIMENT_WORKER_URL)
      : new Worker(SENTIMENT_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "DistilBERT sentiment worker failed to start or crashed"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("DistilBERT sentiment worker message deserialization failed"));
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
      } catch { /* ignore */ }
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
    if (!msg) return;
    if (msg.type === "progress") {
      this.onProgress?.(msg.p);
    } else if (msg.type === "ready") {
      this.ready = true;
      this._loading = false;
      this.device = msg.device || "wasm";
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      for (const w of waiters) w.resolve(this.device);
      this._pumpQueue();
    } else if (msg.type === "result") {
      if (msg.id != null) {
        const p = this._pending.get(msg.id);
        if (!p) return; // Unmatched/stale response id — ignore cleanly
        this._pending.delete(msg.id);
        if (this._inFlight === msg.id) this._inFlight = null;
        p.resolve(msg);
        this._pumpQueue();
      }
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "DistilBERT sentiment worker error");
      if (msg.id != null) {
        const p = this._pending.get(msg.id);
        if (!p) return; // Unmatched/stale error id — ignore cleanly
        this._pending.delete(msg.id);
        if (this._inFlight === msg.id) this._inFlight = null;
        p.reject(err);
        this._pumpQueue();
      } else if (!this.ready || this._loadWaiters.length > 0) {
        // Load-phase worker error: terminate & null worker so Retry spawns a clean fresh worker.
        this._teardownWorker(err);
      } else {
        const firstKey = this._pending.keys().next().value;
        if (firstKey != null) {
          const p = this._pending.get(firstKey);
          this._pending.delete(firstKey);
          if (this._inFlight === firstKey) this._inFlight = null;
          p.reject(err);
          this._pumpQueue();
        }
      }
    }
  }

  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) return Promise.resolve(this.device);
    const worker = this._ensureWorker();
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (this._loadWaiters.length === 1 && !this._loading) {
        this._loading = true;
        worker.postMessage({ type: "load" });
      }
    });
  }

  /** Classify one sentence via sentiment-classifier/worker.js (FIFO-serialized) -> { text, pos, neg, label, ms, device }. */
  classify(text) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("DistilBERT SST-2 is not initialised yet."));
    }
    const id = ++this._id;
    const payload = { type: "run", id, text: String(text ?? "") };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, resolve, reject });
      this._pumpQueue();
    });
  }

  dispose(reason = "DistilBERT sentiment worker disposed") {
    this._teardownWorker(new Error(reason));
  }
}

/** Parse a comma-separated entity-type string into a clean, de-duplicated list. */
export function parseTypes(s) {
  return parseEntityLabels(s);
}

export function escapeHTML(s) {
  return String(s).replace(
    /[&<>"']/g,
    (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]),
  );
}

// Stable deterministic colour per entity type (hashed hue) so the same type keeps its colour across runs.
export function typeColor(type) {
  let h = 0;
  const s = String(type ?? "");
  for (let i = 0; i < s.length; i++) h = (h * 31 + s.charCodeAt(i)) % 360;
  return `hsl(${h} 68% 42%)`;
}

/**
 * XSS-safe DOM-node renderer for highlighted text spans (supports both flat and nested containment).
 * Never uses innerHTML.
 */
export function renderHighlighted(
  container,
  text,
  spans,
  { onSelectSpan = null, selectedKey = null } = {},
) {
  const source = String(text ?? "");
  const doc = container.ownerDocument || document;
  const ordered = (Array.isArray(spans) ? spans : [])
    .filter((s) => s && Number.isFinite(s.start) && Number.isFinite(s.end) && s.end > s.start)
    .slice()
    .sort((a, b) => a.start - b.start || b.end - a.end || (b.score || 0) - (a.score || 0));

  function buildRange(parent, rangeStart, rangeEnd, list, depth) {
    let pos = rangeStart;
    for (let i = 0; i < list.length; i++) {
      const s = list[i];
      if (s.start < pos || s.end > rangeEnd) continue;
      if (s.start > pos) {
        parent.append(doc.createTextNode(source.slice(pos, s.start)));
      }
      const children = [];
      for (let j = i + 1; j < list.length; j++) {
        const c = list[j];
        if (c.start >= s.end) break;
        if (c.start >= s.start && c.end <= s.end && (c.start > s.start || c.end < s.end)) {
          children.push(c);
        }
      }

      const mark = doc.createElement("mark");
      const key = `${s.start}:${s.end}:${s.type}`;
      mark.className = depth > 0 ? "gl-ent is-nested" : "gl-ent";
      if (selectedKey && selectedKey === key) mark.classList.add("is-selected");
      mark.style.setProperty("--c", typeColor(s.type));
      mark.title = `${s.type} · ${Math.round((Number(s.score) || 0) * 100)}%`;
      mark.dataset.spanKey = key;

      if (typeof onSelectSpan === "function") {
        mark.setAttribute("role", "button");
        mark.setAttribute("tabindex", "0");
        mark.classList.add("is-interactive");
        mark.addEventListener("click", (ev) => {
          ev.stopPropagation();
          onSelectSpan(s, key);
        });
        mark.addEventListener("keydown", (ev) => {
          if (ev.key === "Enter" || ev.key === " ") {
            ev.preventDefault();
            ev.stopPropagation();
            onSelectSpan(s, key);
          }
        });
      }

      if (children.length > 0) {
        buildRange(mark, s.start, s.end, children, depth + 1);
      } else {
        mark.append(doc.createTextNode(source.slice(s.start, s.end)));
      }

      const sub = doc.createElement("sub");
      sub.textContent = s.type;
      mark.append(sub);
      parent.append(mark);
      pos = s.end;
    }
    if (pos < rangeEnd) {
      parent.append(doc.createTextNode(source.slice(pos, rangeEnd)));
    }
  }

  const frag = doc.createDocumentFragment();
  buildRange(frag, 0, source.length, ordered, 0);
  container.replaceChildren(frag);
}

const pendingDownloads = new Set();

/** Trigger a client-side file download from a Blob with tracked URL revocation. */
export function triggerBlobDownload(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.append(a);
  a.click();
  a.remove();
  const entry = { url, timer: null };
  entry.timer = setTimeout(() => {
    pendingDownloads.delete(entry);
    try {
      URL.revokeObjectURL(url);
    } catch { /* ignore */ }
  }, 4000);
  pendingDownloads.add(entry);
  return url;
}

/** Immediately revoke any pending Blob ObjectURLs (invoke on pagehide). */
export function revokePendingDownloads() {
  for (const entry of pendingDownloads) {
    clearTimeout(entry.timer);
    try {
      URL.revokeObjectURL(entry.url);
    } catch { /* ignore */ }
  }
  pendingDownloads.clear();
}

export const GLINER_CSS = `
  .gl-field { margin: 0.65rem 0; min-inline-size: 0; }
  .gl-field label { display: block; font-size: 0.86rem; font-weight: 500; margin-bottom: 0.25rem; color: var(--muted); }
  .gl-field textarea, .gl-field input { inline-size: 100%; max-inline-size: 100%; min-block-size: 44px; box-sizing: border-box; padding: 0.55rem 0.7rem; border-radius: var(--radius-sm); border: 1px solid var(--border); background: var(--bg-raised); color: var(--color); font: inherit; font-size: 0.95rem; }
  .gl-field textarea { min-block-size: 5.5rem; resize: vertical; }
  .gl-chips { display: flex; flex-wrap: wrap; gap: 0.45rem; margin: 0.6rem 0; }
  .gl-chips .chip { min-block-size: 44px; padding: 0.42rem 0.85rem; border-radius: var(--radius-sm); border: 1px solid var(--border); background: var(--bg-raised); color: var(--color); font-size: 0.86rem; box-shadow: var(--shadow-sm); }
  .gl-chips .chip:hover { border-color: var(--accent); background: var(--bg-raised); color: var(--accent); }
  .gl-chips .chip[aria-pressed="true"] { border-color: var(--accent); background: color-mix(in srgb, var(--accent) 12%, var(--bg-raised)); color: var(--accent); font-weight: 600; }
  .model-loader button { min-block-size: 44px; }
  .model-loader summary { display: inline-flex; align-items: center; min-block-size: 44px; }
  .gl-out { line-height: 2.2; font-size: 1.02rem; margin: 0.75rem 0; padding: 0.85rem 1rem; border-radius: var(--radius-sm); border: 1px solid var(--border); background: var(--bg-raised); white-space: pre-wrap; overflow-wrap: anywhere; }
  .gl-ent { background: color-mix(in srgb, var(--c) 16%, transparent); border-bottom: 2px solid var(--c); border-radius: 4px; padding: 0.08em 0.22em; color: inherit; }
  .gl-ent.is-nested { background: color-mix(in srgb, var(--c) 24%, var(--bg-raised)); border: 1px dashed var(--c); border-bottom-style: solid; margin-inline: 0.12em; }
  .gl-ent.is-interactive { cursor: pointer; }
  .gl-ent.is-selected { outline: 2px solid var(--accent); outline-offset: 2px; }
  .gl-ent sub { font-size: 0.65em; vertical-align: baseline; color: color-mix(in srgb, var(--c) 82%, var(--color)); font-weight: 700; margin-left: 0.28em; text-transform: uppercase; letter-spacing: 0.03em; }
  .gl-legend { display: flex; flex-wrap: wrap; gap: 0.45rem 0.9rem; margin: 0.5rem 0; font-size: 0.82rem; }
  .gl-legend span { display: inline-flex; align-items: center; gap: 0.35rem; }
  .gl-legend span::before { content: ""; display: inline-block; inline-size: 0.72rem; block-size: 0.72rem; border-radius: 2px; background: var(--c); flex: none; }
  .gl-status { font-family: var(--font-mono); font-size: 0.88rem; margin: 0.5rem 0; }
  .gl-status.err { color: var(--bad); }
`;
