// Front-end helpers for the PII Detection & Redaction 5-route family.
// Provides lifecycle-safe Web Worker clients (PIIEngine + SentimentStageClient with strict FIFO
// outbound serialization, coalesced load, worker-identity guards, error/messageerror + load-error
// teardown for clean Retry recovery, and immediate-reject dispose), XSS-safe DOM renderers (zero
// innerHTML), design-system-tokenized group CSS (zero raw hex), and ObjectURL download cleanup.

import {
  applyRedaction,
  chunkTextWithOffsets,
  GROUPS,
  groupOf,
  mergeChunkSpans,
  redactWithPlaceholders,
} from "./pii-core.mjs";

export { GROUPS, groupOf };

const PII_WORKER_URL = new URL("./worker.js", import.meta.url);
const SENTIMENT_WORKER_URL = new URL("../sentiment-classifier/worker.js", import.meta.url);

export function debounce(fn, ms) {
  let t = null;
  const wrapped = (...args) => {
    clearTimeout(t);
    t = setTimeout(() => fn(...args), ms);
  };
  wrapped.cancel = () => {
    clearTimeout(t);
    t = null;
  };
  return wrapped;
}

/**
 * Lifecycle-safe client for models/pii-detection-redaction/worker.js (mDeBERTa-v3 60-class PII).
 * Enforces strict outbound FIFO serialization (<= 1 in-flight request), coalesced load(),
 * worker-identity guards, fatal error/messageerror + load-error worker teardown so Retry always
 * spawns a fresh worker, and clean immediate-reject dispose().
 */
export class PIIEngine {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this._loading = false;
    this.device = "wasm";
    this.onProgress = null;
    this._loadWaiters = [];
    this._pending = new Map();
    this._queue = [];
    this._inFlight = null;
    this._id = 0;
  }

  _ensureWorker() {
    if (this.worker) return this.worker;
    const worker = this._workerFactory
      ? this._workerFactory(PII_WORKER_URL)
      : new Worker(PII_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "PII detection worker failed to start or crashed"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("PII detection worker message deserialization failed"));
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
    } else if (msg.type === "detect") {
      if (msg.id != null) {
        const p = this._pending.get(msg.id);
        if (!p) return; // Unmatched or stale response id — ignore cleanly
        this._pending.delete(msg.id);
        if (this._inFlight === msg.id) this._inFlight = null;
        p.resolve(msg);
        this._pumpQueue();
      }
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "PII detection worker error");
      if (msg.id != null) {
        const p = this._pending.get(msg.id);
        if (!p) return; // Unmatched or stale error id — ignore cleanly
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

  /** Coalesced worker load; safe to invoke concurrently and after dispose/crash retries. */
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

  /** Detect PII in one text string (FIFO-serialized per worker). */
  detect(text) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("PII model is not initialised yet."));
    }
    const id = ++this._id;
    const payload = { type: "detect", id, text: String(text ?? "") };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, resolve, reject });
      this._pumpQueue();
    });
  }

  /**
   * Run chunked PII detection for long documents, realigning offsets back to the full text and
   * deduplicating spans detected across adjacent overlap windows.
   */
  async detectChunked(
    text,
    { maxWords = 180, overlapWords = 24, onChunkProgress = null, isCancelled = null } = {},
  ) {
    const source = String(text ?? "");
    const chunks = chunkTextWithOffsets(source, { maxWords, overlapWords });
    if (!chunks.length) {
      return { text: source, tokens: [], spans: [], chunks: [], ms: 0, device: this.device };
    }
    if (chunks.length === 1) {
      if (isCancelled?.()) return null;
      onChunkProgress?.(1, 1, chunks[0]);
      const res = await this.detect(source);
      if (isCancelled?.()) return null;
      return { ...res, chunks };
    }

    const chunkResults = [];
    const allTokens = [];
    let totalMs = 0;
    let device = this.device;

    for (let i = 0; i < chunks.length; i++) {
      if (isCancelled?.()) return null;
      const chunk = chunks[i];
      onChunkProgress?.(i + 1, chunks.length, chunk);
      const res = await this.detect(chunk.text);
      if (isCancelled?.()) return null;
      totalMs += res.ms || 0;
      device = res.device || device;
      chunkResults.push({ charStart: chunk.charStart, spans: res.spans || [] });
      for (const tok of res.tokens || []) {
        allTokens.push({
          ...tok,
          start: tok.start != null ? chunk.charStart + tok.start : null,
          end: tok.end != null ? chunk.charStart + tok.end : null,
        });
      }
    }

    const spans = mergeChunkSpans(chunkResults, { fullText: source });
    return { text: source, tokens: allTokens, spans, chunks, ms: totalMs, device };
  }

  /** Terminate the worker and immediately reject all load/in-flight/queued promises cleanly. */
  dispose(reason = "PII engine disposed") {
    this._teardownWorker(new Error(reason), { sendDispose: true });
  }
}

/**
 * Lifecycle-safe Stage 2 client reusing models/sentiment-classifier/worker.js (DistilBERT SST-2,
 * ~67 MB WASM q8, zero weight duplication). Enforces strict outbound FIFO serialization because
 * the reused sentiment worker has no internal opQueue, plus worker-identity guards, fatal
 * error/messageerror + load-error teardown, unmatched id isolation, and immediate-reject dispose().
 */
export class SentimentStageClient {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this._loading = false;
    this.device = "wasm";
    this.onProgress = null;
    this._loadWaiters = [];
    this._pending = new Map();
    this._queue = [];
    this._inFlight = null;
    this._id = 0;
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

  /** Classify one text string via sentiment-classifier/worker.js (FIFO-serialized). */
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

// ── XSS-Safe DOM Renderers (Zero innerHTML) ─────────────────────────────────────────────────────

/**
 * Render text with PII spans highlighted inline, coloured by group token.
 * Optionally supports interactive span selection for the Basics inspector.
 */
export function renderHighlighted(
  container,
  text,
  spans,
  { onSelectSpan = null, selectedKey = null } = {},
) {
  const source = String(text ?? "");
  const doc = container.ownerDocument || document;
  const frag = doc.createDocumentFragment();
  let cursor = 0;
  const ordered = (Array.isArray(spans) ? spans : [])
    .filter((s) => s && s.start != null && s.end != null && s.end > s.start)
    .slice()
    .sort((a, b) => a.start - b.start);

  for (const s of ordered) {
    if (s.start < cursor) continue;
    if (s.start > cursor) frag.append(doc.createTextNode(source.slice(cursor, s.start)));
    const g = groupOf(s.type);
    const key = `${s.start}:${s.end}:${s.type}`;
    const mark = doc.createElement("mark");
    mark.className = "pii pii-" + g;
    if (selectedKey && selectedKey === key) mark.classList.add("is-selected");
    mark.textContent = source.slice(s.start, s.end);
    const tag = doc.createElement("span");
    tag.className = "pii-tag";
    tag.textContent = s.type;
    mark.append(tag);
    mark.setAttribute(
      "title",
      `${s.type} · ${GROUPS[g].label} · ${((Number(s.score) || 0) * 100).toFixed(1)}% confidence`,
    );
    if (typeof onSelectSpan === "function") {
      mark.classList.add("is-interactive");
      mark.setAttribute("role", "button");
      mark.setAttribute("tabindex", "0");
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
    frag.append(mark);
    cursor = s.end;
  }
  if (cursor < source.length) frag.append(doc.createTextNode(source.slice(cursor)));
  container.replaceChildren(frag);
}

/** Build the redacted string using [CATEGORY] placeholders (overview contract). */
export function redactText(text, spans) {
  return redactWithPlaceholders(text, spans);
}

/**
 * Render redacted output with visually styled replacement badges using any supported strategy
 * ("placeholder" | "pseudonym" | "partial" | "blackout" | "keep") or per-group policies.
 */
export function renderRedacted(
  container,
  text,
  spans,
  { strategy = "placeholder", groupPolicies = null, vault = null } = {},
) {
  const source = String(text ?? "");
  const doc = container.ownerDocument || document;
  const result = applyRedaction(source, spans, { strategy, groupPolicies, vault });
  const frag = doc.createDocumentFragment();
  let cursor = 0;

  for (const r of result.replacements) {
    if (r.start < cursor) continue;
    if (r.start > cursor) frag.append(doc.createTextNode(source.slice(cursor, r.start)));
    if (r.action === "keep") {
      frag.append(doc.createTextNode(r.original));
    } else {
      const ph = doc.createElement("span");
      ph.className = "pii-redacted pii-" + r.group + (r.action === "blackout" ? " is-blackout" : "");
      ph.textContent = r.replacement;
      ph.setAttribute(
        "title",
        `${r.type} (${r.action}) · ${GROUPS[r.group].label} · ${(r.score * 100).toFixed(1)}%`,
      );
      frag.append(ph);
    }
    cursor = r.end;
  }
  if (cursor < source.length) frag.append(doc.createTextNode(source.slice(cursor)));
  container.replaceChildren(frag);
  return result;
}

/** Render raw per-token BIO tags as a legible strip — the "see inside" surface. */
export function renderTokens(container, tokens, { showOffsets = false } = {}) {
  const doc = container.ownerDocument || document;
  container.replaceChildren(
    ...(Array.isArray(tokens) ? tokens : []).map((t) => {
      const type = String(t.entity ?? "").replace(/^[BI]-/, "");
      const chip = doc.createElement("span");
      chip.className = "tok-chip pii-" + groupOf(type);

      const w = doc.createElement("span");
      w.className = "tok-word";
      w.textContent = showOffsets
        ? String(t.word ?? "")
        : String(t.word ?? "").replace(/^[▁Ġ]/, "");

      const tag = doc.createElement("span");
      tag.className = "tok-tag";
      tag.textContent = t.entity;

      const sc = doc.createElement("span");
      sc.className = "tok-score";
      sc.textContent = `${((Number(t.score) || 0) * 100).toFixed(0)}%`;

      chip.append(w, tag, sc);

      if (showOffsets && t.start != null && t.end != null) {
        const off = doc.createElement("span");
        off.className = "tok-score";
        off.textContent = `[${t.start}..${t.end}]`;
        chip.append(off);
      }
      return chip;
    }),
  );
}

// ── Download Helpers with ObjectURL Cleanup ─────────────────────────────────────────────────────

const pendingDownloads = new Set();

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

export function revokePendingDownloads() {
  for (const entry of pendingDownloads) {
    clearTimeout(entry.timer);
    try {
      URL.revokeObjectURL(entry.url);
    } catch { /* ignore */ }
  }
  pendingDownloads.clear();
}

// ── Shared Tokenized Stylesheet (Zero Raw Hex) ──────────────────────────────────────────────────

export const PII_CSS = `
.model-loader button { min-block-size: 44px; }
.model-loader summary { display: inline-flex; align-items: center; min-block-size: 44px; }
.pii-input { font: inherit; inline-size: 100%; padding: .6rem .7rem; border-radius: var(--radius-sm); min-block-size: 7rem;
  border: 1px solid var(--border); background: var(--bg-raised); color: var(--color); resize: vertical; }
.pii-input:focus-visible { outline: 3px solid var(--accent); outline-offset: 2px; }
.pii-chip { font: inherit; font-size: .82rem; min-block-size: 44px; padding: .35rem .8rem; border-radius: 999px;
  border: 1px solid var(--border); background: var(--bg-raised); color: var(--color); cursor: pointer; box-shadow: var(--shadow-sm); }
.pii-chip:hover, .pii-chip:focus-visible { border-color: var(--accent); color: var(--accent); background: var(--bg-raised); }
.pii-chip[aria-pressed="true"] { border-color: var(--accent); background: color-mix(in srgb, var(--accent) 12%, var(--bg-raised)); color: var(--accent); font-weight: 600; }
.pii-toolbar { display: flex; flex-wrap: wrap; gap: .55rem .75rem; align-items: center; margin: .65rem 0 .25rem; }
.pii-switch { display: inline-flex; align-items: center; gap: .45rem; min-block-size: 44px; padding: .2rem .4rem; font-size: .88rem; cursor: pointer; }
.pii-switch input[type="checkbox"] { inline-size: 1.15rem; block-size: 1.15rem; }
.pii-out { line-height: 2.35; font-size: 1.02rem; margin-top: .5rem; white-space: pre-wrap; overflow-wrap: anywhere; }
.pii { border-radius: 5px; padding: .08rem .22rem .08rem .32rem; border: 1px solid transparent; color: inherit; }
.pii.is-interactive { cursor: pointer; }
.pii.is-selected { outline: 2px solid var(--accent); outline-offset: 2px; }
.pii-tag { font-family: var(--font-mono); font-size: .6rem; font-weight: 700; vertical-align: .12em;
  margin-inline-start: .28rem; padding: .04rem .26rem; border-radius: 4px; letter-spacing: .03em; color: var(--accent-ink); }
.pii-redacted { font-family: var(--font-mono); font-size: .82rem; font-weight: 700; padding: .08rem .38rem;
  border-radius: 5px; color: var(--accent-ink); }
.pii-redacted.is-blackout { background: var(--bg-secondary); color: var(--color); border: 1px solid var(--pii-c); letter-spacing: .04em; }
.pii-legend { display: flex; flex-wrap: wrap; gap: .55rem .8rem; font-size: .78rem; font-family: var(--font-mono);
  color: var(--muted); margin-top: .7rem; }
.pii-legend span { display: inline-flex; align-items: center; }
.pii-legend .sw { display: inline-block; inline-size: .8rem; block-size: .8rem; border-radius: 3px;
  margin-inline-end: .3rem; flex: none; }
.pii-legend .n { opacity: .8; margin-inline-start: .25rem; }
.tok-strip { display: flex; flex-wrap: wrap; gap: .35rem; margin-top: .5rem; max-block-size: 16rem; overflow: auto; }
.tok-chip { display: inline-flex; align-items: center; gap: .3rem; padding: .16rem .45rem; border-radius: 6px;
  border: 1px solid transparent; }
.tok-word { font-family: var(--font-mono); font-size: .8rem; }
.tok-tag { font-family: var(--font-mono); font-size: .62rem; font-weight: 700; padding: .04rem .24rem; border-radius: 3px; color: var(--accent-ink); }
.tok-score { font-family: var(--font-mono); font-size: .68rem; color: var(--muted); }
.readout { display: flex; flex-wrap: wrap; gap: .75rem 1.1rem; font-family: var(--font-mono);
  font-size: .8rem; color: var(--muted); margin-top: .65rem; }
.readout b { color: var(--color); font-weight: 600; }
.pii-copy { font: inherit; font-size: .85rem; min-block-size: 44px; padding: .4rem .85rem; border-radius: var(--radius-sm);
  border: 1px solid var(--border); background: var(--bg-raised); color: var(--color); cursor: pointer; box-shadow: var(--shadow-sm); }
.pii-copy:hover { border-color: var(--accent); color: var(--accent); background: var(--bg-raised); }
`;

/** Build per-group colour CSS strictly from GROUPS design tokens (zero raw hex). */
export function groupStyleCSS() {
  let css = "";
  for (const [g, { color }] of Object.entries(GROUPS)) {
    css +=
      `.pii-${g} { --pii-c: ${color}; background: color-mix(in srgb, var(--pii-c) 16%, transparent); border-color: color-mix(in srgb, var(--pii-c) 46%, transparent); }\n`;
    css +=
      `.pii-${g} > .pii-tag, .tok-chip.pii-${g} .tok-tag, .pii-redacted.pii-${g}:not(.is-blackout) { background: var(--pii-c); color: var(--accent-ink); }\n`;
    css +=
      `@media (prefers-color-scheme: dark) { .pii-${g} { background: color-mix(in srgb, var(--pii-c) 26%, transparent); border-color: color-mix(in srgb, var(--pii-c) 58%, transparent); } }\n`;
  }
  return css;
}
