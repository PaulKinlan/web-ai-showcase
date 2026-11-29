// Lifecycle-safe Web Worker clients + XSS-safe DOM helpers for Clinical DeID-BERT (i2b2).
//
// Invariants:
// - Strict outbound FIFO: at most one in-flight op per worker; later calls queue behind it.
// - Coalesced load(): concurrent callers share one { type: "load" } message.
// - Worker-identity guards: late messages from a terminated worker are ignored.
// - Crash teardown: "error" / "messageerror" / load-phase errors terminate the worker and reject
//   every waiter, so the loader's Retry spawns a clean fresh worker.
// - dispose() rejects queued / in-flight / load promises immediately with err.isDisposed = true,
//   so pages can suppress those on Release from memory instead of flashing a red error.
// - DOM built strictly with createElement + textContent (zero innerHTML).

import {
  DEFAULT_CONFIDENCE_THRESHOLD,
  groupOfCategory,
  MAX_TOKENS,
  NUM_LABELS,
  PHI_CATEGORY_MAP,
  STAGE2_DTYPE,
  STAGE2_SIZE_MB,
  WASM_DTYPE,
  WASM_SIZE_MB,
} from "./deid-core.mjs";

const DEID_WORKER_URL = new URL("./worker.js", import.meta.url);
// Stage 2 clinical triage classifier reuses the published DeBERTa-v3 NLI worker (zero code duplication).
const NLI_WORKER_URL = new URL("../zero-shot-text/worker.js", import.meta.url);

export function makeDisposedError(reason) {
  const err = new Error(reason);
  err.isDisposed = true;
  return err;
}

/** Yield to the event loop between chunks of main-thread work (break-up-long-tasks). */
export async function yieldToMain() {
  if (typeof globalThis.scheduler?.yield === "function") await globalThis.scheduler.yield();
  else await new Promise((r) => setTimeout(r, 0));
}

class FifoWorkerClient {
  constructor({ workerFactory = null, url, name }) {
    this._workerFactory = workerFactory;
    this._url = url;
    this._name = name;
    this.worker = null;
    this.ready = false;
    this.info = null;
    this.onProgress = null;
    this._loading = false;
    this._loadWaiters = [];
    this._pending = new Map();
    this._queue = [];
    this._inFlight = null;
    this._id = 0;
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
    worker.addEventListener("messageerror", () =>
      onFatal(new Error(`${this._name} worker sent an unreadable message`)),
    );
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
        } catch { /* ignore */ }
      }
      try {
        w.terminate();
      } catch { /* ignore */ }
    }
    const waiters = this._loadWaiters;
    this._loadWaiters = [];
    const pending = [...this._pending.values()];
    this._pending.clear();
    this._inFlight = null;
    const queued = this._queue;
    this._queue = [];
    for (const x of [...waiters, ...pending, ...queued]) x.reject(err);
  }

  _pump() {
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
    this._pump();
  }

  _onMessage(msg) {
    if (!msg || typeof msg !== "object") return;
    if (msg.type === "progress") this.onProgress?.(msg.p);
    else if (msg.type === "ready") {
      this.ready = true;
      this._loading = false;
      this.info = { ...msg };
      delete this.info.type;
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      for (const w of waiters) w.resolve(this);
      this._pump();
    } else if (msg.type === "result") {
      if (msg.id != null) this._settle(msg.id, (job) => job.resolve(msg));
    } else if (msg.type === "error") {
      const err = new Error(msg.message || `${this._name} worker error`);
      if (msg.id != null) this._settle(msg.id, (job) => job.reject(err));
      else if (!this.ready || this._loadWaiters.length) this._teardown(err);
      else if (this._inFlight != null) this._settle(this._inFlight, (job) => job.reject(err));
    }
  }

  /** Coalesced load(): resolves with this client once the worker reports ready. */
  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) return Promise.resolve(this);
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
      this._pump();
    });
  }

  /** Release: notify the worker to dispose its session, terminate it, and tag waiters isDisposed. */
  dispose(reason = `${this._name} released from memory`) {
    this._teardown(makeDisposedError(reason), { sendDispose: true });
  }
}

/** Clinical DeID-BERT i2b2 PHI client (./worker.js, WASM q8, 108.51 MB). */
export class DeidBertEngine extends FifoWorkerClient {
  constructor({ workerFactory = null } = {}) {
    super({ workerFactory, url: DEID_WORKER_URL, name: "Clinical DeID-BERT" });
    this.info = {
      device: "wasm",
      dtype: WASM_DTYPE,
      sizeMB: WASM_SIZE_MB,
      numLabels: NUM_LABELS,
      maxTokens: MAX_TOKENS,
    };
  }

  analyze(text, { minScore = DEFAULT_CONFIDENCE_THRESHOLD } = {}) {
    return this._enqueue({
      type: "analyze",
      text: String(text ?? ""),
      minScore,
    });
  }

  analyzeBatch(texts, { minScore = DEFAULT_CONFIDENCE_THRESHOLD } = {}) {
    const list = (Array.isArray(texts) ? texts : [texts]).map((t) => String(t ?? ""));
    return this._enqueue({
      type: "analyzeBatch",
      texts: list,
      minScore,
    });
  }
}

/** Stage 2 zero-shot clinical triage client: Xenova/nli-deberta-v3-xsmall (../zero-shot-text/worker.js). */
export class ClinicalNliClient extends FifoWorkerClient {
  constructor({ workerFactory = null } = {}) {
    super({ workerFactory, url: NLI_WORKER_URL, name: "DeBERTa-v3 Zero-Shot NLI" });
    this.info = { device: "wasm", dtype: STAGE2_DTYPE, sizeMB: STAGE2_SIZE_MB };
  }

  classify(text, labels, multiLabel = true) {
    const list = Array.isArray(labels)
      ? labels.map((l) => String(l).trim()).filter(Boolean)
      : String(labels ?? "").split(",").map((l) => l.trim()).filter(Boolean);
    return this._enqueue({
      type: "run",
      text: String(text ?? ""),
      labels: list,
      multiLabel: Boolean(multiLabel),
    });
  }
}

// ── Tracked Blob downloads ────────────────────────────────────────────────────

const pendingDownloads = new Set();

export function triggerBlobDownload(content, filename, mime = "text/plain;charset=utf-8") {
  const blob = content instanceof Blob ? content : new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.append(a);
  a.click();
  a.remove();
  const entry = { url, timer: 0 };
  entry.timer = setTimeout(() => {
    pendingDownloads.delete(entry);
    URL.revokeObjectURL(url);
  }, 4000);
  pendingDownloads.add(entry);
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

// ── File upload + drag-and-drop ───────────────────────────────────────────────

export async function readTextFile(file, { maxBytes = 1_048_576 } = {}) {
  if (!file) throw new Error("No file selected.");
  if (file.size > maxBytes) {
    throw new Error(
      `“${file.name}” is ${(file.size / 1024).toFixed(0)} KB — please choose a file under ${Math.round(maxBytes / 1024)} KB.`,
    );
  }
  const text = await file.text();
  if (!text.trim()) throw new Error(`“${file.name}” is empty.`);
  return text;
}

export function wireDropzone(zone, onFile) {
  if (!zone) return;
  const on = (e) => {
    e.preventDefault();
    zone.classList.add("is-dragover");
  };
  const off = (e) => {
    e.preventDefault();
    zone.classList.remove("is-dragover");
  };
  zone.addEventListener("dragenter", on);
  zone.addEventListener("dragover", on);
  zone.addEventListener("dragleave", off);
  zone.addEventListener("drop", (e) => {
    off(e);
    const file = e.dataTransfer?.files?.[0];
    if (file) onFile(file);
  });
}

// ── XSS-safe DOM helpers ──────────────────────────────────────────────────────

export function el(tag, attrs = {}, children = []) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null || v === false) continue;
    if (k === "class") node.className = v;
    else if (k === "text") node.textContent = String(v);
    else if (k.startsWith("on") && typeof v === "function") node.addEventListener(k.slice(2), v);
    else node.setAttribute(k, v === true ? "" : String(v));
  }
  const list = Array.isArray(children) ? children : [children];
  for (const child of list) {
    if (child == null || child === false) continue;
    node.append(typeof child === "string" || typeof child === "number" ? document.createTextNode(String(child)) : child);
  }
  return node;
}

/**
 * Render clinical text with color-coded HIPAA PHI `<mark>` spans and category badges.
 */
export function renderHighlightedPhi(container, text, spans) {
  const src = String(text ?? "");
  const frag = document.createDocumentFragment();
  const ordered = (Array.isArray(spans) ? spans : [])
    .filter((s) => s.start != null && s.end != null && s.end > s.start)
    .slice()
    .sort((a, b) => a.start - b.start);

  let cursor = 0;
  for (const s of ordered) {
    if (s.start < cursor) continue;
    if (s.start > cursor) frag.append(document.createTextNode(src.slice(cursor, s.start)));
    const grp = groupOfCategory(s.type);
    const meta = PHI_CATEGORY_MAP[s.type];
    const mark = el("mark", {
      class: `deid-mark deid-g-${grp}`,
      title: `${s.type} (${meta?.label || s.type}) · ${(s.score * 100).toFixed(1)}% · ${s.bilouPattern || "PHI"}`,
    }, [
      src.slice(s.start, s.end),
      el("span", { class: "deid-tag", text: s.type }),
    ]);
    frag.append(mark);
    cursor = s.end;
  }
  if (cursor < src.length) frag.append(document.createTextNode(src.slice(cursor)));
  container.replaceChildren(frag);
}

/**
 * Render redacted clinical text with styled replacement badges (`[PATIENT_1]`, `███`, or surrogate).
 */
export function renderRedactedOutput(container, redacted) {
  const out = String(redacted?.redactedText ?? "");
  const reps = (redacted?.replacements || [])
    .slice()
    .sort((a, b) => a.redactedStart - b.redactedStart);

  const frag = document.createDocumentFragment();
  let cursor = 0;
  for (const r of reps) {
    if (r.redactedStart < cursor) continue;
    if (r.redactedStart > cursor) frag.append(document.createTextNode(out.slice(cursor, r.redactedStart)));
    const grp = r.group || groupOfCategory(r.type);
    frag.append(
      el("span", {
        class: `deid-redact deid-g-${grp}`,
        title: `Replaced ${r.type} (${(r.score * 100).toFixed(1)}%)`,
        text: out.slice(r.redactedStart, r.redactedEnd),
      }),
    );
    cursor = r.redactedEnd;
  }
  if (cursor < out.length) frag.append(document.createTextNode(out.slice(cursor)));
  container.replaceChildren(frag);
}

/**
 * Render per-token BILOU WordPiece strip (optional O-token inclusion for Basics inspection).
 */
export function renderBilouTokens(container, tokens, { includeO = false, maxDisplay = 140 } = {}) {
  const filtered = includeO ? tokens : (tokens || []).filter((t) => t.prefix !== "O");
  if (!filtered.length) {
    container.replaceChildren(el("p", { class: "muted", text: "No PHI tokens detected above 0%." }));
    return;
  }
  const shown = filtered.slice(0, maxDisplay);
  const chips = shown.map((t) => {
    const isO = t.prefix === "O";
    const grp = isO ? "neutral" : groupOfCategory(t.entityType);
    return el("span", {
      class: `deid-tok ${isO ? "is-o" : `deid-g-${grp}`}`,
      title: `${t.word} -> ${t.entity} (${(t.score * 100).toFixed(1)}%)`,
    }, [
      el("span", { class: "deid-tok-w", text: t.word }),
      el("span", { class: "deid-tok-e", text: t.entity }),
      el("span", { class: "deid-tok-s", text: `${(t.score * 100).toFixed(0)}%` }),
    ]);
  });
  if (filtered.length > shown.length) {
    chips.push(el("span", { class: "deid-tok is-o", text: `+${filtered.length - shown.length} more` }));
  }
  container.replaceChildren(...chips);
}
