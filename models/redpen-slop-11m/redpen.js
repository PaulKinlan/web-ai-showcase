// Front-end lifecycle-safe Web Worker clients and DOM-only rendering helpers for
// Redpen Slop 11M (dempfi/redpen-slop-11m, 45.2 MB total / 44.52 MB fp32 WASM) and
// Stage 2 DistilBERT SST-2 Tone Classifier (reusing ../distilbert-base-uncased-finetuned-sst-2-english/worker.js).
//
// Invariants:
//   - Strict outbound FIFO serialization (<= 1 in-flight op per worker).
//   - Worker-identity guards so late messages from terminated workers never corrupt state.
//   - Fatal "error" / "messageerror" teardown so Retry spawns a fresh worker cleanly.
//   - Immediate-reject dispose() tagged with err.isDisposed = true and err.cancelledByEpoch = true
//     so Release from memory never flashes .status.err.
//   - Pure DOM-only node creation (zero HTML string injection) and zero raw hex colors.
//   - Cooperative yieldToMain() (modern-web-guidance: break-up-long-tasks).
//   - Validated text upload guard (rejects binary/unsupported files with actionable error).

import {
  buildAnnotatedSegments,
  DEVICE,
  DTYPE,
  MAX_UPLOAD_BYTES,
  SIZE_MB,
  STAGE2_DTYPE,
  STAGE2_SIZE_MB,
} from "./redpen-core.mjs";

const REDPEN_WORKER_URL = new URL("./worker.js", import.meta.url);
const SST2_WORKER_URL = new URL("../distilbert-base-uncased-finetuned-sst-2-english/worker.js", import.meta.url);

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

// ── 1. Redpen Slop 11M Worker Client (Stage 1) ──────────────────────────────

class RedpenEngine {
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
      ? this._workerFactory(REDPEN_WORKER_URL)
      : new Worker(REDPEN_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "Redpen Slop 11M worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("Redpen Slop 11M worker sent an unreadable message"));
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
          // Worker already closing
        }
      }
      try {
        w.terminate();
      } catch {
        // Worker already terminated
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
      const err = new Error(msg.message || "Redpen Slop 11M worker error");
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

  analyze(text) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Redpen Slop 11M is not initialised yet."));
    }
    const id = ++this._id;
    const payload = {
      type: "analyze",
      id,
      text: String(text ?? ""),
    };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, resolve, reject });
      this._pumpQueue();
    });
  }

  dispose(reason = "Redpen Slop 11M released from memory") {
    this._teardownWorker(makeDisposedError(reason), { sendDispose: true });
  }
}

// ── 2. Stage 2 DistilBERT SST-2 Tone Client (reuses built worker.js) ────────

class Sst2ToneStageClient {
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
      ? this._workerFactory(SST2_WORKER_URL)
      : new Worker(SST2_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "DistilBERT SST-2 worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("DistilBERT SST-2 worker sent an unreadable message"));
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
          // Worker already closing
        }
      }
      try {
        w.terminate();
      } catch {
        // Worker already terminated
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
    } else if (msg.type === "batchResult" || msg.type === "result") {
      if (msg.id == null) return;
      const job = this._pending.get(msg.id);
      if (!job) return;
      this._pending.delete(msg.id);
      if (this._inFlight === msg.id) this._inFlight = null;
      job.resolve(msg);
      this._pumpQueue();
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "DistilBERT SST-2 worker error");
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

  classifyBatch(items) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("DistilBERT SST-2 Stage 2 is not initialised yet."));
    }
    const id = ++this._id;
    const payload = {
      type: "classifyBatch",
      id,
      items: Array.isArray(items) ? items : [],
      includeLogits: true,
      includeTokens: false,
    };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, resolve, reject });
      this._pumpQueue();
    });
  }

  dispose(reason = "DistilBERT SST-2 released from memory") {
    this._teardownWorker(makeDisposedError(reason), { sendDispose: true });
  }
}

// ── 3. DOM-Only Rendering Helpers (Zero HTML String Injection) ───────────────

export function el(tag, attrs = null, ...children) {
  const node = document.createElement(tag);
  if (attrs) {
    for (const [key, val] of Object.entries(attrs)) {
      if (val === undefined || val === null || val === false) continue;
      if (key === "className") node.className = String(val);
      else if (key === "style" && typeof val === "object") Object.assign(node.style, val);
      else if (key.startsWith("on") && typeof val === "function") {
        node.addEventListener(key.slice(2).toLowerCase(), val);
      } else if (key === "value" && ("value" in node)) node.value = String(val);
      else if (key === "selected" && ("selected" in node)) node.selected = Boolean(val);
      else if (key === "disabled" && ("disabled" in node)) node.disabled = Boolean(val);
      else if (key === "hidden") node.hidden = Boolean(val);
      else node.setAttribute(key, val === true ? "" : String(val));
    }
  }
  for (const ch of children.flat()) {
    if (ch === undefined || ch === null || ch === false) continue;
    node.append(typeof ch === "string" || typeof ch === "number" ? document.createTextNode(String(ch)) : ch);
  }
  return node;
}

/**
 * Renders annotated prose with accessible wavy red-pencil slop spans (DOM-only).
 * Interactive mode renders >=44x44px native <button> spans; static mode renders <mark> spans.
 */
export function renderAnnotatedSlopDocument(
  container,
  sourceText,
  spans,
  { selectedId = null, onSelect = null, emptyText = "Run analysis to underline AI-slop clichés inline." } = {},
) {
  const text = String(sourceText || "");
  if (!text.trim()) {
    container.replaceChildren(el("span", { className: "muted" }, emptyText));
    return;
  }

  const segments = buildAnnotatedSegments(text, spans);
  const frag = document.createDocumentFragment();
  let paraEl = el("p", { className: "rp-prose-para" });

  const appendTextWithBreaks = (str) => {
    const parts = str.split(/\n{2,}/);
    for (let i = 0; i < parts.length; i++) {
      if (i > 0) {
        frag.append(paraEl);
        paraEl = el("p", { className: "rp-prose-para" });
      }
      const lines = parts[i].split("\n");
      for (let j = 0; j < lines.length; j++) {
        if (j > 0) paraEl.append(document.createElement("br"));
        if (lines[j]) paraEl.append(document.createTextNode(lines[j]));
      }
    }
  };

  for (const seg of segments) {
    if (seg.kind === "text") {
      appendTextWithBreaks(seg.text);
      continue;
    }
    const s = seg.span;
    const scorePct = `${(s.maxScore * 100).toFixed(1)}%`;
    const labelText = `AI slop span: ${seg.text}, peak probability ${scorePct}, severity ${s.severity}`;
    if (typeof onSelect === "function") {
      const isSelected = selectedId === s.id;
      const btn = el(
        "button",
        {
          type: "button",
          className: `rp-slop-btn rp-sev-${s.severity}${isSelected ? " is-selected" : ""}`,
          "data-span-id": s.id,
          "aria-pressed": isSelected ? "true" : "false",
          "aria-label": labelText,
          onClick: () => onSelect(s),
        },
        el("span", { className: "rp-slop-underline" }, seg.text),
        el("span", { className: "rp-slop-prob", "aria-hidden": "true" }, s.maxScore.toFixed(2)),
      );
      paraEl.append(btn);
    } else {
      const mark = el(
        "mark",
        {
          className: `rp-slop-mark rp-sev-${s.severity}`,
          title: labelText,
        },
        el("span", { className: "rp-slop-underline" }, seg.text),
        el("span", { className: "rp-slop-prob" }, s.maxScore.toFixed(2)),
      );
      paraEl.append(mark);
    }
  }
  frag.append(paraEl);
  container.replaceChildren(frag);
}

/** Renders the per-token / WordPiece raw probability and [clean, slop] logit table. */
export function renderTokenProbabilityRows(
  tbody,
  frames,
  threshold,
  { emptyCols = 6, emptyText = "Run analysis to inspect raw token probabilities and logits." } = {},
) {
  const list = Array.isArray(frames) ? frames : [];
  if (!list.length) {
    tbody.replaceChildren(
      el("tr", null, el("td", { colspan: String(emptyCols), className: "muted" }, emptyText)),
    );
    return;
  }
  const frag = document.createDocumentFragment();
  for (const f of list) {
    const isHit = f.pSlop >= threshold;
    const pct = `${(f.pSlop * 100).toFixed(1)}%`;
    const logitsStr = Number.isFinite(f.l0) && Number.isFinite(f.l1)
      ? `[${f.l0.toFixed(2)}, ${f.l1.toFixed(2)}]`
      : "–";
    const marginStr = Number.isFinite(f.margin)
      ? `${f.margin >= 0 ? "+" : ""}${f.margin.toFixed(2)}`
      : "–";
    frag.append(
      el(
        "tr",
        { className: isHit ? "rp-row-hit" : "" },
        el("td", { className: "rp-mono" }, String(f.index)),
        el("td", { className: "rp-mono" }, f.token ?? f.text ?? ""),
        el(
          "td",
          null,
          el(
            "span",
            { className: `rp-badge ${isHit ? "is-bad" : "is-clean"}` },
            `${pct} ${isHit ? "SLOP" : "clean"}`,
          ),
        ),
        el("td", { className: "rp-mono" }, logitsStr),
        el("td", { className: "rp-mono" }, marginStr),
        el("td", { className: "rp-mono" }, f.isSubword ? "yes (##)" : "no"),
      ),
    );
  }
  tbody.replaceChildren(frag);
}

/** Renders horizontal sentence-level peak slop probability bars. */
export function renderSentenceBars(
  container,
  sentences,
  threshold,
  { emptyText = "Awaiting live sentence scoring…" } = {},
) {
  const list = Array.isArray(sentences) ? sentences : [];
  if (!list.length) {
    container.replaceChildren(el("p", { className: "muted", style: { margin: "0" } }, emptyText));
    return;
  }
  const frag = document.createDocumentFragment();
  const wrap = el("div", { className: "rp-dist-list" });
  list.forEach((s, idx) => {
    const hit = s.maxSlopProb >= threshold;
    const pct = Math.max(3, Math.round(s.maxSlopProb * 100));
    const snippet = s.text.length > 54 ? `${s.text.slice(0, 53)}…` : s.text;
    wrap.append(
      el(
        "div",
        { className: "rp-dist-row" },
        el(
          "div",
          { className: "rp-dist-head" },
          el("span", { className: "rp-dist-label" }, `S${idx + 1}: ${snippet}`),
          el(
            "span",
            { className: `rp-mono ${hit ? "rp-ink-bad" : "muted"}` },
            `${(s.maxSlopProb * 100).toFixed(1)}%`,
          ),
        ),
        el(
          "div",
          { className: "rp-bar-track", "aria-hidden": "true" },
          el("span", {
            className: `rp-bar-fill ${hit ? "is-bad" : "is-good"}`,
            style: { inlineSize: `${pct}%` },
          }),
        ),
      ),
    );
  });
  frag.append(wrap);
  container.replaceChildren(frag);
}

// ── 4. Validated Text Upload Guard & Tracked Blob Downloads ──────────────────

const ALLOWED_TEXT_EXT = /\.(txt|md|markdown|csv|tsv|json|jsonl|log)$/i;
const BINARY_MIME_PREFIX = /^(image|audio|video)\//i;
const BINARY_EXT = /\.(png|jpe?g|webp|gif|bmp|ico|pdf|zip|gz|tar|mp3|wav|ogg|mp4|webm|wasm|onnx|exe|bin)$/i;

export async function readValidatedTextFile(file, { maxBytes = MAX_UPLOAD_BYTES } = {}) {
  if (!file) throw new Error("No file selected.");
  const name = String(file.name || "unnamed");
  const mime = String(file.type || "");
  if (BINARY_EXT.test(name) || BINARY_MIME_PREFIX.test(mime) || mime === "application/pdf" || mime === "application/zip") {
    throw new Error(
      `Unsupported file "${name}" (${mime || "binary"}). Drop a plain-text .txt, .md, .csv, or .jsonl manuscript instead.`,
    );
  }
  if (!ALLOWED_TEXT_EXT.test(name) && mime && !mime.startsWith("text/") && mime !== "application/json") {
    throw new Error(
      `Unsupported file type "${name}" (${mime}). Only plain-text .txt, .md, .csv, and .jsonl files are accepted.`,
    );
  }
  if (file.size === 0) {
    throw new Error(`File "${name}" is empty. Choose a non-empty text file or pick a preset.`);
  }
  if (file.size > maxBytes) {
    throw new Error(
      `File "${name}" is ${(file.size / 1024).toFixed(0)} KB (limit ${(maxBytes / 1024).toFixed(0)} KB).`,
    );
  }
  const text = await file.text();
  if (text.includes("\u0000")) {
    throw new Error(`File "${name}" contains binary NUL bytes and cannot be parsed as UTF-8 prose.`);
  }
  if (!text.trim()) {
    throw new Error(`File "${name}" contains only whitespace. Select a prose preset or upload another file.`);
  }
  return text;
}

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
      // Ignore revoke error during teardown
    }
  }
  pendingDownloadUrls.clear();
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

export { RedpenEngine, Sst2ToneStageClient };
