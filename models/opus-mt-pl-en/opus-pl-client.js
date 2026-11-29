// OPUS-MT Polish→English (Helsinki-NLP/opus-mt-pl-en → Xenova/opus-mt-pl-en) shared
// worker clients, drop/paste wiring, tracked exports, and pure DOM / Canvas 2D renderers.
// Pure DOM node construction, zero raw hex colours (design tokens read from public/styles.css).

import {
  DECODER_BYTES,
  DEVICE,
  DTYPE,
  ENCODER_BYTES,
  groupPiecesIntoWords,
  MODEL_MAX_LENGTH,
  MODEL_SIZE_MB,
  MODEL_TOTAL_BYTES,
  MODEL_VOCAB_SIZE,
  STAGE2_DTYPE,
  STAGE2_SIZE_MB,
} from "./opus-pl-core.mjs";

const OPUS_WORKER_URL = new URL("./worker.js", import.meta.url);
const SST2_WORKER_URL = new URL(
  "../distilbert-base-uncased-finetuned-sst-2-english/worker.js",
  import.meta.url,
);

function makeDisposeError(reason) {
  const err = new Error(reason);
  err.isDisposed = true;
  return err;
}

/**
 * Cooperative main-thread yield per modern-web-guidance (break-up-long-tasks).
 */
export async function yieldToMain() {
  if (typeof globalThis.scheduler?.yield === "function") {
    await globalThis.scheduler.yield();
  } else {
    await new Promise((resolve) => setTimeout(resolve, 0));
  }
}

// ── Shared FIFO Worker Client ────────────────────────────────────────────────

class FifoWorkerClient {
  constructor({ workerFactory = null, url, name }) {
    this._workerFactory = workerFactory;
    this._url = url;
    this._name = name;
    this.worker = null;
    this.ready = false;
    this.onProgress = null;
    this._loadId = 0;
    this._activeLoadId = null;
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
    this._activeLoadId = null;
    const w = this.worker;
    this.worker = null;
    if (w) {
      if (sendDispose) {
        try {
          w.postMessage({ type: "dispose" });
        } catch {
          // Worker already closed.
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
    for (const lw of waiters) lw.reject(err);

    const pending = [...this._pending.values()];
    this._pending.clear();
    this._inFlight = null;
    for (const p of pending) p.reject(err);

    const queued = this._queue;
    this._queue = [];
    for (const q of queued) q.reject(err);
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
        if (this._inFlight === job.id) this._inFlight = null;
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

  _resolveReady(info) {
    this.ready = true;
    this._activeLoadId = null;
    const waiters = this._loadWaiters;
    this._loadWaiters = [];
    for (const w of waiters) w.resolve(info);
    this._pumpQueue();
  }

  _handleError(msg) {
    if (
      msg.id == null &&
      msg.loadId != null &&
      this._activeLoadId != null &&
      msg.loadId !== this._activeLoadId
    ) {
      return;
    }
    const err = new Error(msg.message || `${this._name} worker error`);
    if (msg.id != null) {
      this._settle(msg.id, (job) => job.reject(err));
    } else if (!this.ready || this._loadWaiters.length > 0) {
      this._teardownWorker(err);
    } else {
      const firstKey = this._pending.keys().next().value;
      if (firstKey != null) this._settle(firstKey, (job) => job.reject(err));
    }
  }

  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) return Promise.resolve(this._info());
    const worker = this._ensureWorker();
    if (this._loadWaiters.length > 0) {
      return new Promise((resolve, reject) => {
        this._loadWaiters.push({ resolve, reject });
      });
    }
    const loadId = ++this._loadId;
    this._activeLoadId = loadId;
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      worker.postMessage({ type: "load", loadId });
    });
  }

  _enqueue(payload, extraMeta = {}) {
    return new Promise((resolve, reject) => {
      this._queue.push({ id: payload.id, payload, resolve, reject, ...extraMeta });
      this._pumpQueue();
    });
  }

  dispose(reason = `${this._name} released from memory`) {
    this._teardownWorker(makeDisposeError(reason), { sendDispose: true });
  }
}

// ── OpusPlEnEngine (./worker.js) ─────────────────────────────────────────────

export class OpusPlEnEngine extends FifoWorkerClient {
  constructor({ workerFactory = null } = {}) {
    super({ workerFactory, url: OPUS_WORKER_URL, name: "OPUS-MT PL→EN" });
    this.device = DEVICE;
    this.dtype = DTYPE;
    this.sizeMB = MODEL_SIZE_MB;
    this.meta = null;
  }

  _info() {
    return {
      device: this.device,
      dtype: this.dtype,
      sizeMB: this.sizeMB,
      meta: this.meta,
    };
  }

  _onMessage(msg) {
    if (!msg || typeof msg !== "object") return;
    switch (msg.type) {
      case "progress":
        this.onProgress?.(msg.p);
        break;
      case "ready":
        if (msg.loadId != null && this._activeLoadId != null && msg.loadId !== this._activeLoadId) {
          break;
        }
        this.device = msg.device || DEVICE;
        this.dtype = msg.dtype || DTYPE;
        this.sizeMB = msg.sizeMB ?? MODEL_SIZE_MB;
        this.meta = {
          vocabSize: msg.vocabSize || MODEL_VOCAB_SIZE,
          maxLength: msg.maxLength || MODEL_MAX_LENGTH,
          encoderBytes: msg.encoderBytes || ENCODER_BYTES,
          decoderBytes: msg.decoderBytes || DECODER_BYTES,
          totalBytes: msg.totalBytes || MODEL_TOTAL_BYTES,
        };
        this._resolveReady(this._info());
        break;
      case "stream":
        if (msg.id != null && this._pending.has(msg.id)) {
          this._pending.get(msg.id).onStream?.(msg.text);
        }
        break;
      case "batchProgress":
        if (msg.id != null && this._pending.has(msg.id)) {
          this._pending.get(msg.id).onStep?.(msg);
        }
        break;
      case "result":
        if (msg.id == null) return;
        this._settle(msg.id, (job) => job.resolve(msg));
        break;
      case "error":
        this._handleError(msg);
        break;
    }
  }

  translate(payload, { onStream = null, onStep = null } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("OPUS-MT PL→EN model is not initialised yet."));
    }
    const id = ++this._id;
    return this._enqueue({ type: "translate", id, payload }, { onStream, onStep });
  }

  compareBeams(payload) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("OPUS-MT PL→EN model is not initialised yet."));
    }
    const id = ++this._id;
    return this._enqueue({ type: "compareBeams", id, payload });
  }

  inspectWords(words, { numBeams = 2 } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("OPUS-MT PL→EN model is not initialised yet."));
    }
    const id = ++this._id;
    return this._enqueue({ type: "inspectWords", id, payload: { words, numBeams } });
  }

  translateBatch(payload, { onStep = null } = {}) {
    if (!this.worker || !this.ready) {
      return {
        jobId: 0,
        promise: Promise.reject(new Error("OPUS-MT PL→EN model is not initialised yet.")),
      };
    }
    const id = ++this._id;
    const promise = this._enqueue({ type: "translateBatch", id, payload }, { onStep });
    return { jobId: id, promise };
  }

  cancelBatch(jobId) {
    const idx = this._queue.findIndex((j) => j.id === jobId);
    if (idx >= 0) {
      const [removed] = this._queue.splice(idx, 1);
      removed.resolve({
        type: "result",
        mode: "translateBatch",
        id: jobId,
        results: [],
        completed: 0,
        total: removed.payload?.payload?.items?.length || 0,
        totalInTokens: 0,
        totalOutTokens: 0,
        nanCount: 0,
        totalMs: 0,
        cancelled: true,
        device: this.device,
      });
      return;
    }
    if (this.worker && this._inFlight === jobId) {
      try {
        this.worker.postMessage({ type: "cancel", id: jobId });
      } catch {
        // Worker already closed.
      }
    }
  }
}

// ── DistilBertSst2Client (reuses ../distilbert-base-uncased-finetuned-sst-2-english/worker.js) ──

export class DistilBertSst2Client extends FifoWorkerClient {
  constructor({ workerFactory = null } = {}) {
    super({ workerFactory, url: SST2_WORKER_URL, name: "DistilBERT SST-2" });
    this.device = "wasm";
    this.dtype = STAGE2_DTYPE;
    this.sizeMB = STAGE2_SIZE_MB;
    this.id2label = { 0: "NEGATIVE", 1: "POSITIVE" };
  }

  _info() {
    return {
      device: this.device,
      dtype: this.dtype,
      sizeMB: this.sizeMB,
      id2label: this.id2label,
    };
  }

  _onMessage(msg) {
    if (!msg || typeof msg !== "object") return;
    switch (msg.type) {
      case "progress":
        this.onProgress?.(msg.p);
        break;
      case "ready":
        this.device = msg.device || "wasm";
        this.dtype = msg.dtype || STAGE2_DTYPE;
        this.sizeMB = msg.sizeMB ?? STAGE2_SIZE_MB;
        if (msg.id2label) this.id2label = msg.id2label;
        this._resolveReady(this._info());
        break;
      case "result":
      case "batchResult":
        if (msg.id == null) return;
        this._settle(msg.id, (job) => job.resolve(msg));
        break;
      case "error":
        this._handleError(msg);
        break;
    }
  }

  classify(text, { includeTokens = true, includeLogits = true } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("DistilBERT SST-2 stage is not initialised yet."));
    }
    const clean = String(text ?? "").trim();
    if (!clean) {
      return Promise.reject(
        new Error("Stage 2 sentiment classification requires non-empty English text."),
      );
    }
    const id = ++this._id;
    return this._enqueue({
      type: "classify",
      id,
      text: clean,
      includeTokens,
      includeLogits,
    });
  }
}

// ── Drop-Zone & Window Paste Interop ─────────────────────────────────────────

const DEFAULT_TEXT_EXTS = [".txt", ".md", ".srt", ".csv", ".tsv", ".json"];

function isAllowedTextFile(file, allowedExts) {
  if (!file) return false;
  const name = String(file.name || "").toLowerCase();
  const type = String(file.type || "").toLowerCase();
  if (allowedExts.some((ext) => name.endsWith(ext))) return true;
  if (
    type.startsWith("text/") ||
    type === "application/x-subrip" ||
    type === "application/csv" ||
    type === "application/json"
  ) {
    return true;
  }
  return false;
}

/**
 * Full-hitbox drag-and-drop wiring on a text/document drop zone + <input type="file">.
 * Calls e.preventDefault() WITHOUT e.stopPropagation() and clears hover state via
 * window capture-phase drop + dragend listeners.
 */
export function wireDropZone(
  zone,
  input,
  onFileOrFiles,
  {
    allowedExts = DEFAULT_TEXT_EXTS,
    multiple = false,
    onReject = null,
    win = typeof window !== "undefined" ? window : null,
  } = {},
) {
  if (!zone || !input) return () => {};
  const clearHover = () => zone.classList.remove("is-dragover");
  const handleList = (rawFiles) => {
    const list = [...(rawFiles || [])];
    if (!list.length) return;
    const valid = list.filter((f) => isAllowedTextFile(f, allowedExts));
    if (valid.length === 0) {
      const first = list[0];
      onReject?.(
        `Unsupported file "${first.name || first.type || "unknown"}". Expected ${
          allowedExts.join(", ")
        }.`,
      );
      return;
    }
    if (valid.length < list.length) {
      const bad = list.find((f) => !isAllowedTextFile(f, allowedExts));
      onReject?.(
        `Unsupported file "${bad?.name || bad?.type || "unknown"}". Expected ${
          allowedExts.join(", ")
        }.`,
      );
      return;
    }
    onFileOrFiles(multiple ? valid : valid[0]);
  };

  const onOver = (e) => {
    e.preventDefault();
    if (!input.disabled) zone.classList.add("is-dragover");
  };
  const onLeave = (e) => {
    if (!e.relatedTarget || !zone.contains(e.relatedTarget)) clearHover();
  };
  const onDrop = (e) => {
    e.preventDefault();
    clearHover();
    if (input.disabled) return;
    handleList(e.dataTransfer?.files);
  };
  const onChange = () => {
    clearHover();
    const files = [...(input.files || [])];
    input.value = "";
    handleList(files);
  };

  zone.addEventListener("dragenter", onOver);
  zone.addEventListener("dragover", onOver);
  zone.addEventListener("dragleave", onLeave);
  zone.addEventListener("drop", onDrop);
  input.addEventListener("change", onChange);
  if (win && typeof win.addEventListener === "function") {
    win.addEventListener("drop", clearHover, true);
    win.addEventListener("dragend", clearHover, true);
  }
  return () => {
    zone.removeEventListener("dragenter", onOver);
    zone.removeEventListener("dragover", onOver);
    zone.removeEventListener("dragleave", onLeave);
    zone.removeEventListener("drop", onDrop);
    input.removeEventListener("change", onChange);
    if (win && typeof win.removeEventListener === "function") {
      win.removeEventListener("drop", clearHover, true);
      win.removeEventListener("dragend", clearHover, true);
    }
  };
}

/**
 * Window-level paste handler that checks e.defaultPrevented and editable targets
 * before handling pasted files or text.
 */
export function wirePasteTextOrFile({
  onText = null,
  onFile = null,
  onReject = null,
  allowedExts = DEFAULT_TEXT_EXTS,
  isBusy = () => false,
  win = typeof window !== "undefined" ? window : null,
  doc = typeof document !== "undefined" ? document : null,
} = {}) {
  const target = win && typeof win.addEventListener === "function" ? win : doc;
  if (!target || typeof target.addEventListener !== "function") return () => {};
  const onPaste = (e) => {
    if (e.defaultPrevented || isBusy()) return;
    const active = doc?.activeElement;
    if (
      active &&
      (active.tagName === "INPUT" || active.tagName === "TEXTAREA" || active.isContentEditable) &&
      active.type !== "file"
    ) {
      return;
    }
    const cd = e.clipboardData;
    if (!cd) return;
    const file = [...(cd.files || [])][0];
    if (file) {
      e.preventDefault();
      if (!isAllowedTextFile(file, allowedExts)) {
        onReject?.(
          `Pasted file "${file.name || file.type}" is not a supported text/subtitle/CSV/JSON file.`,
        );
        return;
      }
      onFile?.(file);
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

// ── Tracked ObjectURL Downloads ──────────────────────────────────────────────

const pendingDownloadUrls = new Set();

export function revokePendingDownloads() {
  for (const url of pendingDownloadUrls) {
    try {
      URL.revokeObjectURL(url);
    } catch {
      // Ignore revoke errors.
    }
  }
  pendingDownloadUrls.clear();
}

export function triggerBlobDownload(content, filename, mimeType = "text/plain;charset=utf-8") {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  pendingDownloadUrls.add(url);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.rel = "noopener";
  a.style.display = "none";
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => {
    if (pendingDownloadUrls.delete(url)) {
      try {
        URL.revokeObjectURL(url);
      } catch {
        // Ignore revoke errors.
      }
    }
  }, 60000);
}

if (typeof window !== "undefined") {
  window.addEventListener("pagehide", revokePendingDownloads);
}

// ── Pure DOM & Theme-Aware Canvas 2D Renderers (DOM APIs Only / No Raw Hex) ───

export function readToken(name, fallback = "currentColor") {
  if (typeof document === "undefined") return fallback;
  const v = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  return v || fallback;
}

export function renderTokenChips(
  container,
  tokens,
  {
    lang = "pl",
    maxVisible = 72,
    emptyText = "Run a translation to inspect real MarianTokenizer SentencePiece subwords.",
  } = {},
) {
  container.textContent = "";
  if (!Array.isArray(tokens) || tokens.length === 0) {
    const empty = document.createElement("p");
    empty.className = "muted";
    empty.textContent = emptyText;
    container.append(empty);
    return;
  }
  const frag = document.createDocumentFragment();
  const visible = tokens.slice(0, maxVisible);
  for (const tok of visible) {
    const chip = document.createElement("span");
    chip.className = "pl-tok-chip";
    if (tok.piece === "</s>" || tok.piece === "<pad>" || tok.piece === "<unk>") {
      chip.classList.add("is-special");
    }
    const pieceSpan = document.createElement("span");
    pieceSpan.lang = lang;
    pieceSpan.textContent = tok.piece.replace(/\u2581/g, "▁");
    const idSpan = document.createElement("span");
    idSpan.className = "pl-tok-id";
    idSpan.textContent = `#${tok.id}`;
    chip.append(pieceSpan, idSpan);
    frag.append(chip);
  }
  if (tokens.length > visible.length) {
    const more = document.createElement("span");
    more.className = "pl-tok-chip";
    more.textContent = `+${tokens.length - visible.length} more`;
    frag.append(more);
  }
  container.append(frag);
}

export function renderWordFertility(
  container,
  tokens,
  { lang = "pl", emptyText = "Run a translation to inspect per-word SentencePiece fertility." } =
    {},
) {
  container.textContent = "";
  const groups = groupPiecesIntoWords(tokens);
  if (!groups.length) {
    const empty = document.createElement("p");
    empty.className = "muted";
    empty.textContent = emptyText;
    container.append(empty);
    return;
  }
  const frag = document.createDocumentFragment();
  for (const g of groups.slice(0, 48)) {
    const pill = document.createElement("span");
    const level = g.count >= 4 ? "is-high" : g.count >= 2 ? "is-mid" : "is-one";
    pill.className = `pl-word-pill ${level}`;
    pill.title = `${g.text}: ${g.count} SentencePiece piece${g.count === 1 ? "" : "s"} (${
      g.pieces.join(" · ")
    })`;

    const wordEl = document.createElement("span");
    wordEl.className = "pl-word-text";
    wordEl.lang = lang;
    wordEl.textContent = g.text;

    const piecesEl = document.createElement("span");
    piecesEl.className = "pl-word-pieces";
    piecesEl.lang = lang;
    piecesEl.textContent = g.pieces.join("·");

    const countEl = document.createElement("span");
    countEl.className = "pl-word-count";
    countEl.textContent = `×${g.count}`;

    pill.append(wordEl, piecesEl, countEl);
    frag.append(pill);
  }
  container.append(frag);
}

export function renderDiffWords(container, tokens, { lang = "en" } = {}) {
  container.textContent = "";
  if (!Array.isArray(tokens) || tokens.length === 0) {
    container.textContent = "—";
    return;
  }
  const frag = document.createDocumentFragment();
  tokens.forEach((tok, idx) => {
    if (idx > 0) frag.append(document.createTextNode(" "));
    if (tok.kind === "changed") {
      const mark = document.createElement("mark");
      mark.className = "pl-diff-changed";
      mark.lang = lang;
      mark.textContent = tok.text;
      frag.append(mark);
    } else {
      const span = document.createElement("span");
      span.lang = lang;
      span.textContent = tok.text;
      frag.append(span);
    }
  });
  container.append(frag);
}

/**
 * Draw theme-aware HiDPI Canvas 2D bar chart comparing Beam 1 vs Beam 4 (and Beam 2) latency & tok/s.
 */
export function renderBeamLatencyChart(canvas, runs = []) {
  if (!canvas || !Array.isArray(runs) || runs.length === 0) return;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const cssW = Math.max(300, canvas.clientWidth || 520);
  const cssH = 190;
  canvas.width = Math.round(cssW * dpr);
  canvas.height = Math.round(cssH * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  const bgRaised = readToken("--bg-raised", "Canvas");
  const color = readToken("--color", "CanvasText");
  const muted = readToken("--muted", "GrayText");
  const border = readToken("--border", "GrayText");
  const accent = readToken("--accent", "Highlight");
  const good = readToken("--good", "Highlight");
  const warn = readToken("--warn", "Highlight");
  const fontMono = readToken("--font-mono", "ui-monospace, monospace");

  ctx.fillStyle = bgRaised;
  ctx.fillRect(0, 0, cssW, cssH);

  const maxMs = Math.max(50, ...runs.map((r) => Number(r.ms) || 0));
  const padX = 16;
  const barLeft = 92;
  const labelW = 128;
  const barMaxW = Math.max(60, cssW - barLeft - padX - labelW);
  const rowH = 44;
  const startY = 26;
  const colors = [good, accent, warn];

  ctx.font = `600 12px ${fontMono}`;
  ctx.textBaseline = "middle";

  runs.forEach((r, idx) => {
    const y = startY + idx * rowH;
    const ms = Math.max(0, Number(r.ms) || 0);
    const tps = r.metrics?.tokensPerSec ?? 0;
    const w = Math.max(6, (ms / maxMs) * barMaxW);

    ctx.fillStyle = color;
    ctx.fillText(`Beam ${r.beams}`, padX, y + 12);

    ctx.fillStyle = border;
    ctx.fillRect(barLeft, y + 4, barMaxW, 16);

    ctx.fillStyle = colors[idx % colors.length];
    ctx.fillRect(barLeft, y + 4, w, 16);

    ctx.fillStyle = muted;
    ctx.fillText(`${Math.round(ms)} ms · ${tps} tok/s`, barLeft + barMaxW + 8, y + 12);
  });
}

/**
 * Draw theme-aware HiDPI Canvas 2D horizontal probability bars for DistilBERT SST-2 Stage 2.
 */
export function renderSst2Canvas(
  canvas,
  probs = { POSITIVE: 0.5, NEGATIVE: 0.5 },
  rawLogits = null,
) {
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const cssW = Math.max(280, canvas.clientWidth || 520);
  const cssH = 98;
  canvas.width = Math.round(cssW * dpr);
  canvas.height = Math.round(cssH * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  const bgRaised = readToken("--bg-raised", "Canvas");
  const color = readToken("--color", "CanvasText");
  const muted = readToken("--muted", "GrayText");
  const border = readToken("--border", "GrayText");
  const good = readToken("--good", "Highlight");
  const bad = readToken("--bad", "Highlight");
  const fontMono = readToken("--font-mono", "ui-monospace, monospace");

  ctx.fillStyle = bgRaised;
  ctx.fillRect(0, 0, cssW, cssH);

  const posLogit = Array.isArray(rawLogits) ? rawLogits[1] : rawLogits?.POSITIVE;
  const negLogit = Array.isArray(rawLogits) ? rawLogits[0] : rawLogits?.NEGATIVE;
  const rows = [
    { label: "POSITIVE", val: Number(probs?.POSITIVE ?? 0), logit: posLogit, fill: good },
    { label: "NEGATIVE", val: Number(probs?.NEGATIVE ?? 0), logit: negLogit, fill: bad },
  ];

  const padX = 12;
  const barLeft = 96;
  const rightPad = 122;
  const barMaxW = Math.max(60, cssW - barLeft - rightPad);

  ctx.font = `600 12px ${fontMono}`;
  ctx.textBaseline = "middle";

  rows.forEach((r, idx) => {
    const y = 24 + idx * 42;
    const pct = Math.max(0, Math.min(1, r.val));
    ctx.fillStyle = color;
    ctx.fillText(r.label, padX, y + 8);

    ctx.fillStyle = border;
    ctx.fillRect(barLeft, y, barMaxW, 16);

    ctx.fillStyle = r.fill;
    ctx.fillRect(barLeft, y, Math.max(4, pct * barMaxW), 16);

    const logitText = Number.isFinite(r.logit)
      ? ` (z=${r.logit >= 0 ? "+" : ""}${r.logit.toFixed(2)})`
      : "";
    ctx.fillStyle = muted;
    ctx.fillText(`${(pct * 100).toFixed(1)}%${logitText}`, barLeft + barMaxW + 8, y + 8);
  });
}
