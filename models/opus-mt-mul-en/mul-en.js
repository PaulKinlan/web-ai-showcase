// OPUS-MT Multilingual→English (Helsinki-NLP/opus-mt-mul-en → Xenova/opus-mt-mul-en)
// shared lifecycle-safe Web Worker clients, drop/paste wiring, tracked exports, and pure DOM / Canvas 2D renderers.
// Zero HTML string injection; zero raw hex colors (design tokens read from public/styles.css).

import {
  ATTENTION_HEADS,
  D_MODEL,
  DEBERTA_SIZE_MB,
  DECODER_BYTES,
  DECODER_LAYERS,
  DEVICE,
  DTYPE,
  ENCODER_BYTES,
  ENCODER_LAYERS,
  groupPiecesIntoWords,
  mapNliDistribution,
  MODEL_MAX_LENGTH,
  MODEL_ONNX_MB,
  MODEL_SIZE_MB,
  MODEL_TOTAL_BYTES,
  MODEL_VOCAB_SIZE,
  UNK_TOKEN_ID,
} from "./mul-en-core.mjs";

const OPUS_WORKER_URL = new URL("./worker.js", import.meta.url);
const ZEROSHOT_WORKER_URL = new URL("../zero-shot-text/worker.js", import.meta.url);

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

// ── OpusMulEnEngine (./worker.js) ────────────────────────────────────────────

export class OpusMulEnEngine extends FifoWorkerClient {
  constructor({ workerFactory = null } = {}) {
    super({ workerFactory, url: OPUS_WORKER_URL, name: "Opus-MT Multilingual→EN" });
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
          encoderLayers: msg.encoderLayers || ENCODER_LAYERS,
          decoderLayers: msg.decoderLayers || DECODER_LAYERS,
          dModel: msg.dModel || D_MODEL,
          attentionHeads: msg.attentionHeads || ATTENTION_HEADS,
          encoderBytes: msg.encoderBytes || ENCODER_BYTES,
          decoderBytes: msg.decoderBytes || DECODER_BYTES,
          onnxMB: msg.onnxMB || MODEL_ONNX_MB,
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
      return Promise.reject(new Error("Opus-MT Multilingual→EN model is not initialised yet."));
    }
    const id = ++this._id;
    return this._enqueue({ type: "translate", id, payload }, { onStream, onStep });
  }

  compareBeams(payload) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Opus-MT Multilingual→EN model is not initialised yet."));
    }
    const id = ++this._id;
    return this._enqueue({ type: "compareBeams", id, payload });
  }

  comparePrefix(payload) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Opus-MT Multilingual→EN model is not initialised yet."));
    }
    const id = ++this._id;
    return this._enqueue({ type: "comparePrefix", id, payload });
  }

  translateBatch(payload, { onStep = null } = {}) {
    if (!this.worker || !this.ready) {
      return {
        jobId: 0,
        promise: Promise.reject(new Error("Opus-MT Multilingual→EN model is not initialised yet.")),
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

// ── ZeroShotStageClient (reuses ../zero-shot-text/worker.js) ─────────────────

export class ZeroShotStageClient extends FifoWorkerClient {
  constructor({ workerFactory = null } = {}) {
    super({ workerFactory, url: ZEROSHOT_WORKER_URL, name: "DeBERTa-v3 Zero-Shot" });
    this.device = "wasm";
    this.dtype = "q8";
    this.sizeMB = DEBERTA_SIZE_MB;
  }

  _info() {
    return { device: this.device, dtype: this.dtype, sizeMB: this.sizeMB };
  }

  _onMessage(msg) {
    if (!msg || typeof msg !== "object") return;
    switch (msg.type) {
      case "progress":
        this.onProgress?.(msg.p);
        break;
      case "ready":
        this.device = msg.device || "wasm";
        this._resolveReady(this._info());
        break;
      case "result": {
        if (msg.id == null) return;
        this._settle(msg.id, (job) => {
          const classNames = Array.isArray(msg.classNames) && msg.classNames.length
            ? msg.classNames
            : ["contradiction", "entailment", "neutral"];
          const scoredRaw = Array.isArray(msg.scored) ? msg.scored : [];
          const nliRaw = Array.isArray(msg.nli) ? msg.nli : [];
          let nanCount = Number.isFinite(msg.ms) ? 0 : 1;

          const scored = scoredRaw.map((s) => {
            const val = Number(s?.score);
            if (!Number.isFinite(val)) nanCount += 1;
            return {
              label: String(s?.label ?? ""),
              score: Number.isFinite(val) ? val : 0,
            };
          });

          const nli = nliRaw.map((row) => {
            const logits = Array.isArray(row?.logits) ? row.logits.map(Number) : [];
            const probs = Array.isArray(row?.probs) ? row.probs.map(Number) : [];
            for (const x of [...logits, ...probs]) {
              if (!Number.isFinite(x)) nanCount += 1;
            }
            return {
              label: String(row?.label ?? ""),
              logits,
              probs,
              mapped: mapNliDistribution(classNames, logits, probs),
            };
          });

          job.resolve({
            id: msg.id,
            text: String(msg.text ?? ""),
            multiLabel: Boolean(msg.multiLabel),
            scored,
            nli,
            classNames,
            nanCount,
            ms: Number.isFinite(msg.ms) ? msg.ms : 0,
            device: msg.device || this.device,
          });
        });
        break;
      }
      case "error":
        this._handleError(msg);
        break;
    }
  }

  classify(text, labels, { multiLabel = false } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("DeBERTa-v3 Zero-Shot stage is not initialised yet."));
    }
    const cleanText = String(text ?? "").trim();
    const cleanLabels = (Array.isArray(labels) ? labels : [])
      .map((l) => String(l ?? "").trim())
      .filter(Boolean);
    if (!cleanText) {
      return Promise.reject(new Error("Zero-shot stage requires non-empty English text."));
    }
    if (cleanLabels.length < 2) {
      return Promise.reject(new Error("Provide at least 2 candidate triage labels."));
    }
    const id = ++this._id;
    return this._enqueue({
      type: "run",
      id,
      text: cleanText,
      labels: cleanLabels,
      multiLabel: Boolean(multiLabel),
    });
  }

  dispose(reason = "DeBERTa-v3 Zero-Shot released from memory") {
    // zero-shot-text/worker.js has no "dispose" handler; terminate() immediately frees its WASM heap.
    this._teardownWorker(makeDisposeError(reason), { sendDispose: false });
  }
}

// ── Drop-Zone & Window Paste Interop ─────────────────────────────────────────

const DEFAULT_TEXT_EXTS = [".txt", ".md", ".srt", ".csv", ".tsv"];

function isAllowedTextFile(file, allowedExts) {
  if (!file) return false;
  const name = String(file.name || "").toLowerCase();
  const type = String(file.type || "").toLowerCase();
  if (allowedExts.some((ext) => name.endsWith(ext))) return true;
  if (type.startsWith("text/") || type === "application/x-subrip" || type === "application/csv") {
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
          `Pasted file "${file.name || file.type}" is not a supported text/subtitle/CSV file.`,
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
    lang = "und",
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
    chip.className = "mul-tok-chip";
    if (tok.piece === "</s>" || tok.piece === "<pad>" || tok.piece === "<unk>") {
      chip.classList.add("is-special");
    } else if (tok.id === UNK_TOKEN_ID && tok.piece === ".") {
      chip.classList.add("is-unk");
    }
    const pieceSpan = document.createElement("span");
    pieceSpan.lang = lang;
    pieceSpan.textContent = tok.piece.replace(/\u2581/g, "▁");
    const idSpan = document.createElement("span");
    idSpan.className = "mul-tok-id";
    idSpan.textContent = `#${tok.id}`;
    chip.append(pieceSpan, idSpan);
    frag.append(chip);
  }
  if (tokens.length > visible.length) {
    const more = document.createElement("span");
    more.className = "mul-tok-chip";
    more.textContent = `+${tokens.length - visible.length} more`;
    frag.append(more);
  }
  container.append(frag);
}

export function renderWordFertility(
  container,
  tokens,
  { lang = "und", emptyText = "Run a translation to inspect per-word SentencePiece fertility." } =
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
    pill.className = `mul-word-pill ${level}`;
    pill.title = `${g.text}: ${g.count} SentencePiece piece${g.count === 1 ? "" : "s"} (${
      g.pieces.join(" · ")
    })`;

    const wordEl = document.createElement("span");
    wordEl.className = "mul-word-text";
    wordEl.lang = lang;
    wordEl.textContent = g.text;

    const piecesEl = document.createElement("span");
    piecesEl.className = "mul-word-pieces";
    piecesEl.lang = lang;
    piecesEl.textContent = g.pieces.join("·");

    const countEl = document.createElement("span");
    countEl.className = "mul-word-count";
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
      mark.className = "mul-diff-changed";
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
 * Draw theme-aware HiDPI Canvas 2D bar chart comparing decoding configs (latency & tok/s).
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
  const padX = 14;
  const barLeft = 142;
  const barMaxW = Math.max(60, cssW - barLeft - padX - 108);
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
    const lbl = r.noRepeatNgramSize > 0
      ? `B${r.beams} · ng=${r.noRepeatNgramSize}`
      : `Beam ${r.beams}`;

    ctx.fillStyle = color;
    ctx.fillText(lbl, padX, y + 12);

    ctx.fillStyle = border;
    ctx.fillRect(barLeft, y + 4, barMaxW, 16);

    ctx.fillStyle = colors[idx % colors.length];
    ctx.fillRect(barLeft, y + 4, w, 16);

    ctx.fillStyle = muted;
    ctx.fillText(`${Math.round(ms)} ms · ${tps} tok/s`, barLeft + barMaxW + 10, y + 12);
  });
}

/**
 * Pure DOM renderer for Stage 2 DeBERTa-v3 Zero-Shot scored queue probabilities + dynamic NLI logits.
 */
export function renderNliBreakdown(container, scored = [], nli = [], classNames = []) {
  container.textContent = "";
  if (!Array.isArray(scored) || scored.length === 0) {
    const p = document.createElement("p");
    p.className = "muted";
    p.textContent = "Run the 2-stage pipeline to inspect queue scores and 3-way NLI logits.";
    container.append(p);
    return;
  }

  const byLabel = new Map();
  for (const row of nli) {
    byLabel.set(row.label, row.mapped || mapNliDistribution(classNames, row.logits, row.probs));
  }

  const list = document.createElement("ol");
  list.className = "mul-nli-list";
  list.setAttribute("aria-label", "DeBERTa-v3 zero-shot triage routing scores");

  scored.forEach((item, idx) => {
    const li = document.createElement("li");
    li.className = idx === 0 ? "mul-nli-item is-top" : "mul-nli-item";

    const head = document.createElement("div");
    head.className = "mul-nli-head";
    const lbl = document.createElement("strong");
    lbl.textContent = item.label;
    const pct = document.createElement("span");
    pct.className = "mono";
    pct.textContent = `${(item.score * 100).toFixed(1)}%`;
    head.append(lbl, pct);

    const track = document.createElement("div");
    track.className = "mul-nli-track";
    track.setAttribute("aria-hidden", "true");
    const fill = document.createElement("div");
    fill.className = "mul-nli-fill";
    fill.style.inlineSize = `${Math.max(0, Math.min(100, item.score * 100)).toFixed(2)}%`;
    track.append(fill);

    li.append(head, track);

    const dist = byLabel.get(item.label);
    if (dist) {
      const sub = document.createElement("p");
      sub.className = "mul-nli-sub";
      sub.textContent = `NLI probs → entailment ${(dist.entailment.prob * 100).toFixed(1)}% ` +
        `(logit ${dist.entailment.logit.toFixed(2)}) · ` +
        `neutral ${(dist.neutral.prob * 100).toFixed(1)}% · ` +
        `contradiction ${(dist.contradiction.prob * 100).toFixed(1)}%`;
      li.append(sub);
    }

    list.append(li);
  });

  container.append(list);
}
