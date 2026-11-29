// Front-end lifecycle-safe Web Worker clients and DOM-only rendering helpers for
// facebook/opt-125m (Xenova/opt-125m, OPT-175B Non-Commercial Research) and Stage 2
// DeBERTa-v3 Zero-Shot (Xenova/nli-deberta-v3-xsmall, MIT, reusing ../zero-shot-text/worker.js).
//
// Guarantees:
//   - Strictly FIFO outbound queue (<= 1 in-flight op per worker)
//   - Worker-identity guards so stale worker events are ignored after dispose/teardown
//   - Fatal error/messageerror and load-phase error teardown so Retry spawns a fresh worker
//   - Coalesced load()
//   - Immediate-reject dispose() tagging err.isDisposed = true
//   - Pure DOM createElement builders (zero HTML string injection); tracked ObjectURL cleanup on pagehide
//   - Drag-drop preserving event propagation + capture-phase window drop/dragend cleanup
//   - Window paste listener respecting e.defaultPrevented and editable targets

import {
  DEBERTA_SIZE_MB,
  DEVICE,
  DTYPE,
  FFN_DIM,
  HIDDEN_SIZE,
  mapNliDistribution,
  MAX_POSITION_EMBEDDINGS,
  MODEL_SIZE_MB,
  NUM_HEADS,
  NUM_LAYERS,
  VOCAB_SIZE,
} from "./opt-core.mjs";

const OPT_WORKER_URL = new URL("./worker.js", import.meta.url);
const ZEROSHOT_WORKER_URL = new URL("../zero-shot-text/worker.js", import.meta.url);

function makeDisposedError(reason) {
  const err = new Error(reason || "Model released from memory");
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

/**
 * Shared FIFO worker base client.
 */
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
      onFatal(new Error(e?.message || `${this._name} worker failed to start or crashed`));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error(`${this._name} worker message deserialization failed`));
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

  _settle(id, fn) {
    const job = this._pending.get(id);
    if (!job) return;
    this._pending.delete(id);
    if (this._inFlight === id) this._inFlight = null;
    fn(job);
    this._pumpQueue();
  }

  _handleError(msg) {
    const err = new Error(msg.message || `${this._name} worker error`);
    if (msg.id != null) {
      this._settle(msg.id, (job) => job.reject(err));
    } else if (!this.ready || this._loadWaiters.length > 0) {
      this._teardownWorker(err);
    } else {
      const firstKey = this._pending.keys().next().value;
      if (firstKey != null) {
        this._settle(firstKey, (job) => job.reject(err));
      }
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

  _enqueue(payload, callbacks = {}) {
    const id = payload.id;
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, resolve, reject, ...callbacks });
      this._pumpQueue();
    });
  }
}

/**
 * Lifecycle-safe FIFO client for OPT-125M worker.js (Xenova/opt-125m, WASM q4).
 */
export class Opt125mEngine extends FifoWorkerClient {
  constructor({ workerFactory = null } = {}) {
    super({ workerFactory, url: OPT_WORKER_URL, name: "OPT-125M" });
    this.device = DEVICE;
    this.dtype = DTYPE;
    this.sizeMB = MODEL_SIZE_MB;
    this.meta = {
      vocabSize: VOCAB_SIZE,
      numLayers: NUM_LAYERS,
      hiddenSize: HIDDEN_SIZE,
      ffnDim: FFN_DIM,
      numHeads: NUM_HEADS,
      maxPositions: MAX_POSITION_EMBEDDINGS,
    };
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
        this.device = msg.device || DEVICE;
        this.dtype = msg.dtype || DTYPE;
        this.sizeMB = msg.sizeMB ?? MODEL_SIZE_MB;
        this.meta = {
          vocabSize: msg.vocabSize ?? VOCAB_SIZE,
          numLayers: msg.numLayers ?? NUM_LAYERS,
          hiddenSize: msg.hiddenSize ?? HIDDEN_SIZE,
          ffnDim: msg.ffnDim ?? FFN_DIM,
          numHeads: msg.numHeads ?? NUM_HEADS,
          maxPositions: msg.maxPositions ?? MAX_POSITION_EMBEDDINGS,
        };
        this._resolveReady(this._info());
        break;
      case "token": {
        if (msg.id == null) return;
        const job = this._pending.get(msg.id);
        job?.onToken?.({
          chunk: msg.chunk,
          tokens: msg.tokens,
          t: msg.t,
          ttftMs: msg.ttftMs,
        });
        break;
      }
      case "step": {
        if (msg.id == null) return;
        const job = this._pending.get(msg.id);
        job?.onStep?.(msg.done, msg.total, msg.stepLabel);
        break;
      }
      case "batchProgress": {
        if (msg.id == null) return;
        const job = this._pending.get(msg.id);
        job?.onStep?.(msg);
        break;
      }
      case "done":
      case "topkResult":
      case "compareDecodingResult":
      case "compareContextResult":
      case "batchResult":
        if (msg.id == null) return;
        this._settle(msg.id, (job) => job.resolve(msg));
        break;
      case "error":
        this._handleError(msg);
        break;
    }
  }

  /** Stream causal continuation tokens (strictly FIFO-serialized). */
  generate(payload = {}, { onToken = null } = {}) {
    if (!this.worker || !this.ready) {
      return {
        jobId: 0,
        promise: Promise.reject(new Error("OPT-125M model is not initialised yet.")),
      };
    }
    const id = ++this._id;
    const msg = { type: "generate", id, payload };
    const promise = this._enqueue(msg, { onToken });
    return { jobId: id, promise };
  }

  /** Single forward pass returning top-k next tokens, exact entropy, branching factor, and BPE pieces. */
  nextTokenTopK(payload = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("OPT-125M model is not initialised yet."));
    }
    const id = ++this._id;
    return this._enqueue({ type: "nextTokenTopK", id, payload });
  }

  /** Run Greedy vs Penalty vs Top-K vs Temperature sweep sequentially off-thread. */
  compareDecoding(payload = {}, { onStep = null } = {}) {
    if (!this.worker || !this.ready) {
      return {
        jobId: 0,
        promise: Promise.reject(new Error("OPT-125M model is not initialised yet.")),
      };
    }
    const id = ++this._id;
    const promise = this._enqueue({ type: "compareDecoding", id, payload }, { onStep });
    return { jobId: id, promise };
  }

  /** Run paired short-prefix vs rich-context comparison off-thread. */
  compareContextPair(payload = {}, { onStep = null } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("OPT-125M model is not initialised yet."));
    }
    const id = ++this._id;
    return this._enqueue({ type: "compareContextPair", id, payload }, { onStep });
  }

  /** Run sequential cancellable batch completions off-thread. */
  generateBatch(payload = {}, { onStep = null } = {}) {
    if (!this.worker || !this.ready) {
      return {
        jobId: 0,
        promise: Promise.reject(new Error("OPT-125M model is not initialised yet.")),
      };
    }
    const id = ++this._id;
    const promise = this._enqueue({ type: "generateBatch", id, payload }, { onStep });
    return { jobId: id, promise };
  }

  /** Cancel a queued or active job cleanly. */
  cancel(jobId = null) {
    if (jobId != null) {
      const idx = this._queue.findIndex((j) => j.id === jobId);
      if (idx >= 0) {
        const [removed] = this._queue.splice(idx, 1);
        const type = removed.payload?.type;
        if (type === "generateBatch") {
          removed.resolve({
            type: "batchResult",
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
            dtype: this.dtype,
          });
        } else {
          removed.resolve({
            type: type === "compareDecoding" ? "compareDecodingResult" : "done",
            id: jobId,
            continuation: "",
            runs: [],
            cancelled: true,
            nanCount: 0,
            ms: 0,
          });
        }
        return;
      }
    }
    if (this.worker && this._inFlight != null) {
      try {
        this.worker.postMessage({ type: "cancel", id: jobId ?? this._inFlight });
      } catch {
        // Worker already closed.
      }
    }
  }

  dispose(reason = "OPT-125M released from memory") {
    this._teardownWorker(makeDisposedError(reason), { sendDispose: true });
  }
}

/**
 * Lifecycle-safe FIFO Stage 2 client reusing ../zero-shot-text/worker.js
 * (Xenova/nli-deberta-v3-xsmall, 87.25 MB q8 WASM, MIT).
 */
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
      return Promise.reject(new Error("Zero-shot classifier requires non-empty text."));
    }
    if (cleanLabels.length < 2) {
      return Promise.reject(new Error("Provide at least 2 candidate classification labels."));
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
    this._teardownWorker(makeDisposedError(reason), { sendDispose: false });
  }
}

// ── File Upload, Drag-Drop (No stopPropagation) & Window Paste ────────────────

const DEFAULT_TEXT_EXTS = [".txt", ".md", ".csv", ".json", ".jsonl"];

function isAllowedTextFile(file, allowedExts) {
  if (!file) return false;
  const name = String(file.name || "").toLowerCase();
  const type = String(file.type || "").toLowerCase();
  if (allowedExts.some((ext) => name.endsWith(ext))) return true;
  if (
    type.startsWith("text/") ||
    type === "application/json" ||
    type === "application/x-ndjson" ||
    type === "application/csv"
  ) {
    return true;
  }
  return false;
}

/**
 * Full-hitbox drag-and-drop wiring on a drop zone + <input type="file">.
 * Calls e.preventDefault() (never stopping propagation) and clears hover state via
 * window capture-phase drop + dragend listeners.
 */
export function wireDropZone(
  zone,
  input,
  onFiles,
  {
    allowedExts = DEFAULT_TEXT_EXTS,
    multiple = false,
    onReject = null,
    win = typeof window !== "undefined" ? window : null,
  } = {},
) {
  if (!zone || !input) return () => {};
  const clearHover = () => zone.classList.remove("is-dragover");
  const onOver = (e) => {
    e.preventDefault();
    if (!input.disabled) zone.classList.add("is-dragover");
  };
  const onLeave = (e) => {
    if (!e.relatedTarget || !zone.contains(e.relatedTarget)) clearHover();
  };
  const handleFiles = (rawFiles) => {
    if (!rawFiles.length) return;
    const valid = [];
    for (const f of rawFiles) {
      if (!isAllowedTextFile(f, allowedExts)) {
        onReject?.(
          `Unsupported file "${f.name || f.type || "unknown"}". Expected ${
            allowedExts.join(", ")
          }.`,
        );
        return;
      }
      valid.push(f);
    }
    onFiles(multiple ? valid : valid[0], valid);
  };
  const onDrop = (e) => {
    e.preventDefault();
    clearHover();
    if (input.disabled) return;
    handleFiles([...(e.dataTransfer?.files || [])]);
  };
  const onChange = () => {
    clearHover();
    const raw = [...(input.files || [])];
    input.value = "";
    handleFiles(raw);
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
 * Window-level paste listener checking e.defaultPrevented and skipping editable targets.
 */
export function wireWindowPaste({
  onText = null,
  onFiles = null,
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
    const files = [...(cd.files || [])];
    if (files.length > 0) {
      e.preventDefault();
      for (const f of files) {
        if (!isAllowedTextFile(f, allowedExts)) {
          onReject?.(
            `Pasted file "${f.name || f.type}" is not supported (${allowedExts.join(", ")}).`,
          );
          return;
        }
      }
      onFiles?.(files);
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

// ── DOM-only element builder & diagnostics renderers (zero HTML string injection) ──

export function el(tag, props = {}, ...children) {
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
      Object.assign(node.style, v);
    } else if (k === "checked" || k === "disabled" || k === "hidden" || k === "selected") {
      node[k] = Boolean(v);
    } else if (k === "value") {
      node.value = String(v);
    } else {
      node.setAttribute(k, String(v));
    }
  }
  for (const child of children) {
    if (child == null || child === false) continue;
    if (typeof child === "string" || typeof child === "number") {
      node.append(document.createTextNode(String(child)));
    } else {
      node.append(child);
    }
  }
  return node;
}

export function renderBpeTokens(
  container,
  bpe,
  { showSpecial = false, emptyText = "Run generation to inspect byte-level BPE tokens." } = {},
) {
  container.replaceChildren();
  const pieces = Array.isArray(bpe?.pieces) ? bpe.pieces : [];
  const visible = showSpecial ? pieces : pieces.filter((p) => p.kind !== "special");
  if (!visible.length) {
    container.append(el("span", { className: "muted", textContent: emptyText }));
    return;
  }
  const frag = document.createDocumentFragment();
  for (const p of visible) {
    const cls = `opt-tok ${p.kind} role-${p.role}`;
    const roleLabel = p.role === "prompt" ? "prompt" : "generated";
    frag.append(
      el(
        "span",
        {
          className: cls,
          title: `${roleLabel} #${p.index + 1} · ID ${p.id} · raw "${p.display}"`,
        },
        el("span", { textContent: p.display }),
        el("span", { className: "opt-tok-id", textContent: String(p.id) }),
      ),
    );
  }
  container.append(frag);
}

export function renderTopKList(
  container,
  tokens,
  { emptyText = "Next-token distribution will appear here." } = {},
) {
  container.replaceChildren();
  const list = Array.isArray(tokens) ? tokens : [];
  if (!list.length) {
    container.append(el("p", { className: "muted", textContent: emptyText }));
    return;
  }
  const maxProb = Math.max(0.01, ...list.map((t) => Number(t.prob) || 0));
  const frag = document.createDocumentFragment();
  for (const t of list) {
    const prob = Number(t.prob) || 0;
    const widthPct = Math.max(2, Math.min(100, (prob / maxProb) * 100));
    frag.append(
      el(
        "div",
        {
          className: "opt-topk-row",
          title: `Token ID ${t.tokenId} · logit ${Number(t.logit).toFixed(2)}`,
        },
        el("code", { className: "opt-topk-tok", textContent: t.display || String(t.tokenId) }),
        el(
          "span",
          { className: "opt-topk-track", role: "presentation" },
          el("span", { className: "opt-topk-bar", style: { width: `${widthPct.toFixed(1)}%` } }),
        ),
        el("span", { className: "opt-topk-pct", textContent: `${(prob * 100).toFixed(1)}%` }),
      ),
    );
  }
  container.append(frag);
}

export function renderNliBreakdown(container, scored = [], nli = [], classNames = []) {
  container.replaceChildren();
  if (!Array.isArray(scored) || !scored.length) {
    container.append(
      el("p", {
        className: "muted",
        textContent:
          "Run Stage 1 + Stage 2 to audit generated text against topic & hallucination-risk labels.",
      }),
    );
    return;
  }

  const nliMap = new Map((nli || []).map((row) => [row.label, row]));
  const listWrap = el("div", { className: "opt-nli-list" });
  for (let i = 0; i < scored.length; i++) {
    const item = scored[i];
    const pct = Math.max(0, Math.min(100, (Number(item.score) || 0) * 100));
    const nliRow = nliMap.get(item.label);
    const mapped = nliRow?.mapped || mapNliDistribution(classNames, nliRow?.logits, nliRow?.probs);
    const isRisk = /repetitive|incoherent|hallucination|unverified|biased/i.test(item.label);
    const barClass = i === 0 && isRisk
      ? "opt-bar-fill warn"
      : i === 0
      ? "opt-bar-fill good"
      : "opt-bar-fill";

    listWrap.append(
      el(
        "div",
        { className: "opt-nli-item" },
        el(
          "div",
          { className: "opt-nli-head" },
          el("strong", { textContent: item.label }),
          el("span", { className: "mono", textContent: `${pct.toFixed(1)}%` }),
        ),
        el(
          "div",
          { className: "opt-bar-track", role: "presentation" },
          el("div", { className: barClass, style: { width: `${pct.toFixed(1)}%` } }),
        ),
        el(
          "div",
          { className: "opt-nli-logits mono" },
          `NLI (${classNames.join(" / ")}): entail ${
            (mapped.entailment.prob * 100).toFixed(1)
          }% (logit ${mapped.entailment.logit.toFixed(2)}) · neutral ${
            (mapped.neutral.prob * 100).toFixed(1)
          }% · contra ${(mapped.contradiction.prob * 100).toFixed(1)}%`,
        ),
      ),
    );
  }
  container.append(listWrap);
}

export async function readTextFile(file) {
  if (!file) throw new Error("No file selected.");
  if (file.size > 2 * 1024 * 1024) {
    throw new Error(`File "${file.name}" exceeds 2 MB browser text limit.`);
  }
  return await file.text();
}

export async function copyToClipboard(text) {
  try {
    if (navigator?.clipboard?.writeText) {
      await navigator.clipboard.writeText(String(text ?? ""));
      return true;
    }
  } catch {
    // Clipboard blocked or unavailable.
  }
  return false;
}

const activeBlobUrls = new Set();

export function triggerBlobDownload(filename, content, mimeType = "text/plain;charset=utf-8") {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  activeBlobUrls.add(url);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.rel = "noopener";
  a.style.display = "none";
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => {
    if (activeBlobUrls.delete(url)) {
      try {
        URL.revokeObjectURL(url);
      } catch {
        // Ignore revoke error.
      }
    }
  }, 60_000);
}

export function revokePendingDownloads() {
  for (const url of activeBlobUrls) {
    try {
      URL.revokeObjectURL(url);
    } catch {
      // Ignore revoke error.
    }
  }
  activeBlobUrls.clear();
}
