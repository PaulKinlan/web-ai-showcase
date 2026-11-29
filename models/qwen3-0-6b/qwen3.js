// Front-end lifecycle-safe Web Worker clients and DOM-only rendering helpers for
// Qwen/Qwen3-0.6B (onnx-community/Qwen3-0.6B-ONNX, Apache-2.0) and Stage 2 DeBERTa-v3
// Zero-Shot NLI auditor (Xenova/nli-deberta-v3-xsmall, MIT, reusing ../zero-shot-text/worker.js).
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
  computeTokenStats,
  DEVICE,
  DTYPE,
  evaluateAnswerConsistencyAndRisk,
  HIDDEN_SIZE,
  MAX_POSITION_EMBEDDINGS,
  MODEL_SIZE_MB,
  NUM_ATTENTION_HEADS,
  NUM_HIDDEN_LAYERS,
  NUM_KEY_VALUE_HEADS,
  splitThinkTrace,
  STAGE2_DTYPE,
  STAGE2_SIZE_MB,
  VOCAB_SIZE,
} from "./qwen3-core.mjs";

const QWEN3_WORKER_URL = new URL("./worker.js", import.meta.url);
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
 * Lifecycle-safe FIFO client for Qwen3-0.6B worker.js (onnx-community/Qwen3-0.6B-ONNX).
 */
export class Qwen3Engine extends FifoWorkerClient {
  constructor({ workerFactory = null } = {}) {
    super({ workerFactory, url: QWEN3_WORKER_URL, name: "Qwen3-0.6B" });
    this.device = DEVICE;
    this.dtype = DTYPE;
    this.sizeMB = MODEL_SIZE_MB;
    this.meta = {
      vocabSize: VOCAB_SIZE,
      numLayers: NUM_HIDDEN_LAYERS,
      hiddenSize: HIDDEN_SIZE,
      numHeads: NUM_ATTENTION_HEADS,
      numKvHeads: NUM_KEY_VALUE_HEADS,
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
          numLayers: msg.numLayers ?? NUM_HIDDEN_LAYERS,
          hiddenSize: msg.hiddenSize ?? HIDDEN_SIZE,
          numHeads: msg.numHeads ?? NUM_ATTENTION_HEADS,
          numKvHeads: msg.numKvHeads ?? NUM_KEY_VALUE_HEADS,
          maxPositions: msg.maxPositions ?? MAX_POSITION_EMBEDDINGS,
        };
        this._resolveReady(this._info());
        break;
      case "prompt": {
        if (msg.id == null) return;
        const job = this._pending.get(msg.id);
        job?.onPrompt?.(msg.template);
        break;
      }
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
      case "done": {
        if (msg.id == null) return;
        this._settle(msg.id, (job) => {
          const stats = computeTokenStats({
            tokenCount: msg.tokens,
            ttftMs: msg.ttftMs,
            totalMs: msg.ms,
            tokenTimestamps: msg.tokenTimestamps,
          });
          const split = splitThinkTrace(msg.text);
          job.resolve({
            text: msg.text,
            think: msg.think ?? split.think,
            answer: msg.answer ?? split.answer,
            hasThinkBlock: msg.hasThinkBlock ?? split.hasThinkBlock,
            closed: msg.closed ?? split.closed,
            budgetExhaustedInThink: msg.budgetExhaustedInThink ?? split.budgetExhaustedInThink,
            template: msg.template || "",
            promptTokens: msg.promptTokens ?? 0,
            promptTokenPieces: msg.promptTokenPieces || [],
            generatedTokenPieces: msg.generatedTokenPieces || [],
            thinkTokens: msg.thinkTokens ?? 0,
            answerTokens: msg.answerTokens ?? 0,
            budget: msg.budget ?? null,
            ms: stats.ms,
            ttftMs: stats.ttftMs,
            tokens: stats.tokens,
            tokensPerSec: stats.tokensPerSec,
            decodeTokensPerSec: stats.decodeTokensPerSec,
            medianItlMs: stats.medianItlMs,
            nanCount: msg.nanCount ?? 0,
            cancelled: Boolean(msg.cancelled),
            device: msg.device || this.device,
            dtype: msg.dtype || this.dtype,
          });
        });
        break;
      }
      case "topk-result": {
        if (msg.id == null) return;
        this._settle(msg.id, (job) => {
          job.resolve({
            prompt: msg.prompt || "",
            promptTokens: msg.promptTokens ?? 0,
            tokens: msg.tokens || [],
            entropyBits: msg.entropyBits ?? 0,
            totalVocab: msg.totalVocab ?? VOCAB_SIZE,
            nanCount: msg.nanCount ?? 0,
            ms: msg.ms ?? 0,
            device: msg.device || this.device,
            dtype: msg.dtype || this.dtype,
          });
        });
        break;
      }
      case "batchProgress": {
        if (msg.id == null) return;
        const job = this._pending.get(msg.id);
        job?.onBatchProgress?.(msg.step, msg.total, msg.entry);
        break;
      }
      case "batchResult": {
        if (msg.id == null) return;
        this._settle(msg.id, (job) => {
          job.resolve({
            results: msg.results || [],
            completed: msg.completed ?? 0,
            total: msg.total ?? 0,
            totalInTokens: msg.totalInTokens ?? 0,
            totalOutTokens: msg.totalOutTokens ?? 0,
            nanCount: msg.nanCount ?? 0,
            totalMs: msg.totalMs ?? 0,
            cancelled: Boolean(msg.cancelled),
            device: msg.device || this.device,
            dtype: msg.dtype || this.dtype,
          });
        });
        break;
      }
      case "error":
        this._handleError(msg);
        break;
      case "disposed":
        break;
    }
  }

  generate({
    messages = [],
    thinking = true,
    doSample = true,
    temperature = 0.6,
    topP = 0.95,
    topK = 20,
    repetitionPenalty = 1.05,
    maxNewTokens = 192,
    onPrompt = null,
    onToken = null,
  } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Qwen3-0.6B is not initialised yet."));
    }
    const id = ++this._id;
    return this._enqueue(
      {
        type: "generate",
        id,
        payload: {
          messages,
          thinking: thinking !== false,
          doSample: Boolean(doSample),
          temperature,
          topP,
          topK,
          repetitionPenalty,
          maxNewTokens,
        },
      },
      { onPrompt, onToken },
    );
  }

  nextTokenTopK({ messages = [], thinking = true, k = 10, temperature = 1.0 } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Qwen3-0.6B is not initialised yet."));
    }
    const id = ++this._id;
    return this._enqueue({
      type: "nextTokenTopK",
      id,
      payload: { messages, thinking: thinking !== false, k, temperature },
    });
  }

  generateBatch({
    items = [],
    systemPrompt = "",
    thinking = false,
    doSample = false,
    temperature = 0.0,
    topP = 0.95,
    topK = 20,
    repetitionPenalty = 1.05,
    maxNewTokens = 128,
    onBatchProgress = null,
  } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Qwen3-0.6B is not initialised yet."));
    }
    const id = ++this._id;
    return this._enqueue(
      {
        type: "generateBatch",
        id,
        payload: {
          items,
          systemPrompt,
          thinking: Boolean(thinking),
          doSample: Boolean(doSample),
          temperature,
          topP,
          topK,
          repetitionPenalty,
          maxNewTokens,
        },
      },
      { onBatchProgress },
    );
  }

  cancel(jobId = null) {
    if (!this.worker) return;
    const id = jobId ?? this._inFlight;
    try {
      this.worker.postMessage({ type: "cancel", id });
    } catch {
      // Ignore post failure if worker already closing.
    }
  }

  dispose(reason = "Qwen3-0.6B released from memory") {
    this._teardownWorker(makeDisposedError(reason), { sendDispose: true });
  }
}

/**
 * Lifecycle-safe FIFO client reusing ../zero-shot-text/worker.js (Xenova/nli-deberta-v3-xsmall).
 */
export class ZeroShotStageClient extends FifoWorkerClient {
  constructor({ workerFactory = null } = {}) {
    super({ workerFactory, url: ZEROSHOT_WORKER_URL, name: "DeBERTa-v3 NLI" });
    this.device = DEVICE;
    this.dtype = STAGE2_DTYPE;
    this.sizeMB = STAGE2_SIZE_MB;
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
    switch (msg.type) {
      case "progress":
        this.onProgress?.(msg.p);
        break;
      case "ready":
        this.device = msg.device || DEVICE;
        this._resolveReady(this._info());
        break;
      case "result": {
        if (msg.id == null) return;
        this._settle(msg.id, (job) => {
          const audit = evaluateAnswerConsistencyAndRisk({
            answer: job.answerText ?? msg.text,
            nliResult: msg,
          });
          job.resolve({
            text: msg.text,
            scored: msg.scored || [],
            nli: msg.nli || [],
            classNames: msg.classNames || ["contradiction", "neutral", "entailment"],
            multiLabel: Boolean(msg.multiLabel),
            ms: msg.ms ?? 0,
            device: msg.device || this.device,
            audit,
          });
        });
        break;
      }
      case "error":
        this._handleError(msg);
        break;
    }
  }

  classify({ text, labels, multiLabel = true, answerText = null } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("DeBERTa-v3 Zero-Shot NLI is not initialised yet."));
    }
    const id = ++this._id;
    return this._enqueue(
      {
        type: "run",
        id,
        text: String(text ?? ""),
        labels: Array.isArray(labels) ? labels : [],
        multiLabel: Boolean(multiLabel),
      },
      { answerText: answerText ?? text },
    );
  }

  dispose(reason = "DeBERTa-v3 Zero-Shot NLI released from memory") {
    this._teardownWorker(makeDisposedError(reason), { sendDispose: false });
  }
}

// ── DOM-only rendering & input UX helpers (zero HTML string injection) ───────

export function el(tag, attrs = null, ...children) {
  const node = document.createElement(tag);
  if (attrs) {
    for (const [k, v] of Object.entries(attrs)) {
      if (v == null || v === false) continue;
      if (k === "className") node.className = v;
      else if (k === "textContent") node.textContent = v;
      else if (k === "hidden") node.hidden = Boolean(v);
      else if (k === "disabled") node.disabled = Boolean(v);
      else if (k === "checked") node.checked = Boolean(v);
      else node.setAttribute(k, v === true ? "" : String(v));
    }
  }
  for (const ch of children) {
    if (ch == null || ch === false) continue;
    node.append(typeof ch === "string" ? document.createTextNode(ch) : ch);
  }
  return node;
}

export function renderTopKList(container, tokens = []) {
  if (!container) return;
  if (!tokens.length) {
    container.replaceChildren(
      el("p", {
        className: "muted",
        textContent: "Run a forward pass to inspect next-token probabilities.",
      }),
    );
    return;
  }
  const maxProb = Math.max(0.01, ...tokens.map((t) => Number(t.prob) || 0));
  const rows = tokens.map((t) => {
    const pct = ((Number(t.prob) || 0) * 100).toFixed(1);
    const barPct = Math.max(2, Math.round(((Number(t.prob) || 0) / maxProb) * 100));
    const track = el("span", { className: "q3-topk-track" });
    const bar = el("span", { className: "q3-topk-bar" });
    bar.style.inlineSize = `${barPct}%`;
    track.append(bar);
    return el(
      "div",
      { className: "q3-topk-row", title: `id=${t.tokenId} logit=${t.logit}` },
      el("span", { className: "q3-topk-tok", textContent: t.display || t.token || "" }),
      track,
      el("span", { className: "q3-topk-pct", textContent: `${pct}%` }),
    );
  });
  container.replaceChildren(...rows);
}

export function renderTokenPieces(container, pieces = []) {
  if (!container) return;
  if (!pieces.length) {
    container.replaceChildren(
      el("span", { className: "muted", textContent: "No generated token pieces yet." }),
    );
    return;
  }
  let inThink = false;
  const nodes = pieces.map((p) => {
    const label = String(p.display ?? p.token ?? "");
    const isSpecial = p.id === 151667 ||
      p.id === 151668 ||
      p.id === 151644 ||
      p.id === 151645 ||
      p.id === 151643 ||
      /^<\|.*\|>$/.test(p.token || "") ||
      p.token === "<think>" ||
      p.token === "</think>";
    if (p.id === 151667 || p.token === "<think>") inThink = true;
    const cls = ["q3-tok"];
    if (isSpecial) cls.push("special");
    else if (inThink) cls.push("think-tok");
    if (p.id === 151668 || p.token === "</think>") inThink = false;
    return el(
      "span",
      { className: cls.join(" "), title: `token id ${p.id}` },
      el("span", { textContent: label }),
      el("span", { className: "q3-tok-id", textContent: `#${p.id}` }),
    );
  });
  container.replaceChildren(...nodes);
}

export function renderNliAuditList(container, audit) {
  if (!container) return;
  const rows = audit?.rows || [];
  if (!rows.length) {
    container.replaceChildren(
      el("p", {
        className: "muted",
        textContent: "Run Stage 2 to inspect 3-way NLI consistency logits.",
      }),
    );
    return;
  }
  const items = rows.map((row) => {
    const low = row.label.toLowerCase();
    const isRisk = low.includes("hallucinat") || low.includes("contradict") ||
      low.includes("unsupported");
    const tone = isRisk ? (row.score >= 0.5 ? "bad" : "warn") : row.score >= 0.5 ? "good" : "warn";
    const fill = el("div", { className: `q3-bar-fill ${tone}` });
    fill.style.inlineSize = `${Math.max(2, Math.round(row.score * 100))}%`;
    const track = el("div", { className: "q3-bar-track" }, fill);
    return el(
      "div",
      { className: "q3-nli-item" },
      el(
        "div",
        { className: "q3-nli-head" },
        el("strong", { textContent: row.label }),
        el("span", { className: "mono", textContent: `${(row.score * 100).toFixed(1)}%` }),
      ),
      track,
      el("div", {
        className: "q3-nli-logits mono",
        textContent:
          `entail=${(row.entailment * 100).toFixed(1)}% · neutral=${
            (row.neutral * 100).toFixed(1)
          }% · ` +
          `contradict=${(row.contradiction * 100).toFixed(1)}%`,
      }),
    );
  });
  container.replaceChildren(...items);
}

/**
 * Wire drag-and-drop and file input without calling stopPropagation() on drop,
 * plus capture-phase window drop/dragend cleanup so drag state never sticks.
 */
export function wireDropZone(
  zoneEl,
  inputEl,
  onFiles,
  { isLocked = () => false, onReject = null, win = window } = {},
) {
  if (!zoneEl || !inputEl) return () => {};
  let dragDepth = 0;

  const clearDrag = () => {
    dragDepth = 0;
    zoneEl.classList.remove("is-drag");
  };

  const handleFiles = (files) => {
    const arr = Array.from(files || []);
    if (!arr.length) return;
    if (isLocked()) {
      onReject?.(
        "Wait for the current generation or batch run to finish before loading new files.",
        {
          locked: true,
        },
      );
      return;
    }
    onFiles(arr);
  };

  const onDragEnter = (e) => {
    e.preventDefault();
    dragDepth += 1;
    zoneEl.classList.add("is-drag");
  };
  const onDragOver = (e) => {
    e.preventDefault();
    zoneEl.classList.add("is-drag");
  };
  const onDragLeave = () => {
    dragDepth = Math.max(0, dragDepth - 1);
    if (dragDepth === 0) zoneEl.classList.remove("is-drag");
  };
  const onDrop = (e) => {
    e.preventDefault();
    clearDrag();
    handleFiles(e.dataTransfer?.files);
  };
  const onChange = () => {
    handleFiles(inputEl.files);
    inputEl.value = "";
  };
  const onWinDrop = () => clearDrag();
  const onWinDragEnd = () => clearDrag();

  zoneEl.addEventListener("dragenter", onDragEnter);
  zoneEl.addEventListener("dragover", onDragOver);
  zoneEl.addEventListener("dragleave", onDragLeave);
  zoneEl.addEventListener("drop", onDrop);
  inputEl.addEventListener("change", onChange);
  win.addEventListener("drop", onWinDrop, true);
  win.addEventListener("dragend", onWinDragEnd, true);

  return () => {
    zoneEl.removeEventListener("dragenter", onDragEnter);
    zoneEl.removeEventListener("dragover", onDragOver);
    zoneEl.removeEventListener("dragleave", onDragLeave);
    zoneEl.removeEventListener("drop", onDrop);
    inputEl.removeEventListener("change", onChange);
    win.removeEventListener("drop", onWinDrop, true);
    win.removeEventListener("dragend", onWinDragEnd, true);
  };
}

/**
 * Wire window paste for dropped/pasted text files or plain text outside editable elements.
 */
export function wirePasteInput(
  { onFiles = null, onText = null },
  { isLocked = () => false, onReject = null, win = window, doc = document } = {},
) {
  const onPaste = (e) => {
    if (e.defaultPrevented) return;
    const active = doc?.activeElement;
    const tag = active?.tagName?.toLowerCase();
    const isEditable = tag === "textarea" || tag === "input" || Boolean(active?.isContentEditable);

    const items = Array.from(e.clipboardData?.items || []);
    const files = items
      .filter((it) => it.kind === "file")
      .map((it) => it.getAsFile())
      .filter(Boolean);

    if (files.length && onFiles) {
      e.preventDefault();
      if (isLocked()) {
        onReject?.("Wait for the active run to finish before pasting files.", { locked: true });
        return;
      }
      onFiles(files);
      return;
    }

    if (!isEditable && onText) {
      const txt = e.clipboardData?.getData?.("text/plain") || "";
      if (txt.trim()) {
        e.preventDefault();
        if (isLocked()) {
          onReject?.("Wait for the active run to finish before pasting text.", { locked: true });
          return;
        }
        onText(txt);
      }
    }
  };
  win.addEventListener("paste", onPaste);
  return () => win.removeEventListener("paste", onPaste);
}

const pendingBlobUrls = new Set();

export function downloadText(filename, content, mimeType = "text/plain;charset=utf-8") {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  pendingBlobUrls.add(url);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.style.display = "none";
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => {
    if (pendingBlobUrls.has(url)) {
      pendingBlobUrls.delete(url);
      try {
        URL.revokeObjectURL(url);
      } catch {
        // Ignore already-revoked URL.
      }
    }
  }, 60_000);
}

export function revokePendingDownloads() {
  for (const url of pendingBlobUrls) {
    try {
      URL.revokeObjectURL(url);
    } catch {
      // Ignore already-revoked URL.
    }
  }
  pendingBlobUrls.clear();
}
