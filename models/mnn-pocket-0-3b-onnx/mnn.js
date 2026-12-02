// MNN-Pocket 0.3B — lifecycle-safe Web Worker clients + DOM-only helpers shared by all 5 routes.
//
// Invariants:
//   - Strict client-side FIFO (<= 1 in-flight generate/tokenize per worker) so interrupt() always targets
//     the visible job, and per-request token callbacks never cross-talk.
//   - Worker-identity guards: late messages from a terminated worker never touch state.
//   - Fatal "error"/"messageerror" tears the worker down so Retry spawns a fresh one.
//   - dispose() rejects pending work with err.isDisposed = true so "Release" never flashes .status.err.
//   - DOM is built with createElement/textContent only (zero HTML-string injection), zero raw hex colors.
//   - yieldToMain() = scheduler.yield() with a setTimeout(0) fallback (modern-web-guidance: break-up-long-tasks).

import { DEVICE, DTYPE, MODEL_SIZE_MB, segmentChatMl, STAGE1_DTYPE, STAGE1_SIZE_MB, validateTextUpload } from "./mnn-core.mjs";

const MNN_WORKER_URL = new URL("./worker.js", import.meta.url);
const MINILM_WORKER_URL = new URL("../minilm-embeddings/worker.js", import.meta.url);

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

/** Shared FIFO worker client: coalesced load, one in-flight job, fatal teardown, disposable. */
export class QueuedWorkerClient {
  constructor({ url, label, workerFactory = null, readyInfo = {} }) {
    this._url = url;
    this._label = label;
    this._workerFactory = workerFactory;
    this._readyInfo = readyInfo;
    this.worker = null;
    this.ready = false;
    this.info = null;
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
    const worker = this._workerFactory ? this._workerFactory(this._url) : new Worker(this._url, { type: "module" });
    const onFatal = (err) => {
      if (this.worker === worker) this._teardown(err);
    };
    worker.addEventListener("message", (e) => {
      if (this.worker === worker) this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => onFatal(new Error(e?.message || `${this._label} worker crashed or failed to start`)));
    worker.addEventListener("messageerror", () => onFatal(new Error(`${this._label} worker sent an unreadable message`)));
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
        // Already terminated.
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

  _pump() {
    if (this._inFlight != null || !this._queue.length || !this.worker || !this.ready) return;
    const job = this._queue.shift();
    this._inFlight = job.id;
    this._pending.set(job.id, job);
    this._beforeDispatch(job);
    try {
      this.worker.postMessage(job.payload);
    } catch (err) {
      this._settle(job.id, null, err instanceof Error ? err : new Error(String(err)));
    }
  }

  /** Subclass hook run right before a job is posted to the worker. */
  _beforeDispatch() {}

  _settle(id, value, err) {
    const job = this._pending.get(id);
    if (!job) return;
    this._pending.delete(id);
    if (this._inFlight === id) this._inFlight = null;
    if (err) job.reject(err);
    else job.resolve(value);
    this._pump();
  }

  _onMessage(msg) {
    if (!msg || typeof msg !== "object") return;
    if (msg.type === "progress") {
      this.onProgress?.(msg.p);
    } else if (msg.type === "ready") {
      this.ready = true;
      this._loading = false;
      this.info = { ...this._readyInfo, ...msg };
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      for (const w of waiters) w.resolve(this.info);
      this._pump();
    } else if (msg.type === "token") {
      this._pending.get(msg.id)?.onToken?.(msg);
    } else if (msg.type === "result" || msg.type === "tokenized") {
      if (msg.id != null) this._settle(msg.id, msg, null);
    } else if (msg.type === "error") {
      const err = new Error(msg.message || `${this._label} worker error`);
      if (msg.id != null && this._pending.has(msg.id)) this._settle(msg.id, null, err);
      else if (!this.ready || this._loadWaiters.length) this._teardown(err);
      else if (this._inFlight != null) this._settle(this._inFlight, null, err);
    }
  }

  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) return Promise.resolve(this.info);
    const worker = this._ensureWorker();
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (this._loadWaiters.length === 1 && !this._loading) {
        this._loading = true;
        worker.postMessage({ type: "load" });
      }
    });
  }

  _enqueue(payloadNoId, extra = {}) {
    if (!this.worker || !this.ready) return Promise.reject(new Error(`${this._label} is not initialised yet.`));
    const id = ++this._id;
    const payload = { ...payloadNoId, id };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, resolve, reject, ...extra });
      this._pump();
    });
  }

  get busy() {
    return this._inFlight != null || this._queue.length > 0;
  }

  dispose(reason = `${this._label} released from memory`) {
    this._teardown(makeDisposedError(reason), { sendDispose: true });
  }
}

/** Stage-2 / primary client for onnx-community/MNN-Pocket-0.3B-ONNX (this route's worker.js). */
export class MnnEngine extends QueuedWorkerClient {
  constructor({ workerFactory = null, shared = globalThis.crossOriginIsolated === true } = {}) {
    super({
      url: MNN_WORKER_URL,
      label: "MNN-Pocket 0.3B",
      workerFactory,
      readyInfo: { device: DEVICE, dtype: DTYPE, sizeMB: MODEL_SIZE_MB },
    });
    // WASM decoding never yields a macrotask between tokens, so a postMessage "interrupt" would only be
    // read after generate() returns. When cross-origin isolated, a SharedArrayBuffer flag is read by the
    // worker's stopping criteria on EVERY token, so Stop takes effect at the next token.
    this.interruptFlag = shared && typeof SharedArrayBuffer === "function" ? new SharedArrayBuffer(4) : null;
  }

  get canInterruptMidGeneration() {
    return Boolean(this.interruptFlag);
  }

  _beforeDispatch(job) {
    if (this.interruptFlag) Atomics.store(new Int32Array(this.interruptFlag), 0, 0);
    if (job.payload.type === "generate") job.payload.interruptFlag = this.interruptFlag;
  }

  /** Streams a completion; onToken receives {text, tokens, ttftMs, elapsedMs} snapshots. */
  generate({ messages, prompt = "", params = {}, thinkPrefill = false, prefill = "", tools = null } = {}, { onToken = null } = {}) {
    return this._enqueue({ type: "generate", messages, prompt, params, thinkPrefill, prefill, tools }, { onToken });
  }

  tokenize(text) {
    return this._enqueue({ type: "tokenize", text: String(text ?? "") });
  }

  /** Stops the in-flight generation at the next token (shared flag) or right after it (message fallback). */
  interrupt() {
    if (!this.worker || this._inFlight == null) return;
    if (this.interruptFlag) Atomics.store(new Int32Array(this.interruptFlag), 0, 1);
    this.worker.postMessage({ type: "interrupt" });
  }
}

/** Stage 1 client reusing the BUILT models/minilm-embeddings/worker.js (Xenova/all-MiniLM-L6-v2, q8). */
export class MiniLmStageClient extends QueuedWorkerClient {
  constructor({ workerFactory = null } = {}) {
    super({
      url: MINILM_WORKER_URL,
      label: "all-MiniLM-L6-v2",
      workerFactory,
      readyInfo: { device: "wasm", dtype: STAGE1_DTYPE, sizeMB: STAGE1_SIZE_MB },
    });
  }

  /** Mean-pooled, L2-normalised 384-d sentence vectors for a batch of texts. */
  embed(texts) {
    return this._enqueue({ type: "run", texts: Array.from(texts || [], (t) => String(t)) });
  }
}

// ── DOM-only helpers ─────────────────────────────────────────────────────────

export function el(tag, attrs = null, ...children) {
  const node = document.createElement(tag);
  if (attrs) {
    for (const [key, val] of Object.entries(attrs)) {
      if (val === undefined || val === null || val === false) continue;
      if (key === "className") node.className = val;
      else if (key === "text") node.textContent = String(val);
      else if (key === "style" && typeof val === "object") Object.assign(node.style, val);
      else if (key.startsWith("on") && typeof val === "function") node.addEventListener(key.slice(2).toLowerCase(), val);
      else if (val === true) node.setAttribute(key, "");
      else node.setAttribute(key, String(val));
    }
  }
  for (const child of children.flat()) {
    if (child == null || child === false) continue;
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return node;
}

/** Renders a ChatML prompt with highlighted control tokens + their real vocabulary ids. */
export function renderChatMlInspector(host, prompt) {
  const frag = document.createDocumentFragment();
  for (const seg of segmentChatMl(prompt)) {
    if (seg.kind === "special") {
      frag.append(el("mark", { className: "mp-special", title: `token id ${seg.id}` }, seg.text, el("sub", null, String(seg.id))));
    } else {
      frag.append(document.createTextNode(seg.text));
    }
  }
  host.replaceChildren(frag);
}

/** Small metric tile grid: [{label, value, id?}] → .mp-metric tiles. */
export function renderMetrics(host, items) {
  host.replaceChildren(
    ...items.map((it) => el("div", { className: "mp-metric" }, el("span", null, it.label), el("strong", it.id ? { id: it.id } : null, it.value))),
  );
}

export function badge(text, tone = "") {
  return el("span", { className: `mp-badge${tone ? ` is-${tone}` : ""}` }, text);
}

const pendingUrls = new Set();

/** Triggers a real file download from text and returns the byte length. */
export function triggerDownload(text, filename, mime = "text/plain;charset=utf-8") {
  const blob = new Blob([text], { type: mime });
  const url = URL.createObjectURL(blob);
  pendingUrls.add(url);
  const a = el("a", { href: url, download: filename });
  a.hidden = true;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => {
    URL.revokeObjectURL(url);
    pendingUrls.delete(url);
  }, 4000);
  return blob.size;
}

export function revokePendingDownloads() {
  for (const url of pendingUrls) URL.revokeObjectURL(url);
  pendingUrls.clear();
}

/** Validates (extension, size, MZ/NUL sniff) and reads a dropped/picked text document. */
export async function readTextFile(file) {
  const pre = validateTextUpload({ name: file?.name, size: file?.size, type: file?.type });
  if (!pre.ok) throw new Error(pre.error);
  const head = new Uint8Array(await file.slice(0, 4096).arrayBuffer());
  const sniff = validateTextUpload({ name: file.name, size: file.size, type: file.type }, head);
  if (!sniff.ok) throw new Error(sniff.error);
  let text = await file.text();
  if (sniff.ext === ".json") {
    try {
      text = JSON.stringify(JSON.parse(text), null, 1);
    } catch {
      throw new Error(`"${file.name}" is not valid JSON — fix it or drop it as .txt.`);
    }
  }
  return { name: file.name, text: text.slice(0, 6000), truncated: text.length > 6000, chars: text.length };
}

/** Wires a drop zone + file input to readTextFile with on-page success/error callbacks. */
export function wireTextDrop({ zone, input, onText, onError }) {
  const handle = async (file) => {
    if (!file) return;
    try {
      onText(await readTextFile(file));
    } catch (err) {
      onError(err?.message || String(err));
    }
  };
  input?.addEventListener("change", () => {
    handle(input.files?.[0]);
    input.value = "";
  });
  if (!zone) return;
  zone.addEventListener("dragover", (e) => {
    e.preventDefault();
    zone.classList.add("is-dragover");
  });
  zone.addEventListener("dragleave", () => zone.classList.remove("is-dragover"));
  zone.addEventListener("drop", (e) => {
    e.preventDefault();
    zone.classList.remove("is-dragover");
    handle(e.dataTransfer?.files?.[0]);
  });
}

/** Formats a result's telemetry for status lines; never prints NaN. */
export function describeTelemetry(res) {
  const ttft = Number.isFinite(res?.ttftMs) ? res.ttftMs : 0;
  const tps = Number.isFinite(res?.decodeTokPerSec) ? res.decodeTokPerSec : 0;
  const gen = Number.isFinite(res?.generatedTokens) ? res.generatedTokens : 0;
  const ms = Number.isFinite(res?.genMs) ? res.genMs : 0;
  return `${gen} tokens · TTFT ${ttft} ms · ${tps} tok/s decode · ${ms} ms total · ${res?.stopReason || "done"}`;
}
