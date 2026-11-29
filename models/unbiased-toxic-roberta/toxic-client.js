// Front-end lifecycle-safe Web Worker clients and DOM-only rendering helpers for
// Unbiased-Toxic-RoBERTa (125.44 MB weights / 129.0 MB total WASM q8) and Stage 2
// DeBERTa-v3-XSmall Zero-Shot Policy Router (95.9 MB WASM q8).
//
// Invariants:
//   - Strict outbound FIFO serialization (<= 1 in-flight op per worker) on both clients.
//   - Worker-identity guards so late messages from terminated workers never corrupt state.
//   - Fatal "error" / "messageerror" and load-phase error teardown so Retry spawns a clean worker.
//   - Immediate-reject dispose() tagged with err.isDisposed = true so Release never flashes .status.err.
//   - ZERO HTML string injection (DOM-only element creation and SVG createElementNS).
//   - Tracked Blob URL cleanup on pagehide.

import {
  DEFAULT_ESCALATE_THRESHOLD,
  DEFAULT_POLICY_TEMPLATE,
  DEFAULT_REVIEW_THRESHOLD,
  DEFAULT_THRESHOLD,
  ID2LABEL,
  LABEL_META,
  STAGE2_DTYPE,
  STAGE2_SIZE_MB,
  WASM_DTYPE,
  WASM_SIZE_MB,
  WASM_TOTAL_MB,
} from "./toxic-core.mjs";

const TOXIC_WORKER_URL = new URL("./worker.js", import.meta.url);
const POLICY_WORKER_URL = new URL(
  "../deberta-v3-xsmall-zeroshot-v1-1-all-33/worker.js",
  import.meta.url,
);

function makeDisposedError(message) {
  const err = new Error(message || "Model released from memory");
  err.isDisposed = true;
  return err;
}

export function isDisposedError(err) {
  return Boolean(err && err.isDisposed === true);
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

  _handleError(msg) {
    const err = new Error(msg.message || `${this._name} worker error`);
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

  _enqueue(payload, extraMeta = {}) {
    return new Promise((resolve, reject) => {
      this._queue.push({ id: payload.id, payload, resolve, reject, ...extraMeta });
      this._pumpQueue();
    });
  }

  /** Terminate the worker and immediately reject pending promises with isDisposed=true. */
  dispose(reason = `${this._name} released from memory`) {
    this._teardownWorker(makeDisposedError(reason), { sendDispose: true });
  }
}

// ── 1. Unbiased-Toxic-RoBERTa Worker Client ──────────────────────────────────

export class UnbiasedToxicEngine extends FifoWorkerClient {
  constructor({ workerFactory = null } = {}) {
    super({ workerFactory, url: TOXIC_WORKER_URL, name: "Unbiased-Toxic-RoBERTa" });
    this.device = "wasm";
    this.dtype = WASM_DTYPE;
    this.sizeMB = WASM_SIZE_MB;
    this.totalMB = WASM_TOTAL_MB;
    this.id2label = ID2LABEL;
  }

  _info() {
    return {
      device: this.device,
      dtype: this.dtype,
      sizeMB: this.sizeMB,
      totalMB: this.totalMB,
      id2label: this.id2label,
    };
  }

  _onMessage(msg) {
    if (!msg || typeof msg !== "object") return;
    if (msg.type === "progress") {
      this.onProgress?.(msg.p);
    } else if (msg.type === "ready") {
      this.device = msg.device || "wasm";
      this.dtype = msg.dtype || WASM_DTYPE;
      this.sizeMB = msg.sizeMB ?? WASM_SIZE_MB;
      this.totalMB = msg.totalMB ?? WASM_TOTAL_MB;
      if (msg.id2label) this.id2label = msg.id2label;
      this._resolveReady(this._info());
    } else if (msg.type === "result" || msg.type === "batchResult") {
      if (msg.id == null) return;
      const job = this._pending.get(msg.id);
      if (!job) return;
      this._pending.delete(msg.id);
      if (this._inFlight === msg.id) this._inFlight = null;
      job.resolve(msg);
      this._pumpQueue();
    } else if (msg.type === "error") {
      this._handleError(msg);
    }
  }

  /** Coalesced load() for onnx-community/unbiased-toxic-roberta-ONNX (129.0 MB WASM q8). */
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

  /** Score a single comment across all 16 independent sigmoid heads in FIFO order. */
  classify(
    text,
    {
      includeTokens = true,
      threshold = DEFAULT_THRESHOLD,
      reviewThreshold = DEFAULT_REVIEW_THRESHOLD,
      escalateThreshold = DEFAULT_ESCALATE_THRESHOLD,
    } = {},
  ) {
    if (!this.worker || !this.ready) {
      return Promise.reject(
        new Error("Unbiased-Toxic-RoBERTa model is not initialised yet."),
      );
    }
    const id = ++this._id;
    return this._enqueue({
      type: "classify",
      id,
      text: String(text ?? ""),
      includeTokens: Boolean(includeTokens),
      threshold: Number(threshold),
      reviewThreshold: Number(reviewThreshold),
      escalateThreshold: Number(escalateThreshold),
    });
  }

  /** Score a batch of comments in FIFO order inside the worker. */
  classifyBatch(
    items,
    {
      includeTokens = false,
      threshold = DEFAULT_THRESHOLD,
      reviewThreshold = DEFAULT_REVIEW_THRESHOLD,
      escalateThreshold = DEFAULT_ESCALATE_THRESHOLD,
    } = {},
  ) {
    if (!this.worker || !this.ready) {
      return Promise.reject(
        new Error("Unbiased-Toxic-RoBERTa model is not initialised yet."),
      );
    }
    const id = ++this._id;
    return this._enqueue({
      type: "classifyBatch",
      id,
      items: Array.isArray(items) ? items : [],
      includeTokens: Boolean(includeTokens),
      threshold: Number(threshold),
      reviewThreshold: Number(reviewThreshold),
      escalateThreshold: Number(escalateThreshold),
    });
  }
}

// ── 2. Reused DeBERTa-v3 Zero-Shot Policy Router Client (Multi-Model Stage 2)

/**
 * Lifecycle-safe FIFO Stage 2 client reusing ../deberta-v3-xsmall-zeroshot-v1-1-all-33/worker.js
 * (MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33, 95.9 MB q8 WASM, MIT).
 */
export class ZeroShotPolicyClient extends FifoWorkerClient {
  constructor({ workerFactory = null } = {}) {
    super({ workerFactory, url: POLICY_WORKER_URL, name: "DeBERTa-v3 Zero-Shot Policy" });
    this.device = "wasm";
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
    if (msg.type === "progress") {
      this.onProgress?.(msg.p);
    } else if (msg.type === "ready") {
      this.device = msg.device || "wasm";
      this._resolveReady(this._info());
    } else if (msg.type === "classify-progress") {
      const job = this._pending.get(msg.id);
      job?.onItemProgress?.(msg);
    } else if (msg.type === "result") {
      if (msg.id == null) return;
      const job = this._pending.get(msg.id);
      if (!job) return;
      this._pending.delete(msg.id);
      if (this._inFlight === msg.id) this._inFlight = null;
      job.resolve(msg);
      this._pumpQueue();
    } else if (msg.type === "error") {
      this._handleError(msg);
    }
  }

  /** Coalesced load() for Stage 2 DeBERTa-v3-XSmall Zero-Shot (95.9 MB WASM q8). */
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

  /** Run zero-shot moderation policy categorization in FIFO order. */
  classify(
    text,
    labels,
    {
      hypothesisTemplate = DEFAULT_POLICY_TEMPLATE,
      multiLabel = false,
      onItemProgress = null,
    } = {},
  ) {
    if (!this.worker || !this.ready) {
      return Promise.reject(
        new Error("DeBERTa-v3 Zero-Shot Policy model is not initialised yet."),
      );
    }
    const cleanLabels = (Array.isArray(labels) ? labels : [])
      .map((l) => String(l ?? "").trim())
      .filter(Boolean);
    const id = ++this._id;
    return this._enqueue(
      {
        type: "classify",
        id,
        text: String(text ?? ""),
        labels: cleanLabels,
        hypothesisTemplate: String(hypothesisTemplate || DEFAULT_POLICY_TEMPLATE).trim() ||
          DEFAULT_POLICY_TEMPLATE,
        multiLabel: Boolean(multiLabel),
      },
      { onItemProgress },
    );
  }
}

// ── 3. DOM-Only Rendering & File/Export Helpers ──────────────────────────────

export function el(tag, props = {}, children = []) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (v === undefined || v === null) continue;
    if (k === "className") node.className = String(v);
    else if (k === "textContent") node.textContent = String(v);
    else if (k === "dataset" && typeof v === "object") {
      for (const [dk, dv] of Object.entries(v)) node.dataset[dk] = String(dv);
    } else if (k === "style" && typeof v === "object") {
      Object.assign(node.style, v);
    } else if (k in node && k !== "list") {
      node[k] = v;
    } else {
      node.setAttribute(k, String(v));
    }
  }
  for (const ch of Array.isArray(children) ? children : [children]) {
    if (ch !== null && ch !== undefined) node.append(ch);
  }
  return node;
}

export function isEditableTarget(target) {
  if (!target || typeof target !== "object") return false;
  if (target.isContentEditable) return true;
  const tag = String(target.tagName || "").toUpperCase();
  return tag === "TEXTAREA" || tag === "INPUT" || tag === "SELECT";
}

export function renderHeadBars(
  container,
  scores,
  { threshold = DEFAULT_THRESHOLD, showThreshold = true, sortDescending = false } = {},
) {
  container.replaceChildren();
  const list = Array.isArray(scores) ? [...scores] : [];
  if (sortDescending) list.sort((a, b) => Number(b.score ?? 0) - Number(a.score ?? 0));

  for (const item of list) {
    const meta = LABEL_META[item.label] || {
      short: item.label,
      group: "toxicity",
      badgeClass: "accent",
    };
    const score = Number(item.score ?? 0);
    const pct = Math.max(0, Math.min(100, score * 100));
    const active = score >= threshold;
    const toneClass = meta.group === "identity"
      ? active ? "accent" : "good"
      : active
      ? "bad"
      : score >= threshold * 0.5
      ? "warn"
      : "good";

    const trackChildren = [
      el("div", {
        className: `utr-bar-fill ${toneClass}`,
        style: { inlineSize: `${pct.toFixed(1)}%` },
      }),
    ];
    if (showThreshold) {
      trackChildren.push(
        el("div", {
          className: "utr-bar-thresh",
          style: { insetInlineStart: `${(threshold * 100).toFixed(1)}%` },
          title: `Threshold ${(threshold * 100).toFixed(0)}%`,
        }),
      );
    }

    const row = el("div", {
      className: "utr-bar-row",
      title: `${item.label}: ${(score * 100).toFixed(2)}%${
        item.logit != null ? ` (raw logit ${Number(item.logit).toFixed(3)})` : ""
      }`,
    }, [
      el("span", {
        className: `utr-bar-name ${active ? toneClass : ""}`,
        textContent: item.label,
      }),
      el("div", { className: "utr-bar-track" }, trackChildren),
      el("span", { className: "utr-bar-val", textContent: `${pct.toFixed(1)}%` }),
    ]);
    container.append(row);
  }
}

export function renderTokenChips(container, pieces, totalCount = 0) {
  container.replaceChildren();
  const list = Array.isArray(pieces) ? pieces : [];
  if (!list.length) {
    container.append(
      el("span", {
        className: "muted",
        textContent: "Run inference to inspect cased RoBERTa byte-level BPE tokens.",
      }),
    );
    return;
  }

  for (const p of list) {
    const cls = p.isSpecial
      ? "utr-tok special"
      : p.isUnknown
      ? "utr-tok unk"
      : p.isSubword
      ? "utr-tok sub"
      : "utr-tok";
    container.append(
      el("span", { className: cls, title: `Vocab ID ${p.id}` }, [
        el("span", { textContent: p.token }),
        el("span", { className: "utr-tok-id", textContent: `#${p.id}` }),
      ]),
    );
  }
  if (totalCount > list.length) {
    container.append(
      el("span", {
        className: "muted utr-mono",
        textContent: `+${totalCount - list.length} more tokens`,
      }),
    );
  }
}

/**
 * Render an accessible SVG sparkline of batch max-toxicity (0..100%) via createElementNS (ZERO innerHTML).
 */
export function renderToxicitySparklineSvg(
  container,
  rows,
  { reviewThreshold = DEFAULT_REVIEW_THRESHOLD, escalateThreshold = DEFAULT_ESCALATE_THRESHOLD } =
    {},
) {
  container.replaceChildren();
  const list = Array.isArray(rows) ? rows : [];
  if (!list.length) {
    container.append(
      el("span", {
        className: "muted",
        textContent: "Run a batch to plot the toxicity & subgroup parity timeline.",
      }),
    );
    return;
  }

  const NS = "http://www.w3.org/2000/svg";
  const width = 640;
  const height = 110;
  const padX = 18;
  const padY = 14;
  const plotW = width - padX * 2;
  const plotH = height - padY * 2;

  const svg = document.createElementNS(NS, "svg");
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  svg.setAttribute("class", "utr-sparkline-svg");
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", `Max toxicity sparkline across ${list.length} queued comments`);

  for (const thresh of [reviewThreshold, escalateThreshold]) {
    const lineY = padY + (1 - Math.max(0, Math.min(1, thresh))) * plotH;
    const rule = document.createElementNS(NS, "line");
    rule.setAttribute("x1", String(padX));
    rule.setAttribute("x2", String(width - padX));
    rule.setAttribute("y1", lineY.toFixed(1));
    rule.setAttribute("y2", lineY.toFixed(1));
    rule.setAttribute("class", "utr-spark-zero");
    svg.append(rule);
  }

  const points = list.map((r, idx) => {
    const x = list.length === 1 ? width / 2 : padX + (idx / (list.length - 1)) * plotW;
    const tox = Math.max(0, Math.min(1, Number(r.maxToxicity ?? 0)));
    const y = padY + (1 - tox) * plotH;
    return { x, y, tox, row: r, idx };
  });

  if (points.length >= 2) {
    const poly = document.createElementNS(NS, "polyline");
    poly.setAttribute(
      "points",
      points.map((p) => `${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(" "),
    );
    poly.setAttribute("class", "utr-spark-line");
    svg.append(poly);
  }

  for (const pt of points) {
    const dot = document.createElementNS(NS, "circle");
    dot.setAttribute("cx", pt.x.toFixed(1));
    dot.setAttribute("cy", pt.y.toFixed(1));
    dot.setAttribute("r", "4.5");
    const cls = pt.tox >= escalateThreshold ? "bad" : pt.tox >= reviewThreshold ? "warn" : "good";
    dot.setAttribute("class", `utr-spark-dot ${cls}`);
    const title = document.createElementNS(NS, "title");
    title.textContent = `#${pt.idx + 1} (${pt.row.bucket}: ${pt.row.maxToxicityLabel} ${
      (
        pt.tox * 100
      ).toFixed(1)
    }%)`;
    dot.append(title);
    svg.append(dot);
  }

  container.append(svg);
}

export function yieldToMain() {
  if (typeof globalThis.scheduler?.yield === "function") {
    return globalThis.scheduler.yield();
  }
  return new Promise((resolve) => setTimeout(resolve, 0));
}

export function readTextFile(file) {
  return new Promise((resolve, reject) => {
    if (!file) {
      reject(new Error("No file selected"));
      return;
    }
    if (file.size > 4 * 1024 * 1024) {
      reject(new Error(`File ${file.name} exceeds 4 MB local browser text limit`));
      return;
    }
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result ?? ""));
    reader.onerror = () => reject(reader.error || new Error(`Failed to read ${file.name}`));
    reader.readAsText(file);
  });
}

const pendingBlobUrls = new Set();

export function triggerBlobDownload(filename, content, mimeType) {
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
    pendingBlobUrls.delete(url);
    URL.revokeObjectURL(url);
  }, 1500);
}

export function revokePendingDownloads() {
  for (const url of pendingBlobUrls) {
    URL.revokeObjectURL(url);
  }
  pendingBlobUrls.clear();
}
