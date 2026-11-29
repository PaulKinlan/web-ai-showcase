// DistilBERT-NER front-end: lifecycle-safe Web Worker clients + DOM-only rendering helpers.
//
// Exports
//   - NerEngine        FIFO client for ./worker.js (onnx-community/distilbert-NER-ONNX, 65.77 MB WASM q8)
//   - NliStageClient   FIFO client for ./nli-worker.js (Xenova/nli-deberta-v3-xsmall, 87.25 MB WASM q8)
//   - el, renderHighlighted, renderRedacted, renderTokenTable, drawGraph, readTextFile,
//     copyToClipboard, triggerBlobDownload, revokePendingDownloads, yieldToMain, cssColor
//
// Invariants
//   - ≤ 1 request in flight per worker; later calls wait in a strict FIFO queue.
//   - load() is coalesced: concurrent callers share one "load" message and one ready event.
//   - Worker identity guard: late messages from a terminated worker are ignored.
//   - Fatal error / messageerror / load-phase error tears the worker down so Retry spawns a clean one.
//   - dispose() rejects every queued / in-flight / load promise immediately with err.isDisposed = true
//     so pages can suppress the error on Release (no red flash) while real failures still surface.
//   - ZERO HTML-string injection: every node is built with createElement / TextNode.

import { DEFAULT_STRATEGY, ENTITY_META, ID2LABEL, NUM_LABELS, STAGE2_DTYPE, STAGE2_SIZE_MB, WASM_DTYPE, WASM_SIZE_MB } from "./ner-core.mjs";

const NER_WORKER_URL = new URL("./worker.js", import.meta.url);
const NLI_WORKER_URL = new URL("./nli-worker.js", import.meta.url);

export function makeDisposedError(message) {
  const err = new Error(message || "Model released from memory");
  err.isDisposed = true;
  return err;
}

// ── 1. Shared FIFO worker client ─────────────────────────────────────────────

class FifoWorkerClient {
  constructor({ url, name, workerFactory = null }) {
    this._url = url;
    this._name = name;
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = "wasm";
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
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };
    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      e?.preventDefault?.();
      onFatal(new Error(e?.message || `${this._name} worker crashed or failed to start`));
    });
    worker.addEventListener("messageerror", () => onFatal(new Error(`${this._name} worker sent an unreadable message`)));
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
        // Already terminated.
      }
    }
    const waiters = this._loadWaiters;
    this._loadWaiters = [];
    for (const x of waiters) x.reject(err);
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

  _settle(id, fn) {
    const job = this._pending.get(id);
    if (!job) return;
    this._pending.delete(id);
    if (this._inFlight === id) this._inFlight = null;
    fn(job);
    this._pumpQueue();
  }

  _readyInfo() {
    return { device: this.device };
  }

  _applyReady(msg) {
    this.device = msg.device || "wasm";
  }

  _onMessage(msg) {
    if (!msg || typeof msg !== "object") return;
    if (msg.type === "progress") {
      this.onProgress?.(msg.p);
    } else if (msg.type === "ready") {
      this.ready = true;
      this._loading = false;
      this._applyReady(msg);
      const info = this._readyInfo();
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      for (const w of waiters) w.resolve(info);
      this._pumpQueue();
    } else if (msg.type === "batchProgress") {
      const job = this._pending.get(msg.id);
      job?.onProgress?.(msg.done, msg.total);
    } else if (msg.type === "result" || msg.type === "batchResult") {
      if (msg.id == null) return;
      this._settle(msg.id, (job) => job.resolve(msg));
    } else if (msg.type === "error") {
      const err = new Error(msg.message || `${this._name} worker error`);
      if (msg.id != null && this._pending.has(msg.id)) {
        this._settle(msg.id, (job) => job.reject(err));
      } else if (!this.ready || this._loadWaiters.length > 0) {
        // Load-phase failure: tear down so Retry starts a fresh worker.
        this._teardownWorker(err);
      } else if (this._inFlight != null) {
        this._settle(this._inFlight, (job) => job.reject(err));
      }
    }
  }

  /** Coalesced load(): one "load" message no matter how many concurrent callers. */
  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) return Promise.resolve(this._readyInfo());
    const worker = this._ensureWorker();
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (this._loadWaiters.length === 1 && !this._loading) {
        this._loading = true;
        worker.postMessage({ type: "load" });
      }
    });
  }

  _request(payload, { onProgress = null } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error(`${this._name} is not initialised yet.`));
    }
    const id = ++this._id;
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload: { ...payload, id }, resolve, reject, onProgress });
      this._pumpQueue();
    });
  }

  /** Terminate the worker; every queued / in-flight / load promise rejects with err.isDisposed. */
  dispose(reason) {
    this._teardownWorker(makeDisposedError(reason || `${this._name} released from memory`), { sendDispose: true });
  }
}

// ── 2. Stage 1 · DistilBERT-NER client ───────────────────────────────────────

export class NerEngine extends FifoWorkerClient {
  constructor({ workerFactory = null } = {}) {
    super({ url: NER_WORKER_URL, name: "DistilBERT-NER", workerFactory });
    this.dtype = WASM_DTYPE;
    this.sizeMB = WASM_SIZE_MB;
    this.numLabels = NUM_LABELS;
    this.id2label = ID2LABEL;
  }

  _applyReady(msg) {
    this.device = msg.device || "wasm";
    this.dtype = msg.dtype || WASM_DTYPE;
    this.sizeMB = msg.sizeMB ?? WASM_SIZE_MB;
    this.numLabels = msg.numLabels ?? NUM_LABELS;
    if (msg.id2label) this.id2label = msg.id2label;
  }

  _readyInfo() {
    return { device: this.device, dtype: this.dtype, sizeMB: this.sizeMB, numLabels: this.numLabels, id2label: this.id2label };
  }

  /** Extract entities from one text (FIFO). `withProbs` adds the full 9-way softmax per token. */
  extract(text, { withProbs = true, strategy = DEFAULT_STRATEGY } = {}) {
    return this._request({ type: "extract", text: String(text ?? ""), withProbs: Boolean(withProbs), strategy });
  }

  /** Extract entities from many docs `[{ id, title, text }]` in one FIFO job, with per-doc progress. */
  extractBatch(docs, { strategy = DEFAULT_STRATEGY, onProgress = null } = {}) {
    const list = (Array.isArray(docs) ? docs : []).map((d, i) => ({
      id: String(d?.id ?? `doc-${i + 1}`),
      title: String(d?.title ?? ""),
      text: String(d?.text ?? ""),
    }));
    return this._request({ type: "extractBatch", docs: list, strategy }, { onProgress });
  }
}

// ── 3. Stage 2 · DeBERTa-v3-xsmall NLI client (multi-model) ─────────────────

export class NliStageClient extends FifoWorkerClient {
  constructor({ workerFactory = null } = {}) {
    super({ url: NLI_WORKER_URL, name: "DeBERTa-v3 NLI", workerFactory });
    this.dtype = STAGE2_DTYPE;
    this.sizeMB = STAGE2_SIZE_MB;
    this.id2label = null;
  }

  _applyReady(msg) {
    this.device = msg.device || "wasm";
    this.id2label = msg.id2label ?? null;
  }

  _readyInfo() {
    return { device: this.device, dtype: this.dtype, sizeMB: this.sizeMB, id2label: this.id2label };
  }

  /** Zero-shot classify `text` against `labels` with a `{}` hypothesis template (FIFO). */
  classify(text, labels, { template = "This example is {}.", multiLabel = false } = {}) {
    const clean = (Array.isArray(labels) ? labels : []).map((l) => String(l ?? "").trim()).filter(Boolean);
    if (!clean.length) return Promise.reject(new Error("Provide at least one Stage 2 label."));
    if (!String(template).includes("{}")) return Promise.reject(new Error("Template must contain {}."));
    return this._request({ type: "classify", text: String(text ?? ""), labels: clean, template: String(template), multiLabel: Boolean(multiLabel) });
  }
}

// ── 4. DOM-only helpers ──────────────────────────────────────────────────────

export function el(tag, props = {}, children = []) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(props || {})) {
    if (v == null || v === false) continue;
    if (k === "className") node.className = String(v);
    else if (k === "textContent") node.textContent = String(v);
    else if (k === "dataset" && typeof v === "object") {
      for (const [dk, dv] of Object.entries(v)) if (dv != null) node.dataset[dk] = String(dv);
    } else if (k === "style" && typeof v === "object") {
      for (const [sk, sv] of Object.entries(v)) if (sv != null) node.style.setProperty(sk, String(sv));
    } else if (k.startsWith("on") && typeof v === "function") {
      node.addEventListener(k.slice(2).toLowerCase(), v);
    } else if (k in node && !k.includes("-") && k !== "list" && k !== "role") {
      node[k] = v;
    } else {
      node.setAttribute(k, v === true ? "" : String(v));
    }
  }
  for (const child of Array.isArray(children) ? children : [children]) {
    if (child == null || child === false) continue;
    node.append(typeof child === "string" || typeof child === "number" ? document.createTextNode(String(child)) : child);
  }
  return node;
}

/**
 * Render text with semantic <mark> entity highlights + visible type badges (meaning never relies on
 * colour alone). Pure DOM: TextNode + <mark> + <span>. `onSelect(span)` makes marks focusable buttons.
 */
export function renderHighlighted(container, text, spans, { showTags = true, emptyText = "No text yet." } = {}) {
  const src = String(text ?? "");
  const sorted = (Array.isArray(spans) ? spans : [])
    .filter((s) => s && Number.isFinite(s.start) && Number.isFinite(s.end) && s.end > s.start)
    .slice()
    .sort((a, b) => a.start - b.start);
  const frag = document.createDocumentFragment();
  let cursor = 0;
  for (const s of sorted) {
    if (s.start < cursor) continue;
    if (s.start > cursor) frag.append(document.createTextNode(src.slice(cursor, s.start)));
    const meta = ENTITY_META[s.type];
    const pct = Math.round((s.score ?? 0) * 100);
    const mark = el(
      "mark",
      {
        className: `dn-mark dn-${meta?.cls ?? "misc"}`,
        title: `${meta?.label ?? s.type} · ${pct}% confidence`,
        dataset: { type: s.type },
      },
      [src.slice(s.start, s.end)],
    );
    if (showTags) mark.append(el("span", { className: "dn-tag", textContent: `${s.type} ${pct}%` }));
    frag.append(mark);
    cursor = s.end;
  }
  if (cursor < src.length) frag.append(document.createTextNode(src.slice(cursor)));
  if (!src.length) frag.append(el("span", { className: "muted", textContent: emptyText }));
  container.replaceChildren(frag);
}

/** Render a redaction result with <ins> replacement badges (pure DOM). */
export function renderRedacted(container, result, { emptyText = "Redacted output will appear here." } = {}) {
  const text = String(result?.redactedText ?? "");
  const reps = Array.isArray(result?.replacements) ? result.replacements : [];
  const frag = document.createDocumentFragment();
  if (!text.length) {
    container.replaceChildren(el("span", { className: "muted", textContent: emptyText }));
    return;
  }
  let cursor = 0;
  for (const r of reps) {
    if (r.redactedStart < cursor) continue;
    if (r.redactedStart > cursor) frag.append(document.createTextNode(text.slice(cursor, r.redactedStart)));
    frag.append(
      el("ins", {
        className: `dn-ins dn-${ENTITY_META[r.type]?.cls ?? "misc"}`,
        title: `Redacted ${ENTITY_META[r.type]?.label ?? r.type}`,
        textContent: r.replacement,
      }),
    );
    cursor = r.redactedEnd;
  }
  if (cursor < text.length) frag.append(document.createTextNode(text.slice(cursor)));
  container.replaceChildren(frag);
}

/**
 * Fill a <tbody> with one row per WordPiece: index, piece, BIO label, score, char span, and (when
 * probs exist) the top-3 alternatives — the raw view under the merged spans.
 */
export function renderTokenTable(tbody, tokens, { id2label = ID2LABEL, maxRows = 400 } = {}) {
  const rows = [];
  const list = Array.isArray(tokens) ? tokens : [];
  for (const t of list.slice(0, maxRows)) {
    let alts = "—";
    if (Array.isArray(t.probs)) {
      alts = t.probs
        .map((p, i) => ({ p, l: id2label[i] }))
        .sort((a, b) => b.p - a.p)
        .slice(0, 3)
        .map((x) => `${x.l} ${(x.p * 100).toFixed(1)}%`)
        .join(" · ");
    }
    const cls = t.entityType === "O" ? "dn-bio-o" : `dn-bio dn-${ENTITY_META[t.entityType]?.cls ?? "misc"}`;
    rows.push(
      el("tr", {}, [
        el("td", { className: "dn-mono", textContent: String(t.index) }),
        el("td", { className: "dn-mono", textContent: t.word }),
        el("td", {}, [el("span", { className: cls, textContent: t.entity })]),
        el("td", { className: "dn-mono", textContent: `${(t.score * 100).toFixed(1)}%` }),
        el("td", { className: "dn-mono", textContent: t.start == null ? "unaligned" : `[${t.start}, ${t.end})` }),
        el("td", { className: "dn-mono dn-alts", textContent: alts }),
      ]),
    );
  }
  if (!rows.length) {
    rows.push(el("tr", {}, [el("td", { colSpan: 6, className: "muted", textContent: "No tokens yet." })]));
  } else if (list.length > maxRows) {
    rows.push(el("tr", {}, [el("td", { colSpan: 6, className: "muted", textContent: `… ${list.length - maxRows} more tokens not shown.` })]));
  }
  tbody.replaceChildren(...rows);
}

/** Resolve a design-token colour (e.g. "--accent") from the live stylesheet for canvas drawing. */
export function cssColor(name, fallbackVar = "--color") {
  const cs = getComputedStyle(document.documentElement);
  return cs.getPropertyValue(name).trim() || cs.getPropertyValue(fallbackVar).trim() || "currentColor";
}

const TYPE_TOKEN = { PER: "--accent", ORG: "--good", LOC: "--warn", MISC: "--bad" };

function rectsOverlap(a, b, pad = 2) {
  return a.x - pad < b.x + b.w && a.x + a.w + pad > b.x && a.y - pad < b.y + b.h && a.y + a.h + pad > b.y;
}

/**
 * Compute non-overlapping label boxes for the 2nd canvas pass: selected / focused / neighbor
 * nodes first, then highest-degree hubs; tries right / left / above / below and omits colliding
 * background labels on cramped canvases while #nodeList in the DOM stays complete.
 */
export function placeGraphLabels(
  nodes,
  positions,
  w,
  h,
  measureWidth,
  { selectedId = null, focusedId = null, neighborIds = new Set(), fontPx = w < 420 ? 11 : 12.5 } = {},
) {
  const maxChars = w < 420 ? 14 : 22;
  const bh = fontPx + 4;
  const items = [];
  const circles = [];
  for (const n of Array.isArray(nodes) ? nodes : []) {
    const pos = positions.get(n.id);
    if (!pos) continue;
    const cx = pos.x * w;
    const cy = pos.y * h;
    const r = Math.min(18, 7 + Math.sqrt(n.mentions || 1) * 3 + Math.min(4, (n.degree || 0) * 0.5));
    const priority = n.id === selectedId ? 4 : n.id === focusedId ? 3 : neighborIds.has(n.id) ? 2 : 1;
    items.push({ n, cx, cy, r, priority });
    circles.push({ id: n.id, x: cx - r - 2, y: cy - r - 2, w: (r + 2) * 2, h: (r + 2) * 2 });
  }
  items.sort(
    (a, b) =>
      b.priority - a.priority ||
      (b.n.degree || 0) - (a.n.degree || 0) ||
      (b.n.mentions || 0) - (a.n.mentions || 0) ||
      String(a.n.text).localeCompare(String(b.n.text)),
  );

  const placed = [];
  const placedRects = [];
  for (const it of items) {
    const raw = String(it.n.text ?? "");
    const label = raw.length > maxChars ? `${raw.slice(0, maxChars - 1)}…` : raw;
    const bw = Math.max(8, measureWidth(label) + 4);
    const candidates = [
      { x: it.cx + it.r + 4, y: it.cy - bh / 2 },
      { x: it.cx - it.r - 4 - bw, y: it.cy - bh / 2 },
      { x: it.cx - bw / 2, y: it.cy - it.r - 4 - bh },
      { x: it.cx - bw / 2, y: it.cy + it.r + 4 },
    ];
    let chosen = null;
    for (const c of candidates) {
      const rx = Math.max(2, Math.min(w - bw - 2, c.x));
      const ry = Math.max(2, Math.min(h - bh - 2, c.y));
      const rect = { x: rx, y: ry, w: bw, h: bh };
      if (placedRects.some((p) => rectsOverlap(rect, p, 2))) continue;
      if (circles.some((o) => o.id !== it.n.id && rectsOverlap(rect, o, 0))) continue;
      chosen = { ...rect, tx: rx + 2, ty: ry + bh / 2 };
      break;
    }
    if (!chosen) {
      for (const c of candidates) {
        const rx = Math.max(2, Math.min(w - bw - 2, c.x));
        const ry = Math.max(2, Math.min(h - bh - 2, c.y));
        const rect = { x: rx, y: ry, w: bw, h: bh };
        if (placedRects.some((p) => rectsOverlap(rect, p, 2))) continue;
        chosen = { ...rect, tx: rx + 2, ty: ry + bh / 2 };
        break;
      }
    }
    if (!chosen) continue;
    placedRects.push(chosen);
    placed.push({
      id: it.n.id,
      label,
      dim: Boolean(selectedId && it.n.id !== selectedId && !neighborIds.has(it.n.id)),
      ...chosen,
    });
  }
  return placed;
}

/**
 * Draw an entity co-occurrence graph on a 2D canvas (DPR-aware). `positions` are unit-box coords.
 * Pass 1 draws edges + node circles; Pass 2 draws prioritized non-overlapping labels.
 */
export function drawGraph(canvas, graph, positions, { selectedId = null, focusedId = null, hidden = new Set() } = {}) {
  const dpr = Math.min(3, globalThis.devicePixelRatio || 1);
  const rect = canvas.getBoundingClientRect();
  const w = Math.max(1, Math.round(rect.width));
  const h = Math.max(1, Math.round(rect.height));
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  const colors = {
    text: cssColor("--color"),
    muted: cssColor("--muted"),
    border: cssColor("--border-strong", "--muted"),
    bg: cssColor("--bg-raised", "--bg"),
    focus: cssColor("--accent"),
  };
  const nodes = (graph?.nodes ?? []).filter((n) => !hidden.has(n.type));
  const visible = new Set(nodes.map((n) => n.id));
  const neighbor = new Set();
  if (selectedId) {
    for (const e of graph.edges) {
      if (e.source === selectedId) neighbor.add(e.target);
      if (e.target === selectedId) neighbor.add(e.source);
    }
  }
  const px = (id) => {
    const p = positions.get(id);
    return p ? { x: p.x * w, y: p.y * h } : null;
  };
  for (const e of graph?.edges ?? []) {
    if (!visible.has(e.source) || !visible.has(e.target)) continue;
    const a = px(e.source);
    const b = px(e.target);
    if (!a || !b) continue;
    const active = selectedId && (e.source === selectedId || e.target === selectedId);
    ctx.globalAlpha = selectedId ? (active ? 0.95 : 0.12) : 0.45;
    ctx.strokeStyle = active ? colors.focus : colors.border;
    ctx.lineWidth = Math.min(6, 1 + e.weight * 1.2);
    ctx.beginPath();
    ctx.moveTo(a.x, a.y);
    ctx.lineTo(b.x, b.y);
    ctx.stroke();
  }
  ctx.globalAlpha = 1;
  for (const n of nodes) {
    const p = px(n.id);
    if (!p) continue;
    const r = Math.min(18, 7 + Math.sqrt(n.mentions) * 3 + Math.min(4, n.degree * 0.5));
    const dim = selectedId && n.id !== selectedId && !neighbor.has(n.id);
    ctx.globalAlpha = dim ? 0.3 : 1;
    ctx.fillStyle = cssColor(TYPE_TOKEN[n.type] || "--accent");
    ctx.beginPath();
    ctx.arc(p.x, p.y, r, 0, Math.PI * 2);
    ctx.fill();
    ctx.lineWidth = 2;
    ctx.strokeStyle = colors.bg;
    ctx.stroke();
    if (n.id === focusedId || n.id === selectedId) {
      ctx.lineWidth = 3;
      ctx.strokeStyle = colors.text;
      ctx.beginPath();
      ctx.arc(p.x, p.y, r + 4, 0, Math.PI * 2);
      ctx.stroke();
    }
  }
  const fontPx = w < 420 ? 11 : 12.5;
  ctx.font = `600 ${fontPx}px system-ui, sans-serif`;
  ctx.textBaseline = "middle";
  const labels = placeGraphLabels(nodes, positions, w, h, (s) => ctx.measureText(s).width, {
    selectedId,
    focusedId,
    neighborIds: neighbor,
    fontPx,
  });
  for (const lb of labels) {
    ctx.fillStyle = colors.bg;
    ctx.globalAlpha = lb.dim ? 0.25 : 0.88;
    ctx.fillRect(lb.x, lb.y, lb.w, lb.h);
    ctx.globalAlpha = lb.dim ? 0.35 : 1;
    ctx.fillStyle = colors.text;
    ctx.fillText(lb.label, lb.tx, lb.ty);
  }
  ctx.globalAlpha = 1;
}

/** Yield to the main thread (scheduler.yield with setTimeout fallback — break-up-long-tasks). */
export async function yieldToMain() {
  if (typeof globalThis.scheduler?.yield === "function") await globalThis.scheduler.yield();
  else await new Promise((r) => setTimeout(r, 0));
}

/** Read a local text file with a size guard (default 2 MB). */
export async function readTextFile(file, maxBytes = 2 * 1024 * 1024) {
  if (!file) throw new Error("No file selected.");
  if (file.size > maxBytes) {
    throw new Error(`File is too large (${(file.size / 1e6).toFixed(2)} MB). Keep uploads under ${(maxBytes / 1e6).toFixed(1)} MB.`);
  }
  return await file.text();
}

export async function copyToClipboard(text) {
  if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
    await navigator.clipboard.writeText(String(text ?? ""));
    return true;
  }
  throw new Error("Clipboard API is unavailable in this browser context.");
}

const pendingBlobUrls = new Set();

export function triggerBlobDownload(filename, content, mimeType = "text/plain;charset=utf-8") {
  const url = URL.createObjectURL(new Blob([content], { type: mimeType }));
  pendingBlobUrls.add(url);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.rel = "noopener";
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => {
    if (pendingBlobUrls.delete(url)) URL.revokeObjectURL(url);
  }, 60_000);
}

export function revokePendingDownloads() {
  for (const url of pendingBlobUrls) {
    try {
      URL.revokeObjectURL(url);
    } catch {
      // Ignore.
    }
  }
  pendingBlobUrls.clear();
}
