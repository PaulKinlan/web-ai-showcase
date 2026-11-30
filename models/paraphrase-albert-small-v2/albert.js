// Client-side FIFO Web Worker wrappers, pure SVG (createElementNS) visualizations,
// accessible matrix/table/token renderers, and file/download helpers for
// sentence-transformers/paraphrase-albert-small-v2.
//
// Invariants:
// - Strict outbound FIFO serialization (<= 1 in-flight op per worker) for both Stage 1 & Stage 2.
// - Worker-identity guards so late messages from a terminated worker never corrupt state.
// - Fatal error / messageerror / load-phase error teardown so Retry spawns a fresh worker.
// - Immediate-reject dispose() tagged with err.isDisposed = true so Release never flashes .status.err.
// - Safe DOM-only node construction, zero raw hex colors (strictly CSS custom properties), tracked Blob URL cleanup.

import {
  DTYPE,
  EMBEDDING_DIM,
  MAX_POSITION_EMBEDDINGS,
  POOLING,
  SENTENCE_TRANSFORMER_MAX_SEQ,
  SIZE_MB,
  STAGE2_DTYPE,
  STAGE2_SIZE_MB,
} from "./albert-core.mjs";

const SVG_NS = "http://www.w3.org/2000/svg";
const ALBERT_WORKER_URL = new URL("./worker.js", import.meta.url);
const MARCO_WORKER_URL = new URL("../ms-marco-reranker/worker.js", import.meta.url);

const pendingBlobUrls = new Set();

function makeDisposedError(reason) {
  const err = new Error(reason);
  err.isDisposed = true;
  return err;
}

export function isDisposedError(err) {
  return Boolean(err?.isDisposed || err?.cancelledByEpoch);
}

/** Cooperatively yield to the browser main thread (modern-web-guidance: break-up-long-tasks). */
export async function yieldToMain() {
  if (typeof globalThis.scheduler?.yield === "function") {
    await globalThis.scheduler.yield();
    return;
  }
  await new Promise((resolve) => setTimeout(resolve, 0));
}

export function clearChildren(node) {
  if (node) node.replaceChildren();
}

export function createEl(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null || v === false) continue;
    if (k === "className") node.className = String(v);
    else if (k === "textContent") node.textContent = String(v);
    else if (k === "dataset" && typeof v === "object") {
      for (const [dk, dv] of Object.entries(v)) {
        if (dv != null) node.dataset[dk] = String(dv);
      }
    } else if (k === "style" && typeof v === "object") {
      for (const [sk, sv] of Object.entries(v)) {
        if (sv != null) node.style[sk] = String(sv);
      }
    } else if (v === true) {
      node.setAttribute(k, "");
    } else {
      node.setAttribute(k, String(v));
    }
  }
  for (const child of children.flat()) {
    if (child == null || child === false) continue;
    node.append(typeof child === "string" ? document.createTextNode(child) : child);
  }
  return node;
}

export function createSvgEl(tag, attrs = {}, ...children) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null || v === false) continue;
    if (k === "textContent") node.textContent = String(v);
    else node.setAttribute(k, String(v));
  }
  for (const child of children.flat()) {
    if (child == null || child === false) continue;
    node.append(typeof child === "string" ? document.createTextNode(child) : child);
  }
  return node;
}

export function downloadTextFile(text, filename, mime = "text/plain;charset=utf-8") {
  const blob = new Blob([text], { type: mime });
  const url = URL.createObjectURL(blob);
  pendingBlobUrls.add(url);
  const link = createEl("a", { href: url, download: filename });
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => {
    URL.revokeObjectURL(url);
    pendingBlobUrls.delete(url);
  }, 15_000);
}

export function revokePendingDownloads() {
  for (const url of pendingBlobUrls) {
    try {
      URL.revokeObjectURL(url);
    } catch {
      // Ignore cleanup errors on pagehide.
    }
  }
  pendingBlobUrls.clear();
}

export function wireDropZone(zoneEl, onFiles) {
  if (!zoneEl) return;
  let depth = 0;
  const setActive = (on) => zoneEl.classList.toggle("is-drag", on);
  zoneEl.addEventListener("dragenter", (e) => {
    e.preventDefault();
    depth += 1;
    setActive(true);
  });
  zoneEl.addEventListener("dragover", (e) => {
    e.preventDefault();
  });
  zoneEl.addEventListener("dragleave", () => {
    depth = Math.max(0, depth - 1);
    if (depth === 0) setActive(false);
  });
  zoneEl.addEventListener("drop", (e) => {
    e.preventDefault();
    depth = 0;
    setActive(false);
    const files = Array.from(e.dataTransfer?.files || []);
    if (files.length) onFiles(files);
  });
}

// ── 1. Base FIFO Web Worker Client ──────────────────────────────────────────────────────────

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
          // Ignore postMessage failure during teardown.
        }
      }
      try {
        w.terminate();
      } catch {
        // Ignore terminate failure.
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

  _enqueue(payload) {
    return new Promise((resolve, reject) => {
      this._queue.push({ id: payload.id, payload, resolve, reject });
      this._pumpQueue();
    });
  }

  dispose(reason = `${this._name} released from memory`, { sendDispose = true } = {}) {
    this._teardownWorker(makeDisposedError(reason), { sendDispose });
  }
}

// ── 2. Stage 1 Client: paraphrase-albert-small-v2 ───────────────────────────────────────────

export class AlbertParaphraseEngine extends FifoWorkerClient {
  constructor({ workerFactory = null } = {}) {
    super({
      workerFactory,
      url: ALBERT_WORKER_URL,
      name: "paraphrase-albert-small-v2",
    });
    this.device = "wasm";
    this.dtype = DTYPE;
    this.sizeMB = SIZE_MB;
    this.pooling = POOLING;
    this.dim = EMBEDDING_DIM;
    this.maxSeqLength = SENTENCE_TRANSFORMER_MAX_SEQ;
    this.maxPositionEmbeddings = MAX_POSITION_EMBEDDINGS;
  }

  _info() {
    return {
      device: this.device,
      dtype: this.dtype,
      sizeMB: this.sizeMB,
      pooling: this.pooling,
      dim: this.dim,
      maxSeqLength: this.maxSeqLength,
      maxPositionEmbeddings: this.maxPositionEmbeddings,
    };
  }

  _onMessage(msg) {
    if (!msg || typeof msg !== "object") return;
    if (msg.type === "progress") {
      this.onProgress?.(msg.p);
    } else if (msg.type === "ready") {
      this.device = msg.device || "wasm";
      this.dtype = msg.dtype || DTYPE;
      this.sizeMB = msg.sizeMB ?? SIZE_MB;
      this.pooling = msg.pooling || POOLING;
      this.dim = msg.dim ?? EMBEDDING_DIM;
      this.maxSeqLength = msg.maxSeqLength ?? SENTENCE_TRANSFORMER_MAX_SEQ;
      this.maxPositionEmbeddings = msg.maxPositionEmbeddings ?? MAX_POSITION_EMBEDDINGS;
      this._resolveReady(this._info());
    } else if (msg.type === "result") {
      if (msg.id == null) return;
      const job = this._pending.get(msg.id);
      if (!job) return;
      this._pending.delete(msg.id);
      if (this._inFlight === msg.id) this._inFlight = null;
      job.resolve({
        texts: msg.texts || [],
        embeddings: msg.embeddings || [],
        postNorms: msg.postNorms || [],
        tokenCounts: msg.tokenCounts || [],
        truncatedAtLimit: msg.truncatedAtLimit || [],
        truncatedAt512: msg.truncatedAt512 || [],
        clsIds: msg.clsIds || [],
        sepIds: msg.sepIds || [],
        unkCounts: msg.unkCounts || [],
        samplePieces: msg.samplePieces || [],
        nanCount: msg.nanCount ?? 0,
        dim: msg.dim ?? this.dim,
        ms: msg.ms ?? 0,
        device: msg.device || this.device,
        dtype: msg.dtype || this.dtype,
        pooling: msg.pooling || this.pooling,
        normalize: msg.normalize !== false,
        seqLimit: msg.seqLimit ?? this.maxSeqLength,
        sizeMB: msg.sizeMB ?? this.sizeMB,
      });
      this._pumpQueue();
    } else if (msg.type === "error") {
      this._handleError(msg);
    }
  }

  load(onProgress) {
    if (typeof onProgress === "function") this.onProgress = onProgress;
    if (this.ready && this.worker) return Promise.resolve(this._info());
    const worker = this._ensureWorker();
    const promise = new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
    });
    if (!this._loading) {
      this._loading = true;
      worker.postMessage({ type: "load" });
    }
    return promise;
  }

  embed(
    texts,
    { pooling = POOLING, normalize = true, seqLimit = SENTENCE_TRANSFORMER_MAX_SEQ } = {},
  ) {
    if (!this.ready || !this.worker) {
      return Promise.reject(new Error("paraphrase-albert-small-v2 is not loaded yet."));
    }
    const id = ++this._id;
    return this._enqueue({
      type: "embed",
      id,
      texts: Array.isArray(texts) ? texts : [String(texts ?? "")],
      pooling: pooling === "cls" ? "cls" : "mean",
      normalize: normalize !== false,
      seqLimit: seqLimit === MAX_POSITION_EMBEDDINGS
        ? MAX_POSITION_EMBEDDINGS
        : SENTENCE_TRANSFORMER_MAX_SEQ,
    });
  }
}

// ── 3. Stage 2 Client: ALREADY-BUILT ms-marco-reranker (models/ms-marco-reranker/worker.js) ─

export class MarcoRerankStageClient extends FifoWorkerClient {
  constructor({ workerFactory = null } = {}) {
    super({
      workerFactory,
      url: MARCO_WORKER_URL,
      name: "ms-marco-MiniLM-L-6-v2",
    });
    this.device = "wasm";
    this.dtype = STAGE2_DTYPE;
    this.sizeMB = STAGE2_SIZE_MB;
  }

  _onMessage(msg) {
    if (!msg || typeof msg !== "object") return;
    if (msg.type === "progress") {
      this.onProgress?.(msg.p);
    } else if (msg.type === "ready") {
      this.device = msg.device || "wasm";
      this._resolveReady({
        device: this.device,
        dtype: this.dtype,
        sizeMB: this.sizeMB,
      });
    } else if (msg.type === "result") {
      if (msg.id == null) return;
      const job = this._pending.get(msg.id);
      if (!job) return;
      this._pending.delete(msg.id);
      if (this._inFlight === msg.id) this._inFlight = null;
      job.resolve({
        query: msg.query || "",
        results: Array.isArray(msg.results) ? msg.results : [],
        ms: msg.ms ?? 0,
        device: msg.device || this.device,
      });
      this._pumpQueue();
    } else if (msg.type === "error") {
      this._handleError(msg);
    }
  }

  load(onProgress) {
    if (typeof onProgress === "function") this.onProgress = onProgress;
    if (this.ready && this.worker) {
      return Promise.resolve({ device: this.device, dtype: this.dtype, sizeMB: this.sizeMB });
    }
    const worker = this._ensureWorker();
    const promise = new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
    });
    if (!this._loading) {
      this._loading = true;
      worker.postMessage({ type: "load" });
    }
    return promise;
  }

  rerank(query, passages) {
    if (!this.ready || !this.worker) {
      return Promise.reject(new Error("MS MARCO cross-encoder reranker is not loaded yet."));
    }
    const id = ++this._id;
    return this._enqueue({
      type: "run",
      id,
      query: String(query ?? ""),
      passages: Array.isArray(passages) ? passages.map((p) => String(p ?? "")) : [],
    });
  }

  dispose(reason = "MS MARCO cross-encoder released from memory") {
    // Shared ms-marco-reranker/worker.js tears down via Worker.terminate().
    this._teardownWorker(makeDisposedError(reason), { sendDispose: false });
  }
}

// ── 4. Collision-Aware Label Placement & Pure SVG (createElementNS) Charts ──────────────────

export function computeLabelBoxes(anchors, width, height, pad = 8) {
  const placed = [];
  const offsets = [
    [10, -10],
    [10, 14],
    [-10, -10],
    [-10, 14],
    [0, -18],
    [0, 22],
    [14, -22],
    [-14, 22],
  ];
  const overlaps = (a, b) =>
    !(a.x + a.w + 3 < b.x || b.x + b.w + 3 < a.x || a.y + a.h + 2 < b.y || b.y + b.h + 2 < a.y);

  for (const pt of anchors) {
    const w = pt.w || 42;
    const h = pt.h || 15;
    let best = null;
    for (const [dx, dy] of offsets) {
      const x = Math.max(pad, Math.min(width - w - pad, pt.px + dx - (dx < 0 ? w : 0)));
      const y = Math.max(pad + h, Math.min(height - pad, pt.py + dy));
      const box = { x, y: y - h, w, h, tx: x, ty: y };
      if (!placed.some((other) => overlaps(box, other))) {
        best = box;
        break;
      }
    }
    if (!best) {
      const x = Math.max(pad, Math.min(width - w - pad, pt.px + 10));
      const y = Math.max(pad + h, Math.min(height - pad, pt.py - 8));
      best = { x, y: y - h, w, h, tx: x, ty: y };
    }
    placed.push(best);
  }
  return placed;
}

const CLUSTER_TONES = [
  "var(--accent)",
  "var(--good)",
  "var(--warn)",
  "var(--bad)",
  "var(--muted)",
];

function createMarkerShape(kind, cx, cy, r, fill, isSelected) {
  const stroke = isSelected ? "var(--color)" : "var(--bg-raised)";
  const strokeW = isSelected ? 2.5 : 1.6;
  if (kind === "diamond") {
    const pts = `${cx},${cy - r - 2} ${cx + r + 2},${cy} ${cx},${cy + r + 2} ${cx - r - 2},${cy}`;
    return createSvgEl("polygon", {
      points: pts,
      fill,
      stroke,
      "stroke-width": strokeW,
    });
  }
  if (kind === "square") {
    return createSvgEl("rect", {
      x: cx - r,
      y: cy - r,
      width: r * 2,
      height: r * 2,
      rx: 2,
      fill,
      stroke,
      "stroke-width": strokeW,
    });
  }
  if (kind === "triangle") {
    const pts = `${cx},${cy - r - 1.5} ${cx + r + 1.5},${cy + r + 1} ${cx - r - 1.5},${cy + r + 1}`;
    return createSvgEl("polygon", {
      points: pts,
      fill,
      stroke,
      "stroke-width": strokeW,
    });
  }
  return createSvgEl("circle", {
    cx,
    cy,
    r: isSelected ? r + 1.5 : r,
    fill,
    stroke,
    "stroke-width": strokeW,
  });
}

/** Render an interactive 2D PCA scatter plot strictly via document.createElementNS (SVG). */
export function renderPcaScatterSvg(
  container,
  points,
  {
    ev1 = 0,
    ev2 = 0,
    selectedIdx = -1,
    ariaLabel = "2D PCA projection of 768-dimensional ALBERT embeddings",
    onSelect = null,
  } = {},
) {
  clearChildren(container);
  const W = 460;
  const H = 300;
  const padL = 42;
  const padR = 20;
  const padT = 22;
  const padB = 34;

  const svg = createSvgEl("svg", {
    viewBox: `0 0 ${W} ${H}`,
    role: "img",
    "aria-label": ariaLabel,
  });
  svg.append(createSvgEl("title", { textContent: ariaLabel }));

  if (!points || points.length === 0) {
    svg.append(
      createSvgEl("text", {
        x: W / 2,
        y: H / 2,
        "text-anchor": "middle",
        class: "ap-svg-label",
        textContent: "Run inference to project 768-d embeddings into 2D PCA space.",
      }),
    );
    container.append(svg);
    return svg;
  }

  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;
  for (const p of points) {
    if (p.x < minX) minX = p.x;
    if (p.x > maxX) maxX = p.x;
    if (p.y < minY) minY = p.y;
    if (p.y > maxY) maxY = p.y;
  }
  const spanX = Math.max(maxX - minX, 0.08);
  const spanY = Math.max(maxY - minY, 0.08);
  const mapX = (x) => padL + ((x - minX) / spanX) * (W - padL - padR);
  const mapY = (y) => H - padB - ((y - minY) / spanY) * (H - padT - padB);

  // Grid lines
  for (let i = 0; i <= 4; i++) {
    const gx = padL + (i / 4) * (W - padL - padR);
    const gy = padT + (i / 4) * (H - padT - padB);
    svg.append(
      createSvgEl("line", { x1: gx, y1: padT, x2: gx, y2: H - padB, class: "ap-svg-grid" }),
    );
    svg.append(
      createSvgEl("line", { x1: padL, y1: gy, x2: W - padR, y2: gy, class: "ap-svg-grid" }),
    );
  }

  // Zero crosshairs if inside bounds
  if (minX < 0 && maxX > 0) {
    const zx = mapX(0);
    svg.append(
      createSvgEl("line", {
        x1: zx,
        y1: padT,
        x2: zx,
        y2: H - padB,
        class: "ap-svg-axis",
        "stroke-dasharray": "4 3",
      }),
    );
  }
  if (minY < 0 && maxY > 0) {
    const zy = mapY(0);
    svg.append(
      createSvgEl("line", {
        x1: padL,
        y1: zy,
        x2: W - padR,
        y2: zy,
        class: "ap-svg-axis",
        "stroke-dasharray": "4 3",
      }),
    );
  }

  // Axis captions
  svg.append(
    createSvgEl("text", {
      x: (padL + W - padR) / 2,
      y: H - 9,
      "text-anchor": "middle",
      class: "ap-svg-label",
      textContent: `PC1 (${(ev1 * 100).toFixed(1)}% variance)`,
    }),
  );
  svg.append(
    createSvgEl("text", {
      x: 13,
      y: (padT + H - padB) / 2,
      "text-anchor": "middle",
      transform: `rotate(-90 13 ${(padT + H - padB) / 2})`,
      class: "ap-svg-label",
      textContent: `PC2 (${(ev2 * 100).toFixed(1)}%)`,
    }),
  );

  // Optional connecting lines from query (index 0 when isQuery) to candidates
  const queryPt = points.find((p) => p.isQuery);
  if (queryPt) {
    const qx = mapX(queryPt.x);
    const qy = mapY(queryPt.y);
    for (const pt of points) {
      if (pt.isQuery) continue;
      const isSel = pt.idx === selectedIdx;
      svg.append(
        createSvgEl("line", {
          x1: qx,
          y1: qy,
          x2: mapX(pt.x),
          y2: mapY(pt.y),
          stroke: isSel ? "var(--accent)" : "var(--border-strong)",
          "stroke-width": isSel ? 1.8 : 0.9,
          "stroke-opacity": isSel ? 0.9 : 0.35,
          "stroke-dasharray": isSel ? "" : "3 3",
        }),
      );
    }
  }

  const anchors = points.map((p) => ({
    px: mapX(p.x),
    py: mapY(p.y),
    w: Math.max(28, String(p.shortLabel || p.id || "").length * 6.8 + 8),
    h: 14,
  }));
  const boxes = computeLabelBoxes(anchors, W, H - 14, 12);
  const shapes = ["circle", "square", "triangle", "diamond"];

  points.forEach((pt, i) => {
    const cx = anchors[i].px;
    const cy = anchors[i].py;
    const isSelected = pt.idx === selectedIdx;
    const fill = pt.isQuery
      ? "var(--accent)"
      : pt.tone
      ? `var(--${pt.tone})`
      : CLUSTER_TONES[(pt.colorGroup ?? 0) % CLUSTER_TONES.length];
    const shapeKind = pt.isQuery ? "diamond" : shapes[(pt.colorGroup ?? 0) % shapes.length];

    const gAttrs = {
      class: "ap-svg-point",
    };
    if (typeof onSelect === "function") {
      gAttrs.tabindex = "0";
      gAttrs.role = "button";
      gAttrs["aria-label"] = `${pt.shortLabel || pt.id}: ${pt.text || ""}${
        pt.score != null ? ` (cosine ${pt.score.toFixed(4)})` : ""
      }`;
    }
    const g = createSvgEl("g", gAttrs);
    g.append(
      createSvgEl("title", {
        textContent: `${pt.shortLabel || pt.id}${
          pt.score != null ? ` · cos ${pt.score.toFixed(4)}` : ""
        } — ${pt.text || ""}`,
      }),
    );
    g.append(createMarkerShape(shapeKind, cx, cy, pt.isQuery ? 7 : 6, fill, isSelected));
    g.append(
      createSvgEl("text", {
        x: boxes[i].tx,
        y: boxes[i].ty,
        class: "ap-svg-point-label",
        textContent: pt.shortLabel || pt.id,
      }),
    );

    if (typeof onSelect === "function") {
      g.addEventListener("click", () => onSelect(pt.idx));
      g.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          onSelect(pt.idx);
        }
      });
    }
    svg.append(g);
  });

  container.append(svg);
  return svg;
}

/** Render 768-d embedding distribution (16-bin histogram + first-96-dim sparkline) via SVG. */
export function renderVectorDistributionSvg(container, summary) {
  clearChildren(container);
  const W = 460;
  const H = 175;
  const svg = createSvgEl("svg", {
    viewBox: `0 0 ${W} ${H}`,
    role: "img",
    "aria-label": `768-dimensional ALBERT vector histogram (L2 norm ${
      summary.norm.toFixed(4)
    }, min ${summary.min.toFixed(3)}, max ${summary.max.toFixed(3)})`,
  });

  // Top half: 96-dim sparkline
  const spTop = 14;
  const spH = 48;
  const spMid = spTop + spH / 2;
  svg.append(
    createSvgEl("line", {
      x1: 24,
      y1: spMid,
      x2: W - 14,
      y2: spMid,
      class: "ap-svg-grid",
    }),
  );
  const preview = summary.preview || [];
  const scale = Math.max(summary.rangeAbs || 0.1, 1e-4);
  if (preview.length > 1) {
    const pts = preview.map((v, idx) => {
      const x = 24 + (idx / (preview.length - 1)) * (W - 38);
      const y = spMid - (v / scale) * (spH * 0.45);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    }).join(" ");
    svg.append(
      createSvgEl("polyline", {
        points: pts,
        fill: "none",
        stroke: "var(--accent)",
        "stroke-width": 1.6,
      }),
    );
  }
  svg.append(
    createSvgEl("text", {
      x: 24,
      y: 11,
      class: "ap-svg-label",
      textContent: "First 96 of 768 dimensions (mean-pooled)",
    }),
  );

  // Bottom half: 16-bin histogram
  const hist = summary.histogram || [];
  const maxBin = Math.max(1, ...hist);
  const hTop = 82;
  const hH = 66;
  const barAreaW = W - 38;
  const barStep = barAreaW / Math.max(1, hist.length);
  svg.append(
    createSvgEl("text", {
      x: 24,
      y: 76,
      class: "ap-svg-label",
      textContent: `16-bin value distribution [${(-scale).toFixed(2)} .. +${scale.toFixed(2)}]`,
    }),
  );
  hist.forEach((count, i) => {
    const bh = Math.max(2, (count / maxBin) * hH);
    const x = 24 + i * barStep + 1.5;
    const y = hTop + hH - bh;
    const fill = i < hist.length / 2 ? "var(--warn)" : "var(--accent)";
    svg.append(
      createSvgEl("rect", {
        x: x.toFixed(1),
        y: y.toFixed(1),
        width: Math.max(4, barStep - 3).toFixed(1),
        height: bh.toFixed(1),
        rx: 2,
        fill,
        "fill-opacity": 0.85,
      }),
    );
  });
  svg.append(
    createSvgEl("text", {
      x: 24,
      y: H - 6,
      class: "ap-svg-label",
      textContent: `min ${summary.min.toFixed(3)}`,
    }),
  );
  svg.append(
    createSvgEl("text", {
      x: W / 2,
      y: H - 6,
      "text-anchor": "middle",
      class: "ap-svg-label",
      textContent: `mean ${summary.mean.toFixed(4)} · std ${summary.std.toFixed(4)}`,
    }),
  );
  svg.append(
    createSvgEl("text", {
      x: W - 14,
      y: H - 6,
      "text-anchor": "end",
      class: "ap-svg-label",
      textContent: `max ${summary.max.toFixed(3)}`,
    }),
  );

  container.append(svg);
  return svg;
}

/** Render Basics grouped Mean vs CLS cosine comparison chart via SVG (createElementNS). */
export function renderPoolingComparisonSvg(container, rows) {
  clearChildren(container);
  const W = 480;
  const rowH = 44;
  const H = Math.max(120, 40 + rows.length * rowH);
  const labelW = 112;
  const chartW = W - labelW - 58;

  const svg = createSvgEl("svg", {
    viewBox: `0 0 ${W} ${H}`,
    role: "img",
    "aria-label": "Mean-pooled vs CLS-pooled cosine similarity bars across candidate sentences",
  });

  // Legend
  svg.append(
    createSvgEl("rect", { x: labelW, y: 10, width: 12, height: 9, rx: 2, fill: "var(--accent)" }),
  );
  svg.append(
    createSvgEl("text", {
      x: labelW + 17,
      y: 18,
      class: "ap-svg-label",
      textContent: "Mean (official 1_Pooling)",
    }),
  );
  svg.append(
    createSvgEl("rect", {
      x: labelW + 185,
      y: 10,
      width: 12,
      height: 9,
      rx: 2,
      fill: "var(--warn)",
    }),
  );
  svg.append(
    createSvgEl("text", {
      x: labelW + 202,
      y: 18,
      class: "ap-svg-label",
      textContent: "CLS token only",
    }),
  );

  const mapBar = (score) => Math.max(2, Math.max(0, Math.min(1, score)) * chartW);

  rows.forEach((row, idx) => {
    const y = 34 + idx * rowH;
    svg.append(
      createSvgEl("text", {
        x: 6,
        y: y + 14,
        class: "ap-svg-point-label",
        textContent: `${row.id} ${row.sameTopic ? "(Match)" : "(Diff)"}`,
      }),
    );
    svg.append(
      createSvgEl("rect", {
        x: labelW,
        y: y + 2,
        width: mapBar(row.meanCos).toFixed(1),
        height: 12,
        rx: 2,
        fill: "var(--accent)",
      }),
    );
    svg.append(
      createSvgEl("text", {
        x: labelW + mapBar(row.meanCos) + 5,
        y: y + 12,
        class: "ap-svg-label",
        textContent: row.meanCos.toFixed(3),
      }),
    );
    svg.append(
      createSvgEl("rect", {
        x: labelW,
        y: y + 17,
        width: mapBar(row.clsCos).toFixed(1),
        height: 12,
        rx: 2,
        fill: "var(--warn)",
      }),
    );
    svg.append(
      createSvgEl("text", {
        x: labelW + mapBar(row.clsCos) + 5,
        y: y + 27,
        class: "ap-svg-label",
        textContent: row.clsCos.toFixed(3),
      }),
    );
  });

  container.append(svg);
  return svg;
}

/** Render Wild robustness dumbbell chart (variant vs distractor cosine) via SVG. */
export function renderRobustnessDumbbellSvg(container, results) {
  clearChildren(container);
  const W = 500;
  const rowH = 42;
  const H = Math.max(120, 44 + results.length * rowH);
  const labelW = 148;
  const padR = 46;
  const spanW = W - labelW - padR;
  const mapX = (s) => labelW + Math.max(0, Math.min(1, s)) * spanW;

  const svg = createSvgEl("svg", {
    viewBox: `0 0 ${W} ${H}`,
    role: "img",
    "aria-label":
      "Paraphrase robustness cosine scores comparing perturbed variant against off-topic distractor",
  });

  // Axis ticks 0.0, 0.25, 0.5, 0.75, 1.0
  for (const tick of [0, 0.25, 0.5, 0.75, 1]) {
    const x = mapX(tick);
    svg.append(createSvgEl("line", { x1: x, y1: 24, x2: x, y2: H - 14, class: "ap-svg-grid" }));
    svg.append(
      createSvgEl("text", {
        x,
        y: 16,
        "text-anchor": "middle",
        class: "ap-svg-label",
        textContent: tick.toFixed(2),
      }),
    );
  }

  results.forEach((r, idx) => {
    const cy = 42 + idx * rowH;
    const vx = mapX(r.variantCos);
    const dx = mapX(r.distractorCos);
    svg.append(
      createSvgEl("text", {
        x: 6,
        y: cy + 4,
        class: "ap-svg-point-label",
        textContent: r.category,
      }),
    );
    svg.append(
      createSvgEl("line", {
        x1: Math.min(vx, dx),
        y1: cy,
        x2: Math.max(vx, dx),
        y2: cy,
        stroke: `var(--${r.tone === "muted" ? "border-strong" : r.tone})`,
        "stroke-width": 2.4,
      }),
    );
    svg.append(
      createSvgEl("circle", {
        cx: dx,
        cy,
        r: 5,
        fill: "var(--muted)",
        stroke: "var(--bg-raised)",
        "stroke-width": 1.5,
      }),
    );
    svg.append(
      createSvgEl("circle", {
        cx: vx,
        cy,
        r: 6.5,
        fill: `var(--${r.tone === "muted" ? "accent" : r.tone})`,
        stroke: "var(--bg-raised)",
        "stroke-width": 1.6,
      }),
    );
    svg.append(
      createSvgEl("text", {
        x: Math.min(W - 4, vx + 9),
        y: cy - 7,
        class: "ap-svg-label",
        textContent: r.variantCos.toFixed(3),
      }),
    );
  });

  container.append(svg);
  return svg;
}

/** Render Multi-Model Stage 1 (ALBERT 768-d) -> Stage 2 (MS MARCO Cross-Encoder) bump chart via SVG. */
export function renderRankShiftBumpSvg(container, rows) {
  clearChildren(container);
  const W = 500;
  const rowH = 38;
  const H = Math.max(150, 48 + rows.length * rowH);
  const leftX = 148;
  const rightX = 352;
  const topY = 38;

  const svg = createSvgEl("svg", {
    viewBox: `0 0 ${W} ${H}`,
    role: "img",
    "aria-label":
      "Two-stage rank shift slopegraph from Stage 1 ALBERT bi-encoder to Stage 2 MS MARCO cross-encoder",
  });

  svg.append(
    createSvgEl("text", {
      x: leftX,
      y: 18,
      "text-anchor": "middle",
      class: "ap-svg-point-label",
      textContent: "Stage 1 · ALBERT 768-d",
    }),
  );
  svg.append(
    createSvgEl("text", {
      x: rightX,
      y: 18,
      "text-anchor": "middle",
      class: "ap-svg-point-label",
      textContent: "Stage 2 · MS MARCO",
    }),
  );

  for (const row of rows) {
    const y1 = topY + (row.s1Rank - 1) * rowH;
    const y2 = topY + (row.s2Rank - 1) * rowH;
    const color = row.relevant ? "var(--good)" : row.rankShift < 0 ? "var(--bad)" : "var(--muted)";

    svg.append(
      createSvgEl("path", {
        d: `M ${leftX} ${y1} C ${leftX + 70} ${y1}, ${rightX - 70} ${y2}, ${rightX} ${y2}`,
        fill: "none",
        stroke: color,
        "stroke-width": row.relevant ? 2.6 : 1.5,
        "stroke-opacity": row.relevant ? 0.95 : 0.65,
      }),
    );

    svg.append(
      createSvgEl("circle", {
        cx: leftX,
        cy: y1,
        r: row.relevant ? 6 : 4.5,
        fill: color,
        stroke: "var(--bg-raised)",
        "stroke-width": 1.5,
      }),
    );
    svg.append(
      createSvgEl("circle", {
        cx: rightX,
        cy: y2,
        r: row.relevant ? 6 : 4.5,
        fill: color,
        stroke: "var(--bg-raised)",
        "stroke-width": 1.5,
      }),
    );

    svg.append(
      createSvgEl("text", {
        x: leftX - 10,
        y: y1 + 4,
        "text-anchor": "end",
        class: "ap-svg-label",
        textContent: `#${row.s1Rank} ${row.id} (${row.s1Score.toFixed(2)})`,
      }),
    );
    svg.append(
      createSvgEl("text", {
        x: rightX + 10,
        y: y2 + 4,
        "text-anchor": "start",
        class: "ap-svg-label",
        textContent: `#${row.s2Rank} ${row.id} (${row.s2Logit >= 0 ? "+" : ""}${
          row.s2Logit.toFixed(2)
        })`,
      }),
    );
  }

  container.append(svg);
  return svg;
}

// ── 5. Accessible Similarity Matrix & SentencePiece Ribbon Renderers ────────────────────────

export function renderSimilarityMatrixTable(
  container,
  items,
  matrix,
  { selectedIdx = -1, onSelectRow = null } = {},
) {
  clearChildren(container);
  const table = createEl("table", { className: "ap-table" });
  table.append(
    createEl("caption", {
      textContent:
        "Pairwise cosine similarity matrix across all 768-d mean-pooled ALBERT embeddings",
    }),
  );

  const thead = createEl("thead");
  const headRow = createEl("tr");
  headRow.append(createEl("th", { scope: "col", textContent: "Sentence" }));
  for (const item of items) {
    headRow.append(
      createEl("th", { scope: "col", className: "ap-matrix-cell", textContent: item.id }),
    );
  }
  thead.append(headRow);
  table.append(thead);

  const tbody = createEl("tbody");
  for (let i = 0; i < items.length; i++) {
    const tr = createEl("tr");
    tr.append(
      createEl("th", {
        scope: "row",
        textContent: `${items[i].id} · ${items[i].text.slice(0, 42)}${
          items[i].text.length > 42 ? "…" : ""
        }`,
      }),
    );
    for (let j = 0; j < items.length; j++) {
      const val = matrix?.[i]?.[j] ?? 0;
      const pct = Math.round(Math.min(1, Math.abs(val)) * 42);
      const bg = val >= 0
        ? `color-mix(in srgb, var(--accent) ${pct}%, var(--bg-raised))`
        : `color-mix(in srgb, var(--bad) ${pct}%, var(--bg-raised))`;
      const td = createEl("td", {
        className: "ap-matrix-cell",
        style: { backgroundColor: bg },
      });
      if (typeof onSelectRow === "function") {
        const btn = createEl("button", {
          type: "button",
          className: "ap-matrix-btn",
          "aria-pressed": String(i === selectedIdx || j === selectedIdx),
          "aria-label": `Similarity between ${items[i].id} and ${items[j].id}: ${val.toFixed(4)}`,
          textContent: val.toFixed(2),
        });
        btn.addEventListener("click", () => onSelectRow(i === 0 ? j : i));
        td.append(btn);
      } else {
        td.textContent = val.toFixed(2);
      }
      tr.append(td);
    }
    tbody.append(tr);
  }
  table.append(tbody);
  container.append(table);
}

export function renderSentencePieceRibbon(container, analysis) {
  clearChildren(container);
  if (!analysis || !analysis.pieces.length) {
    container.append(
      createEl("p", {
        className: "muted",
        textContent: "Run inference to inspect real SentencePiece Unigram subword tokens.",
      }),
    );
    return;
  }
  const ribbon = createEl("div", {
    className: "ap-token-ribbon",
    role: "list",
    "aria-label": "SentencePiece Unigram token sequence",
  });
  for (const p of analysis.pieces) {
    const cls = [
      "ap-tok",
      p.kind === "special" ? "is-special" : p.kind === "subword" ? "is-subword" : "",
      p.truncated ? "is-truncated" : "",
    ].filter(Boolean).join(" ");
    ribbon.append(
      createEl(
        "span",
        { className: cls, role: "listitem" },
        createEl("span", { textContent: p.display }),
        createEl("small", { textContent: `#${p.id}` }),
      ),
    );
  }
  container.append(ribbon);
}
