// Front-end helpers for the EmbeddingGemma-300m pages. Keeps each page thin: it owns the worker
// handshake, the light client-side maths (cosine, PCA-2D, k-means, Matryoshka truncation), the matrix /
// projection / search / cluster renderers, and a small reranker client so the multi-model rung can
// chain retrieve → rerank. All model inference lives in the worker (off the main thread); the maths
// here runs on a handful of already-computed 768-d vectors, cheap enough for the main thread.
//
// EmbeddingGemma specifics vs the other embedder pages:
//   • embed(texts, mode) — mode is "query" | "document" | "none"; the worker applies EmbeddingGemma's
//     documented task prefix for that mode. Retrieval means query-embed the question, document-embed
//     the corpus.
//   • matryoshka(vec, dims) — truncate a 768-d unit vector to 512/256/128 and re-normalize. This is the
//     model's headline on-device trick: a usable smaller vector for cheaper storage/compute.

const BASE = "/web-ai-showcase/models";

/** Generic client for any of our feature-extraction workers (shared message protocol). */
export class EmbedClient {
  constructor(workerUrl) {
    this.worker = new Worker(workerUrl, { type: "module" });
    this.ready = false;
    this._loadWaiters = [];
    this._pending = new Map();
    this._id = 0;
    this.onProgress = null;
    this.device = "wasm";
    this.worker.addEventListener("message", (e) => this._onMessage(e.data));
    this.worker.addEventListener("error", (e) => {
      const err = new Error(e.message || "Worker failed to start");
      for (const w of this._loadWaiters) w.reject(err);
      this._loadWaiters = [];
      for (const [, p] of this._pending) p.reject(err);
      this._pending.clear();
    });
  }
  _onMessage(msg) {
    if (msg.type === "progress") {
      this.onProgress?.(msg.p);
    } else if (msg.type === "ready") {
      this.ready = true;
      this.device = msg.device;
      for (const w of this._loadWaiters) w.resolve(msg.device);
      this._loadWaiters = [];
    } else if (msg.type === "result") {
      const p = this._pending.get(msg.id);
      if (p) {
        this._pending.delete(msg.id);
        p.resolve(msg);
      }
    } else if (msg.type === "error") {
      if (msg.id != null && this._pending.has(msg.id)) {
        this._pending.get(msg.id).reject(new Error(msg.message));
        this._pending.delete(msg.id);
      } else {
        const err = new Error(msg.message);
        for (const w of this._loadWaiters) w.reject(err);
        this._loadWaiters = [];
      }
    }
  }
  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready) return Promise.resolve(this.device);
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      this.worker.postMessage({ type: "load" });
    });
  }
  /**
   * Embed texts → { texts, embeddings:number[][] (768-d unit vectors), norms, dim, tokenCounts, mode,
   * ms, device }. `mode` selects EmbeddingGemma's prompt prefix: "query" | "document" | "none".
   */
  embed(texts, mode = "document") {
    const id = ++this._id;
    return new Promise((resolve, reject) => {
      this._pending.set(id, { resolve, reject });
      this.worker.postMessage({ type: "run", id, texts, mode });
    });
  }
}

export const WORKERS = {
  egemma: `${BASE}/embeddinggemma/worker.js`,
};

/** The EmbeddingGemma engine used by the main "Run it" control on every page here. */
export class EmbeddingGemmaEngine extends EmbedClient {
  constructor() {
    super(WORKERS.egemma);
  }
}

/** Minimal client for the built bge-reranker cross-encoder worker (multi-model retrieve → rerank rung). */
export class RerankClient {
  constructor() {
    this.worker = new Worker(`${BASE}/bge-reranker/worker.js`, { type: "module" });
    this.ready = false;
    this.device = "wasm";
    this.onProgress = null;
    this._loadWaiters = [];
    this._pending = new Map();
    this._id = 0;
    this.worker.addEventListener("message", (e) => this._onMessage(e.data));
    this.worker.addEventListener("error", (e) => {
      const err = new Error(e.message || "Reranker worker failed to start");
      for (const w of this._loadWaiters) w.reject(err);
      this._loadWaiters = [];
      for (const [, p] of this._pending) p.reject(err);
      this._pending.clear();
    });
  }
  _onMessage(msg) {
    if (msg.type === "progress") this.onProgress?.(msg.p);
    else if (msg.type === "ready") {
      this.ready = true;
      this.device = msg.device;
      for (const w of this._loadWaiters) w.resolve(msg.device);
      this._loadWaiters = [];
    } else if (msg.type === "result") {
      const p = this._pending.get(msg.id);
      if (p) {
        this._pending.delete(msg.id);
        p.resolve(msg);
      }
    } else if (msg.type === "error") {
      if (msg.id != null && this._pending.has(msg.id)) {
        this._pending.get(msg.id).reject(new Error(msg.message));
        this._pending.delete(msg.id);
      } else {
        const err = new Error(msg.message);
        for (const w of this._loadWaiters) w.reject(err);
        this._loadWaiters = [];
      }
    }
  }
  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready) return Promise.resolve(this.device);
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      this.worker.postMessage({ type: "load" });
    });
  }
  /** Rerank → { query, ranked:[{idx,passage,logit,prob,lexical}], ms, device } */
  rerank(query, passages) {
    const id = ++this._id;
    return new Promise((resolve, reject) => {
      this._pending.set(id, { resolve, reject });
      this.worker.postMessage({ type: "run", id, query, passages });
    });
  }
}

/** Cosine similarity. Worker vectors are unit-length, so this is a dot product. */
export function cosine(a, b) {
  let dot = 0;
  const n = Math.min(a.length, b.length);
  for (let i = 0; i < n; i++) dot += a[i] * b[i];
  return dot;
}

/** Matryoshka truncation: keep the first `dims` of a 768-d unit vector, then re-normalize. The model is
 *  trained so 512/256/128 prefixes are each a usable embedding — the on-device storage/compute win. */
export function matryoshka(vec, dims) {
  const d = Math.min(dims, vec.length);
  const head = vec.slice(0, d);
  let s = 0;
  for (const v of head) s += v * v;
  const n = Math.sqrt(s) || 1;
  return head.map((v) => v / n);
}

/** Full pairwise similarity matrix for a set of embeddings. */
export function simMatrix(embeddings) {
  const n = embeddings.length;
  const m = Array.from({ length: n }, () => new Array(n).fill(0));
  for (let i = 0; i < n; i++) {
    for (let j = i; j < n; j++) {
      const s = i === j ? 1 : cosine(embeddings[i], embeddings[j]);
      m[i][j] = s;
      m[j][i] = s;
    }
  }
  return m;
}

/** PCA to 2D via the small centered Gram matrix (n ≪ d). Returns points + variance explained. */
export function pca2d(embeddings) {
  const n = embeddings.length;
  const d = embeddings[0]?.length ?? 0;
  if (n < 2) return { points: embeddings.map(() => ({ x: 0, y: 0 })), explained: 0 };
  const mean = new Array(d).fill(0);
  for (const v of embeddings) for (let k = 0; k < d; k++) mean[k] += v[k] / n;
  const X = embeddings.map((v) => v.map((val, k) => val - mean[k]));
  const G = Array.from({ length: n }, () => new Array(n).fill(0));
  let totalVar = 0;
  for (let i = 0; i < n; i++) {
    for (let j = i; j < n; j++) {
      let s = 0;
      for (let k = 0; k < d; k++) s += X[i][k] * X[j][k];
      G[i][j] = s;
      G[j][i] = s;
      if (i === j) totalVar += s;
    }
  }
  const [u1, l1] = topEigen(G, n);
  deflate(G, u1, l1, n);
  const [u2, l2] = topEigen(G, n);
  const s1 = Math.sqrt(Math.max(l1, 0));
  const s2 = Math.sqrt(Math.max(l2, 0));
  const points = [];
  for (let i = 0; i < n; i++) points.push({ x: u1[i] * s1, y: u2[i] * s2 });
  const explained = totalVar > 0 ? (l1 + l2) / totalVar : 0;
  return { points, explained };
}
function topEigen(M, n) {
  let v = new Array(n).fill(0).map(() => Math.random() - 0.5);
  normalizeVec(v);
  let lambda = 0;
  for (let iter = 0; iter < 200; iter++) {
    const w = new Array(n).fill(0);
    for (let i = 0; i < n; i++) {
      let s = 0;
      for (let j = 0; j < n; j++) s += M[i][j] * v[j];
      w[i] = s;
    }
    const norm = Math.sqrt(w.reduce((a, x) => a + x * x, 0));
    if (norm < 1e-12) break;
    for (let i = 0; i < n; i++) w[i] /= norm;
    const diff = w.reduce((a, x, i) => a + Math.abs(x - v[i]), 0);
    v = w;
    lambda = norm;
    if (diff < 1e-9) break;
  }
  return [v, lambda];
}
function deflate(M, u, lambda, n) {
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) M[i][j] -= lambda * u[i] * u[j];
}
function normalizeVec(v) {
  const norm = Math.sqrt(v.reduce((a, x) => a + x * x, 0)) || 1;
  for (let i = 0; i < v.length; i++) v[i] /= norm;
}

/** Spherical k-means over unit vectors (cosine). Deterministic seeding by spreading initial centroids. */
export function kmeans(embeddings, k, iters = 25) {
  const n = embeddings.length;
  k = Math.max(1, Math.min(k, n));
  const centroids = [];
  const chosen = [0];
  centroids.push(embeddings[0].slice());
  while (centroids.length < k) {
    let best = -1, bestScore = Infinity;
    for (let i = 0; i < n; i++) {
      if (chosen.includes(i)) continue;
      let maxSim = -Infinity;
      for (const c of centroids) maxSim = Math.max(maxSim, cosine(embeddings[i], c));
      if (maxSim < bestScore) {
        bestScore = maxSim;
        best = i;
      }
    }
    if (best < 0) break;
    chosen.push(best);
    centroids.push(embeddings[best].slice());
  }
  let assign = new Array(n).fill(0);
  for (let it = 0; it < iters; it++) {
    let moved = false;
    for (let i = 0; i < n; i++) {
      let bi = 0, bs = -Infinity;
      for (let c = 0; c < centroids.length; c++) {
        const s = cosine(embeddings[i], centroids[c]);
        if (s > bs) {
          bs = s;
          bi = c;
        }
      }
      if (assign[i] !== bi) {
        assign[i] = bi;
        moved = true;
      }
    }
    for (let c = 0; c < centroids.length; c++) {
      const mean = new Array(embeddings[0].length).fill(0);
      let cnt = 0;
      for (let i = 0; i < n; i++) {
        if (assign[i] === c) {
          cnt++;
          for (let d = 0; d < mean.length; d++) mean[d] += embeddings[i][d];
        }
      }
      if (cnt) {
        normalizeVec(mean);
        centroids[c] = mean;
      }
    }
    if (!moved) break;
  }
  return assign;
}

/** Parse a textarea of one-per-line into a clean, de-duped, non-empty list. */
export function parseLines(text) {
  return [...new Set(text.split(/\n/).map((s) => s.trim()).filter(Boolean))];
}

/** Map a cosine value in [-1,1] to accent opacity over a neutral track for a heatmap cell. */
export function simColor(sim) {
  const t = Math.max(0, Math.min(1, sim));
  return `color-mix(in srgb, var(--accent) ${(t * 100).toFixed(0)}%, transparent)`;
}

export function escapeHTML(s) {
  return String(s).replace(/[&<>"']/g, (c) => (
    { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]
  ));
}

/** Render an n×n similarity heatmap into `container`. */
export function renderMatrix(container, matrix, labels) {
  const n = matrix.length;
  const short = labels.map((_, i) => `D${i + 1}`);
  const table = document.createElement("table");
  table.className = "sim-matrix";
  const thead = document.createElement("thead");
  const hr = document.createElement("tr");
  hr.appendChild(document.createElement("th"));
  for (let j = 0; j < n; j++) {
    const th = document.createElement("th");
    th.scope = "col";
    th.textContent = short[j];
    th.title = labels[j];
    hr.appendChild(th);
  }
  thead.appendChild(hr);
  table.appendChild(thead);
  const tb = document.createElement("tbody");
  for (let i = 0; i < n; i++) {
    const tr = document.createElement("tr");
    const rh = document.createElement("th");
    rh.scope = "row";
    rh.textContent = short[i];
    rh.title = labels[i];
    tr.appendChild(rh);
    for (let j = 0; j < n; j++) {
      const td = document.createElement("td");
      const s = matrix[i][j];
      td.textContent = s.toFixed(2);
      td.style.background = simColor(s);
      td.style.color = s > 0.6 ? "var(--accent-ink)" : "var(--color)";
      td.title = `${labels[i]} ↔ ${labels[j]}: cosine ${s.toFixed(4)}`;
      if (i === j) td.classList.add("diag");
      tr.appendChild(td);
    }
    tb.appendChild(tr);
  }
  table.appendChild(tb);
  container.replaceChildren(table);
}

/** Render a 2D PCA scatter into an SVG. `groups` optionally colours points by cluster. */
export function renderProjection(container, points, labels, { groups = null } = {}) {
  const W = 460, H = 320, pad = 34;
  const xs = points.map((p) => p.x), ys = points.map((p) => p.y);
  const minX = Math.min(...xs), maxX = Math.max(...xs);
  const minY = Math.min(...ys), maxY = Math.max(...ys);
  const spanX = maxX - minX || 1, spanY = maxY - minY || 1;
  const sx = (x) => pad + ((x - minX) / spanX) * (W - 2 * pad);
  const sy = (y) => H - pad - ((y - minY) / spanY) * (H - 2 * pad);
  const palette = [
    "var(--accent)",
    "var(--good)",
    "var(--bad)",
    "var(--warn)",
    "color-mix(in srgb, var(--accent) 45%, var(--good))",
    "color-mix(in srgb, var(--accent) 55%, var(--bad))",
    "color-mix(in srgb, var(--bad) 50%, var(--warn))",
    "color-mix(in srgb, var(--good) 50%, var(--warn))",
  ];
  const NS = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(NS, "svg");
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.setAttribute("class", "proj-svg");
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", "2D PCA projection of the document embeddings");
  const svgEl = (tag, attrs, text) => {
    const el = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, String(v));
    if (text != null) el.textContent = text;
    return el;
  };
  svg.append(
    svgEl("line", { x1: pad, y1: H - pad, x2: W - pad, y2: H - pad, class: "proj-axis" }),
    svgEl("line", { x1: pad, y1: pad, x2: pad, y2: H - pad, class: "proj-axis" }),
    svgEl(
      "text",
      { x: W - pad, y: H - pad + 20, "text-anchor": "end", class: "proj-axis-label" },
      "PC1 →",
    ),
    svgEl("text", { x: pad - 6, y: pad - 10, class: "proj-axis-label" }, "PC2 ↑"),
  );
  points.forEach((p, i) => {
    const cx = sx(p.x), cy = sy(p.y);
    const fill = groups ? palette[groups[i] % palette.length] : "var(--accent)";
    const label = (labels[i] || "").replace(/[<>&]/g, "");
    const clipped = label.length > 22 ? label.slice(0, 21) + "…" : label;
    const g = svgEl("g", {});
    g.append(
      svgEl("circle", { cx: cx.toFixed(1), cy: cy.toFixed(1), r: 6, fill }),
      svgEl(
        "text",
        { x: (cx + 9).toFixed(1), y: (cy + 4).toFixed(1), class: "proj-label" },
        `D${i + 1} ${clipped}`,
      ),
    );
    svg.append(g);
  });
  container.replaceChildren(svg);
}

/** Render a ranked search result list into `container`. `hits` = [{text, score, group?, sub?}]. */
export function renderRanked(container, hits, { showBar = true } = {}) {
  container.replaceChildren(
    ...hits.map((h, rank) => {
      const row = document.createElement("div");
      row.className = "result-row";
      const head = document.createElement("div");
      head.className = "result-head";
      const t = document.createElement("span");
      t.textContent = `${rank + 1}. ${h.text}`;
      const sc = document.createElement("span");
      sc.className = "result-score";
      sc.textContent = h.score.toFixed(3);
      head.append(t, sc);
      row.append(head);
      if (h.sub) {
        const sub = document.createElement("div");
        sub.className = "result-sub";
        sub.textContent = h.sub;
        row.append(sub);
      }
      if (showBar) {
        const bar = document.createElement("div");
        bar.className = "result-bar";
        const fill = document.createElement("div");
        fill.className = "result-fill";
        fill.style.inlineSize = `${Math.max(0, Math.min(1, h.score)) * 100}%`;
        bar.append(fill);
        row.append(bar);
      }
      return row;
    }),
  );
}

/** Shared inline styles for the embedding widgets. Injected once per page. */
export const EGEMMA_CSS = `
[hidden] { display: none !important; }
button, .button, select, input[type="range"], input[type="number"] { min-block-size: 44px; min-inline-size: 44px; }
.check-toggle, .thinktoggle label { display: inline-flex; align-items: center; gap: .45rem; min-block-size: 44px; cursor: pointer; }
.check-toggle input[type="checkbox"], .thinktoggle input[type="checkbox"] { inline-size: 24px; block-size: 24px; margin: 0; accent-color: var(--accent); flex-shrink: 0; }
.inside-table { border-collapse: collapse; inline-size: 100%; font-size: .9rem; }
.inside-table th, .inside-table td { border: 1px solid var(--border); padding: .4rem .55rem; text-align: start; vertical-align: top; }
.inside-table th { color: var(--muted); font-weight: 600; white-space: nowrap; inline-size: 30%; }
.sim-matrix { border-collapse: collapse; font-family: var(--font-mono); font-size: .8rem; margin-top: .5rem; }
.sim-matrix th, .sim-matrix td { border: 1px solid var(--border); padding: .3rem .45rem; text-align: center; min-inline-size: 3rem; white-space: nowrap; font-variant-numeric: tabular-nums; }
.sim-matrix thead th, .sim-matrix tbody th { color: var(--muted); background: var(--bg-raised); font-weight: 600; }
.sim-matrix td.diag { outline: 2px solid var(--border-strong); outline-offset: -2px; }
.matrix-scroll { overflow-x: auto; }
.proj-svg { inline-size: 100%; max-inline-size: 100%; block-size: auto; background: var(--bg-raised); border: 1px solid var(--border); border-radius: 8px; }
.proj-axis { stroke: var(--border-strong); stroke-width: 1; }
.proj-axis-label { fill: var(--muted); font-family: var(--font-mono); font-size: 11px; }
.proj-label { fill: var(--color); font-family: var(--font-mono); font-size: 10px; }
.vec-strip { display: flex; flex-wrap: wrap; gap: 2px; margin-top: .4rem; }
.vec-cell { inline-size: 10px; block-size: 20px; border-radius: 2px; border: 1px solid var(--border); }
.sent-list { display: flex; flex-direction: column; gap: .5rem; margin-top: .5rem; }
.result-row { border: 1px solid var(--border); border-radius: 8px; background: var(--bg-raised); padding: .55rem .7rem; }
.result-head { display: flex; justify-content: space-between; gap: .5rem; align-items: baseline; }
.result-score { font-family: var(--font-mono); color: var(--muted); font-size: .8rem; white-space: nowrap; }
.result-sub { font-size: .78rem; color: var(--muted); margin-top: .2rem; }
.result-bar { block-size: .45rem; background: var(--bg-secondary); border: 1px solid var(--border); border-radius: 999px; overflow: hidden; margin-top: .3rem; }
.result-fill { block-size: 100%; background: var(--accent); }
.readout { display: flex; flex-wrap: wrap; gap: 1rem; font-family: var(--font-mono); font-size: .78rem; color: var(--muted); margin-top: .6rem; }
.readout b { color: var(--color); font-weight: 600; }
.grid-2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 300px), 1fr)); gap: 1rem; align-items: start; }
.cluster-group { border: 1px solid var(--border); border-radius: 10px; background: var(--bg-raised); padding: .55rem .8rem; margin-top: .6rem; }
.cluster-group h4 { margin: 0 0 .35rem; font-size: .9rem; display: flex; align-items: center; gap: .4rem; }
.cluster-group h4 .dot { inline-size: .8rem; block-size: .8rem; border-radius: 50%; display: inline-block; }
.cluster-item { font-size: .9rem; padding: .12rem 0; }
.dup-pair { border: 1px solid var(--border); border-radius: 8px; background: var(--bg-raised); padding: .5rem .7rem; margin-top: .5rem; }
.dup-pair .cos { font-family: var(--font-mono); color: var(--accent); font-size: .8rem; }
.ctx-note { font-size: .78rem; color: var(--muted); font-family: var(--font-mono); }
.mat-bars { display:flex; flex-direction:column; gap:.4rem; margin-top:.5rem; }
.mat-row { display:grid; grid-template-columns: 4.5rem 1fr 4rem; align-items:center; gap:.5rem; font-size:.82rem; }
.mat-row .lab { font-family:var(--font-mono); color:var(--muted); }
.mat-track { block-size:.7rem; background:var(--bg-secondary); border:1px solid var(--border); border-radius:999px; overflow:hidden; }
.mat-fill { block-size:100%; background:var(--accent); }
.mat-row .val { font-family:var(--font-mono); text-align:end; }
.mode-tag { display:inline-block; font-family:var(--font-mono); font-size:.7rem; padding:.1rem .4rem; border-radius:4px; border:1px solid var(--border); color:var(--muted); }
`;
