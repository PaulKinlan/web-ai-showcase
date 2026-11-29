// Front-end helpers for the mxbai-rerank cross-encoder pages. Owns the worker handshake and the
// renderers (ranked passage list, before/after reordering, decision-margin + lexical contrast).
// All inference lives in worker.js (off the main thread).
//
// Model: mixedbread-ai/mxbai-rerank-xsmall-v1 — a DeBERTa-v2 cross-encoder (num_labels=1). Unlike the
// BGE (XLM-RoBERTa) / MS-MARCO (BERT-MiniLM) / Jina (JinaBERT) rerankers already in the showcase, this
// one's backbone is DeBERTa-v2 with disentangled attention; it is English-focused and mixedbread's own
// rerank family. Same cross-encoder contract (read (query, passage) together → one relevance logit),
// different scoring behaviour — which is exactly what these pages surface.

const WORKER_URL = "/web-ai-showcase/models/mxbai-rerank/worker.js";

export class RerankEngine {
  constructor() {
    this.worker = new Worker(WORKER_URL, { type: "module" });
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

  /** Rerank → { query, results:[…original order], ranked:[…by logit], margin, ms, device }. */
  rerank(query, passages) {
    const id = ++this._id;
    return new Promise((resolve, reject) => {
      this._pending.set(id, { resolve, reject });
      this.worker.postMessage({ type: "run", id, query, passages });
    });
  }
}

export function escapeHTML(s) {
  return String(s).replace(/[&<>"']/g, (c) => (
    { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]
  ));
}

export function parseLines(text) {
  return [...new Set(text.split(/\n/).map((s) => s.trim()).filter(Boolean))];
}

/**
 * Render the reranked passages (`ranked` is already sorted by cross-encoder logit, descending).
 * The bar is a min-max scaling of the logit across THIS set purely for legibility; the honest raw
 * logit and its sigmoid probability stay as numbers.
 */
export function renderResults(container, ranked) {
  const logits = ranked.map((r) => r.logit);
  const lo = Math.min(...logits), hi = Math.max(...logits);
  const span = hi - lo || 1;
  container.replaceChildren(...ranked.map((r, rank) => {
    const row = document.createElement("div");
    row.className = "rr-row" + (rank === 0 ? " top" : "");
    const w = ((r.logit - lo) / span) * 100;
    const head = document.createElement("div");
    head.className = "rr-head";
    const rk = document.createElement("span");
    rk.className = "rr-rank";
    const was = document.createElement("span");
    was.className = "rr-was";
    was.textContent = ` (was #${r.idx + 1})`;
    rk.append(`#${rank + 1}`, was);
    const lg = document.createElement("span");
    lg.className = "rr-logit";
    lg.textContent = `logit ${r.logit.toFixed(2)}`;
    head.append(rk, lg);
    const tx = document.createElement("div");
    tx.className = "rr-text";
    tx.textContent = r.passage;
    const bar = document.createElement("div");
    bar.className = "rr-bar";
    const fill = document.createElement("span");
    fill.className = "rr-fill";
    fill.style.inlineSize = `${w.toFixed(1)}%`;
    bar.append(fill);
    const meta = document.createElement("div");
    meta.className = "rr-meta";
    meta.textContent = `relative relevance (rank-scaled) · sigmoid ${
      (r.prob * 100).toFixed(1)
    }% · lexical overlap ${(r.lexical * 100).toFixed(0)}%`;
    row.replaceChildren(head, tx, bar, meta);
    return row;
  }));
}

/**
 * The headline "see inside": BEFORE (original / retrieval order) vs AFTER (cross-encoder reranked),
 * side by side, so the reordering is obvious. Rows that moved are flagged.
 */
export function renderBeforeAfter(container, results, ranked) {
  const shorten = (s) => (s.length > 52 ? s.slice(0, 51) + "…" : s);
  const rankOf = new Map(ranked.map((r, i) => [r.idx, i]));
  const mkCol = (title, items) => {
    const col = document.createElement("div");
    col.className = "ba-col";
    const h = document.createElement("h4");
    h.textContent = title;
    col.append(h, ...items);
    return col;
  };
  const before = results.map((r, i) => {
    const to = rankOf.get(r.idx);
    const moved = to !== i;
    const dir = to < i ? "up" : to > i ? "down" : "same";
    const item = document.createElement("div");
    item.className = `ba-item ${dir}`;
    const rk = document.createElement("span");
    rk.className = "ba-rank";
    rk.textContent = String(i + 1);
    const tx = document.createElement("span");
    tx.className = "ba-text";
    tx.textContent = shorten(r.passage);
    const mv = document.createElement("span");
    mv.className = "ba-move";
    mv.textContent = moved ? `${to < i ? "▲" : "▼"} #${to + 1}` : "–";
    item.append(rk, tx, mv);
    return item;
  });
  const after = ranked.map((r, i) => {
    const from = r.idx;
    const moved = from !== i;
    const item = document.createElement("div");
    item.className = `ba-item ${i === 0 ? "top" : ""}`;
    const rk = document.createElement("span");
    rk.className = "ba-rank";
    rk.textContent = String(i + 1);
    const tx = document.createElement("span");
    tx.className = "ba-text";
    tx.textContent = shorten(r.passage);
    const mv = document.createElement("span");
    mv.className = "ba-move";
    mv.textContent = moved ? `was #${from + 1}` : "–";
    item.append(rk, tx, mv);
    return item;
  });
  container.replaceChildren(
    mkCol("Before — retrieval order", before),
    mkCol("After — cross-encoder reranked", after),
  );
}

/**
 * mxbai-flavoured "see inside": the DECISION MARGIN. A cross-encoder isn't just an ordering — the size
 * of the logit gap between #1 and the runners-up tells you how DECISIVELY the top passage won. A big
 * margin = a confident answer selection; a small margin = the top answers are close and you may want to
 * feed several to the LLM. We show every gap between adjacent ranks.
 */
export function renderMargins(container, ranked) {
  if (ranked.length < 2) {
    container.replaceChildren();
    return;
  }
  const gaps = [];
  for (let i = 1; i < ranked.length; i++) gaps.push(ranked[i - 1].logit - ranked[i].logit);
  const maxGap = Math.max(...gaps, 0.0001);
  const shorten = (s) => (s.length > 40 ? s.slice(0, 39) + "…" : s);
  const top = document.createElement("div");
  top.className = "mg-top";
  const b1 = document.createElement("b");
  b1.textContent = shorten(ranked[0].passage);
  const b2 = document.createElement("b");
  b2.textContent = `Δ ${gaps[0].toFixed(2)}`;
  top.append("Top pick: ", b1, " — wins the #1→#2 slot by ", b2, " logits");
  const rows = gaps.map((g, i) => {
    const w = (g / maxGap) * 100;
    const big = i === 0 && g === maxGap;
    const row = document.createElement("div");
    row.className = `mg-row ${big ? "lead" : ""}`;
    const lab = document.createElement("span");
    lab.className = "mg-lab";
    lab.textContent = `#${i + 1}→#${i + 2}`;
    const bar = document.createElement("span");
    bar.className = "mg-bar";
    const fill = document.createElement("span");
    fill.className = "mg-fill";
    fill.style.inlineSize = `${w.toFixed(1)}%`;
    bar.append(fill);
    const val = document.createElement("span");
    val.className = "mg-val";
    val.textContent = `Δ ${g.toFixed(2)}`;
    row.append(lab, bar, val);
    return row;
  });
  container.replaceChildren(top, ...rows);
}

/**
 * Secondary contrast: cross-encoder rank vs naive lexical-overlap rank, so you can see the reranker
 * using meaning rather than shared words (the point of a cross-encoder over keyword search).
 */
export function renderContrast(container, ranked) {
  const byLex = [...ranked].sort((a, b) => b.lexical - a.lexical || b.logit - a.logit);
  const shorten = (s) => (s.length > 46 ? s.slice(0, 45) + "…" : s);
  const col = (title, list, scoreFn) => {
    const wrap = document.createElement("div");
    wrap.className = "ct-col";
    const h = document.createElement("h4");
    h.textContent = title;
    wrap.append(
      h,
      ...list.map((r, i) => {
        const item = document.createElement("div");
        item.className = "ct-item";
        const rk = document.createElement("span");
        rk.className = "ct-rank";
        rk.textContent = String(i + 1);
        const tx = document.createElement("span");
        tx.className = "ct-text";
        tx.textContent = shorten(r.passage);
        const sc = document.createElement("span");
        sc.className = "ct-score";
        sc.textContent = scoreFn(r);
        item.append(rk, tx, sc);
        return item;
      }),
    );
    return wrap;
  };
  container.replaceChildren(
    col("Cross-encoder rank", ranked, (r) => r.logit.toFixed(1)),
    col("Lexical-overlap rank", byLex, (r) => (r.lexical * 100).toFixed(0) + "%"),
  );
}

export const RERANK_CSS = `
.rr-list { display: flex; flex-direction: column; gap: .5rem; margin-top: .5rem; }
.rr-row { border: 1px solid var(--border); border-radius: 8px; background: var(--bg-raised); padding: .5rem .7rem; }
.rr-row.top { border-color: var(--accent); border-inline-start: 4px solid var(--accent); }
.rr-head { display: flex; justify-content: space-between; align-items: baseline; gap: .5rem; }
.rr-rank { font-family: var(--font-mono); color: var(--muted); font-size: .8rem; font-weight: 600; }
.rr-was { color: var(--muted); font-weight: 400; }
.rr-logit { font-family: var(--font-mono); font-size: .78rem; color: var(--muted); white-space: nowrap; }
.rr-text { margin: .3rem 0; font-size: .92rem; }
.rr-bar { block-size: .5rem; background: var(--bg-secondary); border: 1px solid var(--border);
  border-radius: 999px; overflow: hidden; }
.rr-fill { display: block; block-size: 100%; background: var(--accent); }
.rr-meta { font-family: var(--font-mono); font-size: .72rem; color: var(--muted); margin-top: .25rem; }
.ba-wrap, .ct-wrap { display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 1rem; margin-top: .5rem; }
.ba-col h4, .ct-col h4 { margin: 0 0 .4rem; font-family: var(--font-mono); font-size: .8rem; color: var(--muted); }
.ba-item { display: grid; grid-template-columns: auto 1fr auto; gap: .5rem; align-items: center;
  border: 1px solid var(--border); border-radius: 6px; background: var(--bg-raised); padding: .35rem .5rem; margin-bottom: .35rem; }
.ba-item.top { border-color: var(--accent); border-inline-start: 4px solid var(--accent); }
.ba-item.up .ba-move { color: var(--good); }
.ba-item.down .ba-move { color: var(--muted); }
.ba-rank { font-family: var(--font-mono); color: var(--muted); font-size: .76rem; }
.ba-text { font-size: .82rem; }
.ba-move { font-family: var(--font-mono); font-size: .74rem; color: var(--muted); white-space: nowrap; }
.mg-wrap { display: flex; flex-direction: column; gap: .35rem; margin-top: .5rem; }
.mg-top { font-size: .84rem; margin-bottom: .3rem; }
.mg-row { display: grid; grid-template-columns: 5.5rem 1fr 4rem; gap: .5rem; align-items: center; }
.mg-row.lead .mg-fill { background: var(--accent); }
.mg-lab { font-family: var(--font-mono); font-size: .74rem; color: var(--muted); }
.mg-bar { block-size: .6rem; background: var(--bg-secondary); border: 1px solid var(--border); border-radius: 999px; overflow: hidden; }
.mg-fill { display: block; block-size: 100%; background: var(--border-strong); }
.mg-val { font-family: var(--font-mono); font-size: .74rem; color: var(--muted); text-align: right; }
.ct-item { display: grid; grid-template-columns: auto 1fr auto; gap: .5rem; align-items: center;
  border: 1px solid var(--border); border-radius: 6px; background: var(--bg-raised); padding: .35rem .5rem; margin-bottom: .35rem; }
.ct-rank { font-family: var(--font-mono); color: var(--muted); font-size: .76rem; }
.ct-text { font-size: .82rem; }
.ct-score { font-family: var(--font-mono); font-size: .76rem; color: var(--muted); white-space: nowrap; }
.readout { display: flex; flex-wrap: wrap; gap: 1rem; font-family: var(--font-mono);
  font-size: .78rem; color: var(--muted); margin-top: .6rem; }
.readout b { color: var(--color); font-weight: 600; }
.panel :is(button, .button, select, input:not([type="checkbox"]):not([type="radio"])) { min-block-size: 44px; box-sizing: border-box; }
.panel :is(button, .button, select, input[type="number"]) { min-inline-size: 44px; }
.chip { font: inherit; font-size: .78rem; padding: .2rem .6rem; border-radius: 999px; min-block-size: 44px; min-inline-size: 44px;
  border: 1px solid var(--border); background: var(--bg-raised); color: var(--color); cursor: pointer; }
.chip:hover { border-color: var(--accent); }
`;
