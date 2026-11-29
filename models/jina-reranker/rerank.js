// Front-end helpers for the Jina reranker (tiny) pages. Owns the worker handshake and the renderers
// (ranked passage list, before/after reordering, cross-encoder-vs-lexical contrast). All inference
// lives in worker.js (off the main thread). This model's story is SPEED — the renderers surface real
// latency, per-pair time and token throughput, never a claim.

const WORKER_URL = "/web-ai-showcase/models/jina-reranker/worker.js";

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

  /** Rerank → { query, results:[…original order], ranked:[…by logit], ms, perPair, totalTokens, pairs, device }. */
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

/** Render the reranked passages (`ranked` sorted by cross-encoder logit, descending). */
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
    const txt = document.createElement("div");
    txt.className = "rr-text";
    txt.textContent = r.passage;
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
    row.append(head, txt, bar, meta);
    return row;
  }));
}

/** BEFORE (retrieval order) vs AFTER (cross-encoder reranked), side by side. */
export function renderBeforeAfter(container, results, ranked) {
  const shorten = (s) => (s.length > 52 ? s.slice(0, 51) + "…" : s);
  const rankOf = new Map(ranked.map((r, i) => [r.idx, i]));
  const makeItem = (cls, rankNum, text, move) => {
    const item = document.createElement("div");
    item.className = cls;
    const rEl = document.createElement("span");
    rEl.className = "ba-rank";
    rEl.textContent = String(rankNum);
    const tEl = document.createElement("span");
    tEl.className = "ba-text";
    tEl.textContent = shorten(text);
    const mEl = document.createElement("span");
    mEl.className = "ba-move";
    mEl.textContent = move;
    item.append(rEl, tEl, mEl);
    return item;
  };
  const bCol = document.createElement("div");
  bCol.className = "ba-col";
  const bH = document.createElement("h4");
  bH.textContent = "Before — retrieval order";
  bCol.append(
    bH,
    ...results.map((r, i) => {
      const to = rankOf.get(r.idx);
      const moved = to !== i;
      const dir = to < i ? "up" : to > i ? "down" : "same";
      return makeItem(
        `ba-item ${dir}`,
        i + 1,
        r.passage,
        moved ? (to < i ? "▲" : "▼") + " #" + (to + 1) : "–",
      );
    }),
  );
  const aCol = document.createElement("div");
  aCol.className = "ba-col";
  const aH = document.createElement("h4");
  aH.textContent = "After — cross-encoder reranked";
  aCol.append(
    aH,
    ...ranked.map((r, i) => {
      const from = r.idx;
      const moved = from !== i;
      return makeItem(
        `ba-item${i === 0 ? " top" : ""}`,
        i + 1,
        r.passage,
        moved ? "was #" + (from + 1) : "–",
      );
    }),
  );
  container.replaceChildren(bCol, aCol);
}

/** Cross-encoder rank vs naive lexical-overlap rank. */
export function renderContrast(container, ranked) {
  const byLex = [...ranked].sort((a, b) => b.lexical - a.lexical || b.logit - a.logit);
  const shorten = (s) => (s.length > 46 ? s.slice(0, 45) + "…" : s);
  const makeCol = (title, list, scoreFn) => {
    const col = document.createElement("div");
    col.className = "ct-col";
    const h4 = document.createElement("h4");
    h4.textContent = title;
    col.append(
      h4,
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
    return col;
  };
  container.replaceChildren(
    makeCol("Cross-encoder rank", ranked, (r) => r.logit.toFixed(1)),
    makeCol("Lexical-overlap rank", byLex, (r) => (r.lexical * 100).toFixed(0) + "%"),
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
.ct-item { display: grid; grid-template-columns: auto 1fr auto; gap: .5rem; align-items: center;
  border: 1px solid var(--border); border-radius: 6px; background: var(--bg-raised); padding: .35rem .5rem; margin-bottom: .35rem; }
.ct-rank { font-family: var(--font-mono); color: var(--muted); font-size: .76rem; }
.ct-text { font-size: .82rem; }
.ct-score { font-family: var(--font-mono); font-size: .76rem; color: var(--muted); white-space: nowrap; }
.readout { display: flex; flex-wrap: wrap; gap: 1rem; font-family: var(--font-mono);
  font-size: .78rem; color: var(--muted); margin-top: .6rem; }
.readout b { color: var(--color); font-weight: 600; }
.speed-tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(130px, 1fr)); gap: .6rem; margin-top: .6rem; }
.speed-tile { border: 1px solid var(--border); border-radius: 8px; background: var(--bg-raised); padding: .6rem .7rem; }
.speed-tile .n { font-family: var(--font-display); font-size: 1.5rem; color: var(--color); display: block; }
.speed-tile .l { font-family: var(--font-mono); font-size: .72rem; color: var(--muted); }
.chip { display: inline-flex; align-items: center; justify-content: center; font: inherit; font-size: .78rem; padding: .45rem .8rem; border-radius: 999px;
  border: 1px solid var(--border); background: var(--bg-raised); color: var(--color); cursor: pointer; }
.chip:hover, .chip:focus-visible { border-color: var(--accent); }
[hidden] { display: none !important; }
:is(button, .button, .chip, select, input:not([type="checkbox"]):not([type="radio"]), textarea) { box-sizing: border-box; }
:is(button, .button, .chip, select, input:not([type="checkbox"]):not([type="radio"])) { min-block-size: 44px; }
:is(button, .button, .chip, select) { min-inline-size: 44px; }
input[type="range"] { block-size: 44px; margin: 0; accent-color: var(--accent); cursor: pointer; }
`;
