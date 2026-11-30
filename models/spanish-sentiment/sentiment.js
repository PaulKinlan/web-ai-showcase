// Front-end helpers for the spanish-sentiment pages. Keeps each page thin: it owns the worker
// handshake and the renderers (3-class probability bars, word-level occlusion attribution, a compact
// verdict pill). ALL inference lives in worker.js (off the main thread).
//
// Model: Xenova/robertuito-sentiment-analysis — an ONNX export of pysentimiento/robertuito-sentiment-
// analysis. RoBERTuito is a RoBERTa pre-trained ONLY on ~500M Spanish tweets (user/hashtag/emoji aware),
// then fine-tuned for sentiment on the TASS corpus. This is a SPANISH-NATIVE classifier — its whole
// vocabulary and pre-training are Spanish, distinct from the English DistilBERT SST-2 demo and from the
// ~8-language XLM-R multilingual demo (which spreads capacity across 100 languages). Classes come from
// the model config id2label: 0 NEG · 1 NEU · 2 POS.

const WORKER_URL = "/web-ai-showcase/models/spanish-sentiment/worker.js";

// The model emits NEG / NEU / POS (RoBERTuito / TASS label set). Map to our internal keys once, here.
export const LABEL_MAP = { NEG: "negative", NEU: "neutral", POS: "positive" };

export const CLASS_META = {
  negative: { label: "Negativo", en: "Negative", emoji: "🙁", varName: "--bad" },
  neutral: { label: "Neutral", en: "Neutral", emoji: "😐", varName: "--warn" },
  positive: { label: "Positivo", en: "Positive", emoji: "🙂", varName: "--good" },
};
export const CLASS_ORDER = ["negative", "neutral", "positive"];

export class SentimentEngine {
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
    } else if (msg.type === "result" || msg.type === "attr") {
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

  /** → { text, dist:{negative,neutral,positive}, label, ms, device } */
  classify(text) {
    const id = ++this._id;
    return new Promise((resolve, reject) => {
      this._pending.set(id, { resolve, reject });
      this.worker.postMessage({ type: "run", id, text });
    });
  }

  /** → { text, words[], attributions[], dist, label, target, capped, ms, device } */
  attribute(text) {
    const id = ++this._id;
    return new Promise((resolve, reject) => {
      this._pending.set(id, { resolve, reject });
      this.worker.postMessage({ type: "attribute", id, text });
    });
  }
}

export function escapeHTML(s) {
  return String(s).replace(/[&<>"']/g, (c) => (
    { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]
  ));
}

export function debounce(fn, ms) {
  let t;
  return (...args) => {
    clearTimeout(t);
    t = setTimeout(() => fn(...args), ms);
  };
}

/** A compact verdict pill (emoji + Spanish label + confidence). */
export function renderVerdict(container, dist, label) {
  const meta = CLASS_META[label];
  const conf = dist[label];
  container.className = "senti-verdict is-" + label;
  const em = document.createElement("span");
  em.className = "senti-emoji";
  em.setAttribute("aria-hidden", "true");
  em.textContent = meta.emoji;
  const lbl = document.createElement("span");
  lbl.className = "senti-vlabel";
  lbl.textContent = meta.label;
  const vc = document.createElement("span");
  vc.className = "senti-vconf";
  vc.textContent = `${(conf * 100).toFixed(1)}%`;
  container.replaceChildren(em, lbl, vc);
}

/** Render the full 3-class probability distribution as labelled bars (the "see inside" surface). */
export function renderProbs(container, dist, label) {
  container.replaceChildren(...CLASS_ORDER.map((c) => {
    const meta = CLASS_META[c];
    const pct = dist[c] * 100;
    const row = document.createElement("div");
    row.className = "prob-row" + (c === label ? " is-top" : "");
    const name = document.createElement("span");
    name.className = "prob-name";
    const em = document.createElement("span");
    em.setAttribute("aria-hidden", "true");
    em.textContent = meta.emoji;
    const en = document.createElement("span");
    en.className = "prob-en";
    en.textContent = meta.en;
    name.append(em, ` ${meta.label} `, en);
    const track = document.createElement("span");
    track.className = "prob-track";
    const fill = document.createElement("span");
    fill.className = "prob-fill";
    fill.style.inlineSize = `${pct.toFixed(1)}%`;
    fill.style.background = `var(${meta.varName})`;
    track.append(fill);
    const val = document.createElement("span");
    val.className = "prob-val";
    val.textContent = `${pct.toFixed(1)}%`;
    row.append(name, track, val);
    return row;
  }));
}

/**
 * Render word-level occlusion attribution: each word tinted by how much removing it moved the winning
 * class (in log-odds). Words that PUSH the verdict are tinted in the class colour; words that OPPOSE it
 * are tinted a neutral slate. Intensity encodes magnitude.
 */
export function renderAttribution(container, words, attributions, target) {
  const max = Math.max(1e-6, ...attributions.map((a) => Math.abs(a)));
  const meta = CLASS_META[target];
  container.replaceChildren(...words.map((w, i) => {
    const a = attributions[i] || 0;
    const t = Math.min(1, Math.abs(a) / max);
    const span = document.createElement("span");
    span.className = "attr-word";
    const hueVar = a >= 0 ? meta.varName : "--muted";
    span.style.background = `color-mix(in srgb, var(${hueVar}) ${
      (t * 55).toFixed(0)
    }%, transparent)`;
    span.textContent = w;
    const sign = a >= 0 ? "+" : "−";
    span.title = `"${w}" ${sign}${
      Math.abs(a).toFixed(2)
    } log-odds toward ${meta.label.toLowerCase()}`;
    return span;
  }));
}

export const SENTI_CSS = `
[hidden] { display: none !important; }
button, .button, select, input[type="range"], input[type="number"] { min-block-size: 44px; min-inline-size: 44px; }
.check-toggle { display: inline-flex; align-items: center; gap: .45rem; font-size: .82rem; min-block-size: 44px; cursor: pointer; }
.check-toggle input[type="checkbox"] { inline-size: 24px; block-size: 24px; margin: 0; accent-color: var(--accent); }
section p:has(> a:only-child) > a { display: inline-flex; align-items: center; min-block-size: 44px; }
.senti-verdict { display: inline-flex; align-items: center; gap: .5rem; border: 1px solid var(--border);
  border-radius: 999px; padding: .35rem .9rem; background: var(--bg-raised); font-family: var(--font-display);
  font-size: 1.15rem; }
.senti-verdict.is-negative { border-color: var(--bad); }
.senti-verdict.is-neutral { border-color: var(--warn); }
.senti-verdict.is-positive { border-color: var(--good); }
.senti-emoji { font-size: 1.4rem; line-height: 1; }
.senti-vconf { font-family: var(--font-mono); font-size: .85rem; color: var(--muted); }
.prob-list { display: flex; flex-direction: column; gap: .5rem; margin-top: .6rem; }
.prob-row { display: grid; grid-template-columns: minmax(8rem, auto) 1fr auto; gap: .6rem; align-items: center; }
.prob-name { font-size: .9rem; white-space: nowrap; }
.prob-name .prob-en { color: var(--muted); font-size: .74rem; }
.prob-row.is-top .prob-name { font-weight: 600; }
.prob-track { block-size: .7rem; background: var(--bg-secondary); border: 1px solid var(--border);
  border-radius: 999px; overflow: hidden; min-inline-size: 0; }
.prob-fill { display: block; block-size: 100%; border-radius: 999px; transition: inline-size .25s ease; }
.prob-val { font-family: var(--font-mono); font-size: .78rem; color: var(--muted); white-space: nowrap; }
.attr-strip { display: flex; flex-wrap: wrap; gap: 4px; margin-top: .5rem; line-height: 2; }
.attr-word { padding: .1rem .35rem; border-radius: 6px; font-size: .95rem; }
.readout { display: flex; flex-wrap: wrap; gap: 1rem; font-family: var(--font-mono);
  font-size: .78rem; color: var(--muted); margin-top: .6rem; }
.readout b { color: var(--color); font-weight: 600; }
.chip { font: inherit; font-size: .78rem; padding: .45rem .8rem; border-radius: 999px;
  border: 1px solid var(--border); background: var(--bg-raised); color: var(--color); cursor: pointer;
  min-block-size: 44px; min-inline-size: 44px; display: inline-flex; align-items: center; text-align: start; max-inline-size: 100%; }
.chip:hover { border-color: var(--accent); }
.chip .chip-lang { font-family: var(--font-mono); color: var(--muted); font-size: .72rem; margin-inline-end: .3rem; }
.senti-input { inline-size: 100%; font: inherit; padding: .5rem .6rem; border: 1px solid var(--border);
  border-radius: 8px; background: var(--bg-raised); color: var(--color); resize: vertical; }
.sample-row { display: flex; flex-wrap: wrap; gap: .4rem; margin: .5rem 0; }
`;
