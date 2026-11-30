// Shared front-end helpers for the SigLIP 2 pages. Keeps each page thin: it owns the worker handshake,
// turns files/samples into data URLs, and renders the independent-sigmoid bars. All inference lives in
// worker.js (off the main thread). Two ideas to hold onto:
//   1. SigLIP's per-label scores are INDEPENDENT sigmoids — a bar can read high for two labels at once,
//      or ~0 for every label ("none of these").
//   2. SigLIP 2 base (q8) is CONSERVATIVE: absolute sigmoid probabilities run low (often well under 1%),
//      but the LOGIT separation between a match and a non-match is large and clean. So the bar length is
//      drawn RELATIVE to the top score (to stay visible) while the number shown is the TRUE, honest
//      independent probability. The "See inside" logits are the reliable signal.

const WORKER_URL = "/web-ai-showcase/models/siglip2-zero-shot/worker.js";

export class Siglip2Engine {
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

  /**
   * Classify an image against labels. `template` is the hypothesis wrapper ("" = use labels verbatim).
   * @returns {Promise<{labels, prompts, logits, sigmoid, softmax, cosines, fit, imgDims, txtDims, ms, device}>}
   */
  classify(imageURL, labels, template) {
    const id = ++this._id;
    return new Promise((resolve, reject) => {
      this._pending.set(id, { resolve, reject });
      this.worker.postMessage({ type: "run", id, image: imageURL, labels, template });
    });
  }
}

/** Read a File (upload or drop) into a data URL usable by the worker. */
export function fileToDataURL(file) {
  return new Promise((resolve, reject) => {
    const r = new FileReader();
    r.onload = () => resolve(r.result);
    r.onerror = () => reject(r.error);
    r.readAsDataURL(file);
  });
}

/** Parse a comma-separated (or newline) label field into a clean, de-duped list. */
export function parseLabels(text) {
  return [
    ...new Set(
      text
        .split(/[,\n]/)
        .map((s) => s.trim())
        .filter(Boolean),
    ),
  ];
}

/**
 * Render INDEPENDENT sigmoid bars into `container`. `items` = [{label, prob, cosine?}].
 * Bar LENGTH is relative to the top score (so SigLIP 2's small probabilities stay visible); the NUMBER
 * is the TRUE independent probability. Any bar over `threshold` is treated as a positive match.
 */
export function renderSigmoidBars(
  container,
  items,
  { threshold = 0.003, showCosine = false } = {},
) {
  const sorted = [...items].sort((a, b) => b.prob - a.prob);
  const maxProb = Math.max(1e-9, ...sorted.map((i) => i.prob));
  container.replaceChildren(
    ...sorted.map((it) => {
      const row = document.createElement("div");
      const match = it.prob >= threshold;
      row.className = "bar-row" + (match ? " bar-top" : "");
      const pct = (it.prob * 100).toFixed(2);
      const rel = (it.prob / maxProb) * 100;

      const head = document.createElement("div");
      head.className = "bar-head";
      const lbl = document.createElement("span");
      lbl.className = "bar-label";
      if (match) {
        const tick = document.createElement("span");
        tick.className = "bar-match";
        tick.setAttribute("aria-hidden", "true");
        tick.textContent = "✓";
        lbl.append(tick, " ");
      }
      lbl.append(it.label);
      const val = document.createElement("span");
      val.className = "bar-val";
      if (showCosine && it.cosine != null) {
        const cos = document.createElement("span");
        cos.className = "bar-cos";
        cos.textContent = `cos ${it.cosine.toFixed(3)}`;
        val.append(cos);
      }
      val.append(`${pct}%`);
      head.append(lbl, val);

      const track = document.createElement("div");
      track.className = "bar-track";
      track.setAttribute("role", "meter");
      track.setAttribute("aria-valuemin", "0");
      track.setAttribute("aria-valuemax", "100");
      track.setAttribute("aria-valuenow", pct);
      track.setAttribute("aria-label", `${it.label}: ${pct} percent independent probability`);
      const fill = document.createElement("div");
      fill.className = "bar-fill";
      fill.style.inlineSize = `${rel.toFixed(1)}%`;
      track.append(fill);

      row.append(head, track);
      return row;
    }),
  );
}

export function escapeHTML(s) {
  return String(s).replace(/[&<>"']/g, (c) => (
    { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]
  ));
}

/** Shared inline styles for the SigLIP 2 widgets (bars, dropzone, threshold). Injected once. */
export const SIGLIP2_CSS = `
[hidden] { display: none !important; }
main, section, .panel, .grid-2 > *, .field-row > *, .bar-head { min-inline-size: 0; }
canvas, img, video, svg { max-inline-size: 100%; }
button, .button, .chip, select,
input:not([type="checkbox"]):not([type="radio"]):not([type="file"]) {
  min-block-size: 44px;
}
button, .button, .chip, select {
  min-inline-size: 44px;
  max-inline-size: 100%;
}
.dropzone {
  border: 2px dashed var(--border-strong);
  border-radius: var(--radius);
  background: var(--bg-raised);
  padding: 1rem;
  text-align: center;
  cursor: pointer;
  transition: border-color .15s, background .15s;
}
.dropzone.drag { border-color: var(--accent); background: var(--bg-secondary); }
.dropzone:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
.preview-wrap { position: relative; display: inline-block; max-inline-size: 100%; }
.preview-img { max-inline-size: 100%; max-block-size: 340px; border-radius: 8px; display: block; }
.sample-strip { display: flex; gap: .5rem; flex-wrap: wrap; margin: .5rem 0; }
.sample-thumb {
  inline-size: 76px; block-size: 56px; object-fit: cover; border-radius: 6px;
  border: 2px solid transparent; cursor: pointer; padding: 0;
}
.sample-thumb.active { border-color: var(--accent); }
.sample-thumb:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
.bars { display: flex; flex-direction: column; gap: .55rem; margin-top: .5rem; }
.bar-head { display: flex; justify-content: space-between; gap: .5rem; font-size: .85rem; }
.bar-label { font-family: var(--font-body); overflow-wrap: anywhere; }
.bar-match { color: var(--good); font-weight: 700; }
.bar-val { font-family: var(--font-mono); color: var(--muted); white-space: nowrap; }
.bar-cos { margin-inline-end: .5rem; opacity: .8; }
.bar-track {
  block-size: .7rem; background: var(--bg-raised); border: 1px solid var(--border);
  border-radius: 999px; overflow: hidden; margin-top: .15rem;
}
.bar-fill {
  block-size: 100%; background: var(--muted); border-radius: 999px;
  transition: inline-size .35s ease;
}
.bar-top .bar-fill { background: var(--accent); }
.bar-top .bar-label { font-weight: 600; }
.field-row { display: flex; flex-wrap: wrap; gap: .6rem; align-items: end; margin: .6rem 0; }
.readout {
  display: flex; flex-wrap: wrap; gap: 1rem; font-family: var(--font-mono);
  font-size: .78rem; color: var(--muted); margin-top: .6rem;
}
.readout b { color: var(--color); font-weight: 600; }
.chip {
  font: inherit; font-size: .78rem; padding: .45rem .85rem; border-radius: 999px;
  border: 1px solid var(--border); background: var(--bg-raised); color: var(--color); cursor: pointer;
  display: inline-flex; align-items: center; justify-content: center; gap: .35rem;
}
.chip:hover, .chip:focus-visible { border-color: var(--accent); }
.threshold-row { display:flex; align-items:center; gap:.6rem; font-size:.82rem; margin:.5rem 0; flex-wrap:wrap; }
.threshold-row input[type=range] { accent-color: var(--accent); flex: 1 1 min(100%, 160px); max-inline-size: 260px; min-block-size: 44px; }
.table-scroll { inline-size: 100%; overflow-x: auto; }
.inside-table { inline-size: 100%; border-collapse: collapse; font-size: .82rem; margin-top: .5rem; }
.inside-table th, .inside-table td {
  text-align: left; padding: .3rem .5rem; border-bottom: 1px solid var(--border);
  font-family: var(--font-mono); overflow-wrap: anywhere;
}
.inside-table th { color: var(--muted); font-weight: 600; white-space: nowrap; }
.inside-table td a { overflow-wrap: anywhere; word-break: break-word; }
.verdict { font-family: var(--font-display); font-size:1.4rem; padding:.3rem 0; }
.verdict.ok { color: var(--good); }
.verdict.flag { color: var(--bad); }
.grid-2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 300px), 1fr)); gap: 1rem; align-items: start; }
`;
