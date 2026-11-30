// Shared front-end helpers for the CLIP pages. Keeps each page thin: it owns the worker handshake,
// turns files/samples into data URLs, and renders the similarity bars. All inference is in worker.js.

const WORKER_URL = "/web-ai-showcase/models/clip-zero-shot-image/worker.js";

export class ClipEngine {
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

  classify(imageURL, labels) {
    const id = ++this._id;
    return new Promise((resolve, reject) => {
      this._pending.set(id, { resolve, reject });
      this.worker.postMessage({ type: "run", id, image: imageURL, labels });
    });
  }

  /** Release the model from memory: terminate the worker (frees its WASM heap + ONNX session) and
   *  reject anything in flight. The engine is single-use after this — build a fresh one to reload. */
  dispose() {
    const err = new Error("Model released from memory");
    for (const w of this._loadWaiters) w.reject(err);
    this._loadWaiters = [];
    for (const [, p] of this._pending) p.reject(err);
    this._pending.clear();
    this.ready = false;
    this.worker.terminate();
  }
}

/** Read a File (from upload or drop) into a data URL usable by the worker. */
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
 * Render similarity bars into `container`. `items` = [{label, prob, cosine?}], already sorted or not.
 * The top result is highlighted. Percentages are the softmax probabilities.
 */
export function renderBars(container, items, { showCosine = false } = {}) {
  const sorted = [...items].sort((a, b) => b.prob - a.prob);
  const top = sorted[0]?.label;
  container.replaceChildren(
    ...sorted.map((it) => {
      const row = document.createElement("div");
      row.className = "bar-row" + (it.label === top ? " bar-top" : "");
      const pct = (it.prob * 100).toFixed(1);

      const head = document.createElement("div");
      head.className = "bar-head";
      const lbl = document.createElement("span");
      lbl.className = "bar-label";
      lbl.textContent = it.label;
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
      track.setAttribute("aria-label", `${it.label}: ${pct} percent`);
      const fill = document.createElement("div");
      fill.className = "bar-fill";
      fill.style.inlineSize = `${pct}%`;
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

/** Shared inline styles for the CLIP-specific widgets (bars, dropzone). Injected once per page. */
export const CLIP_CSS = `
[hidden] { display: none !important; }
main, section, .panel, .field-row > *, .bar-head { min-inline-size: 0; }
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
.bar-row { }
.bar-head { display: flex; justify-content: space-between; gap: .5rem; font-size: .85rem; }
.bar-label { font-family: var(--font-body); overflow-wrap: anywhere; }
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
.field-row label { display: flex; flex-direction: column; gap: .25rem; font-size: .82rem; flex: 1 1 min(100%, 240px); min-inline-size: 0; }
.field-row input[type=text], .field-row input[type=range] { inline-size: 100%; }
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
.chip:hover { border-color: var(--accent); }
.inside-table { inline-size: 100%; border-collapse: collapse; font-size: .82rem; margin-top: .5rem; }
.inside-table th, .inside-table td {
  text-align: left; padding: .3rem .5rem; border-bottom: 1px solid var(--border);
  font-family: var(--font-mono); overflow-wrap: anywhere;
}
.inside-table th { color: var(--muted); font-weight: 600; }
`;
