// Front-end helpers shared by every YOLOS page. Keeps each page thin: it owns the worker handshake,
// turns files/samples into data URLs, draws the box overlay on a canvas, and renders the box table.
// All inference lives in worker.js (off the main thread), so the control UI stays responsive.
//
// Model: Xenova/yolos-tiny (task: object-detection). YOLOS is a plain Vision Transformer with a tiny
// detection head bolted on — a very different architecture from DETR's ResNet-50 + encoder/decoder.

const WORKER_URL = "/web-ai-showcase/models/yolos-detection/worker.js";

export class YolosEngine {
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

  detect(imageURL) {
    const id = ++this._id;
    return new Promise((resolve, reject) => {
      this._pending.set(id, { resolve, reject });
      this.worker.postMessage({ type: "run", id, image: imageURL });
    });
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

/** Fetch a same-origin sample image and turn it into a data URL (so the worker can decode it). */
export async function urlToDataURL(src) {
  const blob = await (await fetch(src)).blob();
  return fileToDataURL(new File([blob], "sample", { type: blob.type }));
}

export function decodeImage(url) {
  return new Promise((resolve, reject) => {
    const im = new Image();
    im.onload = () => resolve(im);
    im.onerror = () => reject(new Error("Could not decode image"));
    im.src = url;
  });
}

export function escapeHTML(s) {
  return String(s).replace(/[&<>"']/g, (c) => (
    { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]
  ));
}

// Saturated, all dark enough that white label text passes WCAG AA on top of them.
export const BOX_PALETTE = [
  "rgb(179 38 30)",
  "rgb(21 101 192)",
  "rgb(26 122 58)",
  "rgb(106 27 154)",
  "rgb(161 92 0)",
  "rgb(0 105 92)",
  "rgb(173 20 87)",
  "rgb(55 71 79)",
];

/** Deterministic colour per class label so the same object type keeps its colour across frames. */
const _labelColors = new Map();
export function colorForLabel(label) {
  if (!_labelColors.has(label)) {
    _labelColors.set(label, BOX_PALETTE[_labelColors.size % BOX_PALETTE.length]);
  }
  return _labelColors.get(label);
}

/**
 * Draw an image + its detection boxes onto `canvas` at the image's natural resolution.
 * CSS scales the canvas down responsively, so boxes stay pixel-accurate. Boxes are in the
 * source image's pixel coordinates.
 */
export function drawDetections(canvas, imgEl, detections, opts = {}) {
  const w = imgEl.naturalWidth || imgEl.videoWidth || imgEl.width;
  const h = imgEl.naturalHeight || imgEl.videoHeight || imgEl.height;
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d");
  ctx.drawImage(imgEl, 0, 0, w, h);

  const lw = Math.max(2, w / 320);
  const fontPx = Math.max(13, Math.round(w / 42));
  ctx.font = `600 ${fontPx}px "Avenir Next", "Segoe UI", system-ui, sans-serif`;
  ctx.textBaseline = "middle";
  const highlight = opts.highlightIndex;

  detections.forEach((d, i) => {
    const { xmin, ymin, xmax, ymax } = d.box;
    const color = colorForLabel(d.label);
    ctx.lineWidth = i === highlight ? lw * 2 : lw;
    ctx.strokeStyle = color;
    ctx.strokeRect(xmin, ymin, xmax - xmin, ymax - ymin);

    const text = `${d.label} ${(d.score * 100).toFixed(0)}%`;
    const padX = fontPx * 0.35;
    const th = fontPx * 1.35;
    const tw = ctx.measureText(text).width + padX * 2;
    const ly = Math.max(0, ymin - th);
    ctx.fillStyle = color;
    ctx.fillRect(xmin - lw / 2, ly, tw, th);
    ctx.fillStyle = "white";
    ctx.fillText(text, xmin - lw / 2 + padX, ly + th / 2);
  });
  return detections;
}

/** Count detections by label → [{label, count}], busiest first. */
export function countByLabel(detections) {
  const m = new Map();
  for (const d of detections) m.set(d.label, (m.get(d.label) ?? 0) + 1);
  return [...m.entries()].map(([label, count]) => ({ label, count }))
    .sort((a, b) => b.count - a.count);
}

/** Shared inline styles for the YOLOS-specific widgets (canvas stage, dropzone, box table). */
export const YOLOS_CSS = `
[hidden] { display: none !important; }
button, .button, [role="button"], select, summary, .chip, .obj-btn, button.count-chip {
  min-block-size: 44px;
  min-inline-size: 44px;
}
input[type="range"] { min-block-size: 44px; max-inline-size: 100%; cursor: pointer; }
canvas, img, video, svg { max-inline-size: 100%; }
#insideWrap { overflow-x: auto; max-inline-size: 100%; }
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
.sample-strip { display: flex; gap: .5rem; flex-wrap: wrap; margin: .5rem 0; }
.sample-thumb {
  inline-size: 76px; block-size: 56px; object-fit: cover; border-radius: 6px;
  border: 2px solid transparent; cursor: pointer; padding: 0;
}
.sample-thumb.active { border-color: var(--accent); }
.sample-thumb:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
.canvas-wrap {
  position: relative; display: block; margin-top: .5rem; border-radius: 8px; overflow: hidden;
  background: var(--bg-raised); border: 1px solid var(--border);
}
.stage-canvas { display: block; inline-size: 100%; block-size: auto; max-block-size: 62vh; object-fit: contain; }
.stage-canvas:focus-visible { outline: 3px solid var(--accent); outline-offset: -3px; }
.slider-row { display: flex; align-items: center; gap: .6rem; margin: .6rem 0; flex-wrap: wrap; }
.slider-row input[type=range] { flex: 1 1 180px; accent-color: var(--accent); }
.slider-row output { font-family: var(--font-mono); font-size: .82rem; min-inline-size: 3ch; }
.readout {
  display: flex; flex-wrap: wrap; gap: 1rem; font-family: var(--font-mono);
  font-size: .78rem; color: var(--muted); margin-top: .6rem;
}
.readout b { color: var(--color); font-weight: 600; }
.count-chips { display: flex; flex-wrap: wrap; gap: .4rem; margin: .5rem 0; }
.count-chip {
  display: inline-flex; align-items: center; gap: .35rem; font-size: .82rem;
  padding: .15rem .55rem; border-radius: 999px; border: 1px solid var(--border);
  background: var(--bg-raised);
}
.count-chip .swatch { inline-size: .7rem; block-size: .7rem; border-radius: 3px; }
.count-chip b { font-family: var(--font-mono); }
.inside-table { inline-size: 100%; border-collapse: collapse; font-size: .82rem; margin-top: .5rem; }
.inside-table th, .inside-table td {
  text-align: left; padding: .3rem .5rem; border-bottom: 1px solid var(--border);
  font-family: var(--font-mono);
}
.inside-table th { color: var(--muted); font-weight: 600; }
.compare-grid { display: grid; grid-template-columns: 1fr auto auto; gap: .1rem .9rem; font-size: .82rem; margin-top: .5rem; }
.compare-grid > div { padding: .3rem 0; border-bottom: 1px solid var(--border); }
.compare-grid .h { color: var(--muted); font-weight: 600; font-family: var(--font-body); }
.compare-grid .v { font-family: var(--font-mono); text-align: right; }
.obj-list { display: flex; flex-direction: column; gap: .3rem; margin: .5rem 0; }
.obj-btn {
  display: flex; align-items: center; gap: .5rem; text-align: left; inline-size: 100%;
  background: var(--bg-raised); color: var(--color); border: 1px solid var(--border);
  border-radius: 8px; padding: .35rem .6rem; font-size: .85rem; cursor: pointer;
}
.obj-btn:hover, .obj-btn:focus-visible { border-color: var(--accent); }
.obj-btn[aria-pressed=true] { border-color: var(--accent); background: var(--bg-secondary); }
.obj-btn .swatch { inline-size: .8rem; block-size: .8rem; border-radius: 3px; flex: none; }
.obj-btn .sc { margin-inline-start: auto; font-family: var(--font-mono); color: var(--muted); }
.big-count { font-family: var(--font-display); font-size: 2.4rem; line-height: 1.1; margin: .1rem 0; }
.big-count small { font-size: 1rem; color: var(--muted); }
.fallback { border: 1px solid var(--warn); border-radius: var(--radius); background: var(--bg-raised); padding: 1rem; }
.fallback code { background: var(--bg-secondary); padding: .05rem .3rem; border-radius: 4px; }
`;
