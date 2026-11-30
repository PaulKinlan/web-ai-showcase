// Shared front-end helpers for the TrOCR OCR pages. Owns the worker handshake, turns
// files/samples/webcam frames + a cropped region into data URLs, and streams transcribed tokens back
// to the page. All inference happens off the main thread in worker.js.

const WORKER_URL = "/web-ai-showcase/models/trocr-handwriting/worker.js";

export class OcrEngine {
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
    } else if (msg.type === "token") {
      this._pending.get(msg.id)?.onToken?.(msg);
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
   * Transcribe a (cropped) line image. Streams tokens via onToken({token, t, i}); resolves with
   * { id, text, tokens, ms, device } when transcription finishes.
   */
  recognize(imageURL, maxTokens = 48, onToken) {
    const id = ++this._id;
    return new Promise((resolve, reject) => {
      this._pending.set(id, { resolve, reject, onToken });
      this.worker.postMessage({ type: "run", id, image: imageURL, maxTokens });
    });
  }
}

/** Read a File (upload, drop, or a captured webcam frame) into a data URL. */
export function fileToDataURL(file) {
  return new Promise((resolve, reject) => {
    const r = new FileReader();
    r.onload = () => resolve(r.result);
    r.onerror = () => reject(r.error);
    r.readAsDataURL(file);
  });
}

/**
 * Crop a normalised region {x,y,w,h} (0..1) of an already-loaded HTMLImageElement to a PNG data URL.
 * TrOCR is a single-LINE recogniser, so cropping to one line is how you point it at the text you want.
 * Returns the whole image when the region is missing or covers (nearly) everything.
 */
export function cropRegion(img, region) {
  const iw = img.naturalWidth || img.width;
  const ih = img.naturalHeight || img.height;
  let { x = 0, y = 0, w = 1, h = 1 } = region || {};
  // Clamp + guard against a zero-area selection.
  x = Math.max(0, Math.min(1, x));
  y = Math.max(0, Math.min(1, y));
  w = Math.max(0.02, Math.min(1 - x, w));
  h = Math.max(0.02, Math.min(1 - y, h));
  const sx = Math.round(x * iw), sy = Math.round(y * ih);
  const sw = Math.round(w * iw), sh = Math.round(h * ih);
  const canvas = document.createElement("canvas");
  canvas.width = sw;
  canvas.height = sh;
  const ctx = canvas.getContext("2d");
  ctx.drawImage(img, sx, sy, sw, sh, 0, 0, sw, sh);
  return canvas.toDataURL("image/png");
}

/**
 * A small self-contained crop selector drawn on a <canvas>. Shows the image, dims everything outside
 * the current selection, and lets the user drag a new rectangle (pointer + keyboard-friendly reset).
 * `region()` returns the normalised {x,y,w,h}. Keeps the demo honest: what you crop is what TrOCR sees.
 */
export class CropCanvas {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.img = new Image();
    this.sel = { x: 0, y: 0, w: 1, h: 1 };
    this._drag = null;
    this.onChange = null;
    this.img.addEventListener("load", () => {
      this.sel = { x: 0, y: 0, w: 1, h: 1 };
      this._resize();
      this.draw();
      this.onChange?.();
    });
    const toNorm = (ev) => {
      const r = canvas.getBoundingClientRect();
      return {
        x: Math.max(0, Math.min(1, (ev.clientX - r.left) / r.width)),
        y: Math.max(0, Math.min(1, (ev.clientY - r.top) / r.height)),
      };
    };
    canvas.addEventListener("pointerdown", (ev) => {
      if (!this.img.naturalWidth) return;
      canvas.setPointerCapture(ev.pointerId);
      this._drag = toNorm(ev);
      this.sel = { x: this._drag.x, y: this._drag.y, w: 0, h: 0 };
      this.draw();
    });
    canvas.addEventListener("pointermove", (ev) => {
      if (!this._drag) return;
      const p = toNorm(ev);
      this.sel = {
        x: Math.min(this._drag.x, p.x),
        y: Math.min(this._drag.y, p.y),
        w: Math.abs(p.x - this._drag.x),
        h: Math.abs(p.y - this._drag.y),
      };
      this.draw();
    });
    const end = () => {
      if (!this._drag) return;
      this._drag = null;
      if (this.sel.w < 0.02 || this.sel.h < 0.02) this.sel = { x: 0, y: 0, w: 1, h: 1 };
      this.draw();
      this.onChange?.();
    };
    canvas.addEventListener("pointerup", end);
    canvas.addEventListener("pointercancel", end);
  }

  setSrc(url) {
    this.img.src = url;
  }
  reset() {
    this.sel = { x: 0, y: 0, w: 1, h: 1 };
    this.draw();
    this.onChange?.();
  }
  region() {
    return { ...this.sel };
  }
  crop() {
    return cropRegion(this.img, this.sel);
  }
  _resize() {
    const maxW = 520;
    const iw = this.img.naturalWidth || 1, ih = this.img.naturalHeight || 1;
    const scale = Math.min(1, maxW / iw);
    this.canvas.width = Math.round(iw * scale);
    this.canvas.height = Math.round(ih * scale);
  }
  draw() {
    const { ctx, canvas } = this;
    if (!this.img.naturalWidth) return;
    const W = canvas.width, H = canvas.height;
    ctx.clearRect(0, 0, W, H);
    ctx.drawImage(this.img, 0, 0, W, H);
    const s = this.sel;
    if (s.w < 0.999 || s.h < 0.999) {
      ctx.fillStyle = "rgba(20,20,30,.45)";
      ctx.fillRect(0, 0, W, H);
      const rx = s.x * W, ry = s.y * H, rw = s.w * W, rh = s.h * H;
      ctx.clearRect(rx, ry, rw, rh);
      ctx.drawImage(
        this.img,
        s.x * this.img.naturalWidth,
        s.y * this.img.naturalHeight,
        s.w * this.img.naturalWidth,
        s.h * this.img.naturalHeight,
        rx,
        ry,
        rw,
        rh,
      );
      ctx.strokeStyle = "rgb(99 102 241)";
      ctx.lineWidth = 2;
      ctx.strokeRect(rx + 1, ry + 1, rw - 2, rh - 2);
    }
  }
}

export function escapeHTML(s) {
  return String(s).replace(/[&<>"']/g, (c) => (
    { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]
  ));
}

/**
 * A handwriting drawing pad: write a line with mouse / touch / pen, then hand the strokes to TrOCR
 * as a PNG data URL. White background + dark ink matches the IAM handwriting domain. Pointer Events
 * cover mouse, touch, and pen with one code path; `touch-action: none` keeps touch drawing from
 * scrolling the page. Keyboard alternative: an <input>-driven "type it in script" path is offered
 * alongside by each page (the pad itself is a bitmap, so pages label it and mirror the recognised
 * text into a live region).
 */
export class DrawPad {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.strokes = 0;
    this._drawing = false;
    this._last = null;
    this.onChange = null;
    this._resize();
    const pos = (ev) => {
      const r = canvas.getBoundingClientRect();
      return {
        x: (ev.clientX - r.left) * (canvas.width / r.width),
        y: (ev.clientY - r.top) * (canvas.height / r.height),
      };
    };
    canvas.addEventListener("pointerdown", (ev) => {
      ev.preventDefault();
      canvas.setPointerCapture(ev.pointerId);
      this._drawing = true;
      this._last = pos(ev);
      this._dot(this._last);
    });
    canvas.addEventListener("pointermove", (ev) => {
      if (!this._drawing) return;
      const p = pos(ev);
      this._line(this._last, p);
      this._last = p;
    });
    const end = () => {
      if (!this._drawing) return;
      this._drawing = false;
      this.strokes++;
      this.onChange?.();
    };
    canvas.addEventListener("pointerup", end);
    canvas.addEventListener("pointercancel", end);
  }

  _resize() {
    const w = Math.min(560, Math.max(280, this.canvas.clientWidth || 480));
    this.canvas.width = w;
    this.canvas.height = Math.round(w * 0.36);
    this.clear();
  }
  _ink() {
    const ctx = this.ctx;
    ctx.strokeStyle = "rgb(26 26 46)";
    ctx.fillStyle = "rgb(26 26 46)";
    ctx.lineWidth = Math.max(3, this.canvas.width / 160);
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
  }
  _dot(p) {
    this._ink();
    this.ctx.beginPath();
    this.ctx.arc(p.x, p.y, this.ctx.lineWidth / 2, 0, Math.PI * 2);
    this.ctx.fill();
  }
  _line(a, b) {
    this._ink();
    this.ctx.beginPath();
    this.ctx.moveTo(a.x, a.y);
    this.ctx.lineTo(b.x, b.y);
    this.ctx.stroke();
  }
  clear() {
    this.ctx.fillStyle = "white";
    this.ctx.fillRect(0, 0, this.canvas.width, this.canvas.height);
    this.strokes = 0;
    this.onChange?.();
  }
  isEmpty() {
    return this.strokes === 0;
  }
  /** The written line as a PNG data URL — exactly what the model sees. */
  toDataURL() {
    return this.canvas.toDataURL("image/png");
  }
}

/** Shared inline styles for the OCR widgets (dropzone, crop overlay, transcript box, token trace). */
export const OCR_CSS = `
[hidden] { display: none !important; }
main, section, .panel, .field-row > * { min-inline-size: 0; }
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
.sample-strip { display: flex; gap: .5rem; flex-wrap: wrap; margin: .5rem 0; }
.sample-thumb {
  block-size: 44px; min-block-size: 44px; min-inline-size: 44px; max-inline-size: 150px;
  object-fit: contain; border-radius: 6px;
  border: 2px solid transparent; cursor: pointer; padding: 2px; background: white;
}
.sample-thumb.active { border-color: var(--accent); }
.sample-thumb:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
.crop-wrap { position: relative; display: inline-block; max-inline-size: 100%; touch-action: none; }
.crop-wrap canvas { max-inline-size: 100%; block-size: auto; border-radius: 8px; display: block;
  background: white; border: 1px solid var(--border); cursor: crosshair; }
.crop-hint { font-size: .75rem; color: var(--muted); margin: .3rem 0; }
.text-box {
  font-family: var(--font-mono); font-size: 1.15rem; line-height: 1.4; letter-spacing: .01em;
  padding: .8rem 1rem; border-radius: var(--radius); background: var(--bg-raised);
  border: 1px solid var(--border); min-block-size: 2.4em; margin: .5rem 0; word-break: break-word;
}
.text-box .cursor { display: inline-block; inline-size: .5ch; background: var(--accent);
  animation: ocrblink 1s steps(2) infinite; }
@keyframes ocrblink { 50% { opacity: 0; } }
.readout {
  display: flex; flex-wrap: wrap; gap: 1rem; font-family: var(--font-mono);
  font-size: .78rem; color: var(--muted); margin-top: .6rem;
}
.readout b { color: var(--color); font-weight: 600; }
.token-trace { display: flex; flex-wrap: wrap; gap: .3rem; margin-top: .4rem; }
.token-trace .tok {
  font-family: var(--font-mono); font-size: .74rem; padding: .1rem .4rem; border-radius: 4px;
  background: var(--bg-secondary); border: 1px solid var(--border); white-space: pre;
}
.token-trace .tok small { color: var(--muted); margin-inline-start: .3rem; }
.field-row { display: flex; flex-wrap: wrap; gap: .6rem; align-items: end; margin: .6rem 0; }
.chip {
  font: inherit; font-size: .78rem; padding: .45rem .85rem; border-radius: 999px;
  border: 1px solid var(--border); background: var(--bg-raised); color: var(--color); cursor: pointer;
  display: inline-flex; align-items: center; justify-content: center; gap: .35rem;
}
.chip:hover { border-color: var(--accent); }
.chip[aria-pressed="true"] { border-color: var(--accent); background: var(--bg-secondary); }
.inside-table { inline-size: 100%; border-collapse: collapse; font-size: .82rem; margin-top: .5rem; }
.inside-table th, .inside-table td {
  text-align: left; padding: .3rem .5rem; border-bottom: 1px solid var(--border);
  font-family: var(--font-mono); overflow-wrap: anywhere;
}
.inside-table th { color: var(--muted); font-weight: 600; }
.rows-out { display: flex; flex-direction: column; gap: .4rem; margin: .5rem 0; }
.row-line { display: flex; gap: .6rem; align-items: baseline; font-family: var(--font-mono);
  font-size: .9rem; padding: .3rem .5rem; border: 1px solid var(--border); border-radius: 6px;
  background: var(--bg-raised); }
.row-line b { color: var(--muted); font-weight: 600; font-size: .72rem; min-inline-size: 3.5rem; }
.draw-wrap { position: relative; max-inline-size: 100%; }
.draw-wrap canvas {
  inline-size: 100%; max-inline-size: 560px; block-size: auto; border-radius: 8px; display: block;
  background: white; border: 1px solid var(--border); cursor: crosshair; touch-action: none;
}
.draw-wrap canvas:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
`;
