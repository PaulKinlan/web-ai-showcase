// Front-end controller helper for Supertonic TTS 2 pages: Web Worker handshake,
// WAV Blob URL helper, and crisp Canvas 2D waveform visualizer.

const WORKER_URL = "/web-ai-showcase/models/supertonic-tts-2/worker.js";

export class SupertonicEngine {
  constructor() {
    this.worker = new Worker(WORKER_URL, { type: "module" });
    this.ready = false;
    this.device = "wasm";
    this.onProgress = null;
    this._loadWaiters = [];
    this._pending = new Map();
    this._id = 0;

    this.worker.addEventListener("message", (e) => this._onMessage(e.data));
    this.worker.addEventListener("error", (e) => {
      const err = new Error(e.message || "Supertonic worker failed to start");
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
      this.device = msg.device || "wasm";
      for (const w of this._loadWaiters) w.resolve(this.device);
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

  /** Synthesize speech -> { pcm, wav, rate, durSec, ms, rtf, rms, peak, finite, tagged, opts, device }. */
  synthesize(text, opts = {}) {
    const id = ++this._id;
    return new Promise((resolve, reject) => {
      this._pending.set(id, { resolve, reject });
      this.worker.postMessage({ type: "synthesize", id, text, opts });
    });
  }

  dispose() {
    this.ready = false;
    try {
      this.worker.postMessage({ type: "dispose" });
    } catch {
      // Worker already closed.
    }
    this.worker.terminate();
    for (const [, p] of this._pending) p.reject(new Error("Engine disposed"));
    this._pending.clear();
    for (const w of this._loadWaiters) w.reject(new Error("Engine disposed"));
    this._loadWaiters = [];
  }
}

export function wavObjectUrl(wavBuffer) {
  return URL.createObjectURL(new Blob([wavBuffer], { type: "audio/wav" }));
}

export function escapeHTML(s) {
  return String(s).replace(/[&<>"']/g, (c) => (
    { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]
  ));
}

/** Draw a crisp symmetric 44.1 kHz waveform onto a Canvas 2D context. */
export function drawWaveform(canvas, pcm) {
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = "#191816";
  ctx.fillRect(0, 0, w, h);

  // Centerline
  ctx.strokeStyle = "#34302b";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(0, h / 2);
  ctx.lineTo(w, h / 2);
  ctx.stroke();

  if (!pcm || !pcm.length) return;
  const bars = Math.min(180, Math.floor(w / 3));
  const step = pcm.length / bars;
  const peaks = new Float32Array(bars);
  let maxP = 0;
  for (let b = 0; b < bars; b++) {
    const i0 = Math.floor(b * step);
    const i1 = Math.min(pcm.length, Math.max(i0 + 1, Math.floor((b + 1) * step)));
    let p = 0;
    for (let i = i0; i < i1; i++) {
      const a = Math.abs(pcm[i]);
      if (a > p) p = a;
    }
    peaks[b] = p;
    if (p > maxP) maxP = p;
  }
  const norm = maxP > 1e-4 ? 1 / maxP : 1;
  const barW = w / bars;
  ctx.fillStyle = "#8cb4ff";
  for (let b = 0; b < bars; b++) {
    const bh = Math.max(2, peaks[b] * norm * (h - 14));
    ctx.fillRect(b * barW + 0.75, (h - bh) / 2, Math.max(1.5, barW - 1.5), bh);
  }
}
