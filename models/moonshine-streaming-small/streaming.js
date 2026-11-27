// Front-end controller helper for Moonshine Streaming Small pages:
// Web Worker handshake, 16 kHz mono audio decoding, mic recording, waveform & histogram canvas helpers.

import { SAMPLE_RATE } from "./streaming-core.mjs";

const WORKER_URL = "/web-ai-showcase/models/moonshine-streaming-small/worker.js";

export class MoonshineStreamingEngine {
  constructor() {
    this.worker = null;
    this.ready = false;
    this.device = "wasm";
    this.onProgress = null;
    this._loadWaiters = [];
    this._pending = new Map();
    this._id = 0;
    this._ensureWorker();
  }

  _ensureWorker() {
    if (this.worker) return this.worker;
    const worker = new Worker(WORKER_URL, { type: "module" });
    worker.addEventListener("message", (e) => this._onMessage(e.data));
    worker.addEventListener("error", (e) => {
      const err = new Error(e.message || "Moonshine Streaming Small worker failed to start");
      for (const w of this._loadWaiters) w.reject(err);
      this._loadWaiters = [];
      for (const [, p] of this._pending) p.reject(err);
      this._pending.clear();
    });
    this.worker = worker;
    return worker;
  }

  _onMessage(msg) {
    if (!msg) return;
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
    if (this.ready && this.worker) return Promise.resolve(this.device);
    const worker = this._ensureWorker();
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      worker.postMessage({ type: "load" });
    });
  }

  /**
   * Transcribe a 16 kHz mono Float32Array. The worker automatically pads to % 80 === 0.
   * Returns { text, ms, tokens, tokPerSec, audioSec, rtf, speedup, originalSamples, paddedSamples, padSamples, device }.
   */
  transcribe(pcm, opts = {}) {
    const worker = this._ensureWorker();
    const id = ++this._id;
    const copy = pcm instanceof Float32Array ? pcm.slice() : Float32Array.from(pcm || []);
    return new Promise((resolve, reject) => {
      this._pending.set(id, { resolve, reject });
      worker.postMessage({ type: "transcribe", id, audio: copy, opts }, [copy.buffer]);
    });
  }

  dispose() {
    this.ready = false;
    if (this.worker) {
      try {
        this.worker.postMessage({ type: "dispose" });
      } catch {
        // Worker already closed.
      }
      this.worker.terminate();
      this.worker = null;
    }
    for (const [, p] of this._pending) p.reject(new Error("Engine disposed"));
    this._pending.clear();
    for (const w of this._loadWaiters) w.reject(new Error("Engine disposed"));
    this._loadWaiters = [];
  }
}

let _audioCtx = null;
function getAudioCtx() {
  if (!_audioCtx) {
    const AC = self.AudioContext || self.webkitAudioContext;
    _audioCtx = new AC();
  }
  return _audioCtx;
}

/** Decode any browser-supported audio ArrayBuffer to a 16 kHz mono Float32Array. */
export async function decodeToMono16k(arrayBuffer) {
  const decoded = await getAudioCtx().decodeAudioData(arrayBuffer.slice(0));
  const frames = Math.max(1, Math.ceil(decoded.duration * SAMPLE_RATE));
  const off = new OfflineAudioContext(1, frames, SAMPLE_RATE);
  const src = off.createBufferSource();
  src.buffer = decoded;
  src.connect(off.destination);
  src.start();
  const rendered = await off.startRendering();
  return {
    pcm: rendered.getChannelData(0).slice(),
    duration: decoded.duration,
    sampleRate: SAMPLE_RATE,
  };
}

export async function urlToMono16k(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`HTTP ${res.status} fetching ${url}`);
  return decodeToMono16k(await res.arrayBuffer());
}

export async function blobToMono16k(blob) {
  return decodeToMono16k(await blob.arrayBuffer());
}

/** Simple MediaRecorder wrapper with honest capability check. */
export class MicRecorder {
  constructor() {
    this.rec = null;
    this.chunks = [];
    this.stream = null;
  }

  static supported() {
    return !!(navigator.mediaDevices?.getUserMedia && self.MediaRecorder);
  }

  async start() {
    this.stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    this.chunks = [];
    this.rec = new MediaRecorder(this.stream);
    this.rec.addEventListener("dataavailable", (e) => {
      if (e.data.size) this.chunks.push(e.data);
    });
    this.rec.start();
  }

  stop() {
    return new Promise((resolve, reject) => {
      if (!this.rec) {
        reject(new Error("Recorder is not active"));
        return;
      }
      this.rec.addEventListener(
        "stop",
        () => {
          const type = this.rec.mimeType || "audio/webm";
          const blob = new Blob(this.chunks, { type });
          this.stream?.getTracks().forEach((t) => t.stop());
          this.stream = null;
          this.rec = null;
          resolve({ blob, url: URL.createObjectURL(blob) });
        },
        { once: true },
      );
      this.rec.stop();
    });
  }
}

export function escapeHTML(s) {
  return String(s).replace(/[&<>"']/g, (c) => (
    { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]
  ));
}

export function downloadTextFile(filename, content, mimeType = "text/plain;charset=utf-8") {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function cssVar(name, fallback) {
  if (typeof document === "undefined") return fallback;
  return getComputedStyle(document.body).getPropertyValue(name).trim() || fallback;
}

/**
 * Draw a crisp 16 kHz waveform into a <canvas>, honoring light/dark design-system tokens.
 * Optional `opts.progress` (0..1) or `opts.windowRange = [startFrac, endFrac]` highlights active windows.
 */
export function drawWaveform(canvas, pcm, opts = {}) {
  if (!canvas) return;
  const bg = cssVar("--bg-secondary", "#f2efe8");
  const border = cssVar("--border", "#e2ddd3");
  const accent = cssVar("--accent", "#3f35e8");
  const muted = cssVar("--muted", "#57534e");
  const good = cssVar("--good", "#156c32");

  const dpr = self.devicePixelRatio || 1;
  const w = canvas.clientWidth || canvas.width || 680;
  const h = canvas.clientHeight || canvas.height || 88;
  canvas.width = Math.round(w * dpr);
  canvas.height = Math.round(h * dpr);
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, w, h);

  // Highlight sliding window if requested
  if (Array.isArray(opts.windowRange)) {
    const x0 = Math.max(0, Math.min(w, opts.windowRange[0] * w));
    const x1 = Math.max(x0, Math.min(w, opts.windowRange[1] * w));
    ctx.save();
    ctx.fillStyle = accent;
    ctx.globalAlpha = 0.14;
    ctx.fillRect(x0, 0, Math.max(2, x1 - x0), h);
    ctx.globalAlpha = 0.7;
    ctx.fillRect(x0, 0, 2, h);
    ctx.fillRect(Math.max(0, x1 - 2), 0, 2, h);
    ctx.restore();
  }

  // Highlight speech segments if provided
  if (Array.isArray(opts.segments) && opts.duration > 0) {
    ctx.save();
    ctx.fillStyle = good;
    ctx.globalAlpha = 0.16;
    for (const s of opts.segments) {
      const x0 = (s.start / opts.duration) * w;
      const x1 = (s.end / opts.duration) * w;
      ctx.fillRect(x0, 0, Math.max(2, x1 - x0), h);
    }
    ctx.restore();
  }

  // Centerline
  ctx.strokeStyle = border;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(0, h / 2);
  ctx.lineTo(w, h / 2);
  ctx.stroke();

  if (!pcm || !pcm.length) return;

  const bars = Math.min(200, Math.max(40, Math.floor(w / 3)));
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
  const progress = typeof opts.progress === "number" ? opts.progress : 1;

  for (let b = 0; b < bars; b++) {
    const frac = (b + 0.5) / bars;
    const inRange = Array.isArray(opts.windowRange)
      ? frac >= opts.windowRange[0] && frac <= opts.windowRange[1]
      : frac <= progress;
    ctx.fillStyle = inRange ? accent : muted;
    ctx.globalAlpha = inRange ? 0.92 : 0.42;
    const bh = Math.max(2, peaks[b] * norm * (h - 14));
    ctx.fillRect(b * barW + 0.75, (h - bh) / 2, Math.max(1.5, barW - 1.5), bh);
  }
  ctx.globalAlpha = 1;
}

/**
 * Draw a live per-tick latency bar histogram for the Wild sliding-window caption ticker.
 */
export function drawLatencyHistogram(canvas, samplesMs) {
  if (!canvas) return;
  const bg = cssVar("--bg-secondary", "#f2efe8");
  const border = cssVar("--border", "#e2ddd3");
  const accent = cssVar("--accent", "#3f35e8");
  const muted = cssVar("--muted", "#57534e");

  const dpr = self.devicePixelRatio || 1;
  const w = canvas.clientWidth || canvas.width || 680;
  const h = canvas.clientHeight || canvas.height || 110;
  canvas.width = Math.round(w * dpr);
  canvas.height = Math.round(h * dpr);
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, w, h);

  const padL = 8;
  const padR = 8;
  const padT = 18;
  const padB = 20;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;

  ctx.strokeStyle = border;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(padL, padT + plotH);
  ctx.lineTo(w - padR, padT + plotH);
  ctx.stroke();

  if (!samplesMs || !samplesMs.length) {
    ctx.fillStyle = muted;
    ctx.font = "11px ui-monospace, Menlo, monospace";
    ctx.fillText("Latency per tick (ms) will populate live as windows run.", padL + 4, h / 2 + 4);
    return;
  }

  const maxMs = Math.max(100, ...samplesMs);
  const slotW = plotW / samplesMs.length;
  const barW = Math.max(6, Math.min(44, slotW - 6));

  ctx.font = "10px ui-monospace, Menlo, monospace";
  ctx.fillStyle = muted;
  ctx.fillText(`max ${maxMs} ms`, padL, 12);

  for (let i = 0; i < samplesMs.length; i++) {
    const val = samplesMs[i];
    const bh = Math.max(4, (val / maxMs) * plotH);
    const x = padL + i * slotW + (slotW - barW) / 2;
    const y = padT + plotH - bh;
    ctx.fillStyle = accent;
    ctx.fillRect(x, y, barW, bh);

    ctx.fillStyle = muted;
    const lbl = `${val}`;
    ctx.fillText(lbl, x, h - 5);
  }
}

/**
 * Create an audio clip with synthetic silence gaps inserted between halves of a clip
 * (pure Float32Array zeros in memory — zero bundled audio files) for testing VAD gating.
 */
export function insertSilenceGaps(pcm, gapSec = 1.5, rate = SAMPLE_RATE) {
  if (!pcm || !pcm.length) return new Float32Array(0);
  const gap = Math.max(0, Math.round(gapSec * rate));
  const mid = Math.floor(pcm.length / 2);
  const out = new Float32Array(gap + mid + gap + (pcm.length - mid) + gap);
  out.set(pcm.subarray(0, mid), gap);
  out.set(pcm.subarray(mid), gap + mid + gap);
  return out;
}
