// Front-end controller for NVIDIA Parakeet CTC 0.6B pages:
// Web Worker handshake, Web Audio decode/resample to 16 kHz mono, mic recorder,
// WAV Blob helper, and theme-aware Canvas 2D waveform visualizer.

import { SAMPLE_RATE } from "./parakeet-core.mjs";

const WORKER_URL = "/web-ai-showcase/models/parakeet-ctc-0-6b/worker.js";

export class ParakeetEngine {
  constructor() {
    this.worker = null;
    this.ready = false;
    this.device = "wasm";
    this.dtype = "int8";
    this.fallbackReason = null;
    this.onProgress = null;
    this._loadWaiters = [];
    this._pending = new Map();
    this._id = 0;
  }

  _ensureWorker() {
    if (this.worker) return this.worker;
    const worker = new Worker(WORKER_URL, { type: "module" });
    worker.addEventListener("message", (e) => this._onMessage(e.data));
    worker.addEventListener("error", (e) => {
      const err = new Error(e.message || "Parakeet CTC worker failed to start");
      for (const w of this._loadWaiters) w.reject(err);
      this._loadWaiters = [];
      for (const [, p] of this._pending) p.reject(err);
      this._pending.clear();
    });
    this.worker = worker;
    return worker;
  }

  _onMessage(msg) {
    if (msg.type === "progress") {
      this.onProgress?.(msg.p);
    } else if (msg.type === "ready") {
      this.ready = true;
      this.device = msg.device || "wasm";
      this.dtype = msg.dtype || "int8";
      this.fallbackReason = msg.fallbackReason || null;
      const info = {
        device: this.device,
        dtype: this.dtype,
        fallbackReason: this.fallbackReason,
      };
      for (const w of this._loadWaiters) w.resolve(info);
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
    if (this.ready && this.worker) {
      return Promise.resolve({
        device: this.device,
        dtype: this.dtype,
        fallbackReason: this.fallbackReason,
      });
    }
    const worker = this._ensureWorker();
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      worker.postMessage({ type: "load" });
    });
  }

  /**
   * Transcribe a 16 kHz mono Float32Array PCM buffer.
   * Copies before transferring so callers retain their buffer for replays or speed sweeps.
   */
  transcribe(audio, durSec) {
    const worker = this._ensureWorker();
    const id = ++this._id;
    const copy = audio instanceof Float32Array ? audio.slice() : Float32Array.from(audio || []);
    const duration = Number.isFinite(Number(durSec)) && Number(durSec) > 0
      ? Number(durSec)
      : copy.length / SAMPLE_RATE;
    return new Promise((resolve, reject) => {
      this._pending.set(id, { resolve, reject });
      worker.postMessage({ type: "transcribe", id, audio: copy, durSec: duration }, [copy.buffer]);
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
function getAudioContext() {
  if (!_audioCtx) {
    const AC = self.AudioContext || self.webkitAudioContext;
    _audioCtx = new AC();
  }
  return _audioCtx;
}

/** Decode any browser-supported audio ArrayBuffer into 16 kHz mono Float32Array PCM. */
export async function decodeToMono16k(arrayBuffer) {
  const ctx = getAudioContext();
  const decoded = await ctx.decodeAudioData(arrayBuffer.slice(0));
  const frames = Math.max(1, Math.ceil(decoded.duration * SAMPLE_RATE));
  const off = new OfflineAudioContext(1, frames, SAMPLE_RATE);
  const src = off.createBufferSource();
  src.buffer = decoded;
  src.connect(off.destination);
  src.start(0);
  const rendered = await off.startRendering();
  return {
    pcm: new Float32Array(rendered.getChannelData(0)),
    duration: decoded.duration,
    sampleRate: SAMPLE_RATE,
  };
}

export async function urlToMono16k(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`HTTP ${res.status} loading ${url}`);
  return decodeToMono16k(await res.arrayBuffer());
}

export async function blobToMono16k(blob) {
  return decodeToMono16k(await blob.arrayBuffer());
}

export function wavObjectUrl(wavBuffer) {
  return URL.createObjectURL(new Blob([wavBuffer], { type: "audio/wav" }));
}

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
      if (e.data?.size) this.chunks.push(e.data);
    });
    this.rec.start();
  }

  stop() {
    return new Promise((resolve) => {
      this.rec.addEventListener(
        "stop",
        () => {
          const type = this.rec.mimeType || "audio/webm";
          const blob = new Blob(this.chunks, { type });
          this.stream?.getTracks?.().forEach((t) => t.stop());
          this.stream = null;
          resolve({ blob, url: URL.createObjectURL(blob) });
        },
        { once: true },
      );
      this.rec.stop();
    });
  }
}

/**
 * Draw a crisp, theme-aware symmetric 16 kHz audio waveform onto a Canvas 2D context.
 * Reads live design-system CSS tokens so light and dark modes stay legible with WCAG AA contrast.
 */
export function drawWaveform(canvas, pcm, progress = 0) {
  if (!canvas) return;
  const cs = getComputedStyle(document.documentElement);
  const bg = cs.getPropertyValue("--bg-raised").trim() || "Canvas";
  const border = cs.getPropertyValue("--border").trim() || "GrayText";
  const accent = cs.getPropertyValue("--accent").trim() || "LinkText";
  const muted = cs.getPropertyValue("--muted").trim() || "GrayText";

  const dpr = Math.min(2, self.devicePixelRatio || 1);
  const cssW = canvas.clientWidth || canvas.width || 600;
  const cssH = canvas.clientHeight || canvas.height || 88;
  canvas.width = Math.round(cssW * dpr);
  canvas.height = Math.round(cssH * dpr);

  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, cssW, cssH);

  // Centerline
  ctx.strokeStyle = border;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(0, cssH / 2);
  ctx.lineTo(cssW, cssH / 2);
  ctx.stroke();

  if (!pcm || !pcm.length) return;

  const bars = Math.min(180, Math.max(24, Math.floor(cssW / 3.5)));
  const step = pcm.length / bars;
  const peaks = new Float32Array(bars);
  let maxPeak = 0;
  for (let b = 0; b < bars; b++) {
    const i0 = Math.floor(b * step);
    const i1 = Math.min(pcm.length, Math.max(i0 + 1, Math.floor((b + 1) * step)));
    let p = 0;
    for (let i = i0; i < i1; i++) {
      const a = Math.abs(pcm[i]);
      if (a > p) p = a;
    }
    peaks[b] = p;
    if (p > maxPeak) maxPeak = p;
  }

  const norm = maxPeak > 1e-4 ? 1 / maxPeak : 1;
  const barW = cssW / bars;
  const cutBar = Math.floor(bars * Math.max(0, Math.min(1, progress)));

  for (let b = 0; b < bars; b++) {
    const bh = Math.max(2, peaks[b] * norm * (cssH - 14));
    ctx.fillStyle = b <= cutBar && progress > 0 ? accent : (progress > 0 ? muted : accent);
    ctx.globalAlpha = b <= cutBar && progress > 0 ? 0.95 : (progress > 0 ? 0.45 : 0.85);
    ctx.fillRect(b * barW + 0.75, (cssH - bh) / 2, Math.max(1.5, barW - 1.5), bh);
  }
  ctx.globalAlpha = 1;
}
