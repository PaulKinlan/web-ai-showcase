// Front-end helpers for the speech-separation pages: the worker handshake (with clean disposal),
// audio decode/resample/encode, microphone capture, and waveform drawing. All ConvTasNet inference
// lives in worker.js (off the main thread).

import { computeWaveformBins, encodeMonoWav, SR } from "./separation-core.mjs";

export { SR };

export class SeparationEngine {
  constructor() {
    this.worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
    this.ready = false;
    this.disposed = false;
    this._loadWaiters = [];
    this._pending = new Map();
    this._id = 0;
    this.onProgress = null;
    this.device = "wasm";

    const failAll = (err) => {
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      for (const w of waiters) w.reject(err);
      const pending = [...this._pending.values()];
      this._pending.clear();
      for (const p of pending) p.reject(err);
    };
    this._failAll = failAll;

    this.worker.addEventListener("message", (e) => this._onMessage(e.data));
    this.worker.addEventListener("error", (e) => {
      this.dispose(e.message || "Worker failed to start");
    });
    this.worker.addEventListener("messageerror", () => {
      this.dispose("Worker message deserialization failed");
    });
  }

  _onMessage(msg) {
    if (this.disposed) return;
    if (msg.type === "progress") {
      this.onProgress?.(msg.p);
    } else if (msg.type === "ready") {
      this.ready = true;
      this.device = msg.device;
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      for (const w of waiters) w.resolve(msg.device);
    } else if (msg.type === "result") {
      const p = this._pending.get(msg.id);
      if (p) {
        this._pending.delete(msg.id);
        p.resolve(msg);
      }
    } else if (msg.type === "error") {
      if (msg.id != null && this._pending.has(msg.id)) {
        const p = this._pending.get(msg.id);
        this._pending.delete(msg.id);
        p.reject(new Error(msg.message));
      } else {
        const err = new Error(msg.message);
        const waiters = this._loadWaiters;
        this._loadWaiters = [];
        for (const w of waiters) w.reject(err);
      }
    }
  }

  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.disposed || !this.worker) {
      return Promise.reject(new Error("SeparationEngine has been disposed"));
    }
    if (this.ready) return Promise.resolve(this.device);
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (this._loadWaiters.length === 1) {
        this.worker.postMessage({ type: "load" });
      }
    });
  }

  /** Separate a mono 16 kHz mixture → { s1, s2, sr, ms }. */
  separate(mix) {
    if (this.disposed || !this.worker) {
      return Promise.reject(new Error("SeparationEngine has been disposed"));
    }
    const id = ++this._id;
    const m = new Float32Array(mix);
    return new Promise((resolve, reject) => {
      this._pending.set(id, { resolve, reject });
      this.worker.postMessage({ type: "separate", id, mix: m }, [m.buffer]);
    });
  }

  /** Terminate the worker and reject all in-flight Promises cleanly so callers never deadlock. */
  dispose(reason = "Speech separation engine disposed") {
    if (this.disposed) return;
    this.disposed = true;
    this.ready = false;
    const w = this.worker;
    this.worker = null;
    try {
      w?.terminate();
    } catch { /* ignore */ }
    this._failAll(new Error(reason));
  }
}

/** Decode encoded audio (any browser-supported format) to mono Float32 at 16 kHz. */
export async function decodeTo16kMono(arrayBuffer) {
  const ctx = new OfflineAudioContext(1, 1, SR);
  const buf = await ctx.decodeAudioData(arrayBuffer.slice(0));
  if (buf.sampleRate === SR) {
    if (buf.numberOfChannels === 1) return buf.getChannelData(0).slice();
    const out = new Float32Array(buf.length);
    for (let c = 0; c < buf.numberOfChannels; c++) {
      const ch = buf.getChannelData(c);
      for (let i = 0; i < ch.length; i++) out[i] += ch[i] / buf.numberOfChannels;
    }
    return out;
  }
  const frames = Math.max(1, Math.round(buf.duration * SR));
  const resampleCtx = new OfflineAudioContext(1, frames, SR);
  const src = resampleCtx.createBufferSource();
  src.buffer = buf;
  src.connect(resampleCtx.destination);
  src.start();
  const rendered = await resampleCtx.startRendering();
  return rendered.getChannelData(0).slice();
}

/** Fetch an audio asset URL and decode it into a 16 kHz mono Float32Array. */
export async function fetchAudio16kMono(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`HTTP ${res.status} loading ${url}`);
  return decodeTo16kMono(await res.arrayBuffer());
}

/** Wrap raw WAV bytes (from encodeMonoWav / encodeStereoWav) in a playable/downloadable Blob. */
export function wavBytesToBlob(bytes) {
  return new Blob([bytes], { type: "audio/wav" });
}

/** Encode a mono Float32 clip to a 16-bit PCM WAV Blob (for <audio> playback / download). */
export function floatToWavBlob(samples, sr = SR) {
  return wavBytesToBlob(encodeMonoWav(samples, sr, { normalize: true, peak: 0.98 }));
}

/** Trigger a client-side file download from a Blob with clean URL revocation. */
export function triggerBlobDownload(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 4000);
}

/** Format seconds cleanly as M:SS.t (e.g. 0:04.5). */
export function fmtSec(sec) {
  if (!Number.isFinite(sec) || sec < 0) return "0:00.0";
  const mins = Math.floor(sec / 60);
  const rem = (sec - mins * 60).toFixed(1).padStart(4, "0");
  return `${mins}:${rem}`;
}

/** Explicit user-initiated microphone recorder with full track cleanup and honest capability checks. */
export class MicRecorder {
  constructor() {
    this.rec = null;
    this.stream = null;
    this.chunks = [];
    this.active = false;
  }

  static supported() {
    return typeof navigator !== "undefined" &&
      !!(navigator.mediaDevices?.getUserMedia && typeof MediaRecorder !== "undefined");
  }

  async start() {
    if (!MicRecorder.supported()) {
      throw new Error("Microphone recording is not supported in this browser.");
    }
    this.stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    this.chunks = [];
    try {
      this.rec = new MediaRecorder(this.stream);
      this.rec.addEventListener("dataavailable", (e) => {
        if (e.data && e.data.size > 0) this.chunks.push(e.data);
      });
      this.rec.start();
      this.active = true;
    } catch (err) {
      this.active = false;
      this._stopTracks();
      throw err;
    }
  }

  stop() {
    if (!this.rec || !this.active) {
      return Promise.reject(new Error("Recorder is not active."));
    }
    const rec = this.rec;
    return new Promise((resolve, reject) => {
      rec.addEventListener("stop", async () => {
        this.active = false;
        this._stopTracks();
        try {
          const type = rec.mimeType || "audio/webm";
          const blob = new Blob(this.chunks, { type });
          const samples = await decodeTo16kMono(await blob.arrayBuffer());
          resolve({ blob, samples });
        } catch (err) {
          reject(err);
        }
      }, { once: true });
      rec.addEventListener("error", (e) => {
        this.active = false;
        this._stopTracks();
        reject(e.error || new Error("Recording error"));
      }, { once: true });
      rec.stop();
    });
  }

  cancel() {
    this.active = false;
    try {
      if (this.rec && this.rec.state !== "inactive") this.rec.stop();
    } catch { /* ignore */ }
    this._stopTracks();
  }

  _stopTracks() {
    if (this.stream) {
      for (const track of this.stream.getTracks()) track.stop();
      this.stream = null;
    }
    this.rec = null;
  }
}

/** Draw a waveform of a mono clip onto a canvas. */
export function drawWave(canvas, samples, color = "#2bb59a") {
  const ctx = canvas.getContext("2d");
  const W = canvas.width;
  const H = canvas.height;
  const mid = H / 2;
  ctx.clearRect(0, 0, W, H);
  if (!samples || !samples.length) return;
  const bins = computeWaveformBins(samples, W);
  ctx.strokeStyle = color;
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (let x = 0; x < bins.length; x++) {
    ctx.moveTo(x + 0.5, mid + bins[x].min * mid);
    ctx.lineTo(x + 0.5, mid + bins[x].max * mid);
  }
  ctx.stroke();
}

/** Draw two precomputed waveform bin arrays with zero per-frame allocations or style reads. */
export function drawWaveDualFromBins(
  canvas,
  bins1,
  bins2,
  { color1, color2, playhead = null, guideColor, playheadColor, width = null, height = null } = {},
) {
  const dpr = self.devicePixelRatio || 1;
  const w = Math.max(120, Math.round(width || canvas.clientWidth || canvas.width || 640));
  const h = Math.max(64, Math.round(height || canvas.clientHeight || canvas.height || 120));
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }

  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);

  const mid = h / 2;
  ctx.strokeStyle = guideColor;
  ctx.globalAlpha = 0.35;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(0, mid);
  ctx.lineTo(w, mid);
  ctx.stroke();

  const paintBins = (bins, color, alpha) => {
    if (!bins || !bins.length) return;
    const scaleX = w / bins.length;
    ctx.strokeStyle = color;
    ctx.globalAlpha = alpha;
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    for (let i = 0; i < bins.length; i++) {
      const x = i * scaleX + 0.5;
      const yMin = mid + bins[i].min * (mid * 0.88);
      const yMax = mid + bins[i].max * (mid * 0.88);
      ctx.moveTo(x, yMin);
      ctx.lineTo(x, yMax);
    }
    ctx.stroke();
  };

  paintBins(bins1, color1, 0.72);
  paintBins(bins2, color2, 0.65);
  ctx.globalAlpha = 1;

  if (playhead != null && Number.isFinite(playhead)) {
    const px = Math.max(1, Math.min(w - 1, playhead * w));
    ctx.strokeStyle = playheadColor;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(px, 0);
    ctx.lineTo(px, h);
    ctx.stroke();
  }
}

/** Draw two overlapping speaker waveforms in distinct colors with an optional 0..1 playhead line. */
export function drawWaveDual(
  canvas,
  s1,
  s2,
  { color1, color2, playhead = null, guideColor, playheadColor } = {},
) {
  const cs = getComputedStyle(document.documentElement);
  const w = Math.max(120, Math.round(canvas.clientWidth || canvas.width || 640));
  const h = Math.max(64, Math.round(canvas.clientHeight || canvas.height || 120));
  drawWaveDualFromBins(
    canvas,
    s1 && s1.length ? computeWaveformBins(s1, w) : null,
    s2 && s2.length ? computeWaveformBins(s2, w) : null,
    {
      color1: color1 || cs.getPropertyValue("--accent").trim(),
      color2: color2 || cs.getPropertyValue("--good").trim(),
      guideColor: guideColor || cs.getPropertyValue("--border-strong").trim(),
      playheadColor: playheadColor || cs.getPropertyValue("--color").trim(),
      playhead,
      width: w,
      height: h,
    },
  );
}

export const SEP_CSS = `
  .sep-block { margin: 0.8rem 0; min-inline-size: 0; }
  .sep-block h4 { margin: 0 0 0.3rem; font-size: 0.95rem; }
  .sep-row { display: flex; flex-wrap: wrap; gap: 0.8rem; align-items: safe center; min-inline-size: 0; }
  .sep-wave { inline-size: 100%; max-inline-size: 100%; block-size: 64px; background: var(--bg-secondary); border: 1px solid var(--border); border-radius: 8px; display: block; }
  .sep-block audio { inline-size: 100%; max-inline-size: 100%; }
  .sep-out { display: flex; flex-wrap: wrap; gap: 1rem; }
  .sep-out > div { flex: 1 1 15rem; min-inline-size: 0; }
  .sep-dropzone { border: 2px dashed var(--border-strong); border-radius: 10px; padding: 0.9rem; margin-block: 0.6rem; font-size: 0.9rem; min-inline-size: 0; overflow-wrap: anywhere; }
  .sep-dropzone label { display: block; margin-block-end: 0.5rem; }
  .sep-dropzone input { inline-size: 100%; max-inline-size: 100%; min-block-size: 44px; }
  .sep-dropzone.is-dragging { border-color: var(--accent); background: var(--bg-secondary); }
  #separateBtn, .model-loader button { min-block-size: 44px; }
  .model-loader summary { display: inline-flex; align-items: center; min-block-size: 44px; }
  .sep-status { font-family: var(--font-mono, monospace); font-size: 0.9rem; margin: 0.6rem 0; }
  .sep-status.err { color: var(--bad); }
`;
