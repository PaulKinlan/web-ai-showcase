// Front-end helpers for the Music Genre Classification 5-route family.
// Provides lifecycle-safe Web Worker clients (GenreEngine + SnacStageClient with strict outbound
// FIFO serialization, coalesced load, worker-identity guards, error/messageerror + load-error
// teardown for fresh-worker Retry, and immediate-reject dispose), browser audio decoding/resampling,
// mic capture, theme-aware high-DPI Canvas 2D visualizers, XSS-safe DOM renderers (zero innerHTML),
// design-system-tokenized CSS (zero raw hex), and managed ObjectURL cleanup.

import {
  computeWaveformBins,
  GENRE_META,
  GENRE_ORDER,
  genreEmoji,
  genreHue,
  MODEL_SAMPLE_RATE,
  prettyGenreLabel,
  sliceAudioWindows,
} from "./genre-core.mjs";

const GENRE_WORKER_URL = new URL("./worker.js", import.meta.url);
const SNAC_WORKER_URL = new URL("../snac-24khz-audio-codec/worker.js", import.meta.url);
const TARGET_RATE = MODEL_SAMPLE_RATE;

// The 10 GTZAN genres -> an emoji + a stable accent hue, preserved for overview compatibility.
export const EMOJI = Object.freeze(
  Object.fromEntries(GENRE_ORDER.map((id) => [id, GENRE_META[id].emoji])),
);
export const HUE = Object.freeze(
  Object.fromEntries(GENRE_ORDER.map((id) => [id, GENRE_META[id].hue])),
);
export const emoji = (label) => genreEmoji(label);
export const hue = (label) => genreHue(label);
export const prettyLabel = (label) => prettyGenreLabel(label);

/** Yield to the browser between heavy main-thread steps (scheduler.yield with setTimeout fallback). */
export async function yieldToMain() {
  if (typeof globalThis.scheduler?.yield === "function") {
    await globalThis.scheduler.yield();
    return;
  }
  await new Promise((resolve) => setTimeout(resolve, 0));
}

/**
 * Lifecycle-safe client for models/music-genre-classification/worker.js (DistilHuBERT GTZAN, ~24 MB q8).
 * Enforces strict outbound FIFO serialization (<= 1 in-flight request), coalesced load(),
 * worker-identity guards, fatal error/messageerror + load-error teardown so Retry spawns a clean
 * worker, unmatched msg.id isolation, and immediate-reject dispose().
 */
export class GenreEngine {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this._loading = false;
    this.device = "wasm";
    this.onProgress = null;
    this._loadWaiters = [];
    this._pending = new Map();
    this._queue = [];
    this._inFlight = null;
    this._id = 0;
  }

  _ensureWorker() {
    if (this.worker) return this.worker;
    const worker = this._workerFactory
      ? this._workerFactory(GENRE_WORKER_URL)
      : new Worker(GENRE_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "Music genre worker failed to start or crashed"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("Music genre worker message deserialization failed"));
    });

    this.worker = worker;
    return worker;
  }

  _teardownWorker(err, { sendDispose = false } = {}) {
    this.ready = false;
    this._loading = false;
    const w = this.worker;
    this.worker = null;
    if (w) {
      if (sendDispose) {
        try {
          w.postMessage({ type: "dispose" });
        } catch { /* ignore */ }
      }
      try {
        w.terminate();
      } catch { /* ignore */ }
    }
    this._rejectAll(err);
  }

  _rejectAll(err) {
    const waiters = this._loadWaiters;
    this._loadWaiters = [];
    for (const w of waiters) w.reject(err);

    const pending = [...this._pending.values()];
    this._pending.clear();
    this._inFlight = null;
    for (const p of pending) p.reject(err);

    const queued = this._queue;
    this._queue = [];
    for (const q of queued) q.reject(err);
  }

  _pumpQueue() {
    if (this._inFlight != null || !this._queue.length || !this.worker || !this.ready) return;
    const job = this._queue.shift();
    this._inFlight = job.id;
    this._pending.set(job.id, job);
    if (job.transfer && job.transfer.length) {
      this.worker.postMessage(job.payload, job.transfer);
    } else {
      this.worker.postMessage(job.payload);
    }
  }

  _onMessage(msg) {
    if (!msg || typeof msg !== "object") return;
    if (msg.type === "progress") {
      this.onProgress?.(msg.p);
    } else if (msg.type === "ready") {
      this.ready = true;
      this._loading = false;
      this.device = msg.device || "wasm";
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      for (const w of waiters) w.resolve(this.device);
      this._pumpQueue();
    } else if (msg.type === "result") {
      if (msg.id != null) {
        const p = this._pending.get(msg.id);
        if (!p) return; // Unmatched/stale response id — ignore cleanly
        this._pending.delete(msg.id);
        if (this._inFlight === msg.id) this._inFlight = null;
        p.resolve(msg);
        this._pumpQueue();
      }
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "Music genre worker error");
      if (msg.id != null) {
        const p = this._pending.get(msg.id);
        if (!p) return; // Unmatched/stale error id — ignore cleanly
        this._pending.delete(msg.id);
        if (this._inFlight === msg.id) this._inFlight = null;
        p.reject(err);
        this._pumpQueue();
      } else if (!this.ready || this._loadWaiters.length > 0) {
        // Load-phase worker error: terminate & null worker so Retry spawns a clean fresh worker.
        this._teardownWorker(err);
      } else {
        const firstKey = this._pending.keys().next().value;
        if (firstKey != null) {
          const p = this._pending.get(firstKey);
          this._pending.delete(firstKey);
          if (this._inFlight === firstKey) this._inFlight = null;
          p.reject(err);
          this._pumpQueue();
        }
      }
    }
  }

  /** Coalesced worker load; safe to call concurrently and across dispose/retry cycles. */
  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) return Promise.resolve(this.device);
    const worker = this._ensureWorker();
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (this._loadWaiters.length === 1 && !this._loading) {
        this._loading = true;
        worker.postMessage({ type: "load" });
      }
    });
  }

  /** Classify a 16 kHz mono Float32Array -> { labels, ms, device, durationS } (strictly FIFO). */
  classify(audio, { topK = 10 } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Music genre model is not initialised yet."));
    }
    const copy = audio instanceof Float32Array ? audio.slice() : Float32Array.from(audio || []);
    const id = ++this._id;
    const payload = { type: "run", id, audio: copy, topK };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, transfer: [copy.buffer], resolve, reject });
      this._pumpQueue();
    });
  }

  /**
   * Classify overlapping sliding windows sequentially through the FIFO worker with cooperative
   * cancellation between windows so switching tracks or releasing memory never blocks or leaks.
   */
  async classifyWindows(
    pcm,
    {
      sampleRate = TARGET_RATE,
      windowSec = 3.0,
      hopSec = 1.5,
      maxWindows = 12,
      onWindowProgress = null,
      isCancelled = null,
    } = {},
  ) {
    const windows = sliceAudioWindows(pcm, { sampleRate, windowSec, hopSec, maxWindows });
    const results = [];
    for (let i = 0; i < windows.length; i++) {
      if (isCancelled?.()) return null;
      const w = windows[i];
      onWindowProgress?.(i + 1, windows.length, w);
      const res = await this.classify(w.pcm);
      if (isCancelled?.()) return null;
      results.push({
        index: w.index,
        startSec: w.startSec,
        endSec: w.endSec,
        durationSec: w.durationSec,
        rms: w.rms,
        labels: res.labels,
        ms: res.ms,
        device: res.device,
      });
    }
    return results;
  }

  /** Terminate the worker and immediately reject all load/in-flight/queued promises cleanly. */
  dispose(reason = "Music genre engine disposed") {
    this._teardownWorker(new Error(reason), { sendDispose: true });
  }
}

/**
 * Lifecycle-safe Stage 2 client reusing models/snac-24khz-audio-codec/worker.js
 * (onnx-community/snac_24khz-ONNX, ~80.3 MB fp32, zero weight duplication).
 * Enforces strict outbound FIFO serialization (<= 1 in-flight op across encode/decode/roundtrip),
 * coalesced load(), worker-identity guards, fatal error/messageerror + load-error teardown,
 * unmatched id isolation, and immediate-reject dispose().
 */
export class SnacStageClient {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this._loading = false;
    this.device = "wasm";
    this.dtype = "fp32";
    this.fallbackReason = null;
    this.meta = null;
    this.onProgress = null;
    this._loadWaiters = [];
    this._pending = new Map();
    this._queue = [];
    this._inFlight = null;
    this._id = 0;
  }

  _ensureWorker() {
    if (this.worker) return this.worker;
    const worker = this._workerFactory
      ? this._workerFactory(SNAC_WORKER_URL)
      : new Worker(SNAC_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "SNAC 24kHz codec worker failed to start or crashed"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("SNAC 24kHz codec worker message deserialization failed"));
    });

    this.worker = worker;
    return worker;
  }

  _teardownWorker(err, { sendDispose = false } = {}) {
    this.ready = false;
    this._loading = false;
    const w = this.worker;
    this.worker = null;
    if (w) {
      if (sendDispose) {
        try {
          w.postMessage({ type: "dispose" });
        } catch { /* ignore */ }
      }
      try {
        w.terminate();
      } catch { /* ignore */ }
    }
    this._rejectAll(err);
  }

  _rejectAll(err) {
    const waiters = this._loadWaiters;
    this._loadWaiters = [];
    for (const w of waiters) w.reject(err);

    const pending = [...this._pending.values()];
    this._pending.clear();
    this._inFlight = null;
    for (const p of pending) p.reject(err);

    const queued = this._queue;
    this._queue = [];
    for (const q of queued) q.reject(err);
  }

  _pumpQueue() {
    if (this._inFlight != null || !this._queue.length || !this.worker || !this.ready) return;
    const job = this._queue.shift();
    this._inFlight = job.id;
    this._pending.set(job.id, job);
    if (job.transfer && job.transfer.length) {
      this.worker.postMessage(job.payload, job.transfer);
    } else {
      this.worker.postMessage(job.payload);
    }
  }

  _onMessage(msg) {
    if (!msg || typeof msg !== "object") return;
    if (msg.type === "progress") {
      this.onProgress?.(msg.p);
    } else if (msg.type === "ready") {
      this.ready = true;
      this._loading = false;
      this.device = msg.device || "wasm";
      this.dtype = msg.dtype || "fp32";
      this.fallbackReason = msg.fallbackReason || null;
      this.meta = msg.meta || null;
      const info = {
        device: this.device,
        dtype: this.dtype,
        fallbackReason: this.fallbackReason,
        meta: this.meta,
      };
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      for (const w of waiters) w.resolve(info);
      this._pumpQueue();
    } else if (msg.type === "result") {
      if (msg.id != null) {
        const p = this._pending.get(msg.id);
        if (!p) return; // Unmatched/stale response id — ignore cleanly
        this._pending.delete(msg.id);
        if (this._inFlight === msg.id) this._inFlight = null;
        p.resolve(msg);
        this._pumpQueue();
      }
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "SNAC 24kHz codec worker error");
      if (msg.id != null) {
        const p = this._pending.get(msg.id);
        if (!p) return; // Unmatched/stale error id — ignore cleanly
        this._pending.delete(msg.id);
        if (this._inFlight === msg.id) this._inFlight = null;
        p.reject(err);
        this._pumpQueue();
      } else if (!this.ready || this._loadWaiters.length > 0) {
        this._teardownWorker(err);
      } else {
        const firstKey = this._pending.keys().next().value;
        if (firstKey != null) {
          const p = this._pending.get(firstKey);
          this._pending.delete(firstKey);
          if (this._inFlight === firstKey) this._inFlight = null;
          p.reject(err);
          this._pumpQueue();
        }
      }
    }
  }

  load(onProgress, { device = null } = {}) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) {
      return Promise.resolve({
        device: this.device,
        dtype: this.dtype,
        fallbackReason: this.fallbackReason,
        meta: this.meta,
      });
    }
    const worker = this._ensureWorker();
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (this._loadWaiters.length === 1 && !this._loading) {
        this._loading = true;
        worker.postMessage({ type: "load", device });
      }
    });
  }

  /** Encode 24 kHz mono PCM into 3 discrete SNAC token tiers (strictly FIFO). */
  encode(audio24k) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("SNAC 24kHz codec is not initialised yet."));
    }
    const copy = audio24k instanceof Float32Array ? audio24k.slice() : Float32Array.from(audio24k || []);
    const id = ++this._id;
    const payload = { type: "encode", id, audio: copy };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, transfer: [copy.buffer], resolve, reject });
      this._pumpQueue();
    });
  }

  /** Decode 3 discrete SNAC token tiers back to 24 kHz mono PCM + WAV (strictly FIFO). */
  decode(codes, targetSamples = null) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("SNAC 24kHz codec is not initialised yet."));
    }
    if (!Array.isArray(codes) || codes.length !== 3) {
      return Promise.reject(new Error("SNAC decode requires 3 codebook tier arrays."));
    }
    const c0 = Int32Array.from(codes[0]);
    const c1 = Int32Array.from(codes[1]);
    const c2 = Int32Array.from(codes[2]);
    const id = ++this._id;
    const payload = { type: "decode", id, codes: [c0, c1, c2], targetSamples };
    return new Promise((resolve, reject) => {
      this._queue.push({
        id,
        payload,
        transfer: [c0.buffer, c1.buffer, c2.buffer],
        resolve,
        reject,
      });
      this._pumpQueue();
    });
  }

  /** Full encode + decode round-trip of 24 kHz mono PCM through SNAC (strictly FIFO). */
  roundtrip(audio24k) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("SNAC 24kHz codec is not initialised yet."));
    }
    const copy = audio24k instanceof Float32Array ? audio24k.slice() : Float32Array.from(audio24k || []);
    const id = ++this._id;
    const payload = { type: "roundtrip", id, audio: copy };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, transfer: [copy.buffer], resolve, reject });
      this._pumpQueue();
    });
  }

  dispose(reason = "SNAC 24kHz codec worker disposed") {
    this._teardownWorker(new Error(reason), { sendDispose: true });
  }
}

// ── Browser Audio Decoding, Resampling & Microphone Capture ─────────────────────────────────────

let _audioCtx = null;
function audioCtx() {
  if (!_audioCtx) {
    const AC = globalThis.AudioContext || globalThis.webkitAudioContext;
    _audioCtx = new AC();
  }
  return _audioCtx;
}

/** Decode any browser-supported audio ArrayBuffer to a target-rate mono Float32Array. */
export async function decodeToMono(arrayBuffer, targetRate = TARGET_RATE) {
  const rate = Math.max(8000, Math.round(Number(targetRate) || TARGET_RATE));
  const decoded = await audioCtx().decodeAudioData(arrayBuffer.slice(0));
  const frames = Math.max(1, Math.ceil(decoded.duration * rate));
  const off = new OfflineAudioContext(1, frames, rate);
  const src = off.createBufferSource();
  src.buffer = decoded;
  src.connect(off.destination);
  src.start();
  const rendered = await off.startRendering();
  return { pcm: rendered.getChannelData(0), duration: decoded.duration, sampleRate: rate };
}

/** Decode any browser-supported audio ArrayBuffer to a 16 kHz mono Float32Array. */
export async function decodeToMono16k(arrayBuffer) {
  return decodeToMono(arrayBuffer, TARGET_RATE);
}

export async function urlToMono(url, targetRate = TARGET_RATE) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`HTTP ${res.status} fetching ${url}`);
  const buf = await res.arrayBuffer();
  return decodeToMono(buf, targetRate);
}

export async function urlToMono16k(url) {
  return urlToMono(url, TARGET_RATE);
}

export async function blobToMono(blob, targetRate = TARGET_RATE) {
  return decodeToMono(await blob.arrayBuffer(), targetRate);
}

export async function blobToMono16k(blob) {
  return blobToMono(blob, TARGET_RATE);
}

/** A tiny mic recorder: start() then stop() -> { blob, url }. Honest about missing mic support. */
export class MicRecorder {
  constructor() {
    this.rec = null;
    this.chunks = [];
    this.stream = null;
    this._startGen = 0;
  }
  static supported() {
    return !!(navigator.mediaDevices?.getUserMedia && globalThis.MediaRecorder);
  }
  async start() {
    const gen = ++this._startGen;
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    if (gen !== this._startGen) {
      stream?.getTracks?.().forEach((t) => t.stop());
      return;
    }
    this.stream = stream;
    this.chunks = [];
    this.rec = new MediaRecorder(this.stream);
    this.rec.addEventListener("dataavailable", (e) => {
      if (e.data.size) this.chunks.push(e.data);
    });
    this.rec.start();
  }
  stop() {
    return new Promise((resolve) => {
      if (!this.rec || this.rec.state === "inactive") {
        this.abort();
        resolve({ blob: new Blob(this.chunks, { type: "audio/webm" }), url: null });
        return;
      }
      this.rec.addEventListener(
        "stop",
        () => {
          const type = this.rec?.mimeType || "audio/webm";
          const blob = new Blob(this.chunks, { type });
          this.stream?.getTracks().forEach((t) => t.stop());
          this.stream = null;
          resolve({ blob, url: URL.createObjectURL(blob) });
        },
        { once: true },
      );
      this.rec.stop();
    });
  }
  abort() {
    this._startGen++;
    try {
      if (this.rec && this.rec.state !== "inactive") this.rec.stop();
    } catch { /* ignore */ }
    this.stream?.getTracks().forEach((t) => t.stop());
    this.stream = null;
    this.rec = null;
    this.chunks = [];
  }
}

export function escapeHTML(s) {
  return String(s).replace(/[&<>"']/g, (c) => (
    { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]
  ));
}

// ── Theme-Aware Canvas 2D Visualizers (Zero Raw Hex) ────────────────────────────────────────────

function readThemeToken(name, fallback = "currentColor") {
  if (typeof document === "undefined" || typeof getComputedStyle !== "function") return fallback;
  const val = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  return val || fallback;
}

/** Draw a mono waveform into a <canvas>, matching the design system's accent colour (zero raw hex). */
export function drawWaveform(canvas, pcm, { colorToken = "--accent", highlight = null } = {}) {
  if (!canvas) return;
  const accent = readThemeToken(colorToken, "CanvasText");
  const border = readThemeToken("--border", "GrayText");
  const dpr = globalThis.devicePixelRatio || 1;
  const w = Math.max(120, Math.round(canvas.clientWidth || 600));
  const h = Math.max(48, Math.round(canvas.clientHeight || 80));
  canvas.width = Math.round(w * dpr);
  canvas.height = Math.round(h * dpr);
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);

  // Subtle centerline
  const mid = h / 2;
  ctx.strokeStyle = border;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(0, mid);
  ctx.lineTo(w, mid);
  ctx.stroke();

  if (!pcm || !pcm.length) return;

  if (highlight && Number.isFinite(highlight.startFrac) && Number.isFinite(highlight.endFrac)) {
    const x0 = Math.max(0, Math.min(w, highlight.startFrac * w));
    const x1 = Math.max(x0, Math.min(w, highlight.endFrac * w));
    ctx.fillStyle = accent;
    ctx.globalAlpha = 0.14;
    ctx.fillRect(x0, 0, x1 - x0, h);
    ctx.globalAlpha = 1;
  }

  const bins = computeWaveformBins(pcm, w);
  ctx.strokeStyle = accent;
  ctx.lineWidth = 1;
  ctx.globalAlpha = 0.88;
  for (let x = 0; x < bins.length; x++) {
    const { min, max } = bins[x];
    ctx.beginPath();
    ctx.moveTo(x + 0.5, mid + min * mid * 0.92);
    ctx.lineTo(x + 0.5, mid + max * mid * 0.92);
    ctx.stroke();
  }
  ctx.globalAlpha = 1;
}

/** Draw clean (muted) vs transformed (accent) waveforms overlaid for side-by-side DSP inspection. */
export function drawComparisonWaveform(canvas, pcmBefore, pcmAfter) {
  if (!canvas) return;
  const muted = readThemeToken("--muted", "GrayText");
  const accent = readThemeToken("--accent", "CanvasText");
  const border = readThemeToken("--border", "GrayText");
  const dpr = globalThis.devicePixelRatio || 1;
  const w = Math.max(120, Math.round(canvas.clientWidth || 600));
  const h = Math.max(64, Math.round(canvas.clientHeight || 100));
  canvas.width = Math.round(w * dpr);
  canvas.height = Math.round(h * dpr);
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);

  const mid = h / 2;
  ctx.strokeStyle = border;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(0, mid);
  ctx.lineTo(w, mid);
  ctx.stroke();

  if (pcmBefore && pcmBefore.length) {
    const binsA = computeWaveformBins(pcmBefore, w);
    ctx.strokeStyle = muted;
    ctx.globalAlpha = 0.42;
    for (let x = 0; x < binsA.length; x++) {
      ctx.beginPath();
      ctx.moveTo(x + 0.5, mid + binsA[x].min * mid * 0.9);
      ctx.lineTo(x + 0.5, mid + binsA[x].max * mid * 0.9);
      ctx.stroke();
    }
  }
  if (pcmAfter && pcmAfter.length) {
    const binsB = computeWaveformBins(pcmAfter, w);
    ctx.strokeStyle = accent;
    ctx.globalAlpha = 0.88;
    for (let x = 0; x < binsB.length; x++) {
      ctx.beginPath();
      ctx.moveTo(x + 0.5, mid + binsB[x].min * mid * 0.9);
      ctx.lineTo(x + 0.5, mid + binsB[x].max * mid * 0.9);
      ctx.stroke();
    }
  }
  ctx.globalAlpha = 1;
}

/**
 * Draw a sliding-window temporal genre timeline on Canvas 2D (colored per winning genre hue,
 * bar height = top-1 probability, with legible time axis ticks and zero raw hex).
 */
export function drawTimelineChart(canvas, windows, { totalDurationSec = 0 } = {}) {
  if (!canvas) return;
  const muted = readThemeToken("--muted", "GrayText");
  const border = readThemeToken("--border", "GrayText");
  const ink = readThemeToken("--color", "CanvasText");
  const dpr = globalThis.devicePixelRatio || 1;
  const w = Math.max(180, Math.round(canvas.clientWidth || 600));
  const h = Math.max(96, Math.round(canvas.clientHeight || 128));
  canvas.width = Math.round(w * dpr);
  canvas.height = Math.round(h * dpr);
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);

  const padL = 8;
  const padR = 8;
  const padT = 16;
  const padB = 24;
  const chartW = Math.max(40, w - padL - padR);
  const chartH = Math.max(36, h - padT - padB);

  // Baseline + 50% gridline
  ctx.strokeStyle = border;
  ctx.lineWidth = 1;
  for (const frac of [0, 0.5, 1]) {
    const y = padT + chartH * (1 - frac);
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(padL + chartW, y);
    ctx.stroke();
  }

  const list = Array.isArray(windows) ? windows : [];
  if (!list.length) return;

  const isDark =
    typeof matchMedia === "function" && matchMedia("(prefers-color-scheme: dark)").matches;
  const gap = Math.min(6, Math.max(2, Math.floor(chartW / (list.length * 8))));
  const barW = Math.max(8, (chartW - gap * (list.length - 1)) / list.length);

  ctx.font = "11px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.textBaseline = "bottom";

  for (let i = 0; i < list.length; i++) {
    const item = list[i];
    const top = item.labels?.[0] || { label: "unknown", score: 0 };
    const score = Math.max(0, Math.min(1, Number(top.score) || 0));
    const x = padL + i * (barW + gap);
    const bh = Math.max(4, score * chartH);
    const y = padT + chartH - bh;
    const hDeg = genreHue(top.label);

    ctx.fillStyle = `hsl(${hDeg} ${isDark ? 72 : 66}% ${isDark ? 60 : 48}%)`;
    ctx.fillRect(x, y, barW, bh);

    // Compact label inside/above bar if space permits
    if (barW >= 34) {
      ctx.fillStyle = ink;
      ctx.textAlign = "center";
      ctx.fillText(`${Math.round(score * 100)}%`, x + barW / 2, Math.max(padT + 11, y - 2));
    }

    // Time tick under bar
    if (barW >= 36 || i === 0 || i === list.length - 1 || i % 2 === 0) {
      ctx.fillStyle = muted;
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      ctx.fillText(`${Number(item.startSec).toFixed(1)}s`, x + barW / 2, padT + chartH + 5);
      ctx.textBaseline = "bottom";
    }
  }

  if (totalDurationSec > 0 && list.length === 1) {
    ctx.fillStyle = muted;
    ctx.textAlign = "right";
    ctx.textBaseline = "top";
    ctx.fillText(`${totalDurationSec.toFixed(1)}s`, padL + chartW, padT + chartH + 5);
  }
}

// ── XSS-Safe DOM Renderers (Zero innerHTML) ─────────────────────────────────────────────────────

/** Render genre labels as accessible confidence bars (emoji + label + score), top first. */
export function renderGenreBars(container, labels, { maxItems = 10 } = {}) {
  const doc = container.ownerDocument || document;
  const list = (Array.isArray(labels) ? labels : []).slice(0, maxItems);
  container.replaceChildren(
    ...list.map(({ label, score }, i) => {
      const row = doc.createElement("div");
      row.className = "gen-row" + (i === 0 ? " top" : "");
      const pct = ((Number(score) || 0) * 100).toFixed(1);
      row.style.setProperty("--gen-hue", String(hue(label)));

      const name = doc.createElement("span");
      name.className = "gen-label";
      const em = doc.createElement("span");
      em.className = "gen-emoji";
      em.setAttribute("aria-hidden", "true");
      em.textContent = emoji(label);
      name.append(em, doc.createTextNode(prettyLabel(label)));

      const track = doc.createElement("span");
      track.className = "gen-track";
      const fill = doc.createElement("i");
      fill.style.width = `${Math.max(1.5, Math.min(100, (Number(score) || 0) * 100))}%`;
      track.append(fill);

      const val = doc.createElement("span");
      val.className = "gen-pct";
      val.textContent = `${pct}%`;

      row.append(name, track, val);
      return row;
    }),
  );
}

/**
 * Render before-vs-after 10-genre probability comparison bars with signed percentage-point deltas.
 * Pure DOM creation (zero innerHTML), accessible text readouts on every row.
 */
export function renderGenreDeltaBars(container, perGenreDeltas, { beforeTag = "Before", afterTag = "After" } = {}) {
  const doc = container.ownerDocument || document;
  const rows = Array.isArray(perGenreDeltas) ? perGenreDeltas : [];
  container.replaceChildren(
    ...rows.map((item) => {
      const row = doc.createElement("div");
      row.className = "gen-delta-row";
      row.style.setProperty("--gen-hue", String(hue(item.label)));

      const name = doc.createElement("span");
      name.className = "gen-label";
      const em = doc.createElement("span");
      em.className = "gen-emoji";
      em.setAttribute("aria-hidden", "true");
      em.textContent = emoji(item.label);
      name.append(em, doc.createTextNode(prettyLabel(item.label)));

      const tracks = doc.createElement("div");
      tracks.className = "gen-delta-tracks";

      const tBefore = doc.createElement("span");
      tBefore.className = "gen-track gen-track-before";
      tBefore.setAttribute("title", `${beforeTag}: ${(item.before * 100).toFixed(1)}%`);
      const fBefore = doc.createElement("i");
      fBefore.style.width = `${Math.max(1, Math.min(100, item.before * 100))}%`;
      tBefore.append(fBefore);

      const tAfter = doc.createElement("span");
      tAfter.className = "gen-track gen-track-after";
      tAfter.setAttribute("title", `${afterTag}: ${(item.after * 100).toFixed(1)}%`);
      const fAfter = doc.createElement("i");
      fAfter.style.width = `${Math.max(1, Math.min(100, item.after * 100))}%`;
      tAfter.append(fAfter);

      tracks.append(tBefore, tAfter);

      const nums = doc.createElement("span");
      nums.className = "gen-delta-num";
      const sign = item.deltaPp > 0 ? "+" : "";
      nums.textContent = `${(item.before * 100).toFixed(1)}% → ${(item.after * 100).toFixed(1)}% (${sign}${item.deltaPp.toFixed(1)} pp)`;
      if (item.deltaPp >= 4) nums.classList.add("is-gain");
      else if (item.deltaPp <= -4) nums.classList.add("is-drop");

      row.append(name, tracks, nums);
      return row;
    }),
  );
}

// ── Managed ObjectURL Helpers (Download & Audio Playback Cleanup) ───────────────────────────────

const pendingDownloads = new Set();
const managedAudioUrls = new Set();

export function triggerBlobDownload(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.append(a);
  a.click();
  a.remove();
  const entry = { url, timer: null };
  entry.timer = setTimeout(() => {
    pendingDownloads.delete(entry);
    try {
      URL.revokeObjectURL(url);
    } catch { /* ignore */ }
  }, 4000);
  pendingDownloads.add(entry);
  return url;
}

export function revokePendingDownloads() {
  for (const entry of pendingDownloads) {
    clearTimeout(entry.timer);
    try {
      URL.revokeObjectURL(entry.url);
    } catch { /* ignore */ }
  }
  pendingDownloads.clear();
}

export function createManagedAudioUrl(wavBuffer, mime = "audio/wav") {
  const blob = wavBuffer instanceof Blob ? wavBuffer : new Blob([wavBuffer], { type: mime });
  const url = URL.createObjectURL(blob);
  managedAudioUrls.add(url);
  return url;
}

export function revokeManagedAudioUrl(url) {
  if (!url) return;
  managedAudioUrls.delete(url);
  try {
    URL.revokeObjectURL(url);
  } catch { /* ignore */ }
}

export function revokeAllAudioUrls() {
  for (const url of managedAudioUrls) {
    try {
      URL.revokeObjectURL(url);
    } catch { /* ignore */ }
  }
  managedAudioUrls.clear();
}

// ── Shared Tokenized Stylesheet (Zero Raw Hex, >=44px Interactive Targets) ──────────────────────

export const GENRE_CSS = `
.model-loader button { min-block-size: 44px; }
.model-loader summary { display: inline-flex; align-items: center; min-block-size: 44px; }
.gen-drop { border: 2px dashed var(--border); border-radius: var(--radius); padding: 1.1rem; text-align: center;
  background: var(--bg-raised); transition: border-color .15s, background .15s; }
.gen-drop.drag { border-color: var(--accent); background: color-mix(in srgb, var(--accent) 10%, transparent); }
.gen-tools { display: flex; flex-wrap: wrap; gap: .55rem; align-items: center; justify-content: center; margin: .35rem 0; }
.gen-btn { font: inherit; font-size: .88rem; min-block-size: 44px; padding: .45rem .9rem; border-radius: var(--radius-sm);
  border: 1px solid var(--border); background: var(--bg-raised); color: var(--color); cursor: pointer; box-shadow: var(--shadow-sm); }
.gen-btn:hover, .gen-btn:focus-visible { border-color: var(--accent); color: var(--accent); background: var(--bg-raised); }
.gen-btn.recording { border-color: var(--bad); color: var(--bad); background: color-mix(in srgb, var(--bad) 10%, var(--bg-raised)); }
.gen-btn[disabled] { opacity: .5; cursor: not-allowed; box-shadow: none; }
.gen-samples { display: flex; flex-wrap: wrap; gap: .45rem; justify-content: center; margin-top: .5rem; }
.gen-chip { font: inherit; font-size: .82rem; min-block-size: 44px; padding: .35rem .8rem; border-radius: 999px;
  border: 1px solid var(--border); background: var(--bg-raised); color: var(--color); cursor: pointer; box-shadow: var(--shadow-sm); }
.gen-chip:hover, .gen-chip:focus-visible { border-color: var(--accent); color: var(--accent); background: var(--bg-raised); }
.gen-chip[aria-pressed="true"] { border-color: var(--accent); background: color-mix(in srgb, var(--accent) 12%, var(--bg-raised)); color: var(--accent); font-weight: 600; }
.gen-chip[disabled] { opacity: .5; cursor: not-allowed; box-shadow: none; }
#wave, .gen-wave { inline-size: 100%; block-size: 84px; display: block; margin: .6rem 0 .2rem;
  border: 1px solid var(--border); border-radius: var(--radius-sm); background: var(--bg-raised); }
.gen-verdict { font-size: 1.35rem; font-weight: 700; margin: .35rem 0 .65rem; min-block-size: 1.75rem;
  display: flex; flex-wrap: wrap; align-items: baseline; gap: .35rem; }
.gen-verdict .gen-emoji { font-size: 1.55rem; }
.gen-verdict-score { font-weight: 400; color: var(--muted); font-size: 1rem; font-family: var(--font-mono); }
.gen-bars { display: flex; flex-direction: column; gap: .35rem; max-inline-size: 36rem; }
.gen-row { display: grid; grid-template-columns: minmax(6.5rem, 8.5rem) 1fr 3.5rem; align-items: center; gap: .5rem; font-size: .86rem; }
.gen-row.top .gen-label { font-weight: 700; }
.gen-label { display: inline-flex; align-items: center; gap: .35rem; white-space: nowrap; min-inline-size: 0; }
.gen-emoji { font-size: 1rem; flex: none; }
.gen-track { block-size: 9px; border-radius: 5px; background: color-mix(in srgb, var(--color) 12%, transparent); overflow: hidden; display: block; }
.gen-track > i { display: block; block-size: 100%; border-radius: 5px; background: hsl(var(--gen-hue) 66% 48%); }
@media (prefers-color-scheme: dark) {
  .gen-track > i { background: hsl(var(--gen-hue) 74% 62%); }
}
.gen-pct { font-family: var(--font-mono); text-align: end; font-size: .78rem; color: var(--muted); }
.gen-row.top .gen-pct { color: var(--color); font-weight: 600; }
.gen-delta-row { display: grid; grid-template-columns: minmax(6rem, 7.8rem) 1fr minmax(9.5rem, auto); align-items: center; gap: .5rem .65rem; font-size: .84rem; padding: .28rem 0; border-bottom: 1px solid color-mix(in srgb, var(--border) 60%, transparent); }
.gen-delta-row:last-child { border-bottom: 0; }
.gen-delta-tracks { display: flex; flex-direction: column; gap: .2rem; min-inline-size: 4rem; }
.gen-track-before > i { background: var(--muted); opacity: .65; }
.gen-track-after > i { background: hsl(var(--gen-hue) 68% 48%); }
@media (prefers-color-scheme: dark) {
  .gen-track-after > i { background: hsl(var(--gen-hue) 76% 64%); }
}
.gen-delta-num { font-family: var(--font-mono); font-size: .74rem; color: var(--muted); text-align: end; white-space: nowrap; }
.gen-delta-num.is-gain { color: var(--good); font-weight: 600; }
.gen-delta-num.is-drop { color: var(--bad); font-weight: 600; }
@media (max-width: 560px) {
  .gen-delta-row { grid-template-columns: 1fr; gap: .25rem; }
  .gen-delta-num { text-align: start; white-space: normal; }
}
.readout { display: flex; flex-wrap: wrap; gap: .75rem 1.1rem; font-family: var(--font-mono);
  font-size: .8rem; color: var(--muted); margin-top: .7rem; }
.readout b { color: var(--color); font-weight: 600; }
.gen-status { font-family: var(--font-mono); font-size: .88rem; margin: .45rem 0; }
`;
