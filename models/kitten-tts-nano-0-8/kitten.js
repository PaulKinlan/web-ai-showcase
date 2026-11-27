// Front-end controller for KittenTTS Nano 0.8 pages: manages lazy Web Worker lifecycle,
// guaranteed-safe dispose() rejection of in-flight promises, WAV Blob URL helpers, and
// design-token-aware 24 kHz Canvas 2D waveform rendering.

const WORKER_URL = "/web-ai-showcase/models/kitten-tts-nano-0-8/worker.js";

export class KittenEngine {
  constructor() {
    this.worker = null;
    this.ready = false;
    this.device = "wasm";
    this.meta = null;
    this.onProgress = null;
    this._loadWaiters = [];
    this._pending = new Map();
    this._id = 0;
  }

  _ensureWorker() {
    if (this.worker) return this.worker;
    const worker = new Worker(WORKER_URL, { type: "module" });
    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      const err = new Error(e?.message || "KittenTTS worker failed to start");
      this._failWorker(worker, err);
    });
    worker.addEventListener("messageerror", () => {
      this._failWorker(worker, new Error("KittenTTS worker message deserialization failed"));
    });
    this.worker = worker;
    return worker;
  }

  _failWorker(worker, err) {
    if (this.worker !== worker) return;
    this.worker = null;
    this.ready = false;
    try {
      worker.terminate();
    } catch {
      // Worker already terminated.
    }
    this._rejectAll(err);
  }

  _rejectAll(err) {
    this.ready = false;
    for (const w of this._loadWaiters) w.reject(err);
    this._loadWaiters = [];
    for (const [, p] of this._pending) p.reject(err);
    this._pending.clear();
  }

  _onMessage(msg) {
    if (!msg || typeof msg !== "object") return;
    if (msg.type === "progress") {
      this.onProgress?.(msg.p);
    } else if (msg.type === "ready") {
      this.ready = true;
      this.device = msg.device || "wasm";
      this.meta = {
        inputNames: msg.inputNames || [],
        outputNames: msg.outputNames || [],
        voiceKeys: msg.voiceKeys || [],
        speedPriors: msg.speedPriors || {},
        voiceAliases: msg.voiceAliases || {},
      };
      for (const w of this._loadWaiters) w.resolve(this);
      this._loadWaiters = [];
    } else if (msg.type === "result") {
      const p = this._pending.get(msg.id);
      if (p) {
        this._pending.delete(msg.id);
        p.resolve(msg);
      }
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "KittenTTS worker error");
      if (msg.id != null && this._pending.has(msg.id)) {
        this._pending.get(msg.id).reject(err);
        this._pending.delete(msg.id);
      } else {
        for (const w of this._loadWaiters) w.reject(err);
        this._loadWaiters = [];
      }
    }
  }

  /** Download/cache assets and initialise ORT + eSpeak-NG phonemizer in the Web Worker. */
  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) return Promise.resolve(this);
    const worker = this._ensureWorker();
    const shouldPost = this._loadWaiters.length === 0;
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (shouldPost) worker.postMessage({ type: "load" });
    });
  }

  /** Synthesize speech with one of the 8 named voices -> { pcm, wav, rate, durSec, ms, rtf, rms, peak, finite, inspection, device }. */
  synthesize(text, opts = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("KittenTTS engine is not loaded"));
    }
    const id = ++this._id;
    return new Promise((resolve, reject) => {
      this._pending.set(id, { resolve, reject });
      this.worker.postMessage({ type: "synthesize", id, text, opts });
    });
  }

  /** Synthesize speech using a custom weighted blend of 256-dim speaker style vectors. */
  synthesizeBlend(text, opts = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("KittenTTS engine is not loaded"));
    }
    const id = ++this._id;
    return new Promise((resolve, reject) => {
      this._pending.set(id, { resolve, reject });
      this.worker.postMessage({ type: "synthesizeBlend", id, text, opts });
    });
  }

  /**
   * Release ORT session, terminate the Web Worker, and reject all pending in-flight Promises
   * cleanly so UI controls never deadlock if disposed mid-synthesis.
   */
  dispose(reason = "KittenTTS engine disposed") {
    this.ready = false;
    const worker = this.worker;
    this.worker = null;
    if (worker) {
      try {
        worker.postMessage({ type: "dispose" });
      } catch {
        // Worker already closed.
      }
      worker.terminate();
    }
    this._rejectAll(new Error(reason));
  }
}

const MOONSHINE_WORKER_URL = "/web-ai-showcase/models/moonshine-asr/worker.js";

/**
 * Lifecycle-safe client for the shared Moonshine Base ASR worker (zero weight duplication,
 * zero edits to models/moonshine-asr/). Supports single-flight load(), error/messageerror
 * termination + fresh-worker Retry, cleanup on load failure, and dispose() promise rejection.
 */
export class MoonshineWorkerClient {
  constructor() {
    this.worker = null;
    this.ready = false;
    this.device = "wasm";
    this.onProgress = null;
    this._loadWaiters = [];
    this._pending = new Map();
    this._id = 0;
  }

  _ensureWorker() {
    if (this.worker) return this.worker;
    const worker = new Worker(MOONSHINE_WORKER_URL, { type: "module" });
    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(worker, e.data);
    });
    worker.addEventListener("error", (e) => {
      this._failWorker(worker, new Error(e?.message || "Moonshine ASR worker failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      this._failWorker(worker, new Error("Moonshine ASR worker message deserialization failed"));
    });
    this.worker = worker;
    return worker;
  }

  _failWorker(worker, err) {
    if (this.worker !== worker) return;
    this.worker = null;
    this.ready = false;
    try {
      worker.terminate();
    } catch {
      // Worker already terminated.
    }
    this._rejectAll(err);
  }

  _rejectAll(err) {
    this.ready = false;
    for (const w of this._loadWaiters) w.reject(err);
    this._loadWaiters = [];
    for (const [, p] of this._pending) p.reject(err);
    this._pending.clear();
  }

  _onMessage(worker, msg) {
    if (!msg || typeof msg !== "object") return;
    if (msg.type === "progress") {
      this.onProgress?.(msg.p);
    } else if (msg.type === "ready") {
      this.ready = true;
      this.device = msg.device || "wasm";
      for (const w of this._loadWaiters) w.resolve(this);
      this._loadWaiters = [];
    } else if (msg.type === "result") {
      const p = this._pending.get(msg.id);
      if (p) {
        this._pending.delete(msg.id);
        p.resolve(msg);
      }
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "Moonshine ASR worker error");
      if (msg.id != null && this._pending.has(msg.id)) {
        this._pending.get(msg.id).reject(err);
        this._pending.delete(msg.id);
      } else {
        // Load-phase failure: terminate & clear worker so Retry starts from a clean worker.
        this._failWorker(worker, err);
      }
    }
  }

  load(onProgress, device) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) return Promise.resolve(this);
    const worker = this._ensureWorker();
    const shouldPost = this._loadWaiters.length === 0;
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (shouldPost) worker.postMessage({ type: "load", device });
    });
  }

  transcribe(audio, audioDur) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Moonshine ASR worker is not loaded"));
    }
    const id = ++this._id;
    const copy = audio.slice();
    return new Promise((resolve, reject) => {
      this._pending.set(id, { resolve, reject });
      this.worker.postMessage({ type: "run", id, audio: copy, audioDur }, [copy.buffer]);
    });
  }

  dispose(reason = "Moonshine ASR worker disposed") {
    this.ready = false;
    const worker = this.worker;
    this.worker = null;
    if (worker) {
      try {
        worker.terminate();
      } catch {
        // Worker already terminated.
      }
    }
    this._rejectAll(new Error(reason));
  }
}

export function wavObjectUrl(wavBuffer) {
  return URL.createObjectURL(new Blob([wavBuffer], { type: "audio/wav" }));
}

export function escapeHTML(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => (
    { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]
  ));
}

/**
 * Draw a crisp, theme-aware symmetric waveform onto a Canvas 2D context using public/styles.css
 * tokens (--bg-raised, --border, --accent, --muted) — zero hardcoded hex literals.
 */
export function drawWaveform(canvas, pcm, { accentVar = "--accent" } = {}) {
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const cs = getComputedStyle(document.documentElement);
  const bg = cs.getPropertyValue("--bg-raised").trim() || "Canvas";
  const line = cs.getPropertyValue("--border").trim() || "GrayText";
  const accent = cs.getPropertyValue(accentVar).trim() || "Highlight";

  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, w, h);

  // Baseline
  ctx.strokeStyle = line;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(0, h / 2);
  ctx.lineTo(w, h / 2);
  ctx.stroke();

  if (!pcm || !pcm.length) return;
  const bars = Math.min(180, Math.max(24, Math.floor(w / 3.5)));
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
  ctx.fillStyle = accent;
  for (let b = 0; b < bars; b++) {
    const bh = Math.max(2, peaks[b] * norm * (h - 14));
    ctx.fillRect(b * barW + 0.75, (h - bh) / 2, Math.max(1.5, barW - 1.5), bh);
  }
}
