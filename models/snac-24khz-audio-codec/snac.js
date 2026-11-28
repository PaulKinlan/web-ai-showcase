// Front-end controller for SNAC 24kHz Neural Audio Codec pages:
//   - SnacEngine & MoonshineStageClient (strict FIFO outbound queues, worker-identity guards,
//     error/messageerror/load-error teardown for fresh-worker Retry, coalesced load(), immediate-reject dispose())
//   - Client-side 24 kHz audio decode/resample + synthesized signals + safe MicRecorder
//   - Theme-aware high-DPI Canvas 2D waveform & 3-tier multi-scale token-map visualizers (zero raw hex)
//   - Tracked Blob download URL cleanup via revokePendingDownloads() on pagehide.

import {
  CODEBOOK_SIZE,
  computeWaveformBins,
  encodeMonoWav,
  normalizeCodeTiers,
  REFERENCE_CLIPS,
  SAMPLE_RATE,
  synthTestSignal,
  TIERS,
} from "./snac-core.mjs";

const SNAC_WORKER_URL = new URL("./worker.js", import.meta.url);
const MOONSHINE_WORKER_URL = new URL("../moonshine-asr/worker.js", import.meta.url);

export const CLIP_URLS = Object.freeze({
  jfk: new URL("../whisper-speech-to-text/jfk.wav", import.meta.url).href,
  libri: new URL("../whisper-speech-to-text/libri-61-70968-0000-16k-mono.wav", import.meta.url).href,
});

export class SnacEngine {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this._loading = false;
    this._loadWaiters = [];
    this._pending = new Map();
    this._queue = [];
    this._inFlight = null;
    this._id = 0;
    this.onProgress = null;
    this.device = "wasm";
    this.dtype = "fp32";
    this.fallbackReason = null;
    this.meta = null;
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
      onFatal(new Error(e?.message || "SNAC 24kHz worker failed to start or crashed"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("SNAC 24kHz worker message deserialization failed"));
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
        } catch {
          // Worker already closed.
        }
      }
      try {
        w.terminate();
      } catch {
        // Worker already terminated.
      }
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
        if (!p) return;
        this._pending.delete(msg.id);
        if (this._inFlight === msg.id) this._inFlight = null;
        p.resolve(msg);
        this._pumpQueue();
      } else {
        const firstKey = this._pending.keys().next().value;
        if (firstKey != null) {
          const p = this._pending.get(firstKey);
          this._pending.delete(firstKey);
          if (this._inFlight === firstKey) this._inFlight = null;
          p.resolve(msg);
          this._pumpQueue();
        }
      }
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "SNAC 24kHz worker error");
      if (msg.id != null) {
        const p = this._pending.get(msg.id);
        if (!p) return;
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

  /** Coalesced single-flight worker load; safe across concurrent calls and Retry recovery. */
  load(onProgress, preferredDevice = null) {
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
        worker.postMessage({ type: "load", device: preferredDevice });
      }
    });
  }

  /** Encode 24 kHz mono Float32Array PCM -> 3-tier discrete token arrays (FIFO-serialized). */
  encode(audio) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("SNAC 24kHz model is not initialised yet."));
    }
    const copy = audio instanceof Float32Array ? audio.slice() : Float32Array.from(audio || []);
    const id = ++this._id;
    return new Promise((resolve, reject) => {
      this._queue.push({
        id,
        payload: { type: "encode", id, audio: copy },
        transfer: [copy.buffer],
        resolve,
        reject,
      });
      this._pumpQueue();
    });
  }

  /** Decode 3-tier integer codebooks [coarse, mid, fine] -> 24 kHz mono PCM + WAV (FIFO-serialized). */
  decode(codes, { targetSamples = null } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("SNAC 24kHz model is not initialised yet."));
    }
    let norm;
    try {
      norm = normalizeCodeTiers(codes);
    } catch (err) {
      return Promise.reject(err);
    }
    const id = ++this._id;
    return new Promise((resolve, reject) => {
      this._queue.push({
        id,
        payload: { type: "decode", id, codes: norm, targetSamples },
        transfer: [norm[0].buffer, norm[1].buffer, norm[2].buffer],
        resolve,
        reject,
      });
      this._pumpQueue();
    });
  }

  /** Full encode + decode roundtrip with SNR, residual waveform, WAVs, and bitrate telemetry. */
  roundtrip(audio) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("SNAC 24kHz model is not initialised yet."));
    }
    const copy = audio instanceof Float32Array ? audio.slice() : Float32Array.from(audio || []);
    const id = ++this._id;
    return new Promise((resolve, reject) => {
      this._queue.push({
        id,
        payload: { type: "roundtrip", id, audio: copy },
        transfer: [copy.buffer],
        resolve,
        reject,
      });
      this._pumpQueue();
    });
  }

  /** Terminate the worker and immediately reject all queued & in-flight promises cleanly. */
  dispose(reason = "SNAC 24kHz engine disposed") {
    this._teardownWorker(new Error(reason), { sendDispose: true });
  }
}

/**
 * Lifecycle-safe Stage 2 client reusing models/moonshine-asr/worker.js (Moonshine Base ASR,
 * ~68 MB q8, zero weight duplication). Enforces strict FIFO outbound serialization (<= 1 in-flight
 * request per worker), worker-identity guards, error/messageerror + load-error worker teardown
 * for fresh-worker Retry, coalesced load(), and immediate-reject dispose().
 */
export class MoonshineStageClient {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this._loading = false;
    this._loadWaiters = [];
    this._pending = new Map();
    this._queue = [];
    this._inFlight = null;
    this._id = 0;
    this.onProgress = null;
    this.device = "wasm";
  }

  _ensureWorker() {
    if (this.worker) return this.worker;
    const worker = this._workerFactory
      ? this._workerFactory(MOONSHINE_WORKER_URL)
      : new Worker(MOONSHINE_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "Moonshine ASR worker failed to start or crashed"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("Moonshine ASR worker message deserialization failed"));
    });

    this.worker = worker;
    return worker;
  }

  _teardownWorker(err) {
    this.ready = false;
    this._loading = false;
    const w = this.worker;
    this.worker = null;
    if (w) {
      try {
        w.terminate();
      } catch {
        // Worker already terminated.
      }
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
        if (!p) return;
        this._pending.delete(msg.id);
        if (this._inFlight === msg.id) this._inFlight = null;
        p.resolve(msg);
        this._pumpQueue();
      }
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "Moonshine ASR worker error");
      if (msg.id != null) {
        const p = this._pending.get(msg.id);
        if (!p) return;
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

  load(onProgress, device) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) return Promise.resolve(this.device);
    const worker = this._ensureWorker();
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (this._loadWaiters.length === 1 && !this._loading) {
        this._loading = true;
        worker.postMessage({ type: "load", device });
      }
    });
  }

  /** Transcribe a 16 kHz mono Float32Array clip via moonshine-asr/worker.js (FIFO-serialized). */
  transcribe(audio16k, audioDur) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Moonshine Base ASR worker is not initialised yet."));
    }
    const copy = audio16k instanceof Float32Array ? audio16k.slice() : Float32Array.from(audio16k || []);
    const dur = Number.isFinite(Number(audioDur)) && Number(audioDur) > 0
      ? Number(audioDur)
      : copy.length / 16000;
    const id = ++this._id;
    return new Promise((resolve, reject) => {
      this._queue.push({
        id,
        payload: { type: "run", id, audio: copy, audioDur: dur },
        transfer: [copy.buffer],
        resolve,
        reject,
      });
      this._pumpQueue();
    });
  }

  dispose(reason = "Moonshine Base ASR worker disposed") {
    this._teardownWorker(new Error(reason));
  }
}

// ── Audio decode / fetch / resample to 24 kHz mono ──────────────────────────

const decodedClipCache = new Map();

/** Decode any browser-supported audio buffer and resample client-side to 24,000 Hz mono Float32. */
export async function decodeTo24kMono(arrayBuffer, { maxSeconds = 12 } = {}) {
  const probeCtx = new OfflineAudioContext(1, 1, SAMPLE_RATE);
  const decoded = await probeCtx.decodeAudioData(arrayBuffer.slice(0));
  const fullDur = decoded.duration;
  const maxSec = Math.max(0.5, Number(maxSeconds) || 12);
  const targetDur = Math.min(fullDur, maxSec);
  const trimmed = fullDur > maxSec + 0.05;
  const targetFrames = Math.max(1, Math.round(targetDur * SAMPLE_RATE));

  const renderCtx = new OfflineAudioContext(1, targetFrames, SAMPLE_RATE);
  const src = renderCtx.createBufferSource();
  src.buffer = decoded;
  src.connect(renderCtx.destination);
  src.start(0);
  const rendered = await renderCtx.startRendering();
  const pcm = new Float32Array(rendered.getChannelData(0));

  return {
    pcm,
    sampleRate: SAMPLE_RATE,
    durationSec: pcm.length / SAMPLE_RATE,
    sourceSampleRate: decoded.sampleRate,
    trimmed,
    originalDurationSec: fullDur,
  };
}

/** Load one of the built-in rights-cleared repo clips or synthesize a 24 kHz test waveform. */
export async function fetchClip24kMono(clipId, { maxSeconds = 12 } = {}) {
  const meta = REFERENCE_CLIPS.find((c) => c.id === clipId) || REFERENCE_CLIPS[0];
  if (meta.kind === "synth") {
    const pcm = synthTestSignal(meta.synthKind, { durationSec: 2.5, sampleRate: SAMPLE_RATE });
    return {
      ...meta,
      pcm,
      sampleRate: SAMPLE_RATE,
      durationSec: pcm.length / SAMPLE_RATE,
      sourceSampleRate: SAMPLE_RATE,
      trimmed: false,
    };
  }
  const cacheKey = `${meta.id}::${maxSeconds}`;
  if (decodedClipCache.has(cacheKey)) {
    const hit = decodedClipCache.get(cacheKey);
    return { ...hit, pcm: hit.pcm.slice() };
  }
  const url = CLIP_URLS[meta.id];
  if (!url) throw new Error(`Unknown clip id "${clipId}"`);
  const res = await fetch(url);
  if (!res.ok) throw new Error(`HTTP ${res.status} fetching ${meta.name}`);
  const decoded = await decodeTo24kMono(await res.arrayBuffer(), { maxSeconds });
  const entry = { ...meta, ...decoded };
  decodedClipCache.set(cacheKey, entry);
  return { ...entry, pcm: entry.pcm.slice() };
}

/** Explicit user-initiated microphone recorder with full track cleanup and honest capability checks. */
export class MicRecorder {
  constructor() {
    this.rec = null;
    this.stream = null;
    this.chunks = [];
    this.active = false;
    this.starting = false;
    this._startGen = 0;
  }

  static supported() {
    return typeof navigator !== "undefined" &&
      Boolean(navigator.mediaDevices?.getUserMedia && typeof MediaRecorder !== "undefined");
  }

  async start() {
    if (!MicRecorder.supported()) {
      throw new Error("Microphone recording is not supported in this browser.");
    }
    if (this.active || this.starting) {
      throw new Error("Microphone capture is already starting or active.");
    }
    this.starting = true;
    const gen = ++this._startGen;
    let acquired = null;
    try {
      try {
        acquired = await navigator.mediaDevices.getUserMedia({ audio: true });
      } catch (err) {
        if (err?.name === "NotAllowedError" || err?.name === "PermissionDeniedError") {
          throw new Error("Microphone permission was denied. Allow mic access or upload/choose a preset clip.");
        }
        if (err?.name === "NotFoundError") {
          throw new Error("No microphone input device was found on this system.");
        }
        throw new Error(`Could not open microphone: ${err?.message || err}`);
      }

      if (gen !== this._startGen) {
        for (const track of acquired.getTracks?.() || []) track.stop();
        throw new Error("Microphone recording start was cancelled.");
      }

      this.stream = acquired;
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
    } finally {
      if (gen === this._startGen) {
        this.starting = false;
      }
    }
  }

  stop({ maxSeconds = 12 } = {}) {
    if (!this.rec || !this.active) {
      return Promise.reject(new Error("Recorder is not active."));
    }
    const rec = this.rec;
    return new Promise((resolve, reject) => {
      rec.addEventListener(
        "stop",
        async () => {
          this.active = false;
          this._stopTracks();
          try {
            const type = rec.mimeType || "audio/webm";
            const blob = new Blob(this.chunks, { type });
            const decoded = await decodeTo24kMono(await blob.arrayBuffer(), { maxSeconds });
            resolve({ blob, ...decoded });
          } catch (err) {
            reject(err);
          }
        },
        { once: true },
      );
      rec.addEventListener(
        "error",
        (e) => {
          this.active = false;
          this._stopTracks();
          reject(e.error || new Error("Microphone recording error"));
        },
        { once: true },
      );
      rec.stop();
    });
  }

  cancel() {
    this._startGen += 1;
    this.starting = false;
    this.active = false;
    try {
      if (this.rec && this.rec.state !== "inactive") this.rec.stop();
    } catch {
      // Ignore recorder cancel errors.
    }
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

export function wavObjectUrl(wavBuffer) {
  return URL.createObjectURL(new Blob([wavBuffer], { type: "audio/wav" }));
}

export function pcmToWavUrl(pcm, sr = SAMPLE_RATE) {
  return wavObjectUrl(encodeMonoWav(pcm, sr, { normalize: false }));
}

const pendingDownloads = new Set();

/** Trigger a client-side file download from a Blob with tracked URL revocation. */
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
    } catch {
      // Ignore revocation errors.
    }
  }, 4000);
  pendingDownloads.add(entry);
  return url;
}

/** Immediately revoke any pending Blob download ObjectURLs (invoke on pagehide). */
export function revokePendingDownloads() {
  for (const entry of pendingDownloads) {
    clearTimeout(entry.timer);
    try {
      URL.revokeObjectURL(entry.url);
    } catch {
      // Ignore revocation errors.
    }
  }
  pendingDownloads.clear();
}

// ── Theme-aware high-DPI Canvas 2D Visualizers (zero raw hex literals) ───────

function getThemeColors() {
  const cs = getComputedStyle(document.documentElement);
  const read = (v, fb) => cs.getPropertyValue(v).trim() || fb;
  return {
    bg: read("--bg-raised", "Canvas"),
    bgSub: read("--bg-secondary", "Canvas"),
    border: read("--border", "GrayText"),
    borderStrong: read("--border-strong", "GrayText"),
    ink: read("--color", "CanvasText"),
    muted: read("--muted", "GrayText"),
    accent: read("--accent", "Highlight"),
    good: read("--good", "Highlight"),
    warn: read("--warn", "Highlight"),
    bad: read("--bad", "Highlight"),
    fontMono: read("--font-mono", "monospace"),
  };
}

function sizeCanvasHiDpi(canvas, fallbackW = 720, fallbackH = 96) {
  const dpr = Math.min(2, self.devicePixelRatio || 1);
  const w = Math.max(160, Math.round(canvas.clientWidth || canvas.width || fallbackW));
  const h = Math.max(48, Math.round(canvas.clientHeight || canvas.height || fallbackH));
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}

/** Draw a crisp symmetric 24 kHz waveform using live public/styles.css design tokens. */
export function drawWaveform(canvas, pcm, { colorVar = "--accent" } = {}) {
  if (!canvas) return;
  const theme = getThemeColors();
  const { ctx, w, h } = sizeCanvasHiDpi(canvas, 720, 72);
  const cs = getComputedStyle(document.documentElement);
  const stroke = cs.getPropertyValue(colorVar).trim() || theme.accent;

  ctx.fillStyle = theme.bg;
  ctx.fillRect(0, 0, w, h);

  const mid = h / 2;
  ctx.strokeStyle = theme.border;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(0, mid);
  ctx.lineTo(w, mid);
  ctx.stroke();

  if (!pcm || !pcm.length) return;

  const numBins = Math.min(280, Math.max(32, Math.floor(w / 2.5)));
  const bins = computeWaveformBins(pcm, numBins);
  let maxPeak = 0;
  for (const b of bins) {
    const p = Math.max(Math.abs(b.min), Math.abs(b.max));
    if (p > maxPeak) maxPeak = p;
  }
  const norm = maxPeak > 1e-4 ? 1 / maxPeak : 1;
  const barW = w / numBins;
  ctx.fillStyle = stroke;
  for (let i = 0; i < numBins; i++) {
    const amp = Math.max(Math.abs(bins[i].min), Math.abs(bins[i].max)) * norm;
    const bh = Math.max(2, amp * (h - 12));
    ctx.fillRect(i * barW + 0.5, (h - bh) / 2, Math.max(1.25, barW - 1), bh);
  }
}

/**
 * Draw all 3 hierarchical SNAC codebook tracks (Tier 0 12Hz Coarse, Tier 1 24Hz Mid, Tier 2 48Hz Fine)
 * as a high-DPI multi-scale piano-roll / token ribbon on Canvas 2D.
 */
export function drawTokenMap(
  canvas,
  codes,
  { activeTiers = [true, true, true], droppedMask = null, sourceMap = null } = {},
) {
  if (!canvas) return;
  const theme = getThemeColors();
  const { ctx, w, h } = sizeCanvasHiDpi(canvas, 760, 210);

  ctx.fillStyle = theme.bg;
  ctx.fillRect(0, 0, w, h);

  const labelW = w < 440 ? 78 : 118;
  const padY = 10;
  const padRight = 10;
  const trackGap = 8;
  const plotW = Math.max(60, w - labelW - padRight);
  const trackH = Math.max(30, (h - padY * 2 - trackGap * 2) / 3);
  const tierColors = [theme.accent, theme.good, theme.warn];

  for (let t = 0; t < 3; t++) {
    const y0 = padY + t * (trackH + trackGap);
    const isActive = activeTiers[t] !== false;

    // Track background
    ctx.fillStyle = theme.bgSub;
    ctx.fillRect(labelW, y0, plotW, trackH);
    ctx.strokeStyle = theme.border;
    ctx.lineWidth = 1;
    ctx.strokeRect(labelW + 0.5, y0 + 0.5, plotW - 1, trackH - 1);

    // Left track label
    ctx.fillStyle = isActive ? theme.ink : theme.muted;
    ctx.font = `600 ${w < 440 ? 10 : 11}px ${theme.fontMono}`;
    ctx.textBaseline = "middle";
    ctx.fillText(
      w < 440 ? `T${t} ${TIERS[t].labelHz}` : `T${t} ${TIERS[t].key.toUpperCase()} (${TIERS[t].labelHz})`,
      6,
      y0 + trackH * 0.38,
    );
    ctx.fillStyle = theme.muted;
    ctx.font = `400 ${w < 440 ? 9 : 10}px ${theme.fontMono}`;
    const count = codes?.[t]?.length || 0;
    ctx.fillText(isActive ? `${count} tok` : "MUTED", 6, y0 + trackH * 0.72);

    if (!codes || !codes[t] || !codes[t].length) continue;

    const arr = codes[t];
    const n = arr.length;
    const cellW = plotW / n;
    const mult = 1 << t;

    for (let i = 0; i < n; i++) {
      const code = arr[i];
      const frac = Math.max(0, Math.min(1, code / (CODEBOOK_SIZE - 1)));
      const x = labelW + i * cellW;
      const drawW = Math.max(1.2, cellW - (cellW > 3 ? 0.8 : 0));
      const frameIdx = Math.floor(i / mult);
      const isDropped = Boolean(droppedMask && droppedMask[frameIdx]);

      if (isDropped) {
        ctx.fillStyle = theme.bad;
        ctx.globalAlpha = 0.28;
        ctx.fillRect(x, y0 + 1, drawW, trackH - 2);
        ctx.globalAlpha = 0.9;
        ctx.fillRect(x, y0 + trackH - 4, drawW, 3);
        continue;
      }

      if (!isActive) {
        ctx.fillStyle = theme.borderStrong;
        ctx.globalAlpha = 0.24;
        ctx.fillRect(x, y0 + trackH * 0.45, drawW, trackH * 0.14);
        continue;
      }

      let baseColor = tierColors[t];
      if (sourceMap && sourceMap[t]) {
        baseColor = sourceMap[t][i] === 1 ? theme.warn : theme.accent;
      }

      // Soft column backdrop scaled by normalized codebook index + crisp piano-roll pip
      ctx.fillStyle = baseColor;
      ctx.globalAlpha = 0.14 + frac * 0.22;
      ctx.fillRect(x, y0 + 1, drawW, trackH - 2);

      const pipH = Math.max(4, Math.min(8, trackH * 0.22));
      const pipY = y0 + 2 + (1 - frac) * (trackH - pipH - 4);
      ctx.globalAlpha = 0.92;
      ctx.fillRect(x, pipY, drawW, pipH);
    }
    ctx.globalAlpha = 1;
  }
}

export const SNAC_CSS = `
  .model-loader button,
  .model-loader summary,
  main button,
  main .button,
  main select,
  main input,
  main summary {
    min-block-size: 44px;
  }
  .model-loader summary {
    display: inline-flex;
    align-items: center;
  }
  .sn-bar {
    display: flex;
    flex-wrap: wrap;
    gap: 0.55rem 0.75rem;
    align-items: center;
    margin: 0.65rem 0;
    min-inline-size: 0;
  }
  .sn-bar label {
    display: inline-flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.45rem;
    font-family: var(--font-mono);
    font-size: 0.8rem;
    color: var(--muted);
    min-block-size: 44px;
  }
  .sn-chips {
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
    margin: 0.55rem 0;
  }
  .sn-chip {
    min-block-size: 44px;
    padding: 0.45rem 0.85rem;
    border-radius: var(--radius-sm);
    border: 1px solid var(--border);
    background: var(--bg-raised);
    color: var(--color);
    font-size: 0.86rem;
    font-weight: 500;
    box-shadow: var(--shadow-sm);
  }
  .sn-chip:hover:not(:disabled) {
    border-color: var(--accent);
    background: var(--bg-raised);
    color: var(--accent);
  }
  .sn-chip[aria-pressed="true"] {
    border-color: var(--accent);
    background: color-mix(in srgb, var(--accent) 14%, var(--bg-raised));
    color: var(--accent);
    font-weight: 600;
  }
  .sn-metrics {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(min(100%, 8.75rem), 1fr));
    gap: 0.55rem;
    margin: 0.8rem 0;
  }
  .sn-metric {
    padding: 0.6rem 0.75rem;
    border-radius: var(--radius-sm);
    border: 1px solid var(--border);
    background: var(--bg-raised);
    min-inline-size: 0;
  }
  .sn-metric span {
    display: block;
    font-family: var(--font-mono);
    font-size: 0.7rem;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--muted);
  }
  .sn-metric strong {
    display: block;
    font-family: var(--font-mono);
    font-size: 0.96rem;
    color: var(--color);
    margin-top: 0.15rem;
    overflow-wrap: anywhere;
  }
  .sn-canvas {
    inline-size: 100%;
    max-inline-size: 100%;
    display: block;
    border-radius: var(--radius-sm);
    border: 1px solid var(--border);
    background: var(--bg-raised);
  }
  .sn-canvas.wave {
    block-size: 72px;
  }
  .sn-canvas.tokens {
    block-size: 210px;
  }
  .sn-ab-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(min(100%, 16rem), 1fr));
    gap: 0.85rem;
    margin: 0.85rem 0;
  }
  .sn-card {
    padding: 0.9rem;
    border-radius: var(--radius);
    border: 1px solid var(--border);
    background: var(--bg-raised);
    box-shadow: var(--shadow-sm);
    display: flex;
    flex-direction: column;
    gap: 0.55rem;
    min-inline-size: 0;
  }
  .sn-card h3 {
    margin: 0;
    font-size: 1rem;
  }
  .sn-card audio {
    inline-size: 100%;
    max-inline-size: 100%;
    min-block-size: 44px;
  }
  .sn-upload-box {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.55rem 0.85rem;
    padding: 0.65rem 0.8rem;
    border: 1px dashed var(--border-strong);
    border-radius: var(--radius-sm);
    background: var(--bg-raised);
    margin: 0.55rem 0;
    min-inline-size: 0;
  }
  .sn-upload-box input[type="file"] {
    max-inline-size: 100%;
    min-block-size: 44px;
    padding: 0.45rem;
  }
  .sn-table-wrap {
    overflow-x: auto;
    max-inline-size: 100%;
    margin: 0.75rem 0;
  }
  .sn-table {
    inline-size: 100%;
  }
  .sn-table caption {
    text-align: start;
    font-family: var(--font-mono);
    font-size: 0.78rem;
    color: var(--muted);
    margin-bottom: 0.45rem;
  }
  .sn-table td.mono {
    font-family: var(--font-mono);
  }
  .sn-attr {
    font-size: 0.82rem;
    color: var(--muted);
    margin: 0.45rem 0 0;
  }
  .sn-diag {
    display: flex;
    flex-wrap: wrap;
    gap: 0.4rem 0.7rem;
    align-items: center;
    padding: 0.55rem 0.75rem;
    border-radius: var(--radius-sm);
    border: 1px solid var(--border);
    background: var(--bg-raised);
    font-family: var(--font-mono);
    font-size: 0.78rem;
    color: var(--muted);
    margin: 0.55rem 0;
  }
  .sn-word-diff {
    display: flex;
    flex-wrap: wrap;
    gap: 0.35rem;
    padding: 0.65rem;
    border-radius: var(--radius-sm);
    border: 1px solid var(--border);
    background: var(--bg-secondary);
    font-family: var(--font-mono);
    font-size: 0.84rem;
  }
  .sn-word {
    padding: 0.14rem 0.42rem;
    border-radius: 6px;
    border: 1px solid var(--border);
  }
  .sn-word.eq {
    background: color-mix(in srgb, var(--good) 12%, var(--bg-raised));
    border-color: color-mix(in srgb, var(--good) 38%, var(--border));
    color: var(--good);
  }
  .sn-word.sub {
    background: color-mix(in srgb, var(--warn) 14%, var(--bg-raised));
    border-color: color-mix(in srgb, var(--warn) 45%, var(--border));
    color: var(--warn);
  }
  .sn-word.del,
  .sn-word.ins {
    background: color-mix(in srgb, var(--bad) 12%, var(--bg-raised));
    border-color: color-mix(in srgb, var(--bad) 42%, var(--border));
    color: var(--bad);
  }
`;
