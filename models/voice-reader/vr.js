// Front-end lifecycle-safe Web Worker clients, audio/mic helpers, pure-DOM builders,
// and theme-aware Canvas 2D renderers for models/voice-reader/.
//
// Invariants:
//   - Strict outbound FIFO serialization (<= 1 in-flight op per worker) on all 3 stage clients.
//   - Worker-identity guards so late messages from terminated workers never corrupt state.
//   - Fatal "error" / "messageerror" and load-phase error teardown so Retry spawns a clean worker.
//   - Immediate-reject dispose() tagged with err.isDisposed = true so Release never flashes .status.err.
//   - Pure DOM rendering (createTextNode / replaceChildren), zero raw hex colors, tracked ObjectURL revocation.

import {
  clamp,
  computeWaveformBins,
  encodeMonoWav,
  LEDGERED_AUDIO_CLIPS,
  MAX_CLIP_DURATION_SEC,
  MAX_UPLOAD_BYTES,
  MODEL_DTYPE,
  MODEL_SIZE_MB,
  MOONSHINE_DTYPE,
  MOONSHINE_SIZE_MB,
  parseWavToMono16k,
  resampleLinear,
  resampleSpeed,
  SAMPLE_RATE,
  SILERO_DTYPE,
  SILERO_SIZE_MB,
  synthesizeExpressiveProbe,
  synthesizeNeutralMonotoneProbe,
} from "./vr-core.mjs";

const VR_WORKER_URL = new URL("./worker.js", import.meta.url);
const SILERO_VAD_WORKER_URL = new URL("../silero-vad/worker.js", import.meta.url);
const MOONSHINE_WORKER_URL = new URL("../moonshine-tiny/worker.js", import.meta.url);

function makeDisposedError(message) {
  const err = new Error(message || "Model released from memory");
  err.isDisposed = true;
  return err;
}

export function isDisposedError(err) {
  return Boolean(err && err.isDisposed === true);
}

export function formatDisposeStatus(name, reason = "", siblingText = "") {
  const r = String(reason || "").toLowerCase();
  if (r.includes("failed") || r.includes("error")) return null;
  const suffix = siblingText ? ` ${siblingText}` : "";
  if (r.includes("clear") || r.includes("cache")) {
    return `${name} unloaded and cached files cleared.${suffix}`;
  }
  return `${name} released from memory — weights remain cached on your device for instant reload.${suffix}`;
}

export async function yieldToMain() {
  if (typeof globalThis.scheduler?.yield === "function") {
    await globalThis.scheduler.yield();
  } else {
    await new Promise((resolve) => setTimeout(resolve, 0));
  }
}

// ── 1. Pipecat Voice Reader Worker Client ─────────────────────────────────────

export class VoiceReaderEngine {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = "wasm (onnxruntime-web)";
    this.dtype = MODEL_DTYPE;
    this.sizeMB = MODEL_SIZE_MB;
    this._loading = false;
    this._loadWaiters = [];
    this._pending = new Map();
    this._queue = [];
    this._inFlight = null;
    this._id = 0;
    this.onProgress = null;
    this.onAnalyzeProgress = null;
  }

  _ensureWorker() {
    if (this.worker) return this.worker;
    const worker = this._workerFactory
      ? this._workerFactory(VR_WORKER_URL)
      : new Worker(VR_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "Pipecat Voice Reader worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("Pipecat Voice Reader worker sent an unreadable message"));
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
          // Worker already closing.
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
    this.worker.postMessage(job.payload, job.transfer || []);
  }

  _onMessage(msg) {
    if (!msg || typeof msg !== "object") return;
    if (msg.type === "progress") {
      if (msg.p?.status === "analyze") {
        this.onAnalyzeProgress?.(msg.p);
      } else {
        this.onProgress?.(msg.p);
      }
    } else if (msg.type === "ready") {
      this.ready = true;
      this._loading = false;
      this.device = msg.device || "wasm (onnxruntime-web)";
      this.dtype = msg.dtype || MODEL_DTYPE;
      this.sizeMB = msg.sizeMB ?? MODEL_SIZE_MB;

      const info = {
        device: this.device,
        dtype: this.dtype,
        sizeMB: this.sizeMB,
        inputNames: msg.inputNames || ["input_features"],
        outputNames: msg.outputNames || [],
      };
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      for (const w of waiters) w.resolve(info);
      this._pumpQueue();
    } else if (msg.type === "result") {
      if (msg.id == null) return;
      const job = this._pending.get(msg.id);
      if (!job) return;
      this._pending.delete(msg.id);
      if (this._inFlight === msg.id) this._inFlight = null;
      job.resolve(msg);
      this._pumpQueue();
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "Pipecat Voice Reader worker error");
      if (msg.id != null) {
        const job = this._pending.get(msg.id);
        if (!job) return;
        this._pending.delete(msg.id);
        if (this._inFlight === msg.id) this._inFlight = null;
        job.reject(err);
        this._pumpQueue();
      } else if (!this.ready || this._loadWaiters.length > 0) {
        this._teardownWorker(err);
      } else {
        const firstKey = this._pending.keys().next().value;
        if (firstKey != null) {
          const job = this._pending.get(firstKey);
          this._pending.delete(firstKey);
          if (this._inFlight === firstKey) this._inFlight = null;
          job.reject(err);
          this._pumpQueue();
        }
      }
    }
  }

  /** Coalesced load() for pipecat-ai/voice-reader (53.38 MB fp32 ORT WASM). */
  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) {
      return Promise.resolve({ device: this.device, dtype: this.dtype, sizeMB: this.sizeMB });
    }
    const worker = this._ensureWorker();
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (this._loadWaiters.length === 1 && !this._loading) {
        this._loading = true;
        worker.postMessage({ type: "load" });
      }
    });
  }

  /** Run Whisper 8s log-mel + 7-head prosody inference in strict FIFO order. */
  analyze(pcm, opts = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Pipecat Voice Reader is not initialised yet."));
    }
    const id = ++this._id;
    const copy = pcm instanceof Float32Array ? pcm.slice() : Float32Array.from(pcm || []);
    const payload = { type: "analyze", id, pcm: copy, opts };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, transfer: [copy.buffer], resolve, reject });
      this._pumpQueue();
    });
  }

  /** Terminate the worker and immediately reject pending/queued/load ops with isDisposed=true. */
  dispose(reason = "Pipecat Voice Reader released from memory") {
    this._teardownWorker(makeDisposedError(reason), { sendDispose: true });
  }
}

// ── 2. Reused Silero VAD v5 Stage 1 Worker Client (Multi-Model) ───────────────

/**
 * Lifecycle-safe FIFO Stage 1 client reusing ../silero-vad/worker.js
 * (onnx-community/silero-vad, 2.2 MB fp32 ORT WASM, MIT) with zero weight duplication.
 */
export class SileroVadStageClient {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = "wasm (onnxruntime-web)";
    this.dtype = SILERO_DTYPE;
    this.sizeMB = SILERO_SIZE_MB;
    this._loading = false;
    this._loadWaiters = [];
    this._pending = new Map();
    this._queue = [];
    this._inFlight = null;
    this._id = 0;
    this.onProgress = null;
  }

  _ensureWorker() {
    if (this.worker) return this.worker;
    const worker = this._workerFactory
      ? this._workerFactory(SILERO_VAD_WORKER_URL)
      : new Worker(SILERO_VAD_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "Silero VAD Stage 1 worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("Silero VAD Stage 1 worker sent an unreadable message"));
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
    this.worker.postMessage(job.payload, job.transfer || []);
  }

  _onMessage(msg) {
    if (!msg || typeof msg !== "object") return;
    if (msg.type === "progress") {
      this.onProgress?.(msg.p);
    } else if (msg.type === "ready") {
      this.ready = true;
      this._loading = false;
      this.device = msg.device || "wasm (onnxruntime-web)";
      const info = { device: this.device, dtype: this.dtype, sizeMB: this.sizeMB };
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      for (const w of waiters) w.resolve(info);
      this._pumpQueue();
    } else if (msg.type === "result") {
      if (msg.id == null) return;
      const job = this._pending.get(msg.id);
      if (!job) return;
      this._pending.delete(msg.id);
      if (this._inFlight === msg.id) this._inFlight = null;
      const probs = msg.probs instanceof Float32Array ? msg.probs : new Float32Array(msg.probs || []);
      let nanCount = 0;
      for (let i = 0; i < probs.length; i++) {
        if (!Number.isFinite(probs[i])) nanCount += 1;
      }
      job.resolve({
        probs,
        frameSec: msg.frameSec ?? 512 / SAMPLE_RATE,
        segments: Array.isArray(msg.segments) ? msg.segments : [],
        ms: Math.max(1, Math.round(Number(msg.ms) || 1)),
        durationS: Number(msg.durationS) || 0,
        speechRatio: Number(msg.speechRatio) || 0,
        nanCount,
        device: msg.device || this.device,
      });
      this._pumpQueue();
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "Silero VAD Stage 1 error");
      if (msg.id != null) {
        const job = this._pending.get(msg.id);
        if (!job) return;
        this._pending.delete(msg.id);
        if (this._inFlight === msg.id) this._inFlight = null;
        job.reject(err);
        this._pumpQueue();
      } else {
        this._teardownWorker(err);
      }
    }
  }

  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) {
      return Promise.resolve({ device: this.device, dtype: this.dtype, sizeMB: this.sizeMB });
    }
    const worker = this._ensureWorker();
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (this._loadWaiters.length === 1 && !this._loading) {
        this._loading = true;
        worker.postMessage({ type: "load" });
      }
    });
  }

  detect(pcm, opts = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Silero VAD Stage 1 is not initialised yet."));
    }
    const id = ++this._id;
    const copy = pcm instanceof Float32Array ? pcm.slice() : Float32Array.from(pcm || []);
    const payload = { type: "run", id, pcm: copy, opts };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, transfer: [copy.buffer], resolve, reject });
      this._pumpQueue();
    });
  }

  dispose(reason = "Stage 1 Silero VAD released from memory") {
    this._teardownWorker(makeDisposedError(reason));
  }
}

// ── 3. Reused Moonshine Tiny Stage 3 ASR Worker Client (Multi-Model) ──────────

/**
 * Lifecycle-safe FIFO Stage 3 ASR client reusing ../moonshine-tiny/worker.js
 * (onnx-community/moonshine-tiny-ONNX, 28.2 MB q8 CPU WASM, MIT).
 */
export class MoonshineStageClient {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = "wasm";
    this.dtype = MOONSHINE_DTYPE;
    this.sizeMB = MOONSHINE_SIZE_MB;
    this._loading = false;
    this._loadWaiters = [];
    this._pending = new Map();
    this._queue = [];
    this._inFlight = null;
    this._id = 0;
    this.onProgress = null;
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
      onFatal(new Error(e?.message || "Moonshine Tiny Stage 3 worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("Moonshine Tiny Stage 3 worker sent an unreadable message"));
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
          // Worker already closing.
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
    this.worker.postMessage(job.payload, job.transfer || []);
  }

  _onMessage(msg) {
    if (!msg || typeof msg !== "object") return;
    if (msg.type === "progress") {
      this.onProgress?.(msg.p);
    } else if (msg.type === "ready") {
      this.ready = true;
      this._loading = false;
      this.device = msg.device || "wasm";
      this.dtype = msg.dtype || MOONSHINE_DTYPE;
      this.sizeMB = msg.sizeMB ?? MOONSHINE_SIZE_MB;
      const info = { device: this.device, dtype: this.dtype, sizeMB: this.sizeMB };
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      for (const w of waiters) w.resolve(info);
      this._pumpQueue();
    } else if (msg.type === "result") {
      if (msg.id == null) return;
      const job = this._pending.get(msg.id);
      if (!job) return;
      this._pending.delete(msg.id);
      if (this._inFlight === msg.id) this._inFlight = null;
      job.resolve({
        text: String(msg.text || "").trim(),
        ms: Math.max(1, Math.round(Number(msg.ms) || 1)),
        tokens: msg.tokens ?? 0,
        nanCount: Number(msg.nanCount) || 0,
        device: msg.device || this.device,
      });
      this._pumpQueue();
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "Moonshine Tiny Stage 3 error");
      if (msg.id != null) {
        const job = this._pending.get(msg.id);
        if (!job) return;
        this._pending.delete(msg.id);
        if (this._inFlight === msg.id) this._inFlight = null;
        job.reject(err);
        this._pumpQueue();
      } else {
        this._teardownWorker(err);
      }
    }
  }

  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) {
      return Promise.resolve({ device: this.device, dtype: this.dtype, sizeMB: this.sizeMB });
    }
    const worker = this._ensureWorker();
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (this._loadWaiters.length === 1 && !this._loading) {
        this._loading = true;
        worker.postMessage({ type: "load" });
      }
    });
  }

  transcribe(pcm, opts = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Moonshine Tiny Stage 3 is not initialised yet."));
    }
    const id = ++this._id;
    const copy = pcm instanceof Float32Array ? pcm.slice() : Float32Array.from(pcm || []);
    const payload = {
      type: "transcribe",
      id,
      audio: copy,
      audioDur: copy.length / SAMPLE_RATE,
      numBeams: opts.numBeams ?? 1,
      maxNewTokens: opts.maxNewTokens ?? 0,
    };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, transfer: [copy.buffer], resolve, reject });
      this._pumpQueue();
    });
  }

  dispose(reason = "Stage 3 Moonshine Tiny released from memory") {
    this._teardownWorker(makeDisposedError(reason), { sendDispose: true });
  }
}

// ── 4. Audio Decoding, Ledgered Clip Cache & User-Initiated Mic Recorder ──────

const clipCache = new Map();

export async function fetchLedgeredClip(clipKey) {
  const entry = LEDGERED_AUDIO_CLIPS[clipKey];
  if (!entry) throw new Error(`Unknown ledgered audio clip key: ${clipKey}`);
  if (clipCache.has(clipKey)) return clipCache.get(clipKey).slice();
  const url = new URL(entry.relativePath, import.meta.url);
  const resp = await fetch(url);
  if (!resp.ok) {
    throw new Error(`Could not fetch ledgered fixture ${entry.relativePath} (HTTP ${resp.status})`);
  }
  const ab = await resp.arrayBuffer();
  const pcm = parseWavToMono16k(ab);
  clipCache.set(clipKey, pcm);
  return pcm.slice();
}

export async function fetchPresetPcm(preset) {
  if (!preset) throw new Error("Missing preset descriptor.");
  if (preset.kind === "procedural-expressive") return synthesizeExpressiveProbe();
  if (preset.kind === "procedural-monotone") return synthesizeNeutralMonotoneProbe();
  const base = await fetchLedgeredClip(preset.clipKey);
  const rate = Number(preset.speedRate) || 1.0;
  return Math.abs(rate - 1.0) > 1e-4 ? resampleSpeed(base, rate) : base;
}

export async function decodeAudioToMono16k(file) {
  if (!file) throw new Error("No audio file provided.");
  if (file.size === 0) throw new Error("Audio file is empty (0 bytes).");
  if (file.size > MAX_UPLOAD_BYTES) {
    throw new Error(`Audio file exceeds ${(MAX_UPLOAD_BYTES / 1e6).toFixed(0)} MB limit.`);
  }
  const ab = await file.arrayBuffer();
  if (!ab.byteLength) throw new Error("Uploaded file has no bytes.");

  // Fast path: direct RIFF/WAVE parser (avoids Web Audio resampling jitter on WAVs)
  if (ab.byteLength >= 44) {
    const dv = new DataView(ab);
    const sig0 = String.fromCharCode(dv.getUint8(0), dv.getUint8(1), dv.getUint8(2), dv.getUint8(3));
    const sig8 = String.fromCharCode(dv.getUint8(8), dv.getUint8(9), dv.getUint8(10), dv.getUint8(11));
    if (sig0 === "RIFF" && sig8 === "WAVE") {
      const pcm = parseWavToMono16k(ab);
      const maxSamples = Math.round(MAX_CLIP_DURATION_SEC * SAMPLE_RATE);
      return pcm.length > maxSamples ? pcm.slice(0, maxSamples) : pcm;
    }
  }

  const AudioCtx = globalThis.AudioContext || globalThis.webkitAudioContext;
  if (!AudioCtx) {
    throw new Error("Unsupported audio format — upload a standard PCM .wav file.");
  }
  const ctx = new AudioCtx();
  try {
    const decoded = await ctx.decodeAudioData(ab.slice(0));
    const nCh = decoded.numberOfChannels || 1;
    const len = decoded.length;
    const mono = new Float32Array(len);
    for (let ch = 0; ch < nCh; ch++) {
      const data = decoded.getChannelData(ch);
      for (let i = 0; i < len; i++) mono[i] += data[i] / nCh;
    }
    const pcm = resampleLinear(mono, decoded.sampleRate, SAMPLE_RATE);
    const maxSamples = Math.round(MAX_CLIP_DURATION_SEC * SAMPLE_RATE);
    return pcm.length > maxSamples ? pcm.slice(0, maxSamples) : pcm;
  } catch {
    throw new Error("File is not a readable audio recording (.wav, .mp3, .ogg, .webm, .m4a, .flac).");
  } finally {
    try {
      await ctx.close();
    } catch {
      // Ignore AudioContext close error.
    }
  }
}

export function createMicRecorder({
  maxDurationSec = 12,
  mediaDevices = null,
  MediaRecorderCtor = null,
  decodeAudio = null,
} = {}) {
  let stream = null;
  let mr = null;
  let chunks = [];
  let timer = null;
  let tickTimer = null;
  let startedAt = 0;
  let recording = false;
  let pending = false;
  let aborted = false;

  const stopTracks = () => {
    if (timer) {
      clearTimeout(timer);
      timer = null;
    }
    if (tickTimer) {
      clearInterval(tickTimer);
      tickTimer = null;
    }
    if (stream) {
      try {
        for (const t of stream.getTracks()) t.stop();
      } catch {
        // Ignore track stop errors.
      }
      stream = null;
    }
  };

  return {
    get isRecording() {
      return recording;
    },
    get isPending() {
      return pending;
    },
    async start({ onTick, onFinish, onError } = {}) {
      if (recording || pending) return false;
      const md = mediaDevices || globalThis.navigator?.mediaDevices;
      const MRCtor = MediaRecorderCtor || globalThis.MediaRecorder;
      if (!md || typeof md.getUserMedia !== "function" || !MRCtor) {
        throw new Error("Microphone recording is unavailable in this browser or context.");
      }
      pending = true;
      aborted = false;
      try {
        stream = await md.getUserMedia({ audio: true });
        if (aborted) {
          stopTracks();
          pending = false;
          return false;
        }
        chunks = [];
        mr = new MRCtor(stream);
        mr.addEventListener("dataavailable", (e) => {
          if (e?.data && e.data.size > 0) chunks.push(e.data);
        });
        mr.addEventListener("error", (e) => {
          recording = false;
          pending = false;
          stopTracks();
          onError?.(e?.error || new Error("Microphone recorder error."));
        });
        mr.addEventListener("stop", async () => {
          recording = false;
          const localChunks = chunks;
          chunks = [];
          stopTracks();
          if (aborted) {
            pending = false;
            return;
          }
          try {
            const blob = new Blob(localChunks, { type: mr?.mimeType || "audio/webm" });
            const pcm = decodeAudio
              ? await decodeAudio(blob)
              : await decodeAudioToMono16k(new File([blob], "mic-recording.webm", { type: blob.type }));
            pending = false;
            onFinish?.(pcm);
          } catch (err) {
            pending = false;
            onError?.(err);
          }
        });

        startedAt = Date.now();
        recording = true;
        pending = false;
        mr.start();

        tickTimer = setInterval(() => {
          const sec = (Date.now() - startedAt) / 1000;
          onTick?.(sec, maxDurationSec);
        }, 120);
        timer = setTimeout(() => {
          if (recording && mr && mr.state !== "inactive") {
            try {
              mr.stop();
            } catch {
              stopTracks();
            }
          }
        }, maxDurationSec * 1000);
        return true;
      } catch (err) {
        recording = false;
        pending = false;
        stopTracks();
        throw err;
      }
    },
    async stop() {
      if (!recording && !pending) return;
      pending = true;
      if (mr && mr.state !== "inactive") {
        try {
          mr.stop();
        } catch {
          recording = false;
          pending = false;
          stopTracks();
        }
      } else {
        recording = false;
        pending = false;
        stopTracks();
      }
    },
    abort() {
      aborted = true;
      recording = false;
      pending = false;
      if (mr && mr.state !== "inactive") {
        try {
          mr.stop();
        } catch {
          // Ignore stop errors during abort.
        }
      }
      stopTracks();
    },
  };
}

// ── 5. Pure-DOM Helpers, Dropzones & ObjectURL Management ─────────────────────

const activeUrls = new Set();

export function pcmToWavUrl(pcm, sampleRate = SAMPLE_RATE) {
  const wav = encodeMonoWav(pcm, sampleRate);
  const blob = new Blob([wav], { type: "audio/wav" });
  const url = URL.createObjectURL(blob);
  activeUrls.add(url);
  return url;
}

export function revokeAudioUrl(url) {
  if (!url) return;
  activeUrls.delete(url);
  try {
    URL.revokeObjectURL(url);
  } catch {
    // Ignore revoke errors.
  }
}

export function triggerBlobDownload(filename, content, mimeType) {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  activeUrls.add(url);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => revokeAudioUrl(url), 1500);
}

export function revokePendingDownloads() {
  for (const url of [...activeUrls]) {
    revokeAudioUrl(url);
  }
}

export function bindDropZone(zone, onFiles) {
  if (!zone) return () => {};
  const onDragOver = (e) => {
    e.preventDefault();
    zone.classList.add("is-drag");
  };
  const onDragLeave = () => zone.classList.remove("is-drag");
  const onDrop = (e) => {
    e.preventDefault();
    zone.classList.remove("is-drag");
    const files = e.dataTransfer?.files;
    if (files && files.length) onFiles(files);
  };
  zone.addEventListener("dragover", onDragOver);
  zone.addEventListener("dragleave", onDragLeave);
  zone.addEventListener("drop", onDrop);
  return () => {
    zone.removeEventListener("dragover", onDragOver);
    zone.removeEventListener("dragleave", onDragLeave);
    zone.removeEventListener("drop", onDrop);
  };
}

export function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(props || {})) {
    if (v == null || v === false) continue;
    if (k === "className") node.className = String(v);
    else if (k === "textContent") node.textContent = String(v);
    else if (k === "dataset") {
      for (const [dk, dv] of Object.entries(v)) node.dataset[dk] = String(dv);
    } else if (k === "style" && typeof v === "object") {
      Object.assign(node.style, v);
    } else if (k in node && k !== "list" && !k.includes("-")) {
      node[k] = v;
    } else {
      node.setAttribute(k, v === true ? "" : String(v));
    }
  }
  for (const c of children) {
    if (c == null || c === false) continue;
    node.append(typeof c === "string" || typeof c === "number" ? document.createTextNode(String(c)) : c);
  }
  return node;
}

// ── 6. Theme-Aware Canvas 2D Renderers (Zero Raw Hex Colors) ──────────────────

function readThemePalette() {
  const cs = globalThis.getComputedStyle(document.documentElement);
  const pick = (prop, fallback) => cs.getPropertyValue(prop).trim() || fallback;
  return {
    bg: pick("--bg-raised", "rgb(250, 249, 245)"),
    bgSub: pick("--bg-secondary", "rgb(242, 240, 234)"),
    border: pick("--border", "rgb(210, 206, 198)"),
    text: pick("--color", "rgb(26, 26, 26)"),
    muted: pick("--muted", "rgb(100, 98, 92)"),
    accent: pick("--accent", "rgb(63, 53, 232)"),
    good: pick("--good", "rgb(26, 127, 55)"),
    bad: pick("--bad", "rgb(198, 40, 40)"),
    warn: pick("--warn", "rgb(176, 108, 12)"),
  };
}

export function drawProsodyContourCanvas(canvas, pcm, readings, durationSec, playheadSec = -1) {
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const p = readThemePalette();
  const w = canvas.width;
  const h = canvas.height;
  const padL = 44;
  const padR = 16;
  const padT = 18;
  const padB = 26;
  const plotW = Math.max(10, w - padL - padR);
  const plotH = Math.max(10, h - padT - padB);
  const dur = Math.max(0.1, Number(durationSec) || 0.1);

  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = p.bg;
  ctx.fillRect(0, 0, w, h);

  // Grid lines (0%, 50%, 100%)
  ctx.strokeStyle = p.border;
  ctx.lineWidth = 1;
  ctx.font = "11px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.fillStyle = p.muted;
  for (const frac of [0, 0.5, 1]) {
    const y = padT + plotH * (1 - frac);
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(padL + plotW, y);
    ctx.stroke();
    ctx.fillText(`${Math.round(frac * 100)}%`, 6, y + 4);
  }

  // Subtle waveform backdrop
  if (pcm && pcm.length > 0) {
    const bins = computeWaveformBins(pcm, Math.min(240, Math.floor(plotW / 2)));
    const midY = padT + plotH * 0.5;
    const scale = (plotH * 0.44) / Math.max(0.08, bins.maxPeak);
    ctx.fillStyle = p.border;
    ctx.globalAlpha = 0.45;
    const bw = plotW / bins.buckets;
    for (let i = 0; i < bins.buckets; i++) {
      const amp = bins.peaks[i] * scale;
      ctx.fillRect(padL + i * bw, midY - amp, Math.max(1, bw - 0.5), amp * 2);
    }
    ctx.globalAlpha = 1;
  }

  // Sliding-window prosody curves
  const list = Array.isArray(readings) ? readings : [];
  if (list.length > 0) {
    const xOf = (t) => padL + clamp(t / dur, 0, 1) * plotW;
    const yOf = (v) => padT + plotH * (1 - clamp(v, 0, 1));
    const series = [
      { key: "frustrated", color: p.bad, width: 2.4, get: (r) => r.tone?.frustrated ?? 0 },
      { key: "positive", color: p.good, width: 2.2, get: (r) => r.tone?.positive ?? 0 },
      { key: "neutral", color: p.muted, width: 1.8, get: (r) => r.tone?.neutral ?? 0 },
      { key: "sad", color: p.warn, width: 1.8, get: (r) => r.tone?.sad ?? 0 },
      { key: "arousal", color: p.accent, width: 2.6, get: (r) => r.arousal ?? 0 },
    ];

    for (const s of series) {
      ctx.strokeStyle = s.color;
      ctx.fillStyle = s.color;
      ctx.lineWidth = s.width;
      ctx.beginPath();
      for (let i = 0; i < list.length; i++) {
        const x = list.length === 1 ? padL + plotW * 0.5 : xOf(list[i].centerSec ?? list[i].startSec);
        const y = yOf(s.get(list[i]));
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();

      for (let i = 0; i < list.length; i++) {
        const x = list.length === 1 ? padL + plotW * 0.5 : xOf(list[i].centerSec ?? list[i].startSec);
        const y = yOf(s.get(list[i]));
        ctx.beginPath();
        ctx.arc(x, y, 3.5, 0, Math.PI * 2);
        ctx.fill();
      }
    }
  } else {
    ctx.fillStyle = p.muted;
    ctx.font = "12px system-ui, -apple-system, sans-serif";
    ctx.fillText("Run Voice Reader inference to plot window-level prosody contour.", padL + 10, padT + plotH * 0.52);
  }

  // Time axis labels
  ctx.fillStyle = p.muted;
  ctx.font = "11px ui-monospace, SFMono-Regular, Menlo, monospace";
  for (let t = 0; t <= 4; t++) {
    const sec = (dur * t) / 4;
    const x = padL + (plotW * t) / 4;
    ctx.fillText(`${sec.toFixed(1)}s`, Math.min(w - 34, x - 8), h - 8);
  }

  // Playhead cursor
  if (playheadSec >= 0 && playheadSec <= dur) {
    const px = padL + clamp(playheadSec / dur, 0, 1) * plotW;
    ctx.strokeStyle = p.text;
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(px, padT);
    ctx.lineTo(px, padT + plotH);
    ctx.stroke();
  }
}

export function drawDurationSweepCanvas(canvas, expressiveRows, neutralRows) {
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const p = readThemePalette();
  const w = canvas.width;
  const h = canvas.height;
  const padL = 46;
  const padR = 16;
  const padT = 22;
  const padB = 34;
  const plotW = Math.max(10, w - padL - padR);
  const plotH = Math.max(10, h - padT - padB);

  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = p.bg;
  ctx.fillRect(0, 0, w, h);

  ctx.strokeStyle = p.border;
  ctx.lineWidth = 1;
  ctx.font = "11px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.fillStyle = p.muted;
  for (const frac of [0, 0.5, 1]) {
    const y = padT + plotH * (1 - frac);
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(padL + plotW, y);
    ctx.stroke();
    ctx.fillText(`${Math.round(frac * 100)}%`, 6, y + 4);
  }

  const count = Math.max(expressiveRows?.length || 0, neutralRows?.length || 0);
  if (!count) {
    ctx.fillStyle = p.muted;
    ctx.fillText("Run duration sweep to compare expressive vs neutral arousal and confidence margin.", padL + 10, padT + plotH * 0.5);
    return;
  }

  const groupW = plotW / count;
  const barW = Math.min(28, Math.max(10, (groupW - 22) / 4));
  for (let i = 0; i < count; i++) {
    const er = expressiveRows?.[i];
    const nr = neutralRows?.[i];
    const gx = padL + i * groupW + (groupW - barW * 4 - 9) / 2;

    const bars = [
      { val: er?.arousal ?? 0, color: p.bad },
      { val: er?.margin ?? 0, color: p.accent },
      { val: nr?.arousal ?? 0, color: p.good },
      { val: nr?.margin ?? 0, color: p.muted },
    ];
    bars.forEach((b, j) => {
      const bh = clamp(b.val, 0, 1) * plotH;
      const bx = gx + j * (barW + 3);
      ctx.fillStyle = b.color;
      ctx.fillRect(bx, padT + plotH - bh, barW, bh);
    });

    const durLabel = `${(er?.durationSec ?? nr?.durationSec ?? 0).toFixed(0)}s`;
    ctx.fillStyle = p.text;
    ctx.font = "11px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.fillText(durLabel, padL + i * groupW + groupW * 0.5 - 10, h - 12);
  }
}

export function drawStressMatrixCanvas(canvas, rows) {
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const p = readThemePalette();
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = p.bg;
  ctx.fillRect(0, 0, w, h);

  const list = Array.isArray(rows) ? rows : [];
  if (!list.length) {
    ctx.fillStyle = p.muted;
    ctx.font = "12px system-ui, -apple-system, sans-serif";
    ctx.fillText("Run the 5-condition acoustic stress matrix to plot class stability and arousal drift.", 16, h * 0.52);
    return;
  }

  const baseline = list.find((r) => r.conditionId === "clean") || list[0];
  const baseTone = baseline.dominantTone;
  const padL = 132;
  const padR = 76;
  const padT = 16;
  const padB = 18;
  const plotW = Math.max(40, w - padL - padR);
  const rowH = (h - padT - padB) / list.length;

  ctx.font = "11px ui-monospace, SFMono-Regular, Menlo, monospace";
  for (let i = 0; i < list.length; i++) {
    const r = list[i];
    const y = padT + i * rowH;
    const barH = Math.max(10, rowH * 0.42);
    const by = y + (rowH - barH) * 0.5;
    const baseProb = clamp(Number(r.tone?.[baseTone]) || 0, 0, 1);
    const arousal = clamp(Number(r.arousal) || 0, 0, 1);
    const flipped = r.conditionId !== "clean" && r.dominantTone !== baseTone;

    ctx.fillStyle = p.text;
    ctx.fillText(r.shortLabel || r.label, 8, by + barH * 0.78);

    ctx.fillStyle = p.bgSub;
    ctx.fillRect(padL, by, plotW, barH);

    ctx.fillStyle = flipped ? p.bad : r.conditionId === "clean" ? p.accent : p.good;
    ctx.fillRect(padL, by, plotW * baseProb, barH);

    // Arousal diamond marker
    const ax = padL + plotW * arousal;
    const ay = by + barH * 0.5;
    ctx.fillStyle = p.warn;
    ctx.beginPath();
    ctx.moveTo(ax, ay - 5);
    ctx.lineTo(ax + 5, ay);
    ctx.lineTo(ax, ay + 5);
    ctx.lineTo(ax - 5, ay);
    ctx.closePath();
    ctx.fill();

    ctx.fillStyle = flipped ? p.bad : p.muted;
    ctx.fillText(
      flipped ? `FLIP:${r.dominantTone.slice(0, 5)}` : `${(baseProb * 100).toFixed(0)}%`,
      padL + plotW + 6,
      by + barH * 0.78,
    );
  }
}

export function drawThreeStageCanvas(canvas, vadRes, segments, durationSec) {
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const p = readThemePalette();
  const w = canvas.width;
  const h = canvas.height;
  const padL = 78;
  const padR = 14;
  const padT = 14;
  const padB = 22;
  const plotW = Math.max(20, w - padL - padR);
  const dur = Math.max(0.1, Number(durationSec) || 0.1);
  const laneH = (h - padT - padB) / 3;

  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = p.bg;
  ctx.fillRect(0, 0, w, h);

  const labels = ["S1 VAD", "S2 Prosody", "S3 Words"];
  ctx.font = "11px ui-monospace, SFMono-Regular, Menlo, monospace";
  for (let i = 0; i < 3; i++) {
    const ly = padT + i * laneH;
    ctx.fillStyle = i % 2 === 0 ? p.bgSub : p.bg;
    ctx.fillRect(padL, ly, plotW, laneH - 4);
    ctx.strokeStyle = p.border;
    ctx.strokeRect(padL, ly, plotW, laneH - 4);
    ctx.fillStyle = p.muted;
    ctx.fillText(labels[i], 8, ly + laneH * 0.55);
  }

  // Lane 1: Silero VAD speech probabilities
  const probs = vadRes?.probs;
  if (probs && probs.length > 0) {
    const fSec = vadRes.frameSec || 512 / SAMPLE_RATE;
    ctx.strokeStyle = p.accent;
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    for (let i = 0; i < probs.length; i++) {
      const x = padL + clamp((i * fSec) / dur, 0, 1) * plotW;
      const y = padT + (laneH - 6) * (1 - clamp(probs[i], 0, 1)) + 2;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
  }

  // Lane 2 (Voice Reader) + Lane 3 (Moonshine Tiny)
  const list = Array.isArray(segments) ? segments : [];
  for (const seg of list) {
    const x0 = padL + clamp(seg.startSec / dur, 0, 1) * plotW;
    const x1 = padL + clamp(seg.endSec / dur, 0, 1) * plotW;
    const sw = Math.max(6, x1 - x0);

    // Lane 2 prosody block
    if (seg.reading) {
      const dom = seg.reading.dominantTone;
      const toneColor = dom === "frustrated" ? p.bad : dom === "positive" ? p.good : dom === "sad" ? p.warn : p.accent;
      const y2 = padT + laneH + 4;
      ctx.fillStyle = toneColor;
      ctx.globalAlpha = 0.22;
      ctx.fillRect(x0, y2, sw, laneH - 12);
      ctx.globalAlpha = 1;
      ctx.strokeStyle = toneColor;
      ctx.strokeRect(x0, y2, sw, laneH - 12);
      ctx.fillStyle = p.text;
      ctx.fillText(`${dom} ${(seg.reading.arousal * 100).toFixed(0)}%`, x0 + 4, y2 + (laneH - 12) * 0.62);
    }

    // Lane 3 ASR + mismatch block
    const y3 = padT + laneH * 2 + 4;
    const mColor = seg.comparison?.toneClass === "is-bad"
      ? p.bad
      : seg.comparison?.toneClass === "is-warn"
        ? p.warn
        : p.good;
    ctx.fillStyle = mColor;
    ctx.globalAlpha = 0.16;
    ctx.fillRect(x0, y3, sw, laneH - 12);
    ctx.globalAlpha = 1;
    ctx.strokeStyle = mColor;
    ctx.strokeRect(x0, y3, sw, laneH - 12);
    ctx.fillStyle = p.text;
    const snippet = seg.transcript ? seg.transcript.slice(0, Math.max(8, Math.floor(sw / 7))) : "…";
    ctx.fillText(snippet, x0 + 4, y3 + (laneH - 12) * 0.62);
  }

  // Time axis
  ctx.fillStyle = p.muted;
  for (let t = 0; t <= 4; t++) {
    const sec = (dur * t) / 4;
    const x = padL + (plotW * t) / 4;
    ctx.fillText(`${sec.toFixed(1)}s`, Math.min(w - 34, x - 8), h - 6);
  }
}
