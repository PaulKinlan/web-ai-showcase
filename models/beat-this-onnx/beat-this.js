// Front-end lifecycle-safe Web Worker clients, WebAudio click-track metronome,
// mic/file audio decoders (arithmetic-mean downmix), pure-DOM helpers, and theme-aware
// Canvas 2D visualizers for Beat This! ONNX (musetric/beat-this-onnx, MIT).
//
// Zero top-level DOM access so Node 22 tests can cleanly import clients and helpers.

import {
  BASIC_PITCH_DTYPE,
  BASIC_PITCH_SIZE_MB,
  clamp,
  downmixMeanChannels,
  encodeWav16BitMono,
  formatTimeSec,
  FPS,
  MAX_DURATION_SEC,
  MAX_MIC_SEC,
  MAX_UPLOAD_BYTES,
  midiToName,
  MODEL_DTYPE,
  MODEL_SIZE_MB,
  parseWavToMono22k,
  resampleLinear,
  SAMPLE_RATE,
} from "./beat-this-core.mjs";

export const BEAT_THIS_WORKER_URL = new URL("./worker.js", import.meta.url);
export const BASIC_PITCH_STAGE2_WORKER_URL = new URL("../basic-pitch-transcription/worker.js", import.meta.url);

function makeDisposedError(message) {
  const err = new Error(message || "Model released from memory");
  err.code = "DISPOSED";
  err.isDisposed = true;
  return err;
}

export function isDisposedError(err) {
  return Boolean(err && (err.isDisposed === true || err.code === "DISPOSED" || err.cancelledByEpoch === true));
}

/** Yield control back to the browser main thread using scheduler.yield() with setTimeout fallback. */
export async function yieldToMain() {
  if (typeof globalThis.scheduler?.yield === "function") {
    await globalThis.scheduler.yield();
    return;
  }
  await new Promise((resolve) => setTimeout(resolve, 0));
}

// ── 1. Beat This! ONNX Worker Client (WebGPU + CPU WASM Fallback) ────────────

export class BeatThisEngine {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = "wasm";
    this.dtype = MODEL_DTYPE;
    this.sizeMB = MODEL_SIZE_MB;
    this.preferredBackend = "auto";
    this.fallbackReason = null;
    this.sessionMs = 0;
    this._loading = false;
    this._loadWaiters = [];
    this._pending = new Map();
    this._queue = [];
    this._inFlight = null;
    this._id = 0;
    this.onProgress = null;
    this.onInferenceProgress = null;
  }

  _ensureWorker() {
    if (this.worker) return this.worker;
    const worker = this._workerFactory
      ? this._workerFactory(BEAT_THIS_WORKER_URL)
      : new Worker(BEAT_THIS_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "Beat This! worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("Beat This! worker sent an unreadable message"));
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
    const waiters = this._loadWaiters.splice(0);
    for (const w of waiters) w.reject(err);

    const pending = [...this._pending.values()];
    this._pending.clear();
    this._inFlight = null;
    for (const p of pending) p.reject(err);

    const queued = this._queue.splice(0);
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
      const p = msg.p;
      if (p?.status === "analyze") {
        this.onInferenceProgress?.(p);
      } else {
        this.onProgress?.(p);
      }
    } else if (msg.type === "ready") {
      this.ready = true;
      this._loading = false;
      this.device = msg.device || "wasm";
      this.dtype = msg.dtype || MODEL_DTYPE;
      this.sizeMB = msg.sizeMB ?? MODEL_SIZE_MB;
      this.preferredBackend = msg.preferredBackend || this.preferredBackend;
      this.fallbackReason = msg.fallbackReason || null;
      this.sessionMs = msg.sessionMs || 0;

      const info = {
        device: this.device,
        dtype: this.dtype,
        sizeMB: this.sizeMB,
        preferredBackend: this.preferredBackend,
        fallbackReason: this.fallbackReason,
        sessionMs: this.sessionMs,
      };
      const waiters = this._loadWaiters.splice(0);
      for (const w of waiters) w.resolve(info);
      this._pumpQueue();
    } else if (msg.type === "result") {
      if (msg.id == null) return;
      const job = this._pending.get(msg.id);
      if (!job) return;
      this._pending.delete(msg.id);
      if (this._inFlight === msg.id) this._inFlight = null;
      this.device = msg.device || this.device;
      this.fallbackReason = msg.fallbackReason ?? this.fallbackReason;
      job.resolve(msg);
      this._pumpQueue();
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "Beat This! worker error");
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

  /** Coalesced load() for Beat This! ONNX (190.91 MB fp32 WebGPU / CPU WASM). */
  load(onProgress, { preferredBackend = this.preferredBackend || "auto" } = {}) {
    if (onProgress) this.onProgress = onProgress;
    const pref = preferredBackend === "wasm" || preferredBackend === "webgpu" ? preferredBackend : "auto";
    if (this.ready && this.worker && this.preferredBackend === pref) {
      return Promise.resolve({
        device: this.device,
        dtype: this.dtype,
        sizeMB: this.sizeMB,
        preferredBackend: this.preferredBackend,
        fallbackReason: this.fallbackReason,
        sessionMs: this.sessionMs,
      });
    }
    const worker = this._ensureWorker();
    const switching = this.ready && this.preferredBackend !== pref;
    this.preferredBackend = pref;
    if (switching) this.ready = false;
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (this._loadWaiters.length === 1 && !this._loading) {
        this._loading = true;
        worker.postMessage({ type: "load", preferredBackend: pref });
      }
    });
  }

  /** Run Beat This! ONNX beat/downbeat inference on 22.05 kHz mono Float32Array PCM. */
  analyze(audioPcm, { preferredBackend = this.preferredBackend, peakThreshold = 0.0, peakRadius = 3, deduplicateWidth = 1 } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Beat This! ONNX model is not initialised yet."));
    }
    const id = ++this._id;
    const copy = audioPcm instanceof Float32Array ? audioPcm.slice() : Float32Array.from(audioPcm || []);
    const payload = {
      type: "analyze",
      id,
      audio: copy,
      preferredBackend,
      peakThreshold,
      peakRadius,
      deduplicateWidth,
    };
    return new Promise((resolve, reject) => {
      this._queue.push({
        id,
        payload,
        transfer: [copy.buffer],
        resolve,
        reject,
      });
      this._pumpQueue();
    });
  }

  /** Terminate the worker and immediately reject queued/in-flight/load promises with isDisposed=true. */
  dispose(reason = "Beat This! ONNX released from memory") {
    this._teardownWorker(makeDisposedError(reason), { sendDispose: true });
  }
}

// ── 2. Reused Spotify Basic Pitch Stage 2 Worker Client ──────────────────────

/**
 * Lifecycle-safe FIFO Stage 2 client reusing ../basic-pitch-transcription/worker.js
 * (spotify/basic-pitch, 0.3 MB fp32 CPU WASM, Apache-2.0) with zero weight duplication.
 */
export class BasicPitchStage2Client {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = "wasm";
    this.dtype = BASIC_PITCH_DTYPE;
    this.sizeMB = BASIC_PITCH_SIZE_MB;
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
      ? this._workerFactory(BASIC_PITCH_STAGE2_WORKER_URL)
      : new Worker(BASIC_PITCH_STAGE2_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "Basic Pitch Stage 2 worker crashed"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("Basic Pitch Stage 2 worker sent an unreadable message"));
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
    const waiters = this._loadWaiters.splice(0);
    for (const item of waiters) item.reject(err);

    const pending = [...this._pending.values()];
    this._pending.clear();
    this._inFlight = null;
    for (const p of pending) p.reject(err);

    const queued = this._queue.splice(0);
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
      const info = { device: this.device, dtype: this.dtype, sizeMB: this.sizeMB };
      const waiters = this._loadWaiters.splice(0);
      for (const w of waiters) w.resolve(info);
      this._pumpQueue();
    } else if (msg.type === "roll") {
      const id = msg.id != null ? msg.id : this._inFlight;
      if (id == null) return;
      const job = this._pending.get(id);
      if (!job) return;
      this._pending.delete(id);
      if (this._inFlight === id) this._inFlight = null;
      let nanCount = 0;
      if (msg.note) {
        for (let i = 0; i < msg.note.length; i++) if (!Number.isFinite(msg.note[i])) nanCount += 1;
      }
      if (msg.onset) {
        for (let i = 0; i < msg.onset.length; i++) if (!Number.isFinite(msg.onset[i])) nanCount += 1;
      }
      job.resolve({ ...msg, nanCount });
      this._pumpQueue();
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "Basic Pitch Stage 2 worker error");
      if (msg.id != null && this._pending.has(msg.id)) {
        const job = this._pending.get(msg.id);
        this._pending.delete(msg.id);
        if (this._inFlight === msg.id) this._inFlight = null;
        job.reject(err);
        this._pumpQueue();
      } else if (!this.ready || this._loadWaiters.length > 0) {
        this._teardownWorker(err);
      } else if (this._inFlight != null && this._pending.has(this._inFlight)) {
        const job = this._pending.get(this._inFlight);
        this._pending.delete(this._inFlight);
        this._inFlight = null;
        job.reject(err);
        this._pumpQueue();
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

  transcribe(audioPcm22k) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Basic Pitch Stage 2 model is not initialised yet."));
    }
    const id = ++this._id;
    const copy = audioPcm22k instanceof Float32Array ? audioPcm22k.slice() : Float32Array.from(audioPcm22k || []);
    return new Promise((resolve, reject) => {
      this._queue.push({
        id,
        payload: { type: "transcribe", id, audio: copy },
        transfer: [copy.buffer],
        resolve,
        reject,
      });
      this._pumpQueue();
    });
  }

  dispose(reason = "Basic Pitch Stage 2 released from memory") {
    this._teardownWorker(makeDisposedError(reason));
  }
}

// ── 3. Audio Decoding, Ledgered Probe Fetcher & User-Initiated Mic Recorder ──

export async function decodeAudioBufferToMono22k(arrayBuffer, fileName = "audio") {
  const bytes = arrayBuffer instanceof Uint8Array ? arrayBuffer : new Uint8Array(arrayBuffer);
  if (!bytes || bytes.byteLength < 16) {
    throw new Error(`"${fileName}" is empty or too short to be a valid audio file.`);
  }
  if (bytes.byteLength > MAX_UPLOAD_BYTES) {
    throw new Error(`"${fileName}" exceeds the ${(MAX_UPLOAD_BYTES / 1e6).toFixed(0)} MB browser upload limit.`);
  }

  // Fast reject non-audio executable / document magic headers before invoking WebAudio
  if (bytes[0] === 0x4d && bytes[1] === 0x5a) {
    throw new Error(`"${fileName}" is a binary executable (MZ header), not an audio file. Choose a WAV/MP3/OGG/FLAC recording or preset.`);
  }
  if (bytes[0] === 0x7f && bytes[1] === 0x45 && bytes[2] === 0x4c && bytes[3] === 0x46) {
    throw new Error(`"${fileName}" is an ELF binary, not an audio file.`);
  }
  const head4 = String.fromCharCode(bytes[0], bytes[1], bytes[2], bytes[3]);
  if (head4 === "%PDF" || head4 === "<!DO" || head4 === "<htm") {
    throw new Error(`"${fileName}" is a document, not an audio recording.`);
  }
  if (head4 === "RIFF" && bytes.byteLength >= 12 && String.fromCharCode(bytes[8], bytes[9], bytes[10], bytes[11]) === "WAVE") {
    return parseWavToMono22k(bytes, SAMPLE_RATE);
  }

  const AudioCtx = globalThis.AudioContext || globalThis.webkitAudioContext;
  if (!AudioCtx) {
    throw new Error(`Cannot decode "${fileName}": Web Audio API is unavailable and the file is not uncompressed RIFF/WAVE.`);
  }
  const ctx = new AudioCtx();
  try {
    const copy = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
    const decoded = await ctx.decodeAudioData(copy);
    const channels = [];
    for (let c = 0; c < decoded.numberOfChannels; c++) {
      channels.push(decoded.getChannelData(c));
    }
    const mono = downmixMeanChannels(channels);
    const resampled = resampleLinear(mono, decoded.sampleRate, SAMPLE_RATE);
    const maxSamples = Math.floor(MAX_DURATION_SEC * SAMPLE_RATE);
    const trimmed = resampled.length > maxSamples ? resampled.subarray(0, maxSamples) : resampled;
    return {
      pcm: trimmed,
      sampleRate: SAMPLE_RATE,
      sourceSampleRate: decoded.sampleRate,
      sourceChannels: decoded.numberOfChannels,
      durationSec: trimmed.length / SAMPLE_RATE,
    };
  } catch {
    throw new Error(`Could not decode "${fileName}" as audio. Upload a valid .WAV, .MP3, .OGG, .WEBM, or .FLAC file.`);
  } finally {
    try {
      await ctx.close();
    } catch {
      // Ignore context close error.
    }
  }
}

export async function decodeAudioFileToMono22k(file) {
  if (!file) throw new Error("No audio file selected.");
  if (file.size > MAX_UPLOAD_BYTES) {
    throw new Error(`"${file.name}" (${(file.size / 1e6).toFixed(1)} MB) exceeds the 45 MB limit.`);
  }
  const lower = String(file.name || "").toLowerCase();
  if (/\.(exe|dll|msi|dmg|pkg|sh|bat|pdf|zip|png|jpe?g|webp|txt|json|csv)$/i.test(lower)) {
    throw new Error(`"${file.name}" is not an audio file. Upload a .WAV, .MP3, .OGG, .M4A, .WEBM, or .FLAC recording.`);
  }
  const ab = await file.arrayBuffer();
  return decodeAudioBufferToMono22k(ab, file.name || "uploaded file");
}

export async function fetchRepoAudioToMono22k(relativeUrl, label = "repo audio") {
  const resp = await fetch(relativeUrl);
  if (!resp.ok) {
    throw new Error(`Could not load "${label}" (HTTP ${resp.status}).`);
  }
  const ab = await resp.arrayBuffer();
  return decodeAudioBufferToMono22k(ab, label);
}

/** User-initiated microphone recorder with deterministic track cleanup on stop/error/abort/pagehide. */
export function createMicRecorder({
  maxDurationSec = MAX_MIC_SEC,
  mediaDevices = null,
  MediaRecorderCtor = null,
  decodeBlob = null,
} = {}) {
  let stream = null;
  let recorder = null;
  let chunks = [];
  let timer = null;
  let recording = false;
  let decoding = false;
  let aborted = false;

  const stopTracks = () => {
    if (timer) {
      clearTimeout(timer);
      timer = null;
    }
    if (stream) {
      for (const track of stream.getTracks?.() || []) {
        try {
          track.stop();
        } catch {
          // Ignore track stop failure.
        }
      }
      stream = null;
    }
  };

  return {
    isRecording: () => recording,
    isDecoding: () => decoding,
    async start({ onTick = null, onComplete = null, onError = null } = {}) {
      if (recording || decoding) return;
      aborted = false;
      const md = mediaDevices || globalThis.navigator?.mediaDevices;
      const MRCtor = MediaRecorderCtor || globalThis.MediaRecorder;
      if (!md || typeof md.getUserMedia !== "function" || !MRCtor) {
        const err = new Error("Microphone recording requires MediaDevices.getUserMedia + MediaRecorder in this browser.");
        onError?.(err);
        throw err;
      }
      try {
        stream = await md.getUserMedia({ audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false } });
      } catch (err) {
        stopTracks();
        const msg =
          err?.name === "NotAllowedError"
            ? "Microphone permission was denied. Allow mic access or choose a groove preset / .WAV upload."
            : `Microphone capture failed: ${err?.message ?? err}`;
        const wrapped = new Error(msg);
        onError?.(wrapped);
        throw wrapped;
      }

      chunks = [];
      recording = true;
      const startedAt = performance.now();
      try {
        recorder = new MRCtor(stream);
      } catch (err) {
        recording = false;
        stopTracks();
        onError?.(err);
        throw err;
      }

      recorder.addEventListener("dataavailable", (e) => {
        if (e?.data && e.data.size > 0) chunks.push(e.data);
      });

      recorder.addEventListener("error", (e) => {
        recording = false;
        stopTracks();
        const err = new Error(e?.error?.message || "Microphone recorder error");
        onError?.(err);
      });

      recorder.addEventListener("stop", async () => {
        recording = false;
        stopTracks();
        if (aborted) return;
        const blob = new Blob(chunks, { type: recorder?.mimeType || "audio/webm" });
        chunks = [];
        decoding = true;
        try {
          const decoded = decodeBlob
            ? await decodeBlob(blob)
            : await decodeAudioBufferToMono22k(await blob.arrayBuffer(), "microphone-capture");
          decoding = false;
          if (!aborted) onComplete?.(decoded);
        } catch (err) {
          decoding = false;
          if (!aborted) onError?.(err);
        }
      });

      recorder.start(250);
      const tick = () => {
        if (!recording) return;
        const elapsed = (performance.now() - startedAt) / 1000;
        onTick?.(Math.min(maxDurationSec, elapsed), maxDurationSec);
        if (elapsed >= maxDurationSec) {
          this.stop();
        } else {
          timer = setTimeout(tick, 120);
        }
      };
      timer = setTimeout(tick, 120);
    },
    stop() {
      if (timer) {
        clearTimeout(timer);
        timer = null;
      }
      if (recorder && recorder.state !== "inactive") {
        try {
          recorder.stop();
        } catch {
          recording = false;
          stopTracks();
        }
      } else {
        recording = false;
        stopTracks();
      }
    },
    abort() {
      aborted = true;
      recording = false;
      decoding = false;
      if (recorder && recorder.state !== "inactive") {
        try {
          recorder.stop();
        } catch {
          // Ignore stop errors during abort.
        }
      }
      recorder = null;
      chunks = [];
      stopTracks();
    },
  };
}

// ── 4. WebAudio Click-Track Metronome Sync Player & MIDI Audition Player ─────

export class BeatMetronomePlayer {
  constructor() {
    this.ctx = null;
    this.source = null;
    this.rafId = null;
    this.clickTimer = null;
    this.playing = false;
    this.clickEnabled = true;
    this.pcm = null;
    this.sampleRate = SAMPLE_RATE;
    this.durationSec = 0;
    this.beats = [];
    this.downbeatSet = new Set();
    this.startCtxTime = 0;
    this.startOffsetSec = 0;
    this.lastScheduledBeatIdx = -1;
    this.onFrame = null;
    this.onEnded = null;
  }

  setTrack({ pcm, sampleRate = SAMPLE_RATE, beats = [], downbeats = [] }) {
    this.stop();
    this.pcm = pcm;
    this.sampleRate = sampleRate;
    this.durationSec = pcm ? pcm.length / sampleRate : 0;
    this.beats = [...beats];
    this.downbeatSet = new Set(downbeats.map((d) => +Number(d).toFixed(3)));
  }

  updateGrid(beats = [], downbeats = []) {
    this.beats = [...beats];
    this.downbeatSet = new Set(downbeats.map((d) => +Number(d).toFixed(3)));
  }

  setClickEnabled(enabled) {
    this.clickEnabled = Boolean(enabled);
  }

  isPlaying() {
    return this.playing;
  }

  _scheduleClickSound(ctxTime, isDownbeat) {
    if (!this.ctx) return;
    const osc = this.ctx.createOscillator();
    const gain = this.ctx.createGain();
    osc.type = isDownbeat ? "triangle" : "sine";
    osc.frequency.setValueAtTime(isDownbeat ? 1480 : 940, ctxTime);
    osc.frequency.exponentialRampToValueAtTime(isDownbeat ? 740 : 480, ctxTime + 0.032);
    gain.gain.setValueAtTime(0.0001, ctxTime);
    gain.gain.linearRampToValueAtTime(isDownbeat ? 0.34 : 0.2, ctxTime + 0.002);
    gain.gain.exponentialRampToValueAtTime(0.0001, ctxTime + (isDownbeat ? 0.055 : 0.038));
    osc.connect(gain);
    gain.connect(this.ctx.destination);
    osc.start(ctxTime);
    osc.stop(ctxTime + 0.065);
  }

  _pumpClicks() {
    if (!this.playing || !this.ctx) return;
    const nowPos = this.startOffsetSec + (this.ctx.currentTime - this.startCtxTime);
    const lookaheadEnd = nowPos + 0.14;
    for (let i = this.lastScheduledBeatIdx + 1; i < this.beats.length; i++) {
      const bt = this.beats[i];
      if (bt < nowPos - 0.02) {
        this.lastScheduledBeatIdx = i;
        continue;
      }
      if (bt > lookaheadEnd) break;
      this.lastScheduledBeatIdx = i;
      if (this.clickEnabled) {
        const ctxTime = this.startCtxTime + (bt - this.startOffsetSec);
        const isDb =
          this.downbeatSet.has(+bt.toFixed(3)) ||
          [...this.downbeatSet].some((d) => Math.abs(d - bt) <= 0.025);
        this._scheduleClickSound(Math.max(this.ctx.currentTime, ctxTime), isDb);
      }
    }
  }

  async play(offsetSec = 0) {
    if (!this.pcm || this.pcm.length === 0) return;
    this.stop();
    const AudioCtx = globalThis.AudioContext || globalThis.webkitAudioContext;
    if (!AudioCtx) throw new Error("Web Audio API is unavailable in this browser.");
    if (!this.ctx || this.ctx.state === "closed") {
      this.ctx = new AudioCtx();
    }
    if (this.ctx.state === "suspended") await this.ctx.resume();

    const buffer = this.ctx.createBuffer(1, this.pcm.length, this.sampleRate);
    buffer.copyToChannel(this.pcm, 0);
    const src = this.ctx.createBufferSource();
    src.buffer = buffer;
    const gain = this.ctx.createGain();
    gain.gain.value = 0.85;
    src.connect(gain);
    gain.connect(this.ctx.destination);

    const safeOffset = clamp(offsetSec, 0, Math.max(0, this.durationSec - 0.05));
    this.startOffsetSec = safeOffset;
    this.startCtxTime = this.ctx.currentTime + 0.02;
    this.lastScheduledBeatIdx = -1;
    this.playing = true;
    this.source = src;

    src.onended = () => {
      if (this.source === src) {
        this.stop();
        this.onEnded?.();
      }
    };

    src.start(this.startCtxTime, safeOffset);
    this._pumpClicks();
    this.clickTimer = setInterval(() => this._pumpClicks(), 40);

    const tick = () => {
      if (!this.playing || !this.ctx) return;
      const pos = clamp(this.startOffsetSec + (this.ctx.currentTime - this.startCtxTime), 0, this.durationSec);
      this.onFrame?.(pos);
      this.rafId = requestAnimationFrame(tick);
    };
    this.rafId = requestAnimationFrame(tick);
  }

  stop() {
    this.playing = false;
    if (this.clickTimer) {
      clearInterval(this.clickTimer);
      this.clickTimer = null;
    }
    if (this.rafId != null) {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
    if (this.source) {
      const s = this.source;
      this.source = null;
      try {
        s.onended = null;
        s.stop();
      } catch {
        // Ignore already-stopped source.
      }
    }
  }

  dispose() {
    this.stop();
    if (this.ctx && this.ctx.state !== "closed") {
      this.ctx.close().catch(() => {});
    }
    this.ctx = null;
  }
}

export class MelodicMidiAuditionPlayer {
  constructor() {
    this.ctx = null;
    this.nodes = [];
    this.stopTimer = null;
    this.playing = false;
  }

  async play(notes, { useQuantized = true, downbeats = [], onEnded = null } = {}) {
    this.stop();
    if (!Array.isArray(notes) || notes.length === 0) return;
    const AudioCtx = globalThis.AudioContext || globalThis.webkitAudioContext;
    if (!AudioCtx) return;
    if (!this.ctx || this.ctx.state === "closed") this.ctx = new AudioCtx();
    if (this.ctx.state === "suspended") await this.ctx.resume();

    this.playing = true;
    const t0 = this.ctx.currentTime + 0.04;
    let maxEnd = 0;

    for (const n of notes.slice(0, 140)) {
      const st = useQuantized && Number.isFinite(n.quantizedStartSec) ? n.quantizedStartSec : n.startSec;
      const dur = clamp(
        useQuantized && Number.isFinite(n.quantizedDurSec) ? n.quantizedDurSec : n.durSec,
        0.05,
        2.0,
      );
      const freq = 440 * Math.pow(2, (n.midi - 69) / 12);
      const osc = this.ctx.createOscillator();
      const gain = this.ctx.createGain();
      osc.type = "triangle";
      osc.frequency.setValueAtTime(freq, t0 + st);
      const amp = clamp((n.velocity || 90) / 127, 0.2, 1) * 0.14;
      gain.gain.setValueAtTime(0.0001, t0 + st);
      gain.gain.linearRampToValueAtTime(amp, t0 + st + 0.01);
      gain.gain.exponentialRampToValueAtTime(0.0001, t0 + st + dur);
      osc.connect(gain);
      gain.connect(this.ctx.destination);
      osc.start(t0 + st);
      osc.stop(t0 + st + dur + 0.03);
      this.nodes.push(osc);
      if (st + dur > maxEnd) maxEnd = st + dur;
    }

    for (const d of downbeats) {
      if (d > maxEnd + 0.5) continue;
      const osc = this.ctx.createOscillator();
      const gain = this.ctx.createGain();
      osc.type = "sine";
      osc.frequency.setValueAtTime(1420, t0 + d);
      gain.gain.setValueAtTime(0.0001, t0 + d);
      gain.gain.linearRampToValueAtTime(0.16, t0 + d + 0.002);
      gain.gain.exponentialRampToValueAtTime(0.0001, t0 + d + 0.04);
      osc.connect(gain);
      gain.connect(this.ctx.destination);
      osc.start(t0 + d);
      osc.stop(t0 + d + 0.05);
      this.nodes.push(osc);
    }

    this.stopTimer = setTimeout(() => {
      this.stop();
      onEnded?.();
    }, Math.ceil((maxEnd + 0.25) * 1000));
  }

  stop() {
    this.playing = false;
    if (this.stopTimer) {
      clearTimeout(this.stopTimer);
      this.stopTimer = null;
    }
    for (const node of this.nodes) {
      try {
        node.stop();
      } catch {
        // Already stopped.
      }
    }
    this.nodes = [];
  }

  dispose() {
    this.stop();
    if (this.ctx && this.ctx.state !== "closed") {
      this.ctx.close().catch(() => {});
    }
    this.ctx = null;
  }
}

// ── 5. Pure-DOM Builders, Drop Zone & Blob Download Helpers ──────────────────

export function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null || v === false) continue;
    if (k === "className") node.className = v;
    else if (k === "textContent") node.textContent = String(v);
    else if (k === "dataset") {
      for (const [dk, dv] of Object.entries(v)) node.dataset[dk] = String(dv);
    } else if (k === "style" && typeof v === "object") {
      Object.assign(node.style, v);
    } else if (v === true) {
      node.setAttribute(k, "");
    } else {
      node.setAttribute(k, String(v));
    }
  }
  for (const child of children) {
    if (child == null || child === false) continue;
    node.append(typeof child === "string" || typeof child === "number" ? document.createTextNode(String(child)) : child);
  }
  return node;
}

export function bindDropZone(zoneEl, inputEl, onFiles) {
  if (!zoneEl || !inputEl) return;
  const prevent = (e) => {
    e.preventDefault();
  };
  zoneEl.addEventListener("dragenter", (e) => {
    prevent(e);
    zoneEl.classList.add("is-drag");
  });
  zoneEl.addEventListener("dragover", (e) => {
    prevent(e);
    zoneEl.classList.add("is-drag");
  });
  zoneEl.addEventListener("dragleave", () => {
    zoneEl.classList.remove("is-drag");
  });
  zoneEl.addEventListener("drop", (e) => {
    prevent(e);
    zoneEl.classList.remove("is-drag");
    const files = Array.from(e.dataTransfer?.files || []);
    if (files.length) onFiles(files);
  });
  inputEl.addEventListener("change", () => {
    const files = Array.from(inputEl.files || []);
    inputEl.value = "";
    if (files.length) onFiles(files);
  });
}

export function pcmToWavUrl(pcm, sampleRate = SAMPLE_RATE) {
  const wavBytes = encodeWav16BitMono(pcm, sampleRate);
  return URL.createObjectURL(new Blob([wavBytes], { type: "audio/wav" }));
}

export function revokeAudioUrl(url) {
  if (url) {
    try {
      URL.revokeObjectURL(url);
    } catch {
      // Ignore revoke error.
    }
  }
}

const pendingDownloadUrls = new Set();

export function triggerBlobDownload(filename, data, mimeType) {
  const blob = data instanceof Blob ? data : new Blob([data], { type: mimeType });
  const url = URL.createObjectURL(blob);
  pendingDownloadUrls.add(url);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => {
    if (pendingDownloadUrls.delete(url)) revokeAudioUrl(url);
  }, 5000);
}

export function revokePendingDownloads() {
  for (const url of pendingDownloadUrls) revokeAudioUrl(url);
  pendingDownloadUrls.clear();
}

export function formatDisposeStatus(label, reason, extra = "") {
  const r = String(reason || "").toLowerCase();
  if (r.includes("fail") || r.includes("error")) return null;
  const suffix = extra ? ` ${extra}` : "";
  if (r.includes("clear") || r.includes("cache")) {
    return `${label} unloaded and cached files cleared.${suffix}`;
  }
  return `${label} released from memory. Click "Load model into memory" to reload from Cache Storage.${suffix}`;
}

// ── 6. Theme-Aware Canvas 2D Visualizers (Zero Raw Hex Literals) ─────────────

function readThemeTokens() {
  const cs = getComputedStyle(document.documentElement);
  const get = (name, fallback) => cs.getPropertyValue(name).trim() || fallback;
  return {
    bg: get("--bg-raised", "Canvas"),
    bgAlt: get("--bg-secondary", "Canvas"),
    border: get("--border", "GrayText"),
    color: get("--color", "CanvasText"),
    muted: get("--muted", "GrayText"),
    accent: get("--accent", "Highlight"),
    accentInk: get("--accent-ink", "HighlightText"),
    good: get("--good", "CanvasText"),
    warn: get("--warn", "CanvasText"),
    bad: get("--bad", "CanvasText"),
    mono: get("--font-mono", "ui-monospace, monospace"),
  };
}

function setupCanvasHiDpi(canvas, cssHeight) {
  const dpr = Math.min(2, globalThis.devicePixelRatio || 1);
  const rect = canvas.getBoundingClientRect();
  const w = Math.max(280, Math.round(rect.width || canvas.width || 780));
  const h = Math.max(120, Math.round(cssHeight || rect.height || canvas.height || 160));
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}

/** Interactive Beat/Downbeat Timeline Ruler: waveform + beat ticks + Bar 1..N flags + playhead. */
export function drawTimelineCanvas(
  canvas,
  { envelope = null, durationSec = 0, beats = [], downbeats = [], playheadSec = 0 } = {},
) {
  if (!canvas) return;
  const t = readThemeTokens();
  const { ctx, w, h } = setupCanvasHiDpi(canvas, 155);
  const rulerH = 26;
  const padX = 12;
  const plotW = w - padX * 2;
  const plotTop = rulerH + 6;
  const plotH = h - plotTop - 10;
  const midY = plotTop + plotH * 0.5;
  const safeDur = Math.max(0.1, durationSec || 1);
  const timeToX = (sec) => padX + clamp(sec / safeDur, 0, 1) * plotW;

  ctx.fillStyle = t.bg;
  ctx.fillRect(0, 0, w, h);

  // Ruler strip
  ctx.fillStyle = t.bgAlt;
  ctx.fillRect(0, 0, w, rulerH);
  ctx.strokeStyle = t.border;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(0, rulerH);
  ctx.lineTo(w, rulerH);
  ctx.stroke();

  // Time ruler marks every 1s (or 2s for long audio)
  const stepSec = safeDur > 16 ? 2 : 1;
  ctx.font = `11px ${t.mono}`;
  ctx.fillStyle = t.muted;
  for (let s = 0; s <= safeDur + 0.01; s += stepSec) {
    const x = timeToX(s);
    ctx.strokeStyle = t.border;
    ctx.beginPath();
    ctx.moveTo(x, rulerH - 6);
    ctx.lineTo(x, rulerH);
    ctx.stroke();
    if (x < w - 34) ctx.fillText(`${s.toFixed(0)}s`, x + 3, 15);
  }

  // Alternating bar shading
  if (downbeats.length > 0) {
    for (let i = 0; i < downbeats.length; i++) {
      if (i % 2 === 1) {
        const x0 = timeToX(downbeats[i]);
        const x1 = i + 1 < downbeats.length ? timeToX(downbeats[i + 1]) : padX + plotW;
        ctx.save();
        ctx.globalAlpha = 0.07;
        ctx.fillStyle = t.accent;
        ctx.fillRect(x0, plotTop, Math.max(0, x1 - x0), plotH);
        ctx.restore();
      }
    }
  }

  // Center baseline
  ctx.strokeStyle = t.border;
  ctx.beginPath();
  ctx.moveTo(padX, midY);
  ctx.lineTo(padX + plotW, midY);
  ctx.stroke();

  // Waveform envelope
  if (envelope && envelope.buckets > 0) {
    ctx.save();
    ctx.globalAlpha = 0.48;
    ctx.fillStyle = t.muted;
    const barW = Math.max(1.2, plotW / envelope.buckets);
    for (let b = 0; b < envelope.buckets; b++) {
      const x = padX + (b / envelope.buckets) * plotW;
      const yTop = midY - Math.max(0.01, envelope.maxs[b]) * (plotH * 0.44);
      const yBot = midY - Math.min(-0.01, envelope.mins[b]) * (plotH * 0.44);
      ctx.fillRect(x, yTop, barW, Math.max(1.5, yBot - yTop));
    }
    ctx.restore();
  }

  // Regular beats (good color)
  const dbSet = new Set(downbeats.map((d) => +d.toFixed(3)));
  for (const b of beats) {
    const isDb = dbSet.has(+b.toFixed(3)) || downbeats.some((d) => Math.abs(d - b) <= 0.025);
    if (isDb) continue;
    const x = timeToX(b);
    ctx.save();
    ctx.globalAlpha = 0.78;
    ctx.strokeStyle = t.good;
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.moveTo(x, plotTop + 8);
    ctx.lineTo(x, h - 8);
    ctx.stroke();
    ctx.restore();
  }

  // Bar-1 downbeats (accent color + bar flags)
  downbeats.forEach((d, idx) => {
    const x = timeToX(d);
    ctx.strokeStyle = t.accent;
    ctx.lineWidth = 2.4;
    ctx.beginPath();
    ctx.moveTo(x, rulerH);
    ctx.lineTo(x, h - 6);
    ctx.stroke();

    const label = `B${idx + 1}`;
    const tagW = 24;
    const tagX = clamp(x + 2, padX, w - padX - tagW);
    ctx.fillStyle = t.accent;
    ctx.fillRect(tagX, plotTop, tagW, 16);
    ctx.fillStyle = t.accentInk;
    ctx.font = `600 10px ${t.mono}`;
    ctx.fillText(label, tagX + 4, plotTop + 11.5);
  });

  // Playhead cursor
  if (playheadSec > 0 && playheadSec <= safeDur) {
    const px = timeToX(playheadSec);
    ctx.strokeStyle = t.warn;
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    ctx.moveTo(px, 0);
    ctx.lineTo(px, h);
    ctx.stroke();
  }
}

/** Raw [1, 1500] 50 fps Beat vs Downbeat Logit Plot (+ optional Log-Mel Spectrogram backdrop). */
export function drawLogitsCanvas(
  canvas,
  {
    beatLogits = null,
    downbeatLogits = null,
    nFrames = 0,
    durationSec = 0,
    threshold = 0.0,
    showMel = true,
    melData = null,
    melCols = 0,
    melBins = 0,
    selectedFrame = -1,
  } = {},
) {
  if (!canvas) return;
  const t = readThemeTokens();
  const { ctx, w, h } = setupCanvasHiDpi(canvas, 210);
  const padL = 44;
  const padR = 14;
  const padT = 16;
  const padB = 26;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;

  ctx.fillStyle = t.bg;
  ctx.fillRect(0, 0, w, h);

  // Optional Log-Mel spectrogram backdrop
  if (showMel && melData && melCols > 0 && melBins > 0) {
    const cellW = plotW / melCols;
    const cellH = plotH / melBins;
    ctx.save();
    ctx.fillStyle = t.muted;
    for (let c = 0; c < melCols; c++) {
      const x = padL + c * cellW;
      for (let b = 0; b < melBins; b++) {
        const v = melData[c * melBins + b];
        if (v < 0.14) continue;
        ctx.globalAlpha = clamp(v * 0.24, 0.02, 0.24);
        const y = padT + plotH - (b + 1) * cellH;
        ctx.fillRect(x, y, Math.ceil(cellW), Math.ceil(cellH));
      }
    }
    ctx.restore();
  }

  // Y-axis logit scale [-8 .. +8]
  const yMin = -8;
  const yMax = 8;
  const valToY = (v) => padT + (1 - clamp((v - yMin) / (yMax - yMin), 0, 1)) * plotH;

  ctx.font = `10px ${t.mono}`;
  ctx.fillStyle = t.muted;
  ctx.strokeStyle = t.border;
  ctx.lineWidth = 1;
  for (const tick of [-6, 0, 6]) {
    const y = valToY(tick);
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(w - padR, y);
    ctx.stroke();
    ctx.fillText(tick > 0 ? `+${tick}` : String(tick), 6, y + 3);
  }

  // Threshold line
  const thrY = valToY(threshold);
  ctx.save();
  ctx.strokeStyle = t.warn;
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(padL, thrY);
  ctx.lineTo(w - padR, thrY);
  ctx.stroke();
  ctx.fillStyle = t.warn;
  ctx.fillText(`thr=${Number(threshold).toFixed(1)}`, padL + 6, Math.max(padT + 11, thrY - 4));
  ctx.restore();

  if (!beatLogits || nFrames < 2) {
    ctx.fillStyle = t.muted;
    ctx.font = `12px ${t.mono}`;
    ctx.fillText("Run Beat This! ONNX to inspect live 50 fps [1, 1500] beat & downbeat logits.", padL + 10, padT + plotH / 2);
    return;
  }

  const drawCurve = (arr, color, lineWidth) => {
    ctx.strokeStyle = color;
    ctx.lineWidth = lineWidth;
    ctx.beginPath();
    const step = Math.max(1, Math.floor(nFrames / Math.max(1, plotW)));
    let started = false;
    for (let f = 0; f < nFrames; f += step) {
      let peakVal = arr[f];
      for (let k = 1; k < step && f + k < nFrames; k++) {
        if (arr[f + k] > peakVal) peakVal = arr[f + k];
      }
      const x = padL + (f / (nFrames - 1)) * plotW;
      const y = valToY(peakVal);
      if (!started) {
        ctx.moveTo(x, y);
        started = true;
      } else {
        ctx.lineTo(x, y);
      }
    }
    ctx.stroke();
  };

  drawCurve(beatLogits, t.good, 1.8);
  if (downbeatLogits) drawCurve(downbeatLogits, t.accent, 2.2);

  // Selected frame crosshair
  if (selectedFrame >= 0 && selectedFrame < nFrames) {
    const sx = padL + (selectedFrame / (nFrames - 1)) * plotW;
    ctx.strokeStyle = t.color;
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.moveTo(sx, padT);
    ctx.lineTo(sx, padT + plotH);
    ctx.stroke();
  }

  // Footer axis info
  ctx.fillStyle = t.muted;
  ctx.font = `10px ${t.mono}`;
  ctx.fillText("0.00s (f0)", padL, h - 7);
  const endLabel = `${formatTimeSec(durationSec || nFrames / FPS)} (f${nFrames - 1} / 1500)`;
  const tw = ctx.measureText(endLabel).width;
  ctx.fillText(endLabel, Math.max(padL + 80, w - padR - tw), h - 7);
}

/** Basics Meter Grouping Chart: compares 3/4 Waltz vs 4/4 Groove vs 5/4 Odd-Meter. */
export function drawBarGroupingCanvas(canvas, comparisons = []) {
  if (!canvas) return;
  const t = readThemeTokens();
  const { ctx, w, h } = setupCanvasHiDpi(canvas, 200);
  ctx.fillStyle = t.bg;
  ctx.fillRect(0, 0, w, h);

  if (!comparisons.length) {
    ctx.fillStyle = t.muted;
    ctx.font = `12px ${t.mono}`;
    ctx.fillText("Run the 3/4 vs 4/4 vs 5/4 comparison sweep to visualise live bar-grouping telemetry.", 16, h / 2);
    return;
  }

  const padL = 130;
  const padR = 64;
  const padT = 18;
  const rowH = Math.min(54, Math.floor((h - padT * 2) / comparisons.length));
  const plotW = Math.max(80, w - padL - padR);

  comparisons.forEach((row, idx) => {
    const y = padT + idx * rowH;
    ctx.fillStyle = t.color;
    ctx.font = `600 11px ${t.mono}`;
    ctx.fillText(row.label, 12, y + 16);
    ctx.fillStyle = t.muted;
    ctx.font = `10px ${t.mono}`;
    ctx.fillText(`Det: ${row.meterLabel} · ${row.bpm} BPM`, 12, y + 32);

    const beats = row.beats || [];
    const dbs = row.downbeats || [];
    const dur = Math.max(0.1, row.durationSec || 1);
    const barY = y + 10;
    const barH = 22;

    ctx.fillStyle = t.bgAlt;
    ctx.fillRect(padL, barY, plotW, barH);
    ctx.strokeStyle = t.border;
    ctx.strokeRect(padL, barY, plotW, barH);

    for (const b of beats) {
      const bx = padL + clamp(b / dur, 0, 1) * plotW;
      const isDb = dbs.some((d) => Math.abs(d - b) <= 0.025);
      ctx.fillStyle = isDb ? t.accent : t.good;
      ctx.fillRect(bx - (isDb ? 2.5 : 1.2), isDb ? barY - 3 : barY + 3, isDb ? 5 : 2.4, isDb ? barH + 6 : barH - 6);
    }

    ctx.fillStyle = t.color;
    ctx.font = `600 11px ${t.mono}`;
    ctx.fillText(`${dbs.length} bars`, padL + plotW + 8, y + 25);
  });
}

/** Wild 5-Perturbation Stability Chart: Beat F1 and Downbeat F1 per perturbation. */
export function drawStressChartCanvas(canvas, rows = []) {
  if (!canvas) return;
  const t = readThemeTokens();
  const { ctx, w, h } = setupCanvasHiDpi(canvas, 220);
  ctx.fillStyle = t.bg;
  ctx.fillRect(0, 0, w, h);

  if (!rows.length) {
    ctx.fillStyle = t.muted;
    ctx.font = `12px ${t.mono}`;
    ctx.fillText("Run the 5-perturbation rhythm stress suite to measure live Beat F1 & Downbeat F1 stability.", 16, h / 2);
    return;
  }

  const padL = 136;
  const padR = 54;
  const padT = 14;
  const padB = 18;
  const plotW = Math.max(80, w - padL - padR);
  const rowH = Math.max(26, Math.floor((h - padT - padB) / rows.length));

  rows.forEach((r, idx) => {
    const y = padT + idx * rowH;
    ctx.fillStyle = t.color;
    ctx.font = `11px ${t.mono}`;
    ctx.fillText(r.shortLabel || r.label, 10, y + rowH * 0.52);

    const fBeat = clamp(r.beatF1 ?? 0, 0, 1);
    const fDown = clamp(r.downbeatF1 ?? 0, 0, 1);
    const bh = Math.max(7, Math.floor((rowH - 10) / 2));

    // Track backgrounds
    ctx.fillStyle = t.bgAlt;
    ctx.fillRect(padL, y + 3, plotW, bh);
    ctx.fillRect(padL, y + 5 + bh, plotW, bh);

    // Beat F1 bar (good)
    ctx.fillStyle = fBeat >= 0.75 ? t.good : fBeat >= 0.45 ? t.warn : t.bad;
    ctx.fillRect(padL, y + 3, Math.max(2, plotW * fBeat), bh);

    // Downbeat F1 bar (accent)
    ctx.fillStyle = t.accent;
    ctx.fillRect(padL, y + 5 + bh, Math.max(2, plotW * fDown), bh);

    ctx.fillStyle = t.muted;
    ctx.font = `10px ${t.mono}`;
    ctx.fillText(`${Math.round(fBeat * 100)}%`, padL + plotW + 6, y + 3 + bh);
  });
}

/** Multi-model Raw vs Beat-Quantized Melodic MIDI Piano Roll overlaid on Beat This! Bars. */
export function drawPianoRollComparisonCanvas(
  canvas,
  { rawNotes = [], quantizedNotes = [], beats = [], downbeats = [], durationSec = 4, showRaw = true, showQuantized = true } = {},
) {
  if (!canvas) return;
  const t = readThemeTokens();
  const { ctx, w, h } = setupCanvasHiDpi(canvas, 240);
  const padL = 44;
  const padR = 12;
  const padT = 22;
  const padB = 22;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;
  const safeDur = Math.max(0.5, durationSec || 4);
  const timeToX = (sec) => padL + clamp(sec / safeDur, 0, 1) * plotW;

  ctx.fillStyle = t.bg;
  ctx.fillRect(0, 0, w, h);

  const allNotes = [...rawNotes, ...quantizedNotes];
  let minMidi = 48;
  let maxMidi = 78;
  if (allNotes.length > 0) {
    minMidi = Math.max(21, Math.min(...allNotes.map((n) => n.midi)) - 3);
    maxMidi = Math.min(108, Math.max(...allNotes.map((n) => n.midi)) + 3);
  }
  const pitchSpan = Math.max(12, maxMidi - minMidi);
  const midiToY = (midi) => padT + (1 - clamp((midi - minMidi) / pitchSpan, 0, 1)) * plotH;
  const noteH = Math.max(5, Math.min(11, plotH / (pitchSpan + 1)));

  // Horizontal pitch guide lines every 6 semitones
  ctx.font = `10px ${t.mono}`;
  for (let m = Math.ceil(minMidi / 6) * 6; m <= maxMidi; m += 6) {
    const y = midiToY(m);
    ctx.strokeStyle = t.border;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(w - padR, y);
    ctx.stroke();
    ctx.fillStyle = t.muted;
    ctx.fillText(midiToName(m), 6, y + 3);
  }

  // Beat grid lines
  for (const b of beats) {
    const x = timeToX(b);
    ctx.save();
    ctx.globalAlpha = 0.35;
    ctx.strokeStyle = t.good;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(x, padT);
    ctx.lineTo(x, padT + plotH);
    ctx.stroke();
    ctx.restore();
  }

  // Downbeat bar lines
  downbeats.forEach((d, idx) => {
    const x = timeToX(d);
    ctx.strokeStyle = t.accent;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(x, padT - 4);
    ctx.lineTo(x, padT + plotH);
    ctx.stroke();
    ctx.fillStyle = t.accent;
    ctx.font = `600 10px ${t.mono}`;
    ctx.fillText(`Bar ${idx + 1}`, clamp(x + 3, padL, w - padR - 36), 14);
  });

  // Unquantized raw notes (muted ghost blocks)
  if (showRaw) {
    ctx.save();
    ctx.globalAlpha = 0.42;
    ctx.fillStyle = t.warn;
    ctx.strokeStyle = t.warn;
    ctx.lineWidth = 1;
    for (const n of rawNotes) {
      const x0 = timeToX(n.startSec);
      const x1 = timeToX(n.startSec + n.durSec);
      const y = midiToY(n.midi) - noteH * 0.5;
      ctx.fillRect(x0, y, Math.max(3, x1 - x0), noteH);
    }
    ctx.restore();
  }

  // Beat-quantized notes (accent / good solid blocks)
  if (showQuantized) {
    for (const n of quantizedNotes) {
      const st = Number.isFinite(n.quantizedStartSec) ? n.quantizedStartSec : n.startSec;
      const dur = Number.isFinite(n.quantizedDurSec) ? n.quantizedDurSec : n.durSec;
      const x0 = timeToX(st);
      const x1 = timeToX(st + dur);
      const y = midiToY(n.midi) - noteH * 0.5;
      ctx.fillStyle = n.onDownbeat ? t.accent : t.good;
      ctx.fillRect(x0, y, Math.max(4, x1 - x0), noteH);
    }
  }

  if (allNotes.length === 0) {
    ctx.fillStyle = t.muted;
    ctx.font = `12px ${t.mono}`;
    ctx.fillText("Run the 2-stage pipeline to compare unquantized Basic Pitch notes vs Beat This! bar-quantized MIDI.", padL + 8, padT + plotH / 2);
  }

  ctx.fillStyle = t.muted;
  ctx.font = `10px ${t.mono}`;
  ctx.fillText("0:00", padL, h - 6);
  ctx.fillText(formatTimeSec(safeDur), w - padR - 32, h - 6);
}
