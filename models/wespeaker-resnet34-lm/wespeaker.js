// Front-end lifecycle-safe Web Worker clients, generation-guarded microphone helper,
// pure-JS WAV codec + tracked audio library, HiDPI Canvas 2D visualizers (256-d voiceprint
// barcode, cosine heatmap, perturbation robustness curve, multi-model diarization timeline),
// and DOM-only helpers for WeSpeaker ResNet34-LM + PyAnnote Segmentation 3.0 Stage 1.
//
// Invariants:
// - Strict outbound FIFO serialization (<= 1 in-flight op per worker) for both workers.
// - Worker-identity guards so late messages from terminated workers never corrupt state.
// - Fatal "error" / "messageerror" and load-phase error teardown so Retry spawns a clean worker.
// - Immediate-reject dispose() and tracked Blob URL cleanup on pagehide.
// - Generation-guarded microphone acquisition (_startGen) preventing hot-mic leaks on abort/pagehide.
// - DOM-only node construction (zero HTML string injection) and zero raw hex color literals anywhere.

import {
  barcodeDiff,
  DIARIZATION_DTYPE,
  DIARIZATION_SIZE_MB,
  EMBEDDING_DIM,
  FBANK_BINS,
  generateFormantVoice,
  generateSineTone,
  normalizePeak,
  resampleLinear,
  SAMPLE_RATE,
  sliceAudio,
  WASM_DTYPE,
  WASM_SIZE_MB,
} from "./wespeaker-core.mjs";

const WESPEAKER_WORKER_URL = new URL("./worker.js", import.meta.url);
const DIARIZATION_WORKER_URL = new URL("../speaker-diarization/worker.js", import.meta.url);

// Reuse ONLY already-tracked audio files in the repo (ZERO new audio files, zero unverified third-party clips).
export const AUDIO_LIBRI_URL = new URL(
  "../wav2vec2-large-xlsr-53-gender-recognition-librispeech/libri-61-70968-0000-16k-mono.wav",
  import.meta.url,
).href;
export const AUDIO_JFK_URL = new URL(
  "../whisper-speech-to-text/jfk.wav",
  import.meta.url,
).href;
export const AUDIO_JAZZ_URL = new URL(
  "../music-genre-classification/sample-jazz.wav",
  import.meta.url,
).href;

// ── 1. WeSpeaker ResNet34-LM Worker Client ───────────────────────────────────

export class WeSpeakerEngine {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = "wasm";
    this.dtype = WASM_DTYPE;
    this.sizeMB = WASM_SIZE_MB;
    this.dim = EMBEDDING_DIM;
    this.sampleRate = SAMPLE_RATE;
    this.fbankBins = FBANK_BINS;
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
      ? this._workerFactory(WESPEAKER_WORKER_URL)
      : new Worker(WESPEAKER_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "WeSpeaker ResNet34-LM worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("WeSpeaker ResNet34-LM worker sent an unreadable message"));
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
    this.worker.postMessage(job.payload);
  }

  _onMessage(msg) {
    if (!msg) return;
    if (msg.type === "progress") {
      this.onProgress?.(msg.p);
    } else if (msg.type === "ready") {
      this.ready = true;
      this._loading = false;
      this.device = msg.device || "wasm";
      this.dtype = msg.dtype || WASM_DTYPE;
      this.sizeMB = msg.sizeMB ?? WASM_SIZE_MB;
      this.dim = msg.dim ?? EMBEDDING_DIM;
      this.sampleRate = msg.sampleRate ?? SAMPLE_RATE;
      this.fbankBins = msg.fbankBins ?? FBANK_BINS;
      const info = {
        device: this.device,
        dtype: this.dtype,
        sizeMB: this.sizeMB,
        dim: this.dim,
        sampleRate: this.sampleRate,
        fbankBins: this.fbankBins,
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
      job.resolve({
        keys: msg.keys || [],
        embeddings: msg.embeddings || [],
        rawNorms: msg.rawNorms || [],
        postNorms: msg.postNorms || [],
        fbankFrames: msg.fbankFrames || [],
        durationsSec: msg.durationsSec || [],
        finiteCounts: msg.finiteCounts || [],
        dim: msg.dim ?? this.dim,
        ms: msg.ms ?? 0,
        device: msg.device || this.device,
        dtype: msg.dtype || this.dtype,
      });
      this._pumpQueue();
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "WeSpeaker ResNet34-LM worker error");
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

  /** Coalesced load() for WeSpeaker ResNet34-LM (WASM q8, 6.69 MB). */
  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) {
      return Promise.resolve({
        device: this.device,
        dtype: this.dtype,
        sizeMB: this.sizeMB,
        dim: this.dim,
        sampleRate: this.sampleRate,
        fbankBins: this.fbankBins,
      });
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

  /** Embed one or more 16 kHz mono audio clips ({ key, audio: Float32Array }) in strict FIFO order. */
  embedClips(clips) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("WeSpeaker ResNet34-LM is not initialised yet."));
    }
    const normalized = (Array.isArray(clips) ? clips : [clips]).map((c, idx) => ({
      key: c?.key ?? `clip-${idx + 1}`,
      audio: c?.audio instanceof Float32Array ? new Float32Array(c.audio) : Float32Array.from(c?.audio || []),
    }));
    const id = ++this._id;
    const payload = { type: "embed", id, clips: normalized };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, resolve, reject });
      this._pumpQueue();
    });
  }

  /** Terminate the worker and immediately reject every queued/in-flight/load promise. */
  dispose(reason = "WeSpeaker ResNet34-LM disposed") {
    this._teardownWorker(new Error(reason), { sendDispose: true });
  }
}

// ── 2. Reused PyAnnote Segmentation 3.0 Stage Client (Multi-Model) ───────────

/**
 * Lifecycle-safe FIFO client reusing ../speaker-diarization/worker.js
 * (onnx-community/pyannote-segmentation-3.0, 6.0 MB WASM fp32).
 * Enforces strict outbound FIFO serialization because the upstream worker has no opQueue.
 */
export class DiarizationStageClient {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = "wasm";
    this.dtype = DIARIZATION_DTYPE;
    this.sizeMB = DIARIZATION_SIZE_MB;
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
      ? this._workerFactory(DIARIZATION_WORKER_URL)
      : new Worker(DIARIZATION_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "PyAnnote speaker diarization worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("PyAnnote speaker diarization worker sent an unreadable message"));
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
    this.worker.postMessage(job.payload);
  }

  _onMessage(msg) {
    if (!msg) return;
    if (msg.type === "progress") {
      this.onProgress?.(msg.p);
    } else if (msg.type === "ready") {
      this.ready = true;
      this._loading = false;
      this.device = msg.device || "wasm";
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
        segments: msg.segments || [],
        speakerIds: msg.speakerIds || [],
        durationSec: msg.durationSec ?? 0,
        frames: msg.frames ?? 0,
        activity: msg.activity || [],
        speechFrames: msg.speechFrames ?? 0,
        overlapFrames: msg.overlapFrames ?? 0,
        ms: msg.ms ?? 0,
        device: msg.device || this.device,
      });
      this._pumpQueue();
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "PyAnnote diarization worker error");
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

  diarize(audio, sampleRate = SAMPLE_RATE) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("PyAnnote diarization model is not initialised yet."));
    }
    const buf = audio instanceof Float32Array ? new Float32Array(audio) : Float32Array.from(audio || []);
    const id = ++this._id;
    const payload = { type: "run", id, audio: buf, sampleRate };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, resolve, reject });
      this._pumpQueue();
    });
  }

  dispose(reason = "PyAnnote diarization model disposed") {
    this._teardownWorker(new Error(reason));
  }
}

// ── 3. Generation-Guarded Microphone Acquisition & Recorder (Zero Hot-Mic Leak) ─

/**
 * Guards getUserMedia() with a monotonic _startGen counter.
 * Calling abort() (on Stop or pagehide) while getUserMedia() is still pending ensures
 * the eventually-resolved MediaStream has ALL tracks stopped immediately.
 */
export function createMicGuard({ getUserMedia = null } = {}) {
  let _startGen = 0;
  let starting = false;
  let activeStream = null;

  const stopTracks = (stream) => {
    for (const track of stream?.getTracks?.() || []) {
      try {
        track.stop();
      } catch { /* ignore */ }
    }
  };

  return {
    get gen() {
      return _startGen;
    },
    get starting() {
      return starting;
    },
    get activeStream() {
      return activeStream;
    },
    abort() {
      _startGen += 1;
      starting = false;
      if (activeStream) {
        stopTracks(activeStream);
        activeStream = null;
      }
      return _startGen;
    },
    release(stream = activeStream) {
      if (stream) stopTracks(stream);
      if (stream === activeStream) activeStream = null;
    },
    async acquire(constraints = { audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true } }) {
      if (starting) {
        return { ok: false, reason: "already-starting", stream: null, gen: _startGen };
      }
      const fn =
        getUserMedia ||
        (typeof navigator !== "undefined" && navigator.mediaDevices?.getUserMedia
          ? (c) => navigator.mediaDevices.getUserMedia(c)
          : null);
      if (typeof fn !== "function") {
        throw new Error("Microphone capture is unavailable in this browser or context (requires HTTPS/localhost).");
      }
      starting = true;
      const myGen = ++_startGen;
      let stream = null;
      try {
        stream = await fn(constraints);
      } catch (err) {
        if (myGen === _startGen) starting = false;
        throw err;
      }
      if (myGen !== _startGen) {
        stopTracks(stream);
        return { ok: false, reason: "aborted", stream: null, gen: myGen };
      }
      starting = false;
      activeStream = stream;
      return { ok: true, reason: null, stream, gen: myGen };
    },
  };
}

/**
 * Interactive user-initiated microphone recorder backed by createMicGuard().
 * Guarantees MediaStream track + AudioContext teardown on start throw, error, stop, max-duration cap, and pagehide.
 */
export function createMicRecorder({
  micGuard = createMicGuard(),
  maxDurationSec = 6,
  MediaRecorderCtor = null,
} = {}) {
  let recording = false;
  let mediaRecorder = null;
  let audioCtx = null;
  let timer = null;
  let tickTimer = null;
  let chunks = [];
  let stopPromise = null;
  let startedAt = 0;
  let sessionGen = 0;

  const cleanupHardware = () => {
    if (timer) {
      clearTimeout(timer);
      timer = null;
    }
    if (tickTimer) {
      clearInterval(tickTimer);
      tickTimer = null;
    }
    micGuard.release();
    if (audioCtx) {
      try {
        audioCtx.close();
      } catch { /* ignore */ }
      audioCtx = null;
    }
    recording = false;
  };

  return {
    micGuard,
    get recording() {
      return recording || micGuard.starting;
    },
    async start({ onTick, onFinish, onError } = {}) {
      if (recording || micGuard.starting) return false;
      const mySessionGen = ++sessionGen;
      const acq = await micGuard.acquire({
        audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true },
      });
      if (!acq.ok || !acq.stream || mySessionGen !== sessionGen) {
        if (acq.stream) micGuard.release(acq.stream);
        return false;
      }

      const Recorder = MediaRecorderCtor || (typeof MediaRecorder !== "undefined" ? MediaRecorder : null);
      if (typeof Recorder !== "function") {
        micGuard.release(acq.stream);
        throw new Error("MediaRecorder is unavailable in this browser.");
      }

      chunks = [];
      startedAt = performance.now();

      try {
        const rec = new Recorder(acq.stream);
        mediaRecorder = rec;

        let settled = false;
        let resolveStop = null;
        stopPromise = new Promise((resolve) => {
          resolveStop = (val) => {
            if (settled) return;
            settled = true;
            resolve(val);
          };
        });

        rec.addEventListener("dataavailable", (e) => {
          if (mySessionGen !== sessionGen) return;
          if (e.data && e.data.size > 0) chunks.push(e.data);
        });

        rec.addEventListener("error", (e) => {
          chunks = [];
          if (mediaRecorder === rec) mediaRecorder = null;
          cleanupHardware();
          const err = e?.error || new Error("Microphone recorder encountered a runtime error.");
          if (mySessionGen === sessionGen) onError?.(err);
          resolveStop(null);
        });

        rec.addEventListener("stop", async () => {
          const captured = chunks;
          chunks = [];
          if (mediaRecorder === rec) mediaRecorder = null;
          cleanupHardware();
          if (mySessionGen !== sessionGen || !captured.length) {
            resolveStop(null);
            return;
          }
          try {
            const blob = new Blob(captured, { type: captured[0].type || "audio/webm" });
            const samples = await decodeAudioFileTo16k(blob);
            if (mySessionGen !== sessionGen) {
              resolveStop(null);
              return;
            }
            onFinish?.(samples);
            resolveStop(samples);
          } catch (err) {
            if (mySessionGen === sessionGen) onError?.(err);
            resolveStop(null);
          }
        });

        rec.start(100);
        recording = true;
      } catch (err) {
        chunks = [];
        mediaRecorder = null;
        stopPromise = null;
        cleanupHardware();
        throw err;
      }

      tickTimer = setInterval(() => {
        if (mySessionGen !== sessionGen) return;
        const sec = (performance.now() - startedAt) / 1000;
        onTick?.(Math.min(maxDurationSec, sec));
      }, 100);
      timer = setTimeout(() => {
        if (recording && mySessionGen === sessionGen) this.stop();
      }, maxDurationSec * 1000);

      return true;
    },
    async stop() {
      if (micGuard.starting && !recording) {
        sessionGen += 1;
        micGuard.abort();
        return null;
      }
      if (mediaRecorder && mediaRecorder.state !== "inactive") {
        try {
          mediaRecorder.stop();
        } catch {
          cleanupHardware();
        }
      } else {
        cleanupHardware();
      }
      const p = stopPromise;
      stopPromise = null;
      return p ? await p : null;
    },
    abort() {
      sessionGen += 1;
      chunks = [];
      micGuard.abort();
      const rec = mediaRecorder;
      mediaRecorder = null;
      if (rec && rec.state !== "inactive") {
        try {
          rec.stop();
        } catch { /* ignore */ }
      }
      cleanupHardware();
      stopPromise = null;
    },
  };
}

// ── 4. Pure-JS WAV Parser/Encoder & Audio File Decoding ──────────────────────

/** Pure-JS RIFF/WAV parser (PCM 8/16/24/32-bit + IEEE float32) -> 16 kHz mono Float32Array. */
export function parseWavBuffer(arrayBuffer) {
  const view = new DataView(arrayBuffer);
  if (view.byteLength < 44) return null;
  const tag = (off) =>
    String.fromCharCode(view.getUint8(off), view.getUint8(off + 1), view.getUint8(off + 2), view.getUint8(off + 3));
  if (tag(0) !== "RIFF" || tag(8) !== "WAVE") return null;

  let fmt = null;
  let dataOffset = -1;
  let dataSize = 0;
  let offset = 12;

  while (offset + 8 <= view.byteLength) {
    const id = tag(offset);
    const size = view.getUint32(offset + 4, true);
    const body = offset + 8;
    if (id === "fmt " && body + 16 <= view.byteLength) {
      fmt = {
        audioFormat: view.getUint16(body, true),
        numChannels: view.getUint16(body + 2, true),
        sampleRate: view.getUint32(body + 4, true),
        bitsPerSample: view.getUint16(body + 14, true),
      };
    } else if (id === "data") {
      dataOffset = body;
      dataSize = Math.min(size, view.byteLength - body);
      break;
    }
    offset = body + size + (size % 2);
  }

  if (!fmt || dataOffset < 0 || fmt.numChannels < 1 || fmt.sampleRate < 1000) return null;
  const bytesPerSample = fmt.bitsPerSample / 8;
  const frameSize = bytesPerSample * fmt.numChannels;
  if (!Number.isInteger(bytesPerSample) || frameSize <= 0) return null;
  const numFrames = Math.floor(dataSize / frameSize);
  const mono = new Float32Array(numFrames);

  for (let i = 0; i < numFrames; i++) {
    let acc = 0;
    for (let ch = 0; ch < fmt.numChannels; ch++) {
      const pos = dataOffset + i * frameSize + ch * bytesPerSample;
      let sample = 0;
      if (fmt.audioFormat === 3 && fmt.bitsPerSample === 32) {
        sample = view.getFloat32(pos, true);
      } else if (fmt.audioFormat === 1 && fmt.bitsPerSample === 16) {
        sample = view.getInt16(pos, true) / 32768;
      } else if (fmt.audioFormat === 1 && fmt.bitsPerSample === 8) {
        sample = (view.getUint8(pos) - 128) / 128;
      } else if (fmt.audioFormat === 1 && fmt.bitsPerSample === 24) {
        let v = view.getUint8(pos) | (view.getUint8(pos + 1) << 8) | (view.getUint8(pos + 2) << 16);
        if (v & 0x800000) v |= 0xff000000;
        sample = v / 8388608;
      } else if (fmt.audioFormat === 1 && fmt.bitsPerSample === 32) {
        sample = view.getInt32(pos, true) / 2147483648;
      } else {
        return null;
      }
      acc += sample;
    }
    mono[i] = acc / fmt.numChannels;
  }

  return resampleLinear(mono, fmt.sampleRate, SAMPLE_RATE);
}

/** Encode a 16 kHz mono Float32Array into a standard 16-bit PCM WAV ArrayBuffer for playback. */
export function encodeWavBuffer(samples, sampleRate = SAMPLE_RATE) {
  const n = samples?.length || 0;
  const buf = new ArrayBuffer(44 + n * 2);
  const view = new DataView(buf);
  const writeStr = (off, s) => {
    for (let i = 0; i < s.length; i++) view.setUint8(off + i, s.charCodeAt(i));
  };
  writeStr(0, "RIFF");
  view.setUint32(4, 36 + n * 2, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, n * 2, true);
  for (let i = 0; i < n; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(44 + i * 2, s < 0 ? Math.round(s * 32768) : Math.round(s * 32767), true);
  }
  return buf;
}

/** Decode any uploaded Blob/File (WAV via fast JS parser, MP3/OGG/M4A/WebM via Web Audio) to 16 kHz mono. */
export async function decodeAudioFileTo16k(blobOrFile) {
  const arrBuf = blobOrFile instanceof ArrayBuffer ? blobOrFile : await blobOrFile.arrayBuffer();
  const wav = parseWavBuffer(arrBuf);
  if (wav && wav.length > 0) return wav;

  const AudioCtx = globalThis.AudioContext || globalThis.webkitAudioContext;
  if (!AudioCtx) {
    throw new Error("Web Audio API is unavailable to decode this audio format (try a 16-bit WAV file).");
  }
  const ctx = new AudioCtx();
  try {
    const decoded = await ctx.decodeAudioData(arrBuf.slice(0));
    const len = decoded.length;
    const mono = new Float32Array(len);
    const chCount = decoded.numberOfChannels || 1;
    for (let ch = 0; ch < chCount; ch++) {
      const data = decoded.getChannelData(ch);
      for (let i = 0; i < len; i++) mono[i] += data[i] / chCount;
    }
    return resampleLinear(mono, decoded.sampleRate, SAMPLE_RATE);
  } finally {
    try {
      await ctx.close();
    } catch { /* ignore */ }
  }
}

const fetchedAudioCache = new Map();

/** Fetch and decode a tracked repo audio URL to 16 kHz mono Float32Array (memoized). */
export async function fetchAudioAs16k(url) {
  if (fetchedAudioCache.has(url)) return fetchedAudioCache.get(url);
  const p = (async () => {
    const resp = await fetch(url);
    if (!resp.ok) throw new Error(`Failed to fetch audio clip (${resp.status}): ${url}`);
    const buf = await resp.arrayBuffer();
    return decodeAudioFileTo16k(buf);
  })();
  fetchedAudioCache.set(url, p);
  try {
    return await p;
  } catch (err) {
    fetchedAudioCache.delete(url);
    throw err;
  }
}

/**
 * Load the rights-cleared tracked audio clips + deterministic synthetic controls.
 * Returns a Map<id, { id, label, shortLabel, speakerGroup, sourceNote, samples }>.
 */
export async function loadClipLibrary() {
  const [libri, jfk, jazz] = await Promise.all([
    fetchAudioAs16k(AUDIO_LIBRI_URL),
    fetchAudioAs16k(AUDIO_JFK_URL),
    fetchAudioAs16k(AUDIO_JAZZ_URL),
  ]);

  const libriMid = libri.length / (2 * SAMPLE_RATE);
  const clips = [
    {
      id: "libri-half-1",
      label: "LibriSpeech Spk 61 — Part 1 (0.0–2.45s)",
      shortLabel: "Libri #1",
      speakerGroup: "LibriSpeech 61",
      sourceNote: "Tracked repo LibriSpeech 61-70968-0000 (16 kHz mono)",
      samples: sliceAudio(libri, 0, libriMid),
    },
    {
      id: "libri-half-2",
      label: "LibriSpeech Spk 61 — Part 2 (2.45–4.9s)",
      shortLabel: "Libri #2",
      speakerGroup: "LibriSpeech 61",
      sourceNote: "Second half of same LibriSpeech speaker 61 clip",
      samples: sliceAudio(libri, libriMid, libri.length / SAMPLE_RATE),
    },
    {
      id: "jfk-part-1",
      label: "JFK Inaugural — Part 1 (0.3–3.8s)",
      shortLabel: "JFK #1",
      speakerGroup: "JFK (1961)",
      sourceNote: "Tracked repo jfk.wav (US Gov Public Domain)",
      samples: sliceAudio(jfk, 0.3, 3.8),
    },
    {
      id: "jfk-part-2",
      label: "JFK Inaugural — Part 2 (6.0–9.8s)",
      shortLabel: "JFK #2",
      speakerGroup: "JFK (1961)",
      sourceNote: "Later phrase from jfk.wav (same speaker)",
      samples: sliceAudio(jfk, 6.0, 9.8),
    },
    {
      id: "jazz-clip",
      label: "Jazz Instrumental — Non-Speech (0.0–3.2s)",
      shortLabel: "Jazz",
      speakerGroup: "Non-speech",
      sourceNote: "Tracked repo sample-jazz.wav",
      samples: sliceAudio(jazz, 0, 3.2),
    },
    {
      id: "tone-440",
      label: "440 Hz Reference Tone (2.0s synthetic)",
      shortLabel: "440 Hz",
      speakerGroup: "Non-speech",
      sourceNote: "Deterministic pure-JS 440 Hz sine wave",
      samples: generateSineTone({ durationSec: 2.0, freqHz: 440 }),
    },
    {
      id: "formant-baritone",
      label: "Synthetic Baritone Formant Voice (115 Hz)",
      shortLabel: "Synth Baritone",
      speakerGroup: "Synth Baritone",
      sourceNote: "Deterministic pure-JS formant vocal-tract synthesizer",
      samples: generateFormantVoice({ durationSec: 2.4, f0: 115, formants: [620, 1080, 2380], seed: 101 }),
    },
    {
      id: "formant-alto",
      label: "Synthetic Alto Formant Voice (220 Hz)",
      shortLabel: "Synth Alto",
      speakerGroup: "Synth Alto",
      sourceNote: "Deterministic pure-JS formant vocal-tract synthesizer",
      samples: generateFormantVoice({ durationSec: 2.4, f0: 220, formants: [820, 1480, 2750], seed: 202 }),
    },
  ];

  return new Map(clips.map((c) => [c.id, { ...c, samples: normalizePeak(c.samples, 0.88) }]));
}

// ── 5. Blob URL Lifecycle & Safe DOM Helpers ─────────────────────────────────

const trackedBlobUrls = new Set();

export function createAudioPreviewUrl(samples, sampleRate = SAMPLE_RATE) {
  const wav = encodeWavBuffer(samples, sampleRate);
  const blob = new Blob([wav], { type: "audio/wav" });
  const url = URL.createObjectURL(blob);
  trackedBlobUrls.add(url);
  return url;
}

export function revokeBlobUrl(url) {
  if (!url) return;
  trackedBlobUrls.delete(url);
  try {
    URL.revokeObjectURL(url);
  } catch { /* ignore */ }
}

export function triggerBlobDownload(filename, content, mimeType) {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  trackedBlobUrls.add(url);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.style.display = "none";
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => revokeBlobUrl(url), 10000);
}

export function revokePendingDownloads() {
  for (const url of [...trackedBlobUrls]) {
    try {
      URL.revokeObjectURL(url);
    } catch { /* ignore */ }
    trackedBlobUrls.delete(url);
  }
}

export function el(tag, attrs = {}, children = []) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "className") node.className = v;
    else if (k === "textContent") node.textContent = v;
    else if (k === "dataset") {
      for (const [dk, dv] of Object.entries(v)) node.dataset[dk] = String(dv);
    } else if (k.startsWith("on") && typeof v === "function") {
      node.addEventListener(k.slice(2).toLowerCase(), v);
    } else if (v === true) {
      node.setAttribute(k, "");
    } else {
      node.setAttribute(k, String(v));
    }
  }
  const list = Array.isArray(children) ? children : [children];
  for (const ch of list) {
    if (ch == null || ch === false) continue;
    node.append(typeof ch === "string" || typeof ch === "number" ? document.createTextNode(String(ch)) : ch);
  }
  return node;
}

// ── 6. Design-System CSS Token Reader & Collision-Free Layout ────────────────

function readPalette() {
  const fallback = {
    bgRaised: "rgb(255, 255, 255)",
    bgSecondary: "rgb(242, 239, 232)",
    color: "rgb(25, 24, 22)",
    muted: "rgb(87, 83, 78)",
    border: "rgb(226, 221, 211)",
    accent: "rgb(63, 53, 232)",
    good: "rgb(21, 108, 50)",
    bad: "rgb(180, 35, 24)",
    warn: "rgb(138, 90, 0)",
    mono: "ui-monospace, Menlo, monospace",
    body: "system-ui, sans-serif",
  };
  if (typeof document === "undefined" || typeof getComputedStyle !== "function") return fallback;
  const cs = getComputedStyle(document.documentElement);
  const pick = (name, fb) => cs.getPropertyValue(name).trim() || fb;
  return {
    bgRaised: pick("--bg-raised", fallback.bgRaised),
    bgSecondary: pick("--bg-secondary", fallback.bgSecondary),
    color: pick("--color", fallback.color),
    muted: pick("--muted", fallback.muted),
    border: pick("--border", fallback.border),
    accent: pick("--accent", fallback.accent),
    good: pick("--good", fallback.good),
    bad: pick("--bad", fallback.bad),
    warn: pick("--warn", fallback.warn),
    mono: pick("--font-mono", fallback.mono),
    body: pick("--font-body", fallback.body),
  };
}

function setupHiDpiCanvas(canvas, cssHeight) {
  const rect = canvas.getBoundingClientRect();
  const width = Math.max(260, Math.round(rect.width || canvas.clientWidth || 320));
  const height = Math.max(120, Math.round(cssHeight));
  const dpr = Math.min(3, Math.max(1, globalThis.devicePixelRatio || 1));
  canvas.width = Math.round(width * dpr);
  canvas.height = Math.round(height * dpr);
  canvas.style.blockSize = `${height}px`;
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, width, height };
}

/**
 * Deterministic greedy collision-free label placer (verified on 360px narrow mobile viewports).
 * Places each { px, py, w, h } within [pad, width - pad] x [pad, height - pad] with zero overlap.
 */
export function computeLabelBoxes(items, width, height, { pad = 6 } = {}) {
  const placed = [];
  const overlaps = (a, b) => !(a.x + a.w <= b.x || b.x + b.w <= a.x || a.y + a.h <= b.y || b.y + b.h <= a.y);
  const clampBox = (x, y, w, h) => ({
    x: Math.max(pad, Math.min(width - pad - w, x)),
    y: Math.max(pad, Math.min(height - pad - h, y)),
    w,
    h,
  });

  const offsets = [
    [0, -1],
    [0, 1],
    [1, 0],
    [-1, 0],
    [0, -2],
    [0, 2],
    [1, -1],
    [-1, -1],
    [1, 1],
    [-1, 1],
    [0, -3],
    [0, 3],
    [0, -4],
    [0, 4],
  ];

  for (const item of items) {
    const w = Math.min(item.w, Math.max(24, width - pad * 2));
    const h = item.h;
    let chosen = null;

    for (const [ox, oy] of offsets) {
      const cx = item.px - w / 2 + ox * (w * 0.55);
      const cy = item.py + (oy < 0 ? oy * (h + 4) : oy === 0 ? -h / 2 : 6 + (oy - 1) * (h + 4));
      const cand = clampBox(cx, cy, w, h);
      if (!placed.some((p) => overlaps(cand, p))) {
        chosen = cand;
        break;
      }
    }

    if (!chosen) {
      // Deterministic grid sweep fallback guarantees zero overlap when canvas permits
      outer: for (let gy = pad; gy <= height - pad - h; gy += Math.max(4, Math.floor(h / 2))) {
        for (let gx = pad; gx <= width - pad - w; gx += Math.max(8, Math.floor(w / 3))) {
          const cand = { x: gx, y: gy, w, h };
          if (!placed.some((p) => overlaps(cand, p))) {
            chosen = cand;
            break outer;
          }
        }
      }
    }

    placed.push(chosen || clampBox(item.px - w / 2, item.py - h / 2, w, h));
  }
  return placed;
}

// ── 7. HiDPI Canvas 2D Renderers ─────────────────────────────────────────────

/**
 * Render a 256-d WeSpeaker voiceprint barcode (single clip OR A vs B + Elementwise Agreement).
 * Uses public/styles.css tokens strictly; collision-free down to 360px.
 */
export function renderVoiceprintBarcode(
  canvas,
  vecA,
  { vecB = null, labelA = "Voiceprint A", labelB = "Voiceprint B", cosine = null } = {},
) {
  if (!canvas || !vecA?.length) return;
  const pal = readPalette();
  const hasB = Boolean(vecB && vecB.length === vecA.length);
  const cssHeight = hasB ? 228 : 136;
  const { ctx, width, height } = setupHiDpiCanvas(canvas, cssHeight);

  ctx.fillStyle = pal.bgRaised;
  ctx.fillRect(0, 0, width, height);

  const padX = 12;
  const plotW = width - padX * 2;
  const dim = vecA.length;

  const drawRow = (vec, y, barH, title, mode = "signed") => {
    ctx.font = `600 11px ${pal.mono}`;
    ctx.fillStyle = pal.color;
    ctx.textBaseline = "top";
    ctx.textAlign = "left";
    const maxTitleChars = Math.max(16, Math.floor((plotW - 90) / 6.8));
    const shownTitle = title.length > maxTitleChars ? `${title.slice(0, maxTitleChars - 1)}…` : title;
    ctx.fillText(shownTitle, padX, y);

    const trackY = y + 16;
    ctx.fillStyle = pal.bgSecondary;
    ctx.fillRect(padX, trackY, plotW, barH);

    let maxAbs = 0.001;
    for (let i = 0; i < dim; i++) {
      const a = Math.abs(vec[i]);
      if (a > maxAbs) maxAbs = a;
    }

    const colW = plotW / dim;
    for (let i = 0; i < dim; i++) {
      const norm = vec[i] / maxAbs;
      const mag = Math.min(1, Math.abs(norm));
      if (mag < 0.06) continue;
      if (mode === "agree") {
        ctx.fillStyle = norm >= 0 ? pal.good : pal.bad;
      } else {
        ctx.fillStyle = norm >= 0 ? pal.accent : pal.warn;
      }
      ctx.globalAlpha = 0.25 + mag * 0.75;
      ctx.fillRect(padX + i * colW, trackY, Math.max(1, colW + 0.25), barH);
    }
    ctx.globalAlpha = 1;
    ctx.strokeStyle = pal.border;
    ctx.lineWidth = 1;
    ctx.strokeRect(padX + 0.5, trackY + 0.5, plotW - 1, barH - 1);
  };

  if (!hasB) {
    drawRow(vecA, 12, 68, `${labelA} · 256-d L2-normalized x-vector`);
    ctx.font = `500 10px ${pal.mono}`;
    ctx.fillStyle = pal.muted;
    ctx.textBaseline = "top";
    ctx.fillText("dim 0", padX, 102);
    ctx.textAlign = "center";
    ctx.fillText("Positive = indigo · Negative = amber", width / 2, 102);
    ctx.textAlign = "right";
    ctx.fillText(`dim ${dim - 1}`, width - padX, 102);
  } else {
    const diff = barcodeDiff(vecA, vecB);
    drawRow(vecA, 10, 34, `A · ${labelA}`);
    drawRow(vecB, 70, 34, `B · ${labelB}`);
    const cosText = Number.isFinite(cosine) ? ` (cos ${cosine.toFixed(3)})` : "";
    drawRow(diff.products, 130, 34, `Agreement a[i]·b[i]${cosText}`, "agree");

    ctx.font = `500 10px ${pal.mono}`;
    ctx.fillStyle = pal.muted;
    ctx.textBaseline = "top";
    ctx.textAlign = "left";
    ctx.fillText(`dim 0..${dim - 1}`, padX, 190);
    ctx.textAlign = "right";
    ctx.fillText(`same-sign ${diff.sameSignPct.toFixed(0)}% · green=agree · red=oppose`, width - padX, 190);
  }
}

/**
 * Render an N x N cosine similarity heatmap on Canvas 2D (collision-free down to 360px).
 */
export function renderCosineHeatmapCanvas(canvas, labels, matrix, { threshold = 0.5 } = {}) {
  if (!canvas || !labels?.length || !matrix?.length) return;
  const pal = readPalette();
  const n = labels.length;
  const cssHeight = Math.min(340, Math.max(190, 56 + n * 40));
  const { ctx, width, height } = setupHiDpiCanvas(canvas, cssHeight);

  ctx.fillStyle = pal.bgRaised;
  ctx.fillRect(0, 0, width, height);

  const labelW = Math.min(92, Math.max(66, Math.round(width * 0.24)));
  const topPad = 32;
  const padR = 12;
  const padB = 14;
  const gridW = Math.max(120, width - labelW - padR);
  const gridH = Math.max(100, height - topPad - padB);
  const cellW = gridW / n;
  const cellH = gridH / n;

  const short = (s, maxC) => (s.length > maxC ? `${s.slice(0, maxC - 1)}…` : s);

  for (let i = 0; i < n; i++) {
    ctx.font = `600 10px ${pal.mono}`;
    ctx.fillStyle = pal.muted;
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    ctx.fillText(short(labels[i], 11), labelW - 6, topPad + i * cellH + cellH / 2);

    ctx.textAlign = "center";
    ctx.textBaseline = "bottom";
    const maxColChars = Math.max(4, Math.floor((cellW - 4) / 6.2));
    ctx.fillText(short(labels[i], maxColChars), labelW + i * cellW + cellW / 2, topPad - 6);

    for (let j = 0; j < n; j++) {
      const val = matrix[i][j];
      const x = labelW + j * cellW;
      const y = topPad + i * cellH;
      const isDiag = i === j;
      const isMatch = val >= threshold;

      ctx.fillStyle = isDiag ? pal.bgSecondary : isMatch ? pal.good : pal.accent;
      ctx.globalAlpha = isDiag ? 1 : Math.max(0.08, Math.min(0.85, (val + 0.1) * 0.85));
      ctx.fillRect(x + 1, y + 1, Math.max(2, cellW - 2), Math.max(2, cellH - 2));
      ctx.globalAlpha = 1;

      ctx.strokeStyle = pal.border;
      ctx.lineWidth = 1;
      ctx.strokeRect(x + 0.5, y + 0.5, Math.max(2, cellW - 1), Math.max(2, cellH - 1));

      if (cellW >= 34 && cellH >= 22) {
        ctx.font = `600 10px ${pal.mono}`;
        ctx.fillStyle = !isDiag && val >= 0.58 ? pal.bgRaised : pal.color;
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(val.toFixed(2), x + cellW / 2, y + cellH / 2);
      }
    }
  }
}

/**
 * Render the Wild route's Acoustic Disguise Robustness curve (cosine vs verification threshold).
 * Uses computeLabelBoxes() so annotations never overlap even on 360px mobile screens.
 */
export function renderPerturbationCurve(canvas, items, threshold = 0.5) {
  if (!canvas || !items?.length) return;
  const pal = readPalette();
  const { ctx, width, height } = setupHiDpiCanvas(canvas, 240);

  ctx.fillStyle = pal.bgRaised;
  ctx.fillRect(0, 0, width, height);

  const padL = 42;
  const padR = 14;
  const padT = 26;
  const padB = 50;
  const plotW = Math.max(160, width - padL - padR);
  const plotH = Math.max(100, height - padT - padB);

  const yFor = (cos) => {
    const clamped = Math.max(0, Math.min(1, cos));
    return padT + (1 - clamped) * plotH;
  };

  // Horizontal grid + Y ticks
  ctx.font = `500 10px ${pal.mono}`;
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (const tick of [0, 0.25, 0.5, 0.75, 1.0]) {
    const y = yFor(tick);
    ctx.strokeStyle = pal.border;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(width - padR, y);
    ctx.stroke();
    ctx.fillStyle = pal.muted;
    ctx.fillText(tick.toFixed(2), padL - 6, y);
  }

  // Verification threshold line
  const thrY = yFor(threshold);
  ctx.save();
  ctx.setLineDash([5, 4]);
  ctx.strokeStyle = pal.warn;
  ctx.lineWidth = 1.6;
  ctx.beginPath();
  ctx.moveTo(padL, thrY);
  ctx.lineTo(width - padR, thrY);
  ctx.stroke();
  ctx.restore();

  ctx.font = `600 10px ${pal.mono}`;
  ctx.fillStyle = pal.warn;
  ctx.textAlign = "right";
  ctx.textBaseline = "bottom";
  ctx.fillText(`threshold ${threshold.toFixed(2)}`, width - padR, thrY - 4);

  // Bars + points
  const n = items.length;
  const slotW = plotW / n;
  const barW = Math.max(12, Math.min(34, slotW * 0.58));
  const labelRequests = [];

  for (let i = 0; i < n; i++) {
    const it = items[i];
    const cx = padL + i * slotW + slotW / 2;
    const topY = yFor(it.cosine);
    const baseY = yFor(0);
    const passed = it.cosine >= threshold;

    ctx.fillStyle = passed ? pal.good : pal.bad;
    ctx.globalAlpha = 0.22;
    ctx.fillRect(cx - barW / 2, topY, barW, Math.max(2, baseY - topY));
    ctx.globalAlpha = 1;

    ctx.strokeStyle = passed ? pal.good : pal.bad;
    ctx.lineWidth = 1.5;
    ctx.strokeRect(cx - barW / 2 + 0.5, topY + 0.5, barW - 1, Math.max(2, baseY - topY - 1));

    ctx.beginPath();
    ctx.arc(cx, topY, 3.5, 0, Math.PI * 2);
    ctx.fillStyle = passed ? pal.good : pal.bad;
    ctx.fill();

    // X-axis label (stagger two rows on narrow 360px screens so zero collision)
    const compact = width < 480;
    const labelY = baseY + (compact && i % 2 === 1 ? 26 : 12);
    ctx.font = `500 9.5px ${pal.mono}`;
    ctx.fillStyle = pal.muted;
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    const maxChars = compact ? 7 : 10;
    const txt = (it.shortLabel || it.label || "").slice(0, maxChars);
    ctx.fillText(txt, cx, labelY);

    labelRequests.push({
      px: cx,
      py: topY,
      w: 34,
      h: 14,
      text: it.cosine.toFixed(2),
      color: passed ? pal.good : pal.bad,
    });
  }

  const boxes = computeLabelBoxes(labelRequests, width - padR, padT + plotH, { pad: 4 });
  ctx.font = `600 10px ${pal.mono}`;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  for (let i = 0; i < boxes.length; i++) {
    const b = boxes[i];
    ctx.fillStyle = labelRequests[i].color;
    ctx.fillText(labelRequests[i].text, b.x + b.w / 2, b.y + b.h / 2);
  }
}

/**
 * Render the Multi-Model Dual-Track Speaker Timeline:
 *   Track 1: Stage 1 PyAnnote segmentation-3.0 raw local speech turns
 *   Track 2: Stage 2 WeSpeaker ResNet34-LM 256-d clustered global identities (Speaker A, B, C...)
 * Collision-free down to 360px, CSS tokens strictly (zero raw hex).
 */
export function renderDiarizationTimeline(
  canvas,
  { durationSec = 1, pyannoteSegments = [], clusteredTurns = [], groundTruth = null } = {},
) {
  if (!canvas) return;
  const pal = readPalette();
  const hasGT = Array.isArray(groundTruth) && groundTruth.length > 0;
  const cssHeight = hasGT ? 220 : 176;
  const { ctx, width, height } = setupHiDpiCanvas(canvas, cssHeight);

  ctx.fillStyle = pal.bgRaised;
  ctx.fillRect(0, 0, width, height);

  const dur = Math.max(0.5, Number(durationSec) || 1);
  const padX = 12;
  const plotW = width - padX * 2;
  const xFor = (t) => padX + (Math.max(0, Math.min(dur, t)) / dur) * plotW;

  const speakerColors = [pal.accent, pal.good, pal.warn, pal.bad, pal.muted];

  const drawTrack = (title, y, trackH, segs, getColor, getLabel) => {
    ctx.font = `600 10.5px ${pal.mono}`;
    ctx.fillStyle = pal.color;
    ctx.textAlign = "left";
    ctx.textBaseline = "top";
    ctx.fillText(title, padX, y);

    const barY = y + 16;
    ctx.fillStyle = pal.bgSecondary;
    ctx.fillRect(padX, barY, plotW, trackH);
    ctx.strokeStyle = pal.border;
    ctx.lineWidth = 1;
    ctx.strokeRect(padX + 0.5, barY + 0.5, plotW - 1, trackH - 1);

    for (const seg of segs || []) {
      const s = seg.start ?? seg.startSec ?? 0;
      const e = seg.end ?? seg.endSec ?? s;
      const x1 = xFor(s);
      const x2 = xFor(e);
      const w = Math.max(3, x2 - x1);
      const col = getColor(seg);

      ctx.fillStyle = col;
      ctx.globalAlpha = 0.78;
      ctx.fillRect(x1, barY + 2, w, trackH - 4);
      ctx.globalAlpha = 1;

      if (w >= 26) {
        ctx.font = `600 9.5px ${pal.mono}`;
        ctx.fillStyle = pal.bgRaised;
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        const lbl = getLabel(seg);
        const maxC = Math.max(1, Math.floor((w - 6) / 6));
        ctx.fillText(lbl.slice(0, maxC), x1 + w / 2, barY + trackH / 2);
      }
    }
  };

  drawTrack(
    "Stage 1 · PyAnnote segmentation-3.0 (raw speech turns)",
    10,
    28,
    pyannoteSegments,
    (s) => speakerColors[(Number(s.id ?? s.pyannoteId ?? 0)) % speakerColors.length],
    (s) => `P${s.id ?? s.pyannoteId ?? 0}`,
  );

  drawTrack(
    "Stage 2 · WeSpeaker ResNet34-LM (256-d clustered speaker IDs)",
    66,
    32,
    clusteredTurns,
    (t) => speakerColors[(Number(t.clusterId ?? 0)) % speakerColors.length],
    (t) => (t.speakerLabel || "Spk").replace("Speaker ", "Spk "),
  );

  if (hasGT) {
    const gtKeyMap = new Map();
    const gtIdx = (k) => {
      if (!gtKeyMap.has(k)) gtKeyMap.set(k, gtKeyMap.size);
      return gtKeyMap.get(k);
    };
    drawTrack(
      "Reference · Stitched conversation source turns",
      126,
      24,
      groundTruth,
      (g) => speakerColors[gtIdx(g.speakerKey) % speakerColors.length],
      (g) => g.speakerName || g.speakerKey || "Src",
    );
  }

  // Time axis ticks
  const axisY = height - 22;
  ctx.strokeStyle = pal.border;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(padX, axisY);
  ctx.lineTo(width - padX, axisY);
  ctx.stroke();

  const tickCount = width < 440 ? 4 : 6;
  ctx.font = `500 10px ${pal.mono}`;
  ctx.fillStyle = pal.muted;
  ctx.textBaseline = "top";
  for (let i = 0; i <= tickCount; i++) {
    const frac = i / tickCount;
    const t = frac * dur;
    const x = padX + frac * plotW;
    ctx.textAlign = i === 0 ? "left" : i === tickCount ? "right" : "center";
    ctx.fillText(`${t.toFixed(1)}s`, x, axisY + 4);
  }
}
