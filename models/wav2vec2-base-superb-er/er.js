// Front-end lifecycle-safe Web Worker clients, audio/mic helpers, pure-DOM builders, and
// theme-aware Canvas 2D renderers for Wav2Vec2-Base SUPERB Emotion Recognition
// (onnx-community/wav2vec2-base-superb-er-ONNX).
//
// Invariants:
//   - Strict outbound FIFO serialization (<= 1 in-flight op per worker) on both clients.
//   - Worker-identity guards so late messages from terminated workers never corrupt state.
//   - Fatal "error" / "messageerror" and load-phase error teardown so Retry spawns a clean worker.
//   - Immediate-reject dispose() tagged with err.isDisposed = true so Release never flashes .status.err.
//   - Live Mic Recorder stops tracks on stop / error / abort / pagehide and clears decoding in finally BEFORE callbacks.
//   - Pure DOM rendering (createTextNode / replaceChildren), zero raw hex colors, tracked ObjectURL revocation.

import {
  computeWaveformBins,
  ER_LABEL_META,
  generateProsodyProbe,
  generateSilence,
  MODEL_DTYPE,
  MODEL_SIZE_MB,
  parseWavToMono16k,
  resampleLinear,
  SAMPLE_RATE,
  sliceRangeSec,
  SUPERB_ER_LABELS,
  WHISPER_DTYPE,
  WHISPER_SIZE_MB,
} from "./er-core.mjs";

const ER_WORKER_URL = new URL("./worker.js", import.meta.url);
const WHISPER_STAGE2_WORKER_URL = new URL("../whisper-tiny-en/worker.js", import.meta.url);

function makeDisposedError(message) {
  const err = new Error(message || "Model released from memory");
  err.isDisposed = true;
  return err;
}

export function isDisposedError(err) {
  return Boolean(err && err.isDisposed === true);
}

// ── 1. Wav2Vec2-Base SUPERB ER Worker Client ─────────────────────────────────

export class SuperbErEngine {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = "wasm";
    this.dtype = MODEL_DTYPE;
    this.sizeMB = MODEL_SIZE_MB;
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
      ? this._workerFactory(ER_WORKER_URL)
      : new Worker(ER_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "Wav2Vec2 SUPERB ER worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("Wav2Vec2 SUPERB ER worker sent an unreadable message"));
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
      this.dtype = msg.dtype || MODEL_DTYPE;
      this.sizeMB = msg.sizeMB ?? MODEL_SIZE_MB;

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
      job.resolve(msg);
      this._pumpQueue();
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "Wav2Vec2 SUPERB ER worker error");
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

  /** Coalesced load() for Wav2Vec2-Base SUPERB ER (89.86 MB q4 WASM). */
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

  /** Classify a mono 16 kHz PCM clip across all 4 SUPERB IEMOCAP emotion labels in strict FIFO order. */
  classify(pcm, { audioDur = null, topK = SUPERB_ER_LABELS.length } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Wav2Vec2 SUPERB ER model is not initialised yet."));
    }
    const id = ++this._id;
    const copy = pcm instanceof Float32Array ? pcm.slice() : Float32Array.from(pcm || []);
    const payload = {
      type: "classify",
      id,
      audio: copy,
      audioDur: audioDur ?? copy.length / SAMPLE_RATE,
      topK,
    };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, transfer: [copy.buffer], resolve, reject });
      this._pumpQueue();
    });
  }

  /** Terminate the worker and immediately reject queued/in-flight/load promises with isDisposed=true. */
  dispose(reason = "Wav2Vec2 SUPERB ER released from memory") {
    this._teardownWorker(makeDisposedError(reason), { sendDispose: true });
  }
}

// ── 2. Reused Whisper-Tiny EN Stage 2 Worker Client (Multi-Model Stage 2) ────

/**
 * Lifecycle-safe FIFO Stage 2 client reusing ../whisper-tiny-en/worker.js
 * (Xenova/whisper-tiny.en, 40.85 MB q8 WASM, apache-2.0) with zero weight duplication.
 */
export class WhisperStage2Client {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = "wasm";
    this.dtype = WHISPER_DTYPE;
    this.sizeMB = WHISPER_SIZE_MB;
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
      ? this._workerFactory(WHISPER_STAGE2_WORKER_URL)
      : new Worker(WHISPER_STAGE2_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "Whisper-Tiny EN Stage 2 worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("Whisper-Tiny EN Stage 2 worker sent an unreadable message"));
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
      this.dtype = msg.dtype || WHISPER_DTYPE;
      this.sizeMB = msg.sizeMB ?? WHISPER_SIZE_MB;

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
      job.resolve(msg);
      this._pumpQueue();
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "Whisper-Tiny EN Stage 2 worker error");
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

  /** Coalesced load() for Whisper-Tiny EN Stage 2 (40.85 MB q8 WASM). */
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

  /** Transcribe audio with Stage 2 Whisper-Tiny EN in FIFO order. */
  transcribe(pcm, { audioDur = null, returnTimestamps = true } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Whisper-Tiny EN Stage 2 model is not initialised yet."));
    }
    const id = ++this._id;
    const copy = pcm instanceof Float32Array ? pcm.slice() : Float32Array.from(pcm || []);
    const payload = {
      type: "transcribe",
      id,
      audio: copy,
      audioDur: audioDur ?? copy.length / SAMPLE_RATE,
      returnTimestamps,
    };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, transfer: [copy.buffer], resolve, reject });
      this._pumpQueue();
    });
  }

  /** Terminate the Stage 2 worker and reject pending/queued ops with err.isDisposed = true. */
  dispose(reason = "Whisper-Tiny EN Stage 2 released from memory") {
    this._teardownWorker(makeDisposedError(reason), { sendDispose: true });
  }
}

// ── 3. Audio File Decoding, Preset Fetching & Live Mic Recorder ──────────────

const clipCache = new Map();

/**
 * Decode any File/Blob (direct WAV 8/16/24/32/float parser, or Web Audio AudioContext +
 * OfflineAudioContext 16 kHz mono resampling fallback).
 */
export async function decodeAudioToMono16k(fileOrBlob) {
  if (!fileOrBlob) throw new Error("Choose an audio file to decode.");
  const ab = await fileOrBlob.arrayBuffer();
  if (ab.byteLength >= 12) {
    const hdr = new Uint8Array(ab, 0, 12);
    const riff = String.fromCharCode(hdr[0], hdr[1], hdr[2], hdr[3]);
    const wave = String.fromCharCode(hdr[8], hdr[9], hdr[10], hdr[11]);
    if (riff === "RIFF" && wave === "WAVE") {
      try {
        return parseWavToMono16k(ab);
      } catch {
        // Fall through to browser Web Audio decoding for compressed WAV codecs.
      }
    }
  }
  const AudioCtx = window.AudioContext || window.webkitAudioContext;
  if (!AudioCtx) {
    throw new Error("Web Audio API is unavailable; please upload an uncompressed PCM WAV file.");
  }
  const ctx = new AudioCtx();
  try {
    const decoded = await ctx.decodeAudioData(ab.slice(0));
    const OfflineCtx = window.OfflineAudioContext || window.webkitOfflineAudioContext;
    if (OfflineCtx && decoded.duration > 0) {
      const targetFrames = Math.max(1, Math.ceil(decoded.duration * SAMPLE_RATE));
      const offline = new OfflineCtx(1, targetFrames, SAMPLE_RATE);
      const src = offline.createBufferSource();
      src.buffer = decoded;
      src.connect(offline.destination);
      src.start(0);
      const rendered = await offline.startRendering();
      return rendered.getChannelData(0).slice();
    }
    const nCh = decoded.numberOfChannels || 1;
    const len = decoded.length;
    const mono = new Float32Array(len);
    for (let ch = 0; ch < nCh; ch++) {
      const data = decoded.getChannelData(ch);
      for (let i = 0; i < len; i++) mono[i] += data[i] / nCh;
    }
    return resampleLinear(mono, decoded.sampleRate, SAMPLE_RATE);
  } finally {
    try {
      await ctx.close();
    } catch {
      // Ignore AudioContext close errors.
    }
  }
}

/** Fetch a ledgered WAV preset or synthesize deterministic JS PCM prosody as 16 kHz mono Float32Array. */
export async function fetchPresetPcm(preset) {
  if (!preset) throw new Error("Unknown audio preset.");
  if (preset.kind === "silence") {
    return generateSilence(preset.durationHint || 2.0, SAMPLE_RATE);
  }
  if (preset.kind === "prosody-calm") {
    return generateProsodyProbe("calm", preset.durationHint || 2.5, SAMPLE_RATE);
  }
  if (preset.kind === "prosody-emphatic") {
    return generateProsodyProbe("emphatic", preset.durationHint || 2.5, SAMPLE_RATE);
  }
  if (preset.kind === "prosody-subdued") {
    return generateProsodyProbe("subdued", preset.durationHint || 2.5, SAMPLE_RATE);
  }
  if (!preset.url) throw new Error("Unknown audio preset URL.");
  let base = clipCache.get(preset.url);
  if (!base) {
    const res = await fetch(preset.url);
    if (!res.ok) {
      throw new Error(
        `Could not fetch sample clip (${preset.shortLabel || preset.id}): HTTP ${res.status}`,
      );
    }
    const ab = await res.arrayBuffer();
    base = parseWavToMono16k(ab);
    clipCache.set(preset.url, base);
  }
  if (preset.startSec || preset.endSec != null) {
    return sliceRangeSec(base, preset.startSec || 0, preset.endSec, SAMPLE_RATE);
  }
  return base.slice();
}

/**
 * Live Microphone Recorder:
 *   - User-initiated MediaDevices.getUserMedia + MediaRecorder (paired with id="micBtn").
 *   - Stops tracks cleanly on stop, error, abort, and pagehide.
 *   - Clears decoding = false inside finally BEFORE invoking onFinish / onError.
 */
export function createMicRecorder({
  maxDurationSec = 10,
  mediaDevices = null,
  MediaRecorderCtor = null,
  decodeAudio = decodeAudioToMono16k,
} = {}) {
  let stream = null;
  let mediaRecorder = null;
  let chunks = [];
  let recording = false;
  let starting = false;
  let stopping = false;
  let decoding = false;
  let sessionGen = 0;
  let tickTimer = null;
  let maxTimer = null;
  let startedAt = 0;
  let stopPromise = null;

  function releaseTracks(mediaStream) {
    if (!mediaStream) return;
    for (const track of mediaStream.getTracks?.() || []) {
      try {
        track.stop();
      } catch {
        // Ignore already-stopped track.
      }
    }
  }

  function clearTimers() {
    if (tickTimer) {
      clearInterval(tickTimer);
      tickTimer = null;
    }
    if (maxTimer) {
      clearTimeout(maxTimer);
      maxTimer = null;
    }
  }

  function cleanupHardware() {
    clearTimers();
    if (stream) {
      releaseTracks(stream);
      stream = null;
    }
    recording = false;
    starting = false;
    stopping = false;
  }

  async function start({ onTick, onFinish, onError } = {}) {
    if (recording || starting || stopping || decoding) return false;
    const md = mediaDevices || (typeof navigator !== "undefined" ? navigator.mediaDevices : null);
    if (!md || typeof md.getUserMedia !== "function") {
      throw new Error(
        "Microphone capture requires a secure context (HTTPS or localhost) with MediaDevices support.",
      );
    }
    const Recorder = MediaRecorderCtor ||
      (typeof MediaRecorder !== "undefined" ? MediaRecorder : null);
    if (typeof Recorder !== "function") {
      throw new Error("MediaRecorder is unavailable in this browser; use file upload or presets.");
    }

    starting = true;
    const myGen = ++sessionGen;
    let acquired = null;

    try {
      try {
        acquired = await md.getUserMedia({
          audio: {
            channelCount: 1,
            echoCancellation: true,
            noiseSuppression: true,
            autoGainControl: true,
          },
        });
      } catch (err) {
        const name = err?.name || "";
        if (name === "NotAllowedError" || name === "PermissionDeniedError") {
          throw new Error(
            "Microphone permission was denied. Allow mic access or use presets/file upload.",
          );
        }
        if (name === "NotFoundError" || name === "DevicesNotFoundError") {
          throw new Error(
            "No microphone device detected. Use the sample clips or upload an audio file.",
          );
        }
        throw new Error(`Microphone unavailable: ${err?.message ?? err}`);
      }

      if (myGen !== sessionGen) {
        releaseTracks(acquired);
        starting = false;
        return false;
      }

      stream = acquired;
      chunks = [];
      startedAt = performance.now();

      const rec = new Recorder(stream);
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
        if (myGen !== sessionGen) return;
        if (e.data && e.data.size > 0) chunks.push(e.data);
      });

      rec.addEventListener("error", (e) => {
        chunks = [];
        if (mediaRecorder === rec) mediaRecorder = null;
        cleanupHardware();
        const err = e?.error || new Error("Microphone recorder encountered a runtime error.");
        if (myGen === sessionGen) onError?.(err);
        resolveStop(null);
      });

      rec.addEventListener("stop", async () => {
        const captured = chunks;
        chunks = [];
        if (mediaRecorder === rec) mediaRecorder = null;
        cleanupHardware();
        if (myGen !== sessionGen) {
          resolveStop(null);
          return;
        }
        if (!captured.length) {
          onFinish?.(null);
          resolveStop(null);
          return;
        }
        decoding = true;
        let pcm = null;
        let decodeErr = null;
        try {
          const blob = new Blob(captured, { type: captured[0]?.type || "audio/webm" });
          pcm = await decodeAudio(blob);
        } catch (err) {
          decodeErr = err;
        } finally {
          decoding = false;
        }
        if (myGen !== sessionGen) {
          resolveStop(null);
          return;
        }
        if (decodeErr) {
          onError?.(decodeErr);
          resolveStop(null);
          return;
        }
        onFinish?.(pcm);
        resolveStop(pcm);
      });

      rec.start(100);
      recording = true;
      starting = false;

      tickTimer = setInterval(() => {
        if (myGen !== sessionGen) return;
        const sec = (performance.now() - startedAt) / 1000;
        onTick?.(Math.min(maxDurationSec, sec), maxDurationSec);
      }, 100);

      maxTimer = setTimeout(() => {
        if (recording && myGen === sessionGen) {
          void stop();
        }
      }, maxDurationSec * 1000);

      return true;
    } catch (err) {
      if (acquired && acquired !== stream) releaseTracks(acquired);
      cleanupHardware();
      throw err;
    }
  }

  async function stop() {
    if (starting && !recording) {
      sessionGen += 1;
      cleanupHardware();
      return null;
    }
    clearTimers();
    const rec = mediaRecorder;
    if (!rec || !recording) {
      cleanupHardware();
      return null;
    }
    stopping = true;
    try {
      if (rec.state !== "inactive") {
        rec.stop();
      } else {
        cleanupHardware();
        return null;
      }
    } catch {
      cleanupHardware();
      return null;
    }
    return stopPromise ? await stopPromise : null;
  }

  function abort() {
    sessionGen += 1;
    chunks = [];
    const rec = mediaRecorder;
    mediaRecorder = null;
    try {
      if (rec && rec.state !== "inactive") rec.stop();
    } catch {
      // Ignore stop error during abort.
    }
    cleanupHardware();
  }

  return {
    get isRecording() {
      return recording;
    },
    get isPending() {
      return starting || stopping || decoding;
    },
    start,
    stop,
    abort,
  };
}

/**
 * Bind accessible drag-and-drop hover & drop handling on a dropzone without calling
 * stopPropagation() so media-input-enhance.js overlay dismissal continues to work cleanly.
 */
export function bindDropZone(dropZone, onFiles) {
  if (!dropZone) return () => {};
  const clearHover = () => dropZone.classList.remove("is-drag");
  const onEnter = (e) => {
    e.preventDefault();
    dropZone.classList.add("is-drag");
  };
  const onOver = (e) => {
    e.preventDefault();
    dropZone.classList.add("is-drag");
  };
  const onLeave = (e) => {
    if (!e.relatedTarget || !dropZone.contains(e.relatedTarget)) {
      clearHover();
    }
  };
  const onDrop = (e) => {
    e.preventDefault();
    clearHover();
    const files = e.dataTransfer?.files;
    if (files?.length) onFiles?.(files);
  };

  dropZone.addEventListener("dragenter", onEnter);
  dropZone.addEventListener("dragover", onOver);
  dropZone.addEventListener("dragleave", onLeave);
  dropZone.addEventListener("drop", onDrop);
  window.addEventListener("drop", clearHover, true);
  window.addEventListener("dragend", clearHover, true);

  return () => {
    dropZone.removeEventListener("dragenter", onEnter);
    dropZone.removeEventListener("dragover", onOver);
    dropZone.removeEventListener("dragleave", onLeave);
    dropZone.removeEventListener("drop", onDrop);
    window.removeEventListener("drop", clearHover, true);
    window.removeEventListener("dragend", clearHover, true);
  };
}

/** Format honest status copy for createModelLoader onDispose(reason) transitions. */
export function formatDisposeStatus(stageLabel, reason = "", siblingNote = "") {
  const r = String(reason || "");
  if (/failed/i.test(r)) return null;
  if (/clear/i.test(r)) return `${stageLabel} cached files cleared from browser storage.`;
  if (/updat/i.test(r)) return `${stageLabel} updating to newer model revision…`;
  return siblingNote
    ? `${stageLabel} released from memory. ${siblingNote}`
    : `${stageLabel} released from memory — files stay cached locally.`;
}

// ── 4. Tracked Blob & ObjectURL Lifecycle ────────────────────────────────────

const pendingDownloads = new Set();
const activeAudioUrls = new Set();

export function pcmToWavUrl(pcm, encodeWavFn, sampleRate = SAMPLE_RATE) {
  const wav = encodeWavFn(pcm, sampleRate);
  const url = URL.createObjectURL(new Blob([wav], { type: "audio/wav" }));
  activeAudioUrls.add(url);
  return url;
}

export function revokeAudioUrl(url) {
  if (!url) return;
  activeAudioUrls.delete(url);
  try {
    URL.revokeObjectURL(url);
  } catch {
    // Ignore already revoked URL.
  }
}

export function triggerBlobDownload(filename, content, mimeType = "text/plain;charset=utf-8") {
  const blob = content instanceof Blob ? content : new Blob([content], { type: mimeType });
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
      // Ignore already revoked URL.
    }
  }, 4000);
  pendingDownloads.add(entry);
  return url;
}

export function revokePendingDownloads() {
  for (const entry of pendingDownloads) {
    clearTimeout(entry.timer);
    try {
      URL.revokeObjectURL(entry.url);
    } catch {
      // Ignore.
    }
  }
  pendingDownloads.clear();
  for (const url of activeAudioUrls) {
    try {
      URL.revokeObjectURL(url);
    } catch {
      // Ignore.
    }
  }
  activeAudioUrls.clear();
}

// ── 5. Pure DOM Helpers, 4-Class Affect Meter & Probability Bars ─────────────

export function el(tag, props = null, ...children) {
  const node = document.createElement(tag);
  if (props) {
    for (const [k, v] of Object.entries(props)) {
      if (v == null) continue;
      if (k === "className") node.className = v;
      else if (k === "textContent") node.textContent = v;
      else if (k === "dataset" && typeof v === "object") {
        for (const [dk, dv] of Object.entries(v)) {
          if (dv != null) node.dataset[dk] = String(dv);
        }
      } else if (k === "style" && typeof v === "object") {
        for (const [sk, sv] of Object.entries(v)) {
          if (sv != null) node.style[sk] = String(sv);
        }
      } else if (k in node && k !== "list") {
        node[k] = v;
      } else {
        node.setAttribute(k, String(v));
      }
    }
  }
  for (const c of children.flat()) {
    if (c == null) continue;
    node.append(typeof c === "string" ? document.createTextNode(c) : c);
  }
  return node;
}

export async function yieldToMain() {
  if (
    typeof window !== "undefined" && window.scheduler &&
    typeof window.scheduler.yield === "function"
  ) {
    await window.scheduler.yield();
    return;
  }
  await new Promise((resolve) => setTimeout(resolve, 0));
}

/** Render the 4-class SUPERB IEMOCAP vocal affect meter grid (neu, hap, ang, sad). */
export function renderAffectMeter(container, scores = null) {
  if (!container) return;
  const byLabel = new Map((scores || []).map((s) => [s.label, s.score]));
  const top = scores?.[0] || null;
  const frag = document.createDocumentFragment();

  for (const code of SUPERB_ER_LABELS) {
    const meta = ER_LABEL_META[code];
    const score = byLabel.get(code) ?? null;
    const isTop = Boolean(top && top.label === code && score != null && score > 0);
    const pct = score != null ? Math.max(0, Math.min(100, score * 100)) : 0;

    let cls = "er-affect-cell";
    if (isTop) {
      cls += code === "ang" ? " is-winner is-alert" : " is-winner";
    }

    const fill = el("div", {
      className: isTop
        ? code === "ang" ? "er-bar-fill is-alert" : "er-bar-fill is-top"
        : "er-bar-fill",
      style: { width: `${pct.toFixed(1)}%` },
    });

    frag.append(
      el(
        "div",
        { className: cls, dataset: { label: code } },
        el(
          "div",
          { className: "er-affect-head" },
          el("span", { className: "er-affect-code", textContent: code }),
          el("span", { className: "er-affect-name", textContent: meta.name }),
        ),
        el("strong", {
          className: "er-affect-score",
          textContent: score != null ? `${pct.toFixed(2)}%` : "–",
        }),
        el("div", { className: "er-bar-track" }, fill),
        el("span", { className: "er-affect-cue", textContent: meta.cue }),
      ),
    );
  }
  container.replaceChildren(frag);
}

/** Render ranked 4-class IEMOCAP probability bars cleanly with pure DOM nodes. */
export function renderScoreBars(
  container,
  scores = [],
  { emptyText = "Run classification to inspect all 4 SUPERB IEMOCAP class probabilities." } = {},
) {
  if (!container) return;
  if (!scores || !scores.length) {
    container.replaceChildren(el("p", { className: "muted", textContent: emptyText }));
    return;
  }
  const frag = document.createDocumentFragment();
  scores.forEach((item, idx) => {
    const meta = ER_LABEL_META[item.label];
    const labelText = meta ? `${item.label} · ${meta.name}` : item.label;
    const pct = Math.max(0, Math.min(100, Number(item.score || 0) * 100));
    const fill = el("div", {
      className: idx === 0
        ? item.label === "ang" ? "er-bar-fill is-alert" : "er-bar-fill is-top"
        : "er-bar-fill",
      style: { width: `${pct.toFixed(1)}%` },
    });
    frag.append(
      el(
        "div",
        { className: "er-bar-row" },
        el(
          "div",
          { className: "er-bar-head" },
          el("span", { className: "mono", textContent: labelText }),
          el("strong", {
            className: idx === 0 ? (item.label === "ang" ? "bad" : "good") : "",
            textContent: `${pct.toFixed(2)}%`,
          }),
        ),
        el("div", { className: "er-bar-track" }, fill),
      ),
    );
  });
  container.replaceChildren(frag);
}

// ── 6. Theme-Aware Canvas 2D Renderers (Design Tokens Only — Zero Raw Hex) ───

function readThemeTokens() {
  const cs = getComputedStyle(document.documentElement);
  const get = (name, fallback) => cs.getPropertyValue(name).trim() || fallback;
  return {
    bgRaised: get("--bg-raised", "Canvas"),
    bgSecondary: get("--bg-secondary", "Canvas"),
    border: get("--border", "GrayText"),
    color: get("--color", "CanvasText"),
    muted: get("--muted", "GrayText"),
    accent: get("--accent", "Highlight"),
    good: get("--good", "Highlight"),
    warn: get("--warn", "Highlight"),
    bad: get("--bad", "Mark"),
    mono: get("--font-mono", "ui-monospace, monospace"),
  };
}

/** Draw interactive waveform with playhead scrub cursor and optional active window band. */
export function drawWaveform(
  canvas,
  pcm,
  { playFraction = null, windowStartFrac = null, windowEndFrac = null } = {},
) {
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const t = readThemeTokens();
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = t.bgRaised;
  ctx.fillRect(0, 0, w, h);

  if (windowStartFrac != null && windowEndFrac != null && windowEndFrac > windowStartFrac) {
    ctx.save();
    ctx.globalAlpha = 0.16;
    ctx.fillStyle = t.accent;
    const x0 = Math.max(0, windowStartFrac * w);
    const x1 = Math.min(w, windowEndFrac * w);
    ctx.fillRect(x0, 0, Math.max(2, x1 - x0), h);
    ctx.restore();
  }

  ctx.strokeStyle = t.border;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(0, h / 2);
  ctx.lineTo(w, h / 2);
  ctx.stroke();

  if (!pcm || !pcm.length) return;
  const numBins = Math.min(180, Math.max(48, Math.floor(w / 4)));
  const { peaks } = computeWaveformBins(pcm, numBins);
  const barW = w / numBins;
  const maxAmp = Math.max(0.15, ...peaks);

  for (let i = 0; i < numBins; i++) {
    const frac = i / numBins;
    const amp = (peaks[i] / maxAmp) * (h * 0.44);
    const x = i * barW;
    const bw = Math.max(1.5, barW * 0.72);
    const inWin = windowStartFrac != null && windowEndFrac != null &&
      frac >= windowStartFrac && frac <= windowEndFrac;
    const played = playFraction != null && frac <= playFraction;
    ctx.fillStyle = inWin ? t.good : played ? t.accent : t.muted;
    ctx.fillRect(x, h / 2 - amp, bw, Math.max(2, amp * 2));
  }

  if (playFraction != null && Number.isFinite(playFraction)) {
    const px = Math.max(1, Math.min(w - 1, playFraction * w));
    ctx.strokeStyle = t.bad;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(px, 0);
    ctx.lineTo(px, h);
    ctx.stroke();
  }
}

/** Render Wav2Vec2's 20 ms CNN frame RMS energy bars + ZCR contour on Canvas 2D. */
export function drawCnnEnvelope(
  canvas,
  env,
  { highlightStartFrac = null, highlightEndFrac = null } = {},
) {
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const t = readThemeTokens();
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = t.bgRaised;
  ctx.fillRect(0, 0, w, h);

  const padL = 48;
  const padR = 14;
  const padT = 18;
  const padB = 26;
  const plotW = Math.max(40, w - padL - padR);
  const plotH = Math.max(40, h - padT - padB);

  if (!env || !env.frames) {
    ctx.fillStyle = t.muted;
    ctx.font = `12px ${t.mono}`;
    ctx.textAlign = "center";
    ctx.fillText("Load audio (>= 25 ms) to inspect 20 ms CNN frames", w / 2, h / 2);
    return;
  }

  if (
    highlightStartFrac != null && highlightEndFrac != null && highlightEndFrac > highlightStartFrac
  ) {
    ctx.save();
    ctx.globalAlpha = 0.14;
    ctx.fillStyle = t.good;
    const x0 = padL + Math.max(0, highlightStartFrac) * plotW;
    const x1 = padL + Math.min(1, highlightEndFrac) * plotW;
    ctx.fillRect(x0, padT, Math.max(2, x1 - x0), plotH);
    ctx.restore();
  }

  const maxRms = Math.max(0.02, env.maxRms || 0);
  const barW = plotW / env.frames;
  for (let f = 0; f < env.frames; f++) {
    const x = padL + f * barW;
    const norm = Math.min(1, env.rms[f] / maxRms);
    const bh = Math.max(1, norm * plotH);
    ctx.fillStyle = norm > 0.65 ? t.good : norm > 0.25 ? t.accent : t.muted;
    ctx.fillRect(x, padT + plotH - bh, Math.max(1.2, barW * 0.78), bh);
  }

  ctx.strokeStyle = t.warn;
  ctx.lineWidth = 1.6;
  ctx.beginPath();
  for (let f = 0; f < env.frames; f++) {
    const x = padL + (f + 0.5) * barW;
    const y = padT + plotH - Math.min(1, env.zcr[f] * 2) * plotH;
    if (f === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.stroke();

  ctx.strokeStyle = t.border;
  ctx.lineWidth = 1;
  ctx.strokeRect(padL, padT, plotW, plotH);

  ctx.fillStyle = t.muted;
  ctx.font = `10px ${t.mono}`;
  ctx.textAlign = "right";
  ctx.fillText("RMS", padL - 6, padT + 9);
  ctx.fillText("0.0", padL - 6, padT + plotH);
  ctx.textAlign = "left";
  ctx.fillText("Frame 0", padL, h - 7);
  ctx.textAlign = "center";
  ctx.fillText(
    `${env.frames} CNN frames @ 50 Hz (20 ms hop · bars=RMS, line=ZCR)`,
    padL + plotW / 2,
    h - 7,
  );
  ctx.textAlign = "right";
  ctx.fillText(`${(env.frames / env.frameRateHz).toFixed(2)}s`, padL + plotW, h - 7);
}

/**
 * Plot Basics sliding-window 4-class affect timeline (neu, hap, ang, sad) over speech turns
 * against the full-clip pooled reference line.
 */
export function drawAffectTimeline(canvas, windowPoints = [], fullResult = null, totalDurSec = 1) {
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const t = readThemeTokens();
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = t.bgRaised;
  ctx.fillRect(0, 0, w, h);

  const padL = 50;
  const padR = 24;
  const padT = 26;
  const padB = 38;
  const plotW = Math.max(40, w - padL - padR);
  const plotH = Math.max(40, h - padT - padB);

  ctx.strokeStyle = t.border;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(padL, padT);
  ctx.lineTo(padL, padT + plotH);
  ctx.lineTo(padL + plotW, padT + plotH);
  ctx.stroke();

  ctx.fillStyle = t.muted;
  ctx.font = `11px ${t.mono}`;
  ctx.textAlign = "right";
  ctx.fillText("100%", padL - 6, padT + 8);
  ctx.fillText("50%", padL - 6, padT + plotH / 2 + 3);
  ctx.fillText("0%", padL - 6, padT + plotH + 3);
  ctx.textAlign = "center";
  ctx.fillText(
    "Window midpoint (s) · ang (bad) · hap (good) · neu (accent) · sad (warn)",
    padL + plotW / 2,
    h - 8,
  );

  if (!windowPoints.length) {
    ctx.fillStyle = t.muted;
    ctx.font = `13px ${t.mono}`;
    ctx.fillText(
      "Run the sliding-window timeline to compare full-clip pooling vs 2.0 s speech turns",
      padL + plotW / 2,
      padT + plotH / 2,
    );
    return;
  }

  const maxT = Math.max(totalDurSec || 1, ...windowPoints.map((p) => p.endSec || 0));
  const toX = (sec) => padL + Math.max(0, Math.min(1, sec / maxT)) * plotW;
  const toY = (prob) => padT + plotH - Math.max(0, Math.min(1, prob)) * plotH;

  if (fullResult && Number.isFinite(fullResult.topScore)) {
    const refY = toY(fullResult.topScore);
    ctx.save();
    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = t.muted;
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.moveTo(padL, refY);
    ctx.lineTo(padL + plotW, refY);
    ctx.stroke();
    ctx.restore();
    ctx.fillStyle = t.muted;
    ctx.textAlign = "left";
    ctx.font = `10px ${t.mono}`;
    ctx.fillText(
      `Full clip: ${fullResult.topLabel} ${(fullResult.topScore * 100).toFixed(0)}%`,
      padL + 6,
      Math.max(padT + 11, refY - 4),
    );
  }

  const seriesCfg = [
    { key: "ang", color: t.bad, dash: [] },
    { key: "hap", color: t.good, dash: [] },
    { key: "neu", color: t.accent, dash: [6, 3] },
    { key: "sad", color: t.warn, dash: [3, 3] },
  ];

  for (const s of seriesCfg) {
    ctx.save();
    if (s.dash.length) ctx.setLineDash(s.dash);
    ctx.strokeStyle = s.color;
    ctx.lineWidth = 2.1;
    ctx.beginPath();
    windowPoints.forEach((pt, idx) => {
      const x = toX(pt.centerSec);
      const y = toY(pt.byLabel?.[s.key] ?? 0);
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
    ctx.restore();
  }

  for (const pt of windowPoints) {
    const x = toX(pt.centerSec);
    const y = toY(pt.topScore);
    const dotColor = pt.topLabel === "ang"
      ? t.bad
      : pt.topLabel === "hap"
      ? t.good
      : pt.topLabel === "sad"
      ? t.warn
      : t.accent;
    ctx.fillStyle = dotColor;
    ctx.beginPath();
    ctx.arc(x, y, 4.2, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = t.color;
    ctx.font = `10px ${t.mono}`;
    ctx.textAlign = "center";
    ctx.fillText(pt.topLabel, x, Math.max(13, y - 8));
  }
}

/** Plot Wild acoustic stress diagnostic scoreboard (clean vs perturbed confidence & flips). */
export function drawStressChart(canvas, entries = []) {
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const t = readThemeTokens();
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = t.bgRaised;
  ctx.fillRect(0, 0, w, h);

  const padL = 46;
  const padR = 18;
  const padT = 26;
  const padB = 42;
  const plotW = Math.max(40, w - padL - padR);
  const plotH = Math.max(40, h - padT - padB);

  ctx.strokeStyle = t.border;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(padL, padT);
  ctx.lineTo(padL, padT + plotH);
  ctx.lineTo(padL + plotW, padT + plotH);
  ctx.stroke();

  ctx.fillStyle = t.muted;
  ctx.font = `10px ${t.mono}`;
  ctx.textAlign = "right";
  ctx.fillText("100%", padL - 6, padT + 8);
  ctx.fillText("50%", padL - 6, padT + plotH / 2 + 3);
  ctx.fillText("0%", padL - 6, padT + plotH + 3);

  if (!entries.length) {
    ctx.textAlign = "center";
    ctx.font = `12px ${t.mono}`;
    ctx.fillText(
      "Run conditions above to chart affect stability vs flip thresholds",
      padL + plotW / 2,
      padT + plotH / 2,
    );
    return;
  }

  const slot = plotW / entries.length;
  const bw = Math.max(12, Math.min(44, slot * 0.62));
  entries.forEach((e, i) => {
    const cx = padL + (i + 0.5) * slot;
    const bh = Math.max(3, Math.min(1, e.topScore || 0) * plotH);
    const y = padT + plotH - bh;
    ctx.fillStyle = e.isTrap ? t.warn : e.sameTop1 ? t.good : t.bad;
    ctx.fillRect(cx - bw / 2, y, bw, bh);

    ctx.fillStyle = t.color;
    ctx.textAlign = "center";
    ctx.font = `10px ${t.mono}`;
    ctx.fillText(e.topLabel, cx, Math.max(12, y - 6));
    ctx.fillStyle = t.muted;
    ctx.fillText(e.shortId, cx, padT + plotH + 15);
  });

  ctx.fillStyle = t.muted;
  ctx.textAlign = "center";
  ctx.fillText(
    "Green = matched baseline · Red = affect flipped · Amber = silence trap",
    padL + plotW / 2,
    h - 7,
  );
}
