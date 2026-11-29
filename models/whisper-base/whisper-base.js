// Front-end lifecycle-safe Web Worker clients, audio/mic helpers, and Canvas 2D renderers
// for OpenAI Whisper-Base Multilingual (Xenova/whisper-base).
//
// Invariants:
//   - Strict outbound FIFO serialization (<= 1 in-flight op per worker) on both clients.
//   - Worker-identity guards so late messages from terminated workers never corrupt state.
//   - Fatal "error" / "messageerror" and load-phase error teardown so Retry spawns a clean worker.
//   - Immediate-reject dispose() tagged with err.isDisposed = true so Release never flashes .status.err.
//   - Live Mic Recorder tracks stopping and stops tracks on stop / error / abort / pagehide.
//   - DOM-only element construction (createTextNode/replaceChildren), zero raw hex colors, tracked ObjectURL revocation on pagehide.

import {
  computeWaveformBins,
  languageDisplayName,
  MODEL_DTYPE,
  MODEL_SIZE_MB,
  NLI_DTYPE,
  NLI_SIZE_MB,
  parseWavToMono16k,
  resampleLinear,
  SAMPLE_RATE,
  sliceDurationSec,
} from "./whisper-base-core.mjs";

const WHISPER_WORKER_URL = new URL("./worker.js", import.meta.url);
const ZERO_SHOT_WORKER_URL = new URL("../../models/zero-shot-text/worker.js", import.meta.url);

function makeDisposedError(message) {
  const err = new Error(message || "Model released from memory");
  err.isDisposed = true;
  return err;
}

export function isDisposedError(err) {
  return Boolean(err && err.isDisposed === true);
}

// ── 1. Whisper-Base Multilingual Worker Client ────────────────────────────────

export class WhisperBaseEngine {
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
      ? this._workerFactory(WHISPER_WORKER_URL)
      : new Worker(WHISPER_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "Whisper-Base worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("Whisper-Base worker sent an unreadable message"));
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

      const info = {
        device: this.device,
        dtype: this.dtype,
        sizeMB: this.sizeMB,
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
      const err = new Error(msg.message || "Whisper-Base worker error");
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

  /** Coalesced load() for Whisper-Base Multilingual (76.91 MB q8 WASM). */
  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) {
      return Promise.resolve({
        device: this.device,
        dtype: this.dtype,
        sizeMB: this.sizeMB,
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

  /** Transcribe or translate a mono 16 kHz PCM clip off-main-thread in strict FIFO order. */
  transcribe(
    pcm,
    {
      audioDur = null,
      language = "auto",
      task = "transcribe",
      detectLanguage = true,
      returnTimestamps = true,
      chunkLengthS = 30,
      strideLengthS = 5,
      maxNewTokens = 0,
      noRepeatNgramSize = 3,
    } = {},
  ) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Whisper-Base model is not initialised yet."));
    }
    const id = ++this._id;
    const copy = pcm instanceof Float32Array ? pcm.slice() : Float32Array.from(pcm || []);
    const payload = {
      type: "transcribe",
      id,
      audio: copy,
      audioDur: audioDur ?? copy.length / SAMPLE_RATE,
      language,
      task,
      detectLanguage,
      returnTimestamps,
      chunkLengthS,
      strideLengthS,
      maxNewTokens,
      noRepeatNgramSize,
    };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, transfer: [copy.buffer], resolve, reject });
      this._pumpQueue();
    });
  }

  /** Terminate the worker and immediately reject queued/in-flight/load promises with isDisposed=true. */
  dispose(reason = "Whisper-Base released from memory") {
    this._teardownWorker(makeDisposedError(reason), { sendDispose: true });
  }
}

// ── 2. Reused DeBERTa-v3 Zero-Shot NLI Worker Client (Multi-Model Stage 2) ───

/**
 * Lifecycle-safe FIFO Stage 2 client reusing ../../models/zero-shot-text/worker.js
 * (Xenova/nli-deberta-v3-xsmall, 87.3 MB q8 WASM, apache-2.0) with zero weight duplication.
 */
export class ZeroShotNliClient {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = "wasm";
    this.dtype = NLI_DTYPE;
    this.sizeMB = NLI_SIZE_MB;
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
      ? this._workerFactory(ZERO_SHOT_WORKER_URL)
      : new Worker(ZERO_SHOT_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "Zero-Shot NLI Stage 2 worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("Zero-Shot NLI Stage 2 worker sent an unreadable message"));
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
    this.worker.postMessage(job.payload);
  }

  _onMessage(msg) {
    if (!msg || typeof msg !== "object") return;

    if (msg.type === "progress") {
      this.onProgress?.(msg.p);
    } else if (msg.type === "ready") {
      this.ready = true;
      this._loading = false;
      this.device = msg.device || "wasm";
      this.dtype = msg.dtype || NLI_DTYPE;
      this.sizeMB = msg.sizeMB ?? NLI_SIZE_MB;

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
      const err = new Error(msg.message || "Zero-Shot NLI Stage 2 worker error");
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

  /** Coalesced load() for DeBERTa-v3 Zero-Shot NLI Stage 2 (87.3 MB q8 WASM). */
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

  /** Run Stage 2 Zero-Shot NLI intent classification on transcribed/translated text in FIFO order. */
  classify(text, labels, { multiLabel = false } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("DeBERTa-v3 NLI Stage 2 model is not initialised yet."));
    }
    const id = ++this._id;
    const payload = {
      type: "run",
      id,
      text: String(text ?? ""),
      labels: Array.isArray(labels) ? labels : [],
      multiLabel: Boolean(multiLabel),
    };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, resolve, reject });
      this._pumpQueue();
    });
  }

  /** Terminate the Stage 2 worker and reject pending/queued ops with err.isDisposed = true. */
  dispose(reason = "DeBERTa-v3 NLI Stage 2 released from memory") {
    this._teardownWorker(makeDisposedError(reason));
  }
}

// ── 3. Audio File Decoding, Preset Fetching & Live Mic Recorder ──────────────

const clipCache = new Map();

/** Decode any File/Blob (direct WAV 8/16/24/32/float, or AudioContext.decodeAudioData fallback). */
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
        // Fall through to browser Web Audio decodeAudioData for compressed WAV codecs.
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

/** Fetch and cache a ledgered sample WAV preset as 16 kHz mono Float32Array PCM. */
export async function fetchPresetPcm(preset) {
  if (!preset || !preset.url) throw new Error("Unknown audio preset.");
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
  return preset.sliceSec ? sliceDurationSec(base, preset.sliceSec, SAMPLE_RATE) : base.slice();
}

/**
 * Live Microphone Recorder:
 *   - Uses MediaDevices.getUserMedia + MediaRecorder (paired with id="micBtn").
 *   - Stops tracks cleanly on stop, error, abort, and pagehide.
 *   - Tracks stopping and clears decoding = false inside finally BEFORE invoking onFinish / onError.
 */
export function createMicRecorder({
  maxDurationSec = 25,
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
 * Bind accessible drag-and-drop hover & drop handling on a dropzone without blocking
 * media-input-enhance.js overlay dismissal (calls preventDefault without stopPropagation)
 * and registers capture-phase window drop/dragend cleanup.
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

/** Parse comma-separated candidate labels into a clean unique non-empty list. */
export function parseCandidateLabels(raw) {
  const seen = new Set();
  const out = [];
  for (const part of String(raw ?? "").split(",")) {
    const clean = part.trim();
    if (!clean) continue;
    const key = clean.toLowerCase();
    if (seen.has(key)) continue;
    seen.add(key);
    out.push(clean);
  }
  return out;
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

// ── 5. Pure DOM Helpers, Token Pills, Language Bars & Yielding ───────────────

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

export function renderPromptTokens(container, promptTokens = []) {
  if (!container) return;
  if (!Array.isArray(promptTokens) || !promptTokens.length) {
    container.replaceChildren(
      el("span", {
        className: "muted",
        textContent: "Decoder prefix tokens appear after a run.",
      }),
    );
    return;
  }
  const frag = document.createDocumentFragment();
  for (const pt of promptTokens) {
    const cls = pt.role === "lang"
      ? "wb-token-pill is-lang"
      : pt.role === "task"
      ? "wb-token-pill is-task"
      : "wb-token-pill";
    frag.append(
      el(
        "span",
        { className: cls },
        el("span", { textContent: pt.token }),
        pt.id != null ? el("span", { className: "wb-token-id", textContent: `#${pt.id}` }) : null,
      ),
    );
  }
  container.replaceChildren(frag);
}

export function renderLangBars(container, langProbs = [], usedLanguage = null) {
  if (!container) return;
  if (!Array.isArray(langProbs) || !langProbs.length) {
    container.replaceChildren(
      el("p", {
        className: "muted",
        textContent:
          "Run transcription or translation to inspect Whisper-Base's 99-language softmax.",
      }),
    );
    return;
  }
  const frag = document.createDocumentFragment();
  langProbs.slice(0, 6).forEach((item, idx) => {
    const pct = Math.max(0, Math.min(100, Number(item.prob || 0) * 100));
    const isUsed = usedLanguage && item.code === usedLanguage;
    const labelText = `${languageDisplayName(item.code)} (<|${item.code}|>)${
      isUsed ? " · active" : ""
    }`;
    const fill = el("div", {
      className: idx === 0 ? "wb-bar-fill is-top" : "wb-bar-fill",
      style: { width: `${pct.toFixed(1)}%` },
    });
    frag.append(
      el(
        "div",
        { className: "wb-bar-row" },
        el(
          "div",
          { className: "wb-bar-head" },
          el("span", { textContent: labelText }),
          el("strong", { className: idx === 0 ? "good" : "", textContent: `${pct.toFixed(1)}%` }),
        ),
        el("div", { className: "wb-bar-track" }, fill),
      ),
    );
  });
  container.replaceChildren(frag);
}

export function renderWordDiff(container, ops = []) {
  const frag = document.createDocumentFragment();
  if (!ops.length) {
    frag.append(
      el("span", {
        className: "muted",
        textContent: "Run a condition to inspect word-level diff.",
      }),
    );
    container.replaceChildren(frag);
    return;
  }
  ops.forEach((op, idx) => {
    if (idx > 0) frag.append(document.createTextNode(" "));
    if (op.kind === "equal") {
      frag.append(el("span", { className: "wb-diff-eq", textContent: op.hyp }));
    } else if (op.kind === "sub") {
      frag.append(
        el(
          "span",
          { className: "wb-diff-sub", title: `Substituted "${op.ref}" -> "${op.hyp}"` },
          el("del", { textContent: op.ref }),
          document.createTextNode("→"),
          el("ins", { textContent: op.hyp }),
        ),
      );
    } else if (op.kind === "del") {
      frag.append(
        el("del", { className: "wb-diff-del", title: "Deleted word", textContent: op.ref }),
      );
    } else if (op.kind === "ins") {
      frag.append(
        el("ins", { className: "wb-diff-ins", title: "Inserted word", textContent: op.hyp }),
      );
    }
  });
  container.replaceChildren(frag);
}

/** Render ranked Stage 2 Zero-Shot scores and dynamic res.classNames NLI breakdown. */
export function renderNliResults(scoresContainer, nliContainer, result) {
  const scored = Array.isArray(result?.scored) ? result.scored : [];
  const nli = Array.isArray(result?.nli) ? result.nli : [];
  const classNames = Array.isArray(result?.classNames) && result.classNames.length
    ? result.classNames
    : ["contradiction", "neutral", "entailment"];

  if (!scored.length) {
    scoresContainer.replaceChildren(
      el("p", {
        className: "muted",
        textContent: "Run Stage 1 → Stage 2 to route this utterance.",
      }),
    );
    nliContainer.replaceChildren(
      el("p", { className: "muted", textContent: "Run Stage 2 to inspect raw NLI logits." }),
    );
    return;
  }

  const scoreFrag = document.createDocumentFragment();
  scored.forEach((item, idx) => {
    const pct = Math.max(0, Math.min(100, Number(item.score || 0) * 100));
    const fill = el("div", {
      className: idx === 0 ? "wb-bar-fill is-top" : "wb-bar-fill",
      style: { width: `${pct.toFixed(1)}%` },
    });
    scoreFrag.append(
      el(
        "div",
        { className: "wb-bar-row" },
        el(
          "div",
          { className: "wb-bar-head" },
          el("span", { textContent: item.label }),
          el("strong", { className: idx === 0 ? "good" : "", textContent: `${pct.toFixed(1)}%` }),
        ),
        el("div", { className: "wb-bar-track" }, fill),
      ),
    );
  });
  scoresContainer.replaceChildren(scoreFrag);

  const theadRow = el(
    "tr",
    null,
    el("th", { scope: "col", textContent: "Candidate label" }),
    ...classNames.map((name) => el("th", { scope: "col", textContent: String(name) })),
  );
  const tbodyRows = nli.map((row) =>
    el(
      "tr",
      null,
      el("td", null, el("strong", { textContent: row.label })),
      ...classNames.map((_name, i) => {
        const prob = Number(row?.probs?.[i] ?? 0) * 100;
        const logit = Number(row?.logits?.[i] ?? 0);
        return el("td", {
          className: "mono",
          textContent: `${prob.toFixed(1)}% (${logit.toFixed(2)})`,
        });
      }),
    )
  );
  nliContainer.replaceChildren(
    el(
      "div",
      { className: "wb-table-wrap" },
      el(
        "table",
        { className: "wb-table" },
        el("caption", {
          className: "wb-sr-only",
          textContent: "DeBERTa-v3 NLI class probabilities and raw logits per candidate label",
        }),
        el("thead", null, theadRow),
        el("tbody", null, ...tbodyRows),
      ),
    ),
  );
}

// ── 6. Theme-Aware Canvas 2D Renderers (Design Tokens Only — Zero Hex) ──────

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

export function drawWaveform(
  canvas,
  pcm,
  { playFraction = null, activeStartFrac = null, activeEndFrac = null } = {},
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

  if (activeStartFrac != null && activeEndFrac != null && activeEndFrac > activeStartFrac) {
    ctx.save();
    ctx.globalAlpha = 0.14;
    ctx.fillStyle = t.accent;
    const x0 = Math.max(0, activeStartFrac * w);
    const x1 = Math.min(w, activeEndFrac * w);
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
    const inChunk = activeStartFrac != null && activeEndFrac != null &&
      frac >= activeStartFrac && frac <= activeEndFrac;
    const played = playFraction != null && frac <= playFraction;
    ctx.fillStyle = inChunk ? t.good : played ? t.accent : t.muted;
    ctx.fillRect(x, h / 2 - amp, bw, Math.max(2, amp * 2));
  }
}

export function drawMelSpectrogram(canvas, mel, { showPadSplit = true } = {}) {
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const t = readThemeTokens();
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = t.bgRaised;
  ctx.fillRect(0, 0, w, h);

  const padL = 42;
  const padR = 12;
  const padT = 18;
  const padB = 26;
  const plotW = Math.max(40, w - padL - padR);
  const plotH = Math.max(40, h - padT - padB);

  if (!mel || !mel.data || !mel.cols) {
    ctx.fillStyle = t.muted;
    ctx.font = `12px ${t.mono}`;
    ctx.textAlign = "center";
    ctx.fillText("Load audio to compute 80-bin Log-Mel spectrogram", w / 2, h / 2);
    return;
  }

  const colW = plotW / mel.cols;
  const binH = plotH / mel.bins;

  for (let c = 0; c < mel.cols; c++) {
    const x = padL + c * colW;
    const isPad = c >= mel.activeCols;
    for (let m = 0; m < mel.bins; m++) {
      const val = mel.data[c * mel.bins + m];
      if (val <= 0.04 && isPad) continue;
      const y = padT + plotH - (m + 1) * binH;
      ctx.save();
      ctx.globalAlpha = isPad ? 0.14 : Math.max(0.06, Math.min(0.96, val));
      ctx.fillStyle = val > 0.72 ? t.good : val > 0.36 ? t.accent : t.muted;
      ctx.fillRect(x, y, Math.ceil(colW), Math.ceil(binH));
      ctx.restore();
    }
  }

  ctx.strokeStyle = t.border;
  ctx.lineWidth = 1;
  ctx.strokeRect(padL, padT, plotW, plotH);

  if (showPadSplit && mel.activeCols > 0 && mel.activeCols < mel.cols) {
    const splitX = padL + mel.activeCols * colW;
    ctx.save();
    ctx.setLineDash([5, 4]);
    ctx.strokeStyle = t.warn;
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(splitX, padT);
    ctx.lineTo(splitX, padT + plotH);
    ctx.stroke();
    ctx.restore();

    ctx.fillStyle = t.warn;
    ctx.font = `11px ${t.mono}`;
    ctx.textAlign = splitX + 120 < padL + plotW ? "left" : "right";
    const textX = splitX + 120 < padL + plotW ? splitX + 6 : splitX - 6;
    ctx.fillText("zero-pad tail → 30.0 s", textX, padT + 14);
  }

  ctx.fillStyle = t.muted;
  ctx.font = `10px ${t.mono}`;
  ctx.textAlign = "right";
  ctx.fillText("80 mel", padL - 5, padT + 9);
  ctx.fillText("0 mel", padL - 5, padT + plotH);
  ctx.textAlign = "left";
  ctx.fillText("0 s", padL, h - 7);
  ctx.textAlign = "center";
  ctx.fillText(
    "30 s Whisper-Base encoder window (3000 frames · 80 mel bins)",
    padL + plotW / 2,
    h - 7,
  );
  ctx.textAlign = "right";
  ctx.fillText("30 s", padL + plotW, h - 7);
}

export function drawScalingChart(canvas, points = []) {
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const t = readThemeTokens();
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = t.bgRaised;
  ctx.fillRect(0, 0, w, h);

  const padL = 58;
  const padR = 24;
  const padT = 24;
  const padB = 38;
  const plotW = Math.max(40, w - padL - padR);
  const plotH = Math.max(40, h - padT - padB);

  const maxDur = Math.max(12, ...points.map((p) => p.durationSec || 0));
  const maxMs = Math.max(600, ...points.map((p) => p.ms || 0)) * 1.15;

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
  ctx.fillText(`${Math.round(maxMs)} ms`, padL - 6, padT + 8);
  ctx.fillText("0 ms", padL - 6, padT + plotH + 3);
  ctx.textAlign = "center";
  ctx.fillText(
    "Clip duration (s) — Whisper-Base pads every slice to 30 s (6-layer d_model=512 encoder)",
    padL + plotW / 2,
    h - 8,
  );

  if (!points.length) {
    ctx.fillStyle = t.muted;
    ctx.font = `13px ${t.mono}`;
    ctx.fillText(
      "Run the 2s / 5s / 8s / 11s sweep to plot Whisper-Base's 30s-padded encoder latency",
      padL + plotW / 2,
      padT + plotH / 2,
    );
    return;
  }

  const toX = (d) => padL + (d / maxDur) * plotW;
  const toY = (ms) => padT + plotH - (ms / maxMs) * plotH;

  const meanMs = points.reduce((a, b) => a + b.ms, 0) / points.length;
  ctx.save();
  ctx.setLineDash([5, 4]);
  ctx.strokeStyle = t.warn;
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(padL, toY(meanMs));
  ctx.lineTo(padL + plotW, toY(meanMs));
  ctx.stroke();
  ctx.restore();
  ctx.fillStyle = t.warn;
  ctx.textAlign = "right";
  ctx.fillText(
    `Mean 30s-padded latency (~${Math.round(meanMs)} ms)`,
    padL + plotW,
    Math.max(padT + 12, toY(meanMs) - 6),
  );

  ctx.strokeStyle = t.accent;
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  points.forEach((p, i) => {
    const x = toX(p.durationSec);
    const y = toY(p.ms);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();

  for (const p of points) {
    const x = toX(p.durationSec);
    const y = toY(p.ms);
    ctx.fillStyle = t.good;
    ctx.beginPath();
    ctx.arc(x, y, 4.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = t.color;
    ctx.textAlign = "center";
    ctx.fillText(`${p.durationSec}s: ${p.ms}ms`, x, Math.max(padT + 12, y - 9));
  }
}
