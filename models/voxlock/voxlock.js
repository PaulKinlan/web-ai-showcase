// Front-end lifecycle-safe Web Worker clients, audio/mic helpers, pure-DOM builders, and
// theme-aware Canvas 2D visualizers for VoxLock v2 Target-Speaker Voice Isolation
// (arbazsiddiqui/voxlock, Apache-2.0, CPU WASM fp16).
//
// Invariants:
//   - Strict outbound FIFO serialization (<= 1 in-flight op per worker) on both clients.
//   - Worker-identity guards so late messages from terminated workers never corrupt state.
//   - Fatal "error" / "messageerror" and load-phase error teardown so Retry spawns a clean worker.
//   - Immediate-reject dispose() tagged with err.isDisposed = true so Release never flashes .status.err.
//   - Live Mic Recorder stops tracks on stop/error/abort/pagehide and clears decoding before callbacks.
//   - Pure DOM rendering (createElement/createTextNode/replaceChildren), zero HTML string sinks, zero raw hex.

import {
  computeWaveformBins,
  encodeMonoWav,
  fitVoxLockEnrollment,
  MAX_CLIP_SECONDS,
  MAX_UPLOAD_BYTES,
  MODEL_DTYPE,
  MODEL_SIZE_MB,
  MOONSHINE_DTYPE,
  MOONSHINE_SIZE_MB,
  parseWavToMono16k,
  resampleLinear,
  SAMPLE_RATE,
  SPEAKER_FIXTURES,
} from "./voxlock-core.mjs";

const VOXLOCK_WORKER_URL = new URL("./worker.js", import.meta.url);
const MOONSHINE_STAGE2_WORKER_URL = new URL("../moonshine-tiny/worker.js", import.meta.url);

function makeDisposedError(message) {
  const err = new Error(message || "Model released from memory");
  err.isDisposed = true;
  return err;
}

export function isDisposedError(err) {
  return Boolean(err && err.isDisposed === true);
}

/** Yield control back to the browser main thread using scheduler.yield() with setTimeout fallback. */
export async function yieldToMain() {
  if (typeof globalThis.scheduler?.yield === "function") {
    await globalThis.scheduler.yield();
    return;
  }
  await new Promise((resolve) => setTimeout(resolve, 0));
}

// ── 1. VoxLock v2 Worker Client ──────────────────────────────────────────────

export class VoxLockEngine {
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
      ? this._workerFactory(VOXLOCK_WORKER_URL)
      : new Worker(VOXLOCK_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "VoxLock v2 worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("VoxLock v2 worker sent an unreadable message"));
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
    } else if (msg.type === "result" || msg.type === "enroll-result") {
      if (msg.id == null) return;
      const job = this._pending.get(msg.id);
      if (!job) return;
      this._pending.delete(msg.id);
      if (this._inFlight === msg.id) this._inFlight = null;
      job.resolve(msg);
      this._pumpQueue();
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "VoxLock v2 worker error");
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

  /** Coalesced load() for VoxLock v2 (49.84 MB fp16 CPU WASM). */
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

  /** Run onnx/v2/enroll_fp16.onnx on an enrollment clip (auto-fit to 48,000 samples). */
  enroll(samplePcm) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("VoxLock v2 model is not initialised yet."));
    }
    const fit = fitVoxLockEnrollment(samplePcm);
    const id = ++this._id;
    const copy = fit.enroll3s.slice();
    const payload = { type: "enroll", id, enroll3s: copy };
    return new Promise((resolve, reject) => {
      this._queue.push({
        id,
        payload,
        transfer: [copy.buffer],
        resolve: (res) => resolve({ ...res, fit }),
        reject,
      });
      this._pumpQueue();
    });
  }

  /** Run full target-speaker enrollment + causal BSRNN extraction in strict FIFO order. */
  isolate(mixPcm, enrollPcm) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("VoxLock v2 model is not initialised yet."));
    }
    const fit = fitVoxLockEnrollment(enrollPcm);
    const id = ++this._id;
    const mixCopy = mixPcm instanceof Float32Array ? mixPcm.slice() : Float32Array.from(mixPcm || []);
    const enrollCopy = fit.enroll3s.slice();
    const payload = { type: "isolate", id, mix: mixCopy, enroll3s: enrollCopy };
    return new Promise((resolve, reject) => {
      this._queue.push({
        id,
        payload,
        transfer: [mixCopy.buffer, enrollCopy.buffer],
        resolve: (res) => resolve({ ...res, fit }),
        reject,
      });
      this._pumpQueue();
    });
  }

  /** Terminate the worker and immediately reject queued/in-flight/load promises with isDisposed=true. */
  dispose(reason = "VoxLock v2 released from memory") {
    this._teardownWorker(makeDisposedError(reason), { sendDispose: true });
  }
}

// ── 2. Reused Moonshine Tiny Stage 2 Worker Client (Multi-Model Stage 2) ─────

/**
 * Lifecycle-safe FIFO Stage 2 client reusing ../moonshine-tiny/worker.js
 * (onnx-community/moonshine-tiny-ONNX, 28.18 MB q8 WASM, MIT) with zero weight duplication.
 */
export class MoonshineStage2Client {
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
      ? this._workerFactory(MOONSHINE_STAGE2_WORKER_URL)
      : new Worker(MOONSHINE_STAGE2_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "Moonshine Tiny Stage 2 worker crashed"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("Moonshine Tiny Stage 2 worker sent an unreadable message"));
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
          // Ignore closing worker errors.
        }
      }
      try {
        w.terminate();
      } catch {
        // Ignore already-terminated worker.
      }
    }
    const waiters = this._loadWaiters;
    this._loadWaiters = [];
    for (const item of waiters) item.reject(err);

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
      job.resolve(msg);
      this._pumpQueue();
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "Moonshine Tiny Stage 2 error");
      if (msg.id != null) {
        const job = this._pending.get(msg.id);
        if (!job) return;
        this._pending.delete(msg.id);
        if (this._inFlight === msg.id) this._inFlight = null;
        job.reject(err);
        this._pumpQueue();
      } else if (!this.ready || this._loadWaiters.length > 0) {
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

  transcribe(pcm, { audioDur = null } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Moonshine Tiny Stage 2 is not initialised yet."));
    }
    const id = ++this._id;
    const copy = pcm instanceof Float32Array ? pcm.slice() : Float32Array.from(pcm || []);
    const payload = {
      type: "transcribe",
      id,
      audio: copy,
      audioDur: audioDur ?? copy.length / SAMPLE_RATE,
    };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, transfer: [copy.buffer], resolve, reject });
      this._pumpQueue();
    });
  }

  dispose(reason = "Moonshine Tiny Stage 2 released from memory") {
    this._teardownWorker(makeDisposedError(reason), { sendDispose: true });
  }
}

// ── 3. Audio Loading, Decoding & Mic Capture ─────────────────────────────────

const fixturePcmCache = new Map();

/** Load and cache both ledgered speaker WAV fixtures (JFK 11.0s & LibriSpeech 4.91s). */
export async function loadSpeakerFixtures() {
  const fetchOne = async (key) => {
    const spec = SPEAKER_FIXTURES[key];
    if (!spec) throw new Error(`Unknown speaker fixture: ${key}`);
    if (fixturePcmCache.has(spec.url)) return fixturePcmCache.get(spec.url).slice();
    const res = await fetch(spec.url);
    if (!res.ok) throw new Error(`HTTP ${res.status} loading ${spec.name}`);
    const ab = await res.arrayBuffer();
    const pcm = parseWavToMono16k(ab);
    fixturePcmCache.set(spec.url, pcm);
    return pcm.slice();
  };
  const [speakerA, speakerB] = await Promise.all([fetchOne("speakerA"), fetchOne("speakerB")]);
  return { speakerA, speakerB };
}

/**
 * Decode an uploaded or recorded audio File/Blob into 16 kHz mono Float32Array PCM.
 * Validates file size and rejects corrupt/non-audio files cleanly so pages display `.status.err`.
 */
export async function decodeAudioToMono16k(fileOrBlob, { maxSeconds = MAX_CLIP_SECONDS } = {}) {
  if (!fileOrBlob) throw new Error("No audio file provided.");
  const size = typeof fileOrBlob.size === "number" ? fileOrBlob.size : 0;
  if (size <= 0) throw new Error("Audio file is empty (0 bytes).");
  if (size > MAX_UPLOAD_BYTES) {
    throw new Error(`Audio file exceeds ${Math.round(MAX_UPLOAD_BYTES / (1024 * 1024))} MB limit.`);
  }
  const ab = await fileOrBlob.arrayBuffer();
  if (!ab || ab.byteLength < 12) {
    throw new Error("File is too short to be valid audio.");
  }

  // Fast direct RIFF/WAVE decode first
  try {
    const pcm = parseWavToMono16k(ab);
    if (!pcm.length) throw new Error("WAV file contained zero audio frames.");
    const maxLen = Math.round(maxSeconds * SAMPLE_RATE);
    return pcm.length > maxLen ? pcm.slice(0, maxLen) : pcm;
  } catch (wavErr) {
    const Ctx = typeof AudioContext !== "undefined"
      ? AudioContext
      : typeof webkitAudioContext !== "undefined"
        ? webkitAudioContext
        : null;
    if (!Ctx) {
      throw new Error(`Unsupported audio file (${wavErr?.message || "unable to decode"}).`);
    }
    const ctx = new Ctx();
    try {
      const decoded = await ctx.decodeAudioData(ab.slice(0));
      const len = decoded.length;
      const nCh = Math.max(1, decoded.numberOfChannels);
      const mono = new Float32Array(len);
      for (let ch = 0; ch < nCh; ch++) {
        const chData = decoded.getChannelData(ch);
        for (let i = 0; i < len; i++) mono[i] += chData[i] / nCh;
      }
      const resampled = resampleLinear(mono, decoded.sampleRate, SAMPLE_RATE);
      if (!resampled.length) throw new Error("Decoded audio contained 0 samples.");
      const maxLen = Math.round(maxSeconds * SAMPLE_RATE);
      return resampled.length > maxLen ? resampled.slice(0, maxLen) : resampled;
    } catch {
      throw new Error(
        `Could not decode audio file ("${fileOrBlob.name || "upload"}") — upload a valid WAV, MP3, OGG, FLAC, or WebM audio clip.`,
      );
    } finally {
      try {
        await ctx.close();
      } catch {
        // Ignore AudioContext close error.
      }
    }
  }
}

/**
 * Live Microphone Recorder:
 *   - User-initiated MediaDevices.getUserMedia + MediaRecorder (paired with id="micBtn").
 *   - Stops tracks cleanly on stop, error, abort, and pagehide.
 *   - Clears decoding = false inside finally BEFORE invoking onFinish / onError.
 */
export function createMicRecorder({
  maxDurationSec = 6,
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
            noiseSuppression: false,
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
        if (recording && myGen === sessionGen) void stop();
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
      if (rec.state !== "inactive") rec.stop();
      else {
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
      // Ignore stop errors during abort.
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

// ── 4. Pure-DOM & ObjectURL Utilities ────────────────────────────────────────

export function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(props || {})) {
    if (v == null) continue;
    if (k === "className") node.className = v;
    else if (k === "textContent") node.textContent = v;
    else if (k === "dataset") {
      for (const [dk, dv] of Object.entries(v)) node.dataset[dk] = String(dv);
    } else if (k === "style" && typeof v === "object") {
      Object.assign(node.style, v);
    } else if (k.startsWith("aria-") || k === "role" || k === "scope" || k === "tabindex") {
      node.setAttribute(k, String(v));
    } else {
      node[k] = v;
    }
  }
  for (const child of children) {
    if (child == null) continue;
    node.append(typeof child === "string" ? document.createTextNode(child) : child);
  }
  return node;
}

/** Accessible drag-and-drop without calling stopPropagation(). */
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
    if (e.relatedTarget && dropZone.contains(e.relatedTarget)) return;
    clearHover();
  };
  const onDrop = (e) => {
    e.preventDefault();
    clearHover();
    const files = e.dataTransfer?.files;
    if (files && files.length > 0) onFiles(files);
  };
  dropZone.addEventListener("dragenter", onEnter);
  dropZone.addEventListener("dragover", onOver);
  dropZone.addEventListener("dragleave", onLeave);
  dropZone.addEventListener("drop", onDrop);
  return () => {
    clearHover();
    dropZone.removeEventListener("dragenter", onEnter);
    dropZone.removeEventListener("dragover", onOver);
    dropZone.removeEventListener("dragleave", onLeave);
    dropZone.removeEventListener("drop", onDrop);
  };
}

export function pcmToWavUrl(pcm, sampleRate = SAMPLE_RATE) {
  const wav = encodeMonoWav(pcm, sampleRate);
  return URL.createObjectURL(new Blob([wav], { type: "audio/wav" }));
}

export function revokeAudioUrl(url) {
  if (typeof url === "string" && url.startsWith("blob:")) {
    try {
      URL.revokeObjectURL(url);
    } catch {
      // Ignore already-revoked ObjectURL.
    }
  }
}

const pendingDownloads = new Set();
export function triggerBlobDownload(filename, data, mimeType = "application/octet-stream") {
  const blob = data instanceof Blob ? data : new Blob([data], { type: mimeType });
  const url = URL.createObjectURL(blob);
  pendingDownloads.add(url);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.rel = "noopener";
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => {
    pendingDownloads.delete(url);
    revokeAudioUrl(url);
  }, 4000);
}

export function revokePendingDownloads() {
  for (const url of pendingDownloads) revokeAudioUrl(url);
  pendingDownloads.clear();
}

export function formatDisposeStatus(modelLabel, reason = "", siblingNote = "") {
  const text = String(reason || "");
  if (/fail|error/i.test(text)) return null;
  const suffix = siblingNote ? ` ${siblingNote}` : "";
  if (/clear|cache/i.test(text)) {
    return `${modelLabel} released and cached files cleared.${suffix}`;
  }
  return `${modelLabel} released from memory — files remain cached for instant 0 B reload.${suffix}`;
}

// ── 5. Theme-Aware Canvas 2D Renderers (zero raw hex colors) ─────────────────

function readThemeTokens() {
  const cs = getComputedStyle(document.documentElement);
  const pick = (prop, fallback) => cs.getPropertyValue(prop).trim() || fallback;
  return {
    bg: pick("--bg-secondary", "Canvas"),
    raised: pick("--bg-raised", "Canvas"),
    border: pick("--border", "GrayText"),
    ink: pick("--color", "CanvasText"),
    muted: pick("--muted", "GrayText"),
    accent: pick("--accent", "Highlight"),
    good: pick("--good", "Highlight"),
    warn: pick("--warn", "CanvasText"),
    bad: pick("--bad", "CanvasText"),
    mono: pick("--font-mono", "monospace"),
  };
}

function prepCanvas(canvas) {
  const dpr = Math.max(1, Math.min(2, window.devicePixelRatio || 1));
  const rect = canvas.getBoundingClientRect();
  const w = Math.max(240, Math.round(rect.width || canvas.width || 720));
  const h = Math.max(96, Math.round(rect.height || canvas.height || 140));
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h, tokens: readThemeTokens() };
}

/** Draw Before (Room Mix) vs After (VoxLock Isolated) dual-trace waveform with shaded bystander gaps. */
export function drawDualWaveform(canvas, mixPcm, isoPcm, { bystanderOnlyRanges = [] } = {}) {
  if (!canvas) return;
  const { ctx, w, h, tokens } = prepCanvas(canvas);
  ctx.fillStyle = tokens.bg;
  ctx.fillRect(0, 0, w, h);

  const dur = (mixPcm?.length || 0) / SAMPLE_RATE;
  // Shade ground-truth bystander-only intervals
  if (dur > 0 && bystanderOnlyRanges?.length) {
    ctx.save();
    ctx.globalAlpha = 0.14;
    ctx.fillStyle = tokens.warn;
    for (const [s0, s1] of bystanderOnlyRanges) {
      const x0 = Math.max(0, (s0 / dur) * w);
      const x1 = Math.min(w, (s1 / dur) * w);
      ctx.fillRect(x0, 0, Math.max(2, x1 - x0), h);
    }
    ctx.restore();
  }

  const drawRow = (pcm, yCenter, ampH, color, label) => {
    ctx.strokeStyle = tokens.border;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, yCenter);
    ctx.lineTo(w, yCenter);
    ctx.stroke();

    if (pcm && pcm.length > 0) {
      const bins = computeWaveformBins(pcm, Math.min(360, Math.max(120, Math.floor(w / 2))));
      const step = w / bins.count;
      ctx.fillStyle = color;
      for (let i = 0; i < bins.count; i++) {
        const yTop = yCenter - bins.maxs[i] * ampH;
        const yBot = yCenter - bins.mins[i] * ampH;
        ctx.fillRect(i * step, yTop, Math.max(1.2, step - 0.5), Math.max(1.2, yBot - yTop));
      }
    }
    ctx.fillStyle = tokens.ink;
    ctx.font = `600 11px ${tokens.mono}`;
    ctx.fillText(label, 8, yCenter - ampH + 13);
  };

  const half = h / 2;
  drawRow(mixPcm, half * 0.52, half * 0.38, tokens.muted, "BEFORE · ROOM MIX");
  ctx.strokeStyle = tokens.border;
  ctx.beginPath();
  ctx.moveTo(0, half);
  ctx.lineTo(w, half);
  ctx.stroke();
  drawRow(
    isoPcm,
    half + half * 0.52,
    half * 0.38,
    tokens.good,
    isoPcm ? "AFTER · VOXLOCK ISOLATED CALLER" : "AFTER · RUN VOXLOCK TO ISOLATE",
  );
}

/** Draw 50 ms frame energy telemetry (Room Mix dB vs Isolated dB) with bystander suppression zones. */
export function drawFrameEnergyCanvas(canvas, envelope, { bystanderOnlyRanges = [] } = {}) {
  if (!canvas) return;
  const { ctx, w, h, tokens } = prepCanvas(canvas);
  ctx.fillStyle = tokens.bg;
  ctx.fillRect(0, 0, w, h);

  const padL = 44;
  const padR = 14;
  const padT = 18;
  const padB = 24;
  const plotW = Math.max(60, w - padL - padR);
  const plotH = Math.max(40, h - padT - padB);

  const minDb = -70;
  const maxDb = -5;
  const yOf = (db) => padT + plotH * (1 - (Math.max(minDb, Math.min(maxDb, db)) - minDb) / (maxDb - minDb));

  // Horizontal dB gridlines
  ctx.strokeStyle = tokens.border;
  ctx.lineWidth = 1;
  ctx.fillStyle = tokens.muted;
  ctx.font = `10px ${tokens.mono}`;
  for (const db of [-10, -30, -50, -65]) {
    const y = yOf(db);
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(padL + plotW, y);
    ctx.stroke();
    ctx.fillText(`${db}dB`, 4, y + 3);
  }

  if (!envelope || !envelope.frameCount) {
    ctx.fillStyle = tokens.muted;
    ctx.font = `12px ${tokens.mono}`;
    ctx.fillText("Run VoxLock isolation to inspect 50 ms frame energy telemetry.", padL + 8, padT + plotH / 2);
    return;
  }

  const dur = envelope.durationSec || 1;
  if (bystanderOnlyRanges?.length) {
    ctx.save();
    ctx.globalAlpha = 0.14;
    ctx.fillStyle = tokens.warn;
    for (const [s0, s1] of bystanderOnlyRanges) {
      const x0 = padL + (s0 / dur) * plotW;
      const x1 = padL + (s1 / dur) * plotW;
      ctx.fillRect(x0, padT, Math.max(2, x1 - x0), plotH);
    }
    ctx.restore();
  }

  const drawCurve = (vals, color, width) => {
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.beginPath();
    for (let i = 0; i < vals.length; i++) {
      const x = padL + (i / Math.max(1, vals.length - 1)) * plotW;
      const y = yOf(vals[i]);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
  };

  drawCurve(envelope.mixDb, tokens.muted, 1.8);
  drawCurve(envelope.isoDb, tokens.good, 2.2);

  ctx.fillStyle = tokens.muted;
  ctx.font = `10px ${tokens.mono}`;
  ctx.fillText("0.0s", padL, h - 6);
  ctx.fillText(`${(dur / 2).toFixed(1)}s`, padL + plotW / 2 - 12, h - 6);
  ctx.fillText(`${dur.toFixed(1)}s`, padL + plotW - 28, h - 6);
}

/** Visualize 32-band ECAPA cross-attention voiceprint signature comparing Reference vs Probe. */
export function drawVoiceprintProfileCanvas(
  canvas,
  refBands,
  probeBands,
  { refLabel = "Reference", probeLabel = "Probe" } = {},
) {
  if (!canvas) return;
  const { ctx, w, h, tokens } = prepCanvas(canvas);
  ctx.fillStyle = tokens.bg;
  ctx.fillRect(0, 0, w, h);

  const padL = 36;
  const padR = 14;
  const padT = 24;
  const padB = 26;
  const plotW = Math.max(80, w - padL - padR);
  const plotH = Math.max(50, h - padT - padB);

  if (!refBands || !refBands.length) {
    ctx.fillStyle = tokens.muted;
    ctx.font = `12px ${tokens.mono}`;
    ctx.fillText("Run voiceprint enrollment comparison to inspect 32-band ECAPA signatures.", padL, padT + plotH / 2);
    return;
  }

  let peak = 0.01;
  for (let i = 0; i < refBands.length; i++) if (refBands[i] > peak) peak = refBands[i];
  if (probeBands) {
    for (let i = 0; i < probeBands.length; i++) if (probeBands[i] > peak) peak = probeBands[i];
  }

  const n = refBands.length;
  const groupW = plotW / n;
  const barW = Math.max(2, groupW * 0.38);

  ctx.strokeStyle = tokens.border;
  ctx.beginPath();
  ctx.moveTo(padL, padT + plotH);
  ctx.lineTo(padL + plotW, padT + plotH);
  ctx.stroke();

  for (let b = 0; b < n; b++) {
    const x = padL + b * groupW;
    const hA = (refBands[b] / peak) * plotH;
    ctx.fillStyle = tokens.accent;
    ctx.fillRect(x + 1, padT + plotH - hA, barW, hA);
    if (probeBands && b < probeBands.length) {
      const hB = (probeBands[b] / peak) * plotH;
      ctx.fillStyle = tokens.good;
      ctx.fillRect(x + 1 + barW + 1, padT + plotH - hB, barW, hB);
    }
    if (b % 8 === 0 || b === n - 1) {
      ctx.fillStyle = tokens.muted;
      ctx.font = `10px ${tokens.mono}`;
      ctx.fillText(`B${b + 1}`, x, h - 8);
    }
  }

  ctx.fillStyle = tokens.ink;
  ctx.font = `600 11px ${tokens.mono}`;
  ctx.fillText(`32-band ECAPA cross-attention voiceprint · ${refLabel} vs ${probeLabel}`, padL, 14);
}

/** Draw SNR Stress Matrix chart comparing Bystander Cut (dB) and SNR Improvement (delta dB). */
export function drawSnrMatrixCanvas(canvas, rows) {
  if (!canvas) return;
  const { ctx, w, h, tokens } = prepCanvas(canvas);
  ctx.fillStyle = tokens.bg;
  ctx.fillRect(0, 0, w, h);

  const padL = 44;
  const padR = 16;
  const padT = 26;
  const padB = 34;
  const plotW = Math.max(80, w - padL - padR);
  const plotH = Math.max(60, h - padT - padB);

  if (!rows || !rows.length) {
    ctx.fillStyle = tokens.muted;
    ctx.font = `12px ${tokens.mono}`;
    ctx.fillText("Run the SNR stress matrix to chart bystander cut (dB) and SNR gain (dB).", padL, padT + plotH / 2);
    return;
  }

  const maxVal = Math.max(
    24,
    ...rows.map((r) => Math.max(Math.abs(r.bystanderCutDb || 0), Math.abs(r.snrImprovementDb || 0))),
  );
  const yOf = (val) => padT + plotH * (1 - Math.max(0, Math.min(maxVal, val)) / maxVal);

  ctx.strokeStyle = tokens.border;
  ctx.fillStyle = tokens.muted;
  ctx.font = `10px ${tokens.mono}`;
  for (const tick of [0, 10, 20, 30]) {
    if (tick > maxVal + 2) continue;
    const y = yOf(tick);
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(padL + plotW, y);
    ctx.stroke();
    ctx.fillText(`+${tick}dB`, 2, y + 3);
  }

  const slotW = plotW / rows.length;
  const barW = Math.min(28, Math.max(10, slotW * 0.3));
  rows.forEach((r, idx) => {
    const cx = padL + idx * slotW + slotW / 2;
    const cut = Math.max(0, r.bystanderCutDb ?? 0);
    const gain = Math.max(0, r.snrImprovementDb ?? 0);

    const yCut = yOf(cut);
    ctx.fillStyle = tokens.good;
    ctx.fillRect(cx - barW - 2, yCut, barW, padT + plotH - yCut);

    const yGain = yOf(gain);
    ctx.fillStyle = tokens.accent;
    ctx.fillRect(cx + 2, yGain, barW, padT + plotH - yGain);

    ctx.fillStyle = tokens.ink;
    ctx.font = `10px ${tokens.mono}`;
    const lbl = r.shortLabel || r.id;
    const tw = ctx.measureText(lbl).width;
    ctx.fillText(lbl, cx - tw / 2, h - 10);
  });

  ctx.fillStyle = tokens.ink;
  ctx.font = `600 11px ${tokens.mono}`;
  ctx.fillText("Bystander Cut (dB, green) & SI-SNR Gain (dB, indigo)", padL, 15);
}
