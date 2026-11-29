// Front-end lifecycle-safe Web Worker clients, audio/mic helpers, and Canvas 2D renderers
// for OpenAI Whisper-Small Multilingual (Xenova/whisper-small).
//
// Invariants:
//   - Strict outbound FIFO serialization (<= 1 in-flight op per worker) on both clients.
//   - Worker-identity guards so late messages from terminated workers never corrupt state.
//   - Fatal "error" / "messageerror" and load-phase error teardown so Retry spawns a clean worker.
//   - Immediate-reject dispose() tagged with err.isDisposed = true so Release never flashes .status.err.
//   - Generation-guarded Live Mic Recorder (createMicGuard + RMS meter) stopping tracks cleanly.
//   - Capture-safe drag-drop without stopPropagation() + guarded window paste (!e.defaultPrevented).
//   - DOM-only element construction (createTextNode/replaceChildren), zero raw hex colors, tracked ObjectURL revocation.

import {
  computeWaveformBins,
  languageDisplayName,
  MODEL_DTYPE,
  MODEL_TOTAL_MB,
  parseWavToMono16k,
  resampleLinear,
  SAMPLE_RATE,
  sliceDurationSec,
  STAGE2_DTYPE,
  STAGE2_SIZE_MB,
  synthesizePresetPcm,
} from "./whisper-small-core.mjs";

const WHISPER_SMALL_WORKER_URL = new URL("./worker.js", import.meta.url);
const WHISPER_BASE_WORKER_URL = new URL("../whisper-base/worker.js", import.meta.url);

function makeDisposedError(message) {
  const err = new Error(message || "Model released from memory");
  err.isDisposed = true;
  return err;
}

export function isDisposedError(err) {
  return Boolean(err && (err.isDisposed === true || err.cancelledByEpoch === true));
}

// ── 1. Base FIFO Worker Client (shared by Whisper-Small & Stage 2 Whisper-Base)

class BaseAsrWorkerClient {
  constructor({ workerUrl, workerLabel, defaultDtype, defaultSizeMB, workerFactory = null }) {
    this._workerUrl = workerUrl;
    this._workerLabel = workerLabel;
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = "wasm";
    this.dtype = defaultDtype;
    this.sizeMB = defaultSizeMB;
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
      ? this._workerFactory(this._workerUrl)
      : new Worker(this._workerUrl, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || `${this._workerLabel} worker crashed or failed to start`));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error(`${this._workerLabel} worker sent an unreadable message`));
    });

    this.worker = worker;
    return worker;
  }

  _teardownWorker(err, { sendDispose = true } = {}) {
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
      this.dtype = msg.dtype || this.dtype;
      this.sizeMB = msg.sizeMB ?? this.sizeMB;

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
      const err = new Error(msg.message || `${this._workerLabel} worker error`);
      if (msg.id != null) {
        const job = this._pending.get(msg.id);
        if (!job) return;
        this._pending.delete(msg.id);
        if (this._inFlight === msg.id) this._inFlight = null;
        job.reject(err);
        this._pumpQueue();
      } else if (!this.ready || this._loadWaiters.length > 0) {
        this._teardownWorker(err, { sendDispose: false });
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
      return Promise.reject(new Error(`${this._workerLabel} model is not initialised yet.`));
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

  dispose(reason = `${this._workerLabel} released from memory`) {
    this._teardownWorker(makeDisposedError(reason), { sendDispose: true });
  }
}

export class WhisperSmallEngine extends BaseAsrWorkerClient {
  constructor({ workerFactory = null } = {}) {
    super({
      workerUrl: WHISPER_SMALL_WORKER_URL,
      workerLabel: "Whisper-Small",
      defaultDtype: MODEL_DTYPE,
      defaultSizeMB: MODEL_TOTAL_MB,
      workerFactory,
    });
  }
}

export class WhisperBaseStage2Client extends BaseAsrWorkerClient {
  constructor({ workerFactory = null } = {}) {
    super({
      workerUrl: WHISPER_BASE_WORKER_URL,
      workerLabel: "Whisper-Base",
      defaultDtype: STAGE2_DTYPE,
      defaultSizeMB: STAGE2_SIZE_MB,
      workerFactory,
    });
  }
}

// ── 2. Audio File Decoding & Preset Fetching ──────────────────────────────────

const clipCache = new Map();

/** Decode any File/Blob (direct WAV 8/16/24/32/float, or AudioContext.decodeAudioData fallback). */
export async function decodeAudioToMono16k(fileOrBlob) {
  if (!fileOrBlob) throw new Error("Choose an audio file to decode.");
  const ab = await fileOrBlob.arrayBuffer();
  if (!ab || ab.byteLength === 0) {
    throw new Error("Audio file is empty.");
  }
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

/** Fetch and cache a ledgered sample WAV preset (or deterministic synth) as 16 kHz mono PCM. */
export async function fetchPresetPcm(preset) {
  if (!preset) throw new Error("Unknown audio preset.");
  if (preset.sourceType === "synth") {
    return synthesizePresetPcm(preset.synthKind, preset.durationHint || 3.0, SAMPLE_RATE);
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
  return preset.sliceSec ? sliceDurationSec(base, preset.sliceSec, SAMPLE_RATE) : base.slice();
}

// ── 3. Generation-Guarded Live Microphone Recorder (createMicGuard) ──────────

export function createMicGuard({ mediaDevices = null } = {}) {
  let _startGen = 0;
  let starting = false;
  let activeStream = null;

  const stopTracks = (stream) => {
    for (const track of stream?.getTracks?.() || []) {
      try {
        track.stop();
      } catch {
        // Ignore already-stopped track errors.
      }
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
    async acquire(
      constraints = {
        audio: {
          channelCount: 1,
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
      },
    ) {
      if (starting) {
        return { ok: false, reason: "already-starting", stream: null, gen: _startGen };
      }
      const md = mediaDevices ||
        (typeof navigator !== "undefined" ? navigator.mediaDevices : null);
      if (!md || typeof md.getUserMedia !== "function") {
        throw new Error(
          "Microphone capture requires a secure context (HTTPS or localhost) with MediaDevices support.",
        );
      }
      starting = true;
      const myGen = ++_startGen;
      let stream = null;
      try {
        stream = await md.getUserMedia(constraints);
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

function classifyMicError(err) {
  const name = err?.name || "";
  if (name === "NotAllowedError" || name === "PermissionDeniedError" || name === "SecurityError") {
    return "Microphone permission was denied. Allow mic access or use presets/file upload.";
  }
  if (name === "NotFoundError" || name === "DevicesNotFoundError") {
    return "No microphone device detected. Use the sample clips or upload an audio file.";
  }
  if (name === "NotReadableError" || name === "TrackStartError") {
    return "Microphone is busy in another app or tab. Close it and retry.";
  }
  return `Microphone unavailable: ${err?.message ?? err}`;
}

export function createMicRecorder({
  micGuard = null,
  maxDurationSec = 25,
  mediaDevices = null,
  MediaRecorderCtor = null,
  decodeAudio = decodeAudioToMono16k,
} = {}) {
  const guard = micGuard || createMicGuard({ mediaDevices });
  let mediaRecorder = null;
  let audioCtx = null;
  let rafId = 0;
  let chunks = [];
  let recording = false;
  let stopping = false;
  let decoding = false;
  let sessionGen = 0;
  let tickTimer = null;
  let maxTimer = null;
  let startedAt = 0;
  let stopPromise = null;

  function clearTimersAndMeter() {
    if (rafId) {
      cancelAnimationFrame(rafId);
      rafId = 0;
    }
    if (tickTimer) {
      clearInterval(tickTimer);
      tickTimer = null;
    }
    if (maxTimer) {
      clearTimeout(maxTimer);
      maxTimer = null;
    }
    if (audioCtx) {
      try {
        void audioCtx.close();
      } catch {
        // Ignore AudioContext close error.
      }
      audioCtx = null;
    }
  }

  function cleanupHardware() {
    clearTimersAndMeter();
    guard.release();
    recording = false;
    stopping = false;
  }

  async function start({ onLevel, onTick, onFinish, onError } = {}) {
    if (recording || guard.starting || stopping || decoding) return false;
    const Recorder = MediaRecorderCtor ||
      (typeof MediaRecorder !== "undefined" ? MediaRecorder : null);
    if (typeof Recorder !== "function") {
      throw new Error("MediaRecorder is unavailable in this browser; use file upload or presets.");
    }

    const myGen = ++sessionGen;
    let acq;
    try {
      acq = await guard.acquire();
    } catch (err) {
      throw new Error(classifyMicError(err));
    }

    if (!acq.ok || !acq.stream || myGen !== sessionGen) {
      if (acq.stream) guard.release(acq.stream);
      return false;
    }

    try {
      const stream = acq.stream;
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

      // Live RMS meter (progressive enhancement — never blocks capture if AudioContext fails).
      if (typeof onLevel === "function") {
        const AC = typeof window !== "undefined"
          ? (window.AudioContext || window.webkitAudioContext)
          : null;
        if (AC) {
          try {
            audioCtx = new AC();
            const src = audioCtx.createMediaStreamSource(stream);
            const analyser = audioCtx.createAnalyser();
            analyser.fftSize = 256;
            src.connect(analyser);
            const buf = new Float32Array(analyser.fftSize);
            const pumpLevel = () => {
              if (!recording || myGen !== sessionGen) return;
              analyser.getFloatTimeDomainData(buf);
              let sq = 0;
              for (let i = 0; i < buf.length; i++) sq += buf[i] * buf[i];
              onLevel(Math.min(1, Math.sqrt(sq / buf.length) * 4));
              rafId = requestAnimationFrame(pumpLevel);
            };
            rafId = requestAnimationFrame(pumpLevel);
          } catch {
            // Ignore meter failure.
          }
        }
      }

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
      cleanupHardware();
      throw err;
    }
  }

  async function stop() {
    if (guard.starting && !recording) {
      sessionGen += 1;
      guard.abort();
      cleanupHardware();
      return null;
    }
    clearTimersAndMeter();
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
    guard.abort();
    cleanupHardware();
  }

  return {
    micGuard: guard,
    get isRecording() {
      return recording;
    },
    get isPending() {
      return guard.starting || stopping || decoding;
    },
    start,
    stop,
    abort,
  };
}

// ── 4. Capture-Safe Drag-Drop, Visible File Input & Window Paste Wiring ──────

function isAudioLikeFile(file) {
  if (!file) return false;
  const type = String(file.type || "").toLowerCase();
  const name = String(file.name || "").toLowerCase();
  if (type.startsWith("audio/")) return true;
  return /\.(wav|mp3|ogg|flac|m4a|aac|opus|webm|aif|aiff)$/i.test(name);
}

/**
 * Effortless audio input wiring:
 * - Visible >=44x44px <input type="file"> inside full-hitbox label.
 * - Drag-and-drop without stopPropagation(); capture-level cleanup prevents sticky drag highlight.
 * - handleFiles() try/catch/finally ALWAYS resets isReading + input.value = "".
 * - window paste listener respects !e.defaultPrevented and ignores editable inputs/textareas.
 */
export function wireAudioDropAndPaste({
  dropZone,
  input,
  onFiles,
  isLocked = () => false,
  onError = () => {},
  multiple = false,
} = {}) {
  let isReading = false;
  let dragDepth = 0;

  const setDragActive = (active) => {
    dropZone?.classList.toggle("is-dragover", active);
    dropZone?.classList.toggle("is-drag", active);
  };

  async function handleFiles(rawFiles) {
    if (isReading) return;
    const list = [...(rawFiles || [])].filter(Boolean);
    if (!list.length) {
      if (input) input.value = "";
      return;
    }
    const audioFiles = list.filter(isAudioLikeFile);
    if (!audioFiles.length) {
      if (input) input.value = "";
      onError(
        "Unsupported file type — choose or drop an audio clip (.wav, .mp3, .ogg, .flac, .m4a, .webm).",
      );
      return;
    }
    if (isLocked()) {
      if (input) input.value = "";
      onError("Wait for the active model run or recording to finish before loading new audio.");
      return;
    }
    isReading = true;
    try {
      const selected = multiple ? audioFiles : [audioFiles[0]];
      await onFiles?.(selected);
    } catch (err) {
      onError(err?.message || String(err));
    } finally {
      isReading = false;
      if (input) input.value = "";
    }
  }

  const onInputChange = () => {
    void handleFiles(input?.files);
  };
  if (input) input.addEventListener("change", onInputChange);

  const onDragEnter = (e) => {
    if (!e.dataTransfer?.types?.includes("Files")) return;
    e.preventDefault();
    dragDepth += 1;
    setDragActive(true);
  };
  const onDragOver = (e) => {
    if (!e.dataTransfer?.types?.includes("Files")) return;
    e.preventDefault();
    if (e.dataTransfer) e.dataTransfer.dropEffect = isLocked() ? "none" : "copy";
  };
  const onDragLeave = (e) => {
    if (!e.dataTransfer?.types?.includes("Files")) return;
    dragDepth = Math.max(0, dragDepth - 1);
    if (dragDepth === 0) setDragActive(false);
  };
  const onDrop = (e) => {
    const files = e.dataTransfer?.files;
    dragDepth = 0;
    setDragActive(false);
    if (!files || !files.length) return;
    e.preventDefault();
    void handleFiles(files);
  };
  const onDragReset = () => {
    dragDepth = 0;
    setDragActive(false);
  };

  const onPaste = (e) => {
    if (e.defaultPrevented) return;
    const target = e.target;
    if (
      target instanceof HTMLElement &&
      (target.tagName === "INPUT" || target.tagName === "TEXTAREA" || target.isContentEditable)
    ) {
      return;
    }
    const files = e.clipboardData?.files ? [...e.clipboardData.files] : [];
    const audioFiles = files.filter(isAudioLikeFile);
    if (audioFiles.length) {
      e.preventDefault();
      void handleFiles(audioFiles);
    }
  };

  document.addEventListener("dragenter", onDragEnter, true);
  document.addEventListener("dragover", onDragOver, true);
  document.addEventListener("dragleave", onDragLeave, true);
  document.addEventListener("drop", onDrop, true);
  window.addEventListener("dragend", onDragReset, true);
  window.addEventListener("blur", onDragReset);
  window.addEventListener("paste", onPaste);

  return () => {
    if (input) input.removeEventListener("change", onInputChange);
    document.removeEventListener("dragenter", onDragEnter, true);
    document.removeEventListener("dragover", onDragOver, true);
    document.removeEventListener("dragleave", onDragLeave, true);
    document.removeEventListener("drop", onDrop, true);
    window.removeEventListener("dragend", onDragReset, true);
    window.removeEventListener("blur", onDragReset);
    window.removeEventListener("paste", onPaste);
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

// ── 5. Tracked Blob & ObjectURL Lifecycle ────────────────────────────────────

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

// ── 6. Pure DOM Helpers, Token Pills, Language Bars & Yielding ───────────────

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
      ? "ws-token-pill is-lang"
      : pt.role === "task"
      ? "ws-token-pill is-task"
      : "ws-token-pill";
    frag.append(
      el(
        "span",
        { className: cls },
        el("span", { textContent: pt.token }),
        pt.id != null ? el("span", { className: "ws-token-id", textContent: `#${pt.id}` }) : null,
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
          "Run transcription or translation to inspect Whisper-Small's 99-language softmax.",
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
      className: idx === 0 ? "ws-bar-fill is-top" : "ws-bar-fill",
      style: { width: `${pct.toFixed(1)}%` },
    });
    frag.append(
      el(
        "div",
        { className: "ws-bar-row" },
        el(
          "div",
          { className: "ws-bar-head" },
          el("span", { textContent: labelText }),
          el("strong", { className: idx === 0 ? "good" : "", textContent: `${pct.toFixed(1)}%` }),
        ),
        el("div", { className: "ws-bar-track" }, fill),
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
      frag.append(el("span", { className: "ws-diff-eq", textContent: op.hyp }));
    } else if (op.kind === "sub") {
      frag.append(
        el(
          "span",
          { className: "ws-diff-sub", title: `Substituted "${op.ref}" -> "${op.hyp}"` },
          el("del", { textContent: op.ref }),
          document.createTextNode("→"),
          el("ins", { textContent: op.hyp }),
        ),
      );
    } else if (op.kind === "del") {
      frag.append(
        el("del", { className: "ws-diff-del", title: "Deleted word", textContent: op.ref }),
      );
    } else if (op.kind === "ins") {
      frag.append(
        el("ins", { className: "ws-diff-ins", title: "Inserted word", textContent: op.hyp }),
      );
    }
  });
  container.replaceChildren(frag);
}

// ── 7. Theme-Aware Canvas 2D Renderers (Design Tokens Only — Zero Hex) ──────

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
    "30 s Whisper-Small encoder window (3000 frames · 80 mel bins)",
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
    "Clip duration (s) — Whisper-Small pads every slice to 30 s (12-layer d_model=768 encoder)",
    padL + plotW / 2,
    h - 8,
  );

  if (!points.length) {
    ctx.fillStyle = t.muted;
    ctx.font = `13px ${t.mono}`;
    ctx.fillText(
      "Run the 2s / 5s / 8s / 11s sweep to plot Whisper-Small's 30s-padded encoder latency",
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
