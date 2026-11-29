// Front-end lifecycle-safe Web Worker clients (LargerClapGeneralEngine + WhisperTinyStageClient),
// generation-guarded live microphone recorder with RMS meter (createMicGuard / createMicRecorder),
// 48 kHz audio decoder & preset loader, capture-safe drag-drop/paste/file wiring, HiDPI Canvas 2D
// visualizers (waveform, 64-band log-mel spectrogram, 512-d audio embedding sparkline + histogram,
// audio x text cosine similarity matrix, ablation chart, acoustic stress chart, CLAP triage ->
// Whisper ASR summary), and tracked Blob cleanup for laion/larger_clap_general.
//
// Invariants:
// - Strict outbound FIFO serialization (<= 1 in-flight op per worker) with ArrayBuffer transfer.
// - Worker-identity guards so late messages from a terminated worker never corrupt state.
// - Fatal "error" / "messageerror" and load-phase error teardown so Retry spawns a clean worker.
// - Immediate-reject dispose() tagged with err.isDisposed = true so Release never flashes .status.err.
// - DOM-only node construction, zero HTML string injection, and zero raw hex color literals anywhere.

import {
  computeWaveformPeaks,
  encodeMonoWav,
  MAX_LENGTH_S,
  PROJECTION_DIM,
  resampleLinear,
  SAMPLE_RATE,
  STAGE2_DTYPE,
  STAGE2_SIZE_MB,
  summarizeEmbedding,
  synthesizeSampleByKind,
  WASM_DTYPE,
  WASM_SIZE_MB,
  WHISPER_SAMPLE_RATE,
} from "./clap-general-core.mjs";

const CLAP_WORKER_URL = new URL("./worker.js", import.meta.url);
const WHISPER_WORKER_URL = new URL("../whisper-tiny/worker.js", import.meta.url);

function makeDisposedError(reason) {
  const err = new Error(reason);
  err.isDisposed = true;
  return err;
}

export function isDisposedError(err) {
  return Boolean(err?.isDisposed || err?.cancelledByEpoch);
}

export function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (v == null || v === false) continue;
    if (k === "className") node.className = v;
    else if (k === "textContent") node.textContent = v;
    else if (k === "dataset") {
      for (const [dk, dv] of Object.entries(v)) node.dataset[dk] = String(dv);
    } else if (k.startsWith("on") && typeof v === "function") {
      node.addEventListener(k.slice(2).toLowerCase(), v);
    } else {
      node.setAttribute(k, v === true ? "" : String(v));
    }
  }
  for (const child of children) {
    if (child == null) continue;
    node.append(child.nodeType ? child : document.createTextNode(String(child)));
  }
  return node;
}

// ── 1. Base FIFO Worker Client ───────────────────────────────────────────────

class FifoWorkerClient {
  constructor({ workerFactory = null, url, name }) {
    this._workerFactory = workerFactory;
    this._url = url;
    this._name = name;
    this.worker = null;
    this.ready = false;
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
      ? this._workerFactory(this._url)
      : new Worker(this._url, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || `${this._name} worker crashed or failed to start`));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error(`${this._name} worker sent an unreadable message`));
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
          // Ignore postMessage failure during teardown.
        }
      }
      try {
        w.terminate();
      } catch {
        // Ignore terminate failure.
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
    while (this._inFlight == null && this._queue.length && this.worker && this.ready) {
      const job = this._queue.shift();
      this._inFlight = job.id;
      this._pending.set(job.id, job);
      try {
        if (job.transfer && job.transfer.length) {
          this.worker.postMessage(job.payload, job.transfer);
        } else {
          this.worker.postMessage(job.payload);
        }
        return;
      } catch (err) {
        this._pending.delete(job.id);
        if (this._inFlight === job.id) this._inFlight = null;
        job.reject(err instanceof Error ? err : new Error(String(err)));
      }
    }
  }

  _resolveReady(info) {
    this.ready = true;
    this._loading = false;
    const waiters = this._loadWaiters;
    this._loadWaiters = [];
    for (const w of waiters) w.resolve(info);
    this._pumpQueue();
  }

  _handleError(msg) {
    const err = new Error(msg.message || `${this._name} worker error`);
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

  _enqueue(payload, transfer = []) {
    return new Promise((resolve, reject) => {
      this._queue.push({ id: payload.id, payload, transfer, resolve, reject });
      this._pumpQueue();
    });
  }

  dispose(reason = `${this._name} released from memory`, { sendDispose = true } = {}) {
    this._teardownWorker(makeDisposedError(reason), { sendDispose });
  }
}

// ── 2. Larger-CLAP General Worker Client ─────────────────────────────────────

export class LargerClapGeneralEngine extends FifoWorkerClient {
  constructor({ workerFactory = null } = {}) {
    super({
      workerFactory,
      url: CLAP_WORKER_URL,
      name: "Larger-CLAP General",
    });
    this.device = "wasm";
    this.dtype = WASM_DTYPE;
    this.sizeMB = WASM_SIZE_MB;
    this.sampleRate = SAMPLE_RATE;
    this.projectionDim = PROJECTION_DIM;
  }

  _info() {
    return {
      device: this.device,
      dtype: this.dtype,
      sizeMB: this.sizeMB,
      sampleRate: this.sampleRate,
      projectionDim: this.projectionDim,
    };
  }

  _onMessage(msg) {
    if (!msg || typeof msg !== "object") return;
    if (msg.type === "progress") {
      this.onProgress?.(msg.p);
    } else if (msg.type === "ready") {
      this.device = msg.device || "wasm";
      this.dtype = msg.dtype || WASM_DTYPE;
      this.sizeMB = msg.sizeMB ?? WASM_SIZE_MB;
      this.sampleRate = msg.sampleRate ?? SAMPLE_RATE;
      this.projectionDim = msg.projectionDim ?? PROJECTION_DIM;
      this._resolveReady(this._info());
    } else if (msg.type === "result") {
      if (msg.id == null) return;
      const job = this._pending.get(msg.id);
      if (!job) return;
      this._pending.delete(msg.id);
      if (this._inFlight === msg.id) this._inFlight = null;
      job.resolve({
        labels: msg.labels || [],
        probs: msg.probs || [],
        logits: msg.logits || [],
        cosines: msg.cosines || [],
        tokenCounts: msg.tokenCounts || [],
        effectiveLogitScale: msg.effectiveLogitScale ?? 14.2857,
        audioEmbed: msg.audioEmbed || [],
        audioNorm: msg.audioNorm ?? 0,
        textNorms: msg.textNorms || [],
        textEmbeds: msg.textEmbeds || null,
        audioDims: msg.audioDims || null,
        textDims: msg.textDims || null,
        spectrogram: msg.spectrogram || null,
        nanCount: msg.nanCount ?? 0,
        ms: msg.ms ?? 0,
        device: msg.device || this.device,
        dtype: msg.dtype || this.dtype,
        durationS: msg.durationS ?? 0,
      });
      this._pumpQueue();
    } else if (msg.type === "error") {
      this._handleError(msg);
    }
  }

  /** Coalesced load() for Xenova/larger_clap_general (WASM q8, 207.05 MB). */
  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) return Promise.resolve(this._info());
    const worker = this._ensureWorker();
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (this._loadWaiters.length === 1 && !this._loading) {
        this._loading = true;
        worker.postMessage({ type: "load" });
      }
    });
  }

  /** Zero-shot classify a 48 kHz mono Float32Array against arbitrary free-text labels. */
  classify(pcm48k, labels, { includeSpectrogram = true, includeTextEmbeds = false } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Larger-CLAP General is not initialised yet."));
    }
    const copy = pcm48k instanceof Float32Array ? pcm48k.slice() : Float32Array.from(pcm48k || []);
    const id = ++this._id;
    return this._enqueue(
      {
        type: "classify",
        id,
        audio: copy,
        labels: Array.isArray(labels) ? labels.map(String) : [String(labels ?? "")],
        includeSpectrogram,
        includeTextEmbeds,
      },
      [copy.buffer],
    );
  }

  /** Terminate worker and reject pending operations with isDisposed=true. */
  dispose(reason = "Larger-CLAP General released from memory") {
    super.dispose(reason, { sendDispose: true });
  }
}

// ── 3. Stage 2 Whisper-Tiny Worker Client (reuses ../whisper-tiny/worker.js) ─

export class WhisperTinyStageClient extends FifoWorkerClient {
  constructor({ workerFactory = null } = {}) {
    super({
      workerFactory,
      url: WHISPER_WORKER_URL,
      name: "Whisper-Tiny Multilingual (Xenova/whisper-tiny)",
    });
    this.device = "wasm";
    this.dtype = STAGE2_DTYPE;
    this.sizeMB = STAGE2_SIZE_MB;
  }

  _info() {
    return { device: this.device, dtype: this.dtype, sizeMB: this.sizeMB };
  }

  _onMessage(msg) {
    if (!msg || typeof msg !== "object") return;
    if (msg.type === "progress") {
      this.onProgress?.(msg.p);
    } else if (msg.type === "ready") {
      this.device = msg.device || "wasm";
      this.dtype = msg.dtype || STAGE2_DTYPE;
      this.sizeMB = msg.sizeMB ?? STAGE2_SIZE_MB;
      this._resolveReady(this._info());
    } else if (msg.type === "result") {
      if (msg.id == null) return;
      const job = this._pending.get(msg.id);
      if (!job) return;
      this._pending.delete(msg.id);
      if (this._inFlight === msg.id) this._inFlight = null;
      job.resolve(msg);
      this._pumpQueue();
    } else if (msg.type === "error") {
      this._handleError(msg);
    }
  }

  /** Coalesced load() for Xenova/whisper-tiny via ../whisper-tiny/worker.js. */
  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) return Promise.resolve(this._info());
    const worker = this._ensureWorker();
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (this._loadWaiters.length === 1 && !this._loading) {
        this._loading = true;
        worker.postMessage({ type: "load" });
      }
    });
  }

  /** Transcribe a 16 kHz mono Float32Array off the main thread in strict FIFO order. */
  transcribe(
    pcm16k,
    {
      language = "auto",
      task = "transcribe",
      detectLanguage = true,
      returnTimestamps = true,
      maxNewTokens = 0,
      noRepeatNgramSize = 3,
    } = {},
  ) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Stage 2 Whisper-Tiny is not initialised yet."));
    }
    const copy = pcm16k instanceof Float32Array ? pcm16k.slice() : Float32Array.from(pcm16k || []);
    const id = ++this._id;
    return this._enqueue(
      {
        type: "transcribe",
        id,
        audio: copy,
        audioDur: copy.length / WHISPER_SAMPLE_RATE,
        language,
        task,
        detectLanguage,
        returnTimestamps,
        maxNewTokens,
        noRepeatNgramSize,
      },
      [copy.buffer],
    );
  }

  /** Send dispose message and terminate worker with isDisposed=true. */
  dispose(reason = "Stage 2 (Whisper-Tiny) released from memory") {
    super.dispose(reason, { sendDispose: true });
  }
}

// ── 4. Generation-Guarded Microphone Recorder (Zero Hot-Mic Leak + RMS Meter) ─

export function createMicGuard({ getUserMedia = null } = {}) {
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
        audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false },
      },
    ) {
      if (starting) {
        return { ok: false, reason: "already-starting", stream: null, gen: _startGen };
      }
      const fn = getUserMedia ||
        (typeof navigator !== "undefined" && navigator.mediaDevices?.getUserMedia
          ? (c) => navigator.mediaDevices.getUserMedia(c)
          : null);
      if (typeof fn !== "function") {
        throw new Error(
          "Microphone capture is unavailable in this browser or context (requires HTTPS or localhost).",
        );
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

function classifyMicError(err) {
  const name = err?.name || "";
  if (name === "NotAllowedError" || name === "PermissionDeniedError" || name === "SecurityError") {
    return "Microphone permission was denied. Allow mic access in your browser address bar, or use an audio sample / file upload.";
  }
  if (name === "NotFoundError" || name === "DevicesNotFoundError") {
    return "No microphone was found on this device. Connect a microphone or upload an audio file instead.";
  }
  if (name === "NotReadableError" || name === "TrackStartError") {
    return "Microphone is busy in another app or tab. Close it and retry.";
  }
  return err?.message || String(err);
}

export function createMicRecorder({
  micGuard = createMicGuard(),
  maxDurationSec = MAX_LENGTH_S,
  MediaRecorderCtor = null,
} = {}) {
  let recording = false;
  let mediaRecorder = null;
  let audioCtx = null;
  let rafId = 0;
  let tickTimer = null;
  let capTimer = null;
  let chunks = [];
  let sessionGen = 0;
  let startedAt = 0;

  const stopMeter = () => {
    if (rafId) {
      cancelAnimationFrame(rafId);
      rafId = 0;
    }
    if (tickTimer) {
      clearInterval(tickTimer);
      tickTimer = null;
    }
    if (capTimer) {
      clearTimeout(capTimer);
      capTimer = null;
    }
    if (audioCtx) {
      try {
        void audioCtx.close();
      } catch {
        // Ignore AudioContext close error.
      }
      audioCtx = null;
    }
  };

  const cleanupAll = () => {
    stopMeter();
    micGuard.release();
    recording = false;
  };

  return {
    micGuard,
    get isRecording() {
      return recording;
    },
    get isPending() {
      return micGuard.starting;
    },
    async start({ onLevel, onTick, onFinish, onError } = {}) {
      if (recording || micGuard.starting) return false;
      const mySession = ++sessionGen;
      let acq;
      try {
        acq = await micGuard.acquire({
          audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false },
        });
      } catch (err) {
        throw new Error(classifyMicError(err));
      }
      if (!acq.ok || !acq.stream || mySession !== sessionGen) {
        if (acq.stream) micGuard.release(acq.stream);
        return false;
      }

      const Recorder = MediaRecorderCtor ||
        (typeof MediaRecorder !== "undefined" ? MediaRecorder : null);
      if (typeof Recorder !== "function") {
        micGuard.release(acq.stream);
        throw new Error("MediaRecorder is not supported in this browser.");
      }

      chunks = [];
      startedAt = performance.now();

      try {
        const mimeCandidates = [
          "audio/webm;codecs=opus",
          "audio/webm",
          "audio/ogg;codecs=opus",
          "audio/mp4",
        ];
        let mimeType = "";
        if (typeof Recorder.isTypeSupported === "function") {
          for (const c of mimeCandidates) {
            try {
              if (Recorder.isTypeSupported(c)) {
                mimeType = c;
                break;
              }
            } catch {
              // Keep checking supported MIME types.
            }
          }
        }
        const rec = mimeType ? new Recorder(acq.stream, { mimeType }) : new Recorder(acq.stream);
        mediaRecorder = rec;
        recording = true;

        const AC = globalThis.AudioContext || globalThis.webkitAudioContext;
        if (AC && typeof requestAnimationFrame === "function") {
          try {
            audioCtx = new AC();
            const src = audioCtx.createMediaStreamSource(acq.stream);
            const analyser = audioCtx.createAnalyser();
            analyser.fftSize = 1024;
            src.connect(analyser);
            const buf = new Float32Array(analyser.fftSize);
            const loop = () => {
              if (!recording || mySession !== sessionGen) return;
              analyser.getFloatTimeDomainData(buf);
              let sq = 0;
              for (let i = 0; i < buf.length; i++) sq += buf[i] * buf[i];
              const rms = Math.sqrt(sq / buf.length);
              onLevel?.(Math.min(1, rms * 4.5));
              rafId = requestAnimationFrame(loop);
            };
            rafId = requestAnimationFrame(loop);
          } catch {
            // Meter is progressive enhancement; recording still works without AnalyserNode.
          }
        }

        rec.addEventListener("dataavailable", (e) => {
          if (mySession !== sessionGen) return;
          if (e.data && e.data.size > 0) chunks.push(e.data);
        });

        rec.addEventListener("error", (e) => {
          chunks = [];
          if (mediaRecorder === rec) mediaRecorder = null;
          cleanupAll();
          onLevel?.(0);
          if (mySession === sessionGen) {
            onError?.(e?.error || new Error("Microphone recorder encountered an error."));
          }
        });

        rec.addEventListener("stop", async () => {
          const captured = chunks;
          chunks = [];
          const usedMime = rec.mimeType || mimeType || "audio/webm";
          if (mediaRecorder === rec) mediaRecorder = null;
          cleanupAll();
          onLevel?.(0);
          if (mySession !== sessionGen || !captured.length) {
            onFinish?.(null);
            return;
          }
          try {
            const blob = new Blob(captured, { type: usedMime });
            const pcm48k = await decodeAudioToMono48k(blob);
            if (mySession !== sessionGen) return;
            onFinish?.(pcm48k);
          } catch (err) {
            if (mySession === sessionGen) onError?.(err);
          }
        });

        rec.start(150);
        tickTimer = setInterval(() => {
          if (!recording || mySession !== sessionGen) return;
          const elapsed = (performance.now() - startedAt) / 1000;
          onTick?.(Math.min(maxDurationSec, elapsed), maxDurationSec);
        }, 120);
        capTimer = setTimeout(() => {
          if (recording && mySession === sessionGen) this.stop();
        }, maxDurationSec * 1000);
        return true;
      } catch (err) {
        mediaRecorder = null;
        cleanupAll();
        throw err;
      }
    },
    stop() {
      if (mediaRecorder && mediaRecorder.state !== "inactive") {
        try {
          mediaRecorder.stop();
        } catch {
          cleanupAll();
        }
      } else {
        cleanupAll();
      }
    },
    abort() {
      sessionGen += 1;
      chunks = [];
      const rec = mediaRecorder;
      mediaRecorder = null;
      if (rec && rec.state !== "inactive") {
        try {
          rec.stop();
        } catch {
          // Ignore stop failure during abort.
        }
      }
      micGuard.abort();
      cleanupAll();
    },
  };
}

// ── 5. 48 kHz Audio Decoding, Preset Loading & Tracked Audio URLs ────────────

const audioUrls = new Set();

export function pcmToAudioUrl(pcm, sampleRate = SAMPLE_RATE) {
  const wav = encodeMonoWav(pcm, sampleRate);
  const url = URL.createObjectURL(new Blob([wav], { type: "audio/wav" }));
  audioUrls.add(url);
  return url;
}

export function revokeAudioUrl(url) {
  if (url && audioUrls.has(url)) {
    try {
      URL.revokeObjectURL(url);
    } catch {
      // Ignore revoke error.
    }
    audioUrls.delete(url);
  }
}

export function revokeAllAudioUrls() {
  for (const url of [...audioUrls]) revokeAudioUrl(url);
}

/** Decode any browser-supported audio Blob/File/ArrayBuffer to 48 kHz mono Float32Array. */
export async function decodeAudioToMono48k(source, maxSec = MAX_LENGTH_S) {
  const buf = source instanceof ArrayBuffer
    ? source.slice(0)
    : typeof source?.arrayBuffer === "function"
    ? await source.arrayBuffer()
    : null;
  if (!buf || buf.byteLength === 0) {
    throw new Error("Audio input is empty.");
  }

  const AC = globalThis.AudioContext || globalThis.webkitAudioContext;
  if (!AC) throw new Error("Web Audio API is unavailable in this browser.");

  const ctx = new AC();
  let decoded;
  try {
    decoded = await ctx.decodeAudioData(buf);
  } finally {
    try {
      await ctx.close();
    } catch {
      // Ignore AudioContext close error.
    }
  }

  const channels = decoded.numberOfChannels || 1;
  const maxInputSamples = maxSec
    ? Math.min(decoded.length, Math.round(maxSec * decoded.sampleRate))
    : decoded.length;
  const mono = new Float32Array(maxInputSamples);
  for (let ch = 0; ch < channels; ch++) {
    const data = decoded.getChannelData(ch);
    const scale = 1 / channels;
    for (let i = 0; i < maxInputSamples; i++) mono[i] += data[i] * scale;
  }

  if (decoded.sampleRate === SAMPLE_RATE) return mono;

  const targetLen = Math.max(1, Math.round((mono.length / decoded.sampleRate) * SAMPLE_RATE));
  const OAC = globalThis.OfflineAudioContext || globalThis.webkitOfflineAudioContext;
  if (OAC) {
    try {
      const offline = new OAC(1, targetLen, SAMPLE_RATE);
      const buffer = offline.createBuffer(1, mono.length, decoded.sampleRate);
      buffer.copyToChannel(mono, 0);
      const src = offline.createBufferSource();
      src.buffer = buffer;
      src.connect(offline.destination);
      src.start(0);
      const rendered = await offline.startRendering();
      return rendered.getChannelData(0).slice();
    } catch {
      // Fall back to deterministic linear resampling below.
    }
  }
  return resampleLinear(mono, decoded.sampleRate, SAMPLE_RATE);
}

/** Load either a verified repo audio fixture (relative to this module) or deterministic synthesis. */
export async function loadPresetAudio(preset) {
  if (!preset) throw new Error("No audio preset specified.");
  if (preset.sourceType === "synth") {
    return synthesizeSampleByKind(preset.synthKind, SAMPLE_RATE);
  }
  const url = new URL(preset.relPath, import.meta.url);
  const resp = await fetch(url);
  if (!resp.ok) throw new Error(`HTTP ${resp.status} loading ${preset.shortLabel}`);
  const arr = await resp.arrayBuffer();
  return await decodeAudioToMono48k(arr, preset.maxSec ?? MAX_LENGTH_S);
}

// ── 6. Capture-Safe Drag-Drop, Visible File Input & Window Paste Wiring ──────

function isAudioLikeFile(file) {
  if (!file) return false;
  const type = String(file.type || "").toLowerCase();
  const name = String(file.name || "").toLowerCase();
  if (type.startsWith("audio/")) return true;
  return /\.(wav|mp3|ogg|flac|m4a|aac|opus|webm|aif|aiff)$/i.test(name);
}

/**
 * Effortless audio input wiring:
 * - Visible >=44x44px <input type="file" accept="audio/*"> inside full-hitbox label.
 * - Drag-and-drop without halting event propagation; capture-level cleanup prevents sticky drag highlight.
 * - handleFiles() try/catch/finally ALWAYS resets isReading + input.value = "".
 * - window paste listener checks !e.defaultPrevented and ignores editable inputs/textareas.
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

// ── 7. Design-Token Reader & HiDPI Canvas 2D Visualizers ─────────────────────

export function readThemeTokens() {
  if (typeof document === "undefined" || typeof getComputedStyle !== "function") {
    return {
      bg: "Canvas",
      bgRaised: "Canvas",
      bgSecondary: "Canvas",
      color: "CanvasText",
      muted: "GrayText",
      border: "GrayText",
      accent: "Highlight",
      good: "CanvasText",
      bad: "CanvasText",
      warn: "CanvasText",
      fontMono: "ui-monospace, monospace",
      fontBody: "system-ui, sans-serif",
    };
  }
  const cs = getComputedStyle(document.documentElement);
  const get = (name, fb) => cs.getPropertyValue(name).trim() || fb;
  return {
    bg: get("--background", "Canvas"),
    bgRaised: get("--bg-raised", "Canvas"),
    bgSecondary: get("--bg-secondary", "Canvas"),
    color: get("--color", "CanvasText"),
    muted: get("--muted", "GrayText"),
    border: get("--border", "GrayText"),
    accent: get("--accent", "Highlight"),
    good: get("--good", "Highlight"),
    bad: get("--bad", "Mark"),
    warn: get("--warn", "Mark"),
    fontMono: get("--font-mono", "ui-monospace, monospace"),
    fontBody: get("--font-body", "system-ui, sans-serif"),
  };
}

function cssColorToRgba(cssColor) {
  const c = document.createElement("canvas");
  c.width = 1;
  c.height = 1;
  const ctx = c.getContext("2d", { willReadFrequently: true });
  ctx.fillStyle = cssColor;
  ctx.fillRect(0, 0, 1, 1);
  const d = ctx.getImageData(0, 0, 1, 1).data;
  return [d[0], d[1], d[2]];
}

function setupHiDpiCanvas(canvas, cssHeight) {
  const dpr = Math.max(1, Math.min(2, window.devicePixelRatio || 1));
  const rect = canvas.getBoundingClientRect();
  const cssW = Math.max(260, Math.round(rect.width || canvas.clientWidth || 600));
  const cssH = Math.max(120, Math.round(cssHeight));
  canvas.width = Math.round(cssW * dpr);
  canvas.height = Math.round(cssH * dpr);
  canvas.style.blockSize = `${cssH}px`;
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w: cssW, h: cssH };
}

function truncateText(ctx, text, maxW) {
  const s = String(text ?? "");
  if (ctx.measureText(s).width <= maxW) return s;
  const ell = "…";
  let lo = 0;
  let hi = s.length;
  while (lo < hi) {
    const mid = Math.ceil((lo + hi) / 2);
    if (ctx.measureText(s.slice(0, mid) + ell).width <= maxW) lo = mid;
    else hi = mid - 1;
  }
  return lo > 0 ? s.slice(0, lo) + ell : ell;
}

/** Render 48 kHz mono PCM waveform envelope onto a HiDPI Canvas 2D surface. */
export function renderWaveformCanvas(
  canvas,
  pcm,
  { sampleRate = SAMPLE_RATE, title = "48 kHz Mono Waveform", highlightEndSec = null } = {},
) {
  if (!canvas) return;
  const tokens = readThemeTokens();
  const { ctx, w, h } = setupHiDpiCanvas(canvas, 136);
  ctx.fillStyle = tokens.bgRaised;
  ctx.fillRect(0, 0, w, h);

  const dur = pcm?.length ? pcm.length / sampleRate : 0;
  ctx.fillStyle = tokens.muted;
  ctx.font = `600 11px ${tokens.fontMono}`;
  ctx.fillText(`${title} · ${dur.toFixed(2)} s @ ${sampleRate} Hz`, 10, 17);

  const plotTop = 26;
  const plotH = h - 38;
  const midY = plotTop + plotH / 2;

  ctx.strokeStyle = tokens.border;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(10, midY);
  ctx.lineTo(w - 10, midY);
  ctx.stroke();

  if (!pcm || pcm.length === 0) return;

  const plotW = w - 20;
  if (highlightEndSec != null && dur > 0) {
    const frac = Math.max(0, Math.min(1, highlightEndSec / dur));
    ctx.fillStyle = tokens.bgSecondary;
    ctx.fillRect(10, plotTop, plotW * frac, plotH);
  }

  const bins = Math.min(240, Math.max(40, Math.floor(plotW / 2)));
  const peaks = computeWaveformPeaks(pcm, bins);
  const barW = plotW / peaks.length;

  ctx.fillStyle = tokens.accent;
  for (let i = 0; i < peaks.length; i++) {
    const x = 10 + i * barW;
    const yHi = midY - peaks[i].max * (plotH * 0.45);
    const yLo = midY - peaks[i].min * (plotH * 0.45);
    const bh = Math.max(1.5, yLo - yHi);
    ctx.fillRect(x, yHi, Math.max(1, barW - 0.8), bh);
  }
}

/** Render real 64-band log-mel spectrogram (50-14000 Hz) using theme-derived color ramp. */
export function renderSpectrogramCanvas(canvas, spectrogram) {
  if (!canvas) return;
  const tokens = readThemeTokens();
  const { ctx, w, h } = setupHiDpiCanvas(canvas, 190);
  ctx.fillStyle = tokens.bgRaised;
  ctx.fillRect(0, 0, w, h);

  ctx.fillStyle = tokens.muted;
  ctx.font = `600 11px ${tokens.fontMono}`;
  if (!spectrogram?.data?.length) {
    ctx.fillText("64-band log-mel spectrogram (50-14,000 Hz) renders after inference.", 12, 24);
    return;
  }

  const { data, frames, mels, min, max } = spectrogram;
  ctx.fillText(
    `64-band Log-Mel Spectrogram (${frames} frames × ${mels} mel bands · 50 Hz – 14 kHz)`,
    10,
    16,
  );

  const c0 = cssColorToRgba(tokens.bgSecondary);
  const c1 = cssColorToRgba(tokens.accent);
  const c2 = cssColorToRgba(tokens.warn);
  const c3 = cssColorToRgba(tokens.color);

  const off = document.createElement("canvas");
  off.width = frames;
  off.height = mels;
  const octx = off.getContext("2d");
  const img = octx.createImageData(frames, mels);
  const span = max - min || 1;

  for (let f = 0; f < frames; f++) {
    for (let m = 0; m < mels; m++) {
      const val = Math.max(0, Math.min(1, (data[f * mels + m] - min) / span));
      let r;
      let g;
      let b;
      if (val < 0.45) {
        const t = val / 0.45;
        r = c0[0] + (c1[0] - c0[0]) * t;
        g = c0[1] + (c1[1] - c0[1]) * t;
        b = c0[2] + (c1[2] - c0[2]) * t;
      } else if (val < 0.8) {
        const t = (val - 0.45) / 0.35;
        r = c1[0] + (c2[0] - c1[0]) * t;
        g = c1[1] + (c2[1] - c1[1]) * t;
        b = c1[2] + (c2[2] - c1[2]) * t;
      } else {
        const t = (val - 0.8) / 0.2;
        r = c2[0] + (c3[0] - c2[0]) * t;
        g = c2[1] + (c3[1] - c2[1]) * t;
        b = c2[2] + (c3[2] - c2[2]) * t;
      }
      const row = mels - 1 - m;
      const pIdx = (row * frames + f) * 4;
      img.data[pIdx] = Math.round(r);
      img.data[pIdx + 1] = Math.round(g);
      img.data[pIdx + 2] = Math.round(b);
      img.data[pIdx + 3] = 255;
    }
  }
  octx.putImageData(img, 0, 0);

  const plotTop = 24;
  const plotH = h - 34;
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(off, 10, plotTop, w - 20, plotH);
  ctx.strokeStyle = tokens.border;
  ctx.strokeRect(10, plotTop, w - 20, plotH);
}

/** Render 512-d CLAP audio embedding sparkline + 16-bin histogram. */
export function renderAudioEmbeddingCanvas(canvas, audioEmbed) {
  if (!canvas) return;
  const tokens = readThemeTokens();
  const { ctx, w, h } = setupHiDpiCanvas(canvas, 190);
  ctx.fillStyle = tokens.bgRaised;
  ctx.fillRect(0, 0, w, h);

  if (!audioEmbed?.length) {
    ctx.fillStyle = tokens.muted;
    ctx.font = `600 11px ${tokens.fontMono}`;
    ctx.fillText("512-d joint audio embedding sparkline renders after inference.", 12, 24);
    return;
  }

  const stats = summarizeEmbedding(audioEmbed, 16);
  ctx.fillStyle = tokens.muted;
  ctx.font = `600 11px ${tokens.fontMono}`;
  ctx.fillText(
    `512-d Audio Embedding · L2=${stats.norm.toFixed(4)} · [${stats.min.toFixed(3)}, ${
      stats.max.toFixed(3)
    }]`,
    10,
    16,
  );

  const sparkTop = 26;
  const sparkH = 72;
  const midY = sparkTop + sparkH / 2;
  const absMax = Math.max(Math.abs(stats.min), Math.abs(stats.max), 1e-4);

  ctx.strokeStyle = tokens.border;
  ctx.beginPath();
  ctx.moveTo(10, midY);
  ctx.lineTo(w - 10, midY);
  ctx.stroke();

  ctx.strokeStyle = tokens.accent;
  ctx.lineWidth = 1.2;
  ctx.beginPath();
  const plotW = w - 20;
  for (let i = 0; i < audioEmbed.length; i++) {
    const x = 10 + (i / (audioEmbed.length - 1)) * plotW;
    const y = midY - (audioEmbed[i] / absMax) * (sparkH * 0.45);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.stroke();

  const histTop = 112;
  const histH = h - histTop - 16;
  const maxBin = Math.max(1, ...stats.histogram);
  const barW = plotW / stats.histogram.length;
  ctx.fillStyle = tokens.good;
  for (let b = 0; b < stats.histogram.length; b++) {
    const bh = (stats.histogram[b] / maxBin) * histH;
    ctx.fillRect(10 + b * barW + 2, histTop + histH - bh, Math.max(2, barW - 4), bh);
  }
}

/** Render Basics cross-modal Audio x Caption Cosine Similarity Matrix heatmap. */
export function renderCosineMatrixCanvas(canvas, rowLabels = [], colLabels = [], matrix = []) {
  if (!canvas) return;
  const tokens = readThemeTokens();
  const rows = rowLabels.length;
  const cols = colLabels.length;
  const cssH = Math.max(190, 74 + Math.max(1, rows) * 34);
  const { ctx, w, h } = setupHiDpiCanvas(canvas, cssH);
  ctx.fillStyle = tokens.bgRaised;
  ctx.fillRect(0, 0, w, h);

  ctx.fillStyle = tokens.muted;
  ctx.font = `600 11px ${tokens.fontMono}`;
  if (!rows || !cols || !matrix.length) {
    ctx.fillText(
      "Audio × Text cross-modal cosine similarity matrix renders after running the lab.",
      12,
      24,
    );
    return;
  }

  ctx.fillText("512-d Audio × Caption Raw Cosine Similarity Matrix", 12, 18);

  const labelW = Math.min(130, Math.round(w * 0.3));
  const gridX = 12 + labelW;
  const gridY = 50;
  const gridW = Math.max(110, w - gridX - 12);
  const gridH = h - gridY - 12;
  const cellW = gridW / cols;
  const cellH = gridH / rows;

  const baseRgb = cssColorToRgba(tokens.bgSecondary);
  const accentRgb = cssColorToRgba(tokens.accent);
  const goodRgb = cssColorToRgba(tokens.good);

  for (let c = 0; c < cols; c++) {
    ctx.fillStyle = tokens.muted;
    ctx.font = `600 10px ${tokens.fontMono}`;
    ctx.fillText(truncateText(ctx, colLabels[c], cellW - 6), gridX + c * cellW + 4, gridY - 8);
  }

  let minC = Infinity;
  let maxC = -Infinity;
  for (const row of matrix) {
    for (const v of row) {
      if (v < minC) minC = v;
      if (v > maxC) maxC = v;
    }
  }
  const span = Math.max(0.05, maxC - minC);

  for (let r = 0; r < rows; r++) {
    const y = gridY + r * cellH;
    ctx.fillStyle = tokens.color;
    ctx.font = `600 11px ${tokens.fontBody}`;
    ctx.fillText(truncateText(ctx, rowLabels[r], labelW - 8), 12, y + cellH / 2 + 4);

    let bestCol = 0;
    let bestVal = -Infinity;
    for (let c = 0; c < cols; c++) {
      if ((matrix[r]?.[c] ?? -Infinity) > bestVal) {
        bestVal = matrix[r][c];
        bestCol = c;
      }
    }

    for (let c = 0; c < cols; c++) {
      const val = matrix[r]?.[c] ?? 0;
      const t = Math.max(0, Math.min(1, (val - minC) / span));
      const target = c === bestCol ? goodRgb : accentRgb;
      const mix = t * 0.65;
      const cr = Math.round(baseRgb[0] + (target[0] - baseRgb[0]) * mix);
      const cg = Math.round(baseRgb[1] + (target[1] - baseRgb[1]) * mix);
      const cb = Math.round(baseRgb[2] + (target[2] - baseRgb[2]) * mix);
      ctx.fillStyle = `rgb(${cr} ${cg} ${cb})`;
      const x = gridX + c * cellW;
      ctx.fillRect(x + 1, y + 1, Math.max(2, cellW - 2), Math.max(2, cellH - 2));

      if (c === bestCol) {
        ctx.strokeStyle = tokens.good;
        ctx.lineWidth = 1.6;
        ctx.strokeRect(x + 1.5, y + 1.5, Math.max(1, cellW - 3), Math.max(1, cellH - 3));
      }

      ctx.fillStyle = tokens.color;
      ctx.font = `600 10px ${tokens.fontMono}`;
      ctx.fillText(val.toFixed(2), x + 5, y + cellH / 2 + 4);
    }
  }
}

/** Render Basics windowing / repeatpad crop comparison bars. */
export function renderAblationCanvas(
  canvas,
  rows,
  title = "10-Second RepeatPad Window Sensitivity",
) {
  if (!canvas) return;
  const tokens = readThemeTokens();
  const rowH = 38;
  const cssH = Math.max(150, 44 + (rows?.length || 1) * rowH);
  const { ctx, w, h } = setupHiDpiCanvas(canvas, cssH);
  ctx.fillStyle = tokens.bgRaised;
  ctx.fillRect(0, 0, w, h);

  ctx.fillStyle = tokens.muted;
  ctx.font = `600 11px ${tokens.fontMono}`;
  ctx.fillText(title, 12, 18);

  if (!rows?.length) return;
  const labelW = Math.min(185, Math.round(w * 0.36));
  const barX = 12 + labelW;
  const barW = Math.max(70, w - barX - 72);

  rows.forEach((r, idx) => {
    const y = 32 + idx * rowH;
    ctx.fillStyle = tokens.color;
    ctx.font = `600 11px ${tokens.fontBody}`;
    ctx.fillText(truncateText(ctx, r.condition, labelW - 8), 12, y + 14);
    ctx.fillStyle = tokens.muted;
    ctx.font = `500 10px ${tokens.fontMono}`;
    ctx.fillText(truncateText(ctx, r.topLabel, labelW - 8), 12, y + 27);

    ctx.fillStyle = tokens.bgSecondary;
    ctx.fillRect(barX, y + 4, barW, 11);
    ctx.fillStyle = tokens.accent;
    ctx.fillRect(barX, y + 4, Math.max(0, Math.min(1, r.topProb)) * barW, 11);

    ctx.fillStyle = tokens.bgSecondary;
    ctx.fillRect(barX, y + 18, barW, 9);
    ctx.fillStyle = tokens.good;
    ctx.fillRect(barX, y + 18, Math.max(0, Math.min(1, r.topCosine)) * barW, 9);

    ctx.fillStyle = tokens.color;
    ctx.font = `600 10px ${tokens.fontMono}`;
    ctx.fillText(`${(r.topProb * 100).toFixed(1)}%`, barX + barW + 8, y + 13);
    ctx.fillStyle = tokens.muted;
    ctx.fillText(`c=${r.topCosine.toFixed(2)}`, barX + barW + 8, y + 26);
  });
}

/** Render Wild perturbation calibration shift chart (Top-1 prob vs Normalized Entropy). */
export function renderWildStressCanvas(canvas, rows) {
  if (!canvas) return;
  const tokens = readThemeTokens();
  const rowH = 36;
  const cssH = Math.max(170, 44 + (rows?.length || 1) * rowH);
  const { ctx, w, h } = setupHiDpiCanvas(canvas, cssH);
  ctx.fillStyle = tokens.bgRaised;
  ctx.fillRect(0, 0, w, h);

  ctx.fillStyle = tokens.muted;
  ctx.font = `600 11px ${tokens.fontMono}`;
  ctx.fillText("Top-1 Confidence (good/warn/bad) vs Normalized Entropy (warn)", 12, 18);

  if (!rows?.length) return;
  const labelW = Math.min(190, Math.round(w * 0.37));
  const barX = 12 + labelW;
  const barW = Math.max(70, w - barX - 66);

  rows.forEach((r, idx) => {
    const y = 32 + idx * rowH;
    ctx.fillStyle = tokens.color;
    ctx.font = `600 11px ${tokens.fontBody}`;
    ctx.fillText(truncateText(ctx, r.name, labelW - 8), 12, y + 13);
    ctx.fillStyle = tokens.muted;
    ctx.font = `500 10px ${tokens.fontMono}`;
    ctx.fillText(truncateText(ctx, r.topLabel, labelW - 8), 12, y + 25);

    ctx.fillStyle = tokens.bgSecondary;
    ctx.fillRect(barX, y + 4, barW, 10);
    ctx.fillRect(barX, y + 17, barW, 8);

    ctx.fillStyle = r.tone === "good" ? tokens.good : r.tone === "warn" ? tokens.warn : tokens.bad;
    ctx.fillRect(barX, y + 4, Math.max(0, Math.min(1, r.topProb)) * barW, 10);

    ctx.fillStyle = tokens.warn;
    ctx.fillRect(barX, y + 17, Math.max(0, Math.min(1, r.entropy)) * barW, 8);

    ctx.fillStyle = tokens.color;
    ctx.font = `600 10px ${tokens.fontMono}`;
    ctx.fillText(`${(r.topProb * 100).toFixed(0)}%`, barX + barW + 8, y + 13);
    ctx.fillStyle = tokens.muted;
    ctx.fillText(`H=${r.entropy.toFixed(2)}`, barX + barW + 8, y + 25);
  });
}

/** Render Multi-Model Stage 1 CLAP Triage Bars + Stage 2 Whisper ASR Status. */
export function renderTriageAsrCanvas(canvas, rankedRows = [], triage = null) {
  if (!canvas) return;
  const tokens = readThemeTokens();
  const rows = rankedRows.slice(0, 6);
  const cssH = Math.max(175, 50 + Math.max(1, rows.length) * 30);
  const { ctx, w, h } = setupHiDpiCanvas(canvas, cssH);
  ctx.fillStyle = tokens.bgRaised;
  ctx.fillRect(0, 0, w, h);

  ctx.fillStyle = tokens.muted;
  ctx.font = `600 11px ${tokens.fontMono}`;
  if (!rows.length) {
    ctx.fillText("Run Stage 1 Larger-CLAP acoustic triage to inspect category routing.", 12, 24);
    return;
  }

  const gateTxt = triage
    ? `Stage 1 Triage -> ${
      triage.routeToWhisper ? "ROUTE TO WHISPER ASR" : "NON-SPEECH SCENE (SKIP ASR)"
    }`
    : "Stage 1 Larger-CLAP Acoustic Triage";
  ctx.fillStyle = triage?.routeToWhisper ? tokens.good : tokens.accent;
  ctx.fillText(truncateText(ctx, gateTxt, w - 24), 12, 18);

  const labelW = Math.min(195, Math.round(w * 0.38));
  const barX = 12 + labelW;
  const barW = Math.max(60, w - barX - 66);

  rows.forEach((r, idx) => {
    const y = 34 + idx * 30;
    const isSpeechLabel = /(speech|talking|voice|vocal|singing)/.test(
      String(r.label || "").toLowerCase(),
    );
    ctx.fillStyle = tokens.color;
    ctx.font = `600 11px ${tokens.fontBody}`;
    ctx.fillText(truncateText(ctx, r.label, labelW - 8), 12, y + 14);

    ctx.fillStyle = tokens.bgSecondary;
    ctx.fillRect(barX, y + 4, barW, 13);
    ctx.fillStyle = isSpeechLabel ? tokens.good : tokens.accent;
    ctx.fillRect(barX, y + 4, Math.max(0, Math.min(1, r.score)) * barW, 13);

    ctx.fillStyle = tokens.color;
    ctx.font = `600 10px ${tokens.fontMono}`;
    ctx.fillText(`${(r.score * 100).toFixed(1)}%`, barX + barW + 8, y + 14);
  });
}

// ── 8. Tracked Blob Download & Cooperative Yield ─────────────────────────────

const pendingUrls = new Set();

export function triggerBlobDownload(filename, content, mimeType = "text/plain;charset=utf-8") {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  pendingUrls.add(url);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.style.display = "none";
  document.body.append(a);
  a.click();
  setTimeout(() => {
    a.remove();
    URL.revokeObjectURL(url);
    pendingUrls.delete(url);
  }, 1500);
}

export function revokePendingDownloads() {
  for (const url of [...pendingUrls]) {
    try {
      URL.revokeObjectURL(url);
    } catch {
      // Ignore revoke error.
    }
  }
  pendingUrls.clear();
}

export function yieldToMain() {
  if (typeof globalThis.scheduler?.yield === "function") {
    return globalThis.scheduler.yield();
  }
  return new Promise((resolve) => setTimeout(resolve, 0));
}
