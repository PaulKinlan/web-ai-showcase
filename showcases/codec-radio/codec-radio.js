// Interactive 3-model neural voice postcard & walkie-talkie controller for /showcases/codec-radio/
// ("Codec Radio — 1 kbps Neural Voice Postcard & Walkie-Talkie").
//
// Reuses THREE existing built workers directly with ZERO weight duplication (100% shared Cache Storage):
//   Stage 1: ../../models/snac-24khz-audio-codec/worker.js  ("onnx-community/snac_24khz-ONNX", 80.3 MB fp32)
//   Stage 2: ../../models/smart-turn-v3/worker.js           ("onnx-community/smart-turn-v3-ONNX", 8.6 MB q8)
//   Stage 3: ../../models/wespeaker-resnet34-lm/worker.js   ("onnx-community/wespeaker-voxceleb-resnet34-LM", 6.69 MB q8)
//
// Zero top-level DOM access so Node unit tests can cleanly import worker clients, RadioMicRecorder,
// driveLoaderElement, isDisposedError, and STAGE_WORKER_URLS.

import {
  applyTierAblation,
  clamp,
  CODEBOOK_SIZE,
  CODEBOOK_TIERS,
  CODEC_ONLY_MB,
  computeAudioRms,
  computePostcardBudget,
  computeSnrAndEnvelope,
  computeWaveformBins,
  CURATED_PRESETS,
  DEFAULT_TURN_THRESHOLD,
  DEFAULT_VOICEPRINT_THRESHOLD,
  encodeMonoWav,
  encodePostcardHash,
  evaluateTurnGate,
  evaluateVoiceprintSeal,
  formatByteSize,
  formatPostcardTelemetryCsv,
  formatPostcardTelemetryJson,
  FULL_STACK_MB,
  getPresetById,
  normalizeCodeTiers,
  parsePostcardHash,
  parseWavToFloat32,
  quantizeVoiceprint16,
  resampleLinear,
  sliceAudioWindow,
  SNAC_SAMPLE_RATE,
  SPEECH_SAMPLE_RATE,
  STAGE_BY_ID,
  STAGE_IDS,
  unpackPostcard,
  VOICEPRINT_BITS,
  voiceprintDigestToHex,
} from "./codec-radio-core.mjs";

export const STAGE_WORKER_URLS = Object.freeze({
  snac: new URL("../../models/snac-24khz-audio-codec/worker.js", import.meta.url),
  turn: new URL("../../models/smart-turn-v3/worker.js", import.meta.url),
  speaker: new URL("../../models/wespeaker-resnet34-lm/worker.js", import.meta.url),
});

function createDisposedError(message) {
  const err = new Error(message);
  err.isDisposed = true;
  err.code = "DISPOSED";
  return err;
}

export function isDisposedError(err) {
  return Boolean(err && (err.isDisposed === true || err.code === "DISPOSED"));
}

// ── 1. Hardened FIFO Multi-Worker Clients (<= 1 In-Flight Op Per Worker) ────

export class FifoWorkerClient {
  constructor({ stageId, workerUrl, label = stageId, workerFactory = null }) {
    this.stageId = stageId;
    this.workerUrl = workerUrl;
    this.label = label;
    this._workerFactory = workerFactory;

    this.worker = null;
    this.ready = false;
    this.device = "wasm";
    this.dtype = "";
    this.fallbackReason = null;
    this.meta = null;
    this.onProgress = null;
    this.disposeSeq = 0;

    this._loading = false;
    this._loadWaiters = [];
    this._pending = new Map();
    this._queue = [];
    this._inFlight = null;
    this._id = 0;
  }

  _ensureWorker() {
    if (this.worker) return this.worker;
    const worker = this._workerFactory
      ? this._workerFactory(this.workerUrl)
      : new Worker(this.workerUrl, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._terminateWorker(worker);
      this._rejectAll(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data, worker);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || `${this.label} worker crashed or failed to start`));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error(`${this.label} worker sent an unreadable message`));
    });

    this.worker = worker;
    return worker;
  }

  _terminateWorker(worker, { sendDispose = false } = {}) {
    if (this.worker === worker) {
      this.worker = null;
    }
    this.ready = false;
    this._loading = false;
    if (!worker) return;
    if (sendDispose) {
      try {
        worker.postMessage({ type: "dispose" });
      } catch { /* ignore */ }
    }
    try {
      worker.terminate();
    } catch { /* ignore */ }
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
    while (this._inFlight == null && this._queue.length > 0) {
      const job = this._queue.shift();
      if (this.worker !== job.worker || !this.ready) {
        job.reject(createDisposedError(`${this.label} was released before this request started.`));
        continue;
      }
      this._inFlight = job.id;
      this._pending.set(job.id, job);
      try {
        if (job.transfer && job.transfer.length > 0) {
          job.worker.postMessage(job.payload, job.transfer);
        } else {
          job.worker.postMessage(job.payload);
        }
      } catch (err) {
        this._pending.delete(job.id);
        this._inFlight = null;
        job.reject(err instanceof Error ? err : new Error(String(err)));
      }
    }
  }

  _onMessage(msg, worker) {
    if (!msg || typeof msg !== "object") return;
    if (msg.type === "progress") {
      if (this._loading) {
        this.onProgress?.(msg.p);
      }
    } else if (msg.type === "ready") {
      this.ready = true;
      this._loading = false;
      this.device = msg.device || "wasm";
      if (msg.dtype) this.dtype = msg.dtype;
      this.fallbackReason = msg.fallbackReason || null;
      this.meta = msg.meta || null;
      const info = {
        stageId: this.stageId,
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
      if (msg.id == null) return;
      const job = this._pending.get(msg.id);
      if (!job) return;
      this._pending.delete(msg.id);
      if (this._inFlight === msg.id) this._inFlight = null;
      job.resolve(msg);
      this._pumpQueue();
    } else if (msg.type === "error") {
      const err = new Error(msg.message || `${this.label} inference failed`);
      if (msg.id != null && this._pending.has(msg.id)) {
        const job = this._pending.get(msg.id);
        this._pending.delete(msg.id);
        if (this._inFlight === msg.id) this._inFlight = null;
        job.reject(err);
        this._pumpQueue();
      } else {
        // Load-phase or unattributed worker error: tear down worker so Retry spawns cleanly.
        this._terminateWorker(worker);
        this._rejectAll(err);
      }
    }
  }

  load(onProgress, extraPayload = {}) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) {
      return Promise.resolve({
        stageId: this.stageId,
        device: this.device,
        dtype: this.dtype,
        fallbackReason: this.fallbackReason,
        meta: this.meta,
      });
    }
    const worker = this._ensureWorker();
    const shouldPost = !this._loading;
    this._loading = true;
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (shouldPost) {
        try {
          worker.postMessage({ type: "load", ...extraPayload });
        } catch (err) {
          this._terminateWorker(worker);
          this._rejectAll(err instanceof Error ? err : new Error(String(err)));
        }
      }
    });
  }

  _enqueue(buildPayload) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error(`${this.label} is not initialised yet.`));
    }
    const worker = this.worker;
    const id = ++this._id;
    let built;
    try {
      built = buildPayload(id);
    } catch (err) {
      return Promise.reject(err instanceof Error ? err : new Error(String(err)));
    }
    return new Promise((resolve, reject) => {
      this._queue.push({
        id,
        worker,
        payload: built.payload,
        transfer: built.transfer || [],
        resolve,
        reject,
      });
      this._pumpQueue();
    });
  }

  async dispose(reason = `${this.label} released from memory`) {
    this.disposeSeq += 1;
    const w = this.worker;
    this._terminateWorker(w, { sendDispose: true });
    this._rejectAll(createDisposedError(reason));
  }
}

export class SnacStageClient extends FifoWorkerClient {
  constructor({ workerFactory = null } = {}) {
    super({
      stageId: "snac",
      workerUrl: STAGE_WORKER_URLS.snac,
      label: "SNAC 24kHz",
      workerFactory,
    });
    this.dtype = "fp32";
  }

  encode(pcm24k) {
    return this._enqueue((id) => {
      const copy = pcm24k instanceof Float32Array
        ? pcm24k.slice()
        : Float32Array.from(pcm24k || []);
      return { payload: { type: "encode", id, audio: copy }, transfer: [copy.buffer] };
    });
  }

  decode(codes, { targetSamples = null } = {}) {
    return this._enqueue((id) => {
      const norm = normalizeCodeTiers(codes);
      return {
        payload: { type: "decode", id, codes: norm, targetSamples },
        transfer: [norm[0].buffer, norm[1].buffer, norm[2].buffer],
      };
    });
  }

  roundtrip(pcm24k) {
    return this._enqueue((id) => {
      const copy = pcm24k instanceof Float32Array
        ? pcm24k.slice()
        : Float32Array.from(pcm24k || []);
      return { payload: { type: "roundtrip", id, audio: copy }, transfer: [copy.buffer] };
    });
  }
}

export class SmartTurnStageClient extends FifoWorkerClient {
  constructor({ workerFactory = null } = {}) {
    super({
      stageId: "turn",
      workerUrl: STAGE_WORKER_URLS.turn,
      label: "Smart-Turn v3",
      workerFactory,
    });
    this.dtype = "q8";
  }

  predict(pcm16k, { threshold = DEFAULT_TURN_THRESHOLD, paddingMode = "left" } = {}) {
    return this._enqueue((id) => {
      const copy = pcm16k instanceof Float32Array
        ? pcm16k.slice()
        : Float32Array.from(pcm16k || []);
      return {
        payload: {
          type: "predict",
          id,
          pcm: copy,
          opts: { sr: SPEECH_SAMPLE_RATE, threshold, paddingMode, includeMelPreview: false },
        },
        transfer: [copy.buffer],
      };
    });
  }
}

export class WeSpeakerStageClient extends FifoWorkerClient {
  constructor({ workerFactory = null } = {}) {
    super({
      stageId: "speaker",
      workerUrl: STAGE_WORKER_URLS.speaker,
      label: "WeSpeaker ResNet34-LM",
      workerFactory,
    });
    this.dtype = "q8";
  }

  embedClips(clips) {
    return this._enqueue((id) => {
      const list = (Array.isArray(clips) ? clips : [clips]).map((c, idx) => ({
        key: c?.key ?? `clip-${idx + 1}`,
        audio: c?.audio instanceof Float32Array
          ? new Float32Array(c.audio)
          : Float32Array.from(c?.audio || []),
      }));
      return { payload: { type: "embed", id, clips: list }, transfer: [] };
    });
  }
}

// ── 2. Guarded Push-to-Talk Microphone Recorder (Zero Hot-Mic Leaks) ────────

function stopStreamTracks(stream) {
  if (!stream || typeof stream.getTracks !== "function") return;
  for (const track of stream.getTracks()) {
    try {
      track.stop();
    } catch { /* ignore */ }
  }
}

/**
 * User-initiated microphone recorder with monotonic `_startGen` abort guard,
 * try/catch around `MediaRecorder` + `rec.start(100)`, explicit `"error"` listener,
 * optional live AnalyserNode VU/waveform meter, max-duration cap, and full `abort()` cleanup.
 */
export class RadioMicRecorder {
  constructor({
    maxSeconds = 8,
    getUserMedia = null,
    MediaRecorderCtor = null,
    AudioContextCtor = null,
    decodeBlob = null,
  } = {}) {
    this.maxSeconds = clamp(maxSeconds, 1, 12, 8);
    this._getUserMedia = getUserMedia;
    this._MediaRecorderCtor = MediaRecorderCtor;
    this._AudioContextCtor = AudioContextCtor;
    this._decodeBlob = decodeBlob;

    this.stream = null;
    this.rec = null;
    this.audioCtx = null;
    this.analyser = null;
    this.chunks = [];
    this.active = false;
    this.starting = false;
    this._startGen = 0;
    this._startedAt = 0;
    this._tickTimer = null;
    this._maxTimer = null;
    this._stopPromise = null;
  }

  static supported() {
    return typeof navigator !== "undefined" &&
      typeof navigator.mediaDevices?.getUserMedia === "function" &&
      typeof MediaRecorder !== "undefined";
  }

  static classifyError(err) {
    if (err?.code === "UNSUPPORTED") {
      return "Microphone capture is unavailable in this browser context (requires HTTPS/localhost). Upload an audio file or pick a preset clip instead.";
    }
    switch (err?.name) {
      case "NotAllowedError":
      case "PermissionDeniedError":
      case "SecurityError":
        return "Microphone permission was denied. Allow mic access in your browser bar or use a preset clip / file upload.";
      case "NotFoundError":
      case "DevicesNotFoundError":
        return "No microphone input device was found. Upload an audio file or choose a curated preset clip.";
      case "NotReadableError":
      case "TrackStartError":
        return "Microphone is busy in another app or tab. Close the other stream and try again.";
      default:
        return String(err?.message || "Could not start microphone recording.");
    }
  }

  _resolveGetUserMedia() {
    if (typeof this._getUserMedia === "function") return this._getUserMedia;
    const md = typeof navigator !== "undefined" ? navigator.mediaDevices : null;
    if (md && typeof md.getUserMedia === "function") {
      return (constraints) => md.getUserMedia(constraints);
    }
    return null;
  }

  _cleanupHardware() {
    if (this._tickTimer) {
      clearInterval(this._tickTimer);
      this._tickTimer = null;
    }
    if (this._maxTimer) {
      clearTimeout(this._maxTimer);
      this._maxTimer = null;
    }
    if (this.stream) {
      stopStreamTracks(this.stream);
      this.stream = null;
    }
    this.analyser = null;
    if (this.audioCtx) {
      const ctx = this.audioCtx;
      this.audioCtx = null;
      try {
        ctx.close?.();
      } catch { /* ignore */ }
    }
    this.active = false;
  }

  sampleLiveWaveform(outLen = 96) {
    if (!this.analyser || !this.active) return null;
    const buf = new Float32Array(this.analyser.fftSize);
    this.analyser.getFloatTimeDomainData(buf);
    const out = new Float32Array(outLen);
    const step = buf.length / outLen;
    let sumSq = 0;
    for (let i = 0; i < outLen; i++) {
      const v = buf[Math.min(buf.length - 1, Math.floor(i * step))];
      out[i] = v;
      sumSq += v * v;
    }
    return { samples: out, rms: Math.sqrt(sumSq / outLen) };
  }

  async start({ onTick = null, onFinish = null, onError = null } = {}) {
    if (this.active || this.starting) return false;
    const gum = this._resolveGetUserMedia();
    if (!gum) {
      const err = new Error("Microphone capture is unavailable in this browser.");
      err.code = "UNSUPPORTED";
      throw err;
    }
    const RecCtor = this._MediaRecorderCtor ||
      (typeof MediaRecorder !== "undefined" ? MediaRecorder : null);
    if (typeof RecCtor !== "function") {
      const err = new Error("MediaRecorder is unavailable in this browser.");
      err.code = "UNSUPPORTED";
      throw err;
    }

    this.starting = true;
    const myGen = ++this._startGen;
    let acquired = null;

    try {
      acquired = await gum({
        audio: {
          channelCount: 1,
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
      });
    } catch (err) {
      if (myGen === this._startGen) this.starting = false;
      throw err;
    }

    // Abort guard: if abort() / stop() / pagehide ran while getUserMedia was pending, stop every track!
    if (myGen !== this._startGen) {
      stopStreamTracks(acquired);
      return false;
    }

    this.stream = acquired;
    this.chunks = [];

    // Optional AudioContext + AnalyserNode for live animated oscilloscope/VU meter
    const AudioCtx = this._AudioContextCtor ||
      (typeof globalThis !== "undefined"
        ? globalThis.AudioContext || globalThis.webkitAudioContext
        : null);
    if (typeof AudioCtx === "function") {
      try {
        const ctx = new AudioCtx();
        const src = ctx.createMediaStreamSource(acquired);
        const analyser = ctx.createAnalyser();
        analyser.fftSize = 512;
        src.connect(analyser);
        this.audioCtx = ctx;
        this.analyser = analyser;
      } catch {
        this.audioCtx = null;
        this.analyser = null;
      }
    }

    try {
      const rec = new RecCtor(acquired);
      this.rec = rec;

      let settled = false;
      let resolveStop = null;
      this._stopPromise = new Promise((resolve) => {
        resolveStop = (val) => {
          if (settled) return;
          settled = true;
          resolve(val);
        };
      });

      rec.addEventListener("dataavailable", (e) => {
        if (myGen !== this._startGen) return;
        if (e?.data && e.data.size > 0) this.chunks.push(e.data);
      });

      rec.addEventListener("error", (e) => {
        this.chunks = [];
        if (this.rec === rec) this.rec = null;
        this._cleanupHardware();
        const err = e?.error || new Error("Microphone recorder encountered an unexpected error.");
        if (myGen === this._startGen) onError?.(err);
        resolveStop(null);
      });

      rec.addEventListener("stop", async () => {
        const captured = this.chunks;
        this.chunks = [];
        if (this.rec === rec) this.rec = null;
        this._cleanupHardware();
        if (myGen !== this._startGen) {
          resolveStop(null);
          return;
        }
        if (!captured.length) {
          onFinish?.(null);
          resolveStop(null);
          return;
        }
        try {
          const mime = rec.mimeType || captured[0]?.type || "audio/webm";
          const blob = new Blob(captured, { type: mime });
          const decoder = this._decodeBlob ||
            ((b) => decodeAudioBlobTo24k(b, { maxSeconds: this.maxSeconds }));
          const decoded = await decoder(blob);
          if (myGen !== this._startGen) {
            resolveStop(null);
            return;
          }
          onFinish?.(decoded);
          resolveStop(decoded);
        } catch (err) {
          if (myGen === this._startGen) onError?.(err);
          resolveStop(null);
        }
      });

      rec.start(100);
      this.active = true;
      this.starting = false;
      this._startedAt = performance.now();
    } catch (err) {
      this.chunks = [];
      this.rec = null;
      this._stopPromise = null;
      if (myGen === this._startGen) this.starting = false;
      this._cleanupHardware();
      throw err;
    }

    this._tickTimer = setInterval(() => {
      if (myGen !== this._startGen || !this.active) return;
      const elapsed = (performance.now() - this._startedAt) / 1000;
      onTick?.(Math.min(this.maxSeconds, elapsed), this.maxSeconds);
    }, 80);

    this._maxTimer = setTimeout(() => {
      if (myGen === this._startGen && this.active) {
        void this.stop();
      }
    }, this.maxSeconds * 1000);

    return true;
  }

  async stop() {
    if (this.starting && !this.active) {
      this._startGen += 1;
      this.starting = false;
      this._cleanupHardware();
      return null;
    }
    const rec = this.rec;
    if (rec && rec.state !== "inactive") {
      try {
        rec.stop();
      } catch {
        this._cleanupHardware();
      }
    } else {
      this._cleanupHardware();
    }
    const p = this._stopPromise;
    this._stopPromise = null;
    return p ? await p : null;
  }

  abort() {
    this._startGen += 1;
    this.starting = false;
    this.chunks = [];
    const rec = this.rec;
    this.rec = null;
    if (rec && rec.state !== "inactive") {
      try {
        rec.stop();
      } catch { /* ignore */ }
    }
    this._cleanupHardware();
    this._stopPromise = null;
  }
}

// ── 3. Hardened Unified MutationObserver Loader Driver ──────────────────────

/**
 * Drive a mounted lib/model-loader.js `.model-loader` root element cleanly to settlement
 * across all lifecycle states (`checking`, `download-required`, `partial`, `check-timeout`,
 * `released`, `error` -> single Retry, `downloading`/`initialising` -> `ready`/`unsupported`).
 * Guarantees bounded settlement with zero hangs on mid-wait Release or error retries.
 */
export function driveLoaderElement(root, { ObserverImpl = globalThis.MutationObserver } = {}) {
  if (!root) return Promise.resolve("missing");
  const initialState = root.dataset?.state || "";
  if (initialState === "ready" || initialState === "unsupported") {
    return Promise.resolve(initialState);
  }

  return new Promise((resolve) => {
    let settled = false;
    let obs = null;
    let retriedError = false;
    let retriedTimeout = false;
    let triggeredPrimary = false;
    let sawActiveLoad = initialState === "downloading" || initialState === "initialising";

    const finish = (outcome) => {
      if (settled) return;
      settled = true;
      try {
        obs?.disconnect?.();
      } catch { /* ignore */ }
      resolve(outcome);
    };

    const clickPrimary = () => {
      const btn = root.querySelector(".loader-actions button:not(.secondary)") ||
        root.querySelector(".loader-actions button");
      if (!btn) return false;
      btn.click();
      return true;
    };

    const handleState = (isInitial = false) => {
      if (settled) return;
      const cur = root.dataset?.state || "";

      if (cur === "ready" || cur === "unsupported") {
        finish(cur);
        return;
      }

      if (cur === "downloading" || cur === "initialising") {
        sawActiveLoad = true;
        return;
      }

      if (cur === "checking") {
        return;
      }

      if (cur === "error") {
        if (!retriedError && !sawActiveLoad) {
          retriedError = true;
          const btn = root.querySelector(".loader-actions button");
          if (!btn) {
            finish("error");
            return;
          }
          btn.click();
          const afterClick = root.dataset?.state || "";
          if (afterClick !== "error") {
            handleState(false);
          }
          return;
        }
        finish("error");
        return;
      }

      if (cur === "released") {
        if (sawActiveLoad || (triggeredPrimary && !isInitial)) {
          finish("released");
          return;
        }
        triggeredPrimary = true;
        if (!clickPrimary()) {
          finish("released");
          return;
        }
        if ((root.dataset?.state || "") !== "released") {
          handleState(false);
        }
        return;
      }

      if (cur === "check-timeout") {
        if (sawActiveLoad || retriedTimeout) {
          finish(cur);
          return;
        }
        retriedTimeout = true;
        if (!clickPrimary()) {
          finish(cur);
          return;
        }
        if ((root.dataset?.state || "") !== cur) {
          handleState(false);
        }
        return;
      }

      if (cur === "download-required" || cur === "partial") {
        if (sawActiveLoad || triggeredPrimary) {
          finish(cur);
          return;
        }
        triggeredPrimary = true;
        if (!clickPrimary()) {
          finish(cur);
          return;
        }
        if ((root.dataset?.state || "") !== cur) {
          handleState(false);
        }
        return;
      }

      finish(cur || "unknown");
    };

    if (typeof ObserverImpl === "function") {
      obs = new ObserverImpl(() => handleState(false));
      obs.observe(root, { attributes: true, attributeFilter: ["data-state"] });
    }
    handleState(true);
  });
}

// ── 4. Client-Side Audio Decoding, Preset Fetching & Tracked Blob Cleanup ───

const rawSourceCache = new Map();

export async function decodeAudioBlobTo24k(blobOrBuf, { maxSeconds = 10 } = {}) {
  const arrBuf = blobOrBuf instanceof ArrayBuffer ? blobOrBuf : await blobOrBuf.arrayBuffer();
  const maxSec = clamp(maxSeconds, 0.5, 12, 10);

  // Fast pure-JS WAV path first (zero AudioContext latency, reliable across all browsers)
  const wav = parseWavToFloat32(arrBuf, SNAC_SAMPLE_RATE);
  if (wav && wav.pcm.length > 0) {
    const maxSamples = Math.round(maxSec * SNAC_SAMPLE_RATE);
    const trimmed = wav.pcm.length > maxSamples;
    const pcm = trimmed ? wav.pcm.slice(0, maxSamples) : wav.pcm;
    return {
      pcm,
      sampleRate: SNAC_SAMPLE_RATE,
      durationSec: pcm.length / SNAC_SAMPLE_RATE,
      sourceSampleRate: wav.sourceSampleRate,
      trimmed,
      originalDurationSec: wav.durationSec,
    };
  }

  // Fallback to Web Audio API for MP3 / OGG / WebM / M4A / FLAC
  const OfflineCtx = globalThis.OfflineAudioContext || globalThis.webkitOfflineAudioContext;
  if (typeof OfflineCtx === "function") {
    const probeCtx = new OfflineCtx(1, 1, SNAC_SAMPLE_RATE);
    const decoded = await probeCtx.decodeAudioData(arrBuf.slice(0));
    const fullDur = decoded.duration;
    const targetDur = Math.min(fullDur, maxSec);
    const trimmed = fullDur > maxSec + 0.05;
    const targetFrames = Math.max(1, Math.round(targetDur * SNAC_SAMPLE_RATE));
    const renderCtx = new OfflineCtx(1, targetFrames, SNAC_SAMPLE_RATE);
    const src = renderCtx.createBufferSource();
    src.buffer = decoded;
    src.connect(renderCtx.destination);
    src.start(0);
    const rendered = await renderCtx.startRendering();
    const pcm = new Float32Array(rendered.getChannelData(0));
    return {
      pcm,
      sampleRate: SNAC_SAMPLE_RATE,
      durationSec: pcm.length / SNAC_SAMPLE_RATE,
      sourceSampleRate: decoded.sampleRate,
      trimmed,
      originalDurationSec: fullDur,
    };
  }

  throw new Error("Could not decode audio file (try a 16-bit WAV, WebM, MP3, or OGG file).");
}

async function fetchCuratedPreset24k(preset) {
  let fullPcm = rawSourceCache.get(preset.sourcePath);
  if (!fullPcm) {
    const url = new URL(preset.relPath, import.meta.url).href;
    const res = await fetch(url);
    if (!res.ok) {
      throw new Error(`HTTP ${res.status} loading sample clip (${preset.title})`);
    }
    const parsed = parseWavToFloat32(await res.arrayBuffer(), SNAC_SAMPLE_RATE);
    if (!parsed || !parsed.pcm.length) {
      throw new Error(`Sample clip (${preset.title}) could not be decoded.`);
    }
    fullPcm = parsed.pcm;
    rawSourceCache.set(preset.sourcePath, fullPcm);
  }
  const pcm = sliceAudioWindow(fullPcm, preset.startSec, preset.endSec, SNAC_SAMPLE_RATE);
  return {
    pcm,
    sampleRate: SNAC_SAMPLE_RATE,
    durationSec: pcm.length / SNAC_SAMPLE_RATE,
  };
}

const activeDownloadUrls = new Map();

function deliverBlobDownload(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.append(a);
  a.click();
  a.remove();
  const timerId = setTimeout(() => {
    activeDownloadUrls.delete(url);
    try {
      URL.revokeObjectURL(url);
    } catch { /* ignore */ }
  }, 4000);
  activeDownloadUrls.set(url, timerId);
}

function revokeAllDownloadUrls() {
  for (const [url, timerId] of activeDownloadUrls) {
    clearTimeout(timerId);
    try {
      URL.revokeObjectURL(url);
    } catch { /* ignore */ }
  }
  activeDownloadUrls.clear();
}

// ── 5. Theme-Aware Canvas 2D Visualizers (Design System Tokens ONLY) ────────

function readThemePalette() {
  const cs = getComputedStyle(document.documentElement);
  const pick = (name, fallback) => cs.getPropertyValue(name).trim() || fallback;
  return {
    color: pick("--color", "rgb(25 24 22)"),
    bg: pick("--background", "rgb(249 248 244)"),
    bgSecondary: pick("--bg-secondary", "rgb(242 239 232)"),
    bgRaised: pick("--bg-raised", "rgb(255 255 255)"),
    border: pick("--border", "rgb(226 221 211)"),
    borderStrong: pick("--border-strong", "rgb(133 126 116)"),
    muted: pick("--muted", "rgb(87 83 78)"),
    accent: pick("--accent", "rgb(63 53 232)"),
    accentInk: pick("--accent-ink", "rgb(255 255 255)"),
    good: pick("--good", "rgb(21 108 50)"),
    warn: pick("--warn", "rgb(138 90 0)"),
    bad: pick("--bad", "rgb(180 35 24)"),
    fontMono: pick("--font-mono", "ui-monospace, monospace"),
  };
}

function sizeCanvasHiDpi(canvas, fallbackW, fallbackH) {
  const dpr = Math.min(2, globalThis.devicePixelRatio || 1);
  const w = Math.max(200, Math.round(canvas.clientWidth || canvas.width || fallbackW));
  const h = Math.max(80, Math.round(canvas.clientHeight || canvas.height || fallbackH));
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}

/**
 * Draw the unified Codec Radio Transceiver canvas:
 *   Band 1: Original vs 1 kbps Reconstructed waveform (or live recording oscilloscope)
 *   Band 2: 3-Tier Hierarchical SNAC Codebook Token Barcode (L0 12Hz / L1 24Hz / L2 48Hz)
 *   Band 3: 128-bit (16-byte) WeSpeaker Voiceprint Seal polarity strip
 *   Overlay: Interactive playhead needle synced to audio playback / scrub position
 */
function drawRadioStageCanvas(canvas, {
  origPcm,
  reconPcm,
  codes,
  activeTiers,
  voiceprintDigest,
  playheadFrac,
  liveMicWave,
  durationSec,
}) {
  if (!canvas) return;
  const pal = readThemePalette();
  const { ctx, w, h } = sizeCanvasHiDpi(canvas, 760, 316);

  ctx.fillStyle = pal.bgRaised;
  ctx.fillRect(0, 0, w, h);

  const labelW = w < 460 ? 78 : 108;
  const padX = 10;
  const padY = 10;
  const plotX = labelW;
  const plotW = Math.max(80, w - plotX - padX);

  // Band vertical layout
  const waveH = 74;
  const gap1 = 10;
  const tierGap = 6;
  const sealH = 26;
  const gap2 = 10;
  const tiersTotalH = h - padY * 2 - waveH - gap1 - sealH - gap2;
  const tierH = Math.max(32, (tiersTotalH - tierGap * 2) / 3);

  // ── Band 1: Waveform / Live Mic Oscilloscope ──
  const waveY = padY;
  ctx.fillStyle = pal.bgSecondary;
  ctx.fillRect(plotX, waveY, plotW, waveH);
  ctx.strokeStyle = pal.border;
  ctx.lineWidth = 1;
  ctx.strokeRect(plotX + 0.5, waveY + 0.5, plotW - 1, waveH - 1);

  ctx.fillStyle = pal.color;
  ctx.font = `600 ${w < 460 ? 10 : 11}px ${pal.fontMono}`;
  ctx.textBaseline = "middle";
  ctx.fillText(liveMicWave ? "MIC LIVE" : "WAVEFORM", 8, waveY + waveH * 0.34);
  ctx.fillStyle = liveMicWave ? pal.bad : pal.muted;
  ctx.font = `500 ${w < 460 ? 9 : 10}px ${pal.fontMono}`;
  ctx.fillText(
    liveMicWave
      ? `VU ${Math.round(clamp(liveMicWave.rms * 350, 0, 100))}%`
      : reconPcm
      ? "Orig / 1k"
      : "24 kHz PCM",
    8,
    waveY + waveH * 0.68,
  );

  // Center baseline
  const midY = waveY + waveH / 2;
  ctx.strokeStyle = pal.border;
  ctx.beginPath();
  ctx.moveTo(plotX, midY);
  ctx.lineTo(plotX + plotW, midY);
  ctx.stroke();

  if (liveMicWave && liveMicWave.samples?.length) {
    ctx.strokeStyle = pal.bad;
    ctx.lineWidth = 2;
    ctx.beginPath();
    const s = liveMicWave.samples;
    for (let i = 0; i < s.length; i++) {
      const x = plotX + (i / Math.max(1, s.length - 1)) * plotW;
      const y = midY - clamp(s[i] * 1.4, -1, 1) * (waveH * 0.44);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
  } else {
    const numBins = Math.min(240, Math.max(48, Math.floor(plotW / 2.6)));
    const drawBars = (pcm, color, alpha, scaleFactor) => {
      if (!pcm || !pcm.length) return;
      const bins = computeWaveformBins(pcm, numBins);
      let maxP = 0;
      for (const b of bins) if (b.peak > maxP) maxP = b.peak;
      const inv = maxP > 1e-4 ? 1 / maxP : 1;
      const barW = plotW / numBins;
      ctx.save();
      ctx.globalAlpha = alpha;
      ctx.fillStyle = color;
      for (let i = 0; i < numBins; i++) {
        const amp = bins[i].peak * inv;
        const bh = Math.max(2, amp * (waveH - 12) * scaleFactor);
        ctx.fillRect(plotX + i * barW + 0.4, midY - bh / 2, Math.max(1.2, barW - 0.8), bh);
      }
      ctx.restore();
    };
    if (origPcm) drawBars(origPcm, pal.muted, reconPcm ? 0.34 : 0.78, 1);
    if (reconPcm) drawBars(reconPcm, pal.accent, 0.9, 0.92);
    if (!origPcm && !reconPcm) {
      ctx.fillStyle = pal.muted;
      ctx.font = `500 11px ${pal.fontMono}`;
      ctx.fillText(
        "Postcard tokens ready — load SNAC 24kHz to reconstruct audio",
        plotX + 12,
        midY,
      );
    }
  }

  // ── Band 2: 3-Tier Hierarchical SNAC Codebook Token Barcode ──
  const tierColors = [pal.accent, pal.good, pal.warn];
  const tiersStartY = waveY + waveH + gap1;

  for (let t = 0; t < 3; t++) {
    const y0 = tiersStartY + t * (tierH + tierGap);
    const isOn = activeTiers[t] !== false;
    const tierInfo = CODEBOOK_TIERS[t];
    const arr = codes?.[t];

    ctx.fillStyle = pal.bgSecondary;
    ctx.fillRect(plotX, y0, plotW, tierH);
    ctx.strokeStyle = pal.border;
    ctx.lineWidth = 1;
    ctx.strokeRect(plotX + 0.5, y0 + 0.5, plotW - 1, tierH - 1);

    // Left track label
    ctx.fillStyle = isOn ? pal.color : pal.muted;
    ctx.font = `600 ${w < 460 ? 10 : 11}px ${pal.fontMono}`;
    ctx.fillText(
      w < 460
        ? `${tierInfo.key} ${tierInfo.hzLabel}`
        : `${tierInfo.key} ${tierInfo.hzLabel.padStart(5)}`,
      8,
      y0 + tierH * 0.36,
    );
    ctx.fillStyle = isOn ? tierColors[t] : pal.muted;
    ctx.font = `500 ${w < 460 ? 9 : 10}px ${pal.fontMono}`;
    ctx.fillText(isOn ? `${arr?.length || 0} tok` : "MUTED", 8, y0 + tierH * 0.72);

    if (!arr || !arr.length) {
      ctx.fillStyle = pal.muted;
      ctx.font = `400 10px ${pal.fontMono}`;
      ctx.fillText("Awaiting SNAC 12-bit codebooks…", plotX + 10, y0 + tierH / 2, plotW - 20);
      continue;
    }

    if (!isOn) {
      ctx.save();
      ctx.strokeStyle = pal.borderStrong;
      ctx.globalAlpha = 0.32;
      ctx.lineWidth = 1;
      for (let x = plotX - tierH; x < plotX + plotW; x += 14) {
        ctx.beginPath();
        ctx.moveTo(Math.max(plotX, x), y0 + tierH);
        ctx.lineTo(Math.min(plotX + plotW, x + tierH), y0);
        ctx.stroke();
      }
      ctx.restore();
      ctx.fillStyle = pal.muted;
      ctx.font = `600 10px ${pal.fontMono}`;
      ctx.fillText("TIER ABLATED (0 bps)", plotX + 10, y0 + tierH / 2);
      continue;
    }

    const n = arr.length;
    const cellW = plotW / n;
    ctx.fillStyle = tierColors[t];
    for (let i = 0; i < n; i++) {
      const norm = arr[i] / (CODEBOOK_SIZE - 1);
      const barH = Math.max(4, (0.2 + 0.75 * norm) * (tierH - 6));
      const x = plotX + i * cellW;
      const drawW = Math.max(1.1, cellW - (n > 140 ? 0.35 : 0.9));
      ctx.save();
      ctx.globalAlpha = 0.28 + 0.72 * norm;
      ctx.fillRect(x + 0.3, y0 + tierH - 3 - barH, drawW, barH);
      ctx.restore();
    }
  }

  // ── Band 3: 128-Bit (16-Byte) WeSpeaker Voiceprint Seal Barcode ──
  const sealY = tiersStartY + 3 * tierH + 2 * tierGap + gap2;
  ctx.fillStyle = pal.bgSecondary;
  ctx.fillRect(plotX, sealY, plotW, sealH);
  ctx.strokeStyle = pal.border;
  ctx.strokeRect(plotX + 0.5, sealY + 0.5, plotW - 1, sealH - 1);

  ctx.fillStyle = pal.color;
  ctx.font = `600 ${w < 460 ? 9 : 10}px ${pal.fontMono}`;
  ctx.fillText(w < 460 ? "16B SEAL" : "VOICEPRINT", 8, sealY + sealH * 0.36);
  ctx.fillStyle = voiceprintDigest ? pal.good : pal.muted;
  ctx.font = `500 9px ${pal.fontMono}`;
  ctx.fillText(voiceprintDigest ? "128-bit" : "Standby", 8, sealY + sealH * 0.74);

  if (voiceprintDigest && voiceprintDigest.length === 16) {
    const bitW = plotW / VOICEPRINT_BITS;
    for (let bit = 0; bit < VOICEPRINT_BITS; bit++) {
      const on = ((voiceprintDigest[bit >> 3] >> (bit & 7)) & 1) === 1;
      ctx.fillStyle = on ? pal.good : pal.accent;
      ctx.save();
      ctx.globalAlpha = on ? 0.88 : 0.28;
      const x = plotX + bit * bitW;
      const bh = on ? sealH - 6 : (sealH - 6) * 0.45;
      ctx.fillRect(x, sealY + (sealH - bh) / 2, Math.max(1, bitW - 0.35), bh);
      ctx.restore();
    }
  } else {
    ctx.fillStyle = pal.muted;
    ctx.font = `400 10px ${pal.fontMono}`;
    ctx.fillText(
      "Load WeSpeaker ResNet34-LM to embed 16-byte voiceprint seal",
      plotX + 10,
      sealY + sealH / 2,
    );
  }

  // ── Playhead Scrubber Overlay ──
  const frac = clamp(playheadFrac, 0, 1, 0);
  if (durationSec > 0 && !liveMicWave) {
    const px = plotX + frac * plotW;
    ctx.save();
    ctx.strokeStyle = pal.bad;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(px, waveY);
    ctx.lineTo(px, tiersStartY + 3 * tierH + 2 * tierGap);
    ctx.stroke();
    // Playhead cap triangle
    ctx.fillStyle = pal.bad;
    ctx.beginPath();
    ctx.moveTo(px - 5, waveY);
    ctx.lineTo(px + 5, waveY);
    ctx.lineTo(px, waveY + 7);
    ctx.closePath();
    ctx.fill();
    ctx.restore();
  }
}

/**
 * Compute real log-magnitude STFT spectrogram columns from 24 kHz PCM via radix-2 FFT.
 * Returns { cols, bins, data: Float32Array(cols * bins) } normalized to [0, 1].
 */
function computeSpectrogramGrid(pcm, { cols = 72, fftSize = 256 } = {}) {
  if (!pcm || pcm.length < fftSize) return null;
  const bins = fftSize >> 1;
  const out = new Float32Array(cols * bins);
  const re = new Float32Array(fftSize);
  const im = new Float32Array(fftSize);
  const win = new Float32Array(fftSize);
  for (let i = 0; i < fftSize; i++) {
    win[i] = 0.5 * (1 - Math.cos((2 * Math.PI * i) / (fftSize - 1)));
  }

  const maxStart = Math.max(0, pcm.length - fftSize);
  let maxDb = -80;
  const minDb = -74;

  for (let c = 0; c < cols; c++) {
    const start = cols > 1 ? Math.floor((c / (cols - 1)) * maxStart) : 0;
    for (let i = 0; i < fftSize; i++) {
      re[i] = (pcm[start + i] || 0) * win[i];
      im[i] = 0;
    }

    // In-place bit-reversal permutation
    for (let i = 1, j = 0; i < fftSize; i++) {
      let bit = fftSize >> 1;
      for (; j & bit; bit >>= 1) j ^= bit;
      j ^= bit;
      if (i < j) {
        const tr = re[i];
        re[i] = re[j];
        re[j] = tr;
      }
    }

    // Cooley-Tukey radix-2 butterfly
    for (let len = 2; len <= fftSize; len <<= 1) {
      const ang = (-2 * Math.PI) / len;
      const wlenR = Math.cos(ang);
      const wlenI = Math.sin(ang);
      for (let i = 0; i < fftSize; i += len) {
        let wR = 1;
        let wI = 0;
        const half = len >> 1;
        for (let j = 0; j < half; j++) {
          const uR = re[i + j];
          const uI = im[i + j];
          const vR = re[i + j + half] * wR - im[i + j + half] * wI;
          const vI = re[i + j + half] * wI + im[i + j + half] * wR;
          re[i + j] = uR + vR;
          im[i + j] = uI + vI;
          re[i + j + half] = uR - vR;
          im[i + j + half] = uI - vI;
          const nextWR = wR * wlenR - wI * wlenI;
          wI = wR * wlenI + wI * wlenR;
          wR = nextWR;
        }
      }
    }

    for (let b = 0; b < bins; b++) {
      const mag = Math.hypot(re[b], im[b]) / (fftSize * 0.25);
      const db = 20 * Math.log10(Math.max(1e-5, mag));
      if (db > maxDb) maxDb = db;
      out[c * bins + b] = db;
    }
  }

  const span = Math.max(18, maxDb - minDb);
  for (let i = 0; i < out.length; i++) {
    out[i] = clamp((out[i] - minDb) / span, 0, 1, 0);
  }
  return { cols, bins, data: out };
}

/**
 * Draw the Dual Original vs Reconstructed Neural Spectrogram (0–12 kHz @ 24 kHz)
 * using strictly computed CSS design-system tokens (zero raw hex).
 */
function drawSpectrogramCanvas(
  canvas,
  { origSpec, reconSpec, playheadFrac, durationSec, activeTiers },
) {
  if (!canvas) return;
  const pal = readThemePalette();
  const { ctx, w, h } = sizeCanvasHiDpi(canvas, 760, 196);

  ctx.fillStyle = pal.bgRaised;
  ctx.fillRect(0, 0, w, h);

  const labelW = w < 460 ? 78 : 108;
  const padX = 10;
  const padY = 8;
  const gap = 8;
  const plotX = labelW;
  const plotW = Math.max(80, w - plotX - padX);
  const bandH = Math.max(54, Math.floor((h - padY * 2 - gap) / 2));

  const drawBand = (spec, y0, title, subtitle, tint, emptyMsg) => {
    ctx.fillStyle = pal.bgSecondary;
    ctx.fillRect(plotX, y0, plotW, bandH);
    ctx.strokeStyle = pal.border;
    ctx.lineWidth = 1;
    ctx.strokeRect(plotX + 0.5, y0 + 0.5, plotW - 1, bandH - 1);

    ctx.fillStyle = pal.color;
    ctx.font = `600 ${w < 460 ? 9 : 10}px ${pal.fontMono}`;
    ctx.textBaseline = "middle";
    ctx.fillText(title, 8, y0 + bandH * 0.32);
    ctx.fillStyle = tint;
    ctx.font = `500 ${w < 460 ? 8 : 9}px ${pal.fontMono}`;
    ctx.fillText(subtitle, 8, y0 + bandH * 0.68);

    // Subtle 4 kHz / 8 kHz frequency guide lines
    ctx.strokeStyle = pal.border;
    ctx.save();
    ctx.globalAlpha = 0.5;
    for (const frac of [1 / 3, 2 / 3]) {
      const gy = y0 + bandH * frac;
      ctx.beginPath();
      ctx.moveTo(plotX, gy);
      ctx.lineTo(plotX + plotW, gy);
      ctx.stroke();
    }
    ctx.restore();

    if (!spec) {
      ctx.fillStyle = pal.muted;
      ctx.font = `500 10px ${pal.fontMono}`;
      ctx.fillText(emptyMsg, plotX + 10, y0 + bandH / 2, plotW - 20);
      return;
    }

    const displayBins = Math.min(48, spec.bins);
    const cellW = plotW / spec.cols;
    const cellH = bandH / displayBins;
    for (let c = 0; c < spec.cols; c++) {
      const x = plotX + c * cellW;
      for (let b = 0; b < displayBins; b++) {
        // Log-ish frequency mapping so speech formants (0–6 kHz) get rich vertical resolution
        const srcBin = Math.min(
          spec.bins - 1,
          Math.floor(Math.pow(b / displayBins, 1.35) * spec.bins),
        );
        const energy = spec.data[c * spec.bins + srcBin];
        if (energy < 0.08) continue;
        const y = y0 + bandH - (b + 1) * cellH;
        ctx.save();
        ctx.fillStyle = energy > 0.72 ? pal.warn : tint;
        ctx.globalAlpha = clamp(energy * 0.92, 0.1, 0.95, 0.1);
        ctx.fillRect(x, y, Math.max(1.2, cellW + 0.35), Math.max(1.1, cellH + 0.25));
        ctx.restore();
      }
    }
  };

  const tierLabel = CODEBOOK_TIERS.filter((_, i) => activeTiers[i] !== false)
    .map((t) => t.key)
    .join("+") || "L0";

  drawBand(
    origSpec,
    padY,
    w < 460 ? "ORIG FFT" : "ORIGINAL",
    w < 460 ? "384k PCM" : "384 kbps · 12kHz",
    pal.accent,
    "Recipient mode — no uncompressed original WAV",
  );
  drawBand(
    reconSpec,
    padY + bandH + gap,
    w < 460 ? "SNAC FFT" : "NEURAL",
    w < 460 ? `${tierLabel} · ~1k` : `${tierLabel} · ~1 kbps`,
    pal.good,
    "Click Download & Encode to inspect reconstructed neural harmonics",
  );

  // Synchronized Playhead Needle
  const frac = clamp(playheadFrac, 0, 1, 0);
  if (durationSec > 0) {
    const px = plotX + frac * plotW;
    ctx.save();
    ctx.strokeStyle = pal.bad;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(px, padY);
    ctx.lineTo(px, padY + bandH * 2 + gap);
    ctx.stroke();
    ctx.restore();
  }
}

/**
 * Draw a compact physical 2D Binary Postcard Stamp Matrix (every bit of the actual CR01
 * postcard frame rendered as a crisp square barcode: header, 16-byte seal, SNAC tokens, CRC-16).
 */
function drawPacketStampCanvas(canvas, packet) {
  if (!canvas) return;
  const pal = readThemePalette();
  const { ctx, w, h } = sizeCanvasHiDpi(canvas, 320, 74);

  ctx.fillStyle = pal.bgSecondary;
  ctx.fillRect(0, 0, w, h);

  if (!packet || !packet.bytes || !packet.bytes.length) {
    ctx.fillStyle = pal.muted;
    ctx.font = `500 10px ${pal.fontMono}`;
    ctx.textBaseline = "middle";
    ctx.fillText("Binary CR01 postcard matrix appears after encoding…", 10, h / 2);
    return;
  }

  const bytes = packet.bytes;
  const totalBits = bytes.length * 8;
  const pad = 6;
  const innerW = w - pad * 2;
  const innerH = h - pad * 2;
  const rows = 12;
  const cols = Math.max(16, Math.ceil(totalBits / rows));
  const cellW = innerW / cols;
  const cellH = innerH / rows;

  const headerEndBit = packet.headerBytes * 8;
  const sealEndBit = headerEndBit + packet.voiceprintBytes * 8;
  const crcStartBit = totalBits - packet.crcBytes * 8;

  for (let bitIdx = 0; bitIdx < totalBits; bitIdx++) {
    const byteVal = bytes[bitIdx >> 3];
    const isSet = ((byteVal >> (7 - (bitIdx & 7))) & 1) === 1;
    if (!isSet) continue;

    if (bitIdx < headerEndBit) ctx.fillStyle = pal.accent;
    else if (bitIdx < sealEndBit) ctx.fillStyle = pal.good;
    else if (bitIdx >= crcStartBit) ctx.fillStyle = pal.warn;
    else ctx.fillStyle = pal.color;

    const col = Math.floor(bitIdx / rows);
    const row = bitIdx % rows;
    ctx.fillRect(
      pad + col * cellW,
      pad + row * cellH,
      Math.max(1, cellW - 0.25),
      Math.max(1, cellH - 0.5),
    );
  }
}

// ── 6. Standalone Host-Mode Adaptation & Main Application Controller ──────────

/**
 * Adapt studio chrome and Cache Storage copy when served on the standalone PWA subdomain
 * (`worker.mjs` injects `data-host-mode="standalone"` on `<html>` for `radio.webai.show`).
 * Returns `true` when running in standalone host mode.
 */
export function applyStandaloneHostMode(doc = globalThis.document) {
  const isStandalone = doc?.documentElement?.getAttribute?.("data-host-mode") === "standalone";

  const standaloneBtn = doc?.getElementById?.("standaloneBtn");
  const standalonePop = doc?.getElementById?.("standalone-popover");
  const standaloneHome = doc?.getElementById?.("standaloneHomeLink");

  if (standaloneBtn) {
    standaloneBtn.hidden = isStandalone;
    standaloneBtn.setAttribute?.("aria-hidden", isStandalone ? "true" : "false");
  }
  if (standalonePop) {
    if (isStandalone) {
      try {
        standalonePop.hidePopover?.();
      } catch { /* ignore if popover is not open */ }
      standalonePop.classList?.remove?.(":popover-open");
      standalonePop.setAttribute?.("hidden", "");
    }
    standalonePop.setAttribute?.("aria-hidden", isStandalone ? "true" : "false");
  }
  if (standaloneHome) {
    standaloneHome.hidden = !isStandalone;
  }

  for (const el of doc?.querySelectorAll?.(".canonical-only") || []) {
    if (el === standalonePop) continue;
    el.hidden = isStandalone;
  }
  for (const el of doc?.querySelectorAll?.(".standalone-only") || []) {
    el.hidden = !isStandalone;
  }
  return isStandalone;
}

export function initCodecRadio({ createModelLoader, setupInvokerFallback }) {
  const $ = (id) => document.getElementById(id);

  // Wire progressive fallback for declarative Standalone App [popover] Invoker Commands
  const cleanupInvokers = typeof setupInvokerFallback === "function"
    ? setupInvokerFallback(document)
    : () => {};

  // Adapt studio chrome & Cache Storage note when served on standalone radio.webai.show
  applyStandaloneHostMode(document);

  const clients = {
    snac: new SnacStageClient(),
    turn: new SmartTurnStageClient(),
    speaker: new WeSpeakerStageClient(),
  };

  const mic = new RadioMicRecorder({ maxSeconds: 8 });

  // DOM refs
  const stageFrame = $("stageFrame");
  const radioCanvas = $("radioCanvas");
  const spectrogramCanvas = $("spectrogramCanvas");
  const tokenHoverReadout = $("tokenHoverReadout");
  const packetStampCanvas = $("packetStampCanvas");
  const packetMetaText = $("packetMetaText");

  const abPlayBtn = $("abPlayBtn");
  const abSwitchA = $("abSwitchA");
  const abSwitchB = $("abSwitchB");
  const dialSvg = $("bitrateDialSvg");
  const dialRateReadout = $("dialRateReadout");
  const dialBandName = $("dialBandName");
  const bandButtons = [...document.querySelectorAll("[data-band-tiers]")];
  const radioProgress = $("radioProgress");

  const turnLed = $("turnLed");
  const turnLedText = $("turnLedText");
  const sealLed = $("sealLed");
  const sealLedText = $("sealLedText");

  const origAudio = $("origAudio");
  const reconAudio = $("reconAudio");
  const origMeta = $("origMeta");
  const reconMeta = $("reconMeta");

  const presetStrip = $("presetStrip");
  const micBtn = $("micBtn");
  const fileInput = $("fileInput");
  const fileLabel = $("fileLabel");
  const clipAttribution = $("clipAttribution");

  const fullPackBtn = $("fullPackBtn");
  const codecOnlyBtn = $("codecOnlyBtn");
  const encodeBtn = $("encodeBtn");
  const roundtripHashBtn = $("roundtripHashBtn");
  const radioStatus = $("radioStatus");

  const budgetBarFill = $("budgetBarFill");
  const budgetHeadline = $("budgetHeadline");
  const budgetBreakdown = $("budgetBreakdown");
  const postcardUrlInput = $("postcardUrlInput");
  const copyLinkBtn = $("copyLinkBtn");
  const linkStatus = $("linkStatus");

  const tierCheckL0 = $("tierL0");
  const tierCheckL1 = $("tierL1");
  const tierCheckL2 = $("tierL2");
  const ablationPreview = $("ablationPreview");
  const redecodeBtn = $("redecodeBtn");

  const enrollSenderBtn = $("enrollSenderBtn");
  const clearEnrollBtn = $("clearEnrollBtn");
  const enrollStatus = $("enrollStatus");

  const dlWavBtn = $("dlWavBtn");
  const dlSnacBtn = $("dlSnacBtn");
  const dlJsonBtn = $("dlJsonBtn");
  const dlCsvBtn = $("dlCsvBtn");

  // Metrics
  const mBitrate = $("mBitrate");
  const mCompression = $("mCompression");
  const mFidelity = $("mFidelity");
  const mTurnGate = $("mTurnGate");
  const mVoiceprint = $("mVoiceprint");
  const mLatency = $("mLatency");

  const state = {
    ready: { snac: false, turn: false, speaker: false },
    stageProgress: { snac: 0, turn: 0, speaker: 0 },
    packing: false,
    busy: false,
    abSource: "A", // "A" (original 384 kbps) | "B" (reconstructed neural)
    origSpec: null,
    reconSpec: null,
    runSeq: 0,
    sourceLoadSeq: 0,
    autoRanCacheInit: false,
    pendingAuxRefresh: false,

    mode: "preset", // "preset" | "upload" | "mic" | "postcard"
    presetId: CURATED_PRESETS[0].id,
    sourceLabel: CURATED_PRESETS[0].title,
    sourceAttribution: CURATED_PRESETS[0].attribution,
    origPcm24k: null,
    durationSec: 0,

    // Codec outputs
    rawCodes: null, // Unablated 3-tier codes [Int32Array, Int32Array, Int32Array]
    displayCodes: null, // Active/ablated codes currently decoded & packed
    availableTiers: [true, true, true],
    activeTiers: [true, true, true],
    targetSamples: 0,
    reconPcm24k: null,
    reconWavBuf: null,
    quality: null,
    budget: null,
    postcardPacket: null, // result of encodePostcardHash() / unpackPostcard()
    postcardHash: "",
    lastAppliedHash: "",

    // Turn gate outputs
    turnResult: null, // { prob, logit, complete, ms, source: "live" | "header" }

    // Voiceprint outputs
    origEmbedding: null,
    reconEmbedding: null,
    voiceprintDigest: null, // 16-byte Uint8Array
    voiceprintEval: null,
    enrolledSender: null, // { label, embedding, digest }

    // Timings & history
    timingsMs: { snacEnc: null, snacDec: null, turn: null, speaker: null },
    telemetryLog: [],

    // Playback & animation
    origUrl: null,
    reconUrl: null,
    playheadFrac: 0,
    liveMicWave: null,
    rafId: 0,
  };

  function setStatus(msg, tone = "") {
    radioStatus.textContent = msg;
    radioStatus.className = tone === "err"
      ? "status radio-status err"
      : tone === "ok"
      ? "status radio-status ok"
      : "status radio-status";
  }

  function setLinkStatus(msg, tone = "") {
    linkStatus.textContent = msg;
    linkStatus.className = tone === "err" ? "status err" : tone === "ok" ? "status ok" : "status";
  }

  function revokeAudio(kind) {
    if (kind === "orig" && state.origUrl) {
      URL.revokeObjectURL(state.origUrl);
      state.origUrl = null;
    } else if (kind === "recon" && state.reconUrl) {
      URL.revokeObjectURL(state.reconUrl);
      state.reconUrl = null;
    }
  }

  function getFullShareUrl(hashStr) {
    if (!hashStr) return "";
    const base = `${location.origin}${location.pathname}${location.search}`;
    return `${base}${hashStr}`;
  }

  function readTierCheckboxes() {
    return [
      Boolean(tierCheckL0.checked),
      Boolean(tierCheckL1.checked),
      Boolean(tierCheckL2.checked),
    ];
  }

  function writeTierCheckboxes(tiers) {
    tierCheckL0.checked = tiers[0] !== false;
    tierCheckL1.checked = tiers[1] !== false;
    tierCheckL2.checked = tiers[2] !== false;
  }

  function scheduleCanvasDraw() {
    drawSpectrogramCanvas(spectrogramCanvas, {
      origSpec: state.origSpec,
      reconSpec: state.reconSpec,
      playheadFrac: state.playheadFrac,
      durationSec: state.durationSec,
      activeTiers: state.activeTiers,
    });
    drawRadioStageCanvas(radioCanvas, {
      origPcm: state.origPcm24k,
      reconPcm: state.reconPcm24k,
      codes: state.displayCodes || state.rawCodes,
      activeTiers: state.activeTiers,
      voiceprintDigest: state.voiceprintDigest,
      playheadFrac: state.playheadFrac,
      liveMicWave: state.liveMicWave,
      durationSec: state.durationSec,
    });
    drawPacketStampCanvas(packetStampCanvas, state.postcardPacket);
  }

  function syncBitrateDial() {
    const selected = readTierCheckboxes();
    const approxKbps = (selected[0] ? 0.14 : 0) + (selected[1] ? 0.28 : 0) +
      (selected[2] ? 0.56 : 0);
    const displayKbps = state.budget &&
        selected[0] === state.activeTiers[0] &&
        selected[1] === state.activeTiers[1] &&
        selected[2] === state.activeTiers[2]
      ? state.budget.realizedKbps
      : approxKbps;
    const tierNames = CODEBOOK_TIERS.filter((_, i) => selected[i])
      .map((t) => t.key)
      .join("+");
    const angle = clamp(-120 + (approxKbps / 0.98) * 240, -120, 120, 120);
    if (dialSvg) dialSvg.style.setProperty("--dial-angle", `${angle.toFixed(1)}deg`);
    if (dialRateReadout) dialRateReadout.textContent = `${displayKbps.toFixed(2)} kbps`;
    if (dialBandName) {
      const bandLabel = approxKbps >= 0.9
        ? "Full Band"
        : approxKbps >= 0.65
        ? "Detail Band"
        : approxKbps >= 0.35
        ? "Voiceband"
        : approxKbps > 0
        ? "Ultra-Low"
        : "Muted";
      dialBandName.textContent = tierNames ? `${bandLabel} · ${tierNames}` : "Select a layer";
    }
    const selKey = selected.map((v) => (v ? "1" : "0")).join("");
    for (const btn of bandButtons) {
      const match = btn.dataset.bandTiers === selKey;
      btn.setAttribute("aria-pressed", match ? "true" : "false");
      btn.classList.toggle("is-active", match);
    }
  }

  function syncAbSwitch() {
    const hasOrig = Boolean(state.origUrl);
    const hasRecon = Boolean(state.reconUrl);
    if (state.abSource === "B" && !hasRecon && hasOrig) state.abSource = "A";
    if (state.abSource === "A" && !hasOrig && hasRecon) state.abSource = "B";
    if (abSwitchA) {
      abSwitchA.disabled = !hasOrig;
      abSwitchA.setAttribute("aria-pressed", state.abSource === "A" ? "true" : "false");
      abSwitchA.classList.toggle("is-active", state.abSource === "A");
    }
    if (abSwitchB) {
      abSwitchB.disabled = !hasRecon;
      abSwitchB.setAttribute("aria-pressed", state.abSource === "B" ? "true" : "false");
      abSwitchB.classList.toggle("is-active", state.abSource === "B");
    }
    if (abPlayBtn) {
      const activeAudio = state.abSource === "B" && hasRecon ? reconAudio : origAudio;
      const anyPlaying = Boolean(
        (hasOrig && !origAudio.paused) || (hasRecon && !reconAudio.paused),
      );
      abPlayBtn.disabled = !hasOrig && !hasRecon;
      abPlayBtn.textContent = anyPlaying
        ? `Pause (${state.abSource})`
        : `Listen (${state.abSource === "B" ? "B · Neural" : "A · Original"})`;
      void activeAudio;
    }
  }

  function switchAbMonitor(targetSource, { forcePlay = false } = {}) {
    const next = targetSource === "B" && state.reconUrl ? "B" : state.origUrl ? "A" : "B";
    const fromEl = state.abSource === "B" ? reconAudio : origAudio;
    const toEl = next === "B" ? reconAudio : origAudio;
    const wasPlaying = !fromEl.paused;
    const curTime = Number.isFinite(fromEl.currentTime) ? fromEl.currentTime : 0;

    if (fromEl !== toEl && !fromEl.paused) {
      fromEl.pause();
    }
    state.abSource = next;
    if (toEl && toEl.src) {
      if (Number.isFinite(toEl.duration) && toEl.duration > 0) {
        toEl.currentTime = clamp(curTime, 0, Math.max(0, toEl.duration - 0.02), 0);
      }
      if (wasPlaying || forcePlay) {
        void toEl.play().catch(() => {});
      }
    }
    syncAbSwitch();
  }

  function syncInlineProgress() {
    if (!radioProgress) return;
    if (state.packing) {
      const weights = { snac: CODEC_ONLY_MB, turn: 8.6, speaker: 6.69 };
      let totalW = 0;
      let doneW = 0;
      for (const id of STAGE_IDS) {
        const w = weights[id] || 1;
        totalW += w;
        doneW += state.ready[id] ? w : w * clamp(state.stageProgress[id], 0, 0.98, 0);
      }
      const pct = totalW > 0 ? Math.min(99, Math.round((doneW / totalW) * 100)) : 0;
      radioProgress.hidden = false;
      if (pct > 0) radioProgress.value = pct;
      else radioProgress.removeAttribute("value");
      return;
    }
    if (state.busy) {
      radioProgress.hidden = false;
      radioProgress.removeAttribute("value");
      return;
    }
    radioProgress.hidden = true;
    radioProgress.value = 0;
  }

  function updateAblationPreview() {
    syncBitrateDial();
    const selected = readTierCheckboxes();
    const anySelected = selected[0] || selected[1] || selected[2];
    const codes = state.rawCodes || state.displayCodes;
    if (!anySelected) {
      ablationPreview.textContent = "Select at least one codebook tier (L0, L1, or L2).";
      redecodeBtn.disabled = true;
      return;
    }
    if (!codes) {
      const approxKbps = (selected[0] ? 0.14 : 0) + (selected[1] ? 0.28 : 0) +
        (selected[2] ? 0.56 : 0);
      ablationPreview.textContent = `Projected tier rate: ~${
        approxKbps.toFixed(2)
      } kbps (encode or receive a postcard to ablate live).`;
      redecodeBtn.disabled = true;
      return;
    }
    const proj = computePostcardBudget({
      codes,
      activeTiers: selected,
      targetSamples: state.targetSamples || state.origPcm24k?.length || null,
      hasVoiceprint: Boolean(state.voiceprintDigest),
    });
    const tierNames = CODEBOOK_TIERS.filter((_, i) => selected[i]).map((t) => t.key).join("+");
    ablationPreview.textContent = `Selected ${tierNames}: ~${
      proj.realizedKbps.toFixed(2)
    } kbps · ${proj.frameBytes} B postcard (${proj.frameCompressionRatio.toFixed(0)}× vs WAV).`;
    redecodeBtn.disabled = !state.ready.snac || state.busy || state.packing || mic.active ||
      mic.starting || !anySelected;
  }

  function syncLedsAndTelemetry() {
    // 1. Semantic Turn Gate LED
    if (state.turnResult && Number.isFinite(state.turnResult.prob)) {
      const gate = evaluateTurnGate(state.turnResult.prob, DEFAULT_TURN_THRESHOLD);
      const pct = Math.round(gate.prob * 100);
      turnLed.dataset.state = gate.state;
      const srcNote = state.turnResult.source === "header" ? " (stamped)" : "";
      turnLedText.textContent = gate.complete
        ? `Ready to transmit · ${pct}%${srcNote}`
        : `Mid-sentence · hold (${pct}%)${srcNote}`;
      mTurnGate.textContent = `${gate.shortLabel} · ${pct}%`;
    } else {
      turnLed.dataset.state = "idle";
      turnLedText.textContent = state.ready.turn ? "Turn gate ready" : "Turn gate standby";
      mTurnGate.textContent = state.ready.turn ? "Ready" : "Standby";
    }

    // 2. Voiceprint Seal LED
    const vpEval = evaluateVoiceprintSeal({
      originalVec: state.origEmbedding,
      reconstructedVec: state.reconEmbedding,
      postcardDigest: state.voiceprintDigest,
      enrolledVec: state.enrolledSender?.embedding || null,
      enrolledDigest: state.enrolledSender?.digest || null,
      threshold: DEFAULT_VOICEPRINT_THRESHOLD,
    });
    state.voiceprintEval = vpEval;

    if (state.enrolledSender && vpEval.senderCosine != null) {
      sealLed.dataset.state = vpEval.senderMatch ? "good" : "bad";
      sealLedText.textContent = vpEval.senderMatch
        ? `Sender match (${state.enrolledSender.label}) · ${vpEval.senderCosine.toFixed(2)}`
        : `Speaker mismatch vs ${state.enrolledSender.label} · ${vpEval.senderCosine.toFixed(2)}`;
      mVoiceprint.textContent = `${
        vpEval.senderCosine.toFixed(3)
      } cos (vs ${state.enrolledSender.label})`;
    } else if (vpEval.fidelityCosine != null) {
      sealLed.dataset.state = vpEval.fidelityOk ? "good" : "warn";
      const tag = vpEval.fidelitySource === "exact-256d" ? "Orig↔1k" : "16B seal";
      sealLedText.textContent = vpEval.fidelityOk
        ? `Voiceprint match · ${vpEval.fidelityCosine.toFixed(2)} (${tag})`
        : `Voiceprint drift · ${vpEval.fidelityCosine.toFixed(2)} (${tag})`;
      mVoiceprint.textContent = `${vpEval.fidelityCosine.toFixed(3)} cos (${tag})`;
    } else if (state.voiceprintDigest) {
      sealLed.dataset.state = "idle";
      sealLedText.textContent = `Seal ${
        voiceprintDigestToHex(state.voiceprintDigest).slice(0, 9)
      }… (load WeSpeaker to verify)`;
      mVoiceprint.textContent = "16 B sealed";
    } else {
      sealLed.dataset.state = "idle";
      sealLedText.textContent = state.ready.speaker
        ? "Voiceprint ready"
        : "Voiceprint seal standby";
      mVoiceprint.textContent = state.ready.speaker ? "Ready" : "Standby";
    }

    // 3. Budget & Codec metrics
    if (state.budget) {
      const b = state.budget;
      mBitrate.textContent = `${b.realizedKbps.toFixed(2)} kbps`;
      mCompression.textContent = `${b.frameCompressionRatio.toFixed(0)}× · ${b.frameBytes} B`;
      const pct = Math.max(1.2, Math.min(100, (b.frameBytes / Math.max(1, b.wavBytes)) * 100));
      budgetBarFill.style.inlineSize = `${pct.toFixed(2)}%`;
      budgetHeadline.textContent = `${b.frameBytes} B postcard (${b.urlHashChars} URL chars) vs ${
        formatByteSize(b.wavBytes)
      } WAV = ${b.frameCompressionRatio.toFixed(0)}× smaller · ${b.realizedKbps.toFixed(2)} kbps`;
      budgetBreakdown.textContent =
        `Tokens: ${b.tokenBytes} B (${b.activeTokens} × 12-bit) + Header 12 B${
          state.voiceprintDigest ? " + Seal 16 B" : ""
        } + CRC-16 2 B`;
    } else {
      mBitrate.textContent = "—";
      mCompression.textContent = "—";
      budgetBarFill.style.inlineSize = "0%";
      budgetHeadline.textContent = "Encode or open a #p= link to measure exact byte budget.";
      budgetBreakdown.textContent =
        "12-bit multi-scale codebooks (L0 12 Hz · L1 24 Hz · L2 48 Hz) + CRC-16.";
    }

    if (state.quality) {
      mFidelity.textContent = `r=${state.quality.envelopeCorr.toFixed(3)} · ${
        state.quality.snrDb.toFixed(1)
      } dB`;
    } else if (state.reconPcm24k) {
      const stats = computeAudioRms(state.reconPcm24k);
      mFidelity.textContent = `RMS ${stats.rms.toFixed(3)} · peak ${stats.peak.toFixed(2)}`;
    } else {
      mFidelity.textContent = "—";
    }

    const latParts = [];
    if (state.timingsMs.snacEnc != null) latParts.push(`Enc ${state.timingsMs.snacEnc}ms`);
    if (state.timingsMs.snacDec != null) latParts.push(`Dec ${state.timingsMs.snacDec}ms`);
    if (state.timingsMs.turn != null) latParts.push(`Turn ${state.timingsMs.turn}ms`);
    if (state.timingsMs.speaker != null) latParts.push(`VP ${state.timingsMs.speaker}ms`);
    mLatency.textContent = latParts.length ? latParts.join(" · ") : "—";

    if (state.postcardPacket) {
      const p = state.postcardPacket;
      const sealStr = state.voiceprintDigest
        ? ` · Seal ${voiceprintDigestToHex(state.voiceprintDigest).slice(0, 14)}…`
        : "";
      packetMetaText.textContent = `CR01 · ${p.coarseFrames} frames (${
        p.durationSec.toFixed(2)
      } s) · ${p.tokenBytes} B tokens${sealStr} · CRC ${
        p.crc16.toString(16).toUpperCase().padStart(4, "0")
      }`;
    } else {
      packetMetaText.textContent = "No binary postcard frame yet.";
    }

    // Enrolled sender status
    if (state.enrolledSender) {
      enrollStatus.textContent = `Enrolled sender: ${state.enrolledSender.label} (Seal ${
        voiceprintDigestToHex(state.enrolledSender.digest).slice(0, 14)
      }…).`;
      clearEnrollBtn.disabled = state.busy || state.packing || mic.active || mic.starting;
    } else {
      enrollStatus.textContent =
        "No enrolled sender yet. Enroll a voice to verify incoming #p= postcards.";
      clearEnrollBtn.disabled = true;
    }
  }

  function syncControls() {
    const locked = state.busy || state.packing || mic.active || mic.starting;
    const allReady = STAGE_IDS.every((id) => state.ready[id]);

    fullPackBtn.disabled = state.packing || state.busy || allReady;
    fullPackBtn.textContent = allReady
      ? "Radio Stack Ready (3/3)"
      : state.packing
      ? "Downloading Stack…"
      : `Load Full Stack (~${FULL_STACK_MB} MB)`;

    codecOnlyBtn.disabled = state.packing || state.busy || state.ready.snac;
    codecOnlyBtn.textContent = state.ready.snac
      ? "SNAC Ready"
      : `Codec Only (~${CODEC_ONLY_MB} MB)`;

    // Keep primary CTA enabled on fresh visit with honest download copy
    encodeBtn.disabled = locked || (!state.origPcm24k && !state.rawCodes);
    if (state.packing) {
      encodeBtn.textContent = "Downloading models…";
    } else if (state.busy) {
      encodeBtn.textContent = "Encoding…";
    } else if (state.ready.snac) {
      encodeBtn.textContent = state.origPcm24k ? "Encode & Seal Postcard" : "Decode Postcard";
    } else {
      encodeBtn.textContent = `Download & Encode (~${FULL_STACK_MB} MB)`;
    }
    roundtripHashBtn.disabled = locked || !state.ready.snac || !state.postcardHash;

    const hasLink = Boolean(state.postcardHash);
    copyLinkBtn.disabled = locked || !hasLink;
    dlWavBtn.disabled = locked || !state.reconWavBuf;
    dlSnacBtn.disabled = locked || !state.postcardPacket?.bytes;
    dlJsonBtn.disabled = locked || !state.postcardPacket;
    dlCsvBtn.disabled = locked || state.telemetryLog.length === 0;

    enrollSenderBtn.disabled = locked || (!state.origEmbedding && !state.reconEmbedding);

    fileInput.disabled = locked;
    fileLabel.setAttribute("aria-disabled", locked ? "true" : "false");
    micBtn.disabled = state.busy || state.packing || !RadioMicRecorder.supported();
    if (!RadioMicRecorder.supported()) {
      micBtn.textContent = "Mic Unavailable";
    }

    for (const btn of bandButtons) {
      btn.disabled = locked;
    }

    for (const btn of presetStrip.querySelectorAll("button[data-preset]")) {
      btn.disabled = locked;
      const active = state.mode === "preset" && btn.dataset.preset === state.presetId;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-pressed", active ? "true" : "false");
    }

    updateAblationPreview();
    syncAbSwitch();
    syncInlineProgress();
    syncLedsAndTelemetry();
  }

  function buildAndPublishPostcardHash({ updateBrowserHash = true } = {}) {
    const codes = state.rawCodes || state.displayCodes;
    if (!codes) return null;
    const active = state.activeTiers;
    if (!active[0] && !active[1] && !active[2]) return null;

    const encoded = encodePostcardHash({
      codes,
      activeTiers: active,
      targetSamples: state.targetSamples || state.origPcm24k?.length || null,
      voiceprintDigest: state.voiceprintDigest,
      turnProb: state.turnResult?.prob ?? null,
      turnComplete: state.turnResult?.complete ?? null,
    });

    state.postcardPacket = encoded;
    state.postcardHash = encoded.hash;
    state.budget = computePostcardBudget({
      codes,
      activeTiers: active,
      targetSamples: encoded.targetSamples,
      hasVoiceprint: encoded.hasVoiceprint,
    });

    const fullUrl = getFullShareUrl(encoded.hash);
    postcardUrlInput.value = fullUrl;
    postcardUrlInput.title = fullUrl;

    if (
      updateBrowserHash && typeof history !== "undefined" &&
      typeof history.replaceState === "function"
    ) {
      try {
        state.lastAppliedHash = encoded.hash;
        history.replaceState(null, "", encoded.hash);
      } catch { /* ignore history restrictions */ }
    }
    return encoded;
  }

  function recordTelemetryRow(label) {
    if (!state.budget) return;
    const tiersStr = CODEBOOK_TIERS.filter((_, i) => state.activeTiers[i]).map((t) => t.key).join(
      "+",
    );
    state.telemetryLog.unshift({
      label,
      durationSec: state.budget.durationSec,
      activeTiers: tiersStr,
      realizedKbps: state.budget.realizedKbps,
      frameBytes: state.budget.frameBytes,
      wavBytes: state.budget.wavBytes,
      frameCompressionRatio: state.budget.frameCompressionRatio,
      snrDb: state.quality?.snrDb ?? null,
      envelopeCorr: state.quality?.envelopeCorr ?? null,
      turnLabel: state.turnResult ? evaluateTurnGate(state.turnResult.prob).shortLabel : "",
      turnProb: state.turnResult?.prob ?? null,
      voiceprintCosine: state.voiceprintEval?.fidelityCosine ?? null,
      voiceprintSeal: state.voiceprintDigest ? voiceprintDigestToHex(state.voiceprintDigest) : "",
    });
    if (state.telemetryLog.length > 24) state.telemetryLog.length = 24;
  }

  function setOriginalAudioState({ mode, presetId = "", label, attribution, pcm24k }) {
    state.mode = mode;
    state.presetId = presetId;
    state.sourceLabel = label;
    state.sourceAttribution = attribution;
    state.origPcm24k = pcm24k;
    state.origSpec = computeSpectrogramGrid(pcm24k);
    state.reconSpec = null;
    state.durationSec = pcm24k.length / SNAC_SAMPLE_RATE;
    state.targetSamples = pcm24k.length;
    state.playheadFrac = 0;

    // Clear stale downstream outputs from previous clip
    state.rawCodes = null;
    state.displayCodes = null;
    state.availableTiers = [true, true, true];
    state.activeTiers = [true, true, true];
    writeTierCheckboxes(state.activeTiers);
    tierCheckL0.disabled = false;
    tierCheckL1.disabled = false;
    tierCheckL2.disabled = false;
    state.reconPcm24k = null;
    state.reconWavBuf = null;
    state.quality = null;
    state.budget = null;
    state.postcardPacket = null;
    state.postcardHash = "";
    state.turnResult = null;
    state.origEmbedding = null;
    state.reconEmbedding = null;
    state.voiceprintDigest = null;
    state.timingsMs = { snacEnc: null, snacDec: null, turn: null, speaker: null };
    postcardUrlInput.value = "";
    setLinkStatus("");

    clipAttribution.textContent = attribution;
    const wavBytes = 44 + pcm24k.length * 2;
    origMeta.textContent = `${label} · ${state.durationSec.toFixed(2)} s · ${
      formatByteSize(wavBytes)
    } WAV (384 kbps)`;

    revokeAudio("orig");
    state.origUrl = URL.createObjectURL(
      new Blob([encodeMonoWav(pcm24k, SNAC_SAMPLE_RATE)], { type: "audio/wav" }),
    );
    origAudio.src = state.origUrl;

    revokeAudio("recon");
    reconAudio.removeAttribute("src");
    reconAudio.load();
    reconMeta.textContent = state.ready.snac
      ? "Ready to compress at ~1 kbps"
      : "Load SNAC 24kHz below to compress & reconstruct";

    radioCanvas.setAttribute("aria-valuemax", state.durationSec.toFixed(2));
    radioCanvas.setAttribute("aria-valuenow", "0");
    radioCanvas.setAttribute("aria-valuetext", "0.00 s");
    tokenHoverReadout.textContent =
      "Scrub or click canvas to inspect 12-bit L0/L1/L2 tokens once encoded.";

    syncControls();
    scheduleCanvasDraw();
  }

  // ── 7. Full 3-Model Encode / Seal / Ablate / Receive Pipelines ────────────

  async function runFullTransmitPipeline() {
    if (state.busy) return;
    if (!state.origPcm24k) {
      if (state.rawCodes && state.ready.snac) {
        await runAblationRedecode();
      }
      return;
    }
    if (!state.ready.snac) {
      setStatus(
        "Load SNAC 24kHz (Codec Only or Full Radio Stack) to encode this clip into a 1 kbps postcard.",
      );
      return;
    }

    const seq = ++state.runSeq;
    const snacDisposeSnap = clients.snac.disposeSeq;
    const turnDisposeSnap = clients.turn.disposeSeq;
    const speakerDisposeSnap = clients.speaker.disposeSeq;
    const origSnap = state.origPcm24k.slice();
    const labelSnap = state.sourceLabel;
    const requestedTiers = readTierCheckboxes();
    const activeTiers = requestedTiers[0] || requestedTiers[1] || requestedTiers[2]
      ? requestedTiers
      : [true, true, true];
    const allActive = activeTiers[0] && activeTiers[1] && activeTiers[2];

    state.busy = true;
    state.activeTiers = [...activeTiers];
    syncControls();
    setLinkStatus("");
    setStatus(
      `Stage 1/3 · Encoding "${labelSnap}" (${
        (origSnap.length / SNAC_SAMPLE_RATE).toFixed(2)
      } s) via SNAC 24kHz…`,
    );

    try {
      let codes;
      let displayCodes;
      let reconPcm;
      let reconWav;
      let encMs = 0;
      let decMs = 0;

      if (allActive) {
        const rt = await clients.snac.roundtrip(origSnap);
        if (seq !== state.runSeq || clients.snac.disposeSeq !== snacDisposeSnap) return;
        codes = normalizeCodeTiers(rt.codes);
        displayCodes = codes;
        reconPcm = rt.pcm instanceof Float32Array ? rt.pcm : Float32Array.from(rt.pcm || []);
        reconWav = rt.wav;
        encMs = rt.encodeMs;
        decMs = rt.decodeMs;
      } else {
        const enc = await clients.snac.encode(origSnap);
        if (seq !== state.runSeq || clients.snac.disposeSeq !== snacDisposeSnap) return;
        codes = normalizeCodeTiers(enc.codes);
        const ablated = applyTierAblation(codes, activeTiers);
        displayCodes = ablated.codes;
        const dec = await clients.snac.decode(displayCodes, { targetSamples: origSnap.length });
        if (seq !== state.runSeq || clients.snac.disposeSeq !== snacDisposeSnap) return;
        reconPcm = dec.pcm instanceof Float32Array ? dec.pcm : Float32Array.from(dec.pcm || []);
        reconWav = dec.wav;
        encMs = enc.encodeMs;
        decMs = dec.decodeMs;
      }

      const quality = computeSnrAndEnvelope(origSnap, reconPcm, SNAC_SAMPLE_RATE);
      state.rawCodes = codes;
      state.displayCodes = displayCodes;
      state.targetSamples = origSnap.length;
      state.reconPcm24k = reconPcm;
      state.reconSpec = computeSpectrogramGrid(reconPcm);
      state.reconWavBuf = reconWav;
      state.quality = quality;
      state.timingsMs.snacEnc = encMs;
      state.timingsMs.snacDec = decMs;

      revokeAudio("recon");
      state.reconUrl = URL.createObjectURL(new Blob([reconWav], { type: "audio/wav" }));
      reconAudio.src = state.reconUrl;

      // Publish initial postcard right after SNAC finishes (updated with Turn + Seal below)
      buildAndPublishPostcardHash({ updateBrowserHash: true });
      const b0 = state.budget;
      reconMeta.textContent = `${b0.realizedKbps.toFixed(2)} kbps · ${b0.frameBytes} B (${
        b0.frameCompressionRatio.toFixed(0)
      }× smaller) · SNR ${quality.snrDb.toFixed(1)} dB`;
      syncControls();
      scheduleCanvasDraw();

      const orig16k = resampleLinear(origSnap, SNAC_SAMPLE_RATE, SPEECH_SAMPLE_RATE);
      const warnings = [];

      // Stage 2 · Smart-Turn v3 Semantic Turn Gate (if ready)
      if (state.ready.turn && clients.turn.disposeSeq === turnDisposeSnap) {
        setStatus("Stage 2/3 · Evaluating semantic turn completeness via Smart-Turn v3…");
        try {
          const turnRes = await clients.turn.predict(orig16k, {
            threshold: DEFAULT_TURN_THRESHOLD,
          });
          if (seq !== state.runSeq) return;
          if (clients.turn.disposeSeq === turnDisposeSnap) {
            state.turnResult = {
              prob: turnRes.prob,
              logit: turnRes.logit,
              complete: turnRes.complete,
              ms: turnRes.ms,
              source: "live",
            };
            state.timingsMs.turn = turnRes.ms;
          }
        } catch (err) {
          if (!isDisposedError(err) && seq === state.runSeq) {
            warnings.push(`Smart-Turn v3: ${err?.message || err}`);
          }
        }
      }

      // Stage 3 · WeSpeaker ResNet34-LM Voiceprint Seal & Original↔Reconstructed Fidelity (if ready)
      if (state.ready.speaker && clients.speaker.disposeSeq === speakerDisposeSnap) {
        setStatus(
          "Stage 3/3 · Extracting 256-d WeSpeaker voiceprints & sealing 16-byte signature…",
        );
        try {
          const recon16k = resampleLinear(reconPcm, SNAC_SAMPLE_RATE, SPEECH_SAMPLE_RATE);
          const vpRes = await clients.speaker.embedClips([
            { key: "original", audio: orig16k },
            { key: "reconstructed", audio: recon16k },
          ]);
          if (seq !== state.runSeq) return;
          if (clients.speaker.disposeSeq === speakerDisposeSnap && vpRes.embeddings?.length >= 2) {
            state.origEmbedding = vpRes.embeddings[0];
            state.reconEmbedding = vpRes.embeddings[1];
            state.voiceprintDigest = quantizeVoiceprint16(state.origEmbedding);
            state.timingsMs.speaker = vpRes.ms;
          }
        } catch (err) {
          if (!isDisposedError(err) && seq === state.runSeq) {
            warnings.push(`WeSpeaker: ${err?.message || err}`);
          }
        }
      }

      if (seq !== state.runSeq) return;

      // Re-pack final signed CR01 postcard with Turn Gate badge + 16-byte WeSpeaker Voiceprint Seal
      buildAndPublishPostcardHash({ updateBrowserHash: true });
      const b = state.budget;
      reconMeta.textContent = `${b.realizedKbps.toFixed(2)} kbps · ${b.frameBytes} B (${
        b.frameCompressionRatio.toFixed(0)
      }× smaller) · env r=${quality.envelopeCorr.toFixed(3)} · SNR ${quality.snrDb.toFixed(1)} dB`;

      syncControls();
      scheduleCanvasDraw();
      recordTelemetryRow(labelSnap);
      syncControls();

      const vpStr = state.voiceprintEval?.fidelityCosine != null
        ? ` · Voiceprint ${state.voiceprintEval.fidelityCosine.toFixed(2)} cos`
        : "";
      const turnStr = state.turnResult
        ? ` · Turn ${evaluateTurnGate(state.turnResult.prob).shortLabel} (${
          Math.round(state.turnResult.prob * 100)
        }%)`
        : "";
      const warnStr = warnings.length > 0 ? ` — Warnings: ${warnings.join("; ")}` : "";
      setStatus(
        `Encoded "${labelSnap}" into ${b.frameBytes} B (${b.realizedKbps.toFixed(2)} kbps · ${
          b.frameCompressionRatio.toFixed(0)
        }× smaller than WAV)${turnStr}${vpStr}${warnStr}.`,
        warnings.length > 0 ? "err" : "ok",
      );
    } catch (err) {
      if (isDisposedError(err) || seq !== state.runSeq) return;
      setStatus(`Codec pipeline error: ${err?.message || err}`, "err");
    } finally {
      if (seq === state.runSeq) {
        state.busy = false;
        syncControls();
        if (state.pendingAuxRefresh && !state.packing) {
          state.pendingAuxRefresh = false;
          void runAuxStagesOnCurrentAudio();
        }
      }
    }
  }

  async function runAuxStagesOnCurrentAudio() {
    if (state.busy || (!state.origPcm24k && !state.reconPcm24k)) return;
    if (!state.ready.turn && !state.ready.speaker) return;
    const seq = ++state.runSeq;
    const turnDisposeSnap = clients.turn.disposeSeq;
    const speakerDisposeSnap = clients.speaker.disposeSeq;
    const refPcm24k = state.origPcm24k || state.reconPcm24k;
    const reconPcm24k = state.reconPcm24k;

    state.busy = true;
    syncControls();
    try {
      const ref16k = resampleLinear(refPcm24k, SNAC_SAMPLE_RATE, SPEECH_SAMPLE_RATE);
      const warnings = [];
      const updatedStages = [];
      let disposedMidRun = false;

      if (
        state.ready.turn && clients.turn.disposeSeq === turnDisposeSnap &&
        (!state.turnResult || state.turnResult.source === "header")
      ) {
        setStatus("Running Smart-Turn v3 semantic turn gate…");
        try {
          const turnRes = await clients.turn.predict(ref16k, { threshold: DEFAULT_TURN_THRESHOLD });
          if (seq !== state.runSeq) return;
          if (clients.turn.disposeSeq === turnDisposeSnap) {
            state.turnResult = {
              prob: turnRes.prob,
              logit: turnRes.logit,
              complete: turnRes.complete,
              ms: turnRes.ms,
              source: "live",
            };
            state.timingsMs.turn = turnRes.ms;
            updatedStages.push("semantic turn gate");
          } else {
            disposedMidRun = true;
          }
        } catch (err) {
          if (isDisposedError(err)) {
            disposedMidRun = true;
          } else if (seq === state.runSeq) {
            warnings.push(`Smart-Turn v3: ${err?.message || err}`);
          }
        }
      }

      if (
        state.ready.speaker && clients.speaker.disposeSeq === speakerDisposeSnap &&
        !state.reconEmbedding
      ) {
        setStatus("Running WeSpeaker ResNet34-LM voiceprint seal…");
        try {
          const batch = [];
          if (state.origPcm24k) batch.push({ key: "original", audio: ref16k });
          if (reconPcm24k) {
            const recon16k = resampleLinear(reconPcm24k, SNAC_SAMPLE_RATE, SPEECH_SAMPLE_RATE);
            batch.push({ key: "reconstructed", audio: recon16k });
          }
          if (batch.length) {
            const vpRes = await clients.speaker.embedClips(batch);
            if (seq !== state.runSeq) return;
            if (clients.speaker.disposeSeq === speakerDisposeSnap) {
              if (state.origPcm24k && vpRes.embeddings?.length >= 1) {
                state.origEmbedding = vpRes.embeddings[0];
                state.voiceprintDigest = quantizeVoiceprint16(state.origEmbedding);
                if (vpRes.embeddings.length >= 2) state.reconEmbedding = vpRes.embeddings[1];
                updatedStages.push("16-byte voiceprint seal");
              } else if (vpRes.embeddings?.length >= 1) {
                state.reconEmbedding = vpRes.embeddings[0];
                updatedStages.push("16-byte voiceprint seal");
              }
              state.timingsMs.speaker = vpRes.ms;
            } else {
              disposedMidRun = true;
            }
          }
        } catch (err) {
          if (isDisposedError(err)) {
            disposedMidRun = true;
          } else if (seq === state.runSeq) {
            warnings.push(`WeSpeaker: ${err?.message || err}`);
          }
        }
      }

      if (seq !== state.runSeq) return;
      if (updatedStages.length > 0 && state.rawCodes && state.origPcm24k) {
        buildAndPublishPostcardHash({ updateBrowserHash: true });
      }
      syncControls();
      scheduleCanvasDraw();
      if (warnings.length > 0) {
        const prefix = updatedStages.length > 0
          ? `Updated ${updatedStages.join(" & ")} locally — `
          : "";
        setStatus(`${prefix}Warnings: ${warnings.join("; ")}.`, "err");
      } else if (updatedStages.length > 0 && !disposedMidRun) {
        setStatus(`Updated ${updatedStages.join(" & ")} locally.`, "ok");
      }
    } finally {
      if (seq === state.runSeq) {
        state.busy = false;
        syncControls();
      }
    }
  }

  async function runAblationRedecode() {
    if (state.busy || !state.ready.snac) return;
    const baseCodes = state.rawCodes || state.displayCodes;
    if (!baseCodes) return;

    const selected = readTierCheckboxes();
    if (!selected[0] && !selected[1] && !selected[2]) {
      setStatus("Enable at least one codebook tier (L0, L1, or L2) before re-decoding.", "err");
      return;
    }

    const seq = ++state.runSeq;
    const snacDisposeSnap = clients.snac.disposeSeq;
    const speakerDisposeSnap = clients.speaker.disposeSeq;
    const ablated = applyTierAblation(baseCodes, selected);
    const tierLabel = CODEBOOK_TIERS.filter((_, i) => selected[i]).map((t) => t.key).join("+");

    state.busy = true;
    syncControls();
    setStatus(`Re-decoding with ${tierLabel} codebook tier(s) via SNAC 24kHz…`);

    try {
      const warnings = [];
      const dec = await clients.snac.decode(ablated.codes, {
        targetSamples: state.targetSamples || null,
      });
      if (seq !== state.runSeq || clients.snac.disposeSeq !== snacDisposeSnap) return;

      const reconPcm = dec.pcm instanceof Float32Array ? dec.pcm : Float32Array.from(dec.pcm || []);
      const nextQuality = state.origPcm24k
        ? computeSnrAndEnvelope(state.origPcm24k, reconPcm, SNAC_SAMPLE_RATE)
        : null;

      let nextReconEmbedding = state.reconEmbedding;
      let nextSpeakerMs = state.timingsMs.speaker;
      if (state.ready.speaker && clients.speaker.disposeSeq === speakerDisposeSnap) {
        try {
          const recon16k = resampleLinear(reconPcm, SNAC_SAMPLE_RATE, SPEECH_SAMPLE_RATE);
          const vpRes = await clients.speaker.embedClips([{ key: "ablated", audio: recon16k }]);
          if (seq !== state.runSeq) return;
          if (clients.speaker.disposeSeq === speakerDisposeSnap && vpRes.embeddings?.length >= 1) {
            nextReconEmbedding = vpRes.embeddings[0];
            nextSpeakerMs = vpRes.ms;
          }
        } catch (err) {
          if (!isDisposedError(err) && seq === state.runSeq) {
            warnings.push(`WeSpeaker re-verify: ${err?.message || err}`);
          }
        }
      }

      if (seq !== state.runSeq || clients.snac.disposeSeq !== snacDisposeSnap) return;

      // Commit ablated WAV + CR01 postcard snapshot atomically so exports never tear
      state.activeTiers = [...selected];
      state.displayCodes = ablated.codes;
      state.reconPcm24k = reconPcm;
      state.reconSpec = computeSpectrogramGrid(reconPcm);
      state.reconWavBuf = dec.wav;
      state.quality = nextQuality;
      state.reconEmbedding = nextReconEmbedding;
      state.timingsMs.snacDec = dec.decodeMs;
      state.timingsMs.speaker = nextSpeakerMs;

      revokeAudio("recon");
      state.reconUrl = URL.createObjectURL(new Blob([dec.wav], { type: "audio/wav" }));
      reconAudio.src = state.reconUrl;

      buildAndPublishPostcardHash({ updateBrowserHash: true });
      const b = state.budget;
      const qualNote = state.quality
        ? ` · env r=${state.quality.envelopeCorr.toFixed(3)} · SNR ${
          state.quality.snrDb.toFixed(1)
        } dB`
        : "";
      reconMeta.textContent = `${tierLabel} · ${
        b.realizedKbps.toFixed(2)
      } kbps · ${b.frameBytes} B (${b.frameCompressionRatio.toFixed(0)}× smaller)${qualNote}`;

      syncControls();
      scheduleCanvasDraw();
      recordTelemetryRow(`${state.sourceLabel} [${tierLabel}]`);
      syncControls();
      const warnStr = warnings.length > 0 ? ` — Warnings: ${warnings.join("; ")}` : "";
      setStatus(
        `Re-decoded ${tierLabel} (${
          b.realizedKbps.toFixed(2)
        } kbps · ${b.frameBytes} B URL postcard) in ${dec.decodeMs} ms${warnStr}.`,
        warnings.length > 0 ? "err" : "ok",
      );
    } catch (err) {
      if (isDisposedError(err) || seq !== state.runSeq) return;
      setStatus(`Codebook re-decode failed: ${err?.message || err}`, "err");
    } finally {
      if (seq === state.runSeq) {
        state.busy = false;
        syncControls();
        if (state.pendingAuxRefresh && !state.packing) {
          state.pendingAuxRefresh = false;
          void runAuxStagesOnCurrentAudio();
        }
      }
    }
  }

  /**
   * Hydrate an incoming `#p=...` URL hash or dropped `.snac` binary postcard as a pure recipient
   * (zero original audio required — reconstructs voice from tokens and verifies 16-byte seal!).
   */
  async function hydrateIncomingPostcard(
    postcard,
    { sourceLabel = "URL #hash Voice Postcard", rawHash = "" } = {},
  ) {
    state.runSeq += 1;
    state.mode = "postcard";
    state.presetId = "";
    state.sourceLabel = sourceLabel;
    state.sourceAttribution =
      "Decoded 100% locally from neural postcard tokens (zero server fetch, zero original WAV transmitted).";
    state.origPcm24k = null;
    state.origSpec = null;
    state.reconSpec = null;
    state.origEmbedding = null;
    state.reconEmbedding = null;
    state.reconPcm24k = null;
    state.reconWavBuf = null;
    state.quality = null;
    state.durationSec = postcard.durationSec;
    state.targetSamples = postcard.targetSamples;
    state.rawCodes = postcard.codes;
    state.displayCodes = postcard.codes;
    state.availableTiers = [...postcard.activeTiers];
    state.activeTiers = [...postcard.activeTiers];
    state.voiceprintDigest = postcard.voiceprintDigest || null;
    state.turnResult = postcard.hasTurn
      ? {
        prob: postcard.turnProb,
        logit: null,
        complete: postcard.turnComplete,
        ms: null,
        source: "header",
      }
      : null;
    state.timingsMs = { snacEnc: null, snacDec: null, turn: null, speaker: null };
    state.playheadFrac = 0;

    writeTierCheckboxes(state.activeTiers);
    tierCheckL0.disabled = !state.availableTiers[0];
    tierCheckL1.disabled = !state.availableTiers[1];
    tierCheckL2.disabled = !state.availableTiers[2];

    const hashStr = rawHash || encodePostcardHash({
      codes: postcard.codes,
      activeTiers: postcard.activeTiers,
      targetSamples: postcard.targetSamples,
      voiceprintDigest: postcard.voiceprintDigest,
      turnProb: postcard.turnProb,
      turnComplete: postcard.turnComplete,
    }).hash;

    state.postcardPacket = postcard;
    state.postcardHash = hashStr;
    state.budget = computePostcardBudget({
      codes: postcard.codes,
      activeTiers: postcard.activeTiers,
      targetSamples: postcard.targetSamples,
      hasVoiceprint: postcard.hasVoiceprint,
    });
    const fullShareUrl = getFullShareUrl(hashStr);
    postcardUrlInput.value = fullShareUrl;
    postcardUrlInput.title = fullShareUrl;
    clipAttribution.textContent = state.sourceAttribution;

    revokeAudio("orig");
    origAudio.removeAttribute("src");
    origAudio.load();
    origMeta.textContent =
      "Postcard recipient mode — only compressed ~1 kbps tokens received (0 B WAV)";

    revokeAudio("recon");
    reconAudio.removeAttribute("src");
    reconAudio.load();
    reconMeta.textContent = state.ready.snac
      ? "Decoding postcard tokens…"
      : `Received ${postcard.byteLength} B postcard — load SNAC 24kHz to reconstruct & play`;

    radioCanvas.setAttribute("aria-valuemax", state.durationSec.toFixed(2));
    syncControls();
    scheduleCanvasDraw();

    if (!state.ready.snac) {
      setStatus(
        `Received ${postcard.byteLength} B voice postcard (${postcard.durationSec.toFixed(2)} s · ${
          state.budget.realizedKbps.toFixed(2)
        } kbps). Click "Load Radio Stack" or "Codec Only" to decode & listen locally.`,
        "ok",
      );
      return;
    }

    await decodeHydratedPostcard();
  }

  async function decodeHydratedPostcard() {
    if (state.busy || !state.ready.snac || !state.rawCodes) return;
    const seq = ++state.runSeq;
    const snacDisposeSnap = clients.snac.disposeSeq;
    const turnDisposeSnap = clients.turn.disposeSeq;
    const speakerDisposeSnap = clients.speaker.disposeSeq;

    state.busy = true;
    syncControls();
    setStatus(
      `Decoding ${
        state.postcardPacket?.byteLength || state.budget?.frameBytes || 0
      } B voice postcard via SNAC 24kHz…`,
    );

    try {
      const ablated = applyTierAblation(state.rawCodes, state.activeTiers);
      const dec = await clients.snac.decode(ablated.codes, { targetSamples: state.targetSamples });
      if (seq !== state.runSeq || clients.snac.disposeSeq !== snacDisposeSnap) return;

      const reconPcm = dec.pcm instanceof Float32Array ? dec.pcm : Float32Array.from(dec.pcm || []);
      state.reconPcm24k = reconPcm;
      state.reconSpec = computeSpectrogramGrid(reconPcm);
      state.reconWavBuf = dec.wav;
      state.timingsMs.snacDec = dec.decodeMs;

      revokeAudio("recon");
      state.reconUrl = URL.createObjectURL(new Blob([dec.wav], { type: "audio/wav" }));
      reconAudio.src = state.reconUrl;

      const recon16k = resampleLinear(reconPcm, SNAC_SAMPLE_RATE, SPEECH_SAMPLE_RATE);
      const warnings = [];

      if (state.ready.turn && clients.turn.disposeSeq === turnDisposeSnap) {
        try {
          const turnRes = await clients.turn.predict(recon16k, {
            threshold: DEFAULT_TURN_THRESHOLD,
          });
          if (seq !== state.runSeq) return;
          if (clients.turn.disposeSeq === turnDisposeSnap) {
            state.turnResult = {
              prob: turnRes.prob,
              logit: turnRes.logit,
              complete: turnRes.complete,
              ms: turnRes.ms,
              source: "live",
            };
            state.timingsMs.turn = turnRes.ms;
          }
        } catch (err) {
          if (!isDisposedError(err) && seq === state.runSeq) {
            warnings.push(`Smart-Turn v3: ${err?.message || err}`);
          }
        }
      }

      if (state.ready.speaker && clients.speaker.disposeSeq === speakerDisposeSnap) {
        try {
          const vpRes = await clients.speaker.embedClips([{ key: "received", audio: recon16k }]);
          if (seq !== state.runSeq) return;
          if (clients.speaker.disposeSeq === speakerDisposeSnap && vpRes.embeddings?.length >= 1) {
            state.reconEmbedding = vpRes.embeddings[0];
            state.timingsMs.speaker = vpRes.ms;
          }
        } catch (err) {
          if (!isDisposedError(err) && seq === state.runSeq) {
            warnings.push(`WeSpeaker verify: ${err?.message || err}`);
          }
        }
      }

      if (seq !== state.runSeq) return;
      const stats = computeAudioRms(reconPcm);
      reconMeta.textContent =
        `Decoded ${state.budget.frameBytes} B postcard → ${reconPcm.length.toLocaleString()} samples @ 24 kHz (RMS ${
          stats.rms.toFixed(3)
        } · ${dec.decodeMs} ms)`;
      syncControls();
      scheduleCanvasDraw();
      recordTelemetryRow(state.sourceLabel);
      syncControls();

      const sealMsg = state.voiceprintEval?.fidelityCosine != null
        ? ` · 16B Seal match ${state.voiceprintEval.fidelityCosine.toFixed(2)} cos`
        : "";
      const warnStr = warnings.length > 0 ? ` — Warnings: ${warnings.join("; ")}` : "";
      setStatus(
        `Reconstructed ${
          dec.durationSec.toFixed(2)
        } s voice postcard from ${state.budget.frameBytes} B in ${dec.decodeMs} ms${sealMsg}${warnStr}.`,
        warnings.length > 0 ? "err" : "ok",
      );
    } catch (err) {
      if (isDisposedError(err) || seq !== state.runSeq) return;
      setStatus(`Postcard decode failed: ${err?.message || err}`, "err");
    } finally {
      if (seq === state.runSeq) {
        state.busy = false;
        syncControls();
        if (state.pendingAuxRefresh && !state.packing) {
          state.pendingAuxRefresh = false;
          void runAuxStagesOnCurrentAudio();
        }
      }
    }
  }

  // ── 8. Preset, File, `.snac`, Hash & Microphone Input Handlers ────────────

  async function selectPreset(presetId, { autoRun = true } = {}) {
    const preset = getPresetById(presetId);
    const mySeq = ++state.sourceLoadSeq;
    setStatus(`Preparing licensed speech preset "${preset.title}"…`);
    try {
      const loaded = await fetchCuratedPreset24k(preset);
      if (mySeq !== state.sourceLoadSeq || state.busy) return;
      setOriginalAudioState({
        mode: "preset",
        presetId: preset.id,
        label: preset.title,
        attribution: `${preset.transcript} — ${preset.attribution}`,
        pcm24k: loaded.pcm,
      });
      if (autoRun && state.ready.snac) {
        await runFullTransmitPipeline();
      } else {
        setStatus(
          `Loaded "${preset.title}" (${loaded.durationSec.toFixed(2)} s · ${
            formatByteSize(44 + loaded.pcm.length * 2)
          } WAV). Click "Download & Encode (~${FULL_STACK_MB} MB)" to compress to ~1 kbps.`,
        );
      }
    } catch (err) {
      if (mySeq !== state.sourceLoadSeq) return;
      setStatus(`Could not load speech preset: ${err?.message || err}`, "err");
    }
  }

  async function handleIncomingFile(file) {
    if (!file || state.busy) return;
    const name = String(file.name || "uploaded-audio");
    const isSnac = name.toLowerCase().endsWith(".snac");
    const mySeq = ++state.sourceLoadSeq;

    if (isSnac) {
      try {
        const bytes = new Uint8Array(await file.arrayBuffer());
        if (mySeq !== state.sourceLoadSeq) return;
        const postcard = unpackPostcard(bytes);
        await hydrateIncomingPostcard(postcard, { sourceLabel: `File: ${name}` });
      } catch (err) {
        if (mySeq === state.sourceLoadSeq) {
          setStatus(`Invalid .snac postcard file: ${err?.message || err}`, "err");
        }
      }
      return;
    }

    setStatus(`Decoding "${name}" to 24 kHz mono locally…`);
    try {
      const decoded = await decodeAudioBlobTo24k(file, { maxSeconds: 10 });
      if (mySeq !== state.sourceLoadSeq || state.busy) return;
      const trimNote = decoded.trimmed
        ? ` (trimmed from ${decoded.originalDurationSec.toFixed(1)} s to 10.0 s)`
        : "";
      setOriginalAudioState({
        mode: "upload",
        label: name,
        attribution:
          `Local file (${decoded.sourceSampleRate} Hz → 24 kHz mono in browser; 0 bytes uploaded)${trimNote}.`,
        pcm24k: decoded.pcm,
      });
      if (state.ready.snac) {
        await runFullTransmitPipeline();
      } else {
        setStatus(
          `Loaded "${name}" (${
            decoded.durationSec.toFixed(2)
          } s). Load SNAC 24kHz to compress into a ~1 kbps link.`,
        );
      }
    } catch (err) {
      if (mySeq === state.sourceLoadSeq) {
        setStatus(`Could not decode audio file: ${err?.message || err}`, "err");
      }
    }
  }

  function applyHashFromLocation({ fallbackToDefaultPreset = false } = {}) {
    const rawHash = typeof location !== "undefined" ? location.hash : "";
    if (rawHash && rawHash === state.lastAppliedHash) return true;
    const parsed = parsePostcardHash(rawHash);
    if (!parsed.present) {
      if (fallbackToDefaultPreset) {
        void selectPreset(CURATED_PRESETS[0].id, { autoRun: true });
      }
      return false;
    }
    if (!parsed.ok) {
      setStatus(`Rejected invalid voice postcard URL: ${parsed.error}`, "err");
      if (fallbackToDefaultPreset) {
        void selectPreset(CURATED_PRESETS[0].id, { autoRun: false }).then(() => {
          setStatus(`Rejected invalid voice postcard URL: ${parsed.error}`, "err");
        });
      }
      return false;
    }
    state.lastAppliedHash = `#p=${parsed.payload}`;
    void hydrateIncomingPostcard(parsed.postcard, {
      sourceLabel: "Incoming URL #p= Voice Postcard",
      rawHash: `#p=${parsed.payload}`,
    });
    return true;
  }

  // ── 9. Build Curated Preset Buttons & Wire 1-Click Pack Starters ──────────

  for (const preset of CURATED_PRESETS) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "preset-btn";
    btn.dataset.preset = preset.id;
    btn.setAttribute("aria-pressed", preset.id === state.presetId ? "true" : "false");

    const title = document.createElement("strong");
    title.textContent = preset.title;
    const sub = document.createElement("span");
    sub.textContent = preset.subtitle;

    btn.append(title, sub);
    btn.addEventListener("click", () => {
      if (!state.busy && !state.packing) {
        void selectPreset(preset.id, { autoRun: state.ready.snac });
      }
    });
    presetStrip.append(btn);
  }

  const stageLoaders = {};

  async function triggerLoader(stageId) {
    if (state.ready[stageId]) return "ready";
    const ldr = stageLoaders[stageId];
    if (ldr?.triggerPrimaryAction) {
      if (ldr.getSnapshot?.().state === "checking") {
        await new Promise((resolve) => {
          const timer = setTimeout(() => {
            unsub?.();
            resolve();
          }, 3000);
          const unsub = ldr.subscribe?.((s) => {
            if (s.state !== "checking") {
              clearTimeout(timer);
              unsub?.();
              resolve();
            }
          });
        });
      }
      const snap = ldr.getSnapshot?.();
      if (snap?.isReady || snap?.isUnsupported) return snap.state;
      if (snap?.actionKind) {
        await ldr.triggerPrimaryAction();
        return ldr.getSnapshot?.().state || "ready";
      }
    }
    const mount = $(`loader-${stageId}`);
    const root = mount?.querySelector(".model-loader");
    return driveLoaderElement(root);
  }

  async function loadPack(stageIds, label) {
    if (state.packing || state.busy) return;
    state.packing = true;
    syncControls();
    setStatus(`Preparing ${label} locally via shared model loaders…`);
    try {
      const results = await Promise.allSettled(stageIds.map((id) => triggerLoader(id)));
      const failedNames = [];
      for (let i = 0; i < stageIds.length; i++) {
        const r = results[i];
        if (r.status === "rejected" || r.value === "error") {
          failedNames.push(STAGE_BY_ID[stageIds[i]]?.shortLabel || stageIds[i]);
        }
      }

      if (state.ready.snac && !state.busy) {
        if (state.mode === "postcard" && state.rawCodes) {
          await decodeHydratedPostcard();
        } else if (state.origPcm24k) {
          await runFullTransmitPipeline();
        }
      }
      if (failedNames.length > 0) {
        const prior = radioStatus.textContent?.trim();
        const failNote = `${
          failedNames.join(" & ")
        } failed to load — check the model loader(s) below to retry.`;
        setStatus(
          state.ready.snac && prior
            ? `${prior} Partial stack warning: ${failNote}`
            : `${label}: ${failNote}`,
          "err",
        );
      }
    } finally {
      state.packing = false;
      syncControls();
    }
  }

  // ── 10. Mount All 3 Shared createModelLoader Slots (Exact Literal modelId + group: false!) ──

  function onStageReady(stageId, info) {
    state.ready[stageId] = true;
    syncControls();
    const spec = STAGE_BY_ID[stageId];
    setStatus(`${spec.shortLabel} ready on ${(info?.device || "wasm").toUpperCase()}.`, "ok");

    if (state.packing) return;
    if (state.busy) {
      if (stageId === "turn" || stageId === "speaker") {
        state.pendingAuxRefresh = true;
      }
      return;
    }

    if (stageId === "snac") {
      if (state.mode === "postcard" && state.rawCodes && !state.reconPcm24k) {
        void decodeHydratedPostcard();
      } else if (state.origPcm24k && !state.rawCodes) {
        if (!state.autoRanCacheInit) {
          state.autoRanCacheInit = true;
          setTimeout(() => {
            if (!state.packing && !state.busy && state.ready.snac) {
              if (state.mode === "postcard" && state.rawCodes) void decodeHydratedPostcard();
              else if (state.origPcm24k) void runFullTransmitPipeline();
            }
          }, 80);
        } else {
          void runFullTransmitPipeline();
        }
      }
    } else if (stageId === "turn" || stageId === "speaker") {
      if (state.origPcm24k || state.reconPcm24k) {
        void runAuxStagesOnCurrentAudio();
      }
    }
  }

  function onStageDispose(stageId) {
    state.ready[stageId] = false;
    const spec = STAGE_BY_ID[stageId];
    syncControls();
    scheduleCanvasDraw();
    // Calm neutral status — ZERO .status.err flash on Release!
    setStatus(`${spec.shortLabel} released from memory. Weights remain cached on your device.`);
  }

  function attachStageLoader(stageId, loader) {
    stageLoaders[stageId] = loader;
    loader.subscribe?.((snap) => {
      if (!snap) return;
      state.ready[stageId] = Boolean(snap.isReady);
      if (snap.isReady) {
        state.stageProgress[stageId] = 1;
      } else if (Number.isFinite(snap.progress?.ratio)) {
        state.stageProgress[stageId] = snap.progress.ratio;
      } else if (snap.state === "download-required" || snap.state === "released") {
        state.stageProgress[stageId] = 0;
      }
      syncControls();
    });
    return loader;
  }

  attachStageLoader(
    "snac",
    createModelLoader({
      mount: $("loader-snac"),
      group: false,
      model: {
        modelId: "onnx-community/snac_24khz-ONNX",
        runtime: "transformers.js",
        dtype: "fp32",
        sizeMB: 80.3,
        requiresWebGPU: false,
      },
      load: (onProgress) => clients.snac.load(onProgress),
      onReady: (info) => onStageReady("snac", info),
      dispose: () => clients.snac.dispose("SNAC 24kHz released from memory"),
      onDispose: () => onStageDispose("snac"),
    }),
  );

  attachStageLoader(
    "turn",
    createModelLoader({
      mount: $("loader-turn"),
      group: false,
      model: {
        modelId: "onnx-community/smart-turn-v3-ONNX",
        runtime: "onnxruntime-web",
        dtype: "q8",
        sizeMB: 8.6,
        requiresWebGPU: false,
      },
      load: (onProgress) => clients.turn.load(onProgress),
      onReady: (info) => onStageReady("turn", info),
      dispose: () => clients.turn.dispose("Smart-Turn v3 released from memory"),
      onDispose: () => onStageDispose("turn"),
    }),
  );

  attachStageLoader(
    "speaker",
    createModelLoader({
      mount: $("loader-speaker"),
      group: false,
      model: {
        modelId: "onnx-community/wespeaker-voxceleb-resnet34-LM",
        runtime: "transformers.js",
        dtype: "q8",
        sizeMB: 6.69,
        requiresWebGPU: false,
      },
      load: (onProgress) => clients.speaker.load(onProgress),
      onReady: (info) => onStageReady("speaker", info),
      dispose: () => clients.speaker.dispose("WeSpeaker ResNet34-LM released from memory"),
      onDispose: () => onStageDispose("speaker"),
    }),
  );

  // ── 11. Interactive Event Wiring (Buttons, Mic, Upload, Drop, Canvas, Exports) ──

  fullPackBtn.addEventListener("click", () => {
    void loadPack(
      STAGE_IDS,
      `Full Radio Stack (SNAC + Smart-Turn + WeSpeaker · ~${FULL_STACK_MB} MB)`,
    );
  });

  codecOnlyBtn.addEventListener("click", () => {
    void loadPack(["snac"], `SNAC 24kHz Neural Codec (${CODEC_ONLY_MB} MB)`);
  });

  encodeBtn.addEventListener("click", () => {
    if (!state.ready.snac) {
      void loadPack(
        STAGE_IDS,
        `Full Radio Stack (SNAC + Smart-Turn + WeSpeaker · ~${FULL_STACK_MB} MB)`,
      );
      return;
    }
    if (state.origPcm24k) void runFullTransmitPipeline();
    else if (state.rawCodes) void runAblationRedecode();
  });

  abSwitchA?.addEventListener("click", () => {
    switchAbMonitor("A");
  });
  abSwitchB?.addEventListener("click", () => {
    switchAbMonitor("B");
  });
  abPlayBtn?.addEventListener("click", () => {
    const activeAudio = state.abSource === "B" && state.reconUrl ? reconAudio : origAudio;
    if (!activeAudio?.src) return;
    if (activeAudio.paused) void activeAudio.play().catch(() => {});
    else activeAudio.pause();
  });

  for (const btn of bandButtons) {
    btn.addEventListener("click", () => {
      if (state.busy || state.packing) return;
      const spec = String(btn.dataset.bandTiers || "111");
      const next = [spec[0] === "1", spec[1] === "1", spec[2] === "1"].map(
        (v, idx) => v && state.availableTiers[idx],
      );
      if (!next[0] && !next[1] && !next[2]) next[0] = state.availableTiers[0];
      writeTierCheckboxes(next);
      updateAblationPreview();
      if (state.ready.snac && (state.rawCodes || state.displayCodes)) {
        void runAblationRedecode();
      }
    });
  }

  roundtripHashBtn.addEventListener("click", () => {
    if (!state.postcardHash || state.busy) return;
    const parsed = parsePostcardHash(state.postcardHash);
    if (!parsed.ok) {
      setStatus(`Cannot round-trip postcard hash: ${parsed.error}`, "err");
      return;
    }
    void hydrateIncomingPostcard(parsed.postcard, {
      sourceLabel: `URL Round-Trip (${state.sourceLabel})`,
      rawHash: state.postcardHash,
    });
  });

  copyLinkBtn.addEventListener("click", async () => {
    if (state.busy || state.packing || !state.postcardHash) return;
    const fullUrl = getFullShareUrl(state.postcardHash);
    try {
      await navigator.clipboard.writeText(fullUrl);
      setLinkStatus(
        `Copied clickable ${
          state.budget?.frameBytes || 0
        } B voice link (${fullUrl.length} chars) to clipboard!`,
        "ok",
      );
    } catch {
      postcardUrlInput.value = fullUrl;
      postcardUrlInput.focus();
      postcardUrlInput.select();
      setLinkStatus("Clipboard unavailable — select and copy the full share URL above.", "err");
    }
  });

  for (const cb of [tierCheckL0, tierCheckL1, tierCheckL2]) {
    cb.addEventListener("change", () => {
      updateAblationPreview();
    });
  }

  redecodeBtn.addEventListener("click", () => {
    void runAblationRedecode();
  });

  enrollSenderBtn.addEventListener("click", () => {
    const emb = state.origEmbedding || state.reconEmbedding;
    if (!emb) return;
    state.enrolledSender = {
      label: state.sourceLabel,
      embedding: emb.slice(),
      digest: quantizeVoiceprint16(emb),
    };
    syncControls();
    setStatus(
      `Enrolled "${state.sourceLabel}" as trusted sender voiceprint. Load another speaker or #p= postcard to test verification!`,
      "ok",
    );
  });

  clearEnrollBtn.addEventListener("click", () => {
    state.enrolledSender = null;
    syncControls();
    setStatus("Cleared enrolled sender voiceprint.");
  });

  // Push-to-Talk Microphone Capture with live animated oscilloscope canvas
  function stopMicVisualLoop() {
    if (state.rafId) {
      cancelAnimationFrame(state.rafId);
      state.rafId = 0;
    }
    state.liveMicWave = null;
  }

  function startMicVisualLoop() {
    stopMicVisualLoop();
    const tick = () => {
      if (!mic.active) {
        state.liveMicWave = null;
        scheduleCanvasDraw();
        return;
      }
      state.liveMicWave = mic.sampleLiveWaveform(96);
      scheduleCanvasDraw();
      state.rafId = requestAnimationFrame(tick);
    };
    state.rafId = requestAnimationFrame(tick);
  }

  micBtn.addEventListener("click", async () => {
    if (mic.starting) return;
    if (mic.active) {
      micBtn.disabled = true;
      micBtn.textContent = "Processing…";
      stopMicVisualLoop();
      await mic.stop();
      micBtn.classList.remove("is-recording");
      micBtn.setAttribute("aria-pressed", "false");
      micBtn.textContent = "Record Voice Postcard";
      syncControls();
      return;
    }

    micBtn.disabled = true;
    micBtn.textContent = "Requesting mic…";
    try {
      const started = await mic.start({
        onTick: (sec, maxSec) => {
          micBtn.textContent = `Stop (${sec.toFixed(1)} / ${maxSec}s)`;
        },
        onFinish: async (decoded) => {
          stopMicVisualLoop();
          micBtn.classList.remove("is-recording");
          micBtn.setAttribute("aria-pressed", "false");
          micBtn.textContent = "Record Voice Postcard";
          if (!decoded || !decoded.pcm || decoded.pcm.length < SNAC_SAMPLE_RATE * 0.25) {
            setStatus(
              "Recording was too short (< 0.25 s). Speak a 2–5 s message and click Stop.",
              "err",
            );
            syncControls();
            return;
          }
          setOriginalAudioState({
            mode: "mic",
            label: "Voice Postcard (Mic)",
            attribution: `Live local microphone recording (${
              decoded.durationSec.toFixed(2)
            } s @ 24 kHz mono — 0 bytes uploaded).`,
            pcm24k: decoded.pcm,
          });
          if (state.ready.snac) {
            await runFullTransmitPipeline();
          } else {
            setStatus(
              `Captured ${
                decoded.durationSec.toFixed(2)
              } s voice message. Click Download & Encode (~${FULL_STACK_MB} MB) to compress into a ~1 kbps link.`,
              "ok",
            );
          }
        },
        onError: (err) => {
          stopMicVisualLoop();
          micBtn.classList.remove("is-recording");
          micBtn.setAttribute("aria-pressed", "false");
          micBtn.textContent = "Record Voice Postcard";
          syncControls();
          setStatus(RadioMicRecorder.classifyError(err), "err");
        },
      });
      if (started) {
        micBtn.classList.add("is-recording");
        micBtn.setAttribute("aria-pressed", "true");
        micBtn.textContent = "Stop (0.0 / 8s)";
        micBtn.disabled = false;
        setStatus("Recording voice postcard locally (max 8 s)… speak clearly, then click Stop.");
        startMicVisualLoop();
      } else {
        micBtn.textContent = "Record Voice Postcard";
        syncControls();
      }
    } catch (err) {
      stopMicVisualLoop();
      micBtn.classList.remove("is-recording");
      micBtn.setAttribute("aria-pressed", "false");
      micBtn.textContent = "Record Voice Postcard";
      syncControls();
      setStatus(RadioMicRecorder.classifyError(err), "err");
    }
  });

  // File input + Drag-and-Drop (audio files AND .snac postcards!)
  fileInput.addEventListener("change", () => {
    const file = fileInput.files?.[0];
    fileInput.value = "";
    if (file) void handleIncomingFile(file);
  });

  let dragDepth = 0;
  document.addEventListener("dragenter", (e) => {
    if (e.dataTransfer?.types?.includes("Files")) {
      dragDepth += 1;
      stageFrame.dataset.dropHover = "true";
    }
  });
  document.addEventListener("dragover", (e) => {
    if (e.dataTransfer?.types?.includes("Files")) {
      e.preventDefault();
    }
  });
  document.addEventListener("dragleave", () => {
    dragDepth = Math.max(0, dragDepth - 1);
    if (dragDepth === 0) stageFrame.dataset.dropHover = "false";
  });
  document.addEventListener("drop", (e) => {
    dragDepth = 0;
    stageFrame.dataset.dropHover = "false";
    const file = e.dataTransfer?.files?.[0];
    if (file) {
      e.preventDefault();
      void handleIncomingFile(file);
    }
  });

  // Interactive Canvas Scrubbing & Playhead Sync
  function inspectAtFraction(frac) {
    const f = clamp(frac, 0, 1, 0);
    state.playheadFrac = f;
    const tSec = f * state.durationSec;
    radioCanvas.setAttribute("aria-valuenow", tSec.toFixed(2));
    radioCanvas.setAttribute("aria-valuetext", `${tSec.toFixed(2)} seconds`);

    const codes = state.displayCodes || state.rawCodes;
    if (codes && codes[0]?.length) {
      const i0 = Math.min(codes[0].length - 1, Math.floor(f * codes[0].length));
      const i1 = Math.min(codes[1].length - 1, Math.floor(f * codes[1].length));
      const i2 = Math.min(codes[2].length - 1, Math.floor(f * codes[2].length));
      tokenHoverReadout.textContent =
        `t = ${tSec.toFixed(2)} s · L0[${i0}]=${state.activeTiers[0] ? codes[0][i0] : "MUTED"} · ` +
        `L1[${i1}]=${state.activeTiers[1] ? codes[1][i1] : "MUTED"} · ` +
        `L2[${i2}]=${state.activeTiers[2] ? codes[2][i2] : "MUTED"} (12-bit codebooks 0..4095)`;
    } else {
      tokenHoverReadout.textContent = `t = ${tSec.toFixed(2)} s / ${
        state.durationSec.toFixed(2)
      } s`;
    }
    scheduleCanvasDraw();
  }

  function seekActiveAudio(frac) {
    const targetAudio = state.abSource === "B" && reconAudio.src
      ? reconAudio
      : origAudio.src
      ? origAudio
      : reconAudio.src
      ? reconAudio
      : null;
    if (targetAudio && Number.isFinite(targetAudio.duration) && targetAudio.duration > 0) {
      targetAudio.currentTime = clamp(frac, 0, 1, 0) * targetAudio.duration;
    }
  }

  let scrubbing = false;
  function fracFromPointer(e) {
    const rect = radioCanvas.getBoundingClientRect();
    const labelW = rect.width < 460 ? 68 : 108;
    const plotW = Math.max(40, rect.width - labelW - 10);
    return clamp((e.clientX - rect.left - labelW) / plotW, 0, 1, 0);
  }

  radioCanvas.addEventListener("pointerdown", (e) => {
    if (e.button !== 0 && e.pointerType === "mouse") return;
    scrubbing = true;
    radioCanvas.setPointerCapture?.(e.pointerId);
    const f = fracFromPointer(e);
    inspectAtFraction(f);
    seekActiveAudio(f);
  });
  radioCanvas.addEventListener("pointermove", (e) => {
    if (scrubbing) {
      const f = fracFromPointer(e);
      inspectAtFraction(f);
      seekActiveAudio(f);
    } else if (state.displayCodes || state.rawCodes) {
      const f = fracFromPointer(e);
      const codes = state.displayCodes || state.rawCodes;
      const i0 = Math.min(codes[0].length - 1, Math.floor(f * codes[0].length));
      const i1 = Math.min(codes[1].length - 1, Math.floor(f * codes[1].length));
      const i2 = Math.min(codes[2].length - 1, Math.floor(f * codes[2].length));
      tokenHoverReadout.textContent =
        `Hover t = ${(f * state.durationSec).toFixed(2)} s · L0[${i0}]=${
          state.activeTiers[0] ? codes[0][i0] : "MUTED"
        } · ` +
        `L1[${i1}]=${state.activeTiers[1] ? codes[1][i1] : "MUTED"} · ` +
        `L2[${i2}]=${state.activeTiers[2] ? codes[2][i2] : "MUTED"}`;
    }
  });
  const endScrub = () => {
    scrubbing = false;
  };
  radioCanvas.addEventListener("pointerup", endScrub);
  radioCanvas.addEventListener("pointercancel", endScrub);

  radioCanvas.addEventListener("keydown", (e) => {
    if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
      e.preventDefault();
      const delta = (e.shiftKey ? 0.1 : 0.03) * (e.key === "ArrowLeft" ? -1 : 1);
      const next = clamp(state.playheadFrac + delta, 0, 1, 0);
      inspectAtFraction(next);
      seekActiveAudio(next);
    } else if (e.key === " ") {
      e.preventDefault();
      const player = state.abSource === "B" && reconAudio.src
        ? reconAudio
        : origAudio.src
        ? origAudio
        : reconAudio.src
        ? reconAudio
        : null;
      if (player) {
        if (player.paused) void player.play().catch(() => {});
        else player.pause();
      }
    }
  });

  if (spectrogramCanvas) {
    spectrogramCanvas.addEventListener("pointerdown", (e) => {
      if (e.button !== 0 && e.pointerType === "mouse") return;
      const rect = spectrogramCanvas.getBoundingClientRect();
      const labelW = rect.width < 460 ? 68 : 108;
      const plotW = Math.max(40, rect.width - labelW - 10);
      const f = clamp((e.clientX - rect.left - labelW) / plotW, 0, 1, 0);
      inspectAtFraction(f);
      seekActiveAudio(f);
    });
  }

  for (const player of [origAudio, reconAudio]) {
    player.addEventListener("timeupdate", () => {
      if (!Number.isFinite(player.duration) || player.duration <= 0) return;
      state.playheadFrac = clamp(player.currentTime / player.duration, 0, 1, 0);
      scheduleCanvasDraw();
    });
    player.addEventListener("play", () => {
      state.abSource = player === reconAudio ? "B" : "A";
      const other = player === reconAudio ? origAudio : reconAudio;
      if (other && !other.paused) other.pause();
      syncAbSwitch();
    });
    player.addEventListener("pause", () => syncAbSwitch());
    player.addEventListener("ended", () => syncAbSwitch());
  }

  // Real File Exports (.wav, .snac, .json, .csv)
  dlWavBtn.addEventListener("click", () => {
    if (state.busy || state.packing || !state.reconWavBuf) return;
    deliverBlobDownload(
      new Blob([state.reconWavBuf], { type: "audio/wav" }),
      "codec-radio-1kbps.wav",
    );
  });

  dlSnacBtn.addEventListener("click", () => {
    if (state.busy || state.packing || !state.postcardPacket?.bytes) return;
    deliverBlobDownload(
      new Blob([state.postcardPacket.bytes], { type: "application/octet-stream" }),
      "codec-radio-postcard.snac",
    );
  });

  dlJsonBtn.addEventListener("click", () => {
    if (state.busy || state.packing || !state.postcardPacket) return;
    const json = formatPostcardTelemetryJson({
      sourceLabel: state.sourceLabel,
      sourceAttribution: state.sourceAttribution,
      budget: state.budget,
      quality: state.quality,
      turnGate: state.turnResult,
      voiceprint: state.voiceprintEval,
      voiceprintSealHex: state.voiceprintDigest
        ? voiceprintDigestToHex(state.voiceprintDigest)
        : null,
      timingsMs: state.timingsMs,
      postcardHash: state.postcardHash,
      codes: state.displayCodes || state.rawCodes,
    });
    deliverBlobDownload(
      new Blob([json], { type: "application/json;charset=utf-8" }),
      "codec-radio-telemetry.json",
    );
  });

  dlCsvBtn.addEventListener("click", () => {
    if (state.busy || state.packing || !state.telemetryLog.length) return;
    const csv = formatPostcardTelemetryCsv(state.telemetryLog);
    deliverBlobDownload(
      new Blob([csv], { type: "text/csv;charset=utf-8" }),
      "codec-radio-session.csv",
    );
  });

  // ── 12. Progressive WebMCP Tool Registration (with AbortController cleanup) ──

  const webmcpAbort = typeof AbortController === "function" ? new AbortController() : null;
  const modelContext = typeof navigator !== "undefined" && navigator.modelContext?.registerTool
    ? navigator.modelContext
    : typeof document !== "undefined" && document.modelContext?.registerTool
    ? document.modelContext
    : null;

  if (modelContext) {
    const regOpts = webmcpAbort ? { signal: webmcpAbort.signal } : undefined;
    try {
      modelContext.registerTool(
        {
          name: "codec_radio_inspect_postcard",
          description:
            "Return the current Codec Radio ~1 kbps neural voice postcard byte budget, bitrate, Smart-Turn gate verdict, WeSpeaker voiceprint cosine, and shareable #p= URL.",
          inputSchema: { type: "object", properties: {} },
          execute: async () => ({
            sourceLabel: state.sourceLabel,
            readyStages: { ...state.ready },
            budget: state.budget,
            quality: state.quality,
            turnGate: state.turnResult,
            voiceprint: state.voiceprintEval,
            voiceprintSealHex: state.voiceprintDigest
              ? voiceprintDigestToHex(state.voiceprintDigest)
              : null,
            postcardHash: state.postcardHash,
            shareUrl: getFullShareUrl(state.postcardHash),
          }),
          annotations: { readOnlyHint: true },
        },
        regOpts,
      );
      modelContext.registerTool(
        {
          name: "codec_radio_select_preset",
          description:
            "Select one of the 4 curated licensed speech presets (jfk-complete, libri-complete, libri-mid, jfk-mid).",
          inputSchema: {
            type: "object",
            properties: {
              presetId: {
                type: "string",
                enum: CURATED_PRESETS.map((p) => p.id),
              },
            },
            required: ["presetId"],
          },
          execute: async ({ presetId }) => {
            await selectPreset(presetId, { autoRun: state.ready.snac });
            return { selected: state.presetId, durationSec: state.durationSec };
          },
        },
        regOpts,
      );
      modelContext.registerTool(
        {
          name: "codec_radio_set_ablation",
          description:
            "Toggle SNAC codebook tiers (L0 12Hz, L1 24Hz, L2 48Hz) and re-decode the current postcard locally.",
          inputSchema: {
            type: "object",
            properties: {
              l0: { type: "boolean" },
              l1: { type: "boolean" },
              l2: { type: "boolean" },
            },
            required: ["l0", "l1", "l2"],
          },
          execute: async ({ l0, l1, l2 }) => {
            const next = [
              Boolean(l0) && state.availableTiers[0],
              Boolean(l1) && state.availableTiers[1],
              Boolean(l2) && state.availableTiers[2],
            ];
            if (!next[0] && !next[1] && !next[2]) {
              throw new Error("At least one available codebook tier must remain enabled.");
            }
            writeTierCheckboxes(next);
            updateAblationPreview();
            if (state.ready.snac && (state.rawCodes || state.displayCodes)) {
              await runAblationRedecode();
            }
            return {
              activeTiers: [...state.activeTiers],
              availableTiers: [...state.availableTiers],
              budget: state.budget,
            };
          },
        },
        regOpts,
      );
      modelContext.registerTool(
        {
          name: "codec_radio_import_hash",
          description:
            "Decode and inspect a Codec Radio #p=... URL postcard hash locally in the browser.",
          inputSchema: {
            type: "object",
            properties: { hash: { type: "string" } },
            required: ["hash"],
          },
          execute: async ({ hash }) => {
            const parsed = parsePostcardHash(hash);
            if (!parsed.ok) throw new Error(parsed.error || "Invalid #p= postcard hash.");
            await hydrateIncomingPostcard(parsed.postcard, {
              sourceLabel: "WebMCP Imported Postcard",
              rawHash: `#p=${parsed.payload}`,
            });
            return {
              byteLength: parsed.postcard.byteLength,
              durationSec: parsed.postcard.durationSec,
            };
          },
        },
        regOpts,
      );
    } catch { /* progressive WebMCP enhancement */ }
  }

  // ── 13. Responsive Redraw, Theme Reactivity, Hash Routing & Teardown ──────

  const resizeObserver = typeof ResizeObserver === "function"
    ? new ResizeObserver(() => scheduleCanvasDraw())
    : null;
  resizeObserver?.observe(radioCanvas);
  if (spectrogramCanvas) resizeObserver?.observe(spectrogramCanvas);
  resizeObserver?.observe(packetStampCanvas);

  const darkMq = typeof window !== "undefined" && window.matchMedia
    ? window.matchMedia("(prefers-color-scheme: dark)")
    : null;
  const onSchemeChange = () => scheduleCanvasDraw();
  darkMq?.addEventListener?.("change", onSchemeChange);

  const onHashChange = () => {
    applyHashFromLocation({ fallbackToDefaultPreset: false });
  };
  window.addEventListener("hashchange", onHashChange);

  // Initial hydration: honor incoming `#p=...` URL immediately, otherwise load default curated speech clip
  applyHashFromLocation({ fallbackToDefaultPreset: true });
  syncControls();
  scheduleCanvasDraw();

  window.addEventListener("pagehide", () => {
    state.runSeq += 1;
    state.sourceLoadSeq += 1;
    stopMicVisualLoop();
    mic.abort();
    revokeAudio("orig");
    revokeAudio("recon");
    revokeAllDownloadUrls();
    cleanupInvokers();
    webmcpAbort?.abort?.();
    resizeObserver?.disconnect?.();
    darkMq?.removeEventListener?.("change", onSchemeChange);
    window.removeEventListener("hashchange", onHashChange);
    void clients.snac.dispose("Page hidden");
    void clients.turn.dispose("Page hidden");
    void clients.speaker.dispose("Page hidden");
  });
}
