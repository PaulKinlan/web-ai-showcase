// Front-end lifecycle-safe Web Worker clients, ledgered audio fetch/decode helpers, Web Audio
// playback engine, optional 5-second local microphone recorder, design-token Canvas 2D waveform &
// spectrogram renderers, and DOM-only rendering helpers for ResembleAI Chatterbox Turbo.
//
// Zero top-level DOM access so Node 22 unit tests can import worker clients & helpers cleanly.
// DOM-only node construction (no HTML string sinks), zero raw hex colors, strict FIFO worker queues, err.isDisposed = true.

import {
  ASR_SAMPLE_RATE,
  clamp,
  computeAudioStats,
  computeWaveformPeaks,
  formatTimecode,
  MAX_UPLOAD_BYTES,
  MOONSHINE_TINY_SIZE_MB,
  PARALINGUISTIC_TAGS,
  parseWavToMono,
  Q4F16_SIZE_MB,
  REFERENCE_CLIPS,
  resampleLinear,
  SAMPLE_RATE,
  sanitizePcm,
  SILERO_VAD_SIZE_MB,
  VAD_SAMPLE_RATE,
} from "./chatterbox-core.mjs";

export const CHATTERBOX_WORKER_URL = new URL("./worker.js", import.meta.url);
export const SILERO_VAD_WORKER_URL = new URL("../silero-vad/worker.js", import.meta.url);
export const MOONSHINE_TINY_WORKER_URL = new URL("../moonshine-tiny/worker.js", import.meta.url);

export function resolveReferenceClipUrl(clipOrRelPath) {
  const rel = typeof clipOrRelPath === "string" ? clipOrRelPath : clipOrRelPath?.relPath;
  if (!rel) throw new Error("Reference clip path is required.");
  return new URL(rel, import.meta.url);
}

function makeDisposeError(reason) {
  const err = new Error(reason);
  err.code = "DISPOSED";
  err.isDisposed = true;
  return err;
}

export function isDisposedError(err) {
  return Boolean(
    err && (err.isDisposed === true || err.code === "DISPOSED" || err.cancelledByEpoch === true),
  );
}

export function yieldToMain() {
  if (globalThis.scheduler && typeof globalThis.scheduler.yield === "function") {
    return globalThis.scheduler.yield();
  }
  return new Promise((resolve) => setTimeout(resolve, 0));
}

export async function probeWebGpuCapability() {
  if (typeof navigator === "undefined" || !("gpu" in navigator)) {
    return { supported: false, shaderF16: false, label: "No WebGPU API in this browser" };
  }
  try {
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) {
      return { supported: false, shaderF16: false, label: "No active GPU adapter (CPU-only mode)" };
    }
    const shaderF16 = Boolean(adapter.features?.has?.("shader-f16"));
    const info = adapter.info || {};
    const parts = [info.vendor, info.architecture].filter(Boolean);
    return {
      supported: true,
      shaderF16,
      label: parts.length ? parts.join(" / ") : "WebGPU Adapter Ready",
    };
  } catch {
    return { supported: false, shaderF16: false, label: "WebGPU adapter probe failed" };
  }
}

// ── Shared FIFO Worker Client Base ───────────────────────────────────────────

class FifoWorkerClient {
  constructor({ workerFactory = null, url, name, supportsDispose = true }) {
    this._workerFactory = workerFactory;
    this._url = url;
    this._name = name;
    this._supportsDispose = Boolean(supportsDispose);
    this.worker = null;
    this.ready = false;
    this.onProgress = null;
    this._loadId = 0;
    this._activeLoadId = null;
    this._loadWaiters = [];
    this._pending = new Map();
    this._queue = [];
    this._inFlight = null;
    this._id = 0;
  }

  _ensureWorker() {
    if (this.worker) return this.worker;
    const worker = this._workerFactory
      ? this._workerFactory(this._url)
      : new Worker(this._url, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err, { sendDispose: false });
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      e?.preventDefault?.();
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
    this._activeLoadId = null;
    const w = this.worker;
    this.worker = null;
    if (w) {
      if (sendDispose && this._supportsDispose) {
        try {
          w.postMessage({ type: "dispose" });
        } catch { /* ignore */ }
      }
      try {
        w.terminate();
      } catch { /* ignore */ }
    }

    const loadWaiters = this._loadWaiters;
    this._loadWaiters = [];
    for (const lw of loadWaiters) lw.reject(err);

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

  _settle(id, fn) {
    const job = this._pending.get(id);
    if (!job) return;
    this._pending.delete(id);
    if (this._inFlight === id) this._inFlight = null;
    fn(job);
    this._pumpQueue();
  }

  _resolveReady(info) {
    this.ready = true;
    this._activeLoadId = null;
    const waiters = this._loadWaiters;
    this._loadWaiters = [];
    for (const w of waiters) w.resolve(info);
    this._pumpQueue();
  }

  _handleError(msg) {
    if (
      msg.id == null &&
      msg.loadId != null &&
      this._activeLoadId != null &&
      msg.loadId !== this._activeLoadId
    ) {
      return;
    }
    const err = new Error(msg.message || `${this._name} worker error`);
    if (msg.id != null) {
      this._settle(msg.id, (job) => job.reject(err));
    } else if (!this.ready || this._loadWaiters.length > 0) {
      this._teardownWorker(err, { sendDispose: false });
    } else {
      const firstKey = this._pending.keys().next().value;
      if (firstKey != null) this._settle(firstKey, (job) => job.reject(err));
    }
  }

  load(onProgress, extra = {}) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) return Promise.resolve(this._info());
    const worker = this._ensureWorker();
    if (this._loadWaiters.length > 0) {
      return new Promise((resolve, reject) => {
        this._loadWaiters.push({ resolve, reject });
      });
    }
    const loadId = ++this._loadId;
    this._activeLoadId = loadId;
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      worker.postMessage({ type: "load", loadId, ...extra });
    });
  }

  _enqueue(payload, transfer = []) {
    return new Promise((resolve, reject) => {
      this._queue.push({ id: payload.id, payload, transfer, resolve, reject });
      this._pumpQueue();
    });
  }

  dispose(reason = `${this._name} disposed`) {
    this._teardownWorker(makeDisposeError(reason), { sendDispose: true });
  }
}

// ── ChatterboxEngine (./worker.js) ───────────────────────────────────────────

export class ChatterboxEngine extends FifoWorkerClient {
  constructor({ workerFactory = null } = {}) {
    super({
      workerFactory,
      url: CHATTERBOX_WORKER_URL,
      name: "Chatterbox Turbo",
      supportsDispose: true,
    });
    this.device = "webgpu";
    this.dtype = "q4f16";
    this.sizeMB = Q4F16_SIZE_MB;
    this.shaderF16 = false;
    this.adapterLabel = "WebGPU";
    this.sessions = [];
  }

  _info() {
    return {
      device: this.device,
      dtype: this.dtype,
      sizeMB: this.sizeMB,
      shaderF16: this.shaderF16,
      adapterLabel: this.adapterLabel,
      sessions: [...this.sessions],
    };
  }

  _onMessage(msg) {
    if (!msg) return;
    switch (msg.type) {
      case "progress":
        this.onProgress?.(msg.p);
        break;
      case "ready":
        if (msg.loadId != null && this._activeLoadId != null && msg.loadId !== this._activeLoadId) {
          break;
        }
        this.device = msg.device || "webgpu";
        this.dtype = msg.dtype || "q4f16";
        this.sizeMB = msg.sizeMB ?? Q4F16_SIZE_MB;
        this.shaderF16 = Boolean(msg.shaderF16);
        this.adapterLabel = msg.adapterLabel || "WebGPU";
        this.sessions = Array.isArray(msg.sessions) ? msg.sessions : [];
        this._resolveReady(this._info());
        break;
      case "speaker-encoded":
        if (msg.id == null) return;
        this._settle(msg.id, (job) => {
          job.resolve({
            encMs: Number(msg.encMs) || 0,
            cachedSpeaker: Boolean(msg.cachedSpeaker),
            refKey: String(msg.refKey || ""),
            speakerTensors: Array.isArray(msg.speakerTensors) ? msg.speakerTensors : [],
            device: msg.device || this.device,
            dtype: msg.dtype || this.dtype,
            adapterLabel: msg.adapterLabel || this.adapterLabel,
          });
        });
        break;
      case "speaker-cleared":
        if (msg.id == null) return;
        this._settle(msg.id, (job) => job.resolve({ cleared: true }));
        break;
      case "result":
        if (msg.id == null) return;
        this._settle(msg.id, (job) => {
          job.resolve({
            pcm: msg.pcm instanceof Float32Array ? msg.pcm : new Float32Array(msg.pcm || []),
            rate: Number(msg.rate) || SAMPLE_RATE,
            durSec: Number(msg.durSec) || 0,
            encMs: Number(msg.encMs) || 0,
            genMs: Number(msg.genMs) || 0,
            ms: Number(msg.ms) || 0,
            rtf: Number(msg.rtf) || 0,
            cachedSpeaker: Boolean(msg.cachedSpeaker),
            refKey: String(msg.refKey || ""),
            speakerTensors: Array.isArray(msg.speakerTensors) ? msg.speakerTensors : [],
            rms: Number(msg.rms) || 0,
            peak: Number(msg.peak) || 0,
            rmsDbfs: Number(msg.rmsDbfs),
            peakDbfs: Number(msg.peakDbfs),
            nan: Number(msg.nan) || 0,
            finite: Boolean(msg.finite),
            promptTokens: Number(msg.promptTokens) || 0,
            tokenPieces: Array.isArray(msg.tokenPieces) ? msg.tokenPieces : [],
            detectedTags: Array.isArray(msg.detectedTags) ? msg.detectedTags : [],
            samplingActive: Boolean(msg.samplingActive),
            temperature: Number(msg.temperature) || 0.78,
            topP: Number(msg.topP) || 0.92,
            repetitionPenalty: Number(msg.repetitionPenalty) || 1.2,
            maxNewTokens: Number(msg.maxNewTokens) || 260,
            device: msg.device || this.device,
            dtype: msg.dtype || this.dtype,
            sizeMB: msg.sizeMB ?? this.sizeMB,
            shaderF16: Boolean(msg.shaderF16 ?? this.shaderF16),
            adapterLabel: msg.adapterLabel || this.adapterLabel,
            sessions: Array.isArray(msg.sessions) ? msg.sessions : this.sessions,
          });
        });
        break;
      case "error":
        this._handleError(msg);
        break;
    }
  }

  encodeSpeaker({ refPcm24k, refKey = "", forceReencode = false } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Chatterbox Turbo is not initialised yet."));
    }
    if (!refPcm24k || !refPcm24k.length) {
      return Promise.reject(new Error("Reference speaker PCM (24 kHz mono) is required."));
    }
    const id = ++this._id;
    const copy = Float32Array.from(refPcm24k);
    return this._enqueue(
      {
        type: "encode-speaker",
        id,
        refPcm24k: copy,
        refKey: String(refKey || `ref-${copy.length}`),
        forceReencode: Boolean(forceReencode),
      },
      [copy.buffer],
    );
  }

  clearSpeakerCache() {
    if (!this.worker || !this.ready) return Promise.resolve({ cleared: false });
    const id = ++this._id;
    return this._enqueue({ type: "clear-speaker", id });
  }

  clone({
    text,
    refPcm24k,
    refKey = "",
    forceReencode = false,
    temperature = 0.78,
    topP = 0.92,
    repetitionPenalty = 1.2,
    maxNewTokens = 260,
    doSample = true,
  } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Chatterbox Turbo is not initialised yet."));
    }
    const clean = String(text ?? "").trim();
    if (!clean) {
      return Promise.reject(new Error("Enter text to synthesize before running Chatterbox Turbo."));
    }
    if (!refPcm24k || !refPcm24k.length) {
      return Promise.reject(new Error("Reference speaker audio (24 kHz mono PCM) is required."));
    }
    const id = ++this._id;
    const copy = Float32Array.from(refPcm24k);
    return this._enqueue(
      {
        type: "clone",
        id,
        text: clean,
        refPcm24k: copy,
        refKey: String(refKey || `ref-${copy.length}`),
        forceReencode: Boolean(forceReencode),
        temperature: Number(temperature),
        topP: Number(topP),
        repetitionPenalty: Number(repetitionPenalty),
        maxNewTokens: Math.trunc(Number(maxNewTokens) || 260),
        doSample: Boolean(doSample),
      },
      [copy.buffer],
    );
  }
}

// ── SileroVadStageClient (reuses ../silero-vad/worker.js) ────────────────────

export class SileroVadStageClient extends FifoWorkerClient {
  constructor({ workerFactory = null } = {}) {
    super({
      workerFactory,
      url: SILERO_VAD_WORKER_URL,
      name: "Silero VAD",
      supportsDispose: false,
    });
    this.device = "wasm (onnxruntime-web)";
    this.dtype = "fp32";
    this.sizeMB = SILERO_VAD_SIZE_MB;
  }

  _info() {
    return {
      device: this.device,
      dtype: this.dtype,
      sizeMB: this.sizeMB,
    };
  }

  _onMessage(msg) {
    if (!msg) return;
    switch (msg.type) {
      case "progress":
        this.onProgress?.(msg.p);
        break;
      case "ready":
        this.device = msg.device || "wasm (onnxruntime-web)";
        this._resolveReady(this._info());
        break;
      case "result":
        if (msg.id == null) return;
        this._settle(msg.id, (job) => {
          job.resolve({
            probs: msg.probs instanceof Float32Array ? msg.probs : new Float32Array(msg.probs || []),
            frameSec: Number(msg.frameSec) || 512 / VAD_SAMPLE_RATE,
            segments: Array.isArray(msg.segments) ? msg.segments : [],
            ms: Number(msg.ms) || 0,
            durationS: Number(msg.durationS) || 0,
            speechRatio: Number(msg.speechRatio) || 0,
            device: msg.device || this.device,
          });
        });
        break;
      case "error":
        this._handleError(msg);
        break;
    }
  }

  run(pcm16k, opts = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Silero VAD is not initialised yet."));
    }
    if (!pcm16k || !pcm16k.length) {
      return Promise.reject(new Error("16 kHz mono PCM audio is required for Silero VAD."));
    }
    const id = ++this._id;
    const copy = Float32Array.from(pcm16k);
    return this._enqueue(
      {
        type: "run",
        id,
        pcm: copy,
        opts: {
          threshold: clamp(Number(opts.threshold ?? 0.5), 0.1, 0.9),
          minSpeechMs: Number(opts.minSpeechMs ?? 250),
          minSilenceMs: Number(opts.minSilenceMs ?? 120),
          speechPadMs: Number(opts.speechPadMs ?? 40),
        },
      },
      [copy.buffer],
    );
  }
}

// ── MoonshineTinyStageClient (reuses ../moonshine-tiny/worker.js) ────────────

export class MoonshineTinyStageClient extends FifoWorkerClient {
  constructor({ workerFactory = null } = {}) {
    super({
      workerFactory,
      url: MOONSHINE_TINY_WORKER_URL,
      name: "Moonshine Tiny ASR",
      supportsDispose: true,
    });
    this.device = "wasm";
    this.dtype = "q8";
    this.sizeMB = MOONSHINE_TINY_SIZE_MB;
  }

  _info() {
    return {
      device: this.device,
      dtype: this.dtype,
      sizeMB: this.sizeMB,
    };
  }

  _onMessage(msg) {
    if (!msg) return;
    switch (msg.type) {
      case "progress":
        this.onProgress?.(msg.p);
        break;
      case "ready":
        this.device = msg.device || "wasm";
        this.dtype = msg.dtype || "q8";
        this.sizeMB = msg.sizeMB ?? MOONSHINE_TINY_SIZE_MB;
        this._resolveReady(this._info());
        break;
      case "result":
        if (msg.id == null) return;
        this._settle(msg.id, (job) => {
          job.resolve({
            text: String(msg.text || ""),
            ms: Number(msg.ms) || 0,
            tokens: msg.tokens ?? null,
            tokPerSec: msg.tokPerSec ?? null,
            audioSec: Number(msg.audioSec) || 0,
            sampleCount: Number(msg.sampleCount) || 0,
            rtf: Number(msg.rtf) || 0,
            speedup: Number(msg.speedup) || 0,
            nanCount: Number(msg.nanCount) || 0,
            device: msg.device || this.device,
            dtype: msg.dtype || this.dtype,
          });
        });
        break;
      case "error":
        this._handleError(msg);
        break;
    }
  }

  transcribe(pcm16k, { audioDur = null, numBeams = 1, maxNewTokens = 0 } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Moonshine Tiny ASR is not initialised yet."));
    }
    if (!pcm16k || !pcm16k.length) {
      return Promise.reject(new Error("16 kHz mono PCM audio is required for Moonshine Tiny."));
    }
    const id = ++this._id;
    const copy = Float32Array.from(pcm16k);
    const dur = Number(audioDur) > 0 ? Number(audioDur) : copy.length / ASR_SAMPLE_RATE;
    return this._enqueue(
      {
        type: "transcribe",
        id,
        audio: copy,
        audioDur: dur,
        numBeams,
        maxNewTokens,
      },
      [copy.buffer],
    );
  }
}

// ── Audio Fetch, Upload Decode, Microphone Capture & Playback ────────────────

const decodedClipCache = new Map();

export async function loadReferenceClipAudio(clipId) {
  const clip = REFERENCE_CLIPS.find((c) => c.id === clipId) || REFERENCE_CLIPS[0];
  if (decodedClipCache.has(clip.id)) {
    return decodedClipCache.get(clip.id);
  }
  const url = resolveReferenceClipUrl(clip);
  const resp = await fetch(url);
  if (!resp.ok) {
    throw new Error(`Failed to fetch ledgered reference clip (${resp.status}): ${clip.label}`);
  }
  const buf = await resp.arrayBuffer();
  const decoded24k = parseWavToMono(buf, SAMPLE_RATE);
  const pcm16k = resampleLinear(decoded24k.pcm, SAMPLE_RATE, VAD_SAMPLE_RATE);
  const record = {
    id: clip.id,
    label: clip.label,
    attribution: clip.attribution,
    pcm24k: decoded24k.pcm,
    pcm16k,
    durationSec: decoded24k.pcm.length / SAMPLE_RATE,
    defaultStartSec: clip.defaultStartSec,
    defaultEndSec: Math.min(clip.defaultEndSec, decoded24k.pcm.length / SAMPLE_RATE),
  };
  decodedClipCache.set(clip.id, record);
  return record;
}

const ALLOWED_AUDIO_EXT = /\.(wav|mp3|ogg|webm|flac|m4a|aac|opus)$/i;

export async function decodeUploadedAudioFile(file) {
  if (!file) throw new Error("No audio file provided.");
  const name = String(file.name || "uploaded-audio");
  const type = String(file.type || "");
  if (file.size > MAX_UPLOAD_BYTES) {
    throw new Error(`Audio file exceeds ${Math.round(MAX_UPLOAD_BYTES / 1e6)} MB limit (${name}).`);
  }
  const looksAudio = type.startsWith("audio/") || ALLOWED_AUDIO_EXT.test(name);
  if (!looksAudio) {
    throw new Error(`Unsupported file "${name}". Upload a WAV, MP3, OGG, WebM, FLAC, or M4A audio clip.`);
  }
  const buf = await file.arrayBuffer();
  try {
    const wav = parseWavToMono(buf, SAMPLE_RATE);
    if (wav.pcm.length < SAMPLE_RATE * 0.4) {
      throw new Error("Reference audio is too short (minimum 0.4 seconds).");
    }
    return {
      label: name,
      attribution: `Local file: ${name} (stays strictly on-device)`,
      pcm24k: wav.pcm,
      pcm16k: resampleLinear(wav.pcm, SAMPLE_RATE, VAD_SAMPLE_RATE),
      durationSec: wav.pcm.length / SAMPLE_RATE,
    };
  } catch (wavErr) {
    // Fall back to Web Audio AudioContext decoding for MP3/OGG/WebM/M4A/compressed WAV.
    const AudioCtx = globalThis.AudioContext || globalThis.webkitAudioContext;
    if (!AudioCtx) {
      throw new Error(`Could not decode "${name}": ${wavErr.message}`);
    }
    const ctx = new AudioCtx();
    try {
      const decoded = await ctx.decodeAudioData(buf.slice(0));
      const len = decoded.length;
      if (len < decoded.sampleRate * 0.4) {
        throw new Error("Reference audio is too short (minimum 0.4 seconds).");
      }
      const mono = new Float32Array(len);
      const chCount = decoded.numberOfChannels;
      for (let c = 0; c < chCount; c++) {
        const ch = decoded.getChannelData(c);
        for (let i = 0; i < len; i++) mono[i] += ch[i] / chCount;
      }
      const pcm24k = sanitizePcm(resampleLinear(mono, decoded.sampleRate, SAMPLE_RATE)).pcm;
      const pcm16k = sanitizePcm(resampleLinear(mono, decoded.sampleRate, VAD_SAMPLE_RATE)).pcm;
      return {
        label: name,
        attribution: `Local file: ${name} (stays strictly on-device)`,
        pcm24k,
        pcm16k,
        durationSec: pcm24k.length / SAMPLE_RATE,
      };
    } catch {
      throw new Error(`Could not decode "${name}" as audio. Upload a valid WAV, MP3, OGG, or M4A clip.`);
    } finally {
      try {
        await ctx.close();
      } catch { /* ignore */ }
    }
  }
}

export async function recordMicrophoneClip({ maxDurationSec = 5.0, onTick = null } = {}) {
  if (!navigator?.mediaDevices?.getUserMedia) {
    throw new Error("Microphone capture is unavailable in this browser context.");
  }
  const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  const AudioCtx = globalThis.AudioContext || globalThis.webkitAudioContext;
  const ctx = new AudioCtx();
  const chunks = [];
  let source = null;
  let processorNode = null;
  let timerId = null;
  const startedAt = performance.now();

  try {
    source = ctx.createMediaStreamSource(stream);
    processorNode = ctx.createScriptProcessor(4096, 1, 1);
    processorNode.onaudioprocess = (ev) => {
      const input = ev.inputBuffer.getChannelData(0);
      chunks.push(Float32Array.from(input));
      const elapsed = (performance.now() - startedAt) / 1000;
      onTick?.(Math.min(maxDurationSec, elapsed));
    };
    source.connect(processorNode);
    processorNode.connect(ctx.destination);

    await new Promise((resolve) => {
      timerId = setTimeout(resolve, Math.round(maxDurationSec * 1000));
    });

    const totalLen = chunks.reduce((acc, c) => acc + c.length, 0);
    if (totalLen < ctx.sampleRate * 0.4) {
      throw new Error("Microphone captured less than 0.4 s of audio.");
    }
    const merged = new Float32Array(totalLen);
    let off = 0;
    for (const c of chunks) {
      merged.set(c, off);
      off += c.length;
    }
    const pcm24k = sanitizePcm(resampleLinear(merged, ctx.sampleRate, SAMPLE_RATE)).pcm;
    const pcm16k = sanitizePcm(resampleLinear(merged, ctx.sampleRate, VAD_SAMPLE_RATE)).pcm;
    return {
      label: `Mic Capture (${(pcm24k.length / SAMPLE_RATE).toFixed(1)} s)`,
      attribution: "Local browser microphone recording (never uploaded)",
      pcm24k,
      pcm16k,
      durationSec: pcm24k.length / SAMPLE_RATE,
    };
  } finally {
    if (timerId) clearTimeout(timerId);
    try { processorNode?.disconnect(); } catch { /* ignore */ }
    try { source?.disconnect(); } catch { /* ignore */ }
    for (const track of stream.getTracks()) {
      try { track.stop(); } catch { /* ignore */ }
    }
    try { await ctx.close(); } catch { /* ignore */ }
  }
}

export class AudioPlaybackController {
  constructor() {
    this._ctx = null;
    this._source = null;
    this._raf = 0;
    this._playing = false;
  }

  isPlaying() {
    return this._playing;
  }

  stop() {
    if (this._raf) {
      cancelAnimationFrame(this._raf);
      this._raf = 0;
    }
    if (this._source) {
      try {
        this._source.onended = null;
        this._source.stop();
        this._source.disconnect();
      } catch { /* ignore */ }
      this._source = null;
    }
    this._playing = false;
  }

  async play(pcm, sampleRate = SAMPLE_RATE, { onProgress = null, onEnded = null } = {}) {
    this.stop();
    if (!pcm || !pcm.length) return;
    const AudioCtx = globalThis.AudioContext || globalThis.webkitAudioContext;
    if (!AudioCtx) throw new Error("Web Audio playback is unavailable in this browser.");
    if (!this._ctx || this._ctx.state === "closed") {
      this._ctx = new AudioCtx();
    }
    if (this._ctx.state === "suspended") {
      await this._ctx.resume();
    }
    const audioBuf = this._ctx.createBuffer(1, pcm.length, sampleRate);
    audioBuf.getChannelData(0).set(pcm);
    const src = this._ctx.createBufferSource();
    src.buffer = audioBuf;
    src.connect(this._ctx.destination);

    const startTime = this._ctx.currentTime;
    const duration = audioBuf.duration;
    this._source = src;
    this._playing = true;

    const tick = () => {
      if (!this._playing || this._source !== src) return;
      const elapsed = clamp(this._ctx.currentTime - startTime, 0, duration);
      onProgress?.(elapsed, duration);
      if (elapsed < duration) {
        this._raf = requestAnimationFrame(tick);
      }
    };
    this._raf = requestAnimationFrame(tick);

    src.onended = () => {
      if (this._source === src) {
        this.stop();
        onProgress?.(duration, duration);
        onEnded?.();
      }
    };
    src.start(0);
  }

  dispose() {
    this.stop();
    if (this._ctx) {
      try {
        this._ctx.close();
      } catch { /* ignore */ }
      this._ctx = null;
    }
  }
}

// ── Design-Token Canvas 2D Renderers (ZERO raw hex literals) ─────────────────

function readThemePalette() {
  const cs = getComputedStyle(document.documentElement);
  const pick = (name, fallback) => cs.getPropertyValue(name).trim() || fallback;
  return {
    bg: pick("--bg-secondary", "rgb(242 239 232)"),
    raised: pick("--bg-raised", "rgb(255 255 255)"),
    border: pick("--border", "rgb(226 221 211)"),
    color: pick("--color", "rgb(25 24 22)"),
    muted: pick("--muted", "rgb(87 83 78)"),
    accent: pick("--accent", "rgb(63 53 232)"),
    good: pick("--good", "rgb(21 108 50)"),
    warn: pick("--warn", "rgb(138 90 0)"),
    bad: pick("--bad", "rgb(180 35 24)"),
  };
}

function sizeCanvasHiDpi(canvas, cssHeight = 110) {
  const rect = canvas.getBoundingClientRect();
  const w = Math.max(260, Math.round(rect.width || canvas.width || 560));
  const h = Math.max(72, Math.round(cssHeight));
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}

export function drawWaveformCanvas(
  canvas,
  pcm,
  {
    height = 104,
    tone = "accent",
    playheadRatio = null,
    highlightWindow = null,
    durationSec = 0,
    emptyText = "Synthesize audio to render 24 kHz waveform",
  } = {},
) {
  if (!canvas) return;
  const pal = readThemePalette();
  const { ctx, w, h } = sizeCanvasHiDpi(canvas, height);

  ctx.fillStyle = pal.bg;
  ctx.fillRect(0, 0, w, h);

  // Center baseline
  ctx.strokeStyle = pal.border;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(0, h / 2);
  ctx.lineTo(w, h / 2);
  ctx.stroke();

  if (!pcm || !pcm.length) {
    ctx.fillStyle = pal.muted;
    ctx.font = "12px system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(emptyText, w / 2, h / 2);
    return;
  }

  if (highlightWindow && durationSec > 0) {
    const x0 = clamp(highlightWindow.startSec / durationSec, 0, 1) * w;
    const x1 = clamp(highlightWindow.endSec / durationSec, 0, 1) * w;
    ctx.save();
    ctx.globalAlpha = 0.14;
    ctx.fillStyle = pal.good;
    ctx.fillRect(x0, 0, Math.max(2, x1 - x0), h);
    ctx.restore();
    ctx.strokeStyle = pal.good;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(x0, 0);
    ctx.lineTo(x0, h);
    ctx.moveTo(x1, 0);
    ctx.lineTo(x1, h);
    ctx.stroke();
  }

  const buckets = Math.max(64, Math.min(240, Math.floor(w / 3)));
  const peaks = computeWaveformPeaks(pcm, buckets);
  const barW = w / buckets;
  const maxHalf = h * 0.44;
  ctx.fillStyle = pal[tone] || pal.accent;

  for (let i = 0; i < buckets; i++) {
    const amp = Math.max(0.03, peaks[i]) * maxHalf;
    const x = i * barW;
    ctx.fillRect(x + 0.5, h / 2 - amp, Math.max(1.2, barW - 1), amp * 2);
  }

  if (playheadRatio != null && Number.isFinite(playheadRatio)) {
    const px = clamp(playheadRatio, 0, 1) * w;
    ctx.strokeStyle = pal.bad;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(px, 0);
    ctx.lineTo(px, h);
    ctx.stroke();
  }
}

export function drawSpectrogramCanvas(
  canvas,
  spec,
  { height = 136, emptyText = "Log-magnitude STFT spectrogram (0–6 kHz) renders after synthesis" } = {},
) {
  if (!canvas) return;
  const pal = readThemePalette();
  const { ctx, w, h } = sizeCanvasHiDpi(canvas, height);

  ctx.fillStyle = pal.bg;
  ctx.fillRect(0, 0, w, h);

  if (!spec || !spec.frames || !spec.bins || !spec.data?.length) {
    ctx.fillStyle = pal.muted;
    ctx.font = "12px system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(emptyText, w / 2, h / 2);
    return;
  }

  const padBottom = 18;
  const plotH = h - padBottom;
  const cellW = w / spec.frames;
  const cellH = plotH / spec.bins;

  for (let f = 0; f < spec.frames; f++) {
    const base = f * spec.bins;
    const x = f * cellW;
    for (let b = 0; b < spec.bins; b++) {
      const v = spec.data[base + b];
      // Perceptually crisp magma-inspired RGB ramp computed numerically (zero raw hex)
      const r = Math.round(clamp(18 + v * 232, 0, 255));
      const g = Math.round(clamp(16 + Math.pow(v, 1.55) * 204, 0, 255));
      const bl = Math.round(clamp(46 + Math.sin(v * Math.PI) * 155 + v * 48, 0, 255));
      ctx.fillStyle = `rgb(${r} ${g} ${bl})`;
      const y = plotH - (b + 1) * cellH;
      ctx.fillRect(x, y, Math.ceil(cellW + 0.5), Math.ceil(cellH + 0.5));
    }
  }

  // Frequency footer bar
  ctx.fillStyle = pal.bg;
  ctx.fillRect(0, plotH, w, padBottom);
  ctx.fillStyle = pal.muted;
  ctx.font = "11px ui-monospace, monospace";
  ctx.textBaseline = "middle";
  ctx.textAlign = "left";
  ctx.fillText("0 Hz", 6, plotH + padBottom / 2);
  ctx.textAlign = "center";
  ctx.fillText(`Centroid ${spec.centroidHz} Hz`, w / 2, plotH + padBottom / 2);
  ctx.textAlign = "right";
  ctx.fillText(`${(spec.maxDisplayedHz / 1000).toFixed(1)} kHz`, w - 6, plotH + padBottom / 2);
}

export function drawVadWaveformCanvas(
  canvas,
  pcm,
  probs,
  trimWindow,
  durationSec,
  { height = 116 } = {},
) {
  if (!canvas) return;
  const pal = readThemePalette();
  const { ctx, w, h } = sizeCanvasHiDpi(canvas, height);

  ctx.fillStyle = pal.bg;
  ctx.fillRect(0, 0, w, h);

  if (!pcm || !pcm.length) return;

  // Draw active VAD trim window shade first
  if (trimWindow && durationSec > 0) {
    const x0 = clamp(trimWindow.startSec / durationSec, 0, 1) * w;
    const x1 = clamp(trimWindow.endSec / durationSec, 0, 1) * w;
    ctx.save();
    ctx.globalAlpha = 0.16;
    ctx.fillStyle = pal.good;
    ctx.fillRect(x0, 0, Math.max(2, x1 - x0), h);
    ctx.restore();
  }

  // Waveform bars
  const buckets = Math.max(64, Math.min(220, Math.floor(w / 3)));
  const peaks = computeWaveformPeaks(pcm, buckets);
  const barW = w / buckets;
  const maxHalf = h * 0.36;
  ctx.fillStyle = pal.accent;
  for (let i = 0; i < buckets; i++) {
    const amp = Math.max(0.025, peaks[i]) * maxHalf;
    ctx.fillRect(i * barW + 0.5, h * 0.56 - amp, Math.max(1.2, barW - 1), amp * 2);
  }

  // Silero VAD probability curve overlay across top-to-bottom
  if (probs && probs.length) {
    ctx.strokeStyle = pal.good;
    ctx.lineWidth = 2;
    ctx.beginPath();
    for (let i = 0; i < probs.length; i++) {
      const x = (i / Math.max(1, probs.length - 1)) * w;
      const y = h - 10 - clamp(probs[i], 0, 1) * (h - 20);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
  }

  // Trim boundary lines
  if (trimWindow && durationSec > 0) {
    const x0 = clamp(trimWindow.startSec / durationSec, 0, 1) * w;
    const x1 = clamp(trimWindow.endSec / durationSec, 0, 1) * w;
    ctx.strokeStyle = pal.good;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(x0, 0);
    ctx.lineTo(x0, h);
    ctx.moveTo(x1, 0);
    ctx.lineTo(x1, h);
    ctx.stroke();
  }
}

export function drawStitchedTimelineCanvas(
  canvas,
  stitched,
  { height = 112, playheadSec = null } = {},
) {
  if (!canvas) return;
  const pal = readThemePalette();
  const { ctx, w, h } = sizeCanvasHiDpi(canvas, height);

  ctx.fillStyle = pal.bg;
  ctx.fillRect(0, 0, w, h);

  if (!stitched || !stitched.pcm?.length || !(stitched.durationSec > 0)) {
    ctx.fillStyle = pal.muted;
    ctx.font = "12px system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText("Render 1 or more script lines to populate the 24 kHz stitched timeline", w / 2, h / 2);
    return;
  }

  const dur = stitched.durationSec;
  for (let i = 0; i < stitched.segments.length; i++) {
    const seg = stitched.segments[i];
    const x0 = (seg.startSec / dur) * w;
    const x1 = (seg.endSec / dur) * w;
    ctx.save();
    ctx.globalAlpha = i % 2 === 0 ? 0.14 : 0.08;
    ctx.fillStyle = i % 2 === 0 ? pal.accent : pal.good;
    ctx.fillRect(x0, 0, Math.max(2, x1 - x0), h);
    ctx.restore();
    ctx.fillStyle = pal.muted;
    ctx.font = "10px ui-monospace, monospace";
    ctx.textBaseline = "top";
    ctx.textAlign = "left";
    if (x1 - x0 > 34) {
      ctx.fillText(`#${seg.index} ${seg.speaker}`, x0 + 4, 4);
    }
  }

  const buckets = Math.max(80, Math.min(260, Math.floor(w / 3)));
  const peaks = computeWaveformPeaks(stitched.pcm, buckets);
  const barW = w / buckets;
  const maxHalf = h * 0.36;
  ctx.fillStyle = pal.accent;
  for (let i = 0; i < buckets; i++) {
    const amp = Math.max(0.02, peaks[i]) * maxHalf;
    ctx.fillRect(i * barW + 0.5, h * 0.56 - amp, Math.max(1.2, barW - 1), amp * 2);
  }

  if (playheadSec != null && Number.isFinite(playheadSec)) {
    const px = clamp(playheadSec / dur, 0, 1) * w;
    ctx.strokeStyle = pal.bad;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(px, 0);
    ctx.lineTo(px, h);
    ctx.stroke();
  }
}

// ── DOM-Only Helpers (safe node construction only) ───────────────────────────

export function renderMetricBars(container, items) {
  if (!container) return;
  const frag = document.createDocumentFragment();
  for (const item of items || []) {
    const row = document.createElement("div");
    row.className = "cb-bar-row";

    const head = document.createElement("div");
    head.className = "cb-bar-head";
    const lbl = document.createElement("span");
    lbl.textContent = String(item.label ?? "");
    const val = document.createElement("strong");
    val.textContent = String(item.valueText ?? "");
    head.append(lbl, val);

    const track = document.createElement("div");
    track.className = "cb-bar-track";
    const fill = document.createElement("div");
    fill.className = `cb-bar-fill${item.tone ? ` is-${item.tone}` : ""}`;
    fill.style.inlineSize = `${Math.round(clamp(item.ratio ?? 0, 0, 1) * 100)}%`;
    track.append(fill);

    row.append(head, track);
    frag.append(row);
  }
  container.replaceChildren(frag);
}

export function renderTokenPieces(container, pieces) {
  if (!container) return;
  const frag = document.createDocumentFragment();
  if (!pieces || !pieces.length) {
    const empty = document.createElement("span");
    empty.className = "muted";
    empty.textContent = "Run synthesis to inspect exact GPT-2 BPE & paralinguistic token IDs.";
    frag.append(empty);
    container.replaceChildren(frag);
    return;
  }
  for (const p of pieces) {
    const chip = document.createElement("span");
    chip.className = p.isParalinguistic ? "cb-tok cb-tok-special" : "cb-tok";
    const txt = document.createElement("span");
    txt.textContent = p.text || "·";
    const idEl = document.createElement("code");
    idEl.textContent = String(p.id);
    chip.append(txt, idEl);
    frag.append(chip);
  }
  container.replaceChildren(frag);
}

export function renderParalinguisticChips(container, onInsert) {
  if (!container) return;
  const frag = document.createDocumentFragment();
  for (const item of PARALINGUISTIC_TAGS) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "cb-tag-chip";
    btn.dataset.tag = item.tag;
    btn.setAttribute("aria-label", `Insert paralinguistic tag ${item.tag}`);
    btn.textContent = item.tag;
    btn.addEventListener("click", () => onInsert?.(item.tag));
    frag.append(btn);
  }
  container.replaceChildren(frag);
}

export function renderWordDiff(container, alignment) {
  if (!container) return;
  const frag = document.createDocumentFragment();
  if (!alignment || !alignment.length) {
    const p = document.createElement("span");
    p.className = "muted";
    p.textContent = "Run Stage 3 (Moonshine Tiny ASR) to inspect word-by-word WER alignment.";
    frag.append(p);
    container.replaceChildren(frag);
    return;
  }
  for (const step of alignment) {
    const span = document.createElement("span");
    span.className = `cb-diff-tok is-${step.op}`;
    if (step.op === "match") {
      span.textContent = step.ref;
    } else if (step.op === "sub") {
      span.textContent = `${step.ref} → ${step.hyp}`;
    } else if (step.op === "del") {
      span.textContent = `−${step.ref}`;
    } else {
      span.textContent = `+${step.hyp}`;
    }
    frag.append(span);
  }
  container.replaceChildren(frag);
}

export function wireAudioDropZone({ dropZone, fileInput, onFile, onReject, isLocked = () => false }) {
  if (fileInput) {
    fileInput.addEventListener("change", () => {
      const f = fileInput.files?.[0];
      fileInput.value = "";
      if (!f) return;
      if (isLocked()) {
        onReject?.("Wait for the active synthesis pass to finish before uploading.", { locked: true });
        return;
      }
      onFile?.(f);
    });
  }
  if (!dropZone) return;
  const stop = (e) => {
    e.preventDefault();
    e.stopPropagation();
  };
  dropZone.addEventListener("dragenter", (e) => {
    stop(e);
    if (!isLocked()) dropZone.classList.add("is-dragover");
  });
  dropZone.addEventListener("dragover", (e) => {
    stop(e);
    if (!isLocked()) dropZone.classList.add("is-dragover");
  });
  dropZone.addEventListener("dragleave", (e) => {
    stop(e);
    if (!dropZone.contains(e.relatedTarget)) dropZone.classList.remove("is-dragover");
  });
  dropZone.addEventListener("drop", (e) => {
    stop(e);
    dropZone.classList.remove("is-dragover");
    if (isLocked()) {
      onReject?.("Wait for the active synthesis pass to finish before dropping audio.", { locked: true });
      return;
    }
    const f = e.dataTransfer?.files?.[0];
    if (!f) return;
    onFile?.(f);
  });
}

const pendingBlobUrls = new Set();

export function triggerBlobDownload(blob, filename) {
  const url = URL.createObjectURL(blob);
  pendingBlobUrls.add(url);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.rel = "noopener";
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => {
    if (pendingBlobUrls.has(url)) {
      pendingBlobUrls.delete(url);
      try {
        URL.revokeObjectURL(url);
      } catch { /* ignore */ }
    }
  }, 60_000);
}

export function revokePendingDownloads() {
  for (const url of pendingBlobUrls) {
    try {
      URL.revokeObjectURL(url);
    } catch { /* ignore */ }
  }
  pendingBlobUrls.clear();
}

export function describeAudioSummary(pcm, rate = SAMPLE_RATE) {
  const st = computeAudioStats(pcm, rate);
  return `${formatTimecode(st.durationSec)} · ${st.sampleCount.toLocaleString()} samples @ ${(rate / 1000).toFixed(0)} kHz · RMS ${st.rmsDbfs} dBFS · ${st.nan} NaN`;
}
