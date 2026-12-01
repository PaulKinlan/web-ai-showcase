// Front-end lifecycle-safe Web Worker clients, audio/mic helpers, pure-DOM builders,
// and theme-aware Canvas 2D renderers for models/pipecat-backchannel-detector/.
//
// Invariants:
//   - Strict outbound FIFO serialization (<= 1 in-flight op per worker) on both clients.
//   - Worker-identity guards so late messages from terminated workers never corrupt state.
//   - Fatal "error" / "messageerror" and load-phase error teardown so Retry spawns a clean worker.
//   - Immediate-reject dispose() tagged with err.isDisposed = true so Release never flashes .status.err.
//   - Pure DOM rendering (createTextNode / replaceChildren), zero raw hex colors, tracked ObjectURL revocation.

import {
  buildDurationSliceClip,
  clamp,
  computeWaveformBins,
  encodeMonoWav,
  generateBackchannelProbe,
  generateQuietPause,
  INTENT_CLASSES,
  MAX_CLIP_DURATION_SEC,
  MAX_UPLOAD_BYTES,
  MODEL_DTYPE,
  MODEL_SIZE_MB,
  parseWavToMono16k,
  resampleLinear,
  SAMPLE_RATE,
  SILERO_DTYPE,
  SILERO_SIZE_MB,
  sliceRangeSec,
  VAP_HORIZONS,
} from "./bc-core.mjs";

const BC_WORKER_URL = new URL("./worker.js", import.meta.url);
const SILERO_VAD_WORKER_URL = new URL("../silero-vad/worker.js", import.meta.url);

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

// ── 1. Pipecat Backchannel Detector Worker Client ─────────────────────────────

export class BackchannelEngine {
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
  }

  _ensureWorker() {
    if (this.worker) return this.worker;
    const worker = this._workerFactory
      ? this._workerFactory(BC_WORKER_URL)
      : new Worker(BC_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "Pipecat Backchannel worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("Pipecat Backchannel worker sent an unreadable message"));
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
      this.device = msg.device || "wasm (onnxruntime-web)";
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
      const err = new Error(msg.message || "Pipecat Backchannel worker error");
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

  /** Coalesced load() for pipecat-ai/backchannel-detector (3.87 MB fp32 ORT WASM). */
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

  /** Run streaming 40 ms backchannel / floor-interruption analysis in strict FIFO order. */
  analyze(pcm, opts = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Pipecat Backchannel Detector is not initialised yet."));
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
  dispose(reason = "Pipecat Backchannel Detector released from memory") {
    this._teardownWorker(makeDisposedError(reason), { sendDispose: true });
  }
}

// ── 2. Reused Silero VAD v5 Stage 1 Worker Client (Multi-Model) ───────────────

/**
 * Lifecycle-safe FIFO Stage 1 client reusing ../silero-vad/worker.js
 * (onnx-community/silero-vad, 2.24 MB fp32 ORT WASM, MIT) with zero weight duplication.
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
        if (!Number.isFinite(probs[i])) nanCount++;
      }
      job.resolve({
        probs,
        frameSec: msg.frameSec ?? 512 / SAMPLE_RATE,
        segments: Array.isArray(msg.segments) ? msg.segments : [],
        ms: msg.ms ?? 0,
        durationS: msg.durationS ?? 0,
        speechRatio: msg.speechRatio ?? 0,
        nanCount,
        device: msg.device || this.device,
      });
      this._pumpQueue();
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "Silero VAD Stage 1 worker error");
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

  /** Coalesced load() for onnx-community/silero-vad via ../silero-vad/worker.js. */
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

  /** Detect speech segments via Silero VAD v5 in strict FIFO order. */
  detect(pcm, opts = { threshold: 0.45, minSpeechMs: 180, minSilenceMs: 120, speechPadMs: 40 }) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Silero VAD Stage 1 model is not initialised yet."));
    }
    const id = ++this._id;
    const copy = pcm instanceof Float32Array ? pcm.slice() : Float32Array.from(pcm || []);
    const payload = { type: "run", id, pcm: copy, opts };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, transfer: [copy.buffer], resolve, reject });
      this._pumpQueue();
    });
  }

  /** ../silero-vad/worker.js has no dispose message; terminate() releases WASM memory cleanly. */
  dispose(reason = "Silero VAD Stage 1 released from memory") {
    this._teardownWorker(makeDisposedError(reason));
  }
}

// ── 3. Audio Decoding, Preset Fetching, Drop Zone & Live Mic Recorder ─────────

const rawWavCache = new Map();

export async function fetchRawWavPcm(url) {
  if (rawWavCache.has(url)) return rawWavCache.get(url).slice();
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Audio fixture fetch failed (HTTP ${res.status}).`);
  const buf = await res.arrayBuffer();
  const pcm = parseWavToMono16k(buf);
  rawWavCache.set(url, pcm);
  return pcm.slice();
}

export async function fetchPresetPcm(preset) {
  if (!preset) throw new Error("Unknown preset clip.");
  if (preset.kind === "synth-ack") {
    return generateBackchannelProbe();
  }
  if (preset.kind === "synth-silence") {
    return generateQuietPause();
  }
  if (!preset.url) throw new Error(`Preset "${preset.id}" has no audio source.`);
  const raw = await fetchRawWavPcm(preset.url);
  if (preset.kind === "slice-wav") {
    if (preset.leadSilenceSec > 0 || preset.tailSilenceSec > 0) {
      return buildDurationSliceClip(raw, {
        durationMs: Math.round((preset.speechDurationSec || 0.35) * 1000),
        speechOffsetSec: preset.speechOffsetSec || 0,
        leadSilenceSec: preset.leadSilenceSec || 0,
        tailSilenceSec: preset.tailSilenceSec || 0,
      });
    }
    return sliceRangeSec(
      raw,
      preset.speechOffsetSec || 0,
      preset.speechDurationSec != null ? (preset.speechOffsetSec || 0) + preset.speechDurationSec : null,
      SAMPLE_RATE,
    );
  }
  return raw;
}

export async function decodeAudioToMono16k(fileOrBlob) {
  if (!fileOrBlob) throw new Error("Choose an audio file to decode.");
  if (typeof fileOrBlob.size === "number" && fileOrBlob.size > MAX_UPLOAD_BYTES) {
    throw new Error(
      `File exceeds ${(MAX_UPLOAD_BYTES / (1024 * 1024)).toFixed(0)} MB safety limit.`,
    );
  }
  const ab = await fileOrBlob.arrayBuffer();
  if (ab.byteLength < 12) {
    throw new Error("Unsupported or empty file — upload a valid WAV, MP3, OGG, or WebM audio clip.");
  }
  const hdr = new Uint8Array(ab, 0, 12);
  const riff = String.fromCharCode(hdr[0], hdr[1], hdr[2], hdr[3]);
  const wave = String.fromCharCode(hdr[8], hdr[9], hdr[10], hdr[11]);
  if (riff === "RIFF" && wave === "WAVE") {
    const pcm = parseWavToMono16k(ab);
    const maxSamples = Math.round(MAX_CLIP_DURATION_SEC * SAMPLE_RATE);
    return pcm.length > maxSamples ? pcm.slice(0, maxSamples) : pcm;
  }

  const AudioCtx = window.AudioContext || window.webkitAudioContext;
  if (!AudioCtx) {
    throw new Error("Web Audio API unavailable; upload an uncompressed PCM WAV file.");
  }
  const ctx = new AudioCtx();
  try {
    const decoded = await ctx.decodeAudioData(ab.slice(0));
    const maxSec = Math.min(decoded.duration || 0, MAX_CLIP_DURATION_SEC);
    if (maxSec <= 0) throw new Error("Audio file decoded to 0 seconds.");
    const OfflineCtx = window.OfflineAudioContext || window.webkitOfflineAudioContext;
    if (OfflineCtx) {
      const targetFrames = Math.max(1, Math.ceil(maxSec * SAMPLE_RATE));
      const offline = new OfflineCtx(1, targetFrames, SAMPLE_RATE);
      const src = offline.createBufferSource();
      src.buffer = decoded;
      src.connect(offline.destination);
      src.start(0);
      const rendered = await offline.startRendering();
      return rendered.getChannelData(0).slice();
    }
    const nCh = Math.max(1, decoded.numberOfChannels || 1);
    const len = Math.min(decoded.length, Math.ceil(maxSec * decoded.sampleRate));
    const mono = new Float32Array(len);
    for (let ch = 0; ch < nCh; ch++) {
      const data = decoded.getChannelData(ch);
      for (let i = 0; i < len; i++) mono[i] += data[i] / nCh;
    }
    return resampleLinear(mono, decoded.sampleRate, SAMPLE_RATE);
  } catch (err) {
    throw new Error(
      `Unsupported or corrupted audio file (${err?.message || "decodeAudioData failed"}). Upload WAV, MP3, OGG, FLAC, or WebM audio.`,
    );
  } finally {
    try {
      await ctx.close();
    } catch {
      // Ignore close errors.
    }
  }
}

export function bindDropZone(zoneEl, onFiles) {
  if (!zoneEl) return () => {};
  let depth = 0;
  const onDragEnter = (e) => {
    e.preventDefault();
    depth += 1;
    zoneEl.classList.add("is-drag");
  };
  const onDragOver = (e) => {
    e.preventDefault();
    if (e.dataTransfer) e.dataTransfer.dropEffect = "copy";
    zoneEl.classList.add("is-drag");
  };
  const onDragLeave = (e) => {
    e.preventDefault();
    depth = Math.max(0, depth - 1);
    if (depth === 0) zoneEl.classList.remove("is-drag");
  };
  const onDrop = (e) => {
    e.preventDefault();
    depth = 0;
    zoneEl.classList.remove("is-drag");
    const files = e.dataTransfer?.files;
    if (files && files.length > 0) onFiles(files);
  };
  zoneEl.addEventListener("dragenter", onDragEnter);
  zoneEl.addEventListener("dragover", onDragOver);
  zoneEl.addEventListener("dragleave", onDragLeave);
  zoneEl.addEventListener("drop", onDrop);
  return () => {
    zoneEl.removeEventListener("dragenter", onDragEnter);
    zoneEl.removeEventListener("dragover", onDragOver);
    zoneEl.removeEventListener("dragleave", onDragLeave);
    zoneEl.removeEventListener("drop", onDrop);
  };
}

export function createMicRecorder({
  maxDurationSec = 10,
  mediaDevices = null,
  MediaRecorderCtor = null,
  decodeAudio = null,
} = {}) {
  let stream = null;
  let recorder = null;
  let chunks = [];
  let timer = null;
  let tickTimer = null;
  let startedAt = 0;
  let recording = false;
  let pending = false;
  let aborted = false;

  const stopTracks = (s) => {
    for (const t of s?.getTracks?.() || []) {
      try {
        t.stop();
      } catch {
        // Ignore stopped tracks.
      }
    }
  };

  const clearTimers = () => {
    if (timer) clearTimeout(timer);
    if (tickTimer) clearInterval(tickTimer);
    timer = null;
    tickTimer = null;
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
      if (!md?.getUserMedia || !MRCtor) {
        throw new Error("Live microphone capture is not supported in this browser.");
      }
      aborted = false;
      pending = true;
      try {
        const s = await md.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true } });
        if (aborted) {
          stopTracks(s);
          pending = false;
          return false;
        }
        stream = s;
        chunks = [];
        const mr = new MRCtor(s);
        recorder = mr;
        recording = true;
        pending = false;
        startedAt = performance.now();

        mr.addEventListener("dataavailable", (ev) => {
          if (ev?.data && ev.data.size > 0) chunks.push(ev.data);
        });

        mr.addEventListener("stop", async () => {
          clearTimers();
          recording = false;
          const activeStream = stream;
          stream = null;
          recorder = null;
          stopTracks(activeStream);
          if (aborted) {
            pending = false;
            return;
          }
          if (!chunks.length) {
            pending = false;
            onFinish?.(null);
            return;
          }
          pending = true;
          try {
            const blob = new Blob(chunks, { type: mr.mimeType || "audio/webm" });
            const dec = decodeAudio || decodeAudioToMono16k;
            const pcm = await dec(blob);
            pending = false;
            if (!aborted) onFinish?.(pcm);
          } catch (err) {
            pending = false;
            if (!aborted) onError?.(err);
          }
        });

        mr.start();
        tickTimer = setInterval(() => {
          const sec = (performance.now() - startedAt) / 1000;
          onTick?.(sec, maxDurationSec);
        }, 120);
        timer = setTimeout(() => {
          if (recorder && recorder.state === "recording") recorder.stop();
        }, maxDurationSec * 1000);
        return true;
      } catch (err) {
        pending = false;
        recording = false;
        stopTracks(stream);
        stream = null;
        recorder = null;
        throw err;
      }
    },
    async stop() {
      clearTimers();
      if (recorder && recorder.state === "recording") {
        recorder.stop();
      } else {
        recording = false;
        stopTracks(stream);
        stream = null;
      }
      return null;
    },
    abort() {
      aborted = true;
      clearTimers();
      recording = false;
      pending = false;
      if (recorder && recorder.state === "recording") {
        try {
          recorder.stop();
        } catch {
          // Ignore stop errors during abort.
        }
      }
      stopTracks(stream);
      stream = null;
      recorder = null;
    },
  };
}

const activeAudioUrls = new Set();
const activeDownloadUrls = new Set();

export function pcmToWavUrl(pcm, sampleRate = SAMPLE_RATE) {
  const wav = encodeMonoWav(pcm, sampleRate);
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
    // Ignore revoke errors.
  }
}

export function triggerBlobDownload(filename, content, mimeType = "text/plain;charset=utf-8") {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  activeDownloadUrls.add(url);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.style.display = "none";
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => {
    activeDownloadUrls.delete(url);
    try {
      URL.revokeObjectURL(url);
    } catch {
      // Ignore cleanup errors.
    }
  }, 4000);
}

export function revokePendingDownloads() {
  for (const url of [...activeDownloadUrls]) {
    activeDownloadUrls.delete(url);
    try {
      URL.revokeObjectURL(url);
    } catch {
      // Ignore cleanup errors.
    }
  }
  for (const url of [...activeAudioUrls]) {
    activeAudioUrls.delete(url);
    try {
      URL.revokeObjectURL(url);
    } catch {
      // Ignore cleanup errors.
    }
  }
}

// ── 4. Pure-DOM Builders (createTextNode / replaceChildren only) ─────────────

export function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(props || {})) {
    if (v == null) continue;
    if (k === "className") node.className = v;
    else if (k === "textContent") node.textContent = v;
    else if (k === "dataset") {
      for (const [dk, dv] of Object.entries(v)) node.dataset[dk] = String(dv);
    } else if (k.startsWith("aria-") || k === "role" || k === "scope" || k === "type" || k === "title" || k === "href" || k === "colSpan") {
      if (k === "colSpan") node.colSpan = v;
      else node.setAttribute(k, String(v));
    } else if (k in node) {
      node[k] = v;
    } else {
      node.setAttribute(k, String(v));
    }
  }
  for (const ch of children) {
    if (ch == null || ch === false) continue;
    node.append(typeof ch === "string" || typeof ch === "number" ? document.createTextNode(String(ch)) : ch);
  }
  return node;
}

export function renderIntentBars(container, classSummary, { emptyText = "Run analysis to inspect all 5 intent heads." } = {}) {
  if (!container) return;
  if (!Array.isArray(classSummary) || classSummary.length === 0) {
    container.replaceChildren(el("p", { className: "muted", textContent: emptyText }));
    return;
  }
  const frag = document.createDocumentFragment();
  for (const cls of classSummary) {
    const pct = clamp((cls.peakProb ?? 0) * 100, 0, 100);
    const fillTone =
      cls.group === "barge-in" ? "is-bad" : cls.group === "backchannel" ? "is-good" : "is-muted";
    const fill = el("span", { className: `bc-bar-fill ${fillTone}` });
    fill.style.width = `${pct.toFixed(1)}%`;
    const row = el(
      "div",
      { className: "bc-bar-row" },
      el(
        "div",
        { className: "bc-bar-head" },
        el("span", { className: "bc-bar-name" }, el("strong", { textContent: cls.label }), ` (${cls.key})`),
        el(
          "span",
          { className: "mono muted" },
          `peak ${pct.toFixed(1)}% · active mean ${(cls.meanActiveProb * 100).toFixed(1)}%`,
        ),
      ),
      el("div", { className: "bc-bar-track" }, fill),
    );
    frag.append(row);
  }
  container.replaceChildren(frag);
}

export function renderLogitTable(tbody, classSummary) {
  if (!tbody) return;
  if (!Array.isArray(classSummary) || classSummary.length === 0) {
    tbody.replaceChildren(
      el("tr", {}, el("td", { colSpan: 5, className: "muted", textContent: "Run inference to inspect raw head probabilities and log-odds logits." })),
    );
    return;
  }
  const frag = document.createDocumentFragment();
  for (const cls of classSummary) {
    const sign = cls.logOddsPeak >= 0 ? "+" : "";
    const activeSign = cls.logOddsActive >= 0 ? "+" : "";
    frag.append(
      el(
        "tr",
        {},
        el("th", { scope: "row" }, el("code", { textContent: cls.key }), ` · ${cls.label}`),
        el("td", { className: "mono", textContent: cls.group }),
        el("td", { className: "mono", textContent: `${(cls.peakProb * 100).toFixed(2)}%` }),
        el("td", { className: "mono", textContent: `${sign}${cls.logOddsPeak.toFixed(3)}` }),
        el("td", { className: "mono", textContent: `${activeSign}${cls.logOddsActive.toFixed(3)}` }),
      ),
    );
  }
  tbody.replaceChildren(frag);
}

export function renderVapGrid(container, vapMean) {
  if (!container) return;
  const vals = Array.isArray(vapMean) && vapMean.length === 8 ? vapMean : new Array(8).fill(0);
  const frag = document.createDocumentFragment();
  for (const h of VAP_HORIZONS) {
    const val = Number.isFinite(vals[h.index]) ? vals[h.index] : 0;
    const pct = clamp(val * 100, 0, 100);
    const fill = el("span", {
      className: `bc-bar-fill ${h.speaker === "user" ? "is-accent" : "is-good"}`,
    });
    fill.style.width = `${pct.toFixed(1)}%`;
    frag.append(
      el(
        "div",
        { className: "bc-vap-cell" },
        el("div", { className: "bc-vap-top" }, el("span", { textContent: h.label }), el("strong", { className: "mono", textContent: `${pct.toFixed(1)}%` })),
        el("div", { className: "bc-bar-track" }, fill),
      ),
    );
  }
  container.replaceChildren(frag);
}

// ── 5. Theme-Aware Canvas 2D Renderers (ZERO Raw Hex Colors) ──────────────────

function readThemeTokens() {
  const cs = getComputedStyle(document.documentElement);
  const pick = (name, fallback = "currentColor") => cs.getPropertyValue(name).trim() || fallback;
  return {
    bg: pick("--bg-raised"),
    bgSubtle: pick("--bg-secondary"),
    ink: pick("--color"),
    muted: pick("--muted"),
    border: pick("--border"),
    borderStrong: pick("--border-strong"),
    accent: pick("--accent"),
    good: pick("--good"),
    bad: pick("--bad"),
    warn: pick("--warn"),
    fontMono: pick("--font-mono") || "monospace",
    fontBody: pick("--font-body") || "sans-serif",
  };
}

/**
 * Draw waveform + overlaid p(Floor Barge-In), p(Backchannel), VAD probability curves
 * + decision threshold horizontal line + seek playhead.
 */
export function drawTimelineCanvas(
  canvas,
  pcm,
  frames,
  { decisionThreshold = 0.65, playheadRatio = null } = {},
) {
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const theme = readThemeTokens();
  const w = canvas.width;
  const h = canvas.height;

  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = theme.bg;
  ctx.fillRect(0, 0, w, h);

  const padL = 42;
  const padR = 14;
  const padT = 16;
  const padB = 24;
  const plotW = Math.max(20, w - padL - padR);
  const plotH = Math.max(20, h - padT - padB);

  // Subtle waveform backdrop in bottom band
  if (pcm && pcm.length > 0) {
    const bins = computeWaveformBins(pcm, Math.min(260, Math.floor(plotW / 2)));
    const midY = padT + plotH * 0.5;
    ctx.fillStyle = theme.border;
    ctx.globalAlpha = 0.45;
    const barW = plotW / bins.mins.length;
    for (let i = 0; i < bins.mins.length; i++) {
      const yTop = midY - Math.abs(bins.maxs[i]) * plotH * 0.42;
      const yBot = midY + Math.abs(bins.mins[i]) * plotH * 0.42;
      ctx.fillRect(padL + i * barW, yTop, Math.max(1, barW - 0.5), Math.max(1, yBot - yTop));
    }
    ctx.globalAlpha = 1;
  }

  // Horizontal grid lines (0%, 50%, 100%)
  ctx.strokeStyle = theme.border;
  ctx.lineWidth = 1;
  ctx.font = `11px ${theme.fontMono}`;
  ctx.fillStyle = theme.muted;
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (const frac of [0, 0.5, 1]) {
    const y = padT + plotH * (1 - frac);
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(padL + plotW, y);
    ctx.stroke();
    ctx.fillText(`${Math.round(frac * 100)}%`, padL - 6, y);
  }

  // Decision threshold guide line
  const thY = padT + plotH * (1 - clamp(decisionThreshold, 0, 1));
  ctx.save();
  ctx.strokeStyle = theme.warn;
  ctx.lineWidth = 1.5;
  ctx.setLineDash([5, 4]);
  ctx.beginPath();
  ctx.moveTo(padL, thY);
  ctx.lineTo(padL + plotW, thY);
  ctx.stroke();
  ctx.restore();

  if (Array.isArray(frames) && frames.length > 1) {
    const drawCurve = (getter, color, lineWidth = 2) => {
      ctx.strokeStyle = color;
      ctx.lineWidth = lineWidth;
      ctx.beginPath();
      for (let i = 0; i < frames.length; i++) {
        const x = padL + (i / (frames.length - 1)) * plotW;
        const val = clamp(getter(frames[i]), 0, 1);
        const y = padT + plotH * (1 - val);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
    };

    // VAD subtle accent, Backchannel good, Floor Barge-In bad
    drawCurve((f) => f.vad, theme.accent, 1.5);
    drawCurve((f) => f.pBackchannel, theme.good, 2.2);
    drawCurve((f) => f.pFloor, theme.bad, 2.4);

    // Time axis labels
    const maxT = frames[frames.length - 1].t + 0.02;
    ctx.fillStyle = theme.muted;
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    const ticks = 5;
    for (let k = 0; k <= ticks; k++) {
      const frac = k / ticks;
      const x = padL + frac * plotW;
      ctx.fillText(`${(maxT * frac).toFixed(1)}s`, x, padT + plotH + 6);
    }
  } else {
    ctx.fillStyle = theme.muted;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.font = `12px ${theme.fontBody}`;
    ctx.fillText("Run Pipecat Backchannel Detector to plot 20 ms turn-taking probabilities", padL + plotW / 2, padT + plotH / 2);
  }

  // Playhead scrubber bar
  if (playheadRatio != null && Number.isFinite(playheadRatio)) {
    const px = padL + clamp(playheadRatio, 0, 1) * plotW;
    ctx.strokeStyle = theme.ink;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(px, padT);
    ctx.lineTo(px, padT + plotH);
    ctx.stroke();
  }
}

/**
 * Draw 5-row temporal intent heatmap (continuer, assessment, negative, floor_take, non_speech).
 */
export function drawIntentHeatmapCanvas(canvas, frames) {
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const theme = readThemeTokens();
  const w = canvas.width;
  const h = canvas.height;

  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = theme.bg;
  ctx.fillRect(0, 0, w, h);

  const labelW = 94;
  const padR = 12;
  const padT = 10;
  const padB = 10;
  const plotW = Math.max(20, w - labelW - padR);
  const rowH = (h - padT - padB) / INTENT_CLASSES.length;

  ctx.font = `11px ${theme.fontMono}`;
  ctx.textBaseline = "middle";

  for (let r = 0; r < INTENT_CLASSES.length; r++) {
    const cls = INTENT_CLASSES[r];
    const y = padT + r * rowH;
    ctx.fillStyle = theme.muted;
    ctx.textAlign = "right";
    ctx.fillText(cls.key, labelW - 8, y + rowH * 0.5);

    ctx.fillStyle = theme.bgSubtle;
    ctx.fillRect(labelW, y + 2, plotW, rowH - 4);

    if (Array.isArray(frames) && frames.length > 0) {
      const colW = plotW / frames.length;
      const color =
        cls.group === "barge-in" ? theme.bad : cls.group === "backchannel" ? theme.good : theme.muted;
      ctx.fillStyle = color;
      for (let i = 0; i < frames.length; i++) {
        const f = frames[i];
        const val =
          r === 0
            ? f.continuer
            : r === 1
              ? f.assessment
              : r === 2
                ? f.negative
                : r === 3
                  ? f.floorTake
                  : f.nonSpeech;
        ctx.globalAlpha = clamp(val, 0.04, 1);
        ctx.fillRect(labelW + i * colW, y + 2, Math.ceil(colW), rowH - 4);
      }
      ctx.globalAlpha = 1;
    }
  }
}

/**
 * Basics: Draw decision-threshold sweep comparing Short 350 ms Ack vs Sustained 1.8 s Turn Grab.
 */
export function drawThresholdSweepCanvas(canvas, durationRows, activeThreshold = 0.65) {
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const theme = readThemeTokens();
  const w = canvas.width;
  const h = canvas.height;

  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = theme.bg;
  ctx.fillRect(0, 0, w, h);

  const padL = 48;
  const padR = 16;
  const padT = 18;
  const padB = 34;
  const plotW = Math.max(20, w - padL - padR);
  const plotH = Math.max(20, h - padT - padB);

  ctx.strokeStyle = theme.border;
  ctx.lineWidth = 1;
  ctx.font = `11px ${theme.fontMono}`;
  ctx.fillStyle = theme.muted;
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (const frac of [0, 0.25, 0.5, 0.75, 1]) {
    const y = padT + plotH * (1 - frac);
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(padL + plotW, y);
    ctx.stroke();
    ctx.fillText(`${Math.round(frac * 100)}%`, padL - 6, y);
  }

  // Decision threshold horizontal line
  const thY = padT + plotH * (1 - clamp(activeThreshold, 0, 1));
  ctx.save();
  ctx.strokeStyle = theme.warn;
  ctx.lineWidth = 1.8;
  ctx.setLineDash([6, 4]);
  ctx.beginPath();
  ctx.moveTo(padL, thY);
  ctx.lineTo(padL + plotW, thY);
  ctx.stroke();
  ctx.restore();

  if (!Array.isArray(durationRows) || durationRows.length === 0) {
    ctx.fillStyle = theme.muted;
    ctx.textAlign = "center";
    ctx.font = `12px ${theme.fontBody}`;
    ctx.fillText("Run duration sweep to compare short 350 ms acks vs 1.8 s turn grabs", padL + plotW / 2, padT + plotH / 2);
    return;
  }

  const groupW = plotW / durationRows.length;
  const barW = Math.min(28, groupW * 0.28);

  for (let i = 0; i < durationRows.length; i++) {
    const r = durationRows[i];
    const cx = padL + (i + 0.5) * groupW;

    const bcH = clamp(r.peakBackchannel, 0, 1) * plotH;
    const flH = clamp(r.peakFloor, 0, 1) * plotH;

    ctx.fillStyle = theme.good;
    ctx.fillRect(cx - barW - 3, padT + plotH - bcH, barW, bcH);

    ctx.fillStyle = theme.bad;
    ctx.fillRect(cx + 3, padT + plotH - flH, barW, flH);

    ctx.fillStyle = theme.ink;
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    ctx.font = `11px ${theme.fontMono}`;
    ctx.fillText(`${r.durationMs}ms`, cx, padT + plotH + 6);
    ctx.fillStyle = r.verdict === "barge-in" ? theme.bad : theme.good;
    ctx.fillText(r.verdict === "barge-in" ? "BARGE" : r.verdict === "backchannel" ? "ACK" : "IDLE", cx, padT + plotH + 20);
  }
}

/**
 * Wild: Draw horizontal grouped bars comparing p(Floor) vs p(Backchannel) across acoustic stress rows.
 */
export function drawStressChartCanvas(canvas, rows, decisionThreshold = 0.65) {
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const theme = readThemeTokens();
  const w = canvas.width;
  const h = canvas.height;

  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = theme.bg;
  ctx.fillRect(0, 0, w, h);

  if (!Array.isArray(rows) || rows.length === 0) {
    ctx.fillStyle = theme.muted;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.font = `12px ${theme.fontBody}`;
    ctx.fillText("Run the 6-condition acoustic stress suite to chart flip rates", w / 2, h / 2);
    return;
  }

  const labelW = 165;
  const padR = 54;
  const padT = 14;
  const padB = 22;
  const plotW = Math.max(40, w - labelW - padR);
  const rowH = (h - padT - padB) / rows.length;

  // Threshold vertical line
  const thX = labelW + clamp(decisionThreshold, 0, 1) * plotW;
  ctx.save();
  ctx.strokeStyle = theme.warn;
  ctx.lineWidth = 1.6;
  ctx.setLineDash([5, 4]);
  ctx.beginPath();
  ctx.moveTo(thX, padT);
  ctx.lineTo(thX, h - padB);
  ctx.stroke();
  ctx.restore();

  ctx.font = `11px ${theme.fontMono}`;
  ctx.textBaseline = "middle";

  for (let i = 0; i < rows.length; i++) {
    const r = rows[i];
    const y = padT + i * rowH;
    const mid = y + rowH * 0.5;

    ctx.fillStyle = theme.ink;
    ctx.textAlign = "right";
    const shortName = r.label.length > 22 ? `${r.label.slice(0, 21)}…` : r.label;
    ctx.fillText(shortName, labelW - 8, mid);

    const bh = Math.max(6, Math.min(11, rowH * 0.28));
    // Track background
    ctx.fillStyle = theme.bgSubtle;
    ctx.fillRect(labelW, mid - bh - 1, plotW, bh);
    ctx.fillRect(labelW, mid + 2, plotW, bh);

    // p(Floor) top bar (bad)
    ctx.fillStyle = theme.bad;
    ctx.fillRect(labelW, mid - bh - 1, clamp(r.peakFloor, 0, 1) * plotW, bh);
    // p(Backchannel) bottom bar (good)
    ctx.fillStyle = theme.good;
    ctx.fillRect(labelW, mid + 2, clamp(r.peakBackchannel, 0, 1) * plotW, bh);

    ctx.fillStyle = r.flipped ? theme.bad : theme.muted;
    ctx.textAlign = "left";
    ctx.fillText(r.flipped ? "FLIP" : "HOLD", labelW + plotW + 8, mid);
  }
}

/**
 * Multi-model: Dual-lane timeline showing Stage 1 Silero VAD speech regions on top
 * and Stage 2 Pipecat Backchannel Detector segment verdicts below.
 */
export function drawPipelineCanvas(canvas, vadProbs, vadFrameSec, vadSegments, stage2Segments, durationSec) {
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const theme = readThemeTokens();
  const w = canvas.width;
  const h = canvas.height;

  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = theme.bg;
  ctx.fillRect(0, 0, w, h);

  const padL = 74;
  const padR = 14;
  const padT = 14;
  const padB = 22;
  const plotW = Math.max(30, w - padL - padR);
  const plotH = Math.max(40, h - padT - padB);
  const laneGap = 14;
  const laneH = (plotH - laneGap) / 2;
  const dur = Math.max(durationSec || 0.1, 0.1);

  ctx.font = `11px ${theme.fontMono}`;
  ctx.fillStyle = theme.muted;
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  ctx.fillText("S1 VAD", padL - 8, padT + laneH * 0.5);
  ctx.fillText("S2 Turn", padL - 8, padT + laneH + laneGap + laneH * 0.5);

  ctx.fillStyle = theme.bgSubtle;
  ctx.fillRect(padL, padT, plotW, laneH);
  ctx.fillRect(padL, padT + laneH + laneGap, plotW, laneH);

  // Stage 1 Silero VAD curve + speech brackets
  if (vadProbs && vadProbs.length > 1) {
    ctx.strokeStyle = theme.accent;
    ctx.lineWidth = 2;
    ctx.beginPath();
    for (let i = 0; i < vadProbs.length; i++) {
      const t = i * (vadFrameSec || 0.032);
      const x = padL + clamp(t / dur, 0, 1) * plotW;
      const y = padT + laneH * (1 - clamp(vadProbs[i], 0, 1));
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
  }

  for (const seg of vadSegments || []) {
    const x0 = padL + clamp(seg.start / dur, 0, 1) * plotW;
    const x1 = padL + clamp(seg.end / dur, 0, 1) * plotW;
    ctx.fillStyle = theme.accent;
    ctx.globalAlpha = 0.18;
    ctx.fillRect(x0, padT, Math.max(2, x1 - x0), laneH);
    ctx.globalAlpha = 1;
  }

  // Stage 2 Pipecat Backchannel segment boxes
  const s2Y = padT + laneH + laneGap;
  for (const seg of stage2Segments || []) {
    const x0 = padL + clamp(seg.startSec / dur, 0, 1) * plotW;
    const x1 = padL + clamp(seg.endSec / dur, 0, 1) * plotW;
    const segW = Math.max(4, x1 - x0);
    ctx.fillStyle =
      seg.verdict === "barge-in" ? theme.bad : seg.verdict === "backchannel" ? theme.good : theme.muted;
    ctx.globalAlpha = 0.82;
    ctx.fillRect(x0, s2Y + 6, segW, laneH - 12);
    ctx.globalAlpha = 1;
  }

  // Time labels
  ctx.fillStyle = theme.muted;
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  for (let k = 0; k <= 4; k++) {
    const frac = k / 4;
    ctx.fillText(`${(dur * frac).toFixed(1)}s`, padL + frac * plotW, padT + plotH + 5);
  }
}
