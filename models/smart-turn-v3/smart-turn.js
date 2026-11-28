// Front-end controller for Smart-Turn v3 pages:
//   - SmartTurnEngine & MoonshineStageClient (strictly FIFO-serialized outbound queues,
//     worker-identity guards, error/messageerror + load-phase error teardown for Retry,
//     coalesced load(), and immediate-reject dispose())
//   - Client-side audio clip fetching, preset slicing, file decoding, and graceful mic capture
//   - Tracked ObjectURL download lifecycle (revokePendingDownloads on pagehide)
//   - Theme-aware Canvas 2D renderers (gauge, 8s framing waveform, 80-bin log-mel spectrogram,
//     and dual-layer endpointing timeline) using public/styles.css tokens ONLY (zero raw hex).

import {
  computeWaveformBins,
  DEFAULT_THRESHOLD,
  encodeMonoWav,
  injectPause,
  leftPadTo8s,
  parseWavToMono16k,
  resamplePcm,
  rightPadTo8s,
  SAMPLE_RATE,
  slicePrefix,
  SOURCE_CLIPS,
  WINDOW_SECONDS,
} from "./smart-turn-core.mjs";

const SMART_TURN_WORKER_URL = "/web-ai-showcase/models/smart-turn-v3/worker.js";
const MOONSHINE_WORKER_URL = "/web-ai-showcase/models/moonshine-asr/worker.js";

/**
 * Lifecycle-safe client for Smart-Turn v3 worker.js.
 * Guarantees <= 1 in-flight request per worker via a FIFO outbound queue, ignores stale
 * response IDs, tears down dead/failed workers so Retry always spawns a fresh worker, and
 * rejects all queued/in-flight promises immediately on dispose().
 */
export class SmartTurnEngine {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = "wasm";
    this.meta = null;
    this.onProgress = null;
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
      ? this._workerFactory(SMART_TURN_WORKER_URL)
      : new Worker(SMART_TURN_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "Smart-Turn v3 worker failed to start or crashed"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("Smart-Turn v3 worker message deserialization failed"));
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
          // Worker already closed.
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
      this.meta = {
        inputNames: msg.inputNames || ["input_features"],
        outputNames: msg.outputNames || ["logits"],
        sampleRate: msg.sampleRate || SAMPLE_RATE,
        windowSamples: msg.windowSamples || SAMPLE_RATE * WINDOW_SECONDS,
      };
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      for (const w of waiters) w.resolve(this);
      this._pumpQueue();
    } else if (msg.type === "scanProgress") {
      if (msg.id != null && this._pending.has(msg.id)) {
        const job = this._pending.get(msg.id);
        job.onStep?.(msg);
      }
    } else if (msg.type === "result") {
      if (msg.id != null) {
        const job = this._pending.get(msg.id);
        if (!job) return; // Ignore unmatched or stale response ID cleanly.
        this._pending.delete(msg.id);
        if (this._inFlight === msg.id) this._inFlight = null;
        job.resolve(msg);
        this._pumpQueue();
      }
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "Smart-Turn v3 worker error");
      if (msg.id != null) {
        const job = this._pending.get(msg.id);
        if (!job) return; // Ignore unmatched/stale error ID cleanly.
        this._pending.delete(msg.id);
        if (this._inFlight === msg.id) this._inFlight = null;
        job.reject(err);
        this._pumpQueue();
      } else if (!this.ready || this._loadWaiters.length > 0) {
        // Load-phase worker error: tear down worker so Retry spawns a clean fresh worker.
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

  /** Coalesced load(): concurrent callers share one { type: "load" } message. */
  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) return Promise.resolve(this);
    const worker = this._ensureWorker();
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (this._loadWaiters.length === 1 && !this._loading) {
        this._loading = true;
        worker.postMessage({ type: "load" });
      }
    });
  }

  /** Run single-window Smart-Turn v3 inference (FIFO-serialized, non-destructive PCM copy). */
  predict(pcm, opts = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Smart-Turn v3 model is not initialised yet."));
    }
    const id = ++this._id;
    const copy = pcm instanceof Float32Array ? pcm.slice() : new Float32Array(pcm || []);
    const payload = { type: "predict", id, pcm: copy, opts };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, transfer: [copy.buffer], resolve, reject });
      this._pumpQueue();
    });
  }

  /**
   * Scan a full audio clip at sliding-window timestamps (FIFO-serialized).
   * Returns { jobId, promise } so callers can cancel mid-scan via cancelScan(jobId).
   */
  scanTimeline(pcm, opts = {}, onStep = null) {
    if (!this.worker || !this.ready) {
      return {
        jobId: 0,
        promise: Promise.reject(new Error("Smart-Turn v3 model is not initialised yet.")),
      };
    }
    const id = ++this._id;
    const copy = pcm instanceof Float32Array ? pcm.slice() : new Float32Array(pcm || []);
    const payload = { type: "scanTimeline", id, pcm: copy, opts };
    const promise = new Promise((resolve, reject) => {
      this._queue.push({ id, payload, transfer: [copy.buffer], onStep, resolve, reject });
      this._pumpQueue();
    });
    return { jobId: id, promise };
  }

  /** Request early cancellation of an active or queued timeline scan. */
  cancelScan(jobId) {
    if (!jobId) return;
    // If still waiting in outbound queue, cancel immediately without touching the worker.
    const qIdx = this._queue.findIndex((j) => j.id === jobId);
    if (qIdx >= 0) {
      const [removed] = this._queue.splice(qIdx, 1);
      removed.resolve({ type: "result", mode: "timeline", id: jobId, timeline: [], cancelled: true, totalMs: 0, meanWindowMs: 0, device: this.device });
      return;
    }
    if (this.worker && this._inFlight === jobId) {
      try {
        this.worker.postMessage({ type: "cancel", id: jobId });
      } catch {
        // Worker already terminated.
      }
    }
  }

  /** Terminate the worker and immediately reject every queued and in-flight promise cleanly. */
  dispose(reason = "Smart-Turn v3 engine disposed") {
    this._teardownWorker(new Error(reason), { sendDispose: true });
  }
}

/**
 * Lifecycle-safe Stage 2 client reusing models/moonshine-asr/worker.js (zero weight duplication,
 * zero edits to models/moonshine-asr/). Enforces FIFO outbound serialization, worker-identity
 * guards, error/messageerror + load-phase error teardown for Retry, coalesced load(), and
 * immediate-reject dispose().
 */
export class MoonshineStageClient {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = "wasm";
    this.onProgress = null;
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
      ? this._workerFactory(MOONSHINE_WORKER_URL)
      : new Worker(MOONSHINE_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this._teardownWorker(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "Moonshine Base ASR worker failed to start or crashed"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("Moonshine Base ASR worker message deserialization failed"));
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
      this.device = msg.device || "wasm";
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      for (const w of waiters) w.resolve(this);
      this._pumpQueue();
    } else if (msg.type === "result") {
      if (msg.id != null) {
        const job = this._pending.get(msg.id);
        if (!job) return;
        this._pending.delete(msg.id);
        if (this._inFlight === msg.id) this._inFlight = null;
        job.resolve(msg);
        this._pumpQueue();
      }
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "Moonshine Base ASR worker error");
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

  load(onProgress, device) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) return Promise.resolve(this);
    const worker = this._ensureWorker();
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (this._loadWaiters.length === 1 && !this._loading) {
        this._loading = true;
        worker.postMessage({ type: "load", device });
      }
    });
  }

  transcribe(audio, audioDur) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Moonshine Base ASR worker is not initialised yet."));
    }
    const id = ++this._id;
    const copy = audio instanceof Float32Array ? audio.slice() : new Float32Array(audio || []);
    const dur = Number.isFinite(Number(audioDur)) ? Number(audioDur) : copy.length / SAMPLE_RATE;
    const payload = { type: "run", id, audio: copy, audioDur: dur };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload, transfer: [copy.buffer], resolve, reject });
      this._pumpQueue();
    });
  }

  dispose(reason = "Moonshine Base ASR worker disposed") {
    this._teardownWorker(new Error(reason));
  }
}

// ── Client-side audio clip loader & decoder ──────────────────────────────────

const clipCache = new Map();

/** Fetch and decode one of the rights-cleared repository WAV clips to 16 kHz mono Float32Array. */
export async function loadSourceClip(sourceId) {
  const info = SOURCE_CLIPS[sourceId];
  if (!info) throw new Error(`Unknown source clip "${sourceId}".`);
  if (clipCache.has(sourceId)) return clipCache.get(sourceId);

  const url = new URL(info.relativePath, import.meta.url).href;
  const res = await fetch(url);
  if (!res.ok) {
    throw new Error(`Could not load sample clip (${info.shortTitle}): HTTP ${res.status}`);
  }
  const ab = await res.arrayBuffer();
  const pcm = parseWavToMono16k(ab);
  clipCache.set(sourceId, pcm);
  return pcm;
}

/** Build a client-side sliced/paused PCM clip for any preset in CLIP_PRESETS. */
export async function buildPresetAudio(preset) {
  const raw = await loadSourceClip(preset.sourceId);
  let pcm = slicePrefix(raw, preset.frac ?? 1.0, {
    trailingSilenceSec: preset.trailingSilenceSec ?? 0,
    sr: SAMPLE_RATE,
  });
  let pauseInfo = null;
  if (preset.pause) {
    pauseInfo = injectPause(pcm, {
      splitFrac: preset.pause.splitFrac,
      pauseSec: preset.pause.pauseSec,
      sr: SAMPLE_RATE,
    });
    pcm = pauseInfo.pcm;
  }
  return {
    pcm,
    durationSec: pcm.length / SAMPLE_RATE,
    source: SOURCE_CLIPS[preset.sourceId],
    pauseInfo,
  };
}

/** Decode any visitor-uploaded audio file (WAV directly, or MP3/OGG/M4A/WEBM via AudioContext). */
export async function decodeAudioFile(file) {
  if (!file) throw new Error("Choose an audio file to decode.");
  const ab = await file.arrayBuffer();
  if (ab.byteLength >= 12) {
    const hdr = new Uint8Array(ab, 0, 12);
    const riff = String.fromCharCode(hdr[0], hdr[1], hdr[2], hdr[3]);
    const wave = String.fromCharCode(hdr[8], hdr[9], hdr[10], hdr[11]);
    if (riff === "RIFF" && wave === "WAVE") {
      try {
        return parseWavToMono16k(ab);
      } catch {
        // Fall through to Web Audio decodeAudioData for compressed WAV codecs.
      }
    }
  }
  const AudioCtx = window.AudioContext || window.webkitAudioContext;
  if (!AudioCtx) {
    throw new Error("Web Audio API is unavailable in this browser; please upload a 16-bit PCM WAV file.");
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
    return resamplePcm(mono, decoded.sampleRate, SAMPLE_RATE);
  } finally {
    try {
      await ctx.close();
    } catch {
      // Ignore close error.
    }
  }
}

/**
 * Clean, graceful microphone recorder capturing mono 16 kHz PCM up to maxSeconds.
 * Surfaces clear, honest messages when permission is denied or no microphone exists.
 */
export function createMicRecorder({ maxSeconds = 8, onLevel = null, onTick = null } = {}) {
  let stream = null;
  let audioCtx = null;
  let processor = null;
  let sourceNode = null;
  let chunks = [];
  let srcRate = SAMPLE_RATE;
  let recording = false;
  let starting = false;
  let startGen = 0;
  let startTime = 0;
  let timer = null;

  function stopTracks(mediaStream) {
    if (!mediaStream) return;
    for (const track of mediaStream.getTracks()) {
      try {
        track.stop();
      } catch { /* ignore */ }
    }
  }

  function cleanup() {
    recording = false;
    starting = false;
    if (timer) {
      clearInterval(timer);
      timer = null;
    }
    try {
      processor?.disconnect();
    } catch { /* ignore */ }
    try {
      sourceNode?.disconnect();
    } catch { /* ignore */ }
    if (stream) {
      stopTracks(stream);
      stream = null;
    }
    if (audioCtx) {
      const ctx = audioCtx;
      audioCtx = null;
      ctx.close().catch(() => {});
    }
    processor = null;
    sourceNode = null;
  }

  function finalizePcm() {
    let total = 0;
    for (const c of chunks) total += c.length;
    const merged = new Float32Array(total);
    let off = 0;
    for (const c of chunks) {
      merged.set(c, off);
      off += c.length;
    }
    chunks = [];
    return resamplePcm(merged, srcRate, SAMPLE_RATE);
  }

  async function start(onAutoStop) {
    if (recording || starting) return;
    if (!navigator.mediaDevices || typeof navigator.mediaDevices.getUserMedia !== "function") {
      throw new Error(
        "Microphone capture requires a secure context (HTTPS or localhost) with MediaDevices support.",
      );
    }
    starting = true;
    const gen = ++startGen;
    let acquired = null;
    let ctx = null;
    try {
      try {
        acquired = await navigator.mediaDevices.getUserMedia({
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
            "Microphone permission was denied. Allow mic access in your browser bar, or test with the audio presets or file upload.",
          );
        }
        if (name === "NotFoundError" || name === "DevicesNotFoundError") {
          throw new Error("No microphone device was detected. Use the sample presets or upload an audio file.");
        }
        throw new Error(`Microphone unavailable: ${err?.message || err}`);
      }

      if (gen !== startGen) {
        stopTracks(acquired);
        return;
      }

      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      if (!AudioCtx) {
        stopTracks(acquired);
        throw new Error("Web Audio API is unavailable for microphone capture.");
      }
      ctx = new AudioCtx();
      if (ctx.state === "suspended" && typeof ctx.resume === "function") {
        await ctx.resume();
      }
      if (gen !== startGen) {
        stopTracks(acquired);
        ctx.close().catch(() => {});
        return;
      }

      stream = acquired;
      audioCtx = ctx;
      srcRate = audioCtx.sampleRate || 48000;
      sourceNode = audioCtx.createMediaStreamSource(stream);
      processor = audioCtx.createScriptProcessor(2048, 1, 1);
      chunks = [];
      recording = true;
      starting = false;
      startTime = performance.now();

      processor.onaudioprocess = (ev) => {
        if (!recording) return;
        const input = ev.inputBuffer.getChannelData(0);
        chunks.push(new Float32Array(input));
        if (onLevel) {
          let sumSq = 0;
          for (let i = 0; i < input.length; i++) sumSq += input[i] * input[i];
          onLevel(Math.min(1, Math.sqrt(sumSq / Math.max(1, input.length)) * 4));
        }
      };

      sourceNode.connect(processor);
      processor.connect(audioCtx.destination);

      timer = setInterval(() => {
        const elapsed = (performance.now() - startTime) / 1000;
        onTick?.(elapsed, maxSeconds);
        if (elapsed >= maxSeconds) {
          const pcm = stop();
          onAutoStop?.(pcm);
        }
      }, 100);
    } catch (err) {
      if (acquired && acquired !== stream) stopTracks(acquired);
      if (ctx && ctx !== audioCtx) ctx.close().catch(() => {});
      if (gen === startGen) starting = false;
      throw err;
    } finally {
      if (gen === startGen && !recording) starting = false;
    }
  }

  function stop() {
    startGen++;
    starting = false;
    if (!recording) return new Float32Array(0);
    cleanup();
    return finalizePcm();
  }

  function abort() {
    startGen++;
    starting = false;
    chunks = [];
    cleanup();
  }

  return {
    get isRecording() {
      return recording;
    },
    start,
    stop,
    abort,
  };
}

// ── Tracked Blob & Download ObjectURL lifecycle ──────────────────────────────

const pendingDownloads = new Set();
const activeAudioUrls = new Set();

/** Create an audio/wav ObjectURL from mono PCM, tracked for clean pagehide revocation. */
export function pcmToWavUrl(pcm, sr = SAMPLE_RATE) {
  const wav = encodeMonoWav(pcm, sr);
  const url = URL.createObjectURL(new Blob([wav], { type: "audio/wav" }));
  activeAudioUrls.add(url);
  return url;
}

/** Revoke a previously created audio ObjectURL cleanly. */
export function revokeAudioUrl(url) {
  if (!url) return;
  activeAudioUrls.delete(url);
  try {
    URL.revokeObjectURL(url);
  } catch { /* ignore */ }
}

/** Trigger a client-side file download from a Blob with tracked URL revocation. */
export function triggerBlobDownload(blob, filename) {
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
    } catch { /* ignore */ }
  }, 4000);
  pendingDownloads.add(entry);
  return url;
}

/** Immediately revoke all pending download and audio Blob ObjectURLs (invoke on pagehide). */
export function revokePendingDownloads() {
  for (const entry of pendingDownloads) {
    clearTimeout(entry.timer);
    try {
      URL.revokeObjectURL(entry.url);
    } catch { /* ignore */ }
  }
  pendingDownloads.clear();
  for (const url of activeAudioUrls) {
    try {
      URL.revokeObjectURL(url);
    } catch { /* ignore */ }
  }
  activeAudioUrls.clear();
}

// ── Theme-aware Canvas 2D Renderers (design tokens only — zero hardcoded hex) ─

function readThemeTokens() {
  const cs = getComputedStyle(document.documentElement);
  const get = (name, fallback) => cs.getPropertyValue(name).trim() || fallback;
  return {
    bgRaised: get("--bg-raised", "Canvas"),
    bgSecondary: get("--bg-secondary", "Canvas"),
    border: get("--border", "GrayText"),
    borderStrong: get("--border-strong", "GrayText"),
    color: get("--color", "CanvasText"),
    muted: get("--muted", "GrayText"),
    accent: get("--accent", "Highlight"),
    good: get("--good", "Highlight"),
    warn: get("--warn", "Highlight"),
    bad: get("--bad", "Mark"),
    mono: get("--font-mono", "ui-monospace, monospace"),
    body: get("--font-body", "system-ui, sans-serif"),
  };
}

let swatchCanvas = null;
function resolveCssColorToRgba(cssColor) {
  if (typeof document === "undefined") return [128, 128, 128];
  if (!swatchCanvas) {
    swatchCanvas = document.createElement("canvas");
    swatchCanvas.width = 1;
    swatchCanvas.height = 1;
  }
  const sctx = swatchCanvas.getContext("2d", { willReadFrequently: true });
  if (!sctx) return [128, 128, 128];
  sctx.clearRect(0, 0, 1, 1);
  sctx.fillStyle = cssColor;
  sctx.fillRect(0, 0, 1, 1);
  const d = sctx.getImageData(0, 0, 1, 1).data;
  return [d[0], d[1], d[2]];
}

/** Draw a crisp semicircular P(END_OF_TURN) arc gauge with threshold tick mark. */
export function drawProbabilityGauge(canvas, prob, threshold = DEFAULT_THRESHOLD) {
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const t = readThemeTokens();
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = t.bgRaised;
  ctx.fillRect(0, 0, w, h);

  const cx = w / 2;
  const cy = h - 22;
  const r = Math.min(w * 0.41, h - 38);
  const trackW = Math.max(12, Math.round(r * 0.17));

  // Background track
  ctx.lineWidth = trackW;
  ctx.lineCap = "round";
  ctx.strokeStyle = t.bgSecondary;
  ctx.beginPath();
  ctx.arc(cx, cy, r, Math.PI, Math.PI * 2, false);
  ctx.stroke();

  // Subtle border outline on track
  ctx.lineWidth = 1;
  ctx.strokeStyle = t.border;
  ctx.beginPath();
  ctx.arc(cx, cy, r + trackW / 2, Math.PI, Math.PI * 2, false);
  ctx.stroke();

  const hasVal = Number.isFinite(prob);
  const p = hasVal ? Math.max(0, Math.min(1, prob)) : 0;
  const th = Math.max(0.05, Math.min(0.99, Number(threshold) || DEFAULT_THRESHOLD));
  const fillColor = !hasVal ? t.muted : p >= th ? t.good : t.warn;

  if (hasVal) {
    ctx.lineWidth = trackW;
    ctx.lineCap = "round";
    ctx.strokeStyle = fillColor;
    ctx.beginPath();
    ctx.arc(cx, cy, r, Math.PI, Math.PI + Math.PI * p, false);
    ctx.stroke();
  }

  // Patience threshold tick line
  const thAngle = Math.PI + Math.PI * th;
  const innerR = r - trackW * 0.72;
  const outerR = r + trackW * 0.72;
  ctx.strokeStyle = t.color;
  ctx.lineWidth = 2.5;
  ctx.lineCap = "butt";
  ctx.beginPath();
  ctx.moveTo(cx + Math.cos(thAngle) * innerR, cy + Math.sin(thAngle) * innerR);
  ctx.lineTo(cx + Math.cos(thAngle) * outerR, cy + Math.sin(thAngle) * outerR);
  ctx.stroke();

  // Center numeric readout
  ctx.fillStyle = hasVal ? fillColor : t.muted;
  ctx.font = `700 ${Math.round(r * 0.34)}px ${t.mono}`;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(hasVal ? `${(p * 100).toFixed(1)}%` : "—", cx, cy - r * 0.34);

  ctx.fillStyle = t.muted;
  ctx.font = `500 11px ${t.mono}`;
  ctx.fillText(`threshold ${(th * 100).toFixed(0)}%`, cx, cy - 8);

  // Endpoint labels
  ctx.textAlign = "left";
  ctx.fillText("0% Hold", Math.max(8, cx - r - trackW / 2), cy + 14);
  ctx.textAlign = "right";
  ctx.fillText("100% End", Math.min(w - 8, cx + r + trackW / 2), cy + 14);
}

/**
 * Draw the exact 8.0-second Smart-Turn v3 input window (-8.0 s -> 0.0 s), visually shading
 * zero-padded samples versus active speech samples (left-padded vs right-padded).
 */
export function drawWindowWaveform(canvas, pcm, { paddingMode = "left", sr = SAMPLE_RATE } = {}) {
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const t = readThemeTokens();
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = t.bgRaised;
  ctx.fillRect(0, 0, w, h);

  const padTop = 18;
  const padBot = 20;
  const plotH = Math.max(24, h - padTop - padBot);
  const midY = padTop + plotH / 2;

  const framed = paddingMode === "right" ? rightPadTo8s(pcm, sr) : leftPadTo8s(pcm, sr);
  const rawLen = pcm ? Math.min(framed.length, Math.round(pcm.length * (SAMPLE_RATE / sr))) : 0;
  const padFrac = Math.max(0, Math.min(1, (framed.length - rawLen) / framed.length));

  // Shade zero-padding region clearly
  if (padFrac > 0.005) {
    ctx.fillStyle = t.bgSecondary;
    if (paddingMode === "right") {
      const speechW = w * (1 - padFrac);
      ctx.fillRect(speechW, padTop, w - speechW, plotH);
    } else {
      ctx.fillRect(0, padTop, w * padFrac, plotH);
    }
  }

  // Center baseline & vertical frame markers
  ctx.strokeStyle = t.border;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(0, midY);
  ctx.lineTo(w, midY);
  ctx.stroke();

  for (let sec = 2; sec < WINDOW_SECONDS; sec += 2) {
    const x = (sec / WINDOW_SECONDS) * w;
    ctx.beginPath();
    ctx.moveTo(x, padTop);
    ctx.lineTo(x, padTop + plotH);
    ctx.stroke();
  }

  // Waveform bars
  if (pcm && pcm.length > 0) {
    const numBins = Math.min(220, Math.max(48, Math.floor(w / 3)));
    const { peaks, maxPeak } = computeWaveformBins(framed, numBins);
    const norm = maxPeak > 1e-4 ? 1 / maxPeak : 1;
    const barW = w / numBins;
    ctx.fillStyle = paddingMode === "right" ? t.warn : t.accent;
    for (let b = 0; b < numBins; b++) {
      const amp = peaks[b] * norm;
      if (amp < 0.002) continue;
      const bh = Math.max(2, amp * (plotH - 8));
      ctx.fillRect(b * barW + 0.5, midY - bh / 2, Math.max(1.4, barW - 1), bh);
    }
  }

  // Top & bottom axis annotations
  ctx.font = `500 11px ${t.mono}`;
  ctx.fillStyle = t.muted;
  ctx.textBaseline = "top";
  ctx.textAlign = "left";
  ctx.fillText(
    paddingMode === "right"
      ? "Speech starts at 0.0 s (right-padded zeros follow)"
      : padFrac > 0.02
      ? `Left zero-pad (${(padFrac * WINDOW_SECONDS).toFixed(1)} s)`
      : "Full 8.0 s sliding window (older speech trimmed)",
    8,
    3,
  );
  ctx.textAlign = "right";
  ctx.fillStyle = paddingMode === "right" ? t.warn : t.good;
  ctx.fillText(paddingMode === "right" ? "Frame 800 = silence" : "Frame 800 = latest audio", w - 8, 3);

  ctx.fillStyle = t.muted;
  ctx.textBaseline = "bottom";
  ctx.textAlign = "left";
  ctx.fillText("-8.0 s", 6, h - 3);
  ctx.textAlign = "center";
  ctx.fillText("-4.0 s", w / 2, h - 3);
  ctx.textAlign = "right";
  ctx.fillText("0.0 s (now)", w - 6, h - 3);
}

/**
 * Draw the real downsampled [rows, cols] Whisper 80-bin log-mel spectrogram returned by
 * AutoFeatureExtractor using theme-derived RGB interpolation (zero hardcoded hex).
 */
export function drawMelSpectrogram(canvas, melPreview) {
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const t = readThemeTokens();
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = t.bgRaised;
  ctx.fillRect(0, 0, w, h);

  if (!melPreview || !melPreview.data || !melPreview.rows || !melPreview.cols) {
    ctx.fillStyle = t.muted;
    ctx.font = `500 12px ${t.mono}`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText("Run inference to inspect the [1, 80, 800] Whisper log-mel tensor", w / 2, h / 2);
    return;
  }

  const { data, rows, cols } = melPreview;
  let minV = Infinity;
  let maxV = -Infinity;
  for (let i = 0; i < data.length; i++) {
    const v = data[i];
    if (v < minV) minV = v;
    if (v > maxV) maxV = v;
  }
  const span = maxV - minV > 1e-5 ? maxV - minV : 1;

  const bgRgb = resolveCssColorToRgba(t.bgSecondary);
  const midRgb = resolveCssColorToRgba(t.accent);
  const hiRgb = resolveCssColorToRgba(t.good);

  const off = document.createElement("canvas");
  off.width = cols;
  off.height = rows;
  const octx = off.getContext("2d");
  const img = octx.createImageData(cols, rows);
  for (let r = 0; r < rows; r++) {
    // Flip vertically so low frequencies sit at bottom, high frequencies at top
    const srcRow = rows - 1 - r;
    for (let c = 0; c < cols; c++) {
      const norm = Math.max(0, Math.min(1, (data[srcRow * cols + c] - minV) / span));
      let rC, gC, bC;
      if (norm < 0.65) {
        const k = norm / 0.65;
        rC = bgRgb[0] + (midRgb[0] - bgRgb[0]) * k;
        gC = bgRgb[1] + (midRgb[1] - bgRgb[1]) * k;
        bC = bgRgb[2] + (midRgb[2] - bgRgb[2]) * k;
      } else {
        const k = (norm - 0.65) / 0.35;
        rC = midRgb[0] + (hiRgb[0] - midRgb[0]) * k;
        gC = midRgb[1] + (hiRgb[1] - midRgb[1]) * k;
        bC = midRgb[2] + (hiRgb[2] - midRgb[2]) * k;
      }
      const idx = (r * cols + c) * 4;
      img.data[idx] = Math.round(rC);
      img.data[idx + 1] = Math.round(gC);
      img.data[idx + 2] = Math.round(bC);
      img.data[idx + 3] = 255;
    }
  }
  octx.putImageData(img, 0, 0);
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(off, 0, 0, w, h);
}

/**
 * Draw a synchronized waveform + Smart-Turn v3 P(END_OF_TURN) timeline curve over time,
 * with threshold line, detected handoff markers, optional pause band, naive-VAD barge-in pins,
 * and interactive playhead cursor.
 */
export function drawEndpointTimeline(
  canvas,
  pcm,
  timeline,
  {
    threshold = DEFAULT_THRESHOLD,
    boundaries = [],
    activeTimeSec = null,
    naiveTriggers = [],
    pauseRange = null,
    sr = SAMPLE_RATE,
  } = {},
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

  const padL = 42;
  const padR = 14;
  const padT = 18;
  const padB = 26;
  const plotW = Math.max(40, w - padL - padR);
  const plotH = Math.max(40, h - padT - padB);
  const durSec = pcm && pcm.length ? pcm.length / sr : (timeline?.at(-1)?.tSec || 1);
  const xForTime = (sec) => padL + (Math.max(0, Math.min(durSec, sec)) / Math.max(0.01, durSec)) * plotW;
  const yForProb = (p) => padT + (1 - Math.max(0, Math.min(1, p))) * plotH;

  // Highlight injected pause band if present
  if (pauseRange && pauseRange.end > pauseRange.start) {
    const px0 = xForTime(pauseRange.start);
    const px1 = xForTime(pauseRange.end);
    ctx.fillStyle = t.bgSecondary;
    ctx.fillRect(px0, padT, Math.max(2, px1 - px0), plotH);
    ctx.strokeStyle = t.borderStrong;
    ctx.setLineDash([3, 3]);
    ctx.strokeRect(px0, padT, Math.max(2, px1 - px0), plotH);
    ctx.setLineDash([]);
    ctx.fillStyle = t.muted;
    ctx.font = `500 10px ${t.mono}`;
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    ctx.fillText("pause", (px0 + px1) / 2, padT + 3);
  }

  // Horizontal probability grid (0%, 50%, 100%)
  ctx.strokeStyle = t.border;
  ctx.lineWidth = 1;
  ctx.font = `500 10px ${t.mono}`;
  ctx.fillStyle = t.muted;
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (const pct of [0, 0.5, 1]) {
    const y = yForProb(pct);
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(padL + plotW, y);
    ctx.stroke();
    ctx.fillText(`${Math.round(pct * 100)}%`, padL - 6, y);
  }

  // Background audio waveform along lower band
  if (pcm && pcm.length > 0) {
    const bins = Math.min(200, Math.max(48, Math.floor(plotW / 3.5)));
    const { peaks, maxPeak } = computeWaveformBins(pcm, bins);
    const norm = maxPeak > 1e-4 ? 1 / maxPeak : 1;
    const barW = plotW / bins;
    const waveMid = padT + plotH * 0.72;
    const waveAmp = plotH * 0.24;
    ctx.fillStyle = t.border;
    for (let b = 0; b < bins; b++) {
      const bh = Math.max(1.5, peaks[b] * norm * waveAmp * 2);
      ctx.fillRect(padL + b * barW + 0.5, waveMid - bh / 2, Math.max(1.2, barW - 1), bh);
    }
  }

  // Patience threshold dashed line
  const thY = yForProb(threshold);
  ctx.save();
  ctx.strokeStyle = t.warn;
  ctx.lineWidth = 1.5;
  ctx.setLineDash([6, 4]);
  ctx.beginPath();
  ctx.moveTo(padL, thY);
  ctx.lineTo(padL + plotW, thY);
  ctx.stroke();
  ctx.restore();

  // Naive VAD premature barge-in vertical markers
  for (const nt of naiveTriggers || []) {
    if (!nt.premature) continue;
    const nx = xForTime(nt.tSec);
    ctx.save();
    ctx.strokeStyle = t.bad;
    ctx.lineWidth = 2;
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(nx, padT);
    ctx.lineTo(nx, padT + plotH);
    ctx.stroke();
    ctx.restore();
    ctx.fillStyle = t.bad;
    ctx.beginPath();
    ctx.arc(nx, padT + 8, 4.5, 0, Math.PI * 2);
    ctx.fill();
  }

  // Smart-Turn v3 probability curve
  if (Array.isArray(timeline) && timeline.length > 0) {
    ctx.strokeStyle = t.accent;
    ctx.lineWidth = 2.5;
    ctx.lineJoin = "round";
    ctx.beginPath();
    for (let i = 0; i < timeline.length; i++) {
      const x = xForTime(timeline[i].tSec);
      const y = yForProb(timeline[i].prob);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();

    // Sample point dots
    for (const pt of timeline) {
      const x = xForTime(pt.tSec);
      const y = yForProb(pt.prob);
      ctx.fillStyle = pt.prob >= threshold ? t.good : t.accent;
      ctx.beginPath();
      ctx.arc(x, y, 3.6, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  // Detected semantic turn-handoff pins
  for (const b of boundaries || []) {
    const bx = xForTime(b.tSec);
    const by = yForProb(b.prob);
    ctx.strokeStyle = t.good;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(bx, padT);
    ctx.lineTo(bx, padT + plotH);
    ctx.stroke();

    ctx.fillStyle = t.good;
    ctx.beginPath();
    ctx.arc(bx, by, 6, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = t.bgRaised;
    ctx.lineWidth = 2;
    ctx.stroke();
  }

  // Active inspection / playback cursor
  if (activeTimeSec != null && Number.isFinite(activeTimeSec)) {
    const ax = xForTime(activeTimeSec);
    ctx.strokeStyle = t.color;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(ax, padT - 4);
    ctx.lineTo(ax, padT + plotH + 4);
    ctx.stroke();
  }

  // X-axis time ticks
  ctx.fillStyle = t.muted;
  ctx.font = `500 10px ${t.mono}`;
  ctx.textBaseline = "bottom";
  const tickCount = Math.min(6, Math.max(2, Math.ceil(durSec)));
  for (let i = 0; i <= tickCount; i++) {
    const sec = (i / tickCount) * durSec;
    const x = xForTime(sec);
    ctx.textAlign = i === 0 ? "left" : i === tickCount ? "right" : "center";
    ctx.fillText(`${sec.toFixed(1)} s`, x, h - 5);
  }
}
