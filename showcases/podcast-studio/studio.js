// Interactive 4-worker controller, HiDPI multitrack waveform/VAD/diarization studio canvas,
// live Web Audio A/B audition deck, OPFS draft persistence, and snapshot-stamped exporter for
// /showcases/podcast-studio/ ("Podcast & Meeting Cleaner + Subtitle Studio").
//
// Chains FOUR existing local audio model workers with ZERO duplicate weights (shared Cache Storage):
//   Stage 1: ../../models/gtcrn-speech-enhancement/worker.js
//            (bitsydarel/gtcrn-onnx, Apache-2.0, ~1 MB ONNX WASM fp32)
//   Stage 2: ../../models/silero-vad/worker.js
//            (onnx-community/silero-vad, MIT, ~2 MB ONNX WASM fp32)
//   Stage 3: ../../models/speaker-diarization/worker.js
//            (onnx-community/pyannote-segmentation-3.0, MIT, ~6 MB WASM fp32)
//   Stage 4: ../../models/moonshine-asr/worker.js
//            (onnx-community/moonshine-base-ONNX, MIT, ~65 MB q8 WASM/WebGPU)
//
// Zero DOM access at module top-level so Node unit tests can directly import and test all four
// FIFO worker clients, OpfsDraftStore, and snapshot-stamped export helpers cleanly.

import {
  buildPresetMix,
  clampNumber,
  computeSilenceTrimPlan,
  computeSpeakerStats,
  computeTimelinePlotArea,
  computeWaveformEnvelope,
  deriveVadSegmentsFromProbs,
  encodeWav16BitMono,
  formatDisplayTime,
  formatMeetingMarkdown,
  formatSrt,
  formatStudioJson,
  formatTranscriptCsv,
  formatVtt,
  fuseVadAndDiarization,
  getPresetById,
  GTCRN_MODEL_ID,
  GTCRN_SIZE_MB,
  LICENSED_AUDIO_SOURCES,
  MAX_UPLOAD_DURATION_SEC,
  measureDenoiseMetrics,
  MOONSHINE_DTYPE,
  MOONSHINE_MODEL_ID,
  MOONSHINE_SIZE_MB,
  parseProjectDraft,
  preserveTranscriptsByOverlap,
  PYANNOTE_MODEL_ID,
  PYANNOTE_SIZE_MB,
  renderTrimmedPcm,
  resolveSpeakerName,
  SAMPLE_RATE,
  serializeProjectDraft,
  SILERO_VAD_MODEL_ID,
  SILERO_VAD_SIZE_MB,
  SPEAKER_TOKEN_SLOTS,
  STUDIO_PRESETS,
  TOTAL_BUNDLE_SIZE_MB,
  validateSpeakerRename,
} from "./studio-core.mjs";

const GTCRN_WORKER_URL = new URL(
  "../../models/gtcrn-speech-enhancement/worker.js",
  import.meta.url,
);
const SILERO_VAD_WORKER_URL = new URL("../../models/silero-vad/worker.js", import.meta.url);
const PYANNOTE_WORKER_URL = new URL("../../models/speaker-diarization/worker.js", import.meta.url);
const MOONSHINE_WORKER_URL = new URL("../../models/moonshine-asr/worker.js", import.meta.url);

function createDisposedError(message) {
  const err = new Error(message);
  err.code = "DISPOSED";
  return err;
}

export function isDisposedError(err) {
  return Boolean(err && err.code === "DISPOSED");
}

// ── Lifecycle-Safe FIFO-Serialized Local Audio Worker Client ────────────────────────────────────

export class FifoWorkerStageClient {
  constructor({
    label,
    modelId,
    workerUrl,
    workerFactory = null,
    buildLoadMessage = () => ({ type: "load" }),
    buildRunPayload,
    parseReady = (msg) => ({ device: msg.device || "wasm", modelId }),
    parseResult = (msg) => msg,
    isInferenceProgress = () => false,
  }) {
    this.label = label;
    this.modelId = modelId;
    this._workerUrl = workerUrl;
    this._workerFactory = workerFactory;
    this._buildLoadMessage = buildLoadMessage;
    this._buildRunPayload = buildRunPayload;
    this._parseReady = parseReady;
    this._parseResult = parseResult;
    this._isInferenceProgress = isInferenceProgress;

    this.worker = null;
    this.ready = false;
    this.device = "wasm";
    this.onProgress = null;
    this.onInferenceProgress = null;
    this.disposeSeq = 0;

    this._loading = false;
    this._loadWaiters = [];
    this._pending = new Map();
    this._running = false;
    this._runQueue = [];
    this._id = 0;
  }

  _ensureWorker() {
    if (this.worker) return this.worker;
    const worker = this._workerFactory
      ? this._workerFactory(this._workerUrl)
      : new Worker(this._workerUrl, { type: "module" });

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

  _terminateWorker(worker) {
    if (this.worker === worker) {
      this.worker = null;
    }
    this.ready = false;
    this._loading = false;
    if (!worker) return;
    try {
      worker.terminate();
    } catch { /* ignore */ }
  }

  _rejectAll(err) {
    this._running = false;

    const waiters = this._loadWaiters;
    this._loadWaiters = [];
    for (const w of waiters) w.reject(err);

    const pending = [...this._pending.values()];
    this._pending.clear();
    for (const p of pending) p.reject(err);

    const queued = this._runQueue;
    this._runQueue = [];
    for (const q of queued) q.reject(err);
  }

  _drainRunQueue() {
    while (!this._running && this._runQueue.length > 0) {
      const next = this._runQueue.shift();
      if (this.worker !== next.worker || !this.ready) {
        next.reject(createDisposedError(`${this.label} was released before this pass started.`));
        continue;
      }
      this._running = true;
      const id = ++this._id;
      this._pending.set(id, { resolve: next.resolve, reject: next.reject });
      try {
        const { message, transfer } = this._buildRunPayload(id, next.args);
        if (transfer && transfer.length) {
          next.worker.postMessage(message, transfer);
        } else {
          next.worker.postMessage(message);
        }
      } catch (err) {
        this._pending.delete(id);
        this._running = false;
        next.reject(err instanceof Error ? err : new Error(String(err)));
      }
    }
  }

  _onMessage(msg, worker) {
    if (!msg) return;
    if (msg.type === "progress") {
      if (this._isInferenceProgress(msg.p)) {
        this.onInferenceProgress?.(msg.p);
      } else {
        this.onProgress?.(msg.p);
      }
    } else if (msg.type === "ready") {
      this.ready = true;
      this._loading = false;
      const info = this._parseReady(msg);
      this.device = info.device || "wasm";
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      for (const w of waiters) w.resolve(info);
      this._drainRunQueue();
    } else if (msg.type === "result") {
      const p = msg.id != null ? this._pending.get(msg.id) : null;
      if (!p) return;
      this._pending.delete(msg.id);
      this._running = false;
      try {
        p.resolve(this._parseResult(msg, this.device));
      } catch (err) {
        p.reject(err instanceof Error ? err : new Error(String(err)));
      }
      this._drainRunQueue();
    } else if (msg.type === "error") {
      const err = new Error(msg.message || `${this.label} failed`);
      if (msg.id != null && this._pending.has(msg.id)) {
        const p = this._pending.get(msg.id);
        this._pending.delete(msg.id);
        this._running = false;
        p.reject(err);
        this._drainRunQueue();
      } else {
        // Load-phase or unattributed error: terminate & null worker so createModelLoader Retry spawns clean
        this._terminateWorker(worker);
        this._rejectAll(err);
      }
    }
  }

  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) {
      return Promise.resolve({ device: this.device, modelId: this.modelId });
    }
    const worker = this._ensureWorker();
    const shouldPost = !this._loading;
    this._loading = true;
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (shouldPost) {
        try {
          worker.postMessage(this._buildLoadMessage());
        } catch (err) {
          this._terminateWorker(worker);
          this._rejectAll(err instanceof Error ? err : new Error(String(err)));
        }
      }
    });
  }

  enqueueRun(args) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error(`${this.label} is not initialised yet.`));
    }
    const worker = this.worker;
    return new Promise((resolve, reject) => {
      this._runQueue.push({ worker, args, resolve, reject });
      this._drainRunQueue();
    });
  }

  async dispose(reason = `${this.label} released from memory`) {
    this.disposeSeq++;
    const w = this.worker;
    this._terminateWorker(w);
    this._rejectAll(createDisposedError(reason));
  }
}

export class GtcrnStageClient extends FifoWorkerStageClient {
  constructor({ workerFactory = null } = {}) {
    super({
      label: "GTCRN Denoiser",
      modelId: GTCRN_MODEL_ID,
      workerUrl: GTCRN_WORKER_URL,
      workerFactory,
      isInferenceProgress: (p) => p?.status === "enhance",
      buildRunPayload: (id, { noisy }) => {
        const copy = noisy instanceof Float32Array ? noisy.slice() : new Float32Array(noisy || 0);
        return { message: { type: "run", id, noisy: copy }, transfer: [copy.buffer] };
      },
      parseResult: (msg, fallbackDevice) => ({
        enhanced: msg.enhanced instanceof Float32Array
          ? msg.enhanced
          : new Float32Array(msg.enhanced || 0),
        rate: Number(msg.rate) || SAMPLE_RATE,
        frames: Number(msg.frames) || 0,
        inRms: Number(msg.inRms) || 0,
        outRms: Number(msg.outRms) || 0,
        ms: Number(msg.ms) || 0,
        device: msg.device || fallbackDevice,
      }),
    });
  }

  enhance(noisy) {
    return this.enqueueRun({ noisy });
  }
}

export class SileroVadStageClient extends FifoWorkerStageClient {
  constructor({ workerFactory = null } = {}) {
    super({
      label: "Silero VAD v5",
      modelId: SILERO_VAD_MODEL_ID,
      workerUrl: SILERO_VAD_WORKER_URL,
      workerFactory,
      buildRunPayload: (id, { pcm, opts }) => {
        const copy = pcm instanceof Float32Array ? pcm.slice() : new Float32Array(pcm || 0);
        return { message: { type: "run", id, pcm: copy, opts }, transfer: [copy.buffer] };
      },
      parseResult: (msg, fallbackDevice) => ({
        probs: msg.probs instanceof Float32Array ? msg.probs : new Float32Array(msg.probs || 0),
        frameSec: Number(msg.frameSec) || 512 / SAMPLE_RATE,
        segments: Array.isArray(msg.segments) ? msg.segments : [],
        ms: Number(msg.ms) || 0,
        durationS: Number(msg.durationS) || 0,
        speechRatio: Number(msg.speechRatio) || 0,
        device: msg.device || fallbackDevice,
      }),
    });
  }

  detect(pcm, opts = {}) {
    return this.enqueueRun({ pcm, opts });
  }
}

export class PyannoteDiarizeStageClient extends FifoWorkerStageClient {
  constructor({ workerFactory = null } = {}) {
    super({
      label: "Pyannote Diarization",
      modelId: PYANNOTE_MODEL_ID,
      workerUrl: PYANNOTE_WORKER_URL,
      workerFactory,
      buildRunPayload: (id, { audio, sampleRate }) => {
        const copy = audio instanceof Float32Array ? audio.slice() : new Float32Array(audio || 0);
        return { message: { type: "run", id, audio: copy, sampleRate }, transfer: [copy.buffer] };
      },
      parseResult: (msg, fallbackDevice) => ({
        segments: Array.isArray(msg.segments) ? msg.segments : [],
        speakerIds: Array.isArray(msg.speakerIds) ? msg.speakerIds : [],
        durationSec: Number(msg.durationSec) || 0,
        frames: Number(msg.frames) || 0,
        activity: Array.isArray(msg.activity) ? msg.activity : [],
        speechFrames: Number(msg.speechFrames) || 0,
        overlapFrames: Number(msg.overlapFrames) || 0,
        ms: Number(msg.ms) || 0,
        device: msg.device || fallbackDevice,
      }),
    });
  }

  diarize(audio, sampleRate = SAMPLE_RATE) {
    return this.enqueueRun({ audio, sampleRate });
  }
}

export class MoonshineAsrStageClient extends FifoWorkerStageClient {
  constructor({ workerFactory = null } = {}) {
    super({
      label: "Moonshine Base ASR",
      modelId: MOONSHINE_MODEL_ID,
      workerUrl: MOONSHINE_WORKER_URL,
      workerFactory,
      buildRunPayload: (id, { audio, audioDur }) => {
        const copy = audio instanceof Float32Array ? audio.slice() : new Float32Array(audio || 0);
        return { message: { type: "run", id, audio: copy, audioDur }, transfer: [copy.buffer] };
      },
      parseResult: (msg, fallbackDevice) => ({
        text: String(msg.text || "").trim(),
        ms: Number(msg.ms) || 0,
        tokens: msg.tokens ?? null,
        tokPerSec: msg.tokPerSec ?? null,
        audioSec: Number(msg.audioSec) || 0,
        rtf: msg.rtf ?? null,
        speedup: msg.speedup ?? null,
        device: msg.device || fallbackDevice,
      }),
    });
  }

  transcribe(audio, audioDur) {
    return this.enqueueRun({ audio, audioDur: audioDur || (audio?.length || 0) / SAMPLE_RATE });
  }
}

// ── OPFS Project Draft Store (Graceful In-Memory Fallback When OPFS Unavailable) ────────────────

export class OpfsDraftStore {
  constructor({ getDirectory = null, dirName = "webai-podcast-studio-drafts" } = {}) {
    this._getDirectory = getDirectory ||
      (() =>
        typeof navigator !== "undefined" && typeof navigator.storage?.getDirectory === "function"
          ? navigator.storage.getDirectory()
          : Promise.reject(new Error("OPFS unavailable")));
    this._dirName = dirName;
    this._memory = new Map();
    this.backend = "pending";
  }

  _safeKey(sourceId) {
    return `${
      String(sourceId || "default").replace(/[^a-z0-9_-]+/gi, "-").slice(0, 64) || "default"
    }.json`;
  }

  async _openSubdir() {
    const root = await this._getDirectory();
    if (!root || typeof root.getDirectoryHandle !== "function") {
      throw new Error("OPFS root unavailable");
    }
    const dir = await root.getDirectoryHandle(this._dirName, { create: true });
    this.backend = "opfs";
    return dir;
  }

  async save(sourceId, draftPayload) {
    const key = this._safeKey(sourceId);
    const serialized = serializeProjectDraft({ sourceId, ...draftPayload });
    this._memory.set(key, serialized);
    try {
      const dir = await this._openSubdir();
      const handle = await dir.getFileHandle(key, { create: true });
      const writable = await handle.createWritable();
      await writable.write(serialized);
      await writable.close();
      return { backend: "opfs", bytes: serialized.length };
    } catch {
      this.backend = "memory";
      return { backend: "memory", bytes: serialized.length };
    }
  }

  async load(sourceId) {
    const key = this._safeKey(sourceId);
    try {
      const dir = await this._openSubdir();
      const handle = await dir.getFileHandle(key, { create: false });
      const file = await handle.getFile();
      const text = await file.text();
      return parseProjectDraft(text);
    } catch {
      if (this.backend === "pending") this.backend = "memory";
      const mem = this._memory.get(key);
      return mem ? parseProjectDraft(mem) : null;
    }
  }

  async clear(sourceId) {
    const key = this._safeKey(sourceId);
    this._memory.delete(key);
    try {
      const dir = await this._openSubdir();
      if (typeof dir.removeEntry === "function") {
        await dir.removeEntry(key);
      }
      return true;
    } catch {
      return false;
    }
  }
}

// ── Lifecycle-Safe Microphone Capture Controller (_startGen Abort & Track Teardown) ─────────────

function stopStreamTracks(stream) {
  if (!stream || typeof stream.getTracks !== "function") return;
  for (const track of stream.getTracks()) {
    try {
      track.stop();
    } catch { /* ignore */ }
  }
}

export class MicCaptureController {
  constructor({ getUserMedia = null, MediaRecorderCtor = null } = {}) {
    this._getUserMedia = getUserMedia ||
      ((constraints) => {
        if (typeof navigator === "undefined" || !navigator.mediaDevices?.getUserMedia) {
          return Promise.reject(
            new Error("Live microphone recording is unavailable in this browser or context."),
          );
        }
        return navigator.mediaDevices.getUserMedia(constraints);
      });
    this._MediaRecorderCtor = MediaRecorderCtor ||
      (typeof MediaRecorder !== "undefined" ? MediaRecorder : null);
    this._startGen = 0;
    this._starting = false;
    this._recording = false;
    this._unloaded = false;
    this._stream = null;
    this._recorder = null;
    this._chunks = [];
  }

  get recording() {
    return this._recording;
  }

  get starting() {
    return this._starting;
  }

  get active() {
    return this._recording || this._starting;
  }

  async start({ onComplete, onStateChange } = {}) {
    if (this._starting || this._recording || this._unloaded) {
      return { started: false, aborted: false };
    }
    if (!this._MediaRecorderCtor) {
      throw new Error("Live microphone recording is unavailable in this browser or context.");
    }

    const gen = ++this._startGen;
    this._starting = true;
    onStateChange?.();

    let stream = null;
    try {
      stream = await this._getUserMedia({ audio: true });
      // If aborted, unloaded, or superseded while permission dialog / getUserMedia was pending:
      if (gen !== this._startGen || this._unloaded) {
        stopStreamTracks(stream);
        this._starting = false;
        onStateChange?.();
        return { started: false, aborted: true };
      }

      const chunks = [];
      const recorder = new this._MediaRecorderCtor(stream);
      recorder.addEventListener("dataavailable", (e) => {
        if (gen !== this._startGen || this._unloaded) return;
        if (e?.data?.size > 0) chunks.push(e.data);
      });
      recorder.addEventListener("stop", () => {
        const isCurrent = gen === this._startGen && !this._unloaded;
        if (this._recorder === recorder) this._recorder = null;
        if (this._stream === stream) this._stream = null;
        this._recording = false;
        this._starting = false;
        stopStreamTracks(stream);
        onStateChange?.();
        if (isCurrent) {
          const blob = new Blob(chunks, { type: recorder.mimeType || "audio/webm" });
          void onComplete?.(blob, gen);
        }
      });

      this._stream = stream;
      this._recorder = recorder;
      this._chunks = chunks;
      recorder.start();
      this._starting = false;
      this._recording = true;
      onStateChange?.();
      return { started: true, aborted: false, gen };
    } catch (err) {
      stopStreamTracks(stream);
      if (this._stream === stream) this._stream = null;
      this._recorder = null;
      this._starting = false;
      this._recording = false;
      onStateChange?.();
      throw err;
    }
  }

  stop() {
    if (this._starting && !this._recording) {
      this.abort();
      return;
    }
    if (!this._recording || !this._recorder) return;
    try {
      this._recorder.stop();
    } catch {
      this.abort();
    }
  }

  abort({ unloaded = false } = {}) {
    this._startGen++;
    if (unloaded) this._unloaded = true;
    const rec = this._recorder;
    const stream = this._stream;
    this._recorder = null;
    this._stream = null;
    this._chunks = [];
    this._starting = false;
    this._recording = false;
    if (rec) {
      try {
        rec.stop();
      } catch { /* ignore */ }
    }
    stopStreamTracks(stream);
  }
}

// ── Snapshot-Stamped Local File Export Helpers ──────────────────────────────────────────────────

export function captureAudioExportSnapshot({ id, label, ext, trimmed, denoised }) {
  const safeId = String(id || "studio-clip").replace(/[^a-z0-9_-]+/gi, "-").replace(/^-|-$/g, "") ||
    "studio-clip";
  const safeExt = String(ext || "wav").replace(/[^a-z0-9]+/gi, "").toLowerCase() || "wav";
  const tags = [];
  if (denoised) tags.push("clean");
  if (trimmed) tags.push("trimmed");
  const suffix = tags.length ? `-${tags.join("-")}` : "";
  return Object.freeze({
    id: safeId,
    label: String(label || safeId),
    ext: safeExt,
    denoised: Boolean(denoised),
    trimmed: Boolean(trimmed),
    filename: `podcast-studio-${safeId}${suffix}.${safeExt}`,
    exportedAt: new Date().toISOString(),
  });
}

const activeDownloadUrls = new Map();

function triggerBlobDownload(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.append(a);
  a.click();
  a.remove();
  const timerId = setTimeout(() => {
    activeDownloadUrls.delete(url);
    URL.revokeObjectURL(url);
  }, 4000);
  activeDownloadUrls.set(url, timerId);
}

function revokeAllDownloadUrls() {
  for (const [url, timerId] of activeDownloadUrls) {
    clearTimeout(timerId);
    URL.revokeObjectURL(url);
  }
  activeDownloadUrls.clear();
}

export async function exportBlobWithSnapshot(
  buildBlob,
  snapshotInput,
  { deliver = triggerBlobDownload } = {},
) {
  const snap = captureAudioExportSnapshot(snapshotInput);
  const blob = await buildBlob(snap);
  deliver(blob, snap.filename);
  return snap;
}

// ── Design Tokens & Audio Decoding Helpers ──────────────────────────────────────────────────────

function resolveDesignTokens() {
  const cs = getComputedStyle(document.documentElement);
  const get = (name, fallback) => cs.getPropertyValue(name).trim() || fallback;
  return {
    color: get("--color", "rgb(25 24 22)"),
    background: get("--background", "rgb(249 248 244)"),
    bgSecondary: get("--bg-secondary", "rgb(242 239 232)"),
    bgRaised: get("--bg-raised", "rgb(255 255 255)"),
    border: get("--border", "rgb(226 221 211)"),
    borderStrong: get("--border-strong", "rgb(133 126 116)"),
    muted: get("--muted", "rgb(87 83 78)"),
    accent: get("--accent", "rgb(63 53 232)"),
    accentHover: get("--accent-hover", "rgb(49 40 204)"),
    accentInk: get("--accent-ink", "rgb(255 255 255)"),
    good: get("--good", "rgb(21 108 50)"),
    warn: get("--warn", "rgb(138 90 0)"),
    bad: get("--bad", "rgb(180 35 24)"),
    fontDisplay: get("--font-display", "Georgia, serif"),
    fontBody: get("--font-body", "system-ui, sans-serif"),
    fontMono: get("--font-mono", "ui-monospace, monospace"),
  };
}

function speakerColorFromTokens(speakerKey, tokens) {
  const idx = SPEAKER_TOKEN_SLOTS.findIndex((s) => s.id === speakerKey);
  const slot = SPEAKER_TOKEN_SLOTS[idx >= 0 ? idx : 0];
  const map = {
    "--accent": tokens.accent,
    "--good": tokens.good,
    "--warn": tokens.warn,
    "--bad": tokens.bad,
  };
  return map[slot.token] || tokens.accent;
}

let sharedDecodeCtx = null;

function getAudioContext() {
  if (!sharedDecodeCtx) {
    const AC = window.AudioContext || window.webkitAudioContext;
    sharedDecodeCtx = new AC();
  }
  if (sharedDecodeCtx.state === "suspended") {
    sharedDecodeCtx.resume().catch(() => {});
  }
  return sharedDecodeCtx;
}

async function decodeArrayBufferToMono16k(arrayBuffer) {
  if (!arrayBuffer || arrayBuffer.byteLength === 0) {
    throw new Error("Audio buffer is empty.");
  }
  const ctx = getAudioContext();
  const decoded = await ctx.decodeAudioData(arrayBuffer.slice(0));
  if (!decoded || decoded.length === 0 || decoded.duration <= 0) {
    throw new Error("Decoded audio has zero duration.");
  }
  const cappedDuration = Math.min(decoded.duration, MAX_UPLOAD_DURATION_SEC);
  const wasCapped = decoded.duration > MAX_UPLOAD_DURATION_SEC;
  const targetFrames = Math.max(1, Math.ceil(cappedDuration * SAMPLE_RATE));
  const off = new OfflineAudioContext(1, targetFrames, SAMPLE_RATE);
  const src = off.createBufferSource();
  src.buffer = decoded;
  src.connect(off.destination);
  src.start(0, 0, cappedDuration);
  const rendered = await off.startRendering();
  return {
    pcm: rendered.getChannelData(0).slice(),
    durationSec: targetFrames / SAMPLE_RATE,
    originalDurationSec: decoded.duration,
    wasCapped,
  };
}

// ── Main Interactive Studio Controller ──────────────────────────────────────────────────────────

export async function initPodcastStudio({ createModelLoader, createModelPack }) {
  const $ = (id) => document.getElementById(id);

  // Stage action & preset DOM
  const presetStrip = $("presetStrip");
  const runAllBtn = $("runAllBtn");
  const runDenoiseBtn = $("runDenoiseBtn");
  const runSegmentBtn = $("runSegmentBtn");
  const runAsrBtn = $("runAsrBtn");
  const uploadBtn = $("uploadBtn");
  const fileInput = $("fileInput");
  const micBtn = $("micBtn");
  const stageStatus = $("stageStatus");
  const pipelineProgress = $("pipelineProgress");
  const deckBeacon = $("deckBeacon");
  const deckBeaconText = $("deckBeaconText");
  const loudnessSnrVal = $("loudnessSnrVal");
  const loudnessFloorVal = $("loudnessFloorVal");
  const loudnessSavedVal = $("loudnessSavedVal");

  // Multitrack canvas & transport DOM
  const stageFrame = $("stageFrame");
  const timelineCanvas = $("timelineCanvas");
  const timelineCtx = timelineCanvas.getContext("2d");
  const playBtn = $("playBtn");
  const stopBtn = $("stopBtn");
  const rewindBtn = $("rewindBtn");
  const monitorOriginalBtn = $("monitorOriginalBtn");
  const monitorCleanBtn = $("monitorCleanBtn");
  const trimPlaybackBtn = $("trimPlaybackBtn");
  const speedSelect = $("speedSelect");
  const playheadReadout = $("playheadReadout");
  const sourceCaption = $("sourceCaption");

  // Live 0 ms DSP sliders
  const vadThresholdInput = $("vadThresholdInput");
  const vadThresholdOut = $("vadThresholdOut");
  const silenceCutInput = $("silenceCutInput");
  const silenceCutOut = $("silenceCutOut");
  const keepPauseInput = $("keepPauseInput");
  const keepPauseOut = $("keepPauseOut");
  const trimSavingsBadge = $("trimSavingsBadge");

  // Speaker rename, find, transcript & OPFS DOM
  const speakerRoster = $("speakerRoster");
  const renamePopover = $("renamePopover");
  const renameFields = $("renameFields");
  const renameCloseBtn = $("renameCloseBtn");
  const transcriptFindInput = $("transcriptFindInput");
  const findCountOut = $("findCountOut");
  const draftStatusBadge = $("draftStatusBadge");
  const resetDraftBtn = $("resetDraftBtn");
  const subtitlePreviewRibbon = $("subtitlePreviewRibbon");
  const transcriptList = $("transcriptList");

  // Export buttons
  const dlWavBtn = $("dlWavBtn");
  const dlSrtBtn = $("dlSrtBtn");
  const dlVttBtn = $("dlVttBtn");
  const dlMdBtn = $("dlMdBtn");
  const dlCsvBtn = $("dlCsvBtn");
  const dlJsonBtn = $("dlJsonBtn");
  const copySrtBtn = $("copySrtBtn");

  // Telemetry tiles
  const mStages = $("mStages");
  const mDenoise = $("mDenoise");
  const mSilence = $("mSilence");
  const mSpeakers = $("mSpeakers");
  const mAsrSpeed = $("mAsrSpeed");
  const mLatency = $("mLatency");

  const gtcrnClient = new GtcrnStageClient();
  const vadClient = new SileroVadStageClient();
  const diarClient = new PyannoteDiarizeStageClient();
  const asrClient = new MoonshineAsrStageClient();
  const draftStore = new OpfsDraftStore();
  const micController = new MicCaptureController();

  const prefersReducedMotion = () =>
    typeof window !== "undefined" &&
    Boolean(window.matchMedia?.("(prefers-reduced-motion: reduce)").matches);

  // Loaded & busy states per stage
  const ready = { gtcrn: false, vad: false, diar: false, asr: false };
  const busy = { gtcrn: false, vad: false, diar: false, asr: false };
  const anyBusy = () => busy.gtcrn || busy.vad || busy.diar || busy.asr;

  let sampleSeq = 0;
  let sourceApplySeq = 0;
  let runSeq = 0;
  let pendingReadyRerun = false;
  let activeRunBanner = "";
  let draftSaveTimer = null;
  let pageUnloading = false;

  // Cached decoded repo audio clips (fetched once on demand, 0 duplicate downloads)
  const repoSourceCache = new Map();

  // Active clip state
  let currentSource = null; // { id, label, rawPcm, cleanRefPcm, durationSec, isUpload, caption, defaultSpeakerNames }
  let rawEnvelope = null;
  let enhancedEnvelope = null;

  // Per-stage neural outputs
  let stage1Result = null; // { enhanced, frames, ms, device }
  let stage2Result = null; // { probs, frameSec, segments, speechRatio, ms, device }
  let stage3Result = null; // { segments, speakerIds, activity, speechFrames, overlapFrames, ms, device }
  let stage4Result = null; // { totalMs, totalSpeechSec, rtf, device, turnsTranscribed }

  let denoiseMetrics = null;
  let vadSegments = [];
  let trimPlan = null;
  let turns = [];
  let speakerNames = {
    "spk-0": "Host",
    "spk-1": "Guest",
    "spk-2": "Speaker C",
    "spk-3": "Speaker D",
  };
  let turnEdits = {}; // { [turnId]: { text?: string, speakerKey?: string } }

  // Live 0 ms studio settings
  let monitorMode = "original"; // "original" | "clean"
  let silenceTrimEnabled = true;
  let vadThreshold = 0.45;
  let minSilenceGapSec = 0.6;
  let keepPauseSec = 0.18;
  let playbackRate = 1.0;
  let searchQuery = "";

  // Web Audio live playback & mic capture state
  let playing = false;
  let playSource = null;
  let playTrackMode = "raw"; // "raw" | "trimmed"
  let playStartOffsetSec = 0; // offset in the active playback buffer
  let playStartCtxTime = 0;
  let playheadRawSec = 0;
  let playRaf = null;
  let isScrubbing = false;

  const isMicActive = () => micController.active;

  function clearPendingDraftSave() {
    if (draftSaveTimer) {
      clearTimeout(draftSaveTimer);
      draftSaveTimer = null;
    }
  }

  function setStatus(text, cls = "") {
    stageStatus.textContent = text;
    stageStatus.className = cls ? `status ${cls}` : "status";
  }

  function workingPcm() {
    if (stage1Result?.enhanced && stage1Result.enhanced.length > 0) return stage1Result.enhanced;
    return currentSource?.rawPcm || null;
  }

  function activeAuditionRawPcm() {
    if (monitorMode === "clean" && stage1Result?.enhanced) return stage1Result.enhanced;
    return currentSource?.rawPcm || null;
  }

  function mapTrimmedToRawTime(trimmedTime) {
    if (!trimPlan || !trimPlan.enabled || !trimPlan.keptRanges?.length) {
      return clampNumber(trimmedTime, 0, currentSource?.durationSec || 0, 0);
    }
    const t = Math.max(0, trimmedTime);
    for (const r of trimPlan.keptRanges) {
      if (t <= r.trimEnd + 1e-6) {
        return clampNumber(r.rawStart + (t - r.trimStart), r.rawStart, r.rawEnd, r.rawStart);
      }
    }
    return currentSource?.durationSec || 0;
  }

  function currentRawPlayhead() {
    if (!currentSource) return 0;
    if (playing && sharedDecodeCtx) {
      const elapsed = (sharedDecodeCtx.currentTime - playStartCtxTime) * playbackRate;
      const trackPos = Math.max(0, playStartOffsetSec + elapsed);
      if (playTrackMode === "trimmed") {
        return mapTrimmedToRawTime(trackPos);
      }
      return clampNumber(trackPos, 0, currentSource.durationSec, 0);
    }
    return clampNumber(playheadRawSec, 0, currentSource.durationSec, 0);
  }

  function stopPlayback({ resetToStart = false } = {}) {
    if (playSource) {
      try {
        playSource.onended = null;
        playSource.stop();
        playSource.disconnect();
      } catch { /* already stopped */ }
      playSource = null;
    }
    if (playing) {
      playheadRawSec = resetToStart ? 0 : currentRawPlayhead();
      playing = false;
    } else if (resetToStart) {
      playheadRawSec = 0;
    }
    if (playRaf !== null) {
      cancelAnimationFrame(playRaf);
      playRaf = null;
    }
    syncTransportUi();
    drawTimeline();
  }

  function startPlayback(fromRawSec = playheadRawSec) {
    const basePcm = activeAuditionRawPcm();
    if (!basePcm || !basePcm.length || !currentSource) return;
    stopPlayback({ resetToStart: false });

    const useTrimmed = Boolean(
      silenceTrimEnabled && trimPlan?.enabled && trimPlan.cuts?.length > 0,
    );
    const playPcm = useTrimmed ? renderTrimmedPcm(basePcm, SAMPLE_RATE, trimPlan) : basePcm;
    if (!playPcm.length) return;

    const ctx = getAudioContext();
    const audioBuf = ctx.createBuffer(1, playPcm.length, SAMPLE_RATE);
    audioBuf.getChannelData(0).set(playPcm);

    const src = ctx.createBufferSource();
    src.buffer = audioBuf;
    src.playbackRate.value = playbackRate;
    src.connect(ctx.destination);

    const rawStart = fromRawSec >= currentSource.durationSec - 0.05 ? 0 : Math.max(0, fromRawSec);
    const trackDuration = playPcm.length / SAMPLE_RATE;
    const trackOffset = useTrimmed
      ? clampNumber(trimPlan.mapRawToTrimmedTime(rawStart), 0, Math.max(0, trackDuration - 0.04), 0)
      : clampNumber(rawStart, 0, Math.max(0, trackDuration - 0.04), 0);

    playTrackMode = useTrimmed ? "trimmed" : "raw";
    playStartOffsetSec = trackOffset;
    playStartCtxTime = ctx.currentTime;
    playheadRawSec = rawStart;
    playing = true;
    playSource = src;

    src.onended = () => {
      if (playSource === src) {
        playSource = null;
        playing = false;
        playheadRawSec = 0;
        if (playRaf !== null) {
          cancelAnimationFrame(playRaf);
          playRaf = null;
        }
        syncTransportUi();
        drawTimeline();
      }
    };

    src.start(0, trackOffset);
    syncTransportUi();

    const tick = () => {
      if (!playing) {
        playRaf = null;
        return;
      }
      playheadRawSec = currentRawPlayhead();
      syncPlayheadReadout();
      highlightActiveTurnCard();
      drawTimeline();
      playRaf = requestAnimationFrame(tick);
    };
    playRaf = requestAnimationFrame(tick);
  }

  function syncPlayheadReadout() {
    const dur = currentSource?.durationSec || 0;
    const pos = clampNumber(playheadRawSec, 0, dur, 0);
    playheadReadout.textContent = `${formatDisplayTime(pos)} / ${formatDisplayTime(dur)}`;
    timelineCanvas.setAttribute("aria-valuemax", dur.toFixed(2));
    timelineCanvas.setAttribute("aria-valuenow", pos.toFixed(2));
    const activeTurn = findTurnAtTime(pos);
    const spkLabel = activeTurn
      ? ` · ${resolveSpeakerName(activeTurn.speakerKey, speakerNames)}`
      : "";
    timelineCanvas.setAttribute(
      "aria-valuetext",
      `${formatDisplayTime(pos)} of ${formatDisplayTime(dur)}${spkLabel}`,
    );
  }

  function findTurnAtTime(t) {
    for (const turn of turns) {
      if (t >= turn.start - 0.05 && t <= turn.end + 0.05) return turn;
    }
    return null;
  }

  function highlightActiveTurnCard() {
    const active = findTurnAtTime(playheadRawSec);
    for (const card of transcriptList.querySelectorAll(".turn-card")) {
      const isCurrent = Boolean(active && card.dataset.turnId === active.id);
      card.classList.toggle("is-playing", isCurrent);
    }
  }

  // ── Recompute Derived Segments, Silence Trim & Turns (0 ms Instant Slider Update) ─────────────

  function applyDraftEditsToTurns() {
    for (const turn of turns) {
      const edit = turnEdits[turn.id];
      if (!edit) continue;
      if (typeof edit.text === "string") turn.text = edit.text;
      if (typeof edit.speakerKey === "string") turn.speakerKey = edit.speakerKey;
    }
  }

  function recomputeDerivedState({ preserveText = true } = {}) {
    if (!currentSource) {
      vadSegments = [];
      trimPlan = null;
      denoiseMetrics = null;
      return;
    }

    denoiseMetrics = measureDenoiseMetrics({
      rawPcm: currentSource.rawPcm,
      enhancedPcm: stage1Result?.enhanced || null,
      cleanRefPcm: currentSource.cleanRefPcm || null,
      sampleRate: SAMPLE_RATE,
    });

    if (stage2Result?.probs?.length) {
      vadSegments = deriveVadSegmentsFromProbs(stage2Result.probs, stage2Result.frameSec, {
        threshold: vadThreshold,
        minSpeechMs: 220,
        minSilenceMs: 140,
        speechPadMs: 45,
      });
    } else {
      vadSegments = [];
    }

    const prevTurnsSnapshot = preserveText ? turns.map((t) => ({ ...t })) : [];

    const speechForTrim = vadSegments.length
      ? vadSegments
      : stage3Result?.segments?.length
      ? stage3Result.segments
      : [];

    trimPlan = computeSilenceTrimPlan({
      durationSec: currentSource.durationSec,
      speechSegments: speechForTrim,
      enabled: silenceTrimEnabled,
      minGapSec: minSilenceGapSec,
      keepPauseSec,
    });

    // Rebuild fused speaker turns whenever VAD or Diarization data exists (or fallback single turn if ASR ran)
    if (vadSegments.length || stage3Result?.segments?.length) {
      let fused = fuseVadAndDiarization({
        vadSegments,
        diarSegments: stage3Result?.segments || [],
        durationSec: currentSource.durationSec,
        minTurnSec: 0.22,
        mergeGapSec: 0.35,
      });
      if (preserveText && prevTurnsSnapshot.length) {
        fused = preserveTranscriptsByOverlap(prevTurnsSnapshot, fused);
      }
      turns = fused;
      applyDraftEditsToTurns();
    } else if (!turns.length) {
      turns = [];
    }
  }

  function scheduleDraftSave() {
    if (!currentSource || pageUnloading) return;
    clearPendingDraftSave();
    // Snapshot all draft state AT SCHEDULE TIME so rapid preset switching can never overwrite a new clip
    const snapshot = {
      sourceId: currentSource.id,
      speakerNames: { ...speakerNames },
      turnEdits: Object.fromEntries(
        Object.entries(turnEdits).map(([k, v]) => [k, v ? { ...v } : v]),
      ),
      silenceTrim: {
        enabled: silenceTrimEnabled,
        minGapSec: minSilenceGapSec,
        keepPauseSec,
        vadThreshold,
      },
    };
    draftSaveTimer = setTimeout(async () => {
      draftSaveTimer = null;
      if (pageUnloading) return;
      const res = await draftStore.save(snapshot.sourceId, {
        speakerNames: snapshot.speakerNames,
        turnEdits: snapshot.turnEdits,
        silenceTrim: snapshot.silenceTrim,
      });
      if (!pageUnloading && currentSource?.id === snapshot.sourceId) {
        draftStatusBadge.textContent = res.backend === "opfs"
          ? `OPFS draft saved (${res.bytes} B)`
          : `Session draft saved (${res.bytes} B · memory fallback)`;
      }
    }, 240);
  }

  // ── UI Sync & Safe DOM Renderers (ZERO .innerHTML) ────────────────────────────────────────────

  function syncTransportUi() {
    const hasAudio = Boolean(currentSource?.rawPcm?.length);
    const hasEnhanced = Boolean(stage1Result?.enhanced?.length);
    const hasCuts = Boolean(trimPlan?.cuts?.length);
    const micBusy = isMicActive();

    playBtn.disabled = !hasAudio || micBusy;
    stopBtn.disabled = !playing && !micBusy;
    rewindBtn.disabled = !hasAudio || micBusy;
    playBtn.textContent = playing ? "Pause" : "Play";
    playBtn.setAttribute("aria-pressed", String(playing));

    monitorOriginalBtn.disabled = !hasAudio;
    monitorCleanBtn.disabled = !hasEnhanced;
    monitorOriginalBtn.classList.toggle("active", monitorMode === "original");
    monitorOriginalBtn.setAttribute("aria-pressed", String(monitorMode === "original"));
    monitorCleanBtn.classList.toggle("active", monitorMode === "clean" && hasEnhanced);
    monitorCleanBtn.setAttribute("aria-pressed", String(monitorMode === "clean" && hasEnhanced));

    trimPlaybackBtn.disabled = !hasAudio;
    trimPlaybackBtn.setAttribute("aria-checked", String(silenceTrimEnabled));
    trimPlaybackBtn.classList.toggle("active", silenceTrimEnabled);
    trimPlaybackBtn.textContent = silenceTrimEnabled
      ? hasCuts ? `Trim silence: On (−${trimPlan.savedSec.toFixed(1)}s)` : "Trim silence: On"
      : "Trim silence: Off";

    micBtn.textContent = micController.recording
      ? "Stop Mic"
      : micController.starting
      ? "Cancel Mic"
      : "Record Mic";
    micBtn.setAttribute("aria-pressed", String(micBusy));
    micBtn.classList.toggle("is-recording", micController.recording);

    syncPlayheadReadout();
  }

  let packBar = null;
  const stageLoaders = {};
  let packing = false;
  let packPercent = null;
  let pendingRunMode = null;

  function syncControls() {
    const isBusy = anyBusy();
    const micBusy = isMicActive();
    const hasAudio = Boolean(currentSource?.rawPcm?.length);
    const gUp = ready.gtcrn && gtcrnClient.ready;
    const vUp = ready.vad && vadClient.ready;
    const dUp = ready.diar && diarClient.ready;
    const aUp = ready.asr && asrClient.ready;
    const anyReady = gUp || vUp || dUp || aUp;
    const allReady = gUp && vUp && dUp && aUp;

    // Never leave the primary mastering CTA dead on a fresh visit: trigger pack download + auto-run.
    runAllBtn.disabled = !hasAudio || isBusy || micBusy || packing;
    runDenoiseBtn.disabled = !hasAudio || isBusy || micBusy || packing;
    runSegmentBtn.disabled = !hasAudio || isBusy || micBusy || packing;
    runAsrBtn.disabled = !hasAudio || isBusy || micBusy || packing;

    fileInput.disabled = isBusy || micBusy;
    uploadBtn.disabled = isBusy || micBusy;

    const readyCount = [gUp, vUp, dUp, aUp].filter(Boolean).length;
    if (packing) {
      runAllBtn.textContent = packPercent != null
        ? `Loading AI… (${packPercent}%)`
        : "Loading Local Models…";
    } else if (allReady) {
      runAllBtn.textContent = "Clean & Transcribe";
    } else if (anyReady) {
      runAllBtn.textContent = `Run ${readyCount} Ready Model${readyCount === 1 ? "" : "s"}`;
    } else {
      runAllBtn.textContent = `Enable AI & Clean (~${TOTAL_BUNDLE_SIZE_MB} MB)`;
    }

    runDenoiseBtn.textContent = gUp ? "Denoise" : `Denoise (~${GTCRN_SIZE_MB} MB)`;
    runSegmentBtn.textContent = (vUp || dUp)
      ? "Detect Speakers"
      : `Detect Speakers (~${SILERO_VAD_SIZE_MB + PYANNOTE_SIZE_MB} MB)`;
    runAsrBtn.textContent = aUp ? "Transcribe" : `Transcribe (~${MOONSHINE_SIZE_MB} MB)`;

    if (deckBeacon && deckBeaconText) {
      if (micBusy) {
        deckBeacon.dataset.state = "recording";
        deckBeaconText.textContent = "Recording Mic";
      } else if (isBusy || packing) {
        deckBeacon.dataset.state = "busy";
        deckBeaconText.textContent = packing ? "Downloading AI" : "Mastering";
      } else if (anyReady) {
        deckBeacon.dataset.state = "ready";
        deckBeaconText.textContent = allReady ? "4/4 Ready" : `${readyCount}/4 Ready`;
      } else {
        deckBeacon.dataset.state = "idle";
        deckBeaconText.textContent = "Local Deck";
      }
    }

    vadThresholdOut.textContent = vadThreshold.toFixed(2);
    silenceCutOut.textContent = `${minSilenceGapSec.toFixed(2)} s`;
    keepPauseOut.textContent = `${keepPauseSec.toFixed(2)} s`;

    if (trimPlan && trimPlan.enabled && trimPlan.savedSec > 0.05) {
      trimSavingsBadge.textContent = `Cuts ${trimPlan.cuts.length} pause${
        trimPlan.cuts.length === 1 ? "" : "s"
      } · −${trimPlan.savedSec.toFixed(2)} s (${trimPlan.savedPct.toFixed(0)}% shorter)`;
    } else if (stage2Result || stage3Result) {
      trimSavingsBadge.textContent = silenceTrimEnabled
        ? "No long silences above threshold"
        : "Silence trimming off (full duration)";
    } else {
      trimSavingsBadge.textContent = "Run voice detection to measure silence cuts";
    }

    const hasTurns = turns.length > 0;
    const hasText = turns.some((t) => t.text && t.text.trim().length > 0);
    dlWavBtn.disabled = !hasAudio || isBusy;
    dlSrtBtn.disabled = !hasText || isBusy;
    dlVttBtn.disabled = !hasText || isBusy;
    copySrtBtn.disabled = !hasText || isBusy;
    dlMdBtn.disabled = !hasTurns || isBusy;
    dlCsvBtn.disabled = !hasTurns || isBusy;
    dlJsonBtn.disabled = !hasAudio || isBusy;

    syncTransportUi();
  }

  function updateTelemetryUi() {
    const activeNames = [
      stage1Result ? "GTCRN" : null,
      stage2Result ? "VAD" : null,
      stage3Result ? "Pyannote" : null,
      stage4Result ? "Moonshine" : null,
    ].filter(Boolean);
    mStages.textContent = activeNames.length
      ? `${activeNames.length}/4 (${activeNames.join("+")})`
      : "Waiting";

    if (denoiseMetrics?.hasEnhanced) {
      const floorStr = denoiseMetrics.noiseFloorDropDb != null
        ? `${denoiseMetrics.noiseFloorDropDb >= 0 ? "−" : "+"}${
          Math.abs(denoiseMetrics.noiseFloorDropDb).toFixed(1)
        } dB floor`
        : "";
      const snrStr = denoiseMetrics.snrGainDb != null
        ? `${denoiseMetrics.snrGainDb >= 0 ? "+" : ""}${denoiseMetrics.snrGainDb.toFixed(1)} dB SNR`
        : "";
      mDenoise.textContent = [snrStr, floorStr].filter(Boolean).join(" · ") || "Cleaned";
      if (loudnessSnrVal) loudnessSnrVal.textContent = snrStr || "Cleaned";
      if (loudnessFloorVal) loudnessFloorVal.textContent = floorStr || "Measured";
    } else {
      mDenoise.textContent = "—";
      if (loudnessSnrVal) loudnessSnrVal.textContent = "Awaiting denoise";
      if (loudnessFloorVal) loudnessFloorVal.textContent = "—";
    }

    if (stage2Result && trimPlan) {
      const speechPct = Math.round((stage2Result.speechRatio || 0) * 100);
      mSilence.textContent = trimPlan.savedSec > 0.05
        ? `${speechPct}% speech · −${trimPlan.savedSec.toFixed(1)} s cut`
        : `${speechPct}% speech (${vadSegments.length} segs)`;
      if (loudnessSavedVal) {
        loudnessSavedVal.textContent = trimPlan.savedSec > 0.05
          ? `−${trimPlan.savedSec.toFixed(1)} s (${trimPlan.savedPct.toFixed(0)}%)`
          : `${speechPct}% speech`;
      }
    } else {
      mSilence.textContent = "—";
      if (loudnessSavedVal) loudnessSavedVal.textContent = "—";
    }

    if (stage3Result) {
      const nSpk = new Set(turns.map((t) => t.speakerKey)).size || stage3Result.speakerIds.length;
      const ovPct = stage3Result.frames
        ? ((stage3Result.overlapFrames / stage3Result.frames) * 100).toFixed(1)
        : "0.0";
      mSpeakers.textContent = `${nSpk} speaker${nSpk === 1 ? "" : "s"} · ${ovPct}% overlap`;
    } else {
      mSpeakers.textContent = "—";
    }

    if (stage4Result && stage4Result.totalMs > 0) {
      const rtf = stage4Result.rtf != null ? `${stage4Result.rtf.toFixed(2)}× RTF` : "";
      mAsrSpeed.textContent = `${stage4Result.turnsTranscribed} turns · ${
        rtf || `${stage4Result.totalMs} ms`
      }`;
    } else {
      mAsrSpeed.textContent = "—";
    }

    const lParts = [];
    if (stage1Result) lParts.push(`D ${stage1Result.ms}ms`);
    if (stage2Result) lParts.push(`V ${stage2Result.ms}ms`);
    if (stage3Result) lParts.push(`P ${stage3Result.ms}ms`);
    if (stage4Result) lParts.push(`A ${stage4Result.totalMs}ms`);
    mLatency.textContent = lParts.length ? lParts.join(" · ") : "—";
  }

  function activeSpeakerKeys() {
    const keys = new Set();
    for (const t of turns) keys.add(t.speakerKey);
    if (!keys.size) {
      keys.add("spk-0");
      keys.add("spk-1");
    }
    return [...keys].sort();
  }

  function renderSpeakerRoster() {
    const stats = computeSpeakerStats(turns, speakerNames);
    const statMap = new Map(stats.map((s) => [s.speakerKey, s]));
    const keys = activeSpeakerKeys();

    speakerRoster.replaceChildren();
    renameFields.replaceChildren();

    for (const spkKey of keys) {
      const st = statMap.get(spkKey);
      const name = resolveSpeakerName(spkKey, speakerNames);
      const slotIdx = SPEAKER_TOKEN_SLOTS.findIndex((s) => s.id === spkKey);
      const cls = `spk-slot-${Math.max(0, slotIdx)}`;

      // Inline quick-rename pill inside roster bar
      const pill = document.createElement("div");
      pill.className = `speaker-pill ${cls}`;

      const dot = document.createElement("span");
      dot.className = "speaker-dot";
      dot.setAttribute("aria-hidden", "true");

      const lbl = document.createElement("label");
      lbl.className = "visually-hidden";
      lbl.htmlFor = `inline-spk-${spkKey}`;
      lbl.textContent = `Rename ${spkKey} globally`;

      const inp = document.createElement("input");
      inp.type = "text";
      inp.id = `inline-spk-${spkKey}`;
      inp.className = "speaker-inline-input";
      inp.value = name;
      inp.maxLength = 24;
      inp.dataset.speakerKey = spkKey;
      inp.setAttribute("aria-label", `Global name for ${name}`);
      inp.addEventListener("input", () => {
        renameSpeakerGlobally(spkKey, inp.value, { skipElement: inp });
      });

      const meta = document.createElement("span");
      meta.className = "speaker-meta";
      meta.textContent = st ? `${st.talkSec.toFixed(1)}s · ${Math.round(st.sharePct)}%` : "ready";

      pill.append(dot, lbl, inp, meta);
      speakerRoster.append(pill);

      // Mirror input inside native Popover API rename dialog
      const popRow = document.createElement("div");
      popRow.className = "popover-field";
      const popLbl = document.createElement("label");
      popLbl.htmlFor = `pop-spk-${spkKey}`;
      popLbl.textContent = `${
        SPEAKER_TOKEN_SLOTS[Math.max(0, slotIdx)]?.defaultName || spkKey
      } display name`;
      const popInp = document.createElement("input");
      popInp.type = "text";
      popInp.id = `pop-spk-${spkKey}`;
      popInp.value = name;
      popInp.maxLength = 24;
      popInp.dataset.speakerKey = spkKey;
      popInp.addEventListener("input", () => {
        renameSpeakerGlobally(spkKey, popInp.value, { skipElement: popInp });
      });
      popRow.append(popLbl, popInp);
      renameFields.append(popRow);
    }
  }

  function renameSpeakerGlobally(speakerKey, rawValue, { skipElement = null } = {}) {
    const { speakerKey: safeKey, name: safeName } = validateSpeakerRename(speakerKey, rawValue);
    speakerNames[safeKey] = safeName;

    // Safe DOM iteration (zero CSS selector interpolation — immune to selector injection!)
    for (const inp of document.querySelectorAll("input[data-speaker-key]")) {
      if (inp.dataset.speakerKey === safeKey && inp !== skipElement) {
        inp.value = safeName;
      }
    }
    for (const opt of transcriptList.querySelectorAll("select.turn-speaker-select option")) {
      if (opt.value === safeKey) opt.textContent = safeName;
    }
    renderSubtitlePreviewRibbon();
    drawTimeline();
    scheduleDraftSave();
    return { speakerKey: safeKey, name: safeName };
  }

  // CSS Custom Highlight API instant transcript find across live subtitle readout (zero DOM mutation!)
  function applyCustomHighlights() {
    const query = searchQuery.trim().toLowerCase();
    const supportsHighlights = typeof CSS !== "undefined" && CSS.highlights &&
      typeof Highlight === "function";
    if (supportsHighlights) {
      CSS.highlights.delete("podcast-find");
    }
    if (!query) {
      findCountOut.textContent = turns.length ? `${turns.length} turns` : "";
      return;
    }

    const walker = document.createTreeWalker(subtitlePreviewRibbon, NodeFilter.SHOW_TEXT);
    const ranges = [];
    let node = walker.nextNode();
    while (node) {
      const hay = node.nodeValue.toLowerCase();
      let idx = hay.indexOf(query);
      while (idx !== -1) {
        const range = new Range();
        range.setStart(node, idx);
        range.setEnd(node, idx + query.length);
        ranges.push(range);
        idx = hay.indexOf(query, idx + query.length);
      }
      node = walker.nextNode();
    }

    if (supportsHighlights && ranges.length) {
      const hl = new Highlight(...ranges);
      CSS.highlights.set("podcast-find", hl);
    }
    findCountOut.textContent = `${ranges.length} match${ranges.length === 1 ? "" : "es"}`;
  }

  function renderSubtitlePreviewRibbon() {
    subtitlePreviewRibbon.replaceChildren();
    if (!turns.length) {
      const empty = document.createElement("p");
      empty.className = "muted";
      empty.textContent =
        "Run the studio pipeline to populate synchronized speaker subtitles with instant CSS Custom Highlight search.";
      subtitlePreviewRibbon.append(empty);
      applyCustomHighlights();
      return;
    }
    for (const turn of turns) {
      const span = document.createElement("span");
      span.className = "preview-cue";
      const spk = resolveSpeakerName(turn.speakerKey, speakerNames);
      const txt = String(turn.text || "").trim() || "(awaiting Moonshine ASR transcript)";
      span.textContent = `[${spk}] ${txt} `;
      subtitlePreviewRibbon.append(span);
    }
    applyCustomHighlights();
  }

  function renderTranscriptEditor() {
    transcriptList.replaceChildren();
    const keys = activeSpeakerKeys();

    if (!turns.length) {
      const empty = document.createElement("p");
      empty.className = "muted empty-transcript";
      empty.textContent =
        "Set up at least one local model below and run Clean & Transcribe — speaker turns, timestamps, and editable captions will appear here.";
      transcriptList.append(empty);
      renderSubtitlePreviewRibbon();
      return;
    }

    for (const turn of turns) {
      const slotIdx = Math.max(0, SPEAKER_TOKEN_SLOTS.findIndex((s) => s.id === turn.speakerKey));
      const card = document.createElement("article");
      card.className = `turn-card spk-slot-${slotIdx}`;
      card.dataset.turnId = turn.id;

      const head = document.createElement("div");
      head.className = "turn-head";

      // Clickable timecode seek & audition button (>= 44px tap target)
      const playTurnBtn = document.createElement("button");
      playTurnBtn.type = "button";
      playTurnBtn.className = "secondary turn-jump-btn";
      const mappedStart = trimPlan?.enabled ? trimPlan.mapRawToTrimmedTime(turn.start) : turn.start;
      const mappedEnd = trimPlan?.enabled ? trimPlan.mapRawToTrimmedTime(turn.end) : turn.end;
      playTurnBtn.textContent = `▶ ${formatDisplayTime(mappedStart)} – ${
        formatDisplayTime(mappedEnd)
      }`;
      playTurnBtn.setAttribute(
        "aria-label",
        `Play turn ${turn.index} from ${formatDisplayTime(mappedStart)} to ${
          formatDisplayTime(mappedEnd)
        }`,
      );
      playTurnBtn.addEventListener("click", () => {
        playheadRawSec = turn.start;
        startPlayback(turn.start);
      });

      // Per-turn speaker assignment selector
      const spkSelect = document.createElement("select");
      spkSelect.className = "turn-speaker-select";
      spkSelect.setAttribute("aria-label", `Speaker for turn ${turn.index}`);
      for (const k of keys) {
        const opt = document.createElement("option");
        opt.value = k;
        opt.textContent = resolveSpeakerName(k, speakerNames);
        if (k === turn.speakerKey) opt.selected = true;
        spkSelect.append(opt);
      }
      spkSelect.addEventListener("change", () => {
        turn.speakerKey = spkSelect.value;
        turnEdits[turn.id] = { ...(turnEdits[turn.id] || {}), speakerKey: turn.speakerKey };
        const nextSlot = Math.max(
          0,
          SPEAKER_TOKEN_SLOTS.findIndex((s) => s.id === turn.speakerKey),
        );
        card.className = `turn-card spk-slot-${nextSlot}`;
        renderSpeakerRoster();
        renderSubtitlePreviewRibbon();
        updateTelemetryUi();
        drawTimeline();
        scheduleDraftSave();
      });

      const meta = document.createElement("span");
      meta.className = "turn-meta";
      const metaBits = [`Turn #${turn.index}`, `${Math.round((turn.confidence ?? 1) * 100)}% conf`];
      if (turn.asrMs != null) metaBits.push(`${turn.asrMs} ms ASR`);
      if (turn.hasOverlap) metaBits.push("overlap");
      meta.textContent = metaBits.join(" · ");

      head.append(playTurnBtn, spkSelect, meta);

      const label = document.createElement("label");
      label.className = "visually-hidden";
      label.htmlFor = `turn-text-${turn.id}`;
      label.textContent = `Transcript text for turn ${turn.index}`;

      const textarea = document.createElement("textarea");
      textarea.id = `turn-text-${turn.id}`;
      textarea.className = "turn-textarea";
      textarea.rows = 2;
      textarea.value = turn.text || "";
      textarea.placeholder = ready.asr
        ? "Click Run or Transcribe Turns to run Moonshine Base ASR, or type captions manually…"
        : "Set up the transcription model below to auto-transcribe, or type captions manually…";
      textarea.addEventListener("input", () => {
        turn.text = textarea.value;
        turnEdits[turn.id] = { ...(turnEdits[turn.id] || {}), text: turn.text };
        renderSubtitlePreviewRibbon();
        syncControls();
        drawTimeline();
        scheduleDraftSave();
      });

      card.append(head, label, textarea);
      transcriptList.append(card);
    }

    renderSubtitlePreviewRibbon();
    highlightActiveTurnCard();
  }

  // ── HiDPI DPR Dual-Layer Waveform, VAD & Diarization Studio Canvas ────────────────────────────

  function drawRoundedPill(
    ctx,
    x,
    y,
    text,
    tokens,
    { fill = null, fg = null, maxWidth = 260, fontSize = 11 } = {},
  ) {
    ctx.save();
    ctx.font = `600 ${fontSize}px ${tokens.fontMono}`;
    const padX = 8;
    const h = Math.max(22, fontSize + 10);
    const measured = ctx.measureText(text).width;
    const w = Math.min(maxWidth, Math.ceil(measured + padX * 2));
    ctx.fillStyle = fill || tokens.bgRaised;
    ctx.strokeStyle = tokens.border;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.roundRect(x, y, w, h, 6);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = fg || tokens.color;
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.fillText(text, x + padX, y + h / 2, Math.max(20, w - padX * 2));
    ctx.restore();
    return { width: w, height: h };
  }

  function drawTimeline() {
    const rect = timelineCanvas.getBoundingClientRect();
    const { cssW, compact, padL, padR, gutterW, plotX, plotW } = computeTimelinePlotArea(
      rect.width || 900,
    );
    const fullRowW = cssW - padL - padR;
    const cssH = compact ? 316 : 344;
    const dpr = Math.min(2, window.devicePixelRatio || 1);

    if (
      timelineCanvas.width !== Math.round(cssW * dpr) ||
      timelineCanvas.height !== Math.round(cssH * dpr)
    ) {
      timelineCanvas.width = Math.round(cssW * dpr);
      timelineCanvas.height = Math.round(cssH * dpr);
      timelineCanvas.style.blockSize = `${cssH}px`;
    }

    const ctx = timelineCtx;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const tokens = resolveDesignTokens();
    const dur = currentSource?.durationSec || 1;
    // ONE unified horizontal coordinate axis [plotX .. plotX + plotW] for ALL tracks & playhead!
    const timeToX = (t) => plotX + clampNumber(t / dur, 0, 1, 0) * plotW;

    // Background card surface (theme reactive)
    ctx.fillStyle = tokens.bgRaised;
    ctx.fillRect(0, 0, cssW, cssH);

    // Track geometry (clean, collision-free vertical bands)
    const rulerY = 6;
    const rulerH = 26;
    const waveY = rulerY + rulerH + 8;
    const waveH = compact ? 90 : 102;
    const vadY = waveY + waveH + 8;
    const vadH = compact ? 44 : 50;
    const spkY = vadY + vadH + 8;
    const spkH = compact ? 74 : 82;
    const subY = spkY + spkH + 8;
    const subH = cssH - subY - 8;

    // Pre-measure top-right concise stage pill so time-ruler ticks NEVER collide with it (even at 360px!)
    const stagePillText = stage1Result && stage2Result && stage3Result && stage4Result
      ? compact ? "4/4 STAGES" : "4/4 NEURAL STAGES ACTIVE"
      : anyBusy()
      ? activeRunBanner || "PROCESSING…"
      : stage1Result
      ? "GTCRN CLEANED"
      : "PREVIEW · READY";
    ctx.save();
    ctx.font = `600 ${compact ? 10 : 11}px ${tokens.fontMono}`;
    const pillMaxW = Math.round(cssW * (compact ? 0.44 : 0.4));
    const pillW = Math.min(pillMaxW, Math.ceil(ctx.measureText(stagePillText).width) + 18);
    ctx.restore();
    const pillX = cssW - padR - pillW;

    // Left ruler header label inside gutter
    ctx.save();
    ctx.font = `600 ${compact ? 9.5 : 10.5}px ${tokens.fontMono}`;
    ctx.fillStyle = tokens.muted;
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.fillText(compact ? "TRACKS" : "TIMELINE", padL + 4, rulerY + rulerH / 2, gutterW - 4);
    ctx.restore();

    // 1. Time Ruler ticks & vertical grid lines across unified [plotX .. plotX + plotW]
    const stepSec = compact
      ? dur <= 8 ? 2 : dur <= 20 ? 4 : dur <= 45 ? 10 : 15
      : dur <= 8
      ? 1
      : dur <= 20
      ? 2
      : dur <= 45
      ? 5
      : 10;
    ctx.save();
    ctx.font = `500 ${compact ? 10 : 11}px ${tokens.fontMono}`;
    ctx.fillStyle = tokens.muted;
    ctx.strokeStyle = tokens.border;
    ctx.lineWidth = 1;
    let lastLabelRight = -Infinity;
    for (let t = 0; t <= dur + 0.01; t += stepSec) {
      const x = Math.round(timeToX(Math.min(dur, t))) + 0.5;
      ctx.beginPath();
      ctx.moveTo(x, waveY);
      ctx.lineTo(x, spkY + spkH);
      ctx.stroke();

      const labelText = formatDisplayTime(t);
      const labelW = Math.ceil(ctx.measureText(labelText).width);
      const labelX = x + 3;
      if (labelX >= lastLabelRight + 10 && labelX + labelW < pillX - 8) {
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        ctx.fillText(labelText, labelX, rulerY + rulerH / 2);
        lastLabelRight = labelX + labelW;
      }
    }
    ctx.restore();

    drawRoundedPill(ctx, pillX, rulerY + 2, stagePillText, tokens, {
      fill: stage1Result && stage2Result && stage3Result && stage4Result
        ? tokens.accent
        : tokens.bgSecondary,
      fg: stage1Result && stage2Result && stage3Result && stage4Result
        ? tokens.accentInk
        : tokens.color,
      maxWidth: pillW,
      fontSize: compact ? 10 : 11,
    });

    // 2. Dual-Layer A/B Waveform Track Panel (full row frame + aligned [plotX..plotX+plotW] plot)
    ctx.fillStyle = tokens.bgSecondary;
    ctx.strokeStyle = tokens.border;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.roundRect(padL, waveY, fullRowW, waveH, 8);
    ctx.fill();
    ctx.stroke();

    // Left gutter track label for Waveform
    ctx.save();
    ctx.fillStyle = tokens.color;
    ctx.font = `600 ${compact ? 9.5 : 10.5}px ${tokens.fontMono}`;
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.fillText(compact ? "A/B WAVE" : "A/B WAVE", padL + 7, waveY + waveH * 0.42, gutterW - 6);
    ctx.fillStyle = enhancedEnvelope ? tokens.accent : tokens.muted;
    ctx.font = `500 ${compact ? 8.5 : 9.5}px ${tokens.fontMono}`;
    ctx.fillText(
      enhancedEnvelope ? (compact ? "GTCRN" : "RAW vs CLEAN") : "16 kHz RAW",
      padL + 7,
      waveY + waveH * 0.62,
      gutterW - 6,
    );
    ctx.strokeStyle = tokens.border;
    ctx.beginPath();
    ctx.moveTo(plotX - 2.5, waveY + 4);
    ctx.lineTo(plotX - 2.5, waveY + waveH - 4);
    ctx.stroke();
    ctx.restore();

    // Paint dead-air silence-cut zones aligned identically across Waveform, VAD & Speaker tracks!
    if (trimPlan?.enabled && trimPlan.cuts?.length) {
      ctx.save();
      for (const cut of trimPlan.cuts) {
        const x0 = timeToX(cut.rawStart);
        const x1 = timeToX(cut.rawEnd);
        const w = Math.max(2, x1 - x0);
        ctx.fillStyle = tokens.bad;
        ctx.globalAlpha = 0.13;
        ctx.fillRect(x0, waveY + 1, w, waveH - 2);
        ctx.fillRect(x0, vadY + 1, w, vadH - 2);
        ctx.fillRect(x0, spkY + 1, w, spkH - 2);

        // Diagonal subtle cut hatch inside waveform track
        ctx.globalAlpha = 0.34;
        ctx.strokeStyle = tokens.bad;
        ctx.lineWidth = 1;
        ctx.beginPath();
        for (let hx = x0 - waveH; hx < x1; hx += 10) {
          const sx = Math.max(x0, hx);
          const sy = waveY + (sx - hx);
          const ex = Math.min(x1, hx + waveH);
          const ey = waveY + (ex - hx);
          if (ex > sx) {
            ctx.moveTo(sx, Math.min(waveY + waveH, sy));
            ctx.lineTo(ex, Math.min(waveY + waveH, ey));
          }
        }
        ctx.stroke();
      }
      ctx.restore();
    }

    // Center zero hairline inside [plotX .. plotX + plotW]
    const waveMidY = waveY + waveH * 0.54;
    const waveAmp = waveH * 0.37;
    ctx.save();
    ctx.strokeStyle = tokens.border;
    ctx.beginPath();
    ctx.moveTo(plotX, waveMidY);
    ctx.lineTo(plotX + plotW, waveMidY);
    ctx.stroke();

    // Layer A: Original Noisy Waveform (warm amber/muted ghost envelope)
    if (rawEnvelope && rawEnvelope.bins > 0) {
      ctx.fillStyle = enhancedEnvelope ? tokens.warn : tokens.muted;
      ctx.globalAlpha = enhancedEnvelope ? (monitorMode === "original" ? 0.52 : 0.28) : 0.72;
      const bw = plotW / rawEnvelope.bins;
      for (let i = 0; i < rawEnvelope.bins; i++) {
        const yTop = waveMidY - rawEnvelope.max[i] * waveAmp;
        const yBot = waveMidY - rawEnvelope.min[i] * waveAmp;
        ctx.fillRect(plotX + i * bw, yTop, Math.max(1, bw - 0.3), Math.max(1.5, yBot - yTop));
      }
    }

    // Layer B: GTCRN Neural Denoised Waveform (crisp indigo foreground)
    if (enhancedEnvelope && enhancedEnvelope.bins > 0) {
      ctx.fillStyle = tokens.accent;
      ctx.globalAlpha = monitorMode === "clean" ? 0.92 : 0.5;
      const bw = plotW / enhancedEnvelope.bins;
      for (let i = 0; i < enhancedEnvelope.bins; i++) {
        const yTop = waveMidY - enhancedEnvelope.max[i] * waveAmp;
        const yBot = waveMidY - enhancedEnvelope.min[i] * waveAmp;
        ctx.fillRect(plotX + i * bw, yTop, Math.max(1, bw - 0.3), Math.max(1.5, yBot - yTop));
      }
    }
    ctx.restore();

    // Waveform plot header legend inside [plotX .. plotX + plotW]
    ctx.save();
    ctx.font = `600 ${compact ? 9 : 10.5}px ${tokens.fontMono}`;
    ctx.textBaseline = "top";
    ctx.textAlign = "left";
    ctx.fillStyle = tokens.muted;
    const waveLabel = enhancedEnvelope
      ? compact
        ? "AMBER RAW vs INDIGO GTCRN"
        : "DUAL A/B WAVEFORM · AMBER RAW vs INDIGO GTCRN CLEANED"
      : "RAW AUDIO WAVEFORM (16 kHz MONO)";
    ctx.fillText(waveLabel, plotX + 6, waveY + 5, plotW - 12);
    ctx.restore();

    // 3. Silero VAD Speech Probability Track (aligned to [plotX .. plotX + plotW])
    ctx.fillStyle = tokens.bgSecondary;
    ctx.strokeStyle = tokens.border;
    ctx.beginPath();
    ctx.roundRect(padL, vadY, fullRowW, vadH, 8);
    ctx.fill();
    ctx.stroke();

    // Left gutter label for VAD
    ctx.save();
    ctx.fillStyle = tokens.good;
    ctx.font = `600 ${compact ? 9.5 : 10.5}px ${tokens.fontMono}`;
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.fillText("SILERO VAD", padL + 7, vadY + vadH * 0.42, gutterW - 6);
    ctx.fillStyle = tokens.muted;
    ctx.font = `500 ${compact ? 8.5 : 9.5}px ${tokens.fontMono}`;
    ctx.fillText(`TH ${vadThreshold.toFixed(2)}`, padL + 7, vadY + vadH * 0.68, gutterW - 6);
    ctx.strokeStyle = tokens.border;
    ctx.beginPath();
    ctx.moveTo(plotX - 2.5, vadY + 4);
    ctx.lineTo(plotX - 2.5, vadY + vadH - 4);
    ctx.stroke();
    ctx.restore();

    const vadTop = vadY + 14;
    const vadPlotH = vadH - 18;
    if (stage2Result?.probs?.length) {
      const probs = stage2Result.probs;
      ctx.save();
      ctx.beginPath();
      ctx.moveTo(plotX, vadTop + vadPlotH);
      for (let i = 0; i < probs.length; i++) {
        const x = plotX + (i / Math.max(1, probs.length - 1)) * plotW;
        const y = vadTop + vadPlotH - clampNumber(probs[i], 0, 1, 0) * vadPlotH;
        ctx.lineTo(x, y);
      }
      ctx.lineTo(plotX + plotW, vadTop + vadPlotH);
      ctx.closePath();
      ctx.fillStyle = tokens.good;
      ctx.globalAlpha = 0.22;
      ctx.fill();

      ctx.globalAlpha = 0.95;
      ctx.strokeStyle = tokens.good;
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      for (let i = 0; i < probs.length; i++) {
        const x = plotX + (i / Math.max(1, probs.length - 1)) * plotW;
        const y = vadTop + vadPlotH - clampNumber(probs[i], 0, 1, 0) * vadPlotH;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();

      const thY = vadTop + vadPlotH - vadThreshold * vadPlotH;
      ctx.setLineDash([4, 4]);
      ctx.strokeStyle = tokens.muted;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(plotX, thY);
      ctx.lineTo(plotX + plotW, thY);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.restore();
    }

    ctx.save();
    ctx.font = `600 ${compact ? 9 : 10.5}px ${tokens.fontMono}`;
    ctx.fillStyle = tokens.muted;
    ctx.textBaseline = "top";
    ctx.textAlign = "left";
    const vadHeader = stage2Result
      ? trimPlan?.savedSec > 0.05
        ? `SPEECH PROBABILITY · RED BANDS = −${trimPlan.savedSec.toFixed(1)}s DEAD AIR CUT`
        : "SPEECH PROBABILITY (32 ms FRAMES)"
      : "LOAD STAGE 2 FOR SPEECH & SILENCE CUTS";
    ctx.fillText(vadHeader, plotX + 6, vadY + 3, plotW - 12);
    ctx.restore();

    // 4. Pyannote Color-Coded Speaker Diarization Lanes (IDENTICAL [plotX .. plotX + plotW] axis!)
    ctx.fillStyle = tokens.bgSecondary;
    ctx.strokeStyle = tokens.border;
    ctx.beginPath();
    ctx.roundRect(padL, spkY, fullRowW, spkH, 8);
    ctx.fill();
    ctx.stroke();

    const spkKeys = activeSpeakerKeys().slice(0, 3);
    const laneTop = spkY + 18;
    const laneAreaH = spkH - 22;
    const laneH = Math.max(14, Math.floor(laneAreaH / Math.max(1, spkKeys.length)) - 3);

    ctx.save();
    ctx.strokeStyle = tokens.border;
    ctx.beginPath();
    ctx.moveTo(plotX - 2.5, spkY + 4);
    ctx.lineTo(plotX - 2.5, spkY + spkH - 4);
    ctx.stroke();

    ctx.font = `600 ${compact ? 9 : 10.5}px ${tokens.fontMono}`;
    ctx.fillStyle = tokens.muted;
    ctx.textBaseline = "top";
    ctx.textAlign = "left";
    ctx.fillText(compact ? "SPEAKERS" : "SPEAKERS", padL + 7, spkY + 4, gutterW - 6);
    ctx.fillText(
      stage3Result
        ? `PYANNOTE DIARIZATION · ${spkKeys.length} SPEAKER LANE${spkKeys.length === 1 ? "" : "S"}`
        : "LOAD STAGE 3 (PYANNOTE) TO DIARIZE SPEAKERS",
      plotX + 6,
      spkY + 4,
      plotW - 12,
    );

    for (let li = 0; li < spkKeys.length; li++) {
      const spkKey = spkKeys[li];
      const ly = laneTop + li * (laneH + 3);
      const col = speakerColorFromTokens(spkKey, tokens);

      // Speaker lane background track aligned 1:1 with waveform & VAD
      ctx.fillStyle = tokens.bgRaised;
      ctx.beginPath();
      ctx.roundRect(plotX, ly, plotW, laneH, 4);
      ctx.fill();

      // Speaker label in left gutter
      ctx.fillStyle = col;
      ctx.font = `600 ${compact ? 9.5 : 11}px ${tokens.fontMono}`;
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      ctx.fillText(resolveSpeakerName(spkKey, speakerNames), padL + 7, ly + laneH / 2, gutterW - 6);

      // Speaker turn segments mapped through exact shared timeToX()!
      for (const turn of turns) {
        if (turn.speakerKey !== spkKey) continue;
        const sx = timeToX(turn.start);
        const ex = timeToX(turn.end);
        const sw = Math.max(4, ex - sx);
        ctx.fillStyle = col;
        ctx.globalAlpha = 0.45 + 0.5 * clampNumber(turn.confidence ?? 0.9, 0, 1, 0.9);
        ctx.beginPath();
        ctx.roundRect(sx, ly + 1.5, sw, laneH - 3, 3);
        ctx.fill();
        ctx.globalAlpha = 1;

        if (sw >= 34 && turn.text) {
          ctx.fillStyle = tokens.accentInk;
          ctx.font = `600 ${compact ? 9.5 : 10}px ${tokens.fontBody}`;
          ctx.fillText(turn.text, sx + 5, ly + laneH / 2, sw - 10);
        }
      }
    }
    ctx.restore();

    // 5. Glowing Active Subtitle Lane (synced to playhead!)
    ctx.fillStyle = tokens.bgSecondary;
    ctx.strokeStyle = tokens.border;
    ctx.beginPath();
    ctx.roundRect(padL, subY, fullRowW, subH, 8);
    ctx.fill();
    ctx.stroke();

    const activeTurn = findTurnAtTime(playheadRawSec) || turns.find((t) => t.text?.trim()) ||
      turns[0] || null;
    ctx.save();
    ctx.textBaseline = "middle";
    ctx.textAlign = "left";
    const subMidY = subY + subH / 2;
    if (activeTurn) {
      const spkCol = speakerColorFromTokens(activeTurn.speakerKey, tokens);
      const spkName = resolveSpeakerName(activeTurn.speakerKey, speakerNames);
      const badge = drawRoundedPill(ctx, padL + 8, subMidY - 11, spkName, tokens, {
        fill: spkCol,
        fg: tokens.accentInk,
        maxWidth: compact ? 86 : 124,
        fontSize: compact ? 10 : 11,
      });
      const caption = activeTurn.text?.trim() ||
        `Turn #${activeTurn.index} (${formatDisplayTime(activeTurn.start)} – ${
          formatDisplayTime(activeTurn.end)
        })`;
      ctx.fillStyle = tokens.color;
      ctx.font = `500 ${compact ? 12 : 13}px ${tokens.fontBody}`;
      ctx.fillText(
        caption,
        padL + 16 + badge.width,
        subMidY,
        Math.max(40, fullRowW - badge.width - 26),
      );
    } else {
      ctx.fillStyle = tokens.muted;
      ctx.font = `500 ${compact ? 11 : 12}px ${tokens.fontMono}`;
      ctx.fillText(
        "Click anywhere on the multitrack timeline to scrub playhead · A/B compare Original vs GTCRN Cleaned",
        padL + 10,
        subMidY,
        fullRowW - 20,
      );
    }
    ctx.restore();

    // 6. Crisp Playhead Cursor Line + Handle (exact timeToX across Waveform, VAD & Speaker Lanes)
    const playX = Math.round(timeToX(playheadRawSec)) + 0.5;
    ctx.save();
    ctx.strokeStyle = tokens.bad;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(playX, waveY - 2);
    ctx.lineTo(playX, spkY + spkH + 2);
    ctx.stroke();

    ctx.fillStyle = tokens.bad;
    ctx.beginPath();
    ctx.moveTo(playX - 6, waveY - 8);
    ctx.lineTo(playX + 6, waveY - 8);
    ctx.lineTo(playX, waveY);
    ctx.closePath();
    ctx.fill();
    ctx.restore();
  }

  // ── Source Loading (Zero-Click Licensed Presets, Drag-Drop Upload, Live Mic) ──────────────────

  async function ensureLicensedRepoPcm(sourceKey) {
    if (repoSourceCache.has(sourceKey)) return repoSourceCache.get(sourceKey);
    const meta = LICENSED_AUDIO_SOURCES[sourceKey];
    if (!meta) throw new Error(`Unknown repo audio source: ${sourceKey}`);
    const url = new URL(`../../${meta.path}`, location.href).href;
    const resp = await fetch(url);
    if (!resp.ok) throw new Error(`Failed to fetch licensed clip (${resp.status}): ${meta.path}`);
    const { pcm } = await decodeArrayBufferToMono16k(await resp.arrayBuffer());
    repoSourceCache.set(sourceKey, pcm);
    return pcm;
  }

  async function applyActiveSource(srcObj, { autoRun = false } = {}) {
    const applySeq = ++sourceApplySeq;
    clearPendingDraftSave();
    micController.abort();
    runSeq++;
    busy.gtcrn = false;
    busy.vad = false;
    busy.diar = false;
    busy.asr = false;
    activeRunBanner = "";
    stopPlayback({ resetToStart: true });

    currentSource = srcObj;
    rawEnvelope = computeWaveformEnvelope(srcObj.rawPcm, 360);
    enhancedEnvelope = null;

    stage1Result = null;
    stage2Result = null;
    stage3Result = null;
    stage4Result = null;
    vadSegments = [];
    turns = [];
    turnEdits = {};
    monitorMode = "original";
    speakerNames = {
      "spk-0": "Speaker A",
      "spk-1": "Speaker B",
      "spk-2": "Speaker C",
      "spk-3": "Speaker D",
      ...(srcObj.defaultSpeakerNames || {}),
    };

    // Restore any OPFS-saved user edits for this clip (guarded against rapid source switches!)
    const saved = await draftStore.load(srcObj.id);
    if (applySeq !== sourceApplySeq || pageUnloading) return;
    if (saved) {
      speakerNames = { ...speakerNames, ...saved.speakerNames };
      turnEdits = { ...saved.turnEdits };
      if (typeof saved.silenceTrim?.enabled === "boolean") {
        silenceTrimEnabled = saved.silenceTrim.enabled;
      }
      if (Number.isFinite(saved.silenceTrim?.minGapSec)) {
        minSilenceGapSec = saved.silenceTrim.minGapSec;
        silenceCutInput.value = String(minSilenceGapSec);
      }
      if (Number.isFinite(saved.silenceTrim?.keepPauseSec)) {
        keepPauseSec = saved.silenceTrim.keepPauseSec;
        keepPauseInput.value = String(keepPauseSec);
      }
      if (Number.isFinite(saved.silenceTrim?.vadThreshold)) {
        vadThreshold = saved.silenceTrim.vadThreshold;
        vadThresholdInput.value = String(vadThreshold);
      }
      draftStatusBadge.textContent = draftStore.backend === "opfs"
        ? "Restored saved OPFS draft"
        : "Restored session draft (memory fallback)";
    } else {
      draftStatusBadge.textContent = "OPFS auto-save ready";
    }

    sourceCaption.textContent = srcObj.caption;
    recomputeDerivedState({ preserveText: false });
    renderSpeakerRoster();
    renderTranscriptEditor();
    updateTelemetryUi();
    syncControls();
    drawTimeline();

    const anyModelReady = (ready.gtcrn && gtcrnClient.ready) ||
      (ready.vad && vadClient.ready) ||
      (ready.diar && diarClient.ready) ||
      (ready.asr && asrClient.ready);
    if (autoRun && anyModelReady) {
      void runPipeline({ mode: "auto" });
    }
  }

  async function selectPreset(presetId, { autoRun = false } = {}) {
    const seq = ++sampleSeq;
    micController.abort();
    const preset = getPresetById(presetId);

    for (const btn of presetStrip.querySelectorAll("[data-preset]")) {
      const active = btn.dataset.preset === preset.id;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-pressed", String(active));
    }

    setStatus(`Mixing client-side studio preset “${preset.label}” from licensed audio sources…`);
    try {
      const neededSources = [
        ...new Set(preset.timeline.filter((x) => x.type === "clip").map((x) => x.source)),
      ];
      const pcms = {};
      await Promise.all(
        neededSources.map(async (k) => {
          pcms[k] = await ensureLicensedRepoPcm(k);
        }),
      );
      if (seq !== sampleSeq || pageUnloading) return;

      const mix = buildPresetMix(preset, pcms, { sampleRate: SAMPLE_RATE });
      const creditParts = [];
      if (neededSources.includes("jfk")) creditParts.push("JFK Public Domain");
      if (neededSources.includes("libri")) creditParts.push("LibriSpeech CC BY 4.0");
      const creditPhrase = creditParts.join(" + ") || "licensed repo";

      await applyActiveSource(
        {
          id: preset.id,
          label: preset.label,
          rawPcm: mix.noisy,
          cleanRefPcm: mix.cleanRef,
          durationSec: mix.durationSec,
          isUpload: false,
          defaultSpeakerNames: preset.defaultSpeakerNames,
          caption: `Active preset: ${preset.label} (${
            mix.durationSec.toFixed(1)
          } s @ 16 kHz · mixed client-side at ${
            mix.targetSnrDb.toFixed(1)
          } dB SNR from licensed ${creditPhrase} speech · 0 bytes uploaded)`,
        },
        { autoRun },
      );

      if (seq === sampleSeq && !ready.gtcrn && !ready.vad && !ready.diar && !ready.asr) {
        setStatus(
          `Sample “${preset.label}” ready (${
            mix.durationSec.toFixed(1)
          } s). Set up local models below to denoise, trim silences, separate speakers, and transcribe.`,
        );
      }
    } catch (err) {
      if (seq !== sampleSeq || pageUnloading) return;
      setStatus(`Could not load studio preset: ${err?.message || err}`, "err");
    }
  }

  async function handleUploadFile(file) {
    if (!file || anyBusy() || isMicActive()) return;
    const seq = ++sampleSeq;
    setStatus(`Decoding local audio “${file.name}” to 16 kHz mono…`);
    try {
      const decoded = await decodeArrayBufferToMono16k(await file.arrayBuffer());
      if (seq !== sampleSeq || pageUnloading) return;
      for (const btn of presetStrip.querySelectorAll("[data-preset]")) {
        btn.classList.remove("active");
        btn.setAttribute("aria-pressed", "false");
      }
      const capNote = decoded.wasCapped
        ? ` · trimmed to first ${MAX_UPLOAD_DURATION_SEC} s of ${
          decoded.originalDurationSec.toFixed(1)
        } s for browser memory safety`
        : "";
      await applyActiveSource(
        {
          id: `upload-${file.name.replace(/[^a-z0-9]+/gi, "-").slice(0, 32)}-${file.size}`,
          label: file.name,
          rawPcm: decoded.pcm,
          cleanRefPcm: null,
          durationSec: decoded.durationSec,
          isUpload: true,
          defaultSpeakerNames: { "spk-0": "Speaker A", "spk-1": "Speaker B", "spk-2": "Speaker C" },
          caption: `Local upload: ${file.name} (${
            decoded.durationSec.toFixed(1)
          } s @ 16 kHz mono${capNote} · 0 bytes uploaded)`,
        },
        { autoRun: ready.gtcrn || ready.vad || ready.diar || ready.asr },
      );
      if (seq === sampleSeq && !ready.gtcrn && !ready.vad && !ready.diar && !ready.asr) {
        setStatus(
          `Loaded ${file.name} (${
            decoded.durationSec.toFixed(1)
          } s). Set up local models below to process.`,
        );
      }
    } catch (err) {
      if (seq !== sampleSeq || pageUnloading) return;
      setStatus(`Could not decode audio file: ${err?.message || err}`, "err");
    }
  }

  async function toggleMicRecording() {
    if (micController.active) {
      micController.stop();
      syncControls();
      return;
    }
    stopPlayback({ resetToStart: false });
    const startSampleSeq = ++sampleSeq;
    setStatus("Requesting local microphone permission…");
    try {
      const res = await micController.start({
        onStateChange: () => syncControls(),
        onComplete: async (blob) => {
          if (startSampleSeq !== sampleSeq || pageUnloading) return;
          try {
            const decoded = await decodeArrayBufferToMono16k(await blob.arrayBuffer());
            if (startSampleSeq !== sampleSeq || pageUnloading) return;
            for (const btn of presetStrip.querySelectorAll("[data-preset]")) {
              btn.classList.remove("active");
              btn.setAttribute("aria-pressed", "false");
            }
            await applyActiveSource(
              {
                id: `mic-${Date.now()}`,
                label: "Live Mic Recording",
                rawPcm: decoded.pcm,
                cleanRefPcm: null,
                durationSec: decoded.durationSec,
                isUpload: true,
                defaultSpeakerNames: { "spk-0": "Speaker A", "spk-1": "Speaker B" },
                caption: `Live microphone capture (${
                  decoded.durationSec.toFixed(1)
                } s @ 16 kHz mono · strictly local)`,
              },
              { autoRun: ready.gtcrn || ready.vad || ready.diar || ready.asr },
            );
          } catch (err) {
            if (startSampleSeq === sampleSeq && !pageUnloading) {
              setStatus(`Could not decode microphone recording: ${err?.message || err}`, "err");
            }
          }
        },
      });
      if (res.started && !pageUnloading) {
        setStatus("Recording microphone locally… click “Stop Mic” when finished.");
      } else if (res.aborted && !pageUnloading) {
        setStatus("Microphone capture cancelled cleanly.");
      }
    } catch (err) {
      if (!pageUnloading) {
        setStatus(`Microphone permission denied or unavailable: ${err?.message || err}`, "err");
      }
    }
  }

  // ── 4-Stage Chained Pipeline (Promise.allSettled + Decoupled disposeSeq + Zero Err on Release) ─

  async function runPipeline({ mode = "auto" } = {}) {
    if (!currentSource?.rawPcm?.length) {
      setStatus("Select a preset, upload an audio file, or record your mic first.", "err");
      return;
    }

    const gUp = ready.gtcrn && gtcrnClient.ready;
    const vUp = ready.vad && vadClient.ready;
    const dUp = ready.diar && diarClient.ready;
    const aUp = ready.asr && asrClient.ready;

    const wantGtcrn = mode === "denoise-only" ? gUp : mode === "auto" ? gUp : false;
    const wantVad = mode === "segment-only" || mode === "auto" ? vUp : false;
    const wantDiar = mode === "segment-only" || mode === "auto" ? dUp : false;
    const wantAsr = mode === "transcribe-only" || mode === "auto" ? aUp : false;

    if (!wantGtcrn && !wantVad && !wantDiar && !wantAsr) {
      setStatus("Set up at least one local model below before running.", "err");
      return;
    }

    const seq = ++runSeq;
    const snapshotSource = currentSource;
    const startSeq = {
      gtcrn: gtcrnClient.disposeSeq,
      vad: vadClient.disposeSeq,
      diar: diarClient.disposeSeq,
      asr: asrClient.disposeSeq,
    };

    busy.gtcrn = wantGtcrn;
    busy.vad = wantVad;
    busy.diar = wantDiar;
    busy.asr = wantAsr;
    syncControls();

    const stageErrors = [];
    const releasedStages = [];
    const doneStages = [];

    // Phase A: Stage 1 GTCRN Neural Speech Enhancement
    if (wantGtcrn) {
      activeRunBanner = "STAGE 1 · GTCRN DENOISING…";
      setStatus(`Stage 1 · GTCRN stripping background noise from ${snapshotSource.label}…`);
      drawTimeline();
      const [gSettled] = await Promise.allSettled([gtcrnClient.enhance(snapshotSource.rawPcm)]);
      if (seq !== runSeq || currentSource?.id !== snapshotSource.id) return;

      busy.gtcrn = false;
      ready.gtcrn = ready.gtcrn && gtcrnClient.ready;
      const gDisposed = gtcrnClient.disposeSeq !== startSeq.gtcrn;

      if (gSettled.status === "fulfilled" && gSettled.value && !gDisposed) {
        stage1Result = gSettled.value;
        enhancedEnvelope = computeWaveformEnvelope(stage1Result.enhanced, 360);
        monitorMode = "clean";
        recomputeDerivedState({ preserveText: true });
        doneStages.push(`GTCRN ${stage1Result.ms} ms`);
        updateTelemetryUi();
        syncControls();
        drawTimeline();
      } else if (
        gDisposed || (gSettled.status === "rejected" && isDisposedError(gSettled.reason))
      ) {
        releasedStages.push("Stage 1 GTCRN");
      } else if (gSettled.status === "rejected") {
        stageErrors.push(`Stage 1 GTCRN failed: ${gSettled.reason?.message || gSettled.reason}`);
      }
    }

    // Phase B: Stage 2 (Silero VAD) + Stage 3 (Pyannote Diarization) in PARALLEL via Promise.allSettled
    const pcmForDownstream = workingPcm();
    if ((wantVad || wantDiar) && pcmForDownstream) {
      const segLabel = wantVad && wantDiar
        ? "STAGES 2+3 · VAD + PYANNOTE…"
        : wantVad
        ? "STAGE 2 · SILERO VAD…"
        : "STAGE 3 · PYANNOTE DIARIZATION…";
      activeRunBanner = segLabel;
      setStatus(
        wantVad && wantDiar
          ? `Stages 2 & 3 · Running Silero VAD v5 + Pyannote Segmentation 3.0 in parallel…`
          : wantVad
          ? "Stage 2 · Silero VAD v5 scanning 32 ms speech frames…"
          : "Stage 3 · Pyannote Segmentation 3.0 assigning speaker turns…",
      );
      drawTimeline();

      const vadPromise = wantVad
        ? vadClient.detect(pcmForDownstream, {
          threshold: vadThreshold,
          minSpeechMs: 220,
          minSilenceMs: 140,
        })
        : Promise.resolve(null);
      const diarPromise = wantDiar
        ? diarClient.diarize(pcmForDownstream, SAMPLE_RATE)
        : Promise.resolve(null);

      const [vSettled, dSettled] = await Promise.allSettled([vadPromise, diarPromise]);
      if (seq !== runSeq || currentSource?.id !== snapshotSource.id) return;

      busy.vad = false;
      busy.diar = false;
      ready.vad = ready.vad && vadClient.ready;
      ready.diar = ready.diar && diarClient.ready;

      const vDisposed = vadClient.disposeSeq !== startSeq.vad;
      const dDisposed = diarClient.disposeSeq !== startSeq.diar;

      if (wantVad) {
        if (vSettled.status === "fulfilled" && vSettled.value && !vDisposed) {
          stage2Result = vSettled.value;
          doneStages.push(`Silero VAD ${stage2Result.ms} ms`);
        } else if (
          vDisposed || (vSettled.status === "rejected" && isDisposedError(vSettled.reason))
        ) {
          releasedStages.push("Stage 2 Silero VAD");
        } else if (vSettled.status === "rejected") {
          stageErrors.push(
            `Stage 2 Silero VAD failed: ${vSettled.reason?.message || vSettled.reason}`,
          );
        }
      }

      if (wantDiar) {
        if (dSettled.status === "fulfilled" && dSettled.value && !dDisposed) {
          stage3Result = dSettled.value;
          doneStages.push(`Pyannote ${stage3Result.ms} ms`);
        } else if (
          dDisposed || (dSettled.status === "rejected" && isDisposedError(dSettled.reason))
        ) {
          releasedStages.push("Stage 3 Pyannote");
        } else if (dSettled.status === "rejected") {
          stageErrors.push(
            `Stage 3 Pyannote failed: ${dSettled.reason?.message || dSettled.reason}`,
          );
        }
      }

      recomputeDerivedState({ preserveText: true });
      renderSpeakerRoster();
      renderTranscriptEditor();
      updateTelemetryUi();
      syncControls();
      drawTimeline();
    }

    // Phase C: Stage 4 (Moonshine Base ASR) turn-by-turn across fused speaker turns
    if (wantAsr && pcmForDownstream) {
      if (!turns.length) {
        turns = fuseVadAndDiarization({
          vadSegments,
          diarSegments: stage3Result?.segments || [],
          durationSec: snapshotSource.durationSec,
        });
        applyDraftEditsToTurns();
      }

      let totalAsrMs = 0;
      let totalSpeechSec = 0;
      let transcribedCount = 0;
      let asrReleasedMidRun = false;

      for (let i = 0; i < turns.length; i++) {
        if (seq !== runSeq || currentSource?.id !== snapshotSource.id) return;
        if (asrClient.disposeSeq !== startSeq.asr || !asrClient.ready) {
          asrReleasedMidRun = true;
          break;
        }
        const turn = turns[i];
        activeRunBanner = `STAGE 4 · ASR TURN ${i + 1}/${turns.length}`;
        setStatus(
          `Stage 4 · Moonshine Base transcribing turn ${i + 1}/${turns.length} (${
            resolveSpeakerName(turn.speakerKey, speakerNames)
          })…`,
        );
        drawTimeline();

        const padSamples = Math.round(0.08 * SAMPLE_RATE);
        const startIdx = Math.max(0, Math.round(turn.start * SAMPLE_RATE) - padSamples);
        const endIdx = Math.min(
          pcmForDownstream.length,
          Math.round(turn.end * SAMPLE_RATE) + padSamples,
        );
        const slice = pcmForDownstream.subarray(startIdx, Math.max(startIdx + 160, endIdx));
        const sliceDur = slice.length / SAMPLE_RATE;

        const [aSettled] = await Promise.allSettled([asrClient.transcribe(slice, sliceDur)]);
        if (seq !== runSeq || currentSource?.id !== snapshotSource.id) return;

        if (asrClient.disposeSeq !== startSeq.asr) {
          asrReleasedMidRun = true;
          break;
        }
        if (aSettled.status === "fulfilled" && aSettled.value) {
          const r = aSettled.value;
          // Respect manually edited OPFS draft text only if explicitly saved; otherwise populate live ASR
          if (!turnEdits[turn.id]?.text) {
            turn.text = r.text || "(inaudible)";
          }
          turn.asrMs = r.ms;
          turn.tokens = r.tokens;
          totalAsrMs += r.ms;
          totalSpeechSec += sliceDur;
          transcribedCount++;
          renderTranscriptEditor();
          drawTimeline();
        } else if (aSettled.status === "rejected" && isDisposedError(aSettled.reason)) {
          asrReleasedMidRun = true;
          break;
        } else if (aSettled.status === "rejected") {
          stageErrors.push(
            `Stage 4 Moonshine failed: ${aSettled.reason?.message || aSettled.reason}`,
          );
          break;
        }
      }

      busy.asr = false;
      ready.asr = ready.asr && asrClient.ready;
      if (transcribedCount > 0) {
        stage4Result = {
          totalMs: totalAsrMs,
          totalSpeechSec,
          rtf: totalSpeechSec > 0 ? totalAsrMs / 1000 / totalSpeechSec : null,
          device: asrClient.device,
          turnsTranscribed: transcribedCount,
        };
        doneStages.push(`Moonshine ASR ${totalAsrMs} ms`);
      }
      if (asrReleasedMidRun) {
        releasedStages.push("Stage 4 Moonshine ASR");
      }
    }

    busy.gtcrn = false;
    busy.vad = false;
    busy.diar = false;
    busy.asr = false;
    activeRunBanner = "";

    renderSpeakerRoster();
    renderTranscriptEditor();
    updateTelemetryUi();
    syncControls();
    drawTimeline();

    // Honest status message — NEVER flash .status.err on intentional Release from memory!
    if (stageErrors.length > 0) {
      setStatus(`${stageErrors.join(" · ")}. Reload the affected model below to retry.`, "err");
      return;
    }

    if (releasedStages.length > 0) {
      const preserved = doneStages.length ? `Preserved ${doneStages.join(" · ")}; ` : "";
      setStatus(`${preserved}${releasedStages.join(" and ")} released from memory mid-run.`, "");
      return;
    }

    const allDoneSummary = [
      stage1Result ? `GTCRN ${stage1Result.ms} ms` : null,
      stage2Result ? `VAD ${stage2Result.ms} ms` : null,
      stage3Result ? `Pyannote ${stage3Result.ms} ms` : null,
      stage4Result ? `Moonshine ${stage4Result.totalMs} ms` : null,
    ].filter(Boolean);
    const snrNote = denoiseMetrics?.snrGainDb != null
      ? ` · SNR ${denoiseMetrics.snrGainDb >= 0 ? "+" : "−"}${
        Math.abs(denoiseMetrics.snrGainDb).toFixed(1)
      } dB`
      : denoiseMetrics?.noiseFloorDropDb != null
      ? ` · noise floor ${denoiseMetrics.noiseFloorDropDb >= 0 ? "−" : "+"}${
        Math.abs(denoiseMetrics.noiseFloorDropDb).toFixed(1)
      } dB`
      : "";
    const cutNote = trimPlan?.enabled && trimPlan.savedSec > 0.05
      ? ` · −${trimPlan.savedSec.toFixed(1)} s silence trimmed`
      : "";
    setStatus(
      `Studio ready (${
        (allDoneSummary.length ? allDoneSummary : doneStages).join(" → ")
      }${snrNote}${cutNote} · 0 bytes uploaded).`,
      "ok",
    );

    // Complete any companion stage that finished initialising while this run was in flight
    if (pendingReadyRerun) {
      pendingReadyRerun = false;
      const missingGtcrn = ready.gtcrn && gtcrnClient.ready && !stage1Result;
      const missingVad = ready.vad && vadClient.ready && !stage2Result;
      const missingDiar = ready.diar && diarClient.ready && !stage3Result;
      const missingAsr = ready.asr && asrClient.ready && !stage4Result;
      if (missingGtcrn) {
        void runPipeline({ mode: "auto" });
      } else if (missingVad || missingDiar) {
        void runPipeline({ mode: missingAsr ? "auto" : "segment-only" });
      } else if (missingAsr) {
        void runPipeline({ mode: "transcribe-only" });
      }
    }
  }

  // ── Build Curated Preset Strip & Wire Interactive Controls ────────────────────────────────────

  for (const preset of STUDIO_PRESETS) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "secondary preset-btn";
    btn.dataset.preset = preset.id;
    btn.setAttribute("aria-pressed", String(preset.id === STUDIO_PRESETS[0].id));

    const strong = document.createElement("strong");
    strong.textContent = preset.label;
    const sub = document.createElement("span");
    sub.textContent = preset.badge;
    btn.append(strong, sub);

    btn.addEventListener("click", () => {
      void selectPreset(preset.id, {
        autoRun: ready.gtcrn || ready.vad || ready.diar || ready.asr,
      });
    });
    presetStrip.append(btn);
  }

  async function ensureModelsAndRun(mode) {
    const gUp = ready.gtcrn && gtcrnClient.ready;
    const vUp = ready.vad && vadClient.ready;
    const dUp = ready.diar && diarClient.ready;
    const aUp = ready.asr && asrClient.ready;
    const readyNow = mode === "denoise-only"
      ? gUp
      : mode === "segment-only"
      ? vUp || dUp
      : mode === "transcribe-only"
      ? aUp
      : gUp || vUp || dUp || aUp;
    if (readyNow) {
      await runPipeline({ mode });
      return;
    }
    pendingRunMode = mode;
    if (mode === "denoise-only" && stageLoaders.gtcrn?.triggerPrimaryAction) {
      setStatus(`Downloading & initialising GTCRN Denoiser (~${GTCRN_SIZE_MB} MB) locally…`);
      syncControls();
      await stageLoaders.gtcrn.triggerPrimaryAction();
      return;
    }
    if (mode === "transcribe-only" && stageLoaders.asr?.triggerPrimaryAction) {
      setStatus(
        `Downloading & initialising Moonshine Base ASR (~${MOONSHINE_SIZE_MB} MB) locally…`,
      );
      syncControls();
      await stageLoaders.asr.triggerPrimaryAction();
      return;
    }
    if (packBar?.triggerPrimaryAction) {
      setStatus(
        `Downloading & initialising local mastering models (~${TOTAL_BUNDLE_SIZE_MB} MB) — 100% on-device…`,
      );
      syncControls();
      await packBar.triggerPrimaryAction();
    }
  }

  runAllBtn.addEventListener("click", () => void ensureModelsAndRun("auto"));
  runDenoiseBtn.addEventListener("click", () => void ensureModelsAndRun("denoise-only"));
  runSegmentBtn.addEventListener("click", () => void ensureModelsAndRun("segment-only"));
  runAsrBtn.addEventListener("click", () => void ensureModelsAndRun("transcribe-only"));

  uploadBtn.addEventListener("click", () => {
    if (!anyBusy() && !isMicActive()) fileInput.click();
  });
  fileInput.addEventListener("change", async () => {
    const file = fileInput.files?.[0];
    fileInput.value = "";
    if (file) await handleUploadFile(file);
  });
  micBtn.addEventListener("click", () => void toggleMicRecording());

  stageFrame.addEventListener("dragover", (e) => {
    e.preventDefault();
    if (!anyBusy() && !isMicActive()) stageFrame.dataset.dropHover = "true";
  });
  stageFrame.addEventListener("dragleave", () => {
    delete stageFrame.dataset.dropHover;
  });
  stageFrame.addEventListener("drop", async (e) => {
    e.preventDefault();
    delete stageFrame.dataset.dropHover;
    if (anyBusy() || isMicActive()) return;
    const file = e.dataTransfer?.files?.[0];
    if (file) await handleUploadFile(file);
  });

  // Transport & live A/B monitor switches
  playBtn.addEventListener("click", () => {
    if (playing) stopPlayback({ resetToStart: false });
    else startPlayback(playheadRawSec);
  });
  stopBtn.addEventListener("click", () => {
    if (isMicActive()) void toggleMicRecording();
    else stopPlayback({ resetToStart: true });
  });
  rewindBtn.addEventListener("click", () => {
    const wasPlaying = playing;
    stopPlayback({ resetToStart: true });
    if (wasPlaying) startPlayback(0);
  });

  monitorOriginalBtn.addEventListener("click", () => {
    if (monitorMode === "original") return;
    const wasPlaying = playing;
    const pos = currentRawPlayhead();
    monitorMode = "original";
    syncTransportUi();
    drawTimeline();
    if (wasPlaying) startPlayback(pos);
  });
  monitorCleanBtn.addEventListener("click", () => {
    if (!stage1Result?.enhanced || monitorMode === "clean") return;
    const wasPlaying = playing;
    const pos = currentRawPlayhead();
    monitorMode = "clean";
    syncTransportUi();
    drawTimeline();
    if (wasPlaying) startPlayback(pos);
  });

  trimPlaybackBtn.addEventListener("click", () => {
    const wasPlaying = playing;
    const pos = currentRawPlayhead();
    silenceTrimEnabled = !silenceTrimEnabled;
    recomputeDerivedState({ preserveText: true });
    renderTranscriptEditor();
    updateTelemetryUi();
    syncControls();
    drawTimeline();
    scheduleDraftSave();
    if (wasPlaying) startPlayback(pos);
  });

  speedSelect.addEventListener("change", () => {
    playbackRate = clampNumber(Number(speedSelect.value), 0.5, 2.0, 1.0);
    if (playing && playSource) {
      const pos = currentRawPlayhead();
      startPlayback(pos);
    }
  });

  // Live 0 ms sliders (VAD threshold, Silence Cut gap, Keep Pause)
  function onDspSliderChange() {
    vadThreshold = clampNumber(Number(vadThresholdInput.value), 0.15, 0.9, 0.45);
    minSilenceGapSec = clampNumber(Number(silenceCutInput.value), 0.25, 2.5, 0.6);
    keepPauseSec = clampNumber(Number(keepPauseInput.value), 0.05, 0.6, 0.18);
    recomputeDerivedState({ preserveText: true });
    renderSpeakerRoster();
    renderTranscriptEditor();
    updateTelemetryUi();
    syncControls();
    drawTimeline();
    scheduleDraftSave();
  }
  vadThresholdInput.addEventListener("input", onDspSliderChange);
  silenceCutInput.addEventListener("input", onDspSliderChange);
  keepPauseInput.addEventListener("input", onDspSliderChange);

  // Canvas pointer scrubbing & keyboard playhead control (uses exact shared computeTimelinePlotArea!)
  function seekFromPointerEvent(e, { startPlayingIfPaused = false } = {}) {
    if (!currentSource) return;
    const rect = timelineCanvas.getBoundingClientRect();
    const { plotX, plotW } = computeTimelinePlotArea(rect.width || 900);
    const ratio = clampNumber((e.clientX - rect.left - plotX) / Math.max(1, plotW), 0, 1, 0);
    playheadRawSec = ratio * currentSource.durationSec;
    syncPlayheadReadout();
    highlightActiveTurnCard();
    drawTimeline();
    if (playing || startPlayingIfPaused) startPlayback(playheadRawSec);
  }

  timelineCanvas.addEventListener("pointerdown", (e) => {
    if (!currentSource) return;
    isScrubbing = true;
    timelineCanvas.setPointerCapture?.(e.pointerId);
    seekFromPointerEvent(e);
  });
  timelineCanvas.addEventListener("pointermove", (e) => {
    if (!isScrubbing) return;
    seekFromPointerEvent(e);
  });
  timelineCanvas.addEventListener("pointerup", () => {
    isScrubbing = false;
  });
  timelineCanvas.addEventListener("pointercancel", () => {
    isScrubbing = false;
  });
  timelineCanvas.addEventListener("keydown", (e) => {
    if (!currentSource) return;
    if (e.key === " ") {
      e.preventDefault();
      playBtn.click();
    } else if (e.key === "ArrowLeft") {
      e.preventDefault();
      playheadRawSec = clampNumber(currentRawPlayhead() - 0.5, 0, currentSource.durationSec, 0);
      if (playing) startPlayback(playheadRawSec);
      else {
        syncPlayheadReadout();
        drawTimeline();
      }
    } else if (e.key === "ArrowRight") {
      e.preventDefault();
      playheadRawSec = clampNumber(currentRawPlayhead() + 0.5, 0, currentSource.durationSec, 0);
      if (playing) startPlayback(playheadRawSec);
      else {
        syncPlayheadReadout();
        drawTimeline();
      }
    } else if (e.key === "Home") {
      e.preventDefault();
      playheadRawSec = 0;
      if (playing) startPlayback(0);
      else {
        syncPlayheadReadout();
        drawTimeline();
      }
    } else if (e.key === "End") {
      e.preventDefault();
      playheadRawSec = currentSource.durationSec;
      stopPlayback({ resetToStart: false });
    }
  });

  // Search highlight & OPFS reset & Popover close
  transcriptFindInput.addEventListener("input", () => {
    searchQuery = transcriptFindInput.value;
    applyCustomHighlights();
  });

  renameCloseBtn?.addEventListener("click", () => {
    if (typeof renamePopover?.hidePopover === "function") {
      try {
        renamePopover.hidePopover();
      } catch { /* ignore */ }
    }
  });

  resetDraftBtn.addEventListener("click", async () => {
    if (!currentSource) return;
    clearPendingDraftSave();
    const targetId = currentSource.id;
    await draftStore.clear(targetId);
    if (currentSource?.id !== targetId || pageUnloading) return;
    turnEdits = {};
    speakerNames = {
      "spk-0": "Speaker A",
      "spk-1": "Speaker B",
      "spk-2": "Speaker C",
      "spk-3": "Speaker D",
      ...(currentSource.defaultSpeakerNames || {}),
    };
    draftStatusBadge.textContent = "OPFS draft cleared";
    renderSpeakerRoster();
    renderTranscriptEditor();
    drawTimeline();
    setStatus("Cleared saved OPFS draft for this clip.");
  });

  // ── Snapshot-Stamped Exports (.WAV, .SRT, .VTT, .MD, .CSV, .JSON) ─────────────────────────────

  function buildExportSnapshotObject() {
    return {
      exportedAt: new Date().toISOString(),
      title: currentSource?.label || "Podcast Studio Session",
      sourceId: currentSource?.id || "audio",
      sourceLabel: currentSource?.label || "Local audio",
      isUpload: Boolean(currentSource?.isUpload),
      rawDurationSec: currentSource?.durationSec || 0,
      speakerNames: { ...speakerNames },
      turns: turns.map((t) => ({ ...t })),
      trimPlan,
      denoiseMetrics,
      stagesAvailable: {
        gtcrn: Boolean(stage1Result),
        sileroVad: Boolean(stage2Result),
        pyannote: Boolean(stage3Result),
        moonshine: Boolean(stage4Result),
      },
      timingsMs: {
        gtcrn: stage1Result?.ms ?? null,
        sileroVad: stage2Result?.ms ?? null,
        pyannote: stage3Result?.ms ?? null,
        moonshine: stage4Result?.totalMs ?? null,
      },
    };
  }

  dlWavBtn.addEventListener("click", async () => {
    const basePcm = stage1Result?.enhanced || currentSource?.rawPcm;
    if (!basePcm || !currentSource) return;
    const useTrim = Boolean(silenceTrimEnabled && trimPlan?.enabled && trimPlan.cuts?.length);
    const outPcm = useTrim ? renderTrimmedPcm(basePcm, SAMPLE_RATE, trimPlan) : basePcm.slice();
    const snap = await exportBlobWithSnapshot(
      () => new Blob([encodeWav16BitMono(outPcm, SAMPLE_RATE)], { type: "audio/wav" }),
      {
        id: currentSource.id,
        label: currentSource.label,
        ext: "wav",
        denoised: Boolean(stage1Result),
        trimmed: useTrim,
      },
    );
    setStatus(
      `Exported ${snap.filename} (${(outPcm.length / SAMPLE_RATE).toFixed(2)} s 16-bit PCM WAV).`,
      "ok",
    );
  });

  dlSrtBtn.addEventListener("click", async () => {
    if (!currentSource || !turns.length) return;
    const snapObj = buildExportSnapshotObject();
    const srt = formatSrt(snapObj.turns, snapObj.speakerNames, { trimPlan: snapObj.trimPlan });
    const snap = await exportBlobWithSnapshot(
      () => new Blob([srt], { type: "application/x-subrip;charset=utf-8" }),
      {
        id: currentSource.id,
        label: currentSource.label,
        ext: "srt",
        denoised: Boolean(stage1Result),
        trimmed: Boolean(silenceTrimEnabled && trimPlan?.cuts?.length),
      },
    );
    setStatus(`Exported SubRip subtitles ${snap.filename}.`, "ok");
  });

  dlVttBtn.addEventListener("click", async () => {
    if (!currentSource || !turns.length) return;
    const snapObj = buildExportSnapshotObject();
    const vtt = formatVtt(snapObj.turns, snapObj.speakerNames, { trimPlan: snapObj.trimPlan });
    const snap = await exportBlobWithSnapshot(
      () => new Blob([vtt], { type: "text/vtt;charset=utf-8" }),
      {
        id: currentSource.id,
        label: currentSource.label,
        ext: "vtt",
        denoised: Boolean(stage1Result),
        trimmed: Boolean(silenceTrimEnabled && trimPlan?.cuts?.length),
      },
    );
    setStatus(`Exported WebVTT captions ${snap.filename}.`, "ok");
  });

  dlMdBtn.addEventListener("click", async () => {
    if (!currentSource || !turns.length) return;
    const snapObj = buildExportSnapshotObject();
    const md = formatMeetingMarkdown(snapObj);
    const snap = await exportBlobWithSnapshot(
      () => new Blob([md], { type: "text/markdown;charset=utf-8" }),
      {
        id: currentSource.id,
        label: currentSource.label,
        ext: "md",
        denoised: Boolean(stage1Result),
        trimmed: Boolean(silenceTrimEnabled && trimPlan?.cuts?.length),
      },
    );
    setStatus(`Exported Markdown meeting notes ${snap.filename}.`, "ok");
  });

  dlCsvBtn.addEventListener("click", async () => {
    if (!currentSource || !turns.length) return;
    const snapObj = buildExportSnapshotObject();
    const csv = formatTranscriptCsv(snapObj.turns, snapObj.speakerNames, {
      trimPlan: snapObj.trimPlan,
    });
    const snap = await exportBlobWithSnapshot(
      () => new Blob([csv], { type: "text/csv;charset=utf-8" }),
      {
        id: currentSource.id,
        label: currentSource.label,
        ext: "csv",
        denoised: Boolean(stage1Result),
        trimmed: Boolean(silenceTrimEnabled && trimPlan?.cuts?.length),
      },
    );
    setStatus(`Exported formula-safe transcript spreadsheet ${snap.filename}.`, "ok");
  });

  dlJsonBtn.addEventListener("click", async () => {
    if (!currentSource) return;
    const snapObj = buildExportSnapshotObject();
    const json = formatStudioJson(snapObj);
    const snap = await exportBlobWithSnapshot(
      () => new Blob([json], { type: "application/json;charset=utf-8" }),
      {
        id: currentSource.id,
        label: currentSource.label,
        ext: "json",
        denoised: Boolean(stage1Result),
        trimmed: Boolean(silenceTrimEnabled && trimPlan?.cuts?.length),
      },
    );
    setStatus(`Exported studio telemetry ${snap.filename}.`, "ok");
  });

  copySrtBtn.addEventListener("click", async () => {
    if (!turns.length) return;
    const srt = formatSrt(turns, speakerNames, { trimPlan });
    try {
      await navigator.clipboard.writeText(srt);
      setStatus("Copied SubRip (.srt) subtitles to clipboard.", "ok");
    } catch {
      setStatus("Clipboard copy unavailable — use Download .SRT instead.", "err");
    }
  });

  // WebMCP progressive browser-agent tool registration (feature-detected, zero-overhead fallback)
  if (
    typeof navigator !== "undefined" && typeof navigator.modelContext?.registerTool === "function"
  ) {
    try {
      navigator.modelContext.registerTool({
        name: "podcast_studio_export_srt",
        description:
          "Return the current speaker-attributed SubRip (.srt) subtitles with silence-trim timestamps.",
        inputSchema: { type: "object", properties: {} },
        execute: async () => ({
          srt: formatSrt(turns, speakerNames, { trimPlan }),
          turns: turns.length,
          savedSec: Number((trimPlan?.savedSec || 0).toFixed(2)),
        }),
      });
      navigator.modelContext.registerTool({
        name: "podcast_studio_rename_speaker",
        description:
          "Globally rename a detected speaker (spk-0, spk-1, spk-2, spk-3) across all transcript turns.",
        inputSchema: {
          type: "object",
          properties: {
            speakerKey: { type: "string", enum: ["spk-0", "spk-1", "spk-2", "spk-3"] },
            name: { type: "string", maxLength: 24 },
          },
          required: ["speakerKey", "name"],
        },
        execute: async ({ speakerKey, name }) => {
          return renameSpeakerGlobally(speakerKey, name);
        },
      });
    } catch { /* progressive WebMCP enhancement */ }
  }

  // Responsive canvas redraw + light/dark scheme reactivity
  const resizeObserver = typeof ResizeObserver === "function"
    ? new ResizeObserver(() => drawTimeline())
    : null;
  resizeObserver?.observe(timelineCanvas);
  const darkMq = window.matchMedia?.("(prefers-color-scheme: dark)");
  darkMq?.addEventListener?.("change", () => drawTimeline());

  // ── Four Shared Auto-Init Model Loaders (Exact Standalone Cache Keys!) ────────────────────────

  function onStageReady(stageKey) {
    ready[stageKey] = true;
    syncControls();
    if (packing) return;
    if (anyBusy()) {
      pendingReadyRerun = true;
      return;
    }
    if (!currentSource) return;
    if (pendingRunMode) {
      const mode = pendingRunMode;
      pendingRunMode = null;
      void runPipeline({ mode });
      return;
    }
    if (stageKey === "gtcrn" && !stage1Result) {
      void runPipeline({ mode: "auto" });
    } else if ((stageKey === "vad" && !stage2Result) || (stageKey === "diar" && !stage3Result)) {
      void runPipeline({ mode: ready.asr && !stage4Result ? "auto" : "segment-only" });
    } else if (stageKey === "asr" && !stage4Result) {
      void runPipeline({ mode: "transcribe-only" });
    }
  }

  function onStageDispose(stageKey, label) {
    ready[stageKey] = false;
    const wasBusy = busy[stageKey];
    busy[stageKey] = false;
    syncControls();
    // Preserve all other completed stages cleanly and NEVER flash .status.err!
    if (!wasBusy && !anyBusy()) {
      setStatus(
        `${label} released from memory. Remaining studio stages & transcript edits stay active; reload anytime from Cache Storage.`,
        "",
      );
    }
    drawTimeline();
  }

  stageLoaders.gtcrn = createModelLoader({
    mount: $("loader-gtcrn"),
    group: false,
    label: "Stage 1 · GTCRN Denoiser",
    model: {
      modelId: GTCRN_MODEL_ID,
      runtime: "onnxruntime-web",
      dtype: "fp32",
      sizeMB: GTCRN_SIZE_MB,
      requiresWebGPU: false,
    },
    load: async (onProgress) => {
      await gtcrnClient.load(onProgress);
      return gtcrnClient;
    },
    dispose: async () => {
      await gtcrnClient.dispose("GTCRN Denoiser released from memory");
    },
    onReady: () => onStageReady("gtcrn"),
    onDispose: () => onStageDispose("gtcrn", "Stage 1 GTCRN Denoiser"),
  });

  stageLoaders.vad = createModelLoader({
    mount: $("loader-vad"),
    group: false,
    label: "Stage 2 · Silero VAD v5",
    model: {
      modelId: SILERO_VAD_MODEL_ID,
      runtime: "onnxruntime-web",
      dtype: "fp32",
      sizeMB: SILERO_VAD_SIZE_MB,
      requiresWebGPU: false,
    },
    load: async (onProgress) => {
      await vadClient.load(onProgress);
      return vadClient;
    },
    dispose: async () => {
      await vadClient.dispose("Silero VAD v5 released from memory");
    },
    onReady: () => onStageReady("vad"),
    onDispose: () => onStageDispose("vad", "Stage 2 Silero VAD v5"),
  });

  stageLoaders.diar = createModelLoader({
    mount: $("loader-diar"),
    group: false,
    label: "Stage 3 · Pyannote Diarization",
    model: {
      modelId: PYANNOTE_MODEL_ID,
      runtime: "transformers.js",
      dtype: "fp32",
      sizeMB: PYANNOTE_SIZE_MB,
      requiresWebGPU: false,
    },
    load: async (onProgress) => {
      await diarClient.load(onProgress);
      return diarClient;
    },
    dispose: async () => {
      await diarClient.dispose("Pyannote Diarization released from memory");
    },
    onReady: () => onStageReady("diar"),
    onDispose: () => onStageDispose("diar", "Stage 3 Pyannote Diarization"),
  });

  stageLoaders.asr = createModelLoader({
    mount: $("loader-asr"),
    group: false,
    label: "Stage 4 · Moonshine Base ASR",
    model: {
      modelId: MOONSHINE_MODEL_ID,
      runtime: "transformers.js",
      dtype: MOONSHINE_DTYPE,
      sizeMB: MOONSHINE_SIZE_MB,
      requiresWebGPU: false,
    },
    load: async (onProgress) => {
      await asrClient.load(onProgress);
      return asrClient;
    },
    dispose: async () => {
      await asrClient.dispose("Moonshine Base ASR released from memory");
    },
    onReady: () => onStageReady("asr"),
    onDispose: () => onStageDispose("asr", "Stage 4 Moonshine Base ASR"),
  });

  const packMount = document.querySelector("[data-model-pack]");
  if (packMount && typeof createModelPack === "function") {
    packBar = createModelPack({
      mount: packMount,
      loaders: [stageLoaders.gtcrn, stageLoaders.vad, stageLoaders.diar, stageLoaders.asr],
      title: `Broadcast Mastering Models (~${TOTAL_BUNDLE_SIZE_MB} MB · CPU WASM)`,
      description:
        "Downloads and runs GTCRN denoiser, Silero VAD v5, Pyannote speaker diarization, and Moonshine Base ASR locally in your browser.",
      tuckIndividual: true,
    });
    let packTeardownSeen = false;
    packBar.subscribe((packSnap) => {
      const wasPacking = packing;
      const isBusy = packSnap.state === "busy";
      packPercent = isBusy && Number.isFinite(packSnap.progress?.percent)
        ? Math.round(packSnap.progress.percent)
        : null;
      if (isBusy) {
        const anyTeardown = Boolean(
          packSnap.loaders?.some((l) => l.operation === "releasing" || l.operation === "clearing"),
        );
        if (anyTeardown) packTeardownSeen = true;
        if (!anyTeardown && !anyBusy()) {
          if (pipelineProgress) {
            pipelineProgress.hidden = false;
            if (packPercent != null) {
              pipelineProgress.max = 100;
              pipelineProgress.value = packPercent;
            } else {
              pipelineProgress.removeAttribute("value");
            }
          }
          setStatus(
            packSnap.activeStageText ||
              `Loading local mastering models (${packSnap.readyCount}/${packSnap.total} ready)…`,
          );
        }
      }
      packing = isBusy;
      syncControls();
      if (wasPacking && !packing) {
        if (pipelineProgress) {
          pipelineProgress.hidden = true;
          pipelineProgress.value = 0;
        }
        const wasTeardown = packTeardownSeen;
        packTeardownSeen = false;
        if (wasTeardown) {
          pendingRunMode = null;
          return;
        }
        const mode = pendingRunMode || "auto";
        pendingRunMode = null;
        if (currentSource && (ready.gtcrn || ready.vad || ready.diar || ready.asr) && !anyBusy()) {
          queueMicrotask(() => void runPipeline({ mode }));
        }
      }
    });
  }

  // Clean worker, AudioContext, mic tracks, pending drafts, and ObjectURL release on pagehide
  window.addEventListener("pagehide", () => {
    pageUnloading = true;
    runSeq++;
    sampleSeq++;
    sourceApplySeq++;
    clearPendingDraftSave();
    stopPlayback({ resetToStart: false });
    micController.abort({ unloaded: true });
    if (sharedDecodeCtx) {
      try {
        void sharedDecodeCtx.close();
      } catch { /* ignore */ }
      sharedDecodeCtx = null;
    }
    resizeObserver?.disconnect();
    revokeAllDownloadUrls();
    void gtcrnClient.dispose("Page unloading");
    void vadClient.dispose("Page unloading");
    void diarClient.dispose("Page unloading");
    void asrClient.dispose("Page unloading");
  });

  // Expose light diagnostic hook for testing without polluting globals
  if (!prefersReducedMotion()) {
    timelineCanvas.dataset.motion = "full";
  } else {
    timelineCanvas.dataset.motion = "reduced";
  }

  // Boot default noisy 2-speaker interview preset immediately
  syncControls();
  await selectPreset(STUDIO_PRESETS[0].id, { autoRun: true });
}
