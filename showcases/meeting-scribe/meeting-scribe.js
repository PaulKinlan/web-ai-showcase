// Interactive controller, hardened FIFO multi-worker orchestration, HiDPI Canvas 2D
// speaker-colored waveform timeline & similarity matrix, live diarization clustering,
// editable turn cards with Rampart 35-label PII scrubbing, and real local exports for
// /showcases/meeting-scribe/ ("Meeting Scribe Studio").
//
// Reuses THREE existing built model workers with ZERO weight duplication:
//   Stage 1: ../../models/moonshine-asr/worker.js          (65 MB q8)
//   Stage 2: ../../models/wespeaker-resnet34-lm/worker.js  (6.69 MB q8)
//   Stage 3: ../../models/rampart-pii/worker.js            (14.7 MB q4)
//
// Zero top-level DOM access so Node unit tests cleanly import workers, recorder, and helpers.

import {
  buildDiarizedTimeline,
  buildMeetingPresetAudio,
  clampNumber,
  computeWaveformBins,
  DEFAULT_DIARIZATION_THRESHOLD,
  DEFAULT_PII_THRESHOLD,
  encodeMonoWav,
  ENTITY_TYPE_MAP,
  extractMeetingActionItems,
  formatDisplayTime,
  formatMeetingJson,
  formatMeetingMarkdown,
  formatMeetingSrt,
  formatMeetingVtt,
  FULL_STUDIO_MB,
  getPresetById,
  LICENSED_AUDIO_SOURCES,
  MAX_AUDIO_DURATION_SEC,
  MEETING_PRESETS,
  MOONSHINE_DTYPE,
  MOONSHINE_MODEL_ID,
  MOONSHINE_SIZE_MB,
  parseWavToFloat32,
  RAMPART_DTYPE,
  RAMPART_MODEL_ID,
  RAMPART_SIZE_MB,
  REDACTION_MODES,
  resolvePipelineStatus,
  SAMPLE_PII_TURN_TEXT,
  SAMPLE_RATE,
  sanitizeFileToken,
  scrubTranscriptTurns,
  segmentSpeechTurns,
  SPEAKER_SLOTS,
  STAGE_BY_ID,
  STAGE_IDS,
  TRANSCRIBE_PACK_MB,
  WESPEAKER_DTYPE,
  WESPEAKER_MODEL_ID,
  WESPEAKER_SIZE_MB,
} from "./meeting-scribe-core.mjs";

export const STAGE_WORKER_URLS = Object.freeze({
  moonshine: new URL("../../models/moonshine-asr/worker.js", import.meta.url),
  wespeaker: new URL("../../models/wespeaker-resnet34-lm/worker.js", import.meta.url),
  rampart: new URL("../../models/rampart-pii/worker.js", import.meta.url),
});

export const TRANSCRIBE_PACK_IDS = Object.freeze(["moonshine"]);
export const FULL_STUDIO_PACK_IDS = Object.freeze(["moonshine", "wespeaker", "rampart"]);

function makeDisposedError(reason) {
  const err = new Error(reason || "Model released from memory.");
  err.isDisposed = true;
  err.code = "DISPOSED";
  return err;
}

export function isDisposedError(err) {
  return Boolean(err && (err.isDisposed === true || err.code === "DISPOSED"));
}

/**
 * Cooperative main-thread yield per modern-web-guidance (break-up-long-tasks).
 */
export async function yieldToMain() {
  if (typeof globalThis.scheduler?.yield === "function") {
    await globalThis.scheduler.yield();
  } else {
    await new Promise((resolve) => setTimeout(resolve, 0));
  }
}

// ── 1. Hardened FIFO Multi-Worker Stage Client ───────────────────────────────

export class StudioStageClient {
  constructor({ stageId, workerUrl, label = stageId, workerFactory = null }) {
    this.stageId = stageId;
    this.workerUrl = workerUrl;
    this.label = label;
    this._workerFactory = workerFactory;

    this.worker = null;
    this.ready = false;
    this.device = "wasm";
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
      this._teardownWorker(worker, err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data, worker);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || `${this.label} worker crashed or failed to start.`));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error(`${this.label} worker message deserialization failed.`));
    });

    this.worker = worker;
    return worker;
  }

  _teardownWorker(worker, err, { sendDispose = false } = {}) {
    if (this.worker === worker) this.worker = null;
    this.ready = false;
    this._loading = false;
    if (worker) {
      if (sendDispose) {
        try {
          worker.postMessage({ type: "dispose" });
        } catch { /* ignore */ }
      }
      try {
        worker.terminate();
      } catch { /* ignore */ }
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
    while (this._inFlight == null && this._queue.length > 0) {
      const job = this._queue.shift();
      if (!this.worker || this.worker !== job.worker || !this.ready) {
        job.reject(makeDisposedError(`${this.label} was released before this request started.`));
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
      if (this._loading) this.onProgress?.(msg.p);
      return;
    }
    if (msg.type === "ready") {
      this.ready = true;
      this._loading = false;
      this.device = msg.device || "wasm";
      const info = { stageId: this.stageId, device: this.device };
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      for (const w of waiters) w.resolve(info);
      this._pumpQueue();
      return;
    }
    if (msg.type === "result" || msg.type === "batchResult") {
      if (msg.id == null) return;
      const job = this._pending.get(msg.id);
      if (!job) return;
      this._pending.delete(msg.id);
      if (this._inFlight === msg.id) this._inFlight = null;
      job.resolve(msg);
      this._pumpQueue();
      return;
    }
    if (msg.type === "error") {
      const err = new Error(msg.message || `${this.label} inference error.`);
      if (msg.id != null && this._pending.has(msg.id)) {
        const job = this._pending.get(msg.id);
        this._pending.delete(msg.id);
        if (this._inFlight === msg.id) this._inFlight = null;
        job.reject(err);
        this._pumpQueue();
      } else if (!this.ready || this._loadWaiters.length > 0) {
        this._teardownWorker(worker, err);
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
      return Promise.resolve({ stageId: this.stageId, device: this.device });
    }
    const worker = this._ensureWorker();
    const shouldPost = !this._loading;
    this._loading = true;
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (shouldPost) {
        try {
          worker.postMessage({ type: "load" });
        } catch (err) {
          this._teardownWorker(worker, err instanceof Error ? err : new Error(String(err)));
        }
      }
    });
  }

  request(payloadBuilder, { transfer = [] } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error(`${this.label} is not initialised yet.`));
    }
    const worker = this.worker;
    const id = ++this._id;
    const payload = typeof payloadBuilder === "function"
      ? payloadBuilder(id)
      : { ...payloadBuilder, id };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, worker, payload, transfer, resolve, reject });
      this._pumpQueue();
    });
  }

  dispose(reason = `${this.label} released from memory`) {
    this.disposeSeq += 1;
    const w = this.worker;
    const err = makeDisposedError(reason);
    this._teardownWorker(w, err, { sendDispose: true });
  }
}

// ── 2. Unified MutationObserver Pack Driver ──────────────────────────────────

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
          if ((root.dataset?.state || "") !== "error") {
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
      if (cur === "download-required" || cur === "partial" || cur === "update") {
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

// ── 3. Generation-Guarded Microphone Recorder ────────────────────────────────

export class ScribeMicRecorder {
  constructor({
    nav = globalThis.navigator,
    MediaRecorderCtor = globalThis.MediaRecorder,
    maxDurationSec = 60,
  } = {}) {
    this._nav = nav;
    this._MediaRecorder = MediaRecorderCtor;
    this.maxDurationSec = maxDurationSec;
    this.recording = false;
    this.micPending = false;
    this._startGen = 0;
    this._stream = null;
    this._rec = null;
    this._chunks = [];
    this._timer = null;
    this._tickTimer = null;
    this._startedAt = 0;
    this._stopPromise = null;
  }

  static supported(nav = globalThis.navigator, MediaRecorderCtor = globalThis.MediaRecorder) {
    return Boolean(nav?.mediaDevices?.getUserMedia && typeof MediaRecorderCtor === "function");
  }

  _stopTracks(stream = this._stream) {
    if (!stream) return;
    try {
      for (const track of stream.getTracks?.() || []) track.stop?.();
    } catch { /* ignore */ }
    if (stream === this._stream) this._stream = null;
  }

  _clearTimers() {
    if (this._timer) {
      clearTimeout(this._timer);
      this._timer = null;
    }
    if (this._tickTimer) {
      clearInterval(this._tickTimer);
      this._tickTimer = null;
    }
  }

  async start({ onTick, onFinish, onError } = {}) {
    if (this.recording || this.micPending) return false;
    if (!ScribeMicRecorder.supported(this._nav, this._MediaRecorder)) {
      throw new Error(
        "Microphone capture is unavailable in this browser (requires HTTPS/localhost).",
      );
    }
    this.micPending = true;
    const myGen = ++this._startGen;
    let stream = null;
    try {
      stream = await this._nav.mediaDevices.getUserMedia({
        audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true },
      });
    } catch (err) {
      if (myGen === this._startGen) this.micPending = false;
      throw err;
    }

    if (myGen !== this._startGen) {
      this._stopTracks(stream);
      return false;
    }

    this._stream = stream;
    this._chunks = [];
    this._startedAt = performance.now();

    try {
      const rec = new this._MediaRecorder(stream);
      this._rec = rec;
      let resolveStop = null;
      this._stopPromise = new Promise((resolve) => {
        resolveStop = resolve;
      });

      rec.addEventListener("dataavailable", (e) => {
        if (myGen !== this._startGen) return;
        if (e.data && e.data.size > 0) this._chunks.push(e.data);
      });

      rec.addEventListener("error", (e) => {
        this._clearTimers();
        this._stopTracks();
        this.recording = false;
        this.micPending = false;
        this._rec = null;
        const err = e?.error || new Error("Microphone recording error.");
        if (myGen === this._startGen) onError?.(err);
        resolveStop?.(null);
      });

      rec.addEventListener("stop", () => {
        this._clearTimers();
        this._stopTracks();
        this.recording = false;
        this.micPending = false;
        this._rec = null;
        const captured = this._chunks;
        this._chunks = [];
        if (myGen !== this._startGen) {
          resolveStop?.(null);
          return;
        }
        if (!captured.length) {
          onFinish?.(null);
          resolveStop?.(null);
          return;
        }
        const blob = new Blob(captured, { type: captured[0]?.type || "audio/webm" });
        onFinish?.(blob);
        resolveStop?.(blob);
      });

      rec.start(100);
      this.recording = true;
      this.micPending = false;

      this._tickTimer = setInterval(() => {
        if (myGen !== this._startGen) return;
        onTick?.(Math.min(this.maxDurationSec, (performance.now() - this._startedAt) / 1000));
      }, 150);

      this._timer = setTimeout(() => {
        if (this.recording && myGen === this._startGen) void this.stop();
      }, this.maxDurationSec * 1000);

      return true;
    } catch (err) {
      this._clearTimers();
      this._stopTracks();
      this.recording = false;
      this.micPending = false;
      this._rec = null;
      throw err;
    }
  }

  async stop() {
    if (this.micPending && !this.recording) {
      this._startGen += 1;
      this.micPending = false;
      this._stopTracks();
      return null;
    }
    if (this._rec && this._rec.state !== "inactive") {
      try {
        this._rec.stop();
      } catch {
        this._clearTimers();
        this._stopTracks();
        this.recording = false;
      }
    } else {
      this._clearTimers();
      this._stopTracks();
      this.recording = false;
    }
    return this._stopPromise ? await this._stopPromise : null;
  }

  abort() {
    this._startGen += 1;
    this.micPending = false;
    this._clearTimers();
    if (this._rec && this._rec.state !== "inactive") {
      try {
        this._rec.stop();
      } catch { /* ignore */ }
    }
    this._rec = null;
    this.recording = false;
    this._stopTracks();
  }
}

// ── 4. WebMCP Progressive Registration ───────────────────────────────────────

export function registerScribeWebMcpTools(
  api,
  { nav = globalThis.navigator, controller = null } = {},
) {
  const mc = nav?.modelContext;
  if (!mc || typeof mc.registerTool !== "function") {
    return { registered: [], cleanup: () => {} };
  }
  const ac = controller || new AbortController();
  const signal = ac.signal;
  const toolDefs = [
    {
      name: "meeting_scribe_get_snapshot",
      description:
        "Return the structured Meeting Scribe Studio snapshot (speaker-attributed turns, cosine similarity matrix, talk-time breakdown, and Rampart PII audit summary).",
      inputSchema: { type: "object", properties: {} },
      execute: async () => api.getSnapshot(),
    },
    {
      name: "meeting_scribe_set_redaction_mode",
      description:
        "Switch the active Rampart PII scrubbing mode ('original', 'tag', 'block', or 'pseudonym').",
      inputSchema: {
        type: "object",
        properties: { mode: { type: "string", enum: ["original", "tag", "block", "pseudonym"] } },
        required: ["mode"],
      },
      execute: async ({ mode } = {}) => api.setRedactionMode(mode),
    },
    {
      name: "meeting_scribe_rename_speaker",
      description: "Rename a diarized speaker slot (e.g. spk-0 -> Alex).",
      inputSchema: {
        type: "object",
        properties: { speakerKey: { type: "string" }, name: { type: "string" } },
        required: ["speakerKey", "name"],
      },
      execute: async ({ speakerKey, name } = {}) => api.renameSpeaker(speakerKey, name),
    },
  ];

  const registered = [];
  for (const def of toolDefs) {
    try {
      mc.registerTool(def, { signal });
      registered.push(def.name);
    } catch { /* ignore browser-specific registration differences */ }
  }

  return {
    registered,
    cleanup() {
      ac.abort();
      if (typeof mc.unregisterTool === "function") {
        for (const name of registered) {
          try {
            mc.unregisterTool(name);
          } catch { /* ignore */ }
        }
      }
    },
  };
}

// ── 5. Pure Canvas Geometry & Audio Resampling Helpers ───────────────────────

export function computeTimelineGeometry(width, height) {
  const w = Math.max(240, Number(width) || 640);
  const h = Math.max(150, Number(height) || 210);
  const padX = w < 420 ? 10 : 14;
  const padTop = 26;
  const padBottom = 22;
  return {
    width: w,
    height: h,
    padX,
    padTop,
    padBottom,
    plotW: Math.max(120, w - padX * 2),
    plotH: Math.max(80, h - padTop - padBottom),
  };
}

export function projectXToTime(x, geom, durationSec) {
  const dur = Math.max(0.01, Number(durationSec) || 0.01);
  const frac = Math.max(0, Math.min(1, (x - geom.padX) / geom.plotW));
  return frac * dur;
}

function resampleLinear(pcm, fromRate, toRate = SAMPLE_RATE) {
  if (!pcm || !pcm.length) return new Float32Array(0);
  if (fromRate === toRate) return pcm instanceof Float32Array ? pcm : Float32Array.from(pcm);
  const ratio = fromRate / toRate;
  const outLen = Math.max(1, Math.round(pcm.length / ratio));
  const out = new Float32Array(outLen);
  for (let i = 0; i < outLen; i++) {
    const pos = i * ratio;
    const lo = Math.floor(pos);
    const hi = Math.min(pcm.length - 1, lo + 1);
    const frac = pos - lo;
    out[i] = pcm[lo] * (1 - frac) + pcm[hi] * frac;
  }
  return out;
}

async function decodeAnyAudioTo16k(arrayBuffer) {
  // Fast zero-gesture WAV path for 16 kHz / standard PCM WAVs (works cleanly in headless browsers too).
  try {
    const wav = parseWavToFloat32(arrayBuffer);
    const pcm = resampleLinear(wav.pcm, wav.sampleRate, SAMPLE_RATE);
    const maxSamples = MAX_AUDIO_DURATION_SEC * SAMPLE_RATE;
    const clipped = pcm.length > maxSamples ? pcm.subarray(0, maxSamples) : pcm;
    return {
      pcm: clipped,
      durationSec: clipped.length / SAMPLE_RATE,
      truncated: pcm.length > maxSamples,
    };
  } catch { /* fall through to AudioContext for compressed formats (.mp3/.ogg/.webm/.m4a) */ }

  const AC = globalThis.AudioContext || globalThis.webkitAudioContext;
  if (typeof AC !== "function") {
    throw new Error("Audio decoding requires Web Audio AudioContext or a standard PCM WAV file.");
  }
  const ctx = new AC();
  try {
    const decoded = await ctx.decodeAudioData(arrayBuffer.slice(0));
    const cappedDur = Math.min(decoded.duration, MAX_AUDIO_DURATION_SEC);
    const frames = Math.max(1, Math.ceil(cappedDur * SAMPLE_RATE));
    const off = new OfflineAudioContext(1, frames, SAMPLE_RATE);
    const src = off.createBufferSource();
    src.buffer = decoded;
    src.connect(off.destination);
    src.start(0, 0, cappedDur);
    const rendered = await off.startRendering();
    return {
      pcm: new Float32Array(rendered.getChannelData(0)),
      durationSec: cappedDur,
      truncated: decoded.duration > MAX_AUDIO_DURATION_SEC,
    };
  } finally {
    try {
      await ctx.close();
    } catch { /* ignore */ }
  }
}

// ── 6. Main Application Mount ────────────────────────────────────────────────

export function initMeetingScribeStudio({ createModelLoader }) {
  const $ = (id) => document.getElementById(id);

  const presetRow = $("presetRow");
  const audioFileLabel = $("audioFileLabel");
  const audioFileInput = $("audioFileInput");
  const micBtn = $("micBtn");
  const loadFullPackBtn = $("loadFullPackBtn");
  const loadTranscribePackBtn = $("loadTranscribePackBtn");
  const runPipelineBtn = $("runPipelineBtn");
  const studioStatus = $("studioStatus");
  const pipelineProgress = $("pipelineProgress");
  const workspaceFrame = $("workspaceFrame");
  const sheetTitleEl = $("transcript-h");
  const sheetMetaEl = $("sheetMeta");
  const actionItemsListEl = $("actionItemsList");
  const actionCountNoteEl = $("actionCountNote");

  const timelineCanvas = $("timelineCanvas");
  const scrubReadout = $("scrubReadout");
  const audioPlayer = $("audioPlayer");
  const playPauseBtn = $("playPauseBtn");
  const prevTurnBtn = $("prevTurnBtn");
  const nextTurnBtn = $("nextTurnBtn");
  const clipCaption = $("clipCaption");

  const diarThreshSlider = $("diarThreshSlider");
  const diarThreshVal = $("diarThreshVal");
  const speakerListEl = $("speakerList");
  const simMatrixCanvas = $("simMatrixCanvas");

  const mAsrLatency = $("mAsrLatency");
  const mDiarLatency = $("mDiarLatency");
  const mPiiLatency = $("mPiiLatency");
  const mNanTotal = $("mNanTotal");

  const modeGroup = $("modeGroup");
  const piiThreshSlider = $("piiThreshSlider");
  const piiThreshVal = $("piiThreshVal");
  const piiRiskPill = $("piiRiskPill");
  const piiRegimeNote = $("piiRegimeNote");
  const addSamplePiiBtn = $("addSamplePiiBtn");
  const rescanPiiBtn = $("rescanPiiBtn");
  const turnListEl = $("turnList");

  const exportMdBtn = $("exportMdBtn");
  const exportSrtBtn = $("exportSrtBtn");
  const exportVttBtn = $("exportVttBtn");
  const exportJsonBtn = $("exportJsonBtn");
  const exportStatus = $("exportStatus");

  const clients = {
    moonshine: new StudioStageClient({
      stageId: "moonshine",
      workerUrl: STAGE_WORKER_URLS.moonshine,
      label: "Moonshine Base ASR",
    }),
    wespeaker: new StudioStageClient({
      stageId: "wespeaker",
      workerUrl: STAGE_WORKER_URLS.wespeaker,
      label: "WeSpeaker ResNet34-LM",
    }),
    rampart: new StudioStageClient({
      stageId: "rampart",
      workerUrl: STAGE_WORKER_URLS.rampart,
      label: "Rampart PII",
    }),
  };

  const state = {
    activePresetId: MEETING_PRESETS[0].id,
    clipTitle: MEETING_PRESETS[0].title,
    clipAttribution: "",
    pcm: null,
    waveBins: null,
    durationSec: 0,
    audioBlobUrl: null,
    pendingDownloadUrls: new Set(),

    rawTurns: [], // [{ turnIndex, startSec, endSec, durationSec, startSample, endSample, text, embedding, rawPiiTokens, piiNanCount, isManual }]
    diarizedTurns: [],
    scrubbedTurns: [],
    speakers: [],
    similarityMatrix: [],
    speakerNames: { ...MEETING_PRESETS[0].defaultSpeakerNames },

    diarizationThreshold: DEFAULT_DIARIZATION_THRESHOLD,
    piiThreshold: DEFAULT_PII_THRESHOLD,
    redactionMode: "tag",
    piiRisk: { totalSpans: 0, regimes: [], level: "Low (No PII detected)", severity: "good" },
    piiNanCount: 0,

    activeTurnIndex: 0,
    playheadSec: 0,
    hoverSec: null,
    isScrubbing: false,

    stageStates: { moonshine: "checking", wespeaker: "checking", rampart: "checking" },
    stageProgress: { moonshine: 0, wespeaker: 0, rampart: 0 },
    stageErrors: { moonshine: null, wespeaker: null, rampart: null },
    checkedActions: new Set(),
    sourceError: null,
    disposing: { moonshine: false, wespeaker: false, rampart: false },
    timingsMs: { moonshine: null, wespeaker: null, rampart: null },
    busy: false,
    packing: false,
    readingSource: false,
    activeStageId: null,
    pendingDiarCatchup: false,
    runSeq: 0,
    sourceSeq: 0,
    loadedSourceCache: new Map(),
    rescanTimer: null,
  };

  const micRecorder = new ScribeMicRecorder({ maxDurationSec: 60 });
  if (!ScribeMicRecorder.supported()) {
    micBtn.disabled = true;
    micBtn.title =
      "Microphone capture requires a secure context (HTTPS/localhost) with MediaRecorder.";
  }

  function isIdle() {
    return (
      !state.busy &&
      !state.packing &&
      !state.readingSource &&
      !micRecorder.recording &&
      !micRecorder.micPending
    );
  }

  function getThemePalette() {
    const cs = getComputedStyle(document.body);
    const val = (name, fallback) => cs.getPropertyValue(name).trim() || fallback;
    return {
      color: val("--color", "CanvasText"),
      bgRaised: val("--bg-raised", "Canvas"),
      bgSecondary: val("--bg-secondary", "Canvas"),
      border: val("--border", "GrayText"),
      muted: val("--muted", "GrayText"),
      accent: val("--accent", "Highlight"),
      accentInk: val("--accent-ink", "HighlightText"),
      good: val("--good", "Highlight"),
      warn: val("--warn", "Mark"),
      bad: val("--bad", "Mark"),
    };
  }

  function tokenColor(palette, token) {
    if (token === "--good") return palette.good;
    if (token === "--warn") return palette.warn;
    if (token === "--bad") return palette.bad;
    if (token === "--color") return palette.color;
    return palette.accent;
  }

  function setStatusDisplay() {
    const anyDisposing = Object.values(state.disposing).some(Boolean);
    const resolved = resolvePipelineStatus({
      stageStates: state.stageStates,
      stageErrors: state.stageErrors,
      sourceError: state.sourceError,
      busy: state.busy,
      packing: state.packing,
      readingSource: state.readingSource,
      isDisposing: anyDisposing,
      activeClipLabel: state.clipTitle,
      turnCount: state.scrubbedTurns.length,
      speakerCount: state.speakers.length,
      piiSpanCount: state.piiRisk?.totalSpans || 0,
    });
    studioStatus.textContent = resolved.text;
    studioStatus.classList.remove("ok", "err", "warn");
    if (resolved.tone === "ok") studioStatus.classList.add("ok");
    else if (resolved.tone === "err") studioStatus.classList.add("err");
    else if (resolved.tone === "warn") studioStatus.classList.add("warn");
  }

  function syncInlineProgress() {
    if (!pipelineProgress) return;
    const anyDownloading = STAGE_IDS.some(
      (id) => state.stageStates[id] === "downloading" || state.stageStates[id] === "initialising",
    );
    if (state.packing || anyDownloading) {
      const weights = {
        moonshine: MOONSHINE_SIZE_MB,
        wespeaker: WESPEAKER_SIZE_MB,
        rampart: RAMPART_SIZE_MB,
      };
      let totalW = 0;
      let doneW = 0;
      for (const id of STAGE_IDS) {
        const w = weights[id] || 1;
        totalW += w;
        if (state.stageStates[id] === "ready") {
          doneW += w;
        } else {
          doneW += w * clampNumber(state.stageProgress[id], 0, 0.98, 0);
        }
      }
      const pct = totalW > 0 ? Math.min(99, Math.round((doneW / totalW) * 100)) : 0;
      pipelineProgress.hidden = false;
      if (pct > 0) {
        pipelineProgress.value = pct;
      } else {
        pipelineProgress.removeAttribute("value");
      }
      return;
    }
    if (state.busy) {
      pipelineProgress.hidden = false;
      pipelineProgress.removeAttribute("value");
      return;
    }
    pipelineProgress.hidden = true;
    pipelineProgress.value = 0;
  }

  function syncControls() {
    const micActive = micRecorder.recording || micRecorder.micPending;
    const busyOrPack = state.busy || state.packing || state.readingSource || micActive;
    const moonshineReady = state.stageStates.moonshine === "ready";
    const rampartReady = state.stageStates.rampart === "ready";
    const allReady = FULL_STUDIO_PACK_IDS.every((id) => state.stageStates[id] === "ready");
    const hasTurns = state.scrubbedTurns.length > 0;
    const hasAudioTurns = state.scrubbedTurns.some((t) => !t.isManual);

    loadFullPackBtn.disabled = busyOrPack || allReady;
    loadTranscribePackBtn.disabled = busyOrPack || moonshineReady;
    // Keep primary CTA enabled on fresh visit so users can download & transcribe in one click
    runPipelineBtn.disabled = busyOrPack || !state.pcm;
    if (state.packing) {
      runPipelineBtn.textContent = "Downloading models…";
    } else if (state.busy) {
      runPipelineBtn.textContent = "Transcribing…";
    } else if (moonshineReady) {
      runPipelineBtn.textContent = "Transcribe & Redact";
    } else {
      runPipelineBtn.textContent = `Download & Transcribe (~${FULL_STUDIO_MB} MB)`;
    }

    if (sheetTitleEl) {
      sheetTitleEl.textContent = state.clipTitle || "Meeting Minutes";
    }
    if (sheetMetaEl) {
      const durTxt = state.durationSec > 0 ? `${state.durationSec.toFixed(1)} s` : "0.0 s";
      const spkTxt = state.speakers.length > 0
        ? `${state.speakers.length} speaker(s)`
        : "16 kHz local";
      const turnTxt = hasTurns ? `${state.scrubbedTurns.length} turn(s)` : "Zero uploads";
      sheetMetaEl.textContent = `${durTxt} · ${spkTxt} · ${turnTxt}`;
    }

    syncInlineProgress();

    audioFileInput.disabled = busyOrPack;
    if (audioFileInput.disabled) audioFileLabel.setAttribute("data-disabled", "true");
    else audioFileLabel.removeAttribute("data-disabled");

    // Keep micBtn enabled while actively recording so Stop is never trapped.
    micBtn.disabled = state.busy ||
      state.packing ||
      state.readingSource ||
      micRecorder.micPending ||
      !ScribeMicRecorder.supported();
    for (const btn of presetRow.querySelectorAll("button")) {
      btn.disabled = busyOrPack;
    }

    playPauseBtn.disabled = !state.durationSec || micActive;
    prevTurnBtn.disabled = !hasAudioTurns || micActive;
    nextTurnBtn.disabled = !hasAudioTurns || micActive;
    diarThreshSlider.disabled = busyOrPack || !hasAudioTurns ||
      state.stageStates.wespeaker !== "ready";
    piiThreshSlider.disabled = busyOrPack || !hasTurns || !rampartReady;
    addSamplePiiBtn.disabled = busyOrPack || !rampartReady;
    rescanPiiBtn.disabled = busyOrPack || !rampartReady || !hasTurns;

    for (const inp of speakerListEl.querySelectorAll(".speaker-rename-input")) {
      inp.disabled = busyOrPack;
    }
    for (const ta of turnListEl.querySelectorAll(".turn-editor")) {
      ta.disabled = busyOrPack;
    }

    for (const btn of modeGroup.querySelectorAll("button")) {
      const m = btn.dataset.mode;
      const isAct = m === state.redactionMode;
      btn.classList.toggle("active", isAct);
      btn.setAttribute("aria-pressed", String(isAct));
      btn.disabled = busyOrPack;
    }

    exportMdBtn.disabled = busyOrPack || !hasTurns;
    exportSrtBtn.disabled = busyOrPack || !hasTurns;
    exportVttBtn.disabled = busyOrPack || !hasTurns;
    exportJsonBtn.disabled = busyOrPack || !hasTurns;

    setStatusDisplay();
  }

  function updateTurnCardsInPlace() {
    const cards = [...turnListEl.querySelectorAll(".turn-card")];
    if (cards.length !== state.scrubbedTurns.length) return false;
    for (let idx = 0; idx < state.scrubbedTurns.length; idx++) {
      const turn = state.scrubbedTurns[idx];
      const card = cards[idx];
      card.className = `turn-card${idx === state.activeTurnIndex ? " is-active" : ""}`;
      card.dataset.token = turn.token || "--accent";
      const spkPill = card.querySelector(".speaker-pill");
      if (spkPill) {
        spkPill.dataset.token = turn.token || "--accent";
        spkPill.textContent = turn.isManual ? `${turn.speakerLabel} · Note` : turn.speakerLabel;
      }
      const piiCount = turn.spans?.length || 0;
      const piiBadge = card.querySelector(".turn-pii-badge");
      if (piiBadge) {
        piiBadge.className = `turn-pii-badge${piiCount > 0 ? " has-pii" : ""}`;
        piiBadge.textContent = piiCount > 0 ? `${piiCount} PII` : "Clean";
      }
      const preview = card.querySelector(".turn-preview");
      if (preview) preview.replaceChildren(...buildHighlightedPreviewNodes(turn));
      const editor = card.querySelector(".turn-editor");
      if (editor && document.activeElement !== editor && editor.value !== turn.text) {
        editor.value = turn.text;
      }
    }
    return true;
  }

  function recomputeTimelineAndPii({ preserveEditors = false } = {}) {
    const embeddings = state.rawTurns.map((t) => t.embedding);
    const diar = buildDiarizedTimeline({
      turns: state.rawTurns,
      embeddings,
      threshold: state.diarizationThreshold,
      speakerNames: state.speakerNames,
    });
    state.diarizedTurns = diar.turns;
    state.speakers = diar.speakers;
    state.similarityMatrix = diar.similarityMatrix;

    const scrubbed = scrubTranscriptTurns(diar.turns, {
      mode: state.redactionMode,
      minScore: state.piiThreshold,
    });
    state.scrubbedTurns = scrubbed.turns;
    state.piiRisk = scrubbed.risk;
    state.piiNanCount = scrubbed.nanCount;

    renderSpeakersPanel();
    renderActionItemsPanel();
    renderSimilarityMatrixCanvas();
    renderPiiSummary();
    if (!preserveEditors || !updateTurnCardsInPlace()) {
      renderTurnList();
    }
    renderTimelineCanvas();
    updateTelemetryTiles();
    syncControls();
  }

  function updateTelemetryTiles() {
    mAsrLatency.textContent = state.timingsMs.moonshine != null
      ? `${state.timingsMs.moonshine} ms`
      : "—";
    mDiarLatency.textContent = state.timingsMs.wespeaker != null
      ? `${state.timingsMs.wespeaker} ms`
      : "—";
    mPiiLatency.textContent = state.timingsMs.rampart != null
      ? `${state.timingsMs.rampart} ms`
      : "—";
    mNanTotal.textContent = `${state.piiNanCount} NaNs`;
  }

  // ── 7. Canvas 2D Renderers (Strictly Computed CSS Tokens) ───────────────────

  function renderTimelineCanvas() {
    if (!timelineCanvas) return;
    const palette = getThemePalette();
    const dpr = Math.min(2, globalThis.devicePixelRatio || 1);
    const w = timelineCanvas.clientWidth || 680;
    const h = timelineCanvas.clientHeight || 210;
    if (
      timelineCanvas.width !== Math.round(w * dpr) || timelineCanvas.height !== Math.round(h * dpr)
    ) {
      timelineCanvas.width = Math.round(w * dpr);
      timelineCanvas.height = Math.round(h * dpr);
    }
    const ctx = timelineCanvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    ctx.fillStyle = palette.bgRaised;
    ctx.fillRect(0, 0, w, h);

    const geom = computeTimelineGeometry(w, h);
    const dur = Math.max(0.01, state.durationSec || 1);
    const midY = geom.padTop + geom.plotH / 2;

    // Draw diarized speaker turn bands behind waveform (skip text-only manual notes)
    for (let i = 0; i < state.scrubbedTurns.length; i++) {
      const turn = state.scrubbedTurns[i];
      if (turn.isManual) continue;
      const x0 = geom.padX + (Math.max(0, turn.startSec) / dur) * geom.plotW;
      const x1 = geom.padX + (Math.min(dur, turn.endSec) / dur) * geom.plotW;
      const bw = Math.max(6, x1 - x0);
      const spkColor = tokenColor(palette, turn.token);
      const isAct = i === state.activeTurnIndex;

      ctx.save();
      ctx.globalAlpha = isAct ? 0.2 : 0.11;
      ctx.fillStyle = spkColor;
      ctx.fillRect(x0, geom.padTop, bw, geom.plotH);

      ctx.globalAlpha = isAct ? 0.92 : 0.55;
      ctx.fillRect(x0, geom.padTop, bw, 4);
      ctx.restore();

      // Top speaker badge above each turn band
      if (bw >= 34) {
        ctx.save();
        ctx.fillStyle = spkColor;
        ctx.font = "600 11px ui-monospace, SFMono-Regular, Menlo, monospace";
        const tagText = `${turn.speakerLabel}`;
        ctx.fillText(tagText, x0 + 4, geom.padTop - 8, Math.max(20, bw - 8));
        ctx.restore();
      }

      // Red PII dot indicator on bottom edge if turn has PII spans
      if (turn.spans && turn.spans.length > 0) {
        ctx.save();
        ctx.fillStyle = palette.bad;
        ctx.beginPath();
        ctx.arc(x0 + bw / 2, geom.padTop + geom.plotH - 6, 4, 0, Math.PI * 2);
        ctx.fill();
        ctx.restore();
      }
    }

    // Center axis
    ctx.strokeStyle = palette.border;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(geom.padX, midY);
    ctx.lineTo(geom.padX + geom.plotW, midY);
    ctx.stroke();

    // PCM waveform envelope colored by turn owner
    const bins = state.waveBins;
    if (bins && bins.bins > 0) {
      const n = bins.bins;
      const barW = geom.plotW / n;
      for (let b = 0; b < n; b++) {
        const tSec = ((b + 0.5) / n) * dur;
        const owner = state.scrubbedTurns.find((t) => tSec >= t.startSec && tSec <= t.endSec);
        const col = owner ? tokenColor(palette, owner.token) : palette.muted;
        const x = geom.padX + b * barW;
        const lo = midY + bins.min[b] * (geom.plotH * 0.44);
        const hi = midY + bins.max[b] * (geom.plotH * 0.44);
        ctx.strokeStyle = col;
        ctx.globalAlpha = owner ? 0.92 : 0.45;
        ctx.lineWidth = Math.max(1, barW * 0.72);
        ctx.beginPath();
        ctx.moveTo(x + barW * 0.5, lo);
        ctx.lineTo(x + barW * 0.5, hi);
        ctx.stroke();
      }
      ctx.globalAlpha = 1;
    }

    // Time ruler ticks at bottom
    ctx.fillStyle = palette.muted;
    ctx.font = "11px ui-monospace, SFMono-Regular, Menlo, monospace";
    const tickCount = w < 420 ? 4 : 6;
    for (let k = 0; k <= tickCount; k++) {
      const frac = k / tickCount;
      const tx = geom.padX + frac * geom.plotW;
      const label = formatDisplayTime(frac * dur);
      const align = k === 0 ? "left" : k === tickCount ? "right" : "center";
      ctx.textAlign = align;
      ctx.fillText(label, tx, h - 6);
    }
    ctx.textAlign = "left";

    // Hover cursor
    if (state.hoverSec != null) {
      const hx = geom.padX + (Math.max(0, Math.min(dur, state.hoverSec)) / dur) * geom.plotW;
      ctx.save();
      ctx.strokeStyle = palette.muted;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(hx, geom.padTop);
      ctx.lineTo(hx, geom.padTop + geom.plotH);
      ctx.stroke();
      ctx.restore();
    }

    // Playhead line
    const px = geom.padX + (Math.max(0, Math.min(dur, state.playheadSec)) / dur) * geom.plotW;
    ctx.save();
    ctx.strokeStyle = palette.color;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(px, geom.padTop - 4);
    ctx.lineTo(px, geom.padTop + geom.plotH + 2);
    ctx.stroke();
    ctx.fillStyle = palette.color;
    ctx.beginPath();
    ctx.arc(px, geom.padTop - 4, 4, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();

    timelineCanvas.setAttribute("aria-valuemax", dur.toFixed(2));
    timelineCanvas.setAttribute("aria-valuenow", state.playheadSec.toFixed(2));
    timelineCanvas.setAttribute(
      "aria-valuetext",
      `${formatDisplayTime(state.playheadSec)} of ${formatDisplayTime(dur)}`,
    );
    scrubReadout.textContent =
      `Playhead ${formatDisplayTime(state.playheadSec)} / ${formatDisplayTime(dur)}` +
      (state.hoverSec != null ? ` · Hover ${formatDisplayTime(state.hoverSec)}` : "");
  }

  function renderSimilarityMatrixCanvas() {
    if (!simMatrixCanvas) return;
    const palette = getThemePalette();
    const dpr = Math.min(2, globalThis.devicePixelRatio || 1);
    const mat = state.similarityMatrix;
    const n = mat?.length || 0;
    const targetCssH = n > 0 ? Math.min(320, Math.max(126, 30 + n * 24)) : 126;
    simMatrixCanvas.style.blockSize = `${targetCssH}px`;
    const w = simMatrixCanvas.clientWidth || 420;
    const h = targetCssH;
    if (
      simMatrixCanvas.width !== Math.round(w * dpr) ||
      simMatrixCanvas.height !== Math.round(h * dpr)
    ) {
      simMatrixCanvas.width = Math.round(w * dpr);
      simMatrixCanvas.height = Math.round(h * dpr);
    }
    const ctx = simMatrixCanvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = palette.bgRaised;
    ctx.fillRect(0, 0, w, h);

    if (n === 0) {
      ctx.fillStyle = palette.muted;
      ctx.font = "12px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.fillText(
        "Download all models below and run to compute turn voiceprint similarity.",
        12,
        h / 2 + 4,
        w - 24,
      );
      return;
    }

    const padL = w < 420 ? 34 : 56;
    const padT = 20;
    const padR = 12;
    const padB = 10;
    const cellW = Math.max(18, (w - padL - padR) / n);
    const cellH = Math.max(18, (h - padT - padB) / n);

    ctx.font = "600 11px ui-monospace, SFMono-Regular, Menlo, monospace";
    for (let r = 0; r < n; r++) {
      ctx.fillStyle = palette.muted;
      ctx.textAlign = "right";
      ctx.fillText(`T${r + 1}`, padL - 8, padT + r * cellH + cellH / 2 + 4);
      ctx.textAlign = "center";
      ctx.fillText(`T${r + 1}`, padL + r * cellW + cellW / 2, 14);

      for (let c = 0; c < n; c++) {
        const sim = mat[r][c] ?? 0;
        const x = padL + c * cellW;
        const y = padT + r * cellH;
        const sameSpeaker = sim >= state.diarizationThreshold;
        ctx.save();
        ctx.fillStyle = sameSpeaker ? palette.good : palette.accent;
        ctx.globalAlpha = Math.max(0.12, Math.min(0.85, (sim + 0.15) / 1.15));
        ctx.fillRect(x + 1, y + 1, cellW - 2, cellH - 2);
        ctx.restore();

        ctx.fillStyle = palette.color;
        ctx.textAlign = "center";
        ctx.fillText(sim.toFixed(2), x + cellW / 2, y + cellH / 2 + 4, cellW - 4);
      }
    }
    ctx.textAlign = "left";
  }

  // ── 8. DOM-Only Renderers (Zero .innerHTML) ────────────────────────────────

  function renderPresets() {
    const cards = MEETING_PRESETS.map((p) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `preset-pill${p.id === state.activePresetId ? " active" : ""}`;
      btn.setAttribute("aria-pressed", String(p.id === state.activePresetId));
      const strong = document.createElement("strong");
      strong.textContent = p.title;
      const sub = document.createElement("span");
      sub.textContent = p.subtitle;
      btn.append(strong, sub);
      btn.addEventListener("click", () => {
        if (!isIdle()) return;
        void selectPreset(p.id);
      });
      return btn;
    });
    presetRow.replaceChildren(...cards);
  }

  function renderSpeakersPanel() {
    if (!state.speakers.length) {
      const msg = document.createElement("p");
      msg.className = "clip-caption";
      msg.textContent =
        "Run the Scribe Pipeline to cluster speakers and rename Speaker A / Speaker B.";
      speakerListEl.replaceChildren(msg);
      return;
    }

    const cards = state.speakers.map((sp) => {
      const card = document.createElement("div");
      card.className = "speaker-card";

      const head = document.createElement("div");
      head.className = "speaker-card-head";

      const dot = document.createElement("span");
      dot.className = "speaker-dot";
      dot.dataset.token = sp.token;
      dot.setAttribute("aria-hidden", "true");

      const stats = document.createElement("span");
      stats.className = "speaker-stats";
      stats.textContent = `${sp.turnCount} turn(s) · ${sp.totalDurationSec.toFixed(1)} s (${
        sp.sharePct.toFixed(0)
      }%)`;

      head.append(dot, stats);

      const label = document.createElement("label");
      const inputId = `spk-rename-${sp.speakerKey}`;
      label.htmlFor = inputId;
      label.className = "visually-hidden";
      label.textContent = `Rename ${sp.defaultName}`;

      const input = document.createElement("input");
      input.type = "text";
      input.id = inputId;
      input.className = "speaker-rename-input";
      input.value = sp.speakerLabel;
      input.maxLength = 36;
      input.placeholder = sp.defaultName;
      input.addEventListener("input", () => {
        state.speakerNames[sp.speakerKey] = input.value;
        // Update turn badges, timeline, and risk summary without blowing away input focus
        const embeddings = state.rawTurns.map((t) => t.embedding);
        const diar = buildDiarizedTimeline({
          turns: state.rawTurns,
          embeddings,
          threshold: state.diarizationThreshold,
          speakerNames: state.speakerNames,
        });
        state.diarizedTurns = diar.turns;
        state.speakers = diar.speakers;
        const scrubbed = scrubTranscriptTurns(diar.turns, {
          mode: state.redactionMode,
          minScore: state.piiThreshold,
        });
        state.scrubbedTurns = scrubbed.turns;
        if (!updateTurnCardsInPlace()) renderTurnList();
        renderTimelineCanvas();
      });

      const track = document.createElement("div");
      track.className = "speaker-share-track";
      track.setAttribute("aria-hidden", "true");
      const fill = document.createElement("div");
      fill.className = "speaker-share-fill";
      fill.dataset.token = sp.token;
      fill.style.inlineSize = `${Math.max(4, Math.min(100, sp.sharePct)).toFixed(1)}%`;
      track.append(fill);

      card.append(head, label, input, track);
      return card;
    });

    speakerListEl.replaceChildren(...cards);
  }

  function renderActionItemsPanel() {
    if (!actionItemsListEl) return;
    const items = extractMeetingActionItems(state.scrubbedTurns);
    if (actionCountNoteEl) {
      actionCountNoteEl.textContent = `${items.length} item${items.length === 1 ? "" : "s"}`;
    }
    if (!items.length) {
      const msg = document.createElement("p");
      msg.className = "ms-action-empty";
      msg.textContent = state.scrubbedTurns.length
        ? "No explicit follow-up cues detected in these turns. Insert a note or edit any turn to capture action items."
        : "Action items and follow-up cues extracted from the transcript will appear here once transcribed.";
      actionItemsListEl.replaceChildren(msg);
      return;
    }

    const nodes = items.map((item) => {
      const checked = state.checkedActions.has(item.id);
      const row = document.createElement("div");
      row.className = `ms-action-item${checked ? " is-done" : ""}`;
      row.dataset.token = item.token || "--accent";

      const label = document.createElement("label");
      label.className = "ms-action-item-label";

      const checkbox = document.createElement("input");
      checkbox.type = "checkbox";
      checkbox.className = "ms-action-check";
      checkbox.checked = checked;
      checkbox.setAttribute("aria-label", `Mark action item from ${item.speakerLabel} complete`);
      checkbox.addEventListener("change", () => {
        if (checkbox.checked) state.checkedActions.add(item.id);
        else state.checkedActions.delete(item.id);
        row.classList.toggle("is-done", checkbox.checked);
      });

      const body = document.createElement("span");
      body.className = "ms-action-body";

      const textEl = document.createElement("span");
      textEl.className = "ms-action-text";
      textEl.textContent = item.text;

      const ownerEl = document.createElement("span");
      ownerEl.className = "ms-action-owner";
      ownerEl.textContent = item.isManual
        ? `${item.speakerLabel} · Manual note`
        : `${item.speakerLabel} · ${formatDisplayTime(item.startSec)}`;

      body.append(textEl, ownerEl);
      label.append(checkbox, body);
      row.append(label);
      return row;
    });
    actionItemsListEl.replaceChildren(...nodes);
  }

  function renderPiiSummary() {
    const risk = state.piiRisk ||
      { totalSpans: 0, regimes: [], level: "Low (No PII detected)", severity: "good" };
    piiRiskPill.dataset.severity = risk.severity || "good";
    piiRiskPill.textContent = `${risk.totalSpans} PII span(s) · ${risk.level}`;
    piiRegimeNote.textContent = risk.regimes && risk.regimes.length > 0
      ? `Triggered frameworks: ${risk.regimes.join(" · ")}`
      : "No regulated PII flagged at current threshold.";
  }

  function buildHighlightedPreviewNodes(turn) {
    const mode = state.redactionMode;
    const text = String(turn.text || "");
    const spans = Array.isArray(turn.spans) ? turn.spans : [];
    if (!text) {
      const empty = document.createElement("em");
      empty.className = "muted";
      empty.textContent = "(no speech words decoded in this segment)";
      return [empty];
    }

    if (mode === "original") {
      if (spans.length === 0) return [document.createTextNode(text)];
      const nodes = [];
      let cursor = 0;
      for (const s of spans) {
        if (s.start > cursor) nodes.push(document.createTextNode(text.slice(cursor, s.start)));
        const mark = document.createElement("mark");
        mark.className = "pii-mark";
        mark.append(document.createTextNode(text.slice(s.start, s.end)));
        const chip = document.createElement("span");
        chip.className = "pii-tag-chip";
        chip.textContent = `[${s.type}]`;
        mark.append(chip);
        nodes.push(mark);
        cursor = s.end;
      }
      if (cursor < text.length) nodes.push(document.createTextNode(text.slice(cursor)));
      return nodes;
    }

    const reps = Array.isArray(turn.replacements) ? turn.replacements : [];
    const redactedText = String(turn.redactedText ?? text);
    if (reps.length === 0) return [document.createTextNode(redactedText)];
    const nodes = [];
    let cursor = 0;
    for (const r of reps) {
      if (r.redactedStart > cursor) {
        nodes.push(document.createTextNode(redactedText.slice(cursor, r.redactedStart)));
      }
      const badge = document.createElement("span");
      badge.className = "pii-scrubbed";
      badge.title = `${r.label} (${Math.round((r.score || 0) * 100)}%)`;
      badge.textContent = r.replacement;
      nodes.push(badge);
      cursor = r.redactedEnd;
    }
    if (cursor < redactedText.length) {
      nodes.push(document.createTextNode(redactedText.slice(cursor)));
    }
    return nodes;
  }

  function renderTurnList() {
    if (!state.scrubbedTurns.length) {
      const empty = document.createElement("p");
      empty.className = "empty-turns";
      empty.textContent =
        `No transcript turns yet. Click Download & Transcribe (~${FULL_STUDIO_MB} MB) above to transcribe, separate speakers, and redact PII locally.`;
      turnListEl.replaceChildren(empty);
      return;
    }

    const cards = state.scrubbedTurns.map((turn, idx) => {
      const card = document.createElement("article");
      card.className = `turn-card${idx === state.activeTurnIndex ? " is-active" : ""}`;
      card.dataset.token = turn.token || "--accent";
      card.dataset.turnIndex = String(idx);

      const head = document.createElement("div");
      head.className = "turn-head";

      const seekBtn = document.createElement("button");
      seekBtn.type = "button";
      seekBtn.className = "seek-btn";
      seekBtn.textContent = turn.isManual
        ? "Text Note"
        : `${formatDisplayTime(turn.startSec)} – ${formatDisplayTime(turn.endSec)}`;
      seekBtn.setAttribute(
        "aria-label",
        turn.isManual
          ? `Select note turn ${idx + 1} (${turn.speakerLabel})`
          : `Seek playback to turn ${idx + 1} (${turn.speakerLabel})`,
      );
      seekBtn.addEventListener("click", () => {
        if (turn.isManual) {
          state.activeTurnIndex = idx;
          updateTurnCardsInPlace();
          return;
        }
        seekTo(turn.startSec, { play: true, turnIndex: idx });
      });

      const spkPill = document.createElement("span");
      spkPill.className = "speaker-pill";
      spkPill.dataset.token = turn.token || "--accent";
      spkPill.textContent = turn.isManual ? `${turn.speakerLabel} · Note` : turn.speakerLabel;

      const piiCount = turn.spans?.length || 0;
      const piiBadge = document.createElement("span");
      piiBadge.className = `turn-pii-badge${piiCount > 0 ? " has-pii" : ""}`;
      piiBadge.textContent = piiCount > 0 ? `${piiCount} PII` : "Clean";

      head.append(seekBtn, spkPill, piiBadge);

      const preview = document.createElement("p");
      preview.className = "turn-preview";
      preview.replaceChildren(...buildHighlightedPreviewNodes(turn));

      const editId = `turn-edit-${idx}`;
      const editLabel = document.createElement("label");
      editLabel.htmlFor = editId;
      editLabel.className = "visually-hidden";
      editLabel.textContent = `Edit turn ${idx + 1} transcript text`;

      const editor = document.createElement("textarea");
      editor.id = editId;
      editor.className = "turn-editor";
      editor.rows = 2;
      editor.value = turn.text;
      editor.addEventListener("input", () => {
        const raw = state.rawTurns[idx];
        if (!raw) return;
        raw.text = editor.value;
        raw.rawPiiTokens = null;
        raw.piiSpans = [];
        raw.piiNanCount = 0;
        recomputeTimelineAndPii({ preserveEditors: true });
        if (state.stageStates.rampart === "ready") {
          scheduleRescanPii();
        }
      });

      card.append(head, preview, editLabel, editor);
      return card;
    });

    turnListEl.replaceChildren(...cards);
  }

  // ── 9. Audio Loading, Preset Assembly & Playback Sync ──────────────────────

  function clearAudioUrl() {
    if (state.audioBlobUrl) {
      try {
        URL.revokeObjectURL(state.audioBlobUrl);
      } catch { /* ignore */ }
      state.audioBlobUrl = null;
    }
  }

  function applyLoadedAudio(
    { pcm, title, attribution, presetId = null, defaultSpeakerNames = null },
  ) {
    if (state.rescanTimer) {
      clearTimeout(state.rescanTimer);
      state.rescanTimer = null;
    }
    state.runSeq += 1;
    state.busy = false;
    state.activeStageId = null;
    state.pendingDiarCatchup = false;
    state.sourceError = null;
    state.stageErrors = { moonshine: null, wespeaker: null, rampart: null };
    clearAudioUrl();
    state.pcm = pcm;
    state.durationSec = pcm.length / SAMPLE_RATE;
    state.waveBins = computeWaveformBins(pcm, 320);
    state.clipTitle = title;
    state.clipAttribution = attribution;
    state.activePresetId = presetId;
    if (defaultSpeakerNames) state.speakerNames = { ...defaultSpeakerNames };
    else state.speakerNames = {};

    state.rawTurns = [];
    state.diarizedTurns = [];
    state.scrubbedTurns = [];
    state.speakers = [];
    state.similarityMatrix = [];
    state.activeTurnIndex = 0;
    state.playheadSec = 0;
    state.timingsMs = { moonshine: null, wespeaker: null, rampart: null };
    state.checkedActions.clear();
    state.piiNanCount = 0;
    state.piiRisk = {
      totalSpans: 0,
      regimes: [],
      level: "Low (No PII detected)",
      severity: "good",
    };

    const wavBytes = encodeMonoWav(pcm, SAMPLE_RATE);
    const blob = new Blob([wavBytes], { type: "audio/wav" });
    state.audioBlobUrl = URL.createObjectURL(blob);
    audioPlayer.src = state.audioBlobUrl;

    clipCaption.textContent = attribution;
    renderPresets();
    renderSpeakersPanel();
    renderActionItemsPanel();
    renderSimilarityMatrixCanvas();
    renderPiiSummary();
    renderTurnList();
    renderTimelineCanvas();
    updateTelemetryTiles();
    syncControls();
  }

  async function fetchLicensedSourcePcm(sourceKey) {
    if (state.loadedSourceCache.has(sourceKey)) {
      return state.loadedSourceCache.get(sourceKey);
    }
    const spec = LICENSED_AUDIO_SOURCES[sourceKey];
    if (!spec) throw new Error(`Unknown audio source: ${sourceKey}`);
    const url = new URL(spec.relPath, import.meta.url).href;
    const res = await fetch(url);
    if (!res.ok) throw new Error(`Failed to fetch ${spec.sourcePath} (${res.status}).`);
    const buf = await res.arrayBuffer();
    const { pcm } = await decodeAnyAudioTo16k(buf);
    state.loadedSourceCache.set(sourceKey, pcm);
    return pcm;
  }

  async function selectPreset(presetId) {
    const seq = ++state.sourceSeq;
    const preset = getPresetById(presetId);
    state.readingSource = true;
    state.sourceError = null;
    syncControls();
    let loadedOk = false;
    try {
      const neededKeys = [
        ...new Set(preset.timeline.filter((x) => x.type === "clip").map((x) => x.source)),
      ];
      const sourceMap = {};
      await Promise.all(
        neededKeys.map(async (k) => {
          sourceMap[k] = await fetchLicensedSourcePcm(k);
        }),
      );
      if (seq !== state.sourceSeq) return;
      const assembled = buildMeetingPresetAudio(preset, sourceMap, { sampleRate: SAMPLE_RATE });
      applyLoadedAudio({
        pcm: assembled.pcm,
        title: preset.title,
        attribution:
          `${preset.description} Sources: JFK (Public Domain) & LibriSpeech 61-70968-0000 (CC BY 4.0).`,
        presetId: preset.id,
        defaultSpeakerNames: preset.defaultSpeakerNames,
      });
      loadedOk = true;
    } catch (err) {
      if (seq !== state.sourceSeq) return;
      state.sourceError = `Could not prepare preset audio: ${err?.message ?? err}`;
    } finally {
      if (seq === state.sourceSeq) {
        state.readingSource = false;
      }
      syncControls();
    }
    if (
      loadedOk && seq === state.sourceSeq && state.stageStates.moonshine === "ready" &&
      !state.packing
    ) {
      await runFullPipeline();
    }
  }

  async function ingestUploadedFile(file) {
    if (!file || !isIdle()) return;
    const seq = ++state.sourceSeq;
    state.readingSource = true;
    state.sourceError = null;
    syncControls();
    let decodedOk = false;
    try {
      const buf = await file.arrayBuffer();
      const decoded = await decodeAnyAudioTo16k(buf);
      if (seq !== state.sourceSeq) return;
      if (decoded.pcm.length < 1600) {
        throw new Error("Audio clip is shorter than 0.1 s.");
      }
      const truncNote = decoded.truncated ? ` (capped at ${MAX_AUDIO_DURATION_SEC} s)` : "";
      applyLoadedAudio({
        pcm: decoded.pcm,
        title: file.name || "Uploaded Audio",
        attribution: `Local file: ${file.name} · ${
          decoded.durationSec.toFixed(1)
        } s @ 16 kHz mono${truncNote} · zero bytes uploaded.`,
        presetId: null,
      });
      decodedOk = true;
    } catch (err) {
      if (seq === state.sourceSeq) {
        state.sourceError = `Audio import failed: ${err?.message ?? err}`;
      }
    } finally {
      if (seq === state.sourceSeq) {
        state.readingSource = false;
      }
      syncControls();
    }
    if (
      decodedOk &&
      seq === state.sourceSeq &&
      state.stageStates.moonshine === "ready" &&
      state.pcm &&
      !state.packing
    ) {
      await runFullPipeline();
    }
  }

  function seekTo(sec, { play = false, turnIndex = null } = {}) {
    const dur = Math.max(0.01, state.durationSec || 0);
    const clamped = clampNumber(sec, 0, dur, 0);
    state.playheadSec = clamped;
    if (turnIndex != null) {
      state.activeTurnIndex = turnIndex;
    } else {
      const hit = state.scrubbedTurns.findIndex((t) =>
        clamped >= t.startSec && clamped <= t.endSec
      );
      if (hit >= 0) state.activeTurnIndex = hit;
    }
    if (audioPlayer && Number.isFinite(audioPlayer.duration)) {
      audioPlayer.currentTime = clamped;
    }
    if (play && audioPlayer) {
      audioPlayer.play().catch(() => {});
    }
    renderTimelineCanvas();
    for (const card of turnListEl.querySelectorAll(".turn-card")) {
      card.classList.toggle("is-active", Number(card.dataset.turnIndex) === state.activeTurnIndex);
    }
  }

  // ── 10. Chained 3-Model Inference Pipeline ─────────────────────────────────

  async function runRampartOnRawTurns(mySeq, myRampartDispose) {
    if (state.stageStates.rampart !== "ready" || state.rawTurns.length === 0) return;
    const texts = state.rawTurns.map((t) => String(t.text || ""));
    const res = await clients.rampart.request((id) => ({
      type: "analyzeBatch",
      id,
      texts,
      minScore: state.piiThreshold,
    }));
    if (mySeq !== state.runSeq || myRampartDispose !== clients.rampart.disposeSeq) return;
    const results = Array.isArray(res?.results) ? res.results : [];
    for (let i = 0; i < state.rawTurns.length; i++) {
      const r = results[i];
      if (!r) continue;
      state.rawTurns[i].rawPiiTokens = Array.isArray(r.tokens) ? r.tokens : null;
      state.rawTurns[i].piiSpans = Array.isArray(r.spans) ? r.spans : [];
      state.rawTurns[i].piiNanCount = Number(r.nanCount || 0);
    }
    state.timingsMs.rampart = res?.ms ?? 0;
  }

  async function runWeSpeakerOnRawTurns(mySeq, myWeSpeakerDispose) {
    const audioTurns = state.rawTurns.filter((t) => !t.isManual);
    if (state.stageStates.wespeaker !== "ready" || audioTurns.length === 0 || !state.pcm) return;
    const clips = audioTurns.map((t, idx) => ({
      key: `turn-${idx + 1}`,
      audio: state.pcm.slice(t.startSample, t.endSample),
    }));
    const embRes = await clients.wespeaker.request((id) => ({
      type: "embed",
      id,
      clips,
    }));
    if (mySeq !== state.runSeq || myWeSpeakerDispose !== clients.wespeaker.disposeSeq) return;
    const embeddings = Array.isArray(embRes?.embeddings) ? embRes.embeddings : [];
    for (let i = 0; i < audioTurns.length; i++) {
      audioTurns[i].embedding = embeddings[i] || null;
    }
    state.timingsMs.wespeaker = embRes?.ms ?? 0;
  }

  function finishActiveRun(mySeq) {
    if (mySeq === state.runSeq) {
      state.busy = false;
      state.activeStageId = null;
      syncControls();
      if (
        state.pendingDiarCatchup &&
        !state.packing &&
        !state.readingSource &&
        state.stageStates.wespeaker === "ready" &&
        state.rawTurns.some((t) => !t.isManual && !t.embedding)
      ) {
        state.pendingDiarCatchup = false;
        queueMicrotask(() => void runDiarizationCatchup());
      }
    }
  }

  async function runFullPipeline() {
    if (!state.pcm || state.stageStates.moonshine !== "ready") return;
    if (state.busy || state.packing || state.readingSource) return;
    const mySeq = ++state.runSeq;
    const myMoonDispose = clients.moonshine.disposeSeq;
    state.busy = true;
    state.sourceError = null;
    state.pendingDiarCatchup = false;
    state.stageErrors = { moonshine: null, wespeaker: null, rampart: null };
    syncControls();

    try {
      const turns = segmentSpeechTurns(state.pcm, { sampleRate: SAMPLE_RATE });
      if (turns.length === 0) {
        throw new Error("No active speech energy detected in this audio clip.");
      }

      // Stage 1: Moonshine Base ASR per speech turn
      state.activeStageId = "moonshine";
      const tAsr0 = performance.now();
      const rawTurns = [];
      for (let i = 0; i < turns.length; i++) {
        if (
          mySeq !== state.runSeq ||
          myMoonDispose !== clients.moonshine.disposeSeq ||
          state.stageStates.moonshine !== "ready"
        ) {
          return;
        }
        const t = turns[i];
        const slice = state.pcm.slice(t.startSample, t.endSample);
        const audioDur = slice.length / SAMPLE_RATE;
        const asrRes = await clients.moonshine.request(
          (id) => ({ type: "run", id, audio: slice, audioDur }),
          { transfer: [slice.buffer] },
        );
        if (mySeq !== state.runSeq || myMoonDispose !== clients.moonshine.disposeSeq) return;
        rawTurns.push({
          turnIndex: i,
          startSec: t.startSec,
          endSec: t.endSec,
          durationSec: t.durationSec,
          startSample: t.startSample,
          endSample: t.endSample,
          text: String(asrRes?.text || "").trim(),
          embedding: null,
          rawPiiTokens: null,
          piiSpans: [],
          piiNanCount: 0,
          isManual: false,
        });
        await yieldToMain();
      }
      if (mySeq !== state.runSeq || myMoonDispose !== clients.moonshine.disposeSeq) return;
      state.timingsMs.moonshine = Math.round(performance.now() - tAsr0);
      state.rawTurns = rawTurns;
      recomputeTimelineAndPii();
    } catch (err) {
      if (
        !isDisposedError(err) && mySeq === state.runSeq &&
        myMoonDispose === clients.moonshine.disposeSeq
      ) {
        state.stageErrors.moonshine = err?.message || "Transcription failed.";
      }
      finishActiveRun(mySeq);
      return;
    }

    // Stage 2: WeSpeaker ResNet34-LM 256-d x-vectors (failure never blocks Stage 3 PII scrub)
    if (state.stageStates.wespeaker === "ready" && mySeq === state.runSeq) {
      const myWeDispose = clients.wespeaker.disposeSeq;
      state.activeStageId = "wespeaker";
      try {
        await runWeSpeakerOnRawTurns(mySeq, myWeDispose);
        if (mySeq === state.runSeq && myWeDispose === clients.wespeaker.disposeSeq) {
          recomputeTimelineAndPii();
        }
      } catch (err) {
        if (
          !isDisposedError(err) && mySeq === state.runSeq &&
          myWeDispose === clients.wespeaker.disposeSeq
        ) {
          state.stageErrors.wespeaker = err?.message || "Speaker embedding failed.";
        }
      }
    }

    // Stage 3: Rampart PII 35-label BIO scan across all transcript turns
    if (state.stageStates.rampart === "ready" && mySeq === state.runSeq) {
      const myRampartDispose = clients.rampart.disposeSeq;
      state.activeStageId = "rampart";
      try {
        await runRampartOnRawTurns(mySeq, myRampartDispose);
        if (mySeq === state.runSeq && myRampartDispose === clients.rampart.disposeSeq) {
          recomputeTimelineAndPii({ preserveEditors: true });
        }
      } catch (err) {
        if (
          !isDisposedError(err) && mySeq === state.runSeq &&
          myRampartDispose === clients.rampart.disposeSeq
        ) {
          state.stageErrors.rampart = err?.message || "Rampart PII scan failed.";
        }
      }
    }

    finishActiveRun(mySeq);
  }

  async function runDiarizationCatchup() {
    if (
      state.busy ||
      state.packing ||
      state.readingSource ||
      state.stageStates.wespeaker !== "ready" ||
      !state.rawTurns.some((t) => !t.isManual && !t.embedding)
    ) {
      return;
    }
    const mySeq = ++state.runSeq;
    const myWeDispose = clients.wespeaker.disposeSeq;
    state.busy = true;
    state.activeStageId = "wespeaker";
    state.stageErrors.wespeaker = null;
    syncControls();
    try {
      await runWeSpeakerOnRawTurns(mySeq, myWeDispose);
      if (mySeq === state.runSeq && myWeDispose === clients.wespeaker.disposeSeq) {
        recomputeTimelineAndPii({ preserveEditors: true });
      }
    } catch (err) {
      if (
        !isDisposedError(err) && mySeq === state.runSeq &&
        myWeDispose === clients.wespeaker.disposeSeq
      ) {
        state.stageErrors.wespeaker = err?.message || "Speaker embedding failed.";
      }
    } finally {
      finishActiveRun(mySeq);
    }
  }

  async function rescanPiiOnly() {
    if (
      state.busy ||
      state.packing ||
      state.readingSource ||
      state.stageStates.rampart !== "ready" ||
      state.rawTurns.length === 0
    ) {
      return;
    }
    const mySeq = ++state.runSeq;
    const myRampartDispose = clients.rampart.disposeSeq;
    state.busy = true;
    state.activeStageId = "rampart";
    state.stageErrors.rampart = null;
    syncControls();
    try {
      await runRampartOnRawTurns(mySeq, myRampartDispose);
      if (mySeq !== state.runSeq || myRampartDispose !== clients.rampart.disposeSeq) return;
      recomputeTimelineAndPii({ preserveEditors: true });
    } catch (err) {
      if (
        !isDisposedError(err) && mySeq === state.runSeq &&
        myRampartDispose === clients.rampart.disposeSeq
      ) {
        state.stageErrors.rampart = err?.message || "Rampart PII scan failed.";
      }
    } finally {
      finishActiveRun(mySeq);
    }
  }

  function scheduleRescanPii() {
    if (state.rescanTimer) clearTimeout(state.rescanTimer);
    state.rescanTimer = setTimeout(() => {
      state.rescanTimer = null;
      void rescanPiiOnly();
    }, 450);
  }

  // ── 11. Model Loaders (group: false, Exact Shared Cache Tuples) ────────────

  const stageMounts = {
    moonshine: $("loader-moonshine"),
    wespeaker: $("loader-wespeaker"),
    rampart: $("loader-rampart"),
  };

  const stageControllers = {};

  function wireStageLoader({ id, model, client }) {
    const controller = createModelLoader({
      mount: stageMounts[id],
      group: false,
      model,
      load: async (onProgress) => {
        state.disposing[id] = false;
        state.stageErrors[id] = null;
        await client.load(onProgress);
        return client;
      },
      onReady: async () => {
        state.stageStates[id] = "ready";
        state.stageErrors[id] = null;
        state.disposing[id] = false;
        syncControls();
        if (!state.packing && !state.readingSource && state.pcm) {
          if (state.busy) {
            if (id === "wespeaker" && state.rawTurns.some((t) => !t.isManual && !t.embedding)) {
              state.pendingDiarCatchup = true;
            }
            return;
          }
          if (id === "moonshine" && state.rawTurns.length === 0) {
            await runFullPipeline();
          } else if (
            id === "wespeaker" && state.rawTurns.some((t) => !t.isManual && !t.embedding)
          ) {
            await runDiarizationCatchup();
          } else if (id === "rampart" && state.rawTurns.length > 0) {
            await rescanPiiOnly();
          }
        }
      },
      onError: (err) => {
        if (isDisposedError(err) || state.disposing[id]) return;
        state.stageErrors[id] = err?.message || "Load failed.";
        syncControls();
      },
      dispose: async () => {
        state.disposing[id] = true;
        if (state.activeStageId === id || id === "moonshine") {
          state.runSeq += 1;
          state.busy = false;
          state.activeStageId = null;
        }
        client.dispose(`${STAGE_BY_ID[id]?.shortLabel || id} released from memory`);
      },
      onDispose: () => {
        state.disposing[id] = false;
        state.stageStates[id] = "released";
        state.stageErrors[id] = null;
        state.timingsMs[id] = null;
        if (id === "moonshine") {
          state.rawTurns = [];
          state.timingsMs.wespeaker = null;
          state.timingsMs.rampart = null;
          recomputeTimelineAndPii();
        } else if (id === "wespeaker") {
          for (const t of state.rawTurns) t.embedding = null;
          recomputeTimelineAndPii();
        } else if (id === "rampart") {
          for (const t of state.rawTurns) {
            t.rawPiiTokens = null;
            t.piiSpans = [];
            t.piiNanCount = 0;
          }
          recomputeTimelineAndPii({ preserveEditors: true });
        }
        syncControls();
      },
    });

    const initialSnap = controller.getSnapshot?.();
    if (initialSnap?.state) {
      state.stageStates[id] = initialSnap.state;
    }
    controller.subscribe?.((snap) => {
      if (!snap?.state) return;
      state.stageStates[id] = snap.state;
      if (snap.isReady) {
        state.stageProgress[id] = 1;
      } else if (Number.isFinite(snap.progress?.ratio)) {
        state.stageProgress[id] = snap.progress.ratio;
      } else if (snap.state === "download-required" || snap.state === "released") {
        state.stageProgress[id] = 0;
      }
      if (snap.state === "released" || snap.state === "checking") {
        state.stageErrors[id] = null;
      }
      syncControls();
    });
    stageControllers[id] = controller;
    return controller;
  }

  wireStageLoader({
    id: "moonshine",
    client: clients.moonshine,
    model: {
      modelId: "onnx-community/moonshine-base-ONNX",
      runtime: "transformers.js",
      dtype: MOONSHINE_DTYPE,
      sizeMB: MOONSHINE_SIZE_MB,
      requiresWebGPU: false,
    },
  });

  wireStageLoader({
    id: "wespeaker",
    client: clients.wespeaker,
    model: {
      modelId: "onnx-community/wespeaker-voxceleb-resnet34-LM",
      runtime: "transformers.js",
      dtype: WESPEAKER_DTYPE,
      sizeMB: WESPEAKER_SIZE_MB,
      requiresWebGPU: false,
    },
  });

  wireStageLoader({
    id: "rampart",
    client: clients.rampart,
    model: {
      modelId: "nationaldesignstudio/rampart",
      runtime: "transformers.js",
      dtype: RAMPART_DTYPE,
      sizeMB: RAMPART_SIZE_MB,
      requiresWebGPU: false,
    },
  });

  async function triggerStageController(id) {
    const ctrl = stageControllers[id];
    if (ctrl?.triggerPrimaryAction) {
      if (ctrl.getSnapshot?.().state === "checking") {
        await new Promise((resolve) => {
          const timer = setTimeout(() => {
            unsub?.();
            resolve();
          }, 3000);
          const unsub = ctrl.subscribe?.((s) => {
            if (s.state !== "checking") {
              clearTimeout(timer);
              unsub?.();
              resolve();
            }
          });
        });
      }
      const snap = ctrl.getSnapshot?.();
      if (snap?.isReady || snap?.isUnsupported) return snap.state;
      if (snap?.actionKind) {
        await ctrl.triggerPrimaryAction();
        return ctrl.getSnapshot?.().state || "ready";
      }
    }
    return driveLoaderElement(stageMounts[id].querySelector(".model-loader") || stageMounts[id]);
  }

  async function startPack(stageIds) {
    if (state.packing || state.busy) return;
    state.packing = true;
    for (const id of stageIds) state.stageErrors[id] = null;
    syncControls();
    try {
      await Promise.allSettled(stageIds.map((id) => triggerStageController(id)));
    } finally {
      state.packing = false;
      syncControls();
    }
    if (state.stageStates.moonshine === "ready" && state.pcm) {
      await runFullPipeline();
    }
  }

  // ── 12. Snapshot, Exports & Event Wiring ───────────────────────────────────

  function buildExportSnapshot() {
    const speakers = state.speakers.map((s) => ({
      speakerKey: s.speakerKey,
      speakerLabel: s.speakerLabel,
      turnCount: s.turnCount,
      totalDurationSec: Number(s.totalDurationSec.toFixed(3)),
      sharePct: Number(s.sharePct.toFixed(2)),
    }));
    const turns = state.scrubbedTurns.map((t, idx) => ({
      turnIndex: idx + 1,
      startSec: Number((t.startSec || 0).toFixed(3)),
      endSec: Number((t.endSec || 0).toFixed(3)),
      speakerKey: t.speakerKey,
      speakerLabel: t.speakerLabel,
      text: t.text,
      redactedText: t.redactedText,
      piiCount: t.spans?.length || 0,
      piiSpans: (t.spans || []).map((s) => ({
        type: s.type,
        label: s.label,
        score: Number((s.score || 0).toFixed(4)),
        start: s.start,
        end: s.end,
      })),
    }));
    return {
      schemaVersion: 1,
      showcase: "meeting-scribe",
      title: state.clipTitle,
      exportedAt: new Date().toISOString(),
      durationSec: Number((state.durationSec || 0).toFixed(3)),
      diarizationThreshold: state.diarizationThreshold,
      piiThreshold: state.piiThreshold,
      redactionMode: state.redactionMode,
      piiTotalSpans: state.piiRisk?.totalSpans || 0,
      piiRiskLevel: state.piiRisk?.level || "Low",
      piiRegimes: state.piiRisk?.regimes || [],
      speakers,
      turns,
      similarityMatrix: state.similarityMatrix,
      timingsMs: { ...state.timingsMs },
      nanCount: state.piiNanCount,
      models: [
        { id: MOONSHINE_MODEL_ID, dtype: MOONSHINE_DTYPE, sizeMB: MOONSHINE_SIZE_MB },
        { id: WESPEAKER_MODEL_ID, dtype: WESPEAKER_DTYPE, sizeMB: WESPEAKER_SIZE_MB },
        { id: RAMPART_MODEL_ID, dtype: RAMPART_DTYPE, sizeMB: RAMPART_SIZE_MB },
      ],
    };
  }

  function triggerDownload(filename, content, mime) {
    for (const old of state.pendingDownloadUrls) {
      try {
        URL.revokeObjectURL(old);
      } catch { /* ignore */ }
    }
    state.pendingDownloadUrls.clear();
    const blob = new Blob([content], { type: mime });
    const url = URL.createObjectURL(blob);
    state.pendingDownloadUrls.add(url);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.append(a);
    a.click();
    a.remove();
    exportStatus.textContent = `Downloaded ${filename} (${blob.size.toLocaleString()} bytes).`;
    exportStatus.classList.remove("err");
    exportStatus.classList.add("ok");
  }

  loadFullPackBtn.addEventListener("click", () => void startPack(FULL_STUDIO_PACK_IDS));
  loadTranscribePackBtn.addEventListener("click", () => void startPack(TRANSCRIBE_PACK_IDS));
  runPipelineBtn.addEventListener("click", () => {
    if (state.stageStates.moonshine === "ready") {
      void runFullPipeline();
      return;
    }
    void startPack(FULL_STUDIO_PACK_IDS);
  });

  audioFileInput.addEventListener("change", () => {
    const file = audioFileInput.files?.[0];
    audioFileInput.value = "";
    if (file) void ingestUploadedFile(file);
  });

  // Drag-and-drop audio on workspaceFrame
  workspaceFrame.addEventListener("dragover", (e) => {
    e.preventDefault();
    workspaceFrame.setAttribute("data-drop-hover", "true");
  });
  workspaceFrame.addEventListener("dragleave", (e) => {
    if (!e.relatedTarget || !workspaceFrame.contains(e.relatedTarget)) {
      workspaceFrame.removeAttribute("data-drop-hover");
    }
  });
  workspaceFrame.addEventListener("drop", (e) => {
    e.preventDefault();
    workspaceFrame.removeAttribute("data-drop-hover");
    const file = e.dataTransfer?.files?.[0];
    if (file) void ingestUploadedFile(file);
  });

  // Microphone recording
  micBtn.addEventListener("click", async () => {
    if (micRecorder.recording || micRecorder.micPending) {
      await micRecorder.stop();
      micBtn.classList.remove("is-recording");
      micBtn.setAttribute("aria-pressed", "false");
      micBtn.textContent = "Record Meeting";
      syncControls();
      return;
    }
    state.sourceError = null;
    try {
      micBtn.setAttribute("aria-pressed", "true");
      micBtn.textContent = "Stop Recording (0.0 s)";
      const started = await micRecorder.start({
        onTick: (sec) => {
          micBtn.textContent = `Stop Recording (${sec.toFixed(1)} s)`;
        },
        onFinish: async (blob) => {
          micBtn.classList.remove("is-recording");
          micBtn.setAttribute("aria-pressed", "false");
          micBtn.textContent = "Record Meeting";
          if (!blob) {
            syncControls();
            return;
          }
          const seq = ++state.sourceSeq;
          state.readingSource = true;
          state.sourceError = null;
          syncControls();
          let decodedOk = false;
          try {
            const buf = await blob.arrayBuffer();
            const decoded = await decodeAnyAudioTo16k(buf);
            if (seq !== state.sourceSeq) return;
            applyLoadedAudio({
              pcm: decoded.pcm,
              title: "Microphone Recording",
              attribution: `Local microphone capture · ${
                decoded.durationSec.toFixed(1)
              } s @ 16 kHz mono · zero bytes uploaded.`,
              presetId: null,
            });
            decodedOk = true;
          } catch (err) {
            if (seq === state.sourceSeq) {
              state.sourceError = `Recording decode failed: ${err?.message ?? err}`;
            }
          } finally {
            if (seq === state.sourceSeq) {
              state.readingSource = false;
            }
            syncControls();
          }
          if (
            decodedOk &&
            seq === state.sourceSeq &&
            state.stageStates.moonshine === "ready" &&
            !state.packing
          ) {
            await runFullPipeline();
          }
        },
        onError: (err) => {
          micBtn.classList.remove("is-recording");
          micBtn.setAttribute("aria-pressed", "false");
          micBtn.textContent = "Record Meeting";
          state.sourceError = `Microphone error: ${err?.message ?? err}`;
          syncControls();
        },
      });
      if (started) {
        micBtn.classList.add("is-recording");
      } else {
        micBtn.setAttribute("aria-pressed", "false");
        micBtn.textContent = "Record Meeting";
      }
      syncControls();
    } catch (err) {
      micBtn.classList.remove("is-recording");
      micBtn.setAttribute("aria-pressed", "false");
      micBtn.textContent = "Record Meeting";
      state.sourceError = `Microphone unavailable: ${err?.message ?? err}`;
      syncControls();
    }
  });

  // Timeline scrub pointer + keyboard
  function pointerSecFromEvent(e) {
    const rect = timelineCanvas.getBoundingClientRect();
    const geom = computeTimelineGeometry(rect.width, rect.height);
    return projectXToTime(e.clientX - rect.left, geom, state.durationSec || 1);
  }

  timelineCanvas.addEventListener("pointerdown", (e) => {
    if (!state.durationSec) return;
    state.isScrubbing = true;
    timelineCanvas.setPointerCapture?.(e.pointerId);
    seekTo(pointerSecFromEvent(e));
  });
  timelineCanvas.addEventListener("pointermove", (e) => {
    if (!state.durationSec) return;
    const sec = pointerSecFromEvent(e);
    state.hoverSec = sec;
    if (state.isScrubbing) seekTo(sec);
    else renderTimelineCanvas();
  });
  timelineCanvas.addEventListener("pointerup", () => {
    state.isScrubbing = false;
  });
  timelineCanvas.addEventListener("pointercancel", () => {
    state.isScrubbing = false;
    state.hoverSec = null;
    renderTimelineCanvas();
  });
  timelineCanvas.addEventListener("pointerleave", () => {
    state.isScrubbing = false;
    state.hoverSec = null;
    renderTimelineCanvas();
  });
  timelineCanvas.addEventListener("keydown", (e) => {
    if (!state.durationSec) return;
    if (e.key === "ArrowLeft") {
      e.preventDefault();
      seekTo(state.playheadSec - 0.5);
    } else if (e.key === "ArrowRight") {
      e.preventDefault();
      seekTo(state.playheadSec + 0.5);
    } else if (e.key === " ") {
      e.preventDefault();
      if (audioPlayer.paused) audioPlayer.play().catch(() => {});
      else audioPlayer.pause();
    }
  });

  audioPlayer.addEventListener("timeupdate", () => {
    state.playheadSec = audioPlayer.currentTime || 0;
    const hit = state.scrubbedTurns.findIndex(
      (t) => state.playheadSec >= t.startSec && state.playheadSec <= t.endSec,
    );
    if (hit >= 0 && hit !== state.activeTurnIndex) {
      state.activeTurnIndex = hit;
      for (const card of turnListEl.querySelectorAll(".turn-card")) {
        card.classList.toggle("is-active", Number(card.dataset.turnIndex) === hit);
      }
    }
    renderTimelineCanvas();
  });
  audioPlayer.addEventListener("play", () => {
    playPauseBtn.textContent = "Pause";
  });
  audioPlayer.addEventListener("pause", () => {
    playPauseBtn.textContent = "Play";
  });

  playPauseBtn.addEventListener("click", () => {
    if (audioPlayer.paused) audioPlayer.play().catch(() => {});
    else audioPlayer.pause();
  });
  prevTurnBtn.addEventListener("click", () => {
    if (!state.scrubbedTurns.length) return;
    const nextIdx = Math.max(0, state.activeTurnIndex - 1);
    seekTo(state.scrubbedTurns[nextIdx].startSec, { play: true, turnIndex: nextIdx });
  });
  nextTurnBtn.addEventListener("click", () => {
    if (!state.scrubbedTurns.length) return;
    const nextIdx = Math.min(state.scrubbedTurns.length - 1, state.activeTurnIndex + 1);
    seekTo(state.scrubbedTurns[nextIdx].startSec, { play: true, turnIndex: nextIdx });
  });

  diarThreshSlider.addEventListener("input", () => {
    state.diarizationThreshold = Number(diarThreshSlider.value);
    diarThreshVal.textContent = state.diarizationThreshold.toFixed(2);
    recomputeTimelineAndPii();
  });

  piiThreshSlider.addEventListener("input", () => {
    state.piiThreshold = Number(piiThreshSlider.value);
    piiThreshVal.textContent = state.piiThreshold.toFixed(2);
    recomputeTimelineAndPii();
  });

  for (const modeBtn of modeGroup.querySelectorAll("button")) {
    modeBtn.addEventListener("click", () => {
      if (!isIdle()) return;
      state.redactionMode = modeBtn.dataset.mode || "tag";
      recomputeTimelineAndPii({ preserveEditors: true });
    });
  }

  addSamplePiiBtn.addEventListener("click", () => {
    if (!isIdle() || state.stageStates.rampart !== "ready") return;
    const nextIdx = state.rawTurns.length;
    state.rawTurns.push({
      turnIndex: nextIdx,
      startSec: state.durationSec,
      endSec: state.durationSec,
      durationSec: 0,
      startSample: 0,
      endSample: 0,
      text: SAMPLE_PII_TURN_TEXT,
      embedding: null,
      rawPiiTokens: null,
      piiSpans: [],
      piiNanCount: 0,
      isManual: true,
    });
    void rescanPiiOnly();
  });

  rescanPiiBtn.addEventListener("click", () => void rescanPiiOnly());

  exportMdBtn.addEventListener("click", () => {
    if (!isIdle() || !state.scrubbedTurns.length) return;
    const snap = buildExportSnapshot();
    const base = sanitizeFileToken(state.clipTitle);
    triggerDownload(
      `${base}-minutes.md`,
      formatMeetingMarkdown(snap, { redacted: state.redactionMode !== "original" }),
      "text/markdown;charset=utf-8",
    );
  });
  exportSrtBtn.addEventListener("click", () => {
    if (!isIdle() || !state.scrubbedTurns.length) return;
    const base = sanitizeFileToken(state.clipTitle);
    triggerDownload(
      `${base}-subtitles.srt`,
      formatMeetingSrt(state.scrubbedTurns, { redacted: state.redactionMode !== "original" }),
      "application/x-subrip;charset=utf-8",
    );
  });
  exportVttBtn.addEventListener("click", () => {
    if (!isIdle() || !state.scrubbedTurns.length) return;
    const base = sanitizeFileToken(state.clipTitle);
    triggerDownload(
      `${base}-subtitles.vtt`,
      formatMeetingVtt(state.scrubbedTurns, { redacted: state.redactionMode !== "original" }),
      "text/vtt;charset=utf-8",
    );
  });
  exportJsonBtn.addEventListener("click", () => {
    if (!isIdle() || !state.scrubbedTurns.length) return;
    const snap = buildExportSnapshot();
    const base = sanitizeFileToken(state.clipTitle);
    triggerDownload(
      `${base}-report.json`,
      formatMeetingJson(snap),
      "application/json;charset=utf-8",
    );
  });

  // WebMCP registration + clean teardown
  const webMcpHandle = registerScribeWebMcpTools({
    getSnapshot: () => buildExportSnapshot(),
    setRedactionMode: (mode) => {
      if (!isIdle()) return { busy: true };
      if (!REDACTION_MODES.some((m) => m.id === mode)) {
        return { ok: false, error: "Invalid redaction mode." };
      }
      state.redactionMode = mode;
      recomputeTimelineAndPii();
      return { ok: true, mode };
    },
    renameSpeaker: (speakerKey, name) => {
      if (!isIdle()) return { busy: true };
      state.speakerNames[String(speakerKey || "")] = String(name || "").slice(0, 36);
      recomputeTimelineAndPii();
      return { ok: true, speakerKey, name: state.speakerNames[speakerKey] };
    },
  });

  const darkMq = globalThis.matchMedia?.("(prefers-color-scheme: dark)");
  const onThemeChange = () => {
    renderTimelineCanvas();
    renderSimilarityMatrixCanvas();
  };
  darkMq?.addEventListener?.("change", onThemeChange);
  const onResize = () => {
    renderTimelineCanvas();
    renderSimilarityMatrixCanvas();
  };
  globalThis.addEventListener?.("resize", onResize);

  function teardown() {
    if (state.rescanTimer) clearTimeout(state.rescanTimer);
    micRecorder.abort();
    clearAudioUrl();
    for (const url of state.pendingDownloadUrls) {
      try {
        URL.revokeObjectURL(url);
      } catch { /* ignore */ }
    }
    state.pendingDownloadUrls.clear();
    webMcpHandle.cleanup();
    darkMq?.removeEventListener?.("change", onThemeChange);
    globalThis.removeEventListener?.("resize", onResize);
  }
  globalThis.addEventListener?.("pagehide", teardown);

  renderPresets();
  void selectPreset(MEETING_PRESETS[0].id);

  return {
    state,
    clients,
    teardown,
    runFullPipeline,
  };
}
