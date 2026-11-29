// Stem Deck Studio Controller (/showcases/stem-deck/, standalone PWA: stems.webai.show)
// Chains 2 audited WebAssembly audio workers strictly off the main thread:
//   Stage 1 · Demucs v4 (htdemucs) 4-Stem Splitter: ../../models/music-source-separation/worker.js
//   Stage 2 · Spotify Basic Pitch Audio-to-MIDI:    ../../models/basic-pitch-transcription/worker.js
//
// Zero DOM access at module top level so Node unit tests can import WORKER_URLS, StageWorkerClient,
// isDisposedError, createMicGuard, clearInputError, computeDeckGeometry, computePianoRollGeometry,
// and registerStemDeckWebMcpTools cleanly.

import {
  applyPresetToMixer,
  BASIC_PITCH_DTYPE,
  BASIC_PITCH_MODEL_ID,
  BASIC_PITCH_RUNTIME,
  BASIC_PITCH_SIZE_MB,
  CC_BY_SONG,
  clampNumber,
  computeEffectiveStemGain,
  computeStemAnalytics,
  computeWaveformEnvelope,
  createDefaultMixerState,
  DECK_SAMPLES,
  DEMUCS_DTYPE,
  DEMUCS_MODEL_ID,
  DEMUCS_RUNTIME,
  DEMUCS_SEG,
  DEMUCS_SIZE_MB,
  DEMUCS_SR,
  encodeSmfType0Midi,
  encodeWav16BitStereo,
  estimateKey,
  estimateTempo,
  formatNotesCsv,
  formatStemDeckJson,
  formatTimeSec,
  gainToDbText,
  MAX_UPLOAD_BYTES,
  MAX_WINDOW_SEC,
  MIXER_PRESETS,
  panToAriaText,
  peakNormalizeMono,
  pickMidiNotes,
  quantizeNotes,
  renderMixedStereo,
  resampleStereoToMono22k,
  STEM_META,
  STEM_NAMES,
  synthesizeGrooveMultitrack,
  TOTAL_PACK_SIZE_MB,
} from "./deck-core.mjs";

export const WORKER_URLS = Object.freeze({
  stage1: new URL("../../models/music-source-separation/worker.js", import.meta.url),
  stage2: new URL("../../models/basic-pitch-transcription/worker.js", import.meta.url),
});

function makeDisposedError(message) {
  const err = new Error(message || "Model released from memory");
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

export function clearInputError(state) {
  if (!state || typeof state !== "object") return state;
  state.hasInputError = false;
  state.inputErrorMsg = null;
  state.readingFile = false;
  return state;
}

// ── Lifecycle-Safe FIFO Stage Worker Client ──────────────────────────────────

export class StageWorkerClient {
  constructor({
    label,
    workerUrl,
    workerFactory = null,
    resultTypes = ["result"],
    supportsDispose = false,
  }) {
    this.label = label;
    this.workerUrl = workerUrl;
    this._workerFactory = workerFactory;
    this._resultTypes = new Set(resultTypes);
    this._supportsDispose = Boolean(supportsDispose);

    this.worker = null;
    this.ready = false;
    this.readyInfo = null;
    this.disposeSeq = 0;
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
      ? this._workerFactory(this.workerUrl)
      : new Worker(this.workerUrl, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      this.disposeSeq += 1;
      this._teardown(worker, err, { sendDispose: false });
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data, worker);
    });
    worker.addEventListener("error", (e) => {
      e?.preventDefault?.();
      onFatal(new Error(e?.message || `${this.label} worker crashed or failed to start`));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error(`${this.label} worker sent an unreadable message`));
    });

    this.worker = worker;
    return worker;
  }

  _teardown(worker, err, { sendDispose = false } = {}) {
    if (this.worker === worker) this.worker = null;
    this.ready = false;
    this.readyInfo = null;
    this._loading = false;
    if (worker) {
      if (sendDispose && this._supportsDispose) {
        try {
          worker.postMessage({ type: "dispose" });
        } catch {
          // Worker already closing.
        }
      }
      try {
        worker.terminate();
      } catch {
        // Worker already terminated.
      }
    }
    this._rejectAll(err);
  }

  _rejectAll(err) {
    this._inFlight = null;
    const waiters = this._loadWaiters;
    this._loadWaiters = [];
    for (const w of waiters) w.reject(err);
    const pending = [...this._pending.values()];
    this._pending.clear();
    for (const p of pending) p.reject(err);
    const queued = this._queue;
    this._queue = [];
    for (const q of queued) q.reject(err);
  }

  _pumpQueue() {
    while (this._inFlight == null && this._queue.length > 0) {
      const job = this._queue.shift();
      if (!this.worker || !this.ready || job.worker !== this.worker) {
        job.reject(makeDisposedError(`${this.label} was released before job started`));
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
        return;
      } catch (err) {
        this._pending.delete(job.id);
        if (this._inFlight === job.id) this._inFlight = null;
        job.reject(err instanceof Error ? err : new Error(String(err)));
      }
    }
  }

  _onMessage(msg, worker) {
    if (!msg || typeof msg !== "object" || this.worker !== worker) return;
    if (msg.type === "progress") {
      if (this._loading) this.onProgress?.(msg.p);
      return;
    }
    if (msg.type === "ready") {
      this.ready = true;
      this._loading = false;
      this.readyInfo = { ...msg, device: msg.device || "wasm" };
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      for (const w of waiters) w.resolve(this.readyInfo);
      this._pumpQueue();
      return;
    }
    if (this._resultTypes.has(msg.type)) {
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
      const err = new Error(msg.message || `${this.label} worker error`);
      if (msg.id != null && this._pending.has(msg.id)) {
        const job = this._pending.get(msg.id);
        this._pending.delete(msg.id);
        if (this._inFlight === msg.id) this._inFlight = null;
        job.reject(err);
        this._pumpQueue();
      } else {
        this._loading = false;
        const waiters = this._loadWaiters;
        this._loadWaiters = [];
        for (const w of waiters) w.reject(err);
      }
    }
  }

  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) return Promise.resolve(this.readyInfo);
    const worker = this._ensureWorker();
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (!this._loading) {
        this._loading = true;
        try {
          worker.postMessage({ type: "load" });
        } catch (err) {
          this._loading = false;
          this._rejectAll(err instanceof Error ? err : new Error(String(err)));
        }
      }
    });
  }

  request(type, data = {}, transfer = []) {
    if (!this.worker || !this.ready) {
      return Promise.reject(makeDisposedError(`${this.label} is not ready`));
    }
    const id = ++this._id;
    const worker = this.worker;
    return new Promise((resolve, reject) => {
      this._queue.push({ id, worker, payload: { ...data, type, id }, transfer, resolve, reject });
      this._pumpQueue();
    });
  }

  dispose(reason = "Released from memory") {
    this.disposeSeq += 1;
    const worker = this.worker;
    this._teardown(worker, makeDisposedError(reason), { sendDispose: true });
    return true;
  }
}

// ── Race-Free Live Microphone Guard ──────────────────────────────────────────

function stopMediaStreamTracks(stream) {
  if (!stream || typeof stream.getTracks !== "function") return;
  for (const track of stream.getTracks()) {
    try {
      track.stop?.();
    } catch {
      // Ignore already-stopped tracks.
    }
  }
}

export function createMicGuard({
  getUserMedia = null,
  MediaRecorderCtor = null,
  maxDurationSec = 8,
} = {}) {
  const resolveGUM = getUserMedia ||
    ((constraints) => {
      if (typeof navigator === "undefined" || !navigator.mediaDevices?.getUserMedia) {
        return Promise.reject(
          new Error("Live microphone capture requires a browser context with getUserMedia."),
        );
      }
      return navigator.mediaDevices.getUserMedia(constraints);
    });
  const RecorderCtor = MediaRecorderCtor ??
    (typeof MediaRecorder !== "undefined" ? MediaRecorder : null);

  let startGen = 0;
  let starting = false;
  let recording = false;
  let unloaded = false;
  let stream = null;
  let recorder = null;
  let autoStopTimer = null;

  const clearAutoStop = () => {
    if (autoStopTimer) {
      clearTimeout(autoStopTimer);
      autoStopTimer = null;
    }
  };

  return {
    get recording() {
      return recording;
    },
    get starting() {
      return starting;
    },
    get active() {
      return recording || starting;
    },
    isSupported() {
      const hasGum = Boolean(
        getUserMedia ||
          (typeof navigator !== "undefined" && navigator.mediaDevices?.getUserMedia),
      );
      return hasGum && typeof RecorderCtor === "function";
    },
    async start({ onComplete, onStateChange } = {}) {
      if (starting || recording || unloaded) {
        return { started: false, aborted: false };
      }
      if (typeof RecorderCtor !== "function") {
        throw new Error("Live microphone capture is unavailable in this browser.");
      }

      const gen = ++startGen;
      starting = true;
      onStateChange?.();

      let capturedStream = null;
      try {
        capturedStream = await resolveGUM({ audio: true });
        if (gen !== startGen || unloaded) {
          stopMediaStreamTracks(capturedStream);
          starting = false;
          onStateChange?.();
          return { started: false, aborted: true };
        }

        const localChunks = [];
        const rec = new RecorderCtor(capturedStream);
        rec.addEventListener("dataavailable", (e) => {
          if (gen !== startGen || unloaded) return;
          if (e?.data && e.data.size > 0) localChunks.push(e.data);
        });
        rec.addEventListener("stop", () => {
          clearAutoStop();
          const current = gen === startGen && !unloaded;
          if (recorder === rec) recorder = null;
          if (stream === capturedStream) stream = null;
          stopMediaStreamTracks(capturedStream);
          if (current) {
            recording = false;
            starting = false;
            onStateChange?.();
            const blob = new Blob(localChunks, { type: rec.mimeType || "audio/webm" });
            void onComplete?.(blob, gen);
          }
        });

        stream = capturedStream;
        recorder = rec;
        rec.start();
        starting = false;
        recording = true;
        autoStopTimer = setTimeout(() => {
          if (recording && recorder === rec) {
            try {
              rec.stop();
            } catch {
              // Ignore timer stop errors.
            }
          }
        }, maxDurationSec * 1000);
        onStateChange?.();
        return { started: true, aborted: false, gen };
      } catch (err) {
        clearAutoStop();
        stopMediaStreamTracks(capturedStream);
        if (stream === capturedStream) stream = null;
        recorder = null;
        starting = false;
        recording = false;
        onStateChange?.();
        throw err;
      }
    },
    stop() {
      if (starting && !recording) {
        this.abort();
        return;
      }
      if (!recording || !recorder) return;
      try {
        recorder.stop();
      } catch {
        this.abort();
      }
    },
    abort({ unloaded: isUnload = false } = {}) {
      startGen += 1;
      if (isUnload) unloaded = true;
      clearAutoStop();
      const rec = recorder;
      const st = stream;
      recorder = null;
      stream = null;
      starting = false;
      recording = false;
      if (rec) {
        try {
          rec.stop();
        } catch {
          // Ignore recorder stop errors during abort.
        }
      }
      stopMediaStreamTracks(st);
    },
  };
}

// ── Canvas Geometry Helpers ──────────────────────────────────────────────────

export function computeDeckGeometry(cssWidth = 680, cssHeight = 320) {
  const w = Math.max(280, Number(cssWidth) || 680);
  const h = Math.max(260, Number(cssHeight) || 320);
  const compact = w < 520;
  const padL = compact ? 8 : 10;
  const padR = compact ? 8 : 10;
  const gutterW = compact ? 58 : 74;
  const plotX = padL + gutterW;
  const plotW = Math.max(120, w - plotX - padR);
  const rulerY = 4;
  const rulerH = 22;
  const lanesTop = rulerY + rulerH + 6;
  const laneGap = 6;
  const availH = Math.max(180, h - lanesTop - 8 - laneGap * 3);
  const laneH = Math.floor(availH / 4);
  const lanes = STEM_NAMES.map((name, idx) => ({
    name,
    y: lanesTop + idx * (laneH + laneGap),
    h: laneH,
  }));
  return { cssW: w, cssH: h, compact, padL, padR, gutterW, plotX, plotW, rulerY, rulerH, lanes };
}

export function computePianoRollGeometry(cssWidth = 640, cssHeight = 220) {
  const w = Math.max(280, Number(cssWidth) || 640);
  const h = Math.max(160, Number(cssHeight) || 220);
  const compact = w < 480;
  const gutterW = compact ? 36 : 44;
  const padR = 8;
  const padT = 8;
  const padB = 22;
  const plotX = gutterW;
  const plotW = Math.max(120, w - plotX - padR);
  const plotY = padT;
  const plotH = Math.max(96, h - padT - padB);
  return { cssW: w, cssH: h, compact, gutterW, plotX, plotW, plotY, plotH };
}

// ── WebMCP Progressive Registration (2-Arg registerTool + AbortController) ───

export function registerStemDeckWebMcpTools(
  api,
  { doc = globalThis.document, nav = globalThis.navigator, controller = null } = {},
) {
  const mc = doc?.modelContext || nav?.modelContext;
  if (!mc || typeof mc.registerTool !== "function") {
    return { registered: [], cleanup: () => {} };
  }
  const ac = controller || new AbortController();
  const signal = ac.signal;
  const toolDefs = [
    {
      name: "stem_deck_get_snapshot",
      description:
        "Return current Stem Deck source metadata, 4-stem separation RMS/reconstruction metrics, mixer gains/mutes/solos, and extracted MIDI note summary.",
      inputSchema: { type: "object", properties: {} },
      annotations: { readOnlyHint: true },
      execute: async () => api.getSnapshot(),
    },
    {
      name: "stem_deck_apply_preset",
      description:
        "Apply a 1-click console preset to the 4-stem mixer (full, karaoke, acapella, drum-bass, instrumental).",
      inputSchema: {
        type: "object",
        properties: {
          presetId: {
            type: "string",
            enum: ["full", "karaoke", "acapella", "drum-bass", "instrumental"],
          },
        },
        required: ["presetId"],
      },
      execute: async ({ presetId } = {}) => api.applyPreset(presetId),
    },
    {
      name: "stem_deck_set_stem_channel",
      description:
        "Update a single separated stem channel (drums, bass, other, vocals) gain (0..1.5), pan (-1..1), mute, or solo state.",
      inputSchema: {
        type: "object",
        properties: {
          stem: { type: "string", enum: ["drums", "bass", "other", "vocals"] },
          gain: { type: "number" },
          pan: { type: "number" },
          mute: { type: "boolean" },
          solo: { type: "boolean" },
        },
        required: ["stem"],
      },
      execute: async (args = {}) => api.setStemChannel(args),
    },
    {
      name: "stem_deck_transcribe_stem",
      description:
        "Run Stage 2 Spotify Basic Pitch polyphonic MIDI transcription on one separated stem (vocals, other, bass, drums) or the mix.",
      inputSchema: {
        type: "object",
        properties: {
          stem: { type: "string", enum: ["vocals", "other", "bass", "drums", "mix"] },
        },
      },
      execute: async ({ stem } = {}) => api.transcribeStem(stem || "vocals"),
    },
    {
      name: "stem_deck_export",
      description:
        "Build a local export from Stem Deck: OWASP-safe MIDI note CSV (.csv) or telemetry JSON (.json).",
      inputSchema: {
        type: "object",
        properties: {
          kind: { type: "string", enum: ["csv", "json"] },
        },
        required: ["kind"],
      },
      annotations: { readOnlyHint: true },
      execute: async ({ kind } = {}) => api.buildExport(kind),
    },
  ];

  const registered = [];
  for (const def of toolDefs) {
    try {
      mc.registerTool(def, { signal });
      registered.push(def.name);
    } catch {
      // Progressive enhancement: ignore unsupported signature or duplicate name.
    }
  }

  let cleaned = false;
  const cleanup = () => {
    if (cleaned) return;
    cleaned = true;
    try {
      if (!ac.signal.aborted) ac.abort();
    } catch {
      // Ignore abort errors.
    }
    if (typeof mc.unregisterTool === "function") {
      for (const name of registered) {
        try {
          mc.unregisterTool(name);
        } catch {
          // Ignore unregister errors.
        }
      }
    }
  };
  signal.addEventListener("abort", cleanup, { once: true });
  return { registered, controller: ac, cleanup };
}

// ── DOM & Design Token Helpers ───────────────────────────────────────────────

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === undefined || v === null || v === false) continue;
    if (k === "class") node.className = String(v);
    else if (k === "textContent") node.textContent = String(v);
    else if (k === "hidden") node.hidden = Boolean(v);
    else if (k === "disabled") node.disabled = Boolean(v);
    else if (k.startsWith("data-")) node.setAttribute(k, String(v));
    else node.setAttribute(k, v === true ? "" : String(v));
  }
  for (const child of children) {
    if (child === undefined || child === null || child === false) continue;
    node.append(typeof child === "string" ? document.createTextNode(child) : child);
  }
  return node;
}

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
    accentInk: get("--accent-ink", "rgb(255 255 255)"),
    good: get("--good", "rgb(21 108 50)"),
    warn: get("--warn", "rgb(138 90 0)"),
    bad: get("--bad", "rgb(180 35 24)"),
    fontMono: get("--font-mono", "ui-monospace, monospace"),
  };
}

// ── Main Studio Initializer ──────────────────────────────────────────────────

export function initStemDeck({ createModelLoader, createModelPack, initStudioBar }) {
  initStudioBar?.({ active: "showcases" });

  const $ = (id) => document.getElementById(id);
  const sampleRow = $("sampleRow");
  const micBtn = $("micBtn");
  const audioFileInput = $("audioFileInput");
  const songOffsetWrap = $("songOffsetWrap");
  const songOffsetRange = $("songOffsetRange");
  const songOffsetPill = $("songOffsetPill");
  const extractWindowBtn = $("extractWindowBtn");

  const statusEl = $("deckStatus");
  const sourceMetaPill = $("sourceMetaPill");
  const batchProgress = $("batchProgress");

  const diagSourceEl = $("diagSource");
  const diagReconEl = $("diagRecon");
  const diagVocalsEl = $("diagVocals");
  const diagMidiEl = $("diagMidi");
  const diagTimingEl = $("diagTiming");

  const workspaceFrame = $("workspaceFrame");
  const deckCanvas = $("deckCanvas");
  const playheadPill = $("playheadPill");
  const loopPill = $("loopPill");
  const playDeckBtn = $("playDeckBtn");
  const stopDeckBtn = $("stopDeckBtn");
  const loopAbToggle = $("loopAbToggle");
  const clearLoopBtn = $("clearLoopBtn");
  const rateGroup = $("rateGroup");
  const presetGroup = $("presetGroup");

  const eqLowRange = $("eqLowRange");
  const eqMidRange = $("eqMidRange");
  const eqHighRange = $("eqHighRange");
  const masterGainRange = $("masterGainRange");
  const eqLowOut = $("eqLowOut");
  const eqMidOut = $("eqMidOut");
  const eqHighOut = $("eqHighOut");
  const masterGainOut = $("masterGainOut");
  const bounceMixBtn = $("bounceMixBtn");
  const bouncePreviewPlayer = $("mixPreviewPlayer");

  const channelsGrid = $("channelsGrid");
  const separateBtn = $("separateBtn");

  const midiStemSelect = $("midiStemSelect");
  const transcribeBtn = $("transcribeBtn");
  const auditionMidiBtn = $("auditionMidiBtn");
  const noteThreshRange = $("noteThreshRange");
  const onsetThreshRange = $("onsetThreshRange");
  const quantizeSelect = $("quantizeSelect");
  const noteThreshOut = $("noteThreshOut");
  const onsetThreshOut = $("onsetThreshOut");
  const pianoRollCanvas = $("pianoRollCanvas");
  const midiKeyPill = $("midiKeyPill");
  const midiTempoPill = $("midiTempoPill");
  const midiCountPill = $("midiCountPill");
  const noteTableBody = $("noteTableBody");

  const dlMidBtn = $("dlMidBtn");
  const dlCsvBtn = $("dlCsvBtn");
  const dlJsonBtn = $("dlJsonBtn");
  const copyCsvBtn = $("copyCsvBtn");

  const STAGE_LABELS = {
    stage1: "Stage 1 (Demucs v4)",
    stage2: "Stage 2 (Basic Pitch)",
  };

  let s1ReleasedAt = -Infinity;
  let s2ReleasedAt = -Infinity;

  const state = {
    sampleId: DECK_SAMPLES[0].id,
    sourceTitle: DECK_SAMPLES[0].label,
    isSongSource: true,
    songOffsetSec: CC_BY_SONG.chorusOffsetSec,
    durationSec: MAX_WINDOW_SEC,
    mixCh0: new Float32Array(0),
    mixCh1: new Float32Array(0),
    mixLen: 0,
    stems: null, // [{ name, l, r }]
    envelopes: { mix: null, drums: null, bass: null, other: null, vocals: null },
    analytics: null,
    mixer: createDefaultMixerState(),
    activePresetId: "full",
    loopEnabled: false,
    loopStartSec: 0,
    loopEndSec: MAX_WINDOW_SEC,
    playheadSec: 0,
    playing: false,
    playingSynth: false,
    // Stage 2 Basic Pitch state
    midiTargetStem: "vocals",
    midiRoll: null,
    noteThresh: 0.24,
    onsetThresh: 0.36,
    quantizeGrid: "off",
    midiNotesRaw: [],
    midiNotes: [],
    keyEstimate: { label: "–", score: 0 },
    tempoEstimate: { bpm: 116, confidence: "low" },
    // Lifecycle & concurrency
    ready: { stage1: false, stage2: false },
    stageSnap: { stage1: null, stage2: null },
    stageInfo: { stage1: null, stage2: null },
    busy: { separate: false, transcribe: false, decode: false },
    packing: false,
    readingFile: false,
    hasInputError: false,
    inputErrorMsg: null,
    runSeq: 0,
    sourceVersion: 0,
    uploadSeq: 0,
    autoRunTimer: null,
    pageUnloading: false,
    timings: { stage1Ms: null, stage2Ms: null },
  };

  const clients = {
    stage1: new StageWorkerClient({
      label: "Stage 1 · Demucs v4",
      workerUrl: WORKER_URLS.stage1,
      resultTypes: ["result"],
      supportsDispose: true,
    }),
    stage2: new StageWorkerClient({
      label: "Stage 2 · Basic Pitch",
      workerUrl: WORKER_URLS.stage2,
      resultTypes: ["roll"],
      supportsDispose: false,
    }),
  };

  const loaders = {};
  let packBar = null;
  const micGuard = createMicGuard({ maxDurationSec: 8 });
  const pendingBlobUrls = new Set();
  let bouncePreviewUrl = null;
  let cachedSongBuffer = null;

  // Web Audio live console graph
  let audioCtx = null;
  let activePlayNodes = null;
  let playRaf = null;
  let synthNodes = [];
  let synthStopTimer = null;

  function getAudioContext() {
    if (!audioCtx) {
      const AC = globalThis.AudioContext || globalThis.webkitAudioContext;
      audioCtx = new AC({ sampleRate: DEMUCS_SR });
    }
    return audioCtx;
  }

  function revokeUrl(url) {
    if (!url) return;
    try {
      URL.revokeObjectURL(url);
    } catch {
      // Ignore revoke errors.
    }
    pendingBlobUrls.delete(url);
  }

  function triggerBlobDownload(filename, data, mime) {
    const blob = data instanceof Blob ? data : new Blob([data], { type: mime });
    const url = URL.createObjectURL(blob);
    pendingBlobUrls.add(url);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => revokeUrl(url), 4000);
  }

  function setStatus(message, tone = "") {
    statusEl.textContent = message;
    statusEl.classList.remove("ok", "err");
    if (tone === "ok") statusEl.classList.add("ok");
    if (tone === "err") statusEl.classList.add("err");
  }

  function setBatchProgress(value, max = 100) {
    if (!max || value <= 0) {
      batchProgress.hidden = true;
      batchProgress.value = 0;
    } else {
      batchProgress.hidden = false;
      batchProgress.max = max;
      batchProgress.value = Math.min(max, value);
    }
  }

  function anyBusy() {
    return Boolean(
      state.busy.separate || state.busy.transcribe || state.busy.decode || state.readingFile,
    );
  }

  // ── Live Web Audio 4-Stem Console ──────────────────────────────────────────

  function stopSynthAudition() {
    if (synthStopTimer) {
      clearTimeout(synthStopTimer);
      synthStopTimer = null;
    }
    for (const n of synthNodes) {
      try {
        n.stop?.();
        n.disconnect?.();
      } catch {
        // Ignore already-stopped oscillator.
      }
    }
    synthNodes = [];
    state.playingSynth = false;
    syncControls();
  }

  function stopDeckPlayback({ resetToLoopStart = false } = {}) {
    if (playRaf !== null) {
      cancelAnimationFrame(playRaf);
      playRaf = null;
    }
    if (activePlayNodes) {
      const ctx = audioCtx;
      if (state.playing && ctx) {
        const rate = state.mixer.playbackRate || 1;
        const elapsed = Math.max(0, (ctx.currentTime - activePlayNodes.startCtxTime) * rate);
        state.playheadSec = clampNumber(
          activePlayNodes.startOffset + elapsed,
          0,
          state.durationSec,
          0,
        );
      }
      for (const src of activePlayNodes.sources) {
        try {
          src.onended = null;
          src.stop();
          src.disconnect();
        } catch {
          // Ignore already stopped.
        }
      }
      for (const node of activePlayNodes.cleanupNodes) {
        try {
          node.disconnect();
        } catch {
          // Ignore disconnect error.
        }
      }
      activePlayNodes = null;
    }
    if (resetToLoopStart) {
      state.playheadSec = state.loopEnabled ? state.loopStartSec : 0;
    }
    state.playing = false;
    resetPeakMeters();
    syncControls();
    drawDeckCanvas();
    drawPianoRollCanvas();
  }

  function applyLiveMixerParams() {
    if (!activePlayNodes || !audioCtx) return;
    const t = audioCtx.currentTime;
    const m = state.mixer;
    for (const name of STEM_NAMES) {
      const chNodes = activePlayNodes.stemNodes[name];
      if (!chNodes) continue;
      const g = computeEffectiveStemGain(m, name);
      const pan = clampNumber(m.channels[name].pan, -1, 1, 0);
      chNodes.gain.gain.setTargetAtTime(g, t, 0.015);
      chNodes.pan.pan.setTargetAtTime(pan, t, 0.015);
    }
    activePlayNodes.eqLow.gain.setTargetAtTime(clampNumber(m.eqLowDb, -12, 12, 0), t, 0.02);
    activePlayNodes.eqMid.gain.setTargetAtTime(clampNumber(m.eqMidDb, -12, 12, 0), t, 0.02);
    activePlayNodes.eqHigh.gain.setTargetAtTime(clampNumber(m.eqHighDb, -12, 12, 0), t, 0.02);
    activePlayNodes.masterGain.gain.setTargetAtTime(clampNumber(m.masterGain, 0, 1.5, 1), t, 0.015);
    const rate = clampNumber(m.playbackRate, 0.5, 1.25, 1);
    for (const src of activePlayNodes.sources) {
      src.playbackRate.setTargetAtTime(rate, t, 0.02);
    }
  }

  async function startDeckPlayback(fromSec = state.playheadSec) {
    if (!state.mixLen || state.hasInputError) return;
    stopSynthAudition();
    stopDeckPlayback({ resetToLoopStart: false });

    const ctx = getAudioContext();
    if (ctx.state === "suspended") await ctx.resume();

    const rate = clampNumber(state.mixer.playbackRate, 0.5, 1.25, 1);
    const lo = clampNumber(state.loopStartSec, 0, state.durationSec, 0);
    const hi = clampNumber(state.loopEndSec, lo + 0.15, state.durationSec, state.durationSec);
    const startOffset = state.loopEnabled
      ? clampNumber(fromSec, lo, Math.max(lo, hi - 0.05), lo)
      : clampNumber(fromSec, 0, Math.max(0, state.durationSec - 0.05), 0);

    const eqLow = ctx.createBiquadFilter();
    eqLow.type = "lowshelf";
    eqLow.frequency.value = 200;
    eqLow.gain.value = clampNumber(state.mixer.eqLowDb, -12, 12, 0);

    const eqMid = ctx.createBiquadFilter();
    eqMid.type = "peaking";
    eqMid.frequency.value = 1200;
    eqMid.Q.value = 0.85;
    eqMid.gain.value = clampNumber(state.mixer.eqMidDb, -12, 12, 0);

    const eqHigh = ctx.createBiquadFilter();
    eqHigh.type = "highshelf";
    eqHigh.frequency.value = 4500;
    eqHigh.gain.value = clampNumber(state.mixer.eqHighDb, -12, 12, 0);

    const masterGain = ctx.createGain();
    masterGain.gain.value = clampNumber(state.mixer.masterGain, 0, 1.5, 1);

    eqLow.connect(eqMid);
    eqMid.connect(eqHigh);
    eqHigh.connect(masterGain);
    masterGain.connect(ctx.destination);

    const sources = [];
    const stemNodes = {};
    const cleanupNodes = [eqLow, eqMid, eqHigh, masterGain];
    const startAt = ctx.currentTime + 0.02;

    if (state.stems && state.stems.length === 4) {
      for (const s of state.stems) {
        const buf = ctx.createBuffer(2, state.mixLen, DEMUCS_SR);
        buf.copyToChannel(s.l.subarray(0, state.mixLen), 0);
        buf.copyToChannel(s.r.subarray(0, state.mixLen), 1);
        const src = ctx.createBufferSource();
        src.buffer = buf;
        src.playbackRate.value = rate;
        if (state.loopEnabled) {
          src.loop = true;
          src.loopStart = lo;
          src.loopEnd = hi;
        }
        const gNode = ctx.createGain();
        gNode.gain.value = computeEffectiveStemGain(state.mixer, s.name);
        const panNode = ctx.createStereoPanner();
        panNode.pan.value = clampNumber(state.mixer.channels[s.name].pan, -1, 1, 0);
        const analyser = ctx.createAnalyser();
        analyser.fftSize = 256;

        src.connect(gNode);
        gNode.connect(panNode);
        panNode.connect(analyser);
        analyser.connect(eqLow);

        sources.push(src);
        cleanupNodes.push(gNode, panNode, analyser);
        stemNodes[s.name] = {
          gain: gNode,
          pan: panNode,
          analyser,
          timeBuf: new Float32Array(analyser.fftSize),
        };
      }
    } else {
      const buf = ctx.createBuffer(2, state.mixLen, DEMUCS_SR);
      buf.copyToChannel(state.mixCh0.subarray(0, state.mixLen), 0);
      buf.copyToChannel(state.mixCh1.subarray(0, state.mixLen), 1);
      const src = ctx.createBufferSource();
      src.buffer = buf;
      src.playbackRate.value = rate;
      if (state.loopEnabled) {
        src.loop = true;
        src.loopStart = lo;
        src.loopEnd = hi;
      }
      src.connect(eqLow);
      sources.push(src);
    }

    activePlayNodes = {
      sources,
      stemNodes,
      cleanupNodes,
      eqLow,
      eqMid,
      eqHigh,
      masterGain,
      startOffset,
      startCtxTime: startAt,
    };

    if (sources[0]) {
      sources[0].onended = () => {
        if (activePlayNodes && activePlayNodes.sources === sources && !state.loopEnabled) {
          activePlayNodes = null;
          state.playing = false;
          state.playheadSec = 0;
          if (playRaf !== null) {
            cancelAnimationFrame(playRaf);
            playRaf = null;
          }
          resetPeakMeters();
          syncControls();
          drawDeckCanvas();
          drawPianoRollCanvas();
        }
      };
    }

    for (const src of sources) {
      if (state.loopEnabled) src.start(startAt, startOffset);
      else src.start(startAt, startOffset, Math.max(0.05, state.durationSec - startOffset));
    }

    state.playing = true;
    state.playheadSec = startOffset;
    syncControls();

    const tick = () => {
      if (!state.playing || !activePlayNodes || !audioCtx) {
        playRaf = null;
        return;
      }
      const curRate = state.mixer.playbackRate || 1;
      const elapsed = Math.max(0, (audioCtx.currentTime - activePlayNodes.startCtxTime) * curRate);
      if (state.loopEnabled) {
        const span = Math.max(0.15, hi - lo);
        state.playheadSec = lo + ((activePlayNodes.startOffset - lo + elapsed) % span);
      } else {
        state.playheadSec = clampNumber(
          activePlayNodes.startOffset + elapsed,
          0,
          state.durationSec,
          0,
        );
      }
      playheadPill.textContent = `${formatTimeSec(state.playheadSec)} / ${
        formatTimeSec(state.durationSec)
      }`;
      updateLivePeakMeters();
      drawDeckCanvas();
      drawPianoRollCanvas();
      playRaf = requestAnimationFrame(tick);
    };
    playRaf = requestAnimationFrame(tick);
  }

  function resetPeakMeters() {
    for (const name of STEM_NAMES) {
      const meter = channelsGrid.querySelector(`[data-meter="${name}"]`);
      if (meter) meter.style.setProperty("--meter-level", "0%");
    }
  }

  function updateLivePeakMeters() {
    if (!activePlayNodes) return;
    for (const name of STEM_NAMES) {
      const sn = activePlayNodes.stemNodes[name];
      const meter = channelsGrid.querySelector(`[data-meter="${name}"]`);
      if (!sn || !meter) continue;
      sn.analyser.getFloatTimeDomainData(sn.timeBuf);
      let pk = 0;
      for (let i = 0; i < sn.timeBuf.length; i++) {
        const a = Math.abs(sn.timeBuf[i]);
        if (a > pk) pk = a;
      }
      const pct = Math.min(100, Math.round(Math.pow(pk, 0.55) * 100));
      meter.style.setProperty("--meter-level", `${pct}%`);
    }
  }

  async function auditionExtractedMidi() {
    if (state.playingSynth) {
      stopSynthAudition();
      return;
    }
    if (!state.midiNotes.length) return;
    stopDeckPlayback({ resetToLoopStart: false });
    const ctx = getAudioContext();
    if (ctx.state === "suspended") await ctx.resume();

    const t0 = ctx.currentTime + 0.04;
    const master = ctx.createGain();
    master.gain.value = 0.28;
    master.connect(ctx.destination);
    let maxEnd = 0;
    const created = [];

    for (const n of state.midiNotes) {
      const freq = 440 * Math.pow(2, (n.midi - 69) / 12);
      const start = t0 + Math.max(0, n.startSec);
      const dur = Math.max(0.08, Math.min(2.4, n.durSec));
      maxEnd = Math.max(maxEnd, n.startSec + dur);

      const osc = ctx.createOscillator();
      osc.type = "triangle";
      osc.frequency.setValueAtTime(freq, start);
      const env = ctx.createGain();
      env.gain.setValueAtTime(0.0001, start);
      env.gain.linearRampToValueAtTime(Math.max(0.15, n.conf * 0.7), start + 0.015);
      env.gain.exponentialRampToValueAtTime(0.0001, start + dur);

      osc.connect(env);
      env.connect(master);
      osc.start(start);
      osc.stop(start + dur + 0.02);
      created.push(osc);
    }

    synthNodes = created;
    state.playingSynth = true;
    syncControls();
    synthStopTimer = setTimeout(() => {
      stopSynthAudition();
    }, Math.ceil((maxEnd + 0.15) * 1000));
  }

  // ── OfflineAudioContext Custom Mixdown Bounce ──────────────────────────────

  async function renderOfflineBounceWav() {
    if (!state.mixLen) return null;
    const off = new OfflineAudioContext(2, state.mixLen, DEMUCS_SR);

    const eqLow = off.createBiquadFilter();
    eqLow.type = "lowshelf";
    eqLow.frequency.value = 200;
    eqLow.gain.value = clampNumber(state.mixer.eqLowDb, -12, 12, 0);

    const eqMid = off.createBiquadFilter();
    eqMid.type = "peaking";
    eqMid.frequency.value = 1200;
    eqMid.Q.value = 0.85;
    eqMid.gain.value = clampNumber(state.mixer.eqMidDb, -12, 12, 0);

    const eqHigh = off.createBiquadFilter();
    eqHigh.type = "highshelf";
    eqHigh.frequency.value = 4500;
    eqHigh.gain.value = clampNumber(state.mixer.eqHighDb, -12, 12, 0);

    const masterGain = off.createGain();
    masterGain.gain.value = clampNumber(state.mixer.masterGain, 0, 1.5, 1);

    eqLow.connect(eqMid);
    eqMid.connect(eqHigh);
    eqHigh.connect(masterGain);
    masterGain.connect(off.destination);

    if (state.stems && state.stems.length === 4) {
      for (const s of state.stems) {
        const g = computeEffectiveStemGain(state.mixer, s.name);
        if (g <= 0.0001) continue;
        const buf = off.createBuffer(2, state.mixLen, DEMUCS_SR);
        buf.copyToChannel(s.l.subarray(0, state.mixLen), 0);
        buf.copyToChannel(s.r.subarray(0, state.mixLen), 1);
        const src = off.createBufferSource();
        src.buffer = buf;
        const gNode = off.createGain();
        gNode.gain.value = g;
        const panNode = off.createStereoPanner();
        panNode.pan.value = clampNumber(state.mixer.channels[s.name].pan, -1, 1, 0);
        src.connect(gNode);
        gNode.connect(panNode);
        panNode.connect(eqLow);
        src.start(0);
      }
    } else {
      const direct = renderMixedStereo([], state.mixer, 0);
      void direct;
      const buf = off.createBuffer(2, state.mixLen, DEMUCS_SR);
      buf.copyToChannel(state.mixCh0.subarray(0, state.mixLen), 0);
      buf.copyToChannel(state.mixCh1.subarray(0, state.mixLen), 1);
      const src = off.createBufferSource();
      src.buffer = buf;
      src.connect(eqLow);
      src.start(0);
    }

    const rendered = await off.startRendering();
    const outL = rendered.getChannelData(0);
    const outR = rendered.numberOfChannels > 1 ? rendered.getChannelData(1) : outL;
    return encodeWav16BitStereo(outL, outR, DEMUCS_SR);
  }

  // ── UI Rendering ───────────────────────────────────────────────────────────

  function syncControls() {
    const valid = !state.hasInputError && !state.readingFile && state.mixLen > 0;
    const hasStems = Boolean(state.stems && state.stems.length === 4);
    const busyNow = anyBusy();
    const s1Busy = Boolean(state.stageSnap.stage1?.isBusy);
    const s2Busy = Boolean(state.stageSnap.stage2?.isBusy);

    // Keep primary CTAs enabled on fresh visit with honest download sizes
    separateBtn.disabled = !valid || busyNow || state.packing || s1Busy;
    if (state.packing || s1Busy) {
      separateBtn.textContent = "Downloading models…";
    } else if (state.busy.separate) {
      separateBtn.textContent = "Splitting 4 Stems…";
    } else if (state.ready.stage1) {
      separateBtn.textContent = "Split 4 Stems";
    } else {
      separateBtn.textContent = `Download & Split Stems (~${Math.round(TOTAL_PACK_SIZE_MB)} MB)`;
    }

    transcribeBtn.disabled = !valid || busyNow || state.packing || s2Busy;
    if (s2Busy) {
      transcribeBtn.textContent = "Downloading Basic Pitch…";
    } else if (state.busy.transcribe) {
      transcribeBtn.textContent = "Transcribing…";
    } else if (state.ready.stage2) {
      transcribeBtn.textContent = "Transcribe Stem";
    } else {
      transcribeBtn.textContent = `Download & Transcribe (~${BASIC_PITCH_SIZE_MB} MB)`;
    }

    auditionMidiBtn.disabled = !state.midiNotes.length || state.hasInputError;
    auditionMidiBtn.textContent = state.playingSynth ? "Stop Synth" : "Audition Notes";

    playDeckBtn.disabled = !valid;
    playDeckBtn.textContent = state.playing ? "Pause Mix" : "Play Mix";
    stopDeckBtn.disabled = !valid || (!state.playing && state.playheadSec === 0);
    bounceMixBtn.disabled = !valid || !hasStems || busyNow;

    dlMidBtn.disabled = !state.midiNotes.length;
    dlCsvBtn.disabled = !state.midiNotes.length;
    copyCsvBtn.disabled = !state.midiNotes.length;
    dlJsonBtn.disabled = !valid;

    songOffsetWrap.hidden = !state.isSongSource;
    songOffsetPill.textContent = `${state.songOffsetSec.toFixed(1)}s – ${
      Math.min(CC_BY_SONG.durationSec, state.songOffsetSec + MAX_WINDOW_SEC).toFixed(1)
    }s`;

    playheadPill.textContent = `${formatTimeSec(state.playheadSec)} / ${
      formatTimeSec(state.durationSec)
    }`;
    loopPill.textContent = state.loopEnabled
      ? `Loop A–B: ${formatTimeSec(state.loopStartSec)}–${formatTimeSec(state.loopEndSec)}`
      : `Full Window (00:00.00–${formatTimeSec(state.durationSec)})`;

    eqLowOut.textContent = `${Number(state.mixer.eqLowDb) > 0 ? "+" : ""}${state.mixer.eqLowDb} dB`;
    eqMidOut.textContent = `${Number(state.mixer.eqMidDb) > 0 ? "+" : ""}${state.mixer.eqMidDb} dB`;
    eqHighOut.textContent = `${
      Number(state.mixer.eqHighDb) > 0 ? "+" : ""
    }${state.mixer.eqHighDb} dB`;
    masterGainOut.textContent = `${Math.round(state.mixer.masterGain * 100)}%`;

    noteThreshOut.textContent = state.noteThresh.toFixed(2);
    onsetThreshOut.textContent = state.onsetThresh.toFixed(2);

    for (const btn of sampleRow.querySelectorAll("button[data-sample-id]")) {
      btn.setAttribute("aria-pressed", String(btn.dataset.sampleId === state.sampleId));
    }
    for (const btn of presetGroup.querySelectorAll("button[data-preset-id]")) {
      btn.setAttribute("aria-pressed", String(btn.dataset.presetId === state.activePresetId));
    }
    for (const btn of rateGroup.querySelectorAll("button[data-rate]")) {
      btn.setAttribute(
        "aria-pressed",
        String(Math.abs(Number(btn.dataset.rate) - state.mixer.playbackRate) < 0.01),
      );
    }

    if (micGuard.recording) {
      micBtn.classList.add("is-recording");
      micBtn.setAttribute("aria-pressed", "true");
      micBtn.textContent = "Stop Mic";
    } else if (micGuard.starting) {
      micBtn.classList.remove("is-recording");
      micBtn.setAttribute("aria-pressed", "true");
      micBtn.textContent = "Starting Mic…";
    } else {
      micBtn.classList.remove("is-recording");
      micBtn.setAttribute("aria-pressed", "false");
      micBtn.textContent = "Record Mic";
    }
    micBtn.disabled = !micGuard.isSupported() && !micGuard.active;
  }

  function renderDiagnostics() {
    const valid = !state.hasInputError && state.mixLen > 0;
    diagSourceEl.textContent = valid ? `${state.durationSec.toFixed(2)}s · 44.1k stereo` : "–";

    if (state.analytics) {
      diagReconEl.textContent = `r = ${state.analytics.correlation.toFixed(3)} · ${
        state.analytics.reconSnrDb.toFixed(1)
      } dB`;
      diagReconEl.className = state.analytics.correlation >= 0.95 ? "good" : "warn";
      const v = state.analytics.perStem.vocals;
      diagVocalsEl.textContent = v ? `${v.sharePct.toFixed(1)}% energy · ${v.rmsDb}` : "–";
    } else {
      diagReconEl.textContent = "Not split yet";
      diagReconEl.className = "";
      diagVocalsEl.textContent = "–";
    }

    if (state.midiRoll) {
      diagMidiEl.textContent = `${state.midiNotes.length} notes · ${state.keyEstimate.label}`;
      diagMidiEl.className = state.midiNotes.length > 0 ? "good" : "warn";
    } else {
      diagMidiEl.textContent = "Not transcribed yet";
      diagMidiEl.className = "";
    }

    const parts = [];
    if (state.timings.stage1Ms != null) parts.push(`Demucs ${state.timings.stage1Ms} ms`);
    if (state.timings.stage2Ms != null) parts.push(`BP ${state.timings.stage2Ms} ms`);
    diagTimingEl.textContent = parts.length ? parts.join(" · ") : "–";
  }

  function renderChannelStrips() {
    const hasStems = Boolean(state.stems && state.stems.length === 4);
    const anySolo = STEM_NAMES.some((n) => state.mixer.channels[n].solo);

    channelsGrid.replaceChildren(
      ...STEM_NAMES.map((name) => {
        const meta = STEM_META[name];
        const ch = state.mixer.channels[name];
        const stats = state.analytics?.perStem?.[name];
        const stemObj = state.stems?.find((s) => s.name === name);
        const effGain = computeEffectiveStemGain(state.mixer, name);
        const isMutedOut = effGain <= 0.0001;

        const soloBtn = el("button", {
          type: "button",
          class: "secondary sd-ch-toggle is-solo",
          "aria-pressed": String(ch.solo),
          "aria-label": `Solo ${meta.label}`,
          disabled: !hasStems,
          textContent: "S",
        });
        soloBtn.addEventListener("click", () => {
          ch.solo = !ch.solo;
          state.activePresetId = "custom";
          applyLiveMixerParams();
          renderChannelStrips();
          drawDeckCanvas();
          syncControls();
        });

        const muteBtn = el("button", {
          type: "button",
          class: "secondary sd-ch-toggle is-mute",
          "aria-pressed": String(ch.mute),
          "aria-label": `Mute ${meta.label}`,
          disabled: !hasStems,
          textContent: "M",
        });
        muteBtn.addEventListener("click", () => {
          ch.mute = !ch.mute;
          state.activePresetId = "custom";
          applyLiveMixerParams();
          renderChannelStrips();
          drawDeckCanvas();
          syncControls();
        });

        const gainValEl = el("span", {
          class: "sd-gain-readout",
          textContent: gainToDbText(ch.gain),
        });
        const gainInput = el("input", {
          type: "range",
          class: "sd-v-fader",
          orient: "vertical",
          min: "0",
          max: "1.5",
          step: "0.02",
          value: String(ch.gain),
          "aria-label": `${meta.label} vertical volume fader`,
          "aria-valuetext": gainToDbText(ch.gain),
          disabled: !hasStems,
        });
        gainInput.addEventListener("input", () => {
          ch.gain = clampNumber(gainInput.value, 0, 1.5, 1);
          const txt = gainToDbText(ch.gain);
          gainInput.setAttribute("aria-valuetext", txt);
          gainValEl.textContent = txt;
          state.activePresetId = "custom";
          applyLiveMixerParams();
          drawDeckCanvas();
          syncControls();
        });

        const panValEl = el("span", {
          class: "sd-mono-val",
          textContent: panToAriaText(ch.pan),
        });
        const panInput = el("input", {
          type: "range",
          min: "-1",
          max: "1",
          step: "0.05",
          value: String(ch.pan),
          "aria-label": `${meta.label} stereo pan`,
          "aria-valuetext": panToAriaText(ch.pan),
          disabled: !hasStems,
        });
        panInput.addEventListener("input", () => {
          ch.pan = clampNumber(panInput.value, -1, 1, 0);
          const txt = panToAriaText(ch.pan);
          panInput.setAttribute("aria-valuetext", txt);
          panValEl.textContent = txt;
          state.activePresetId = "custom";
          applyLiveMixerParams();
          syncControls();
        });

        const dlStemBtn = el("button", {
          type: "button",
          class: "secondary",
          disabled: !stemObj,
          textContent: "Download .WAV",
        });
        dlStemBtn.addEventListener("click", () => {
          if (!stemObj) return;
          const wav = encodeWav16BitStereo(stemObj.l, stemObj.r, DEMUCS_SR);
          triggerBlobDownload(`stem-deck-${name}.wav`, wav, "audio/wav");
        });

        const midiBtn = el("button", {
          type: "button",
          class: "secondary",
          disabled: !stemObj || !state.ready.stage2 || anyBusy(),
          textContent: "Extract MIDI",
        });
        midiBtn.addEventListener("click", () => {
          state.midiTargetStem = name;
          midiStemSelect.value = name;
          void runBasicPitch(name);
        });

        const faderScale = el(
          "div",
          { class: "sd-fader-scale", "aria-hidden": "true" },
          el("span", { textContent: "+3" }),
          el("span", { textContent: "0" }),
          el("span", { textContent: "-6" }),
          el("span", { textContent: "-12" }),
          el("span", { textContent: "-∞" }),
        );

        return el(
          "article",
          {
            class: `sd-channel is-${name}${isMutedOut && hasStems ? " is-silenced" : ""}${
              anySolo && ch.solo ? " is-soloed" : ""
            }`,
            "data-stem": name,
          },
          el(
            "div",
            { class: "sd-ch-head" },
            el(
              "div",
              { class: "sd-ch-title" },
              el("span", { class: `sd-dot is-${meta.tokenKey}`, "aria-hidden": "true" }),
              el("strong", { textContent: meta.label }),
            ),
            el("p", {
              class: "sd-ch-stats",
              textContent: stats ? `${stats.sharePct.toFixed(1)}% · ${stats.peakDb}` : meta.role,
            }),
          ),
          el(
            "div",
            {
              class: "sd-ch-toggles",
              role: "group",
              "aria-label": `${meta.label} solo and mute`,
            },
            soloBtn,
            muteBtn,
          ),
          el(
            "div",
            { class: "sd-fader-well" },
            faderScale,
            el("div", { class: "sd-v-fader-wrap" }, gainInput),
            el(
              "div",
              { class: "sd-meter-track", "data-meter": name, "aria-hidden": "true" },
              el("div", { class: "sd-meter-fill" }),
            ),
          ),
          gainValEl,
          el(
            "label",
            { class: "sd-pan-block" },
            el("span", { class: "sd-slider-meta" }, el("span", { textContent: "Pan" }), panValEl),
            panInput,
          ),
          el("div", { class: "sd-ch-actions" }, dlStemBtn, midiBtn),
        );
      }),
    );
  }

  function renderMidiTable() {
    midiKeyPill.textContent = state.midiNotes.length ? `Key: ${state.keyEstimate.label}` : "Key: –";
    midiTempoPill.textContent = state.midiNotes.length
      ? `~${state.tempoEstimate.bpm} BPM`
      : "Tempo: –";
    midiCountPill.textContent = `${state.midiNotes.length} notes`;

    if (!state.midiNotes.length) {
      noteTableBody.replaceChildren(
        el(
          "tr",
          {},
          el("td", {
            colspan: "5",
            class: "sd-empty-msg",
            textContent: state.midiRoll
              ? "No notes met the threshold. Lower Note Threshold or Onset Gate above."
              : "Click Transcribe Stem on Vocals, Other, or Full Mix to extract MIDI notes.",
          }),
        ),
      );
      return;
    }

    const preview = state.midiNotes.slice(0, 80);
    noteTableBody.replaceChildren(
      ...preview.map((n, idx) =>
        el(
          "tr",
          {},
          el("td", { class: "sd-mono", textContent: String(idx + 1) }),
          el("td", { class: "sd-mono", textContent: `${n.name} (${n.midi})` }),
          el("td", { class: "sd-mono", textContent: `${n.startSec.toFixed(2)}s` }),
          el("td", { class: "sd-mono", textContent: `${n.durSec.toFixed(2)}s` }),
          el("td", { class: "sd-mono", textContent: `${Math.round(n.conf * 100)}%` }),
        )
      ),
    );
  }

  function recomputeMidiNotes() {
    if (!state.midiRoll) {
      state.midiNotesRaw = [];
      state.midiNotes = [];
      state.keyEstimate = { label: "–", score: 0 };
      state.tempoEstimate = { bpm: 116, confidence: "low" };
    } else {
      const raw = pickMidiNotes(state.midiRoll, {
        noteThresh: state.noteThresh,
        onsetThresh: state.onsetThresh,
        minFrames: 3,
      });
      state.midiNotesRaw = raw;
      state.keyEstimate = estimateKey(raw);
      state.tempoEstimate = estimateTempo(raw, 116);
      state.midiNotes = quantizeNotes(raw, {
        bpm: state.tempoEstimate.bpm,
        grid: state.quantizeGrid,
      });
    }
    renderMidiTable();
    renderDiagnostics();
    drawPianoRollCanvas();
    syncControls();
  }

  function renderAll() {
    renderDiagnostics();
    renderChannelStrips();
    renderMidiTable();
    drawDeckCanvas();
    drawPianoRollCanvas();
    syncControls();
  }

  // ── Canvas Rendering (4-Lane Stacked Stems + Piano Roll) ──────────────────

  function drawDeckCanvas() {
    const rect = deckCanvas.getBoundingClientRect();
    const cssW = Math.max(280, Math.round(rect.width || 680));
    const cssH = Math.max(260, Math.round(rect.height || 320));
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    if (deckCanvas.width !== cssW * dpr || deckCanvas.height !== cssH * dpr) {
      deckCanvas.width = cssW * dpr;
      deckCanvas.height = cssH * dpr;
    }

    const ctx = deckCanvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const tokens = resolveDesignTokens();
    const geom = computeDeckGeometry(cssW, cssH);

    ctx.fillStyle = tokens.bgRaised;
    ctx.fillRect(0, 0, cssW, cssH);

    // Ruler
    ctx.fillStyle = tokens.bgSecondary;
    ctx.fillRect(geom.plotX, geom.rulerY, geom.plotW, geom.rulerH);
    ctx.strokeStyle = tokens.border;
    ctx.strokeRect(geom.plotX + 0.5, geom.rulerY + 0.5, geom.plotW - 1, geom.rulerH - 1);

    const dur = Math.max(0.5, state.durationSec);
    const timeToX = (t) => geom.plotX + clampNumber(t / dur, 0, 1, 0) * geom.plotW;

    ctx.fillStyle = tokens.muted;
    ctx.font = `600 10px ${tokens.fontMono}`;
    ctx.textBaseline = "middle";
    const stepSec = geom.plotW < 340 ? 2 : dur <= 4 ? 0.5 : 1;
    for (let t = 0; t <= dur + 0.01; t += stepSec) {
      const x = timeToX(t);
      ctx.beginPath();
      ctx.moveTo(x, geom.rulerY + geom.rulerH - 5);
      ctx.lineTo(x, geom.rulerY + geom.rulerH);
      ctx.stroke();
      ctx.textAlign = t === 0 ? "left" : t + 0.2 >= dur ? "right" : "center";
      ctx.fillText(`${t.toFixed(1)}s`, x, geom.rulerY + 9);
    }

    const hasStems = Boolean(state.stems && state.stems.length === 4);

    for (const lane of geom.lanes) {
      const meta = STEM_META[lane.name];
      const stemColor = tokens[meta.tokenKey] || tokens.accent;
      const effGain = hasStems ? computeEffectiveStemGain(state.mixer, lane.name) : 0.4;
      const silenced = hasStems && effGain <= 0.0001;

      // Gutter label
      ctx.fillStyle = silenced ? tokens.muted : tokens.color;
      ctx.font = `700 ${geom.compact ? 10 : 11}px ${tokens.fontMono}`;
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      ctx.fillText(meta.shortLabel, geom.padL, lane.y + lane.h / 2 - 7);
      ctx.fillStyle = silenced ? tokens.muted : stemColor;
      ctx.font = `500 9px ${tokens.fontMono}`;
      ctx.fillText(
        hasStems ? (silenced ? "MUTED" : `${Math.round(effGain * 100)}%`) : "MIX",
        geom.padL,
        lane.y + lane.h / 2 + 8,
      );

      // Lane track background
      ctx.fillStyle = tokens.bgSecondary;
      ctx.fillRect(geom.plotX, lane.y, geom.plotW, lane.h);

      const env = hasStems ? state.envelopes[lane.name] : state.envelopes.mix;
      if (env && env.bins > 0) {
        ctx.save();
        ctx.strokeStyle = silenced ? tokens.borderStrong : stemColor;
        ctx.globalAlpha = silenced ? 0.35 : hasStems ? 0.92 : 0.3;
        ctx.lineWidth = 1.4;
        const midY = lane.y + lane.h / 2;
        const amp = (lane.h / 2 - 4) * (hasStems ? clampNumber(effGain, 0.25, 1.25, 1) : 1);
        for (let i = 0; i < env.bins; i++) {
          const x = geom.plotX + (i / Math.max(1, env.bins - 1)) * geom.plotW;
          const y0 = midY + env.min[i] * amp;
          const y1 = midY + env.max[i] * amp;
          ctx.beginPath();
          ctx.moveTo(x, y0);
          ctx.lineTo(x, y1);
          ctx.stroke();
        }
        ctx.restore();
      }

      ctx.strokeStyle = tokens.border;
      ctx.strokeRect(geom.plotX + 0.5, lane.y + 0.5, geom.plotW - 1, lane.h - 1);
    }

    const lanesTop = geom.lanes[0].y;
    const lanesBot = geom.lanes[3].y + geom.lanes[3].h;

    // A-B Loop Highlight
    if (state.loopEnabled) {
      const lx0 = timeToX(state.loopStartSec);
      const lx1 = timeToX(state.loopEndSec);
      ctx.save();
      ctx.fillStyle = tokens.accent;
      ctx.globalAlpha = 0.13;
      ctx.fillRect(lx0, lanesTop, Math.max(2, lx1 - lx0), lanesBot - lanesTop);
      ctx.globalAlpha = 0.85;
      ctx.strokeStyle = tokens.accent;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(lx0, lanesTop);
      ctx.lineTo(lx0, lanesBot);
      ctx.moveTo(lx1, lanesTop);
      ctx.lineTo(lx1, lanesBot);
      ctx.stroke();
      ctx.restore();
    }

    // Playhead
    const px = timeToX(state.playheadSec);
    ctx.save();
    ctx.strokeStyle = tokens.bad;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(px, geom.rulerY);
    ctx.lineTo(px, lanesBot);
    ctx.stroke();
    ctx.restore();
  }

  function drawPianoRollCanvas() {
    const rect = pianoRollCanvas.getBoundingClientRect();
    const cssW = Math.max(280, Math.round(rect.width || 620));
    const cssH = Math.max(160, Math.round(rect.height || 220));
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    if (pianoRollCanvas.width !== cssW * dpr || pianoRollCanvas.height !== cssH * dpr) {
      pianoRollCanvas.width = cssW * dpr;
      pianoRollCanvas.height = cssH * dpr;
    }

    const ctx = pianoRollCanvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const tokens = resolveDesignTokens();
    const geom = computePianoRollGeometry(cssW, cssH);

    ctx.fillStyle = tokens.bgRaised;
    ctx.fillRect(0, 0, cssW, cssH);
    ctx.fillStyle = tokens.bgSecondary;
    ctx.fillRect(geom.plotX, geom.plotY, geom.plotW, geom.plotH);

    const keys = 88;
    const midiLow = 21;

    // Octave guide lines (C2..C7)
    ctx.font = `600 9px ${tokens.fontMono}`;
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (let k = 0; k < keys; k++) {
      const midi = midiLow + k;
      if (midi % 12 === 0) {
        const y = geom.plotY + geom.plotH - ((k + 0.5) / keys) * geom.plotH;
        ctx.fillStyle = tokens.border;
        ctx.fillRect(geom.plotX, y, geom.plotW, 1);
        ctx.fillStyle = tokens.muted;
        ctx.fillText(`C${Math.floor(midi / 12) - 1}`, geom.gutterW - 6, y);
      }
    }

    if (state.midiRoll) {
      const { note, onset, frames, frameSec } = state.midiRoll;
      const cellW = geom.plotW / Math.max(1, frames);
      const cellH = geom.plotH / keys;
      for (let f = 0; f < frames; f++) {
        for (let k = 0; k < keys; k++) {
          const v = note[f * keys + k];
          if (v < state.noteThresh) continue;
          const o = onset[f * keys + k];
          const x = geom.plotX + f * cellW;
          const y = geom.plotY + geom.plotH - (k + 1) * cellH;
          ctx.fillStyle = o >= state.onsetThresh ? tokens.warn : tokens.accent;
          ctx.globalAlpha = 0.35 + 0.65 * Math.min(1, v);
          ctx.fillRect(x, y, Math.max(1.5, cellW + 0.5), Math.max(2, cellH + 0.5));
        }
      }
      ctx.globalAlpha = 1;

      // Extracted MIDI note boxes
      const totalRollSec = frames * frameSec;
      ctx.strokeStyle = tokens.good;
      ctx.lineWidth = 1.2;
      for (const n of state.midiNotes) {
        const k = n.midi - midiLow;
        if (k < 0 || k >= keys) continue;
        const x = geom.plotX + (n.startSec / totalRollSec) * geom.plotW;
        const bw = Math.max(3, (n.durSec / totalRollSec) * geom.plotW);
        const y = geom.plotY + geom.plotH - (k + 1) * cellH;
        ctx.strokeRect(x, y, bw, Math.max(3, cellH));
      }

      // Playhead
      const px = geom.plotX + clampNumber(state.playheadSec / totalRollSec, 0, 1, 0) * geom.plotW;
      ctx.strokeStyle = tokens.bad;
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      ctx.moveTo(px, geom.plotY);
      ctx.lineTo(px, geom.plotY + geom.plotH);
      ctx.stroke();
    } else {
      ctx.fillStyle = tokens.muted;
      ctx.font = `500 11px ${tokens.fontMono}`;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(
        "Basic Pitch Piano Roll (MIDI 21–108) — separate stems & extract any stem",
        geom.plotX + geom.plotW / 2,
        geom.plotY + geom.plotH / 2,
        geom.plotW - 16,
      );
    }

    ctx.strokeStyle = tokens.border;
    ctx.strokeRect(geom.plotX + 0.5, geom.plotY + 0.5, geom.plotW - 1, geom.plotH - 1);
  }

  // ── Audio Ingestion (Song, Synthetic Multitrack, Upload, Drop, Mic) ────────

  function applyAudioSegment({
    title,
    sampleId = null,
    isSongSource = false,
    songOffsetSec = 0,
    ch0,
    ch1,
    len,
  }) {
    clearInputError(state);
    stopDeckPlayback({ resetToLoopStart: true });
    stopSynthAudition();
    if (bouncePreviewUrl) {
      revokeUrl(bouncePreviewUrl);
      bouncePreviewUrl = null;
      bouncePreviewPlayer.removeAttribute("src");
    }

    state.runSeq += 1;
    state.sourceVersion += 1;
    state.busy.separate = false;
    state.busy.transcribe = false;

    state.sampleId = sampleId;
    state.sourceTitle = title;
    state.isSongSource = isSongSource;
    state.songOffsetSec = songOffsetSec;
    state.mixCh0 = ch0;
    state.mixCh1 = ch1;
    state.mixLen = len;
    state.durationSec = len / DEMUCS_SR;
    state.loopStartSec = 0;
    state.loopEndSec = state.durationSec;
    state.playheadSec = 0;

    state.stems = null;
    state.analytics = null;
    state.envelopes = {
      mix: computeWaveformEnvelope(ch0, ch1, 240),
      drums: null,
      bass: null,
      other: null,
      vocals: null,
    };
    state.midiRoll = null;
    state.midiNotesRaw = [];
    state.midiNotes = [];
    state.timings = { stage1Ms: null, stage2Ms: null };

    sourceMetaPill.textContent = `${
      state.durationSec.toFixed(2)
    }s · 44.1 kHz stereo · 0 bytes uploaded`;
    setBatchProgress(0, 0);
    renderAll();

    if (state.ready.stage1 && !state.packing) {
      setStatus(`Loaded "${title}". Separating 4 stems off-thread with Demucs v4…`);
      scheduleAutoRun();
    } else {
      setStatus(
        `Loaded "${title}" (${state.durationSec.toFixed(2)}s). Click Download & Split Stems (~${
          Math.round(TOTAL_PACK_SIZE_MB)
        } MB) above to separate into 4 stems and remix live.`,
      );
    }
  }

  function handleInputError(err) {
    stopDeckPlayback({ resetToLoopStart: true });
    stopSynthAudition();
    state.uploadSeq += 1;
    state.runSeq += 1;
    state.sourceVersion += 1;
    state.readingFile = false;
    state.busy.separate = false;
    state.busy.transcribe = false;
    state.hasInputError = true;
    state.inputErrorMsg = String(err?.message || err || "Unable to decode audio file.");
    sourceMetaPill.textContent = "Invalid audio";
    setBatchProgress(0, 0);
    renderAll();
    setStatus(state.inputErrorMsg, "err");
  }

  async function selectSample(sampleId, customOffset = null) {
    const sample = DECK_SAMPLES.find((s) => s.id === sampleId) || DECK_SAMPLES[0];
    if (sample.kind === "synthetic") {
      const synth = synthesizeGrooveMultitrack(DEMUCS_SEG, DEMUCS_SR);
      applyAudioSegment({
        title: sample.label,
        sampleId: sample.id,
        isSongSource: false,
        songOffsetSec: 0,
        ch0: synth.ch0,
        ch1: synth.ch1,
        len: synth.len,
      });
      return { ok: true, sampleId: sample.id, durationSec: synth.durationSec };
    }

    const offsetSec = clampNumber(
      customOffset != null ? customOffset : sample.offsetSec,
      0,
      Math.max(0, CC_BY_SONG.durationSec - MAX_WINDOW_SEC),
      sample.offsetSec,
    );
    songOffsetRange.value = String(offsetSec);

    const mySeq = ++state.uploadSeq;
    state.busy.decode = true;
    syncControls();
    setStatus(`Decoding "${CC_BY_SONG.title}" (${offsetSec.toFixed(1)}s window) locally…`);

    try {
      if (!cachedSongBuffer) {
        const res = await fetch(CC_BY_SONG.url);
        if (!res.ok) throw new Error(`Song fetch failed (${res.status})`);
        const ctx = getAudioContext();
        cachedSongBuffer = await ctx.decodeAudioData(await res.arrayBuffer());
      }
      if (mySeq !== state.uploadSeq || state.pageUnloading) return null;

      const buf = cachedSongBuffer;
      const start = Math.max(
        0,
        Math.min(Math.floor(offsetSec * DEMUCS_SR), buf.length - DEMUCS_SEG),
      );
      const len = Math.min(DEMUCS_SEG, buf.length - start);
      const c0 = buf.getChannelData(0);
      const c1 = buf.numberOfChannels > 1 ? buf.getChannelData(1) : c0;
      const ch0 = Float32Array.from(c0.subarray(start, start + len));
      const ch1 = Float32Array.from(c1.subarray(start, start + len));

      state.busy.decode = false;
      applyAudioSegment({
        title: `${CC_BY_SONG.title} (${(start / DEMUCS_SR).toFixed(1)}–${
          ((start + len) / DEMUCS_SR).toFixed(1)
        }s)`,
        sampleId: sample.id,
        isSongSource: true,
        songOffsetSec: start / DEMUCS_SR,
        ch0,
        ch1,
        len,
      });
      return { ok: true, sampleId: sample.id, offsetSec: start / DEMUCS_SR };
    } catch (err) {
      if (mySeq === state.uploadSeq) {
        state.busy.decode = false;
        handleInputError(err);
      }
      return { ok: false, error: state.inputErrorMsg };
    } finally {
      if (mySeq === state.uploadSeq) {
        state.busy.decode = false;
        syncControls();
      }
    }
  }

  async function handleIncomingFiles(fileList) {
    const file = Array.from(fileList || []).find(Boolean);
    if (!file) return;
    if ((file.size || 0) > MAX_UPLOAD_BYTES) {
      handleInputError(new Error("Uploaded audio file exceeds the 25 MB local limit."));
      return;
    }
    const mySeq = ++state.uploadSeq;
    clearInputError(state);
    state.readingFile = true;
    syncControls();
    setStatus(`Decoding "${file.name}" to 44.1 kHz stereo locally…`);

    try {
      const ab = await file.arrayBuffer();
      if (!ab || ab.byteLength === 0) throw new Error("Selected audio file is empty.");
      const ctx = getAudioContext();
      const decoded = await ctx.decodeAudioData(ab.slice(0));
      if (!decoded || decoded.length === 0 || decoded.duration <= 0) {
        throw new Error("Decoded audio has zero duration.");
      }
      const frames = Math.min(DEMUCS_SEG, Math.ceil(decoded.duration * DEMUCS_SR));
      const off = new OfflineAudioContext(2, frames, DEMUCS_SR);
      const src = off.createBufferSource();
      src.buffer = decoded;
      src.connect(off.destination);
      src.start(0);
      const rendered = await off.startRendering();
      if (mySeq !== state.uploadSeq || state.pageUnloading) return;

      const ch0 = Float32Array.from(rendered.getChannelData(0));
      const ch1 = Float32Array.from(
        rendered.numberOfChannels > 1 ? rendered.getChannelData(1) : rendered.getChannelData(0),
      );
      state.readingFile = false;
      applyAudioSegment({
        title: file.name || "Uploaded Audio",
        sampleId: null,
        isSongSource: false,
        songOffsetSec: 0,
        ch0,
        ch1,
        len: ch0.length,
      });
    } catch (err) {
      if (mySeq !== state.uploadSeq) return;
      handleInputError(
        new Error(`Could not decode "${file.name}": ${String(err?.message || err)}`),
      );
    } finally {
      if (mySeq === state.uploadSeq) {
        state.readingFile = false;
        syncControls();
      }
    }
  }

  // ── 2-Stage Off-Main-Thread Pipeline ───────────────────────────────────────

  async function runDemucsSeparation() {
    if (state.hasInputError || state.readingFile || !state.mixLen || !state.ready.stage1) {
      return null;
    }
    const myRun = ++state.runSeq;
    const mySrc = state.sourceVersion;
    const d1 = clients.stage1.disposeSeq;
    state.busy.separate = true;
    syncControls();

    const isStale = () =>
      myRun !== state.runSeq || mySrc !== state.sourceVersion || state.pageUnloading;

    try {
      setStatus("Stage 1 · Separating 4 stems with Hybrid Transformer Demucs (CPU WASM)…");
      setBatchProgress(20, 100);
      const ch0Copy = state.mixCh0.slice();
      const ch1Copy = state.mixCh1.slice();
      const res = await clients.stage1.request(
        "separate",
        { ch0: ch0Copy, ch1: ch1Copy, len: state.mixLen },
        [ch0Copy.buffer, ch1Copy.buffer],
      );
      if (isStale() || d1 !== clients.stage1.disposeSeq) return null;

      await yieldToMain();
      if (isStale()) return null;

      state.stems = res.stems;
      state.timings.stage1Ms = res.ms;
      for (const s of res.stems) {
        state.envelopes[s.name] = computeWaveformEnvelope(s.l, s.r, 240);
      }
      state.analytics = computeStemAnalytics(
        res.stems,
        state.mixCh0,
        state.mixCh1,
        res.len,
      );

      setBatchProgress(0, 0);
      renderAll();
      setStatus(
        `Separated 4 stems in ${res.ms} ms (r = ${
          state.analytics.correlation.toFixed(3)
        }). Mix live or transcribe any stem to MIDI!`,
        "ok",
      );

      // Automatically chain Stage 2 Basic Pitch if ready and no roll yet for this source
      if (state.ready.stage2 && !state.midiRoll) {
        queueMicrotask(() => {
          if (!isStale() && state.ready.stage2 && !state.busy.transcribe) {
            void runBasicPitch(state.midiTargetStem || "vocals");
          }
        });
      }
      return res;
    } catch (err) {
      if (isStale() || isDisposedError(err)) return null;
      setStatus(`Stage 1 Demucs separation failed: ${String(err?.message || err)}`, "err");
      return null;
    } finally {
      if (myRun === state.runSeq) {
        state.busy.separate = false;
        setBatchProgress(0, 0);
        syncControls();
      }
    }
  }

  async function runBasicPitch(stemChoice = state.midiTargetStem) {
    if (state.hasInputError || state.readingFile || !state.mixLen || !state.ready.stage2) {
      return null;
    }
    const target = stemChoice || "vocals";
    state.midiTargetStem = target;
    midiStemSelect.value = target;

    const myRun = state.runSeq;
    const mySrc = state.sourceVersion;
    const d2 = clients.stage2.disposeSeq;
    state.busy.transcribe = true;
    syncControls();

    const isStale = () =>
      myRun !== state.runSeq || mySrc !== state.sourceVersion || state.pageUnloading;

    try {
      let srcL = state.mixCh0;
      let srcR = state.mixCh1;
      let label = "Full Mix";
      if (target !== "mix" && state.stems) {
        const found = state.stems.find((s) => s.name === target);
        if (found) {
          srcL = found.l;
          srcR = found.r;
          label = STEM_META[target]?.label || target;
        }
      }

      setStatus(`Stage 2 · Transcribing ${label} to polyphonic MIDI with Spotify Basic Pitch…`);
      setBatchProgress(45, 100);
      const mono22k = peakNormalizeMono(resampleStereoToMono22k(srcL, srcR, DEMUCS_SR, 22050));
      const roll = await clients.stage2.request(
        "transcribe",
        { audio: mono22k },
        [mono22k.buffer],
      );
      if (isStale() || d2 !== clients.stage2.disposeSeq) return null;

      await yieldToMain();
      if (isStale()) return null;

      state.midiRoll = roll;
      state.timings.stage2Ms = roll.ms;
      recomputeMidiNotes();
      setBatchProgress(0, 0);
      setStatus(
        `Basic Pitch extracted ${state.midiNotes.length} notes from ${label} in ${roll.ms} ms (${state.keyEstimate.label}, ~${state.tempoEstimate.bpm} BPM).`,
        "ok",
      );
      return { ok: true, stem: target, noteCount: state.midiNotes.length, ms: roll.ms };
    } catch (err) {
      if (isStale() || isDisposedError(err)) return null;
      setStatus(`Stage 2 Basic Pitch transcription failed: ${String(err?.message || err)}`, "err");
      return null;
    } finally {
      if (myRun === state.runSeq) {
        state.busy.transcribe = false;
        setBatchProgress(0, 0);
        syncControls();
      }
    }
  }

  // ── Loader & Model Pack Lifecycle ──────────────────────────────────────────

  function scheduleAutoRun() {
    if (state.autoRunTimer) clearTimeout(state.autoRunTimer);
    state.autoRunTimer = setTimeout(async () => {
      state.autoRunTimer = null;
      if (state.packing || state.hasInputError || state.readingFile || anyBusy() || !state.mixLen) {
        return;
      }
      if (state.ready.stage1 && !state.stems) {
        await runDemucsSeparation();
      } else if (state.ready.stage2 && !state.midiRoll && state.stems) {
        await runBasicPitch(state.midiTargetStem || "vocals");
      }
    }, 60);
  }

  function onStageReady(stageId, info) {
    state.ready[stageId] = true;
    state.stageInfo[stageId] = info;
    syncControls();
    if (state.hasInputError || state.readingFile || state.packing) return;
    scheduleAutoRun();
  }

  function formatSiblingReleaseMessage(releasedId) {
    const releaseTimes = { stage1: s1ReleasedAt, stage2: s2ReleasedAt };
    const remaining = Object.entries(STAGE_LABELS)
      .filter(([id]) => {
        if (id === releasedId) return false;
        const snap = loaders[id]?.getSnapshot?.();
        if (snap) {
          return (
            snap.state !== "released" &&
            !snap.isReleased &&
            snap.operation !== "releasing" &&
            snap.operation !== "clearing" &&
            Boolean(snap.isReady) &&
            !(performance.now() - releaseTimes[id] < 2000 && !snap.isReady)
          );
        }
        return Boolean(state.ready[id]);
      })
      .map(([, label]) => label);
    if (!remaining.length) {
      return "All loaded models released from memory. Cached ONNX weights stay on your device.";
    }
    return `${STAGE_LABELS[releasedId]} released from memory. ${
      remaining.join(" & ")
    } remains ready.`;
  }

  function onStageDispose(stageId) {
    const now = performance.now();
    if (stageId === "stage1") s1ReleasedAt = now;
    if (stageId === "stage2") s2ReleasedAt = now;

    state.ready[stageId] = false;
    state.stageInfo[stageId] = null;
    if (anyBusy()) {
      state.runSeq += 1;
      state.busy.separate = false;
      state.busy.transcribe = false;
      setBatchProgress(0, 0);
    }
    if (!state.hasInputError) {
      setStatus(formatSiblingReleaseMessage(stageId));
    }
    renderAll();
  }

  function onStageError(stageId, err) {
    state.ready[stageId] = false;
    if (anyBusy()) {
      state.runSeq += 1;
      state.busy.separate = false;
      state.busy.transcribe = false;
      setBatchProgress(0, 0);
    }
    syncControls();
    setStatus(`${STAGE_LABELS[stageId] || stageId} failed: ${String(err?.message || err)}`, "err");
  }

  loaders.stage1 = createModelLoader({
    mount: $("loader-stage1"),
    group: false,
    label: "Stage 1 · Demucs v4",
    model: {
      modelId: "MrCitron/demucs-v4-onnx",
      runtime: DEMUCS_RUNTIME,
      dtype: DEMUCS_DTYPE,
      sizeMB: DEMUCS_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => clients.stage1.load(onProgress),
    onReady: (info) => onStageReady("stage1", info),
    onError: (err) => onStageError("stage1", err),
    dispose: () => clients.stage1.dispose("Stage 1 Demucs released from memory"),
    onDispose: () => onStageDispose("stage1"),
  });

  loaders.stage2 = createModelLoader({
    mount: $("loader-stage2"),
    group: false,
    label: "Stage 2 · Basic Pitch",
    model: {
      modelId: "spotify/basic-pitch",
      runtime: BASIC_PITCH_RUNTIME,
      dtype: BASIC_PITCH_DTYPE,
      sizeMB: BASIC_PITCH_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => clients.stage2.load(onProgress),
    onReady: (info) => onStageReady("stage2", info),
    onError: (err) => onStageError("stage2", err),
    dispose: () => clients.stage2.dispose("Stage 2 Basic Pitch released from memory"),
    onDispose: () => onStageDispose("stage2"),
  });

  for (const [id, ldr] of Object.entries(loaders)) {
    ldr.subscribe((snap) => {
      state.stageSnap[id] = snap;
      state.ready[id] = Boolean(snap?.isReady);
      syncControls();
    });
  }

  const packMount = document.querySelector("[data-model-pack]");
  if (packMount && typeof createModelPack === "function") {
    packBar = createModelPack({
      mount: packMount,
      loaders: [loaders.stage1, loaders.stage2],
      title: "Local Stem Engine (~303.3 MB · CPU WASM)",
      description:
        "Demucs v4 4-stem splitter (303 MB) and Spotify Basic Pitch MIDI transcriber (0.3 MB) running privately off the main thread.",
      tuckIndividual: true,
    });
    let packTeardownSeen = false;
    packBar.subscribe((packSnap) => {
      const wasPacking = state.packing;
      const isBusy = packSnap.state === "busy";
      if (isBusy) {
        const anyTeardown = Boolean(
          packSnap.loaders?.some((l) => l.operation === "releasing" || l.operation === "clearing"),
        );
        if (anyTeardown) packTeardownSeen = true;
        if (!anyTeardown) {
          const pct = packSnap.progress?.percent;
          if (pct != null && Number.isFinite(pct)) {
            setBatchProgress(Math.max(1, pct), 100);
          } else {
            batchProgress.hidden = false;
            batchProgress.removeAttribute("value");
          }
          if (packSnap.statusText) setStatus(packSnap.statusText);
        }
      }
      state.packing = isBusy;
      syncControls();
      if (wasPacking && !state.packing) {
        setBatchProgress(0, 0);
        const wasTeardown = packTeardownSeen;
        packTeardownSeen = false;
        if (wasTeardown) return;
        const pSnap = packBar?.getSnapshot?.();
        if (pSnap?.state === "ready") {
          queueMicrotask(() => {
            if (!state.packing && !state.hasInputError && !state.readingFile && !anyBusy()) {
              scheduleAutoRun();
            }
          });
        }
      }
    });
  }

  // ── UI Event Bindings ──────────────────────────────────────────────────────

  sampleRow.replaceChildren(
    ...DECK_SAMPLES.map((s) => {
      const btn = el(
        "button",
        {
          type: "button",
          class: "sd-sample-btn",
          "data-sample-id": s.id,
          "aria-pressed": String(s.id === state.sampleId),
        },
        el("strong", { textContent: s.label }),
        el("span", { class: "sd-sample-sub", textContent: s.badge }),
      );
      btn.addEventListener("click", () => {
        void selectSample(s.id);
      });
      return btn;
    }),
  );

  presetGroup.replaceChildren(
    ...MIXER_PRESETS.map((p) => {
      const btn = el("button", {
        type: "button",
        class: "secondary sd-preset-btn",
        "data-preset-id": p.id,
        "aria-pressed": String(p.id === state.activePresetId),
        title: p.description,
        textContent: p.label,
      });
      btn.addEventListener("click", () => {
        applyPresetToMixer(state.mixer, p.id);
        state.activePresetId = p.id;
        applyLiveMixerParams();
        renderChannelStrips();
        drawDeckCanvas();
        syncControls();
      });
      return btn;
    }),
  );

  for (const btn of rateGroup.querySelectorAll("button[data-rate]")) {
    btn.addEventListener("click", () => {
      state.mixer.playbackRate = clampNumber(btn.dataset.rate, 0.5, 1.25, 1);
      applyLiveMixerParams();
      syncControls();
    });
  }

  songOffsetRange.addEventListener("input", () => {
    state.songOffsetSec = clampNumber(
      songOffsetRange.value,
      0,
      Math.max(0, CC_BY_SONG.durationSec - MAX_WINDOW_SEC),
      0,
    );
    syncControls();
  });
  extractWindowBtn.addEventListener("click", () => {
    void selectSample("ccby-chorus", state.songOffsetSec);
  });

  async function waitUntilSettled(target) {
    if (!target || target.getSnapshot?.().state !== "checking") return;
    await new Promise((resolve) => {
      const timer = setTimeout(() => {
        unsub?.();
        resolve();
      }, 3000);
      const unsub = target.subscribe?.((s) => {
        if (s.state !== "checking") {
          clearTimeout(timer);
          unsub?.();
          resolve();
        }
      });
    });
  }

  separateBtn.addEventListener("click", async () => {
    if (state.ready.stage1) {
      void runDemucsSeparation();
      return;
    }
    if (packBar?.triggerPrimaryAction) {
      await waitUntilSettled(packBar);
      if (state.ready.stage1) {
        void runDemucsSeparation();
        return;
      }
      setStatus(
        `Downloading local audio models (~${
          Math.round(TOTAL_PACK_SIZE_MB)
        } MB, cached for offline reuse)…`,
      );
      await packBar.triggerPrimaryAction();
      return;
    }
    if (loaders.stage1?.triggerPrimaryAction) {
      await waitUntilSettled(loaders.stage1);
      await loaders.stage1.triggerPrimaryAction();
    }
  });

  transcribeBtn.addEventListener("click", async () => {
    if (state.ready.stage2) {
      void runBasicPitch(midiStemSelect.value);
      return;
    }
    if (loaders.stage2?.triggerPrimaryAction) {
      await waitUntilSettled(loaders.stage2);
      if (state.ready.stage2) {
        void runBasicPitch(midiStemSelect.value);
        return;
      }
      setStatus(`Downloading Spotify Basic Pitch (~${BASIC_PITCH_SIZE_MB} MB, CPU WASM)…`);
      await loaders.stage2.triggerPrimaryAction();
      if (state.ready.stage2 && !anyBusy()) {
        void runBasicPitch(midiStemSelect.value);
      }
    }
  });
  midiStemSelect.addEventListener("change", () => {
    state.midiTargetStem = midiStemSelect.value;
  });
  auditionMidiBtn.addEventListener("click", () => void auditionExtractedMidi());

  playDeckBtn.addEventListener("click", () => {
    if (state.playing) stopDeckPlayback({ resetToLoopStart: false });
    else void startDeckPlayback(state.playheadSec);
  });
  stopDeckBtn.addEventListener("click", () => stopDeckPlayback({ resetToLoopStart: true }));
  loopAbToggle.addEventListener("change", () => {
    state.loopEnabled = Boolean(loopAbToggle.checked);
    if (state.playing) {
      void startDeckPlayback(state.loopEnabled ? state.loopStartSec : state.playheadSec);
    } else {
      drawDeckCanvas();
      syncControls();
    }
  });
  clearLoopBtn.addEventListener("click", () => {
    state.loopStartSec = 0;
    state.loopEndSec = state.durationSec;
    state.loopEnabled = false;
    loopAbToggle.checked = false;
    if (state.playing) void startDeckPlayback(state.playheadSec);
    drawDeckCanvas();
    syncControls();
  });

  eqLowRange.addEventListener("input", () => {
    state.mixer.eqLowDb = clampNumber(eqLowRange.value, -12, 12, 0);
    applyLiveMixerParams();
    syncControls();
  });
  eqMidRange.addEventListener("input", () => {
    state.mixer.eqMidDb = clampNumber(eqMidRange.value, -12, 12, 0);
    applyLiveMixerParams();
    syncControls();
  });
  eqHighRange.addEventListener("input", () => {
    state.mixer.eqHighDb = clampNumber(eqHighRange.value, -12, 12, 0);
    applyLiveMixerParams();
    syncControls();
  });
  masterGainRange.addEventListener("input", () => {
    state.mixer.masterGain = clampNumber(masterGainRange.value, 0, 1.5, 1);
    applyLiveMixerParams();
    syncControls();
  });

  bounceMixBtn.addEventListener("click", async () => {
    if (!state.mixLen) return;
    setStatus("Rendering custom stem mixdown via OfflineAudioContext…");
    try {
      const wav = await renderOfflineBounceWav();
      if (!wav) return;
      if (bouncePreviewUrl) revokeUrl(bouncePreviewUrl);
      bouncePreviewUrl = URL.createObjectURL(new Blob([wav], { type: "audio/wav" }));
      pendingBlobUrls.add(bouncePreviewUrl);
      bouncePreviewPlayer.src = bouncePreviewUrl;
      triggerBlobDownload("stem-deck-custom-mix.wav", wav, "audio/wav");
      setStatus("Rendered and downloaded custom 4-stem WAV mixdown.", "ok");
    } catch (err) {
      setStatus(`Offline mixdown failed: ${String(err?.message || err)}`, "err");
    }
  });

  noteThreshRange.addEventListener("input", () => {
    state.noteThresh = clampNumber(noteThreshRange.value, 0.15, 0.70, 0.24);
    recomputeMidiNotes();
  });
  onsetThreshRange.addEventListener("input", () => {
    state.onsetThresh = clampNumber(onsetThreshRange.value, 0.20, 0.80, 0.36);
    recomputeMidiNotes();
  });
  quantizeSelect.addEventListener("change", () => {
    state.quantizeGrid = quantizeSelect.value;
    recomputeMidiNotes();
  });

  // Canvas pointer scrubbing & A-B loop selection
  let brushing = false;
  let brushAnchorSec = 0;

  function clientXToTime(clientX) {
    const rect = deckCanvas.getBoundingClientRect();
    const geom = computeDeckGeometry(rect.width || 680, rect.height || 320);
    const ratio = clampNumber(
      (clientX - rect.left - geom.plotX) / Math.max(1, geom.plotW),
      0,
      1,
      0,
    );
    return ratio * state.durationSec;
  }

  deckCanvas.addEventListener("pointerdown", (e) => {
    if (!state.durationSec || state.hasInputError) return;
    brushing = true;
    brushAnchorSec = clientXToTime(e.clientX);
    state.playheadSec = brushAnchorSec;
    deckCanvas.setPointerCapture?.(e.pointerId);
    drawDeckCanvas();
    drawPianoRollCanvas();
    syncControls();
  });
  deckCanvas.addEventListener("pointermove", (e) => {
    if (!brushing) return;
    const cur = clientXToTime(e.clientX);
    if (Math.abs(cur - brushAnchorSec) >= 0.15) {
      state.loopStartSec = Math.min(brushAnchorSec, cur);
      state.loopEndSec = Math.max(brushAnchorSec, cur);
      state.loopEnabled = true;
      loopAbToggle.checked = true;
    }
    state.playheadSec = cur;
    drawDeckCanvas();
    drawPianoRollCanvas();
    syncControls();
  });
  const endBrush = () => {
    if (brushing && state.playing && state.loopEnabled) {
      void startDeckPlayback(state.loopStartSec);
    }
    brushing = false;
  };
  deckCanvas.addEventListener("pointerup", endBrush);
  deckCanvas.addEventListener("pointercancel", endBrush);

  deckCanvas.addEventListener("keydown", (e) => {
    if (!state.durationSec || state.hasInputError) return;
    if (e.key === " ") {
      e.preventDefault();
      playDeckBtn.click();
    } else if (e.key === "ArrowLeft") {
      e.preventDefault();
      state.playheadSec = clampNumber(state.playheadSec - 0.5, 0, state.durationSec, 0);
      drawDeckCanvas();
      drawPianoRollCanvas();
      syncControls();
    } else if (e.key === "ArrowRight") {
      e.preventDefault();
      state.playheadSec = clampNumber(state.playheadSec + 0.5, 0, state.durationSec, 0);
      drawDeckCanvas();
      drawPianoRollCanvas();
      syncControls();
    }
  });

  // Mic capture
  micBtn.addEventListener("click", async () => {
    if (micGuard.active) {
      micGuard.stop();
      return;
    }
    try {
      clearInputError(state);
      stopDeckPlayback({ resetToLoopStart: true });
      setStatus("Requesting microphone access (runs 100% locally)…");
      await micGuard.start({
        onStateChange: syncControls,
        onComplete: async (blob) => {
          if (state.pageUnloading) return;
          if (!blob || blob.size === 0) {
            setStatus("Microphone stopped with no recorded audio.", "err");
            return;
          }
          await handleIncomingFiles([
            new File([blob], `mic-capture-${Date.now()}.webm`, { type: blob.type || "audio/webm" }),
          ]);
        },
      });
      if (micGuard.recording) {
        setStatus("Recording microphone (up to 8s) — click Stop Mic when ready to split stems.");
      }
    } catch (err) {
      const msg = err?.name === "NotAllowedError"
        ? "Microphone permission denied. Use a bundled sample or upload a local audio file."
        : err?.name === "NotFoundError"
        ? "No microphone detected. Use a bundled sample or upload a local audio file."
        : `Microphone capture failed: ${String(err?.message || err)}`;
      setStatus(msg, "err");
      syncControls();
    }
  });

  // File upload, drag-drop (NO stopPropagation; capture-level cleanup), paste, launchQueue
  let dragDepth = 0;
  function clearDropHover() {
    dragDepth = 0;
    delete workspaceFrame.dataset.dropHover;
  }

  audioFileInput.addEventListener("change", () => {
    clearDropHover();
    const files = Array.from(audioFileInput.files || []);
    audioFileInput.value = "";
    if (files.length) void handleIncomingFiles(files);
  });

  window.addEventListener("dragenter", (e) => {
    if (!e.dataTransfer?.types?.includes?.("Files")) return;
    dragDepth += 1;
    workspaceFrame.dataset.dropHover = "true";
  });
  window.addEventListener("dragover", (e) => {
    if (!e.dataTransfer?.types?.includes?.("Files")) return;
    e.preventDefault();
    workspaceFrame.dataset.dropHover = "true";
  });
  window.addEventListener("dragleave", () => {
    dragDepth = Math.max(0, dragDepth - 1);
    if (dragDepth === 0) delete workspaceFrame.dataset.dropHover;
  });
  window.addEventListener("dragend", clearDropHover, { capture: true });
  window.addEventListener("drop", clearDropHover, { capture: true });
  window.addEventListener("drop", (e) => {
    clearDropHover();
    if (state.readingFile) return;
    const files = e.dataTransfer?.files;
    if (!files || !files.length) return;
    e.preventDefault();
    void handleIncomingFiles(files);
  });

  window.addEventListener("paste", (e) => {
    if (e.defaultPrevented || state.readingFile) return;
    const directFiles = Array.from(e.clipboardData?.files || []).filter(Boolean);
    const itemFiles = directFiles.length ? directFiles : Array.from(e.clipboardData?.items || [])
      .filter((it) => it.kind === "file")
      .map((it) => it.getAsFile?.())
      .filter(Boolean);
    if (itemFiles.length > 0) {
      e.preventDefault();
      void handleIncomingFiles(itemFiles);
    }
  });

  if (typeof window !== "undefined" && window.launchQueue?.setConsumer) {
    window.launchQueue.setConsumer(async (launchParams) => {
      const handles = Array.from(launchParams?.files || []);
      if (!handles.length) return;
      try {
        const files = await Promise.all(handles.map((h) => h.getFile()));
        await handleIncomingFiles(files);
      } catch (err) {
        handleInputError(err);
      }
    });
  }

  // Exports
  function buildExport(kind) {
    if (state.hasInputError || state.readingFile || !state.mixLen) return null;
    if (kind === "csv") {
      return {
        filename: `stem-deck-${state.midiTargetStem}-notes.csv`,
        mime: "text/csv;charset=utf-8",
        content: formatNotesCsv(state.midiNotes, { stem: state.midiTargetStem }),
      };
    }
    return {
      filename: "stem-deck-session.json",
      mime: "application/json;charset=utf-8",
      content: formatStemDeckJson({
        sourceTitle: state.sourceTitle,
        sampleId: state.sampleId,
        offsetSec: state.songOffsetSec,
        durationSec: state.durationSec,
        mixerState: state.mixer,
        analytics: state.analytics,
        transcribedStem: state.midiTargetStem,
        midiNotes: state.midiNotes,
        keyEstimate: state.keyEstimate,
        tempoEstimate: state.tempoEstimate,
        timings: state.timings,
      }),
    };
  }

  dlMidBtn.addEventListener("click", () => {
    if (!state.midiNotes.length) return;
    const smf = encodeSmfType0Midi(state.midiNotes, {
      bpm: state.tempoEstimate.bpm,
      trackName: `Stem Deck - ${state.midiTargetStem}`,
    });
    triggerBlobDownload(`stem-deck-${state.midiTargetStem}.mid`, smf.bytes, "audio/midi");
    setStatus(
      `Downloaded Standard MIDI File (${smf.noteCount} notes, ${smf.bytes.byteLength} bytes).`,
      "ok",
    );
  });
  dlCsvBtn.addEventListener("click", () => {
    const exp = buildExport("csv");
    if (exp) triggerBlobDownload(exp.filename, exp.content, exp.mime);
  });
  dlJsonBtn.addEventListener("click", () => {
    const exp = buildExport("json");
    if (exp) triggerBlobDownload(exp.filename, exp.content, exp.mime);
  });
  copyCsvBtn.addEventListener("click", async () => {
    const exp = buildExport("csv");
    if (!exp) return;
    try {
      if (!navigator.clipboard?.writeText) {
        throw new Error("Clipboard API unavailable in this browser context.");
      }
      await navigator.clipboard.writeText(exp.content);
      setStatus("Copied OWASP-safe MIDI note CSV to clipboard.", "ok");
    } catch (err) {
      setStatus(`Clipboard copy failed: ${String(err?.message || err)}`, "err");
    }
  });

  const resizeObserver = typeof ResizeObserver === "function"
    ? new ResizeObserver(() => {
      drawDeckCanvas();
      drawPianoRollCanvas();
    })
    : null;
  resizeObserver?.observe(deckCanvas);
  resizeObserver?.observe(pianoRollCanvas);
  const darkMq = globalThis.matchMedia?.("(prefers-color-scheme: dark)");
  darkMq?.addEventListener?.("change", () => {
    drawDeckCanvas();
    drawPianoRollCanvas();
  });

  const webMcp = registerStemDeckWebMcpTools({
    getSnapshot: () => ({
      sourceTitle: state.sourceTitle,
      sampleId: state.sampleId,
      offsetSec: state.songOffsetSec,
      durationSec: state.durationSec,
      ready: { ...state.ready },
      mixer: state.mixer,
      analytics: state.analytics,
      midiTargetStem: state.midiTargetStem,
      noteCount: state.midiNotes.length,
      keyEstimate: state.keyEstimate,
      tempoEstimate: state.tempoEstimate,
    }),
    applyPreset: (id) => {
      const p = applyPresetToMixer(state.mixer, id);
      state.activePresetId = p.id;
      applyLiveMixerParams();
      renderChannelStrips();
      drawDeckCanvas();
      syncControls();
      return { ok: true, presetId: p.id };
    },
    setStemChannel: ({ stem, gain, pan, mute, solo } = {}) => {
      const ch = state.mixer.channels[stem];
      if (!ch) return { ok: false, error: `Unknown stem: ${stem}` };
      if (gain !== undefined) ch.gain = clampNumber(gain, 0, 1.5, ch.gain);
      if (pan !== undefined) ch.pan = clampNumber(pan, -1, 1, ch.pan);
      if (mute !== undefined) ch.mute = Boolean(mute);
      if (solo !== undefined) ch.solo = Boolean(solo);
      state.activePresetId = "custom";
      applyLiveMixerParams();
      renderChannelStrips();
      drawDeckCanvas();
      syncControls();
      return { ok: true, stem, channel: { ...ch } };
    },
    transcribeStem: (stem) => runBasicPitch(stem),
    buildExport: (kind) => buildExport(kind),
  });

  window.addEventListener("pagehide", () => {
    state.pageUnloading = true;
    if (state.autoRunTimer) clearTimeout(state.autoRunTimer);
    stopDeckPlayback({ resetToLoopStart: false });
    stopSynthAudition();
    micGuard.abort({ unloaded: true });
    webMcp.cleanup();
    resizeObserver?.disconnect();
    if (audioCtx) {
      try {
        void audioCtx.close();
      } catch {
        // Ignore close error.
      }
      audioCtx = null;
    }
    if (bouncePreviewUrl) revokeUrl(bouncePreviewUrl);
    for (const url of [...pendingBlobUrls]) revokeUrl(url);
    clients.stage1.dispose("Page unloading");
    clients.stage2.dispose("Page unloading");
  });

  // Boot default sample ("The CC BY Song" Chorus 15.5-23.3s)
  renderChannelStrips();
  renderMidiTable();
  void selectSample(DECK_SAMPLES[0].id);

  return {
    state,
    clients,
    loaders,
    packBar,
    micGuard,
    selectSample,
    handleIncomingFiles,
    runDemucsSeparation,
    runBasicPitch,
    buildExport,
  };
}
