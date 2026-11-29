// Sound Lab Studio Controller (/showcases/sound-lab/, standalone PWA: foley.webai.show)
// Chains 3 real sibling audio Web Workers strictly off the main thread in Tier-1 CPU WASM:
//   Stage 1 · GTCRN Speech Denoiser & Residual Separator: ../../models/gtcrn-speech-enhancement/worker.js
//   Stage 2 · Silero VAD v5 Activity Regions:             ../../models/silero-vad/worker.js
//   Stage 3 · Zero-Shot LAION CLAP Event Tagger:          ../../models/clap-zero-shot-audio/worker.js
//
// Zero DOM access at module top level so Node unit tests can import WORKER_URLS, StageWorkerClient,
// isDisposedError, createMicGuard, clearInputError, computeTimelineGeometry, and
// registerSoundLabWebMcpTools cleanly.

import {
  buildTimelineSlices,
  clampNumber,
  clampSelectionRange,
  computeAcousticProfile,
  computeStemSeparation,
  computeStftSpectrogram,
  computeWaveformEnvelope,
  DEFAULT_CLAP_TAGS,
  DEFAULT_SLICE_HOP_SEC,
  DEFAULT_SLICE_WINDOW_SEC,
  DEFAULT_VAD_THRESHOLD,
  deriveVadRegions,
  encodeWav16BitMono,
  formatAudacityLabelTrack,
  formatCueLedgerCsv,
  formatEventSrt,
  formatSoundLabJson,
  formatTimeSec,
  getPresetById,
  MAX_DURATION_SEC,
  MAX_TAGS,
  MAX_UPLOAD_BYTES,
  MIN_TAGS,
  normalizeEventTags,
  rankClapScores,
  resampleLinear,
  sliceAudioForWindow,
  SOUND_PRESETS,
  speechOverlapRatio,
  STAGE1_DTYPE,
  STAGE1_RATE,
  STAGE1_REPO,
  STAGE1_RUNTIME,
  STAGE1_SIZE_MB,
  STAGE2_DTYPE,
  STAGE2_RATE,
  STAGE2_REPO,
  STAGE2_RUNTIME,
  STAGE2_SIZE_MB,
  STAGE3_DTYPE,
  STAGE3_RATE,
  STAGE3_REPO,
  STAGE3_RUNTIME,
  STAGE3_SIZE_MB,
  synthesizeSceneAudio,
  TAG_VOCAB_PRESETS,
  TOTAL_PACK_SIZE_MB,
} from "./sound-core.mjs";

export const WORKER_URLS = Object.freeze({
  stage1: new URL("../../models/gtcrn-speech-enhancement/worker.js", import.meta.url),
  stage2: new URL("../../models/silero-vad/worker.js", import.meta.url),
  stage3: new URL("../../models/clap-zero-shot-audio/worker.js", import.meta.url),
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
    buildLoadMessage = () => ({ type: "load" }),
    isInferenceProgress = () => false,
  }) {
    this.label = label;
    this.workerUrl = workerUrl;
    this._workerFactory = workerFactory;
    this._resultTypes = new Set(resultTypes);
    this._supportsDispose = Boolean(supportsDispose);
    this._buildLoadMessage = buildLoadMessage;
    this._isInferenceProgress = isInferenceProgress;

    this.worker = null;
    this.ready = false;
    this.readyInfo = null;
    this.disposeSeq = 0;
    this.onProgress = null;
    this.onInferenceProgress = null;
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
      if (this._isInferenceProgress(msg.p)) {
        this.onInferenceProgress?.(msg.p);
      } else if (this._loading) {
        this.onProgress?.(msg.p);
      }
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
      } else if (!this.ready || this._loadWaiters.length > 0) {
        this.disposeSeq += 1;
        this._teardown(worker, err, { sendDispose: false });
      } else if (this._inFlight != null && this._pending.has(this._inFlight)) {
        const job = this._pending.get(this._inFlight);
        this._pending.delete(this._inFlight);
        this._inFlight = null;
        job.reject(err);
        this._pumpQueue();
      } else {
        const firstKey = this._pending.keys().next().value;
        if (firstKey != null) {
          const job = this._pending.get(firstKey);
          this._pending.delete(firstKey);
          this._inFlight = null;
          job.reject(err);
          this._pumpQueue();
        }
      }
    }
  }

  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) {
      return Promise.resolve(this.readyInfo || { device: "wasm" });
    }
    const worker = this._ensureWorker();
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (this._loadWaiters.length === 1 && !this._loading) {
        this._loading = true;
        try {
          worker.postMessage(this._buildLoadMessage());
        } catch (err) {
          this.disposeSeq += 1;
          this._teardown(worker, err instanceof Error ? err : new Error(String(err)), {
            sendDispose: false,
          });
        }
      }
    });
  }

  request(type, payload = {}, transfer = []) {
    if (!this.worker || !this.ready) {
      return Promise.reject(makeDisposedError(`${this.label} is not initialised yet.`));
    }
    const worker = this.worker;
    const id = ++this._id;
    const msg = { ...payload, type, id };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, worker, payload: msg, transfer, resolve, reject });
      this._pumpQueue();
    });
  }

  dispose(reason = "Model released from memory") {
    this.disposeSeq += 1;
    const w = this.worker;
    this._teardown(w, makeDisposedError(reason), { sendDispose: this._supportsDispose });
  }
}

// ── Lifecycle-Safe Microphone Guard (startGen + Track Stop + pagehide) ──────

function stopMediaStreamTracks(stream) {
  if (!stream || typeof stream.getTracks !== "function") return;
  for (const track of stream.getTracks()) {
    try {
      track.stop?.();
    } catch {
      // Ignore already-stopped track errors.
    }
  }
}

export function createMicGuard({
  getUserMedia = null,
  MediaRecorderCtor = null,
  maxDurationSec = 15,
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
  let chunks = [];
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
        chunks = localChunks;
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
      chunks = [];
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

// ── Canvas Geometry Helper ───────────────────────────────────────────────────

export function computeTimelineGeometry(cssWidth, cssHeight = 312) {
  const w = Math.max(280, Number(cssWidth) || 680);
  const h = Math.max(240, Number(cssHeight) || 312);
  const compact = w < 520;
  const padL = compact ? 8 : 10;
  const padR = compact ? 8 : 10;
  const gutterW = compact ? 54 : 68;
  const plotX = padL + gutterW;
  const plotW = Math.max(120, w - plotX - padR);
  const rulerY = 6;
  const rulerH = 22;
  const specY = rulerY + rulerH + 6;
  const specH = compact ? 88 : 102;
  const waveY = specY + specH + 8;
  const waveH = compact ? 74 : 84;
  const vadY = waveY + waveH + 8;
  const vadH = compact ? 36 : 42;
  const eventsY = vadY + vadH + 6;
  const eventsH = Math.max(26, h - eventsY - 6);
  return {
    cssW: w,
    cssH: h,
    compact,
    padL,
    padR,
    gutterW,
    plotX,
    plotW,
    rulerY,
    rulerH,
    specY,
    specH,
    waveY,
    waveH,
    vadY,
    vadH,
    eventsY,
    eventsH,
  };
}

// ── WebMCP Progressive Registration (2-Arg registerTool + AbortController) ───

export function registerSoundLabWebMcpTools(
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
      name: "sound_lab_get_snapshot",
      description:
        "Return the current Sound Lab source metadata, GTCRN speech-noise profile, Silero VAD activity regions, active CLAP zero-shot tags, and timeline events.",
      inputSchema: { type: "object", properties: {} },
      annotations: { readOnlyHint: true },
      execute: async () => api.getSnapshot(),
    },
    {
      name: "sound_lab_select_preset",
      description:
        "Load one of the 4 procedural acoustic testbed scenes (desk-keystrokes, street-siren, cafe-chatter, studio-chime).",
      inputSchema: {
        type: "object",
        properties: {
          presetId: {
            type: "string",
            enum: ["desk-keystrokes", "street-siren", "cafe-chatter", "studio-chime"],
          },
        },
        required: ["presetId"],
      },
      execute: async ({ presetId } = {}) => api.selectPreset(presetId),
    },
    {
      name: "sound_lab_set_tags",
      description:
        "Replace the active zero-shot CLAP sound-event candidate vocabulary (2-12 tags).",
      inputSchema: {
        type: "object",
        properties: {
          tags: { type: "array", items: { type: "string" } },
        },
        required: ["tags"],
      },
      execute: async ({ tags } = {}) => api.setTags(tags),
    },
    {
      name: "sound_lab_analyze_selection",
      description:
        "Run Stage 3 CLAP zero-shot classification on the selected timeline window [startSec, endSec] across Original Mix, Isolated Speech, and Residual Foley stems.",
      inputSchema: {
        type: "object",
        properties: {
          startSec: { type: "number" },
          endSec: { type: "number" },
        },
      },
      execute: async ({ startSec, endSec } = {}) => api.analyzeSelection(startSec, endSec),
    },
    {
      name: "sound_lab_export",
      description:
        "Build a local export from Sound Lab: OWASP formula-safe Cue Ledger (.csv), Audacity/Reaper Label Track (.txt), Event Captions (.srt), or Telemetry Snapshot (.json).",
      inputSchema: {
        type: "object",
        properties: {
          kind: { type: "string", enum: ["csv", "txt", "srt", "json"] },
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

// ── DOM, Design Tokens & Blob URL Helpers ────────────────────────────────────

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

const MAGMA_STOPS = [
  [12, 10, 26],
  [54, 24, 102],
  [118, 38, 128],
  [184, 58, 98],
  [230, 112, 46],
  [250, 186, 56],
  [252, 246, 188],
];

function magmaRgb(t) {
  const x = clampNumber(t, 0, 1, 0) * (MAGMA_STOPS.length - 1);
  const i = Math.floor(x);
  const frac = x - i;
  const a = MAGMA_STOPS[i];
  const b = MAGMA_STOPS[Math.min(i + 1, MAGMA_STOPS.length - 1)];
  return [
    Math.round(a[0] + (b[0] - a[0]) * frac),
    Math.round(a[1] + (b[1] - a[1]) * frac),
    Math.round(a[2] + (b[2] - a[2]) * frac),
  ];
}

// ── Main Studio Initialiser ──────────────────────────────────────────────────

export function initSoundLab({ createModelLoader, createModelPack, initStudioBar = null }) {
  const $ = (id) => document.getElementById(id);

  const shell = initStudioBar ? initStudioBar() : { isStandalone: false };
  if (shell?.isStandalone) {
    const back = $("studioBack");
    if (back) back.href = "https://webai.show/showcases/";
  }

  const presetRow = $("presetRow");
  const audioFileInput = $("audioFileInput");
  const micBtn = $("micBtn");
  const workspaceFrame = $("workspaceFrame");
  const statusEl = $("labStatus");
  const batchProgressEl = $("batchProgress");
  const sourceMetaPill = $("sourceMetaPill");

  const separateBtn = $("separateBtn");
  const analyzeSelectionBtn = $("analyzeSelectionBtn");
  const sweepBtn = $("sweepBtn");
  const cancelBtn = $("cancelBtn");
  const vadThresholdDial = $("vadThresholdDial");
  const vadThresholdPill = $("vadThresholdPill");

  const diagSourceEl = $("diagSource");
  const diagDenoiseEl = $("diagDenoise");
  const diagVadEl = $("diagVad");
  const diagResidualEl = $("diagResidual");
  const diagTimingEl = $("diagTiming");
  const meterFloorVal = $("meterFloorVal");
  const meterSpeechVal = $("meterSpeechVal");
  const meterFoleyVal = $("meterFoleyVal");
  const stageBeacon = $("stageBeacon");
  const stageBeaconText = $("stageBeaconText");

  const timelineCanvas = $("timelineCanvas");
  const timelineCtx = timelineCanvas.getContext("2d");
  const selectionRangePill = $("selectionRangePill");
  const selectFullBtn = $("selectFullBtn");

  const stemBtns = {
    mix: $("stemMixBtn"),
    speech: $("stemSpeechBtn"),
    residual: $("stemResidualBtn"),
  };
  const playAuditionBtn = $("playAuditionBtn");
  const stopAuditionBtn = $("stopAuditionBtn");
  const muteToggleBtn = $("muteToggleBtn");
  const loopSelectionToggle = $("loopSelectionToggle");
  const stemAudioPlayer = $("stemAudioPlayer");
  const playheadReadout = $("playheadReadout");

  const dlMixWavBtn = $("dlMixWavBtn");
  const dlSpeechWavBtn = $("dlSpeechWavBtn");
  const dlResidualWavBtn = $("dlResidualWavBtn");
  const profileBody = $("profileBody");

  const tagPresetRow = $("tagPresetRow");
  const tagAddForm = $("tagAddForm");
  const tagInput = $("tagInput");
  const tagChipsEl = $("tagChips");
  const compareStemsBtn = $("compareStemsBtn");
  const selectionSummaryPill = $("selectionSummaryPill");
  const clapBarsEl = $("clapBars");
  const stemCompareGrid = $("stemCompareGrid");
  const ledgerSummaryPill = $("ledgerSummaryPill");
  const cueLedgerBody = $("cueLedgerBody");

  const copyLedgerBtn = $("copyLedgerBtn");
  const exportCsvBtn = $("exportCsvBtn");
  const exportTxtBtn = $("exportTxtBtn");
  const exportSrtBtn = $("exportSrtBtn");
  const exportJsonBtn = $("exportJsonBtn");

  const clients = {
    stage1: new StageWorkerClient({
      label: "Stage 1 · GTCRN Speech Separator",
      workerUrl: WORKER_URLS.stage1,
      resultTypes: ["result"],
      supportsDispose: false,
      isInferenceProgress: (p) => p?.status === "enhance",
    }),
    stage2: new StageWorkerClient({
      label: "Stage 2 · Silero VAD v5",
      workerUrl: WORKER_URLS.stage2,
      resultTypes: ["result"],
      supportsDispose: false,
    }),
    stage3: new StageWorkerClient({
      label: "Stage 3 · CLAP Zero-Shot Audio",
      workerUrl: WORKER_URLS.stage3,
      resultTypes: ["result"],
      supportsDispose: false,
      buildLoadMessage: () => ({ type: "load", device: "wasm" }),
    }),
  };

  const STAGE_LABELS = {
    stage1: "GTCRN Speech Separator",
    stage2: "Silero VAD v5",
    stage3: "CLAP Zero-Shot Audio",
  };

  let s1ReleasedAt = -Infinity;
  let s2ReleasedAt = -Infinity;
  let s3ReleasedAt = -Infinity;

  const micGuard = createMicGuard({ maxDurationSec: 15 });
  const loaders = {};
  let packBar = null;

  const pendingBlobUrls = new Set();
  const stemWavUrls = { mix: null, speech: null, residual: null };

  let sharedAudioCtx = null;
  function getAudioContext() {
    if (!sharedAudioCtx) {
      const AC = globalThis.AudioContext || globalThis.webkitAudioContext;
      sharedAudioCtx = new AC();
    }
    if (sharedAudioCtx.state === "suspended") {
      sharedAudioCtx.resume().catch(() => {});
    }
    return sharedAudioCtx;
  }

  const state = {
    presetId: SOUND_PRESETS[0].id,
    sourceTitle: SOUND_PRESETS[0].label,
    isUpload: false,
    durationSec: 0,
    mix48k: new Float32Array(0),
    mix16k: new Float32Array(0),
    speechRef16k: null,
    speech16k: null,
    residual16k: null,
    speech48k: null,
    residual48k: null,

    activeStem: "mix", // "mix" | "speech" | "residual"
    auditionMuted: true, // Mute-by-default A/B/C audition
    loopSelection: false,
    playheadSec: 0,
    playing: false,
    playSource: null,
    playStartOffset: 0,
    playStartCtxTime: 0,
    playEndSec: 0,
    playRaf: null,

    selStartSec: 0,
    selEndSec: 2.5,
    vadThreshold: DEFAULT_VAD_THRESHOLD,
    vadProbs: null,
    vadFrameSec: 512 / STAGE2_RATE,
    vadSummary: null,
    acousticProfile: null,

    envelopes: { mix: null, speech: null, residual: null },
    spectrograms: { mix: null, speech: null, residual: null },

    tags: [...DEFAULT_CLAP_TAGS],
    selectionResult: null,
    stemComparisons: null,
    timelineEvents: [],

    hasInputError: false,
    inputErrorMsg: null,
    readingFile: false,

    uploadSeq: 0,
    runSeq: 0,
    sourceVersion: 0,
    busy: { separate: false, sweep: false, selection: false },
    ready: { stage1: false, stage2: false, stage3: false },
    stageSnap: { stage1: null, stage2: null, stage3: null },
    stageInfo: { stage1: null, stage2: null, stage3: null },
    timings: { stage1Ms: null, stage2Ms: null, stage3Ms: null },
    packing: false,
    autoRunTimer: null,
    pageUnloading: false,
  };

  clients.stage1.onInferenceProgress = (p) => {
    if (state.busy.separate && Number.isFinite(p?.progress)) {
      setBatchProgress(Math.round(p.progress), 100);
    }
  };

  function anyBusy() {
    return state.busy.separate || state.busy.sweep || state.busy.selection;
  }

  function setStatus(text, tone = "neutral") {
    if (state.hasInputError && tone !== "err") {
      statusEl.textContent = state.inputErrorMsg || "Unable to decode audio input.";
      statusEl.classList.toggle("ok", false);
      statusEl.classList.toggle("err", true);
      return;
    }
    statusEl.textContent = text;
    statusEl.classList.toggle("ok", tone === "ok");
    statusEl.classList.toggle("err", tone === "err");
  }

  function setBatchProgress(done, total) {
    if (!total || done >= total) {
      batchProgressEl.hidden = true;
      batchProgressEl.value = 0;
      batchProgressEl.max = 100;
      return;
    }
    batchProgressEl.hidden = false;
    batchProgressEl.max = total;
    batchProgressEl.value = done;
  }

  function revokeUrl(url) {
    if (!url) return;
    try {
      URL.revokeObjectURL(url);
    } catch {
      // Ignore revoke failures.
    }
    pendingBlobUrls.delete(url);
  }

  function revokeStemUrls() {
    for (const key of Object.keys(stemWavUrls)) {
      revokeUrl(stemWavUrls[key]);
      stemWavUrls[key] = null;
    }
  }

  function triggerBlobDownload(filename, content, mimeType) {
    const blob = content instanceof Blob ? content : new Blob([content], { type: mimeType });
    const url = URL.createObjectURL(blob);
    pendingBlobUrls.add(url);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    a.rel = "noopener";
    document.body.append(a);
    a.click();
    a.remove();
    setTimeout(() => revokeUrl(url), 60_000);
  }

  function activeAuditionPcm48k() {
    if (state.activeStem === "speech" && state.speech48k?.length) return state.speech48k;
    if (state.activeStem === "residual" && state.residual48k?.length) return state.residual48k;
    return state.mix48k;
  }

  function activeAuditionPcm16k() {
    if (state.activeStem === "speech" && state.speech16k?.length) return state.speech16k;
    if (state.activeStem === "residual" && state.residual16k?.length) return state.residual16k;
    return state.mix16k;
  }

  function syncStemAudioElement() {
    let url = stemWavUrls[state.activeStem];
    if (!url) {
      const pcm = activeAuditionPcm16k();
      if (pcm?.length) {
        const wav = encodeWav16BitMono(pcm, STAGE1_RATE);
        url = URL.createObjectURL(new Blob([wav], { type: "audio/wav" }));
        pendingBlobUrls.add(url);
        stemWavUrls[state.activeStem] = url;
      }
    }
    if (url && stemAudioPlayer.dataset.stemKey !== `${state.sourceVersion}:${state.activeStem}`) {
      stemAudioPlayer.pause();
      stemAudioPlayer.src = url;
      stemAudioPlayer.dataset.stemKey = `${state.sourceVersion}:${state.activeStem}`;
    }
    stemAudioPlayer.muted = state.auditionMuted;
  }

  function stopAudition({ resetToStart = false } = {}) {
    if (state.playSource) {
      try {
        state.playSource.onended = null;
        state.playSource.stop();
        state.playSource.disconnect();
      } catch {
        // Already stopped.
      }
      state.playSource = null;
    }
    if (state.playing && sharedAudioCtx) {
      const elapsed = Math.max(0, sharedAudioCtx.currentTime - state.playStartCtxTime);
      state.playheadSec = clampNumber(
        state.playStartOffset + elapsed,
        0,
        state.durationSec,
        state.selStartSec,
      );
    }
    if (resetToStart) {
      state.playheadSec = state.selStartSec;
    }
    state.playing = false;
    if (state.playRaf !== null) {
      cancelAnimationFrame(state.playRaf);
      state.playRaf = null;
    }
    syncControls();
    drawTimeline();
  }

  function startAudition({ fromSec = state.selStartSec, unmute = true } = {}) {
    const pcm = activeAuditionPcm48k();
    if (!pcm?.length || state.hasInputError) return;
    stopAudition({ resetToStart: false });
    if (unmute) {
      state.auditionMuted = false;
      stemAudioPlayer.muted = false;
    }
    if (state.auditionMuted) {
      setStatus("Audition is muted — click Unmute or Play Audition to hear the active stem.");
      syncControls();
      return;
    }

    const ctx = getAudioContext();
    const selLo = clampNumber(state.selStartSec, 0, state.durationSec, 0);
    const selHi = clampNumber(state.selEndSec, selLo + 0.1, state.durationSec, state.durationSec);
    const startAt = state.loopSelection
      ? clampNumber(fromSec, selLo, Math.max(selLo, selHi - 0.05), selLo)
      : clampNumber(fromSec, 0, Math.max(0, state.durationSec - 0.05), 0);
    const stopAt = state.loopSelection ? selHi : state.durationSec;

    const buf = ctx.createBuffer(1, pcm.length, STAGE3_RATE);
    buf.getChannelData(0).set(pcm);
    const src = ctx.createBufferSource();
    src.buffer = buf;
    if (state.loopSelection) {
      src.loop = true;
      src.loopStart = selLo;
      src.loopEnd = selHi;
    }
    src.connect(ctx.destination);

    state.playSource = src;
    state.playStartOffset = startAt;
    state.playStartCtxTime = ctx.currentTime;
    state.playEndSec = stopAt;
    state.playheadSec = startAt;
    state.playing = true;

    src.onended = () => {
      if (state.playSource === src) {
        state.playSource = null;
        state.playing = false;
        state.playheadSec = state.selStartSec;
        if (state.playRaf !== null) {
          cancelAnimationFrame(state.playRaf);
          state.playRaf = null;
        }
        syncControls();
        drawTimeline();
      }
    };

    if (state.loopSelection) {
      src.start(0, startAt);
    } else {
      src.start(0, startAt, Math.max(0.05, stopAt - startAt));
    }
    syncControls();

    const tick = () => {
      if (!state.playing || !sharedAudioCtx) {
        state.playRaf = null;
        return;
      }
      const elapsed = Math.max(0, sharedAudioCtx.currentTime - state.playStartCtxTime);
      if (state.loopSelection) {
        const span = Math.max(0.1, selHi - selLo);
        state.playheadSec = selLo + ((state.playStartOffset - selLo + elapsed) % span);
      } else {
        state.playheadSec = clampNumber(state.playStartOffset + elapsed, 0, state.durationSec, 0);
      }
      playheadReadout.textContent = `${formatTimeSec(state.playheadSec)} / ${
        formatTimeSec(state.durationSec)
      }`;
      drawTimeline();
      state.playRaf = requestAnimationFrame(tick);
    };
    state.playRaf = requestAnimationFrame(tick);
  }

  // ── Rendering & UI Sync ────────────────────────────────────────────────────

  function syncControls() {
    const valid = !state.hasInputError && !state.readingFile && state.mix16k.length > 0;
    const busyNow = anyBusy();
    const hasStems = Boolean(state.speech16k?.length && state.residual16k?.length);
    const sepReady = state.ready.stage1 || state.ready.stage2;
    const clapReady = state.ready.stage3;
    const readyCount = [state.ready.stage1, state.ready.stage2, state.ready.stage3].filter(Boolean)
      .length;

    // Never leave primary Soundstage CTAs dead on a fresh visit — click triggers pack download + auto-run.
    separateBtn.disabled = !valid || busyNow || state.packing;
    analyzeSelectionBtn.disabled = !valid || busyNow || state.packing;
    compareStemsBtn.disabled = !valid || busyNow || state.packing;
    sweepBtn.disabled = !valid || busyNow || state.packing;
    cancelBtn.disabled = !busyNow;

    if (state.packing) {
      separateBtn.textContent = state.packPercent != null
        ? `Loading AI… (${state.packPercent}%)`
        : "Loading Audio Engine…";
    } else if (sepReady) {
      separateBtn.textContent = "Separate Stems";
    } else {
      separateBtn.textContent = `Enable AI & Separate (~${TOTAL_PACK_SIZE_MB} MB)`;
    }

    analyzeSelectionBtn.textContent = clapReady ? "Analyze Window" : "Enable AI & Tag Window";
    sweepBtn.textContent = clapReady ? "Sweep Timeline" : "Enable AI & Sweep";
    compareStemsBtn.textContent = clapReady ? "Compare Stems" : "Enable AI & Compare";

    if (stageBeacon && stageBeaconText) {
      if (micGuard.recording) {
        stageBeacon.dataset.state = "recording";
        stageBeaconText.textContent = "Recording Mic";
      } else if (busyNow || state.packing) {
        stageBeacon.dataset.state = "busy";
        stageBeaconText.textContent = state.packing ? "Loading AI" : "Analyzing";
      } else if (readyCount > 0) {
        stageBeacon.dataset.state = "ready";
        stageBeaconText.textContent = readyCount === 3 ? "3/3 Ready" : `${readyCount}/3 Ready`;
      } else {
        stageBeacon.dataset.state = "idle";
        stageBeaconText.textContent = "Console Ready";
      }
    }

    playAuditionBtn.disabled = !valid;
    playAuditionBtn.textContent = state.playing ? "Pause Stem" : "Play Stem";
    stopAuditionBtn.disabled = !valid || (!state.playing && state.playheadSec === 0);

    muteToggleBtn.setAttribute("aria-pressed", String(state.auditionMuted));
    muteToggleBtn.textContent = state.auditionMuted ? "Muted (Default)" : "Unmuted";

    stemBtns.mix.setAttribute("aria-pressed", String(state.activeStem === "mix"));
    stemBtns.speech.setAttribute("aria-pressed", String(state.activeStem === "speech"));
    stemBtns.residual.setAttribute("aria-pressed", String(state.activeStem === "residual"));
    stemBtns.speech.disabled = !hasStems;
    stemBtns.residual.disabled = !hasStems;

    dlMixWavBtn.disabled = !valid;
    dlSpeechWavBtn.disabled = !hasStems;
    dlResidualWavBtn.disabled = !hasStems;

    exportCsvBtn.disabled = !valid;
    exportTxtBtn.disabled = !valid;
    exportSrtBtn.disabled = !valid;
    exportJsonBtn.disabled = !valid;
    copyLedgerBtn.disabled = !valid;

    vadThresholdPill.textContent = `VAD τ = ${state.vadThreshold.toFixed(2)}`;
    selectionRangePill.textContent = `Window ${formatTimeSec(state.selStartSec)} – ${
      formatTimeSec(state.selEndSec)
    } (${(state.selEndSec - state.selStartSec).toFixed(2)}s)`;
    playheadReadout.textContent = `${formatTimeSec(state.playheadSec)} / ${
      formatTimeSec(state.durationSec)
    }`;

    for (const btn of presetRow.querySelectorAll("button[data-preset-id]")) {
      btn.setAttribute("aria-pressed", String(btn.dataset.presetId === state.presetId));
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
    const valid = !state.hasInputError && state.mix16k.length > 0;
    diagSourceEl.textContent = valid ? `${state.durationSec.toFixed(1)} s · 16k/48k` : "–";

    const p = state.acousticProfile;
    if (p?.separated) {
      diagDenoiseEl.textContent = p.snrGainVsRefDb != null
        ? `+${p.snrGainVsRefDb.toFixed(1)} dB SNR · −${
          Math.max(0, p.noiseFloorDropDb).toFixed(1)
        } dB floor`
        : `−${Math.max(0, p.noiseFloorDropDb).toFixed(1)} dB floor`;
      diagDenoiseEl.className = p.noiseFloorDropDb >= 2 ? "good" : "";
      diagResidualEl.textContent = `${p.residualEnergySharePct.toFixed(0)}% foley · ${
        p.speechToFoleyRatioDb.toFixed(1)
      } dB S/N`;
      if (meterFloorVal) {
        meterFloorVal.textContent = `−${Math.max(0, p.noiseFloorDropDb).toFixed(1)} dB`;
      }
      if (meterFoleyVal) {
        meterFoleyVal.textContent = `${p.residualEnergySharePct.toFixed(0)}% foley`;
      }
    } else {
      diagDenoiseEl.textContent = "–";
      diagDenoiseEl.className = "";
      diagResidualEl.textContent = "–";
      if (meterFloorVal) meterFloorVal.textContent = "Awaiting split";
      if (meterFoleyVal) meterFoleyVal.textContent = "—";
    }

    if (state.vadSummary) {
      diagVadEl.textContent = `${
        Math.round(state.vadSummary.speechRatio * 100)
      }% speech · ${state.vadSummary.speechRegions.length} segs`;
      diagVadEl.className = state.vadSummary.speechRegions.length > 0 ? "good" : "warn";
      if (meterSpeechVal) {
        meterSpeechVal.textContent = `${
          Math.round(state.vadSummary.speechRatio * 100)
        }% (${state.vadSummary.speechRegions.length} segs)`;
      }
    } else {
      diagVadEl.textContent = "–";
      diagVadEl.className = "";
      if (meterSpeechVal) meterSpeechVal.textContent = "—";
    }

    const tParts = [];
    if (state.timings.stage1Ms != null) tParts.push(`S1 ${state.timings.stage1Ms} ms`);
    if (state.timings.stage2Ms != null) tParts.push(`S2 ${state.timings.stage2Ms} ms`);
    if (state.timings.stage3Ms != null) tParts.push(`S3 ${state.timings.stage3Ms} ms`);
    if (p) tParts.push(`${p.nanCount} NaN`);
    diagTimingEl.textContent = tParts.length ? tParts.join(" · ") : "–";
  }

  function renderProfileTable() {
    const p = state.acousticProfile;
    if (!p || state.hasInputError) {
      profileBody.replaceChildren(
        el(
          "tr",
          {},
          el("td", {
            colspan: "4",
            class: "sl-empty-msg",
            textContent:
              "Load a scene or upload audio to measure RMS, noise floor, and stem separation energy.",
          }),
        ),
      );
      return;
    }

    const rows = [
      [
        "Overall RMS (dBFS)",
        `${p.inputDb.toFixed(1)} dB`,
        p.separated ? `${p.speechDb.toFixed(1)} dB` : "–",
        p.separated ? `${p.residualDb.toFixed(1)} dB` : "–",
      ],
      [
        "Noise Floor (quietest 10%)",
        `${p.noiseFloorRawDb.toFixed(1)} dB`,
        p.separated ? `${p.noiseFloorSpeechDb.toFixed(1)} dB` : "–",
        p.separated ? `−${Math.max(0, p.noiseFloorDropDb).toFixed(1)} dB drop` : "–",
      ],
      [
        "Speech vs Foley Ratio",
        "0.0 dB (mix)",
        p.separated ? `${p.speechToFoleyRatioDb.toFixed(1)} dB` : "–",
        p.separated ? `${p.residualEnergySharePct.toFixed(1)}% residual` : "–",
      ],
    ];

    profileBody.replaceChildren(
      ...rows.map((cells) =>
        el(
          "tr",
          {},
          el("th", { scope: "row", textContent: cells[0] }),
          el("td", { class: "sl-mono", textContent: cells[1] }),
          el("td", { class: "sl-mono", textContent: cells[2] }),
          el("td", { class: "sl-mono", textContent: cells[3] }),
        )
      ),
    );
  }

  function renderTagChips() {
    tagChipsEl.replaceChildren(
      ...state.tags.map((tag, idx) => {
        const removeBtn = el("button", {
          type: "button",
          class: "secondary sl-chip-remove",
          "aria-label": `Remove tag ${tag}`,
          textContent: "×",
          disabled: state.tags.length <= MIN_TAGS,
        });
        removeBtn.addEventListener("click", () => {
          if (state.tags.length <= MIN_TAGS) return;
          state.tags = state.tags.filter((_, i) => i !== idx);
          if (state.hasInputError || statusEl.classList.contains("err")) {
            clearInputError(state);
            setStatus(`Removed "${tag}" (${state.tags.length}/${MAX_TAGS} tags active).`);
          }
          renderTagChips();
        });
        return el(
          "span",
          { class: "sl-tag-chip" },
          el("span", { textContent: tag }),
          removeBtn,
        );
      }),
    );
  }

  function renderSelectionClassification() {
    const res = state.selectionResult;
    if (!res) {
      selectionSummaryPill.textContent = "Ready for event tagging";
      clapBarsEl.replaceChildren(
        el("p", {
          class: "sl-empty-msg",
          textContent:
            "Brush any region on the spectrogram or click Analyze Window to score sound tags.",
        }),
      );
    } else {
      selectionSummaryPill.textContent = `${res.stemLabel} · ${formatTimeSec(res.start)}–${
        formatTimeSec(res.end)
      } · ${res.ms} ms`;
      const fillClass = res.stem === "speech"
        ? "sl-bar-fill is-speech"
        : res.stem === "residual"
        ? "sl-bar-fill is-residual"
        : "sl-bar-fill is-top";
      clapBarsEl.replaceChildren(
        ...res.ranked.map((item, i) => {
          const pct = (item.prob * 100).toFixed(1);
          return el(
            "div",
            { class: "sl-bar-row" },
            el("span", { class: "sl-bar-label", title: item.label, textContent: item.label }),
            el(
              "div",
              { class: "sl-bar-track", role: "presentation" },
              el("div", {
                class: i === 0 ? fillClass : "sl-bar-fill",
                style: `inline-size:${pct}%`,
              }),
            ),
            el("span", {
              class: "sl-bar-score",
              textContent: `${pct}% · ${item.cosine.toFixed(2)}`,
            }),
          );
        }),
      );
    }

    const cmp = state.stemComparisons;
    if (!cmp) {
      stemCompareGrid.replaceChildren(
        el("p", {
          class: "sl-empty-msg",
          textContent:
            "Compare Mix, Speech, and Residual stems to inspect how voice and foley separate.",
        }),
      );
      return;
    }

    const cards = ["mix", "speech", "residual"].map((stemKey) => {
      const entry = cmp[stemKey];
      const title = stemKey === "mix"
        ? "Original Mix"
        : stemKey === "speech"
        ? "Isolated Speech"
        : "Residual Foley";
      if (!entry) {
        return el(
          "div",
          { class: "sl-stem-summary-card" },
          el("h4", { textContent: title }),
          el("strong", { textContent: "Not separated yet" }),
          el("span", { textContent: "–" }),
        );
      }
      const top = entry.ranked[0];
      return el(
        "div",
        { class: "sl-stem-summary-card" },
        el("h4", { textContent: title }),
        el("strong", { textContent: top?.label || "–" }),
        el("span", {
          textContent: `${((top?.prob || 0) * 100).toFixed(1)}% · cos ${
            (top?.cosine || 0).toFixed(3)
          }`,
        }),
      );
    });
    stemCompareGrid.replaceChildren(...cards);
  }

  function renderCueLedger() {
    const rows = state.timelineEvents;
    ledgerSummaryPill.textContent = `${rows.length} slice${rows.length === 1 ? "" : "s"}`;
    if (!rows.length) {
      cueLedgerBody.replaceChildren(
        el(
          "tr",
          {},
          el("td", {
            colspan: "5",
            class: "sl-empty-msg",
            textContent:
              "Click Sweep Timeline (CLAP) to classify sliding 2.0s windows across the clip.",
          }),
        ),
      );
      return;
    }

    cueLedgerBody.replaceChildren(
      ...rows.map((r) => {
        const jumpBtn = el("button", {
          type: "button",
          class: "secondary sl-slice-jump-btn",
          textContent: `${formatTimeSec(r.start)}–${formatTimeSec(r.end)}`,
          "aria-label": `Select slice ${formatTimeSec(r.start)} to ${formatTimeSec(r.end)}`,
        });
        jumpBtn.addEventListener("click", () => {
          const clamped = clampSelectionRange(r.start, r.end, state.durationSec);
          state.selStartSec = clamped.start;
          state.selEndSec = clamped.end;
          state.playheadSec = clamped.start;
          state.selectionResult = {
            stem: r.stem,
            stemLabel: r.stem === "speech"
              ? "Isolated Speech"
              : r.stem === "residual"
              ? "Residual Foley"
              : "Original Mix",
            start: r.start,
            end: r.end,
            ranked: r.ranked,
            ms: r.ms,
          };
          syncControls();
          renderSelectionClassification();
          drawTimeline();
        });
        return el(
          "tr",
          {},
          el("td", {}, jumpBtn),
          el("td", { class: "sl-mono", textContent: r.stem }),
          el("td", { textContent: r.topEvent }),
          el("td", {
            class: "sl-mono",
            textContent: `${(r.topProb * 100).toFixed(1)}%`,
          }),
          el("td", {
            class: "sl-mono",
            textContent: `${Math.round(r.vadSpeechRatio * 100)}%`,
          }),
        );
      }),
    );
  }

  function renderAll() {
    renderDiagnostics();
    renderProfileTable();
    renderTagChips();
    renderSelectionClassification();
    renderCueLedger();
    syncStemAudioElement();
    syncControls();
    drawTimeline();
  }

  // ── 2D HiDPI STFT Spectrogram + Waveform + VAD + Selection Canvas ──────────

  function drawTimeline() {
    const rect = timelineCanvas.getBoundingClientRect();
    const geom = computeTimelineGeometry(rect.width || 680, rect.height || 312);
    const dpr = Math.min(2, globalThis.devicePixelRatio || 1);
    const targetW = Math.round(geom.cssW * dpr);
    const targetH = Math.round(geom.cssH * dpr);
    if (timelineCanvas.width !== targetW || timelineCanvas.height !== targetH) {
      timelineCanvas.width = targetW;
      timelineCanvas.height = targetH;
    }

    const ctx = timelineCtx;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const tokens = resolveDesignTokens();
    const dur = Math.max(0.1, state.durationSec || 1);
    const timeToX = (t) => geom.plotX + clampNumber(t / dur, 0, 1, 0) * geom.plotW;

    ctx.fillStyle = tokens.bgRaised;
    ctx.fillRect(0, 0, geom.cssW, geom.cssH);

    // Gutter labels
    ctx.save();
    ctx.font = `600 ${geom.compact ? 9.5 : 10.5}px ${tokens.fontMono}`;
    ctx.fillStyle = tokens.muted;
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.fillText("TIME", geom.padL + 2, geom.rulerY + geom.rulerH / 2, geom.gutterW - 4);
    ctx.fillText("STFT", geom.padL + 2, geom.specY + geom.specH * 0.42, geom.gutterW - 4);
    ctx.fillText(
      state.activeStem === "speech" ? "SPEECH" : state.activeStem === "residual" ? "FOLEY" : "MIX",
      geom.padL + 2,
      geom.specY + geom.specH * 0.64,
      geom.gutterW - 4,
    );
    ctx.fillText("WAVE", geom.padL + 2, geom.waveY + geom.waveH / 2, geom.gutterW - 4);
    ctx.fillText("VAD", geom.padL + 2, geom.vadY + geom.vadH / 2, geom.gutterW - 4);
    ctx.fillText("EVENTS", geom.padL + 2, geom.eventsY + geom.eventsH / 2, geom.gutterW - 4);
    ctx.restore();

    // Time ruler
    const stepSec = dur <= 6 ? 1 : dur <= 12 ? 2 : 4;
    ctx.save();
    ctx.font = `500 ${geom.compact ? 10 : 11}px ${tokens.fontMono}`;
    ctx.fillStyle = tokens.muted;
    ctx.strokeStyle = tokens.border;
    ctx.lineWidth = 1;
    for (let t = 0; t <= dur + 0.01; t += stepSec) {
      const x = Math.round(timeToX(Math.min(dur, t))) + 0.5;
      ctx.beginPath();
      ctx.moveTo(x, geom.specY);
      ctx.lineTo(x, geom.eventsY + geom.eventsH);
      ctx.stroke();
      ctx.textAlign = t + 0.2 >= dur ? "right" : "left";
      ctx.textBaseline = "middle";
      ctx.fillText(
        `${t.toFixed(0)}s`,
        t + 0.2 >= dur ? x - 2 : x + 3,
        geom.rulerY + geom.rulerH / 2,
      );
    }
    ctx.restore();

    // 1. STFT Spectrogram Track
    ctx.fillStyle = tokens.bgSecondary;
    ctx.fillRect(geom.plotX, geom.specY, geom.plotW, geom.specH);
    const spec = state.spectrograms[state.activeStem] || state.spectrograms.mix;
    if (spec && spec.frames > 0 && spec.bins > 0) {
      const cols = Math.min(geom.plotW, spec.frames);
      const rows = Math.min(geom.specH, 64);
      const cellW = geom.plotW / cols;
      const cellH = geom.specH / rows;
      const rng = Math.max(1, spec.maxDb - spec.minDb);
      for (let c = 0; c < cols; c++) {
        const fIdx = Math.min(spec.frames - 1, Math.floor((c / cols) * spec.frames));
        for (let r = 0; r < rows; r++) {
          const bIdx = Math.min(spec.bins - 1, Math.floor(((rows - 1 - r) / rows) * spec.bins));
          const val = (spec.data[fIdx * spec.bins + bIdx] - spec.minDb) / rng;
          const [rr, gg, bb] = magmaRgb(Math.pow(clampNumber(val, 0, 1, 0), 0.85));
          ctx.fillStyle = `rgb(${rr} ${gg} ${bb})`;
          ctx.fillRect(
            geom.plotX + c * cellW,
            geom.specY + r * cellH,
            Math.ceil(cellW),
            Math.ceil(cellH),
          );
        }
      }
    }
    ctx.strokeStyle = tokens.border;
    ctx.strokeRect(geom.plotX + 0.5, geom.specY + 0.5, geom.plotW - 1, geom.specH - 1);

    // 2. Waveform Track (Original Mix silhouette + Active Stem overlay)
    ctx.fillStyle = tokens.bgSecondary;
    ctx.fillRect(geom.plotX, geom.waveY, geom.plotW, geom.waveH);
    const mixEnv = state.envelopes.mix;
    const activeEnv = state.envelopes[state.activeStem] || mixEnv;
    const waveMid = geom.waveY + geom.waveH / 2;
    const waveAmp = geom.waveH * 0.44;
    if (mixEnv) {
      ctx.save();
      ctx.strokeStyle = tokens.muted;
      ctx.globalAlpha = state.activeStem === "mix" ? 0.9 : 0.35;
      ctx.lineWidth = 1;
      for (let i = 0; i < mixEnv.bins; i++) {
        const x = geom.plotX + (i / Math.max(1, mixEnv.bins - 1)) * geom.plotW;
        ctx.beginPath();
        ctx.moveTo(x, waveMid + mixEnv.min[i] * waveAmp);
        ctx.lineTo(x, waveMid + mixEnv.max[i] * waveAmp);
        ctx.stroke();
      }
      ctx.restore();
    }
    if (activeEnv && state.activeStem !== "mix") {
      ctx.save();
      ctx.strokeStyle = state.activeStem === "speech" ? tokens.good : tokens.warn;
      ctx.lineWidth = 1.25;
      for (let i = 0; i < activeEnv.bins; i++) {
        const x = geom.plotX + (i / Math.max(1, activeEnv.bins - 1)) * geom.plotW;
        ctx.beginPath();
        ctx.moveTo(x, waveMid + activeEnv.min[i] * waveAmp);
        ctx.lineTo(x, waveMid + activeEnv.max[i] * waveAmp);
        ctx.stroke();
      }
      ctx.restore();
    }
    ctx.strokeStyle = tokens.border;
    ctx.strokeRect(geom.plotX + 0.5, geom.waveY + 0.5, geom.plotW - 1, geom.waveH - 1);

    // 3. Silero VAD Speech Activity Curve & Regions
    ctx.fillStyle = tokens.bgSecondary;
    ctx.fillRect(geom.plotX, geom.vadY, geom.plotW, geom.vadH);
    if (state.vadSummary?.speechRegions?.length) {
      ctx.save();
      ctx.fillStyle = tokens.good;
      ctx.globalAlpha = 0.22;
      for (const seg of state.vadSummary.speechRegions) {
        const x0 = timeToX(seg.start);
        const x1 = timeToX(seg.end);
        ctx.fillRect(x0, geom.vadY + 1, Math.max(2, x1 - x0), geom.vadH - 2);
      }
      ctx.restore();
    }
    if (state.vadProbs?.length) {
      ctx.save();
      const ty = geom.vadY + (1 - state.vadThreshold) * (geom.vadH - 4) + 2;
      ctx.strokeStyle = tokens.muted;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(geom.plotX, ty);
      ctx.lineTo(geom.plotX + geom.plotW, ty);
      ctx.stroke();
      ctx.setLineDash([]);

      ctx.strokeStyle = tokens.accent;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      for (let i = 0; i < state.vadProbs.length; i++) {
        const px = geom.plotX + (i / Math.max(1, state.vadProbs.length - 1)) * geom.plotW;
        const py = geom.vadY + (1 - clampNumber(state.vadProbs[i], 0, 1, 0)) * (geom.vadH - 4) + 2;
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();
      ctx.restore();
    }
    ctx.strokeStyle = tokens.border;
    ctx.strokeRect(geom.plotX + 0.5, geom.vadY + 0.5, geom.plotW - 1, geom.vadH - 1);

    // 4. CLAP Timeline Events Lane
    ctx.fillStyle = tokens.bgSecondary;
    ctx.fillRect(geom.plotX, geom.eventsY, geom.plotW, geom.eventsH);
    if (state.timelineEvents.length) {
      ctx.save();
      ctx.font = `600 ${geom.compact ? 9 : 10}px ${tokens.fontMono}`;
      ctx.textBaseline = "middle";
      for (let i = 0; i < state.timelineEvents.length; i++) {
        const ev = state.timelineEvents[i];
        const nextEv = state.timelineEvents[i + 1];
        const drawEnd = nextEv ? Math.min(ev.end, nextEv.start) : ev.end;
        const x0 = timeToX(ev.start);
        const x1 = timeToX(Math.max(ev.start + 0.25, drawEnd));
        const bw = Math.max(14, x1 - x0 - 3);
        ctx.fillStyle = ev.stem === "speech"
          ? tokens.good
          : ev.stem === "residual"
          ? tokens.warn
          : tokens.accent;
        ctx.globalAlpha = 0.2;
        ctx.fillRect(x0 + 1.5, geom.eventsY + 3, bw, geom.eventsH - 6);
        ctx.globalAlpha = 1;
        ctx.strokeStyle = tokens.borderStrong;
        ctx.strokeRect(x0 + 1.5, geom.eventsY + 3.5, bw, geom.eventsH - 7);
        ctx.fillStyle = tokens.color;
        ctx.textAlign = "left";
        ctx.fillText(ev.topEvent, x0 + 6, geom.eventsY + geom.eventsH / 2, Math.max(10, bw - 10));
      }
      ctx.restore();
    }
    ctx.strokeStyle = tokens.border;
    ctx.strokeRect(geom.plotX + 0.5, geom.eventsY + 0.5, geom.plotW - 1, geom.eventsH - 1);

    // 5. Brushed Selection Region Overlay + Playhead
    const sx0 = timeToX(state.selStartSec);
    const sx1 = timeToX(state.selEndSec);
    ctx.save();
    ctx.fillStyle = tokens.accent;
    ctx.globalAlpha = 0.14;
    ctx.fillRect(sx0, geom.specY, Math.max(2, sx1 - sx0), geom.eventsY + geom.eventsH - geom.specY);
    ctx.globalAlpha = 0.85;
    ctx.strokeStyle = tokens.accent;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(sx0, geom.specY);
    ctx.lineTo(sx0, geom.eventsY + geom.eventsH);
    ctx.moveTo(sx1, geom.specY);
    ctx.lineTo(sx1, geom.eventsY + geom.eventsH);
    ctx.stroke();
    ctx.restore();

    const px = timeToX(state.playheadSec);
    ctx.save();
    ctx.strokeStyle = tokens.bad;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(px, geom.specY);
    ctx.lineTo(px, geom.eventsY + geom.eventsH);
    ctx.stroke();
    ctx.restore();
  }

  // ── Audio Ingestion (Presets, Decode File Upload, Live Mic) ────────────────

  async function decodeAudioBlobToRates(blob) {
    const ab = await blob.arrayBuffer();
    if (!ab || ab.byteLength === 0) throw new Error("Selected audio file is empty.");
    const ctx = getAudioContext();
    const decoded = await ctx.decodeAudioData(ab.slice(0));
    if (!decoded || decoded.length === 0 || decoded.duration <= 0) {
      throw new Error("Decoded audio has zero duration.");
    }
    const cappedSec = Math.min(decoded.duration, MAX_DURATION_SEC);
    const frames48 = Math.max(512, Math.ceil(cappedSec * STAGE3_RATE));
    const off = new OfflineAudioContext(1, frames48, STAGE3_RATE);
    const src = off.createBufferSource();
    src.buffer = decoded;
    src.connect(off.destination);
    src.start(0, 0, cappedSec);
    const rendered = await off.startRendering();
    const mix48k = rendered.getChannelData(0).slice();
    const mix16k = resampleLinear(mix48k, STAGE3_RATE, STAGE1_RATE);
    return {
      mix48k,
      mix16k,
      durationSec: mix48k.length / STAGE3_RATE,
      originalDurationSec: decoded.duration,
      wasCapped: decoded.duration > MAX_DURATION_SEC,
    };
  }

  function applyLoadedAudio({
    title,
    presetId = null,
    isUpload = false,
    mix48k,
    mix16k,
    speechRef16k = null,
    durationSec,
    suggestedTags = null,
  }) {
    clearInputError(state);
    stopAudition({ resetToStart: true });
    revokeStemUrls();
    stemAudioPlayer.removeAttribute("data-stem-key");

    state.runSeq += 1;
    state.sourceVersion += 1;
    state.busy.separate = false;
    state.busy.sweep = false;
    state.busy.selection = false;

    state.presetId = presetId;
    state.sourceTitle = title;
    state.isUpload = isUpload;
    state.durationSec = durationSec;
    state.mix48k = mix48k;
    state.mix16k = mix16k;
    state.speechRef16k = speechRef16k;
    state.speech16k = null;
    state.residual16k = null;
    state.speech48k = null;
    state.residual48k = null;
    state.activeStem = "mix";
    state.auditionMuted = true;
    state.playheadSec = 0;

    const sel = clampSelectionRange(0, Math.min(2.5, durationSec), durationSec);
    state.selStartSec = sel.start;
    state.selEndSec = sel.end;

    state.vadProbs = null;
    state.vadSummary = null;
    state.selectionResult = null;
    state.stemComparisons = null;
    state.timelineEvents = [];
    state.timings = { stage1Ms: null, stage2Ms: null, stage3Ms: null };
    state.acousticProfile = computeAcousticProfile({ noisy16k: mix16k });

    state.envelopes = {
      mix: computeWaveformEnvelope(mix16k, 320),
      speech: null,
      residual: null,
    };
    state.spectrograms = {
      mix: computeStftSpectrogram(mix16k, STAGE1_RATE, { fftSize: 512, maxFrames: 220 }),
      speech: null,
      residual: null,
    };

    if (Array.isArray(suggestedTags) && suggestedTags.length >= MIN_TAGS) {
      state.tags = normalizeEventTags(suggestedTags);
    }

    sourceMetaPill.textContent = `${durationSec.toFixed(1)}s · 16 kHz / 48 kHz · 0 bytes uploaded`;
    setBatchProgress(0, 0);
    renderAll();

    if ((state.ready.stage1 || state.ready.stage2 || state.ready.stage3) && !state.packing) {
      setStatus(`${title} loaded (${durationSec.toFixed(1)}s). Running ready audio models…`);
      scheduleAutoRun();
    } else {
      setStatus(
        `${title} ready (${
          durationSec.toFixed(1)
        }s). Load the audio models in Engine & Local Models below to separate stems and tag sound events.`,
      );
    }
  }

  function handleInputError(err) {
    stopAudition({ resetToStart: true });
    state.uploadSeq += 1;
    state.runSeq += 1;
    state.sourceVersion += 1;
    state.readingFile = false;
    state.busy.separate = false;
    state.busy.sweep = false;
    state.busy.selection = false;
    state.hasInputError = true;
    state.inputErrorMsg = String(err?.message || err || "Unable to decode audio input.");
    sourceMetaPill.textContent = "Invalid audio";
    setBatchProgress(0, 0);
    renderAll();
    setStatus(state.inputErrorMsg, "err");
  }

  async function selectPreset(presetId) {
    const preset = getPresetById(presetId) || SOUND_PRESETS[0];
    try {
      const synth = synthesizeSceneAudio(preset);
      applyLoadedAudio({
        title: preset.label,
        presetId: preset.id,
        isUpload: false,
        mix48k: synth.mix48k,
        mix16k: synth.mix16k,
        speechRef16k: synth.speechRef16k,
        durationSec: synth.durationSec,
        suggestedTags: preset.suggestedTags,
      });
      return { ok: true, presetId: preset.id, durationSec: synth.durationSec };
    } catch (err) {
      handleInputError(err);
      return { ok: false, error: state.inputErrorMsg };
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
    setStatus(`Decoding "${file.name}" locally via Web Audio API…`);
    try {
      const decoded = await decodeAudioBlobToRates(file);
      if (mySeq !== state.uploadSeq || state.pageUnloading) return;
      state.readingFile = false;
      applyLoadedAudio({
        title: file.name || "Uploaded Audio",
        presetId: null,
        isUpload: true,
        mix48k: decoded.mix48k,
        mix16k: decoded.mix16k,
        durationSec: decoded.durationSec,
      });
      if (decoded.wasCapped) {
        setStatus(
          `Loaded first ${MAX_DURATION_SEC}s of "${file.name}" (${
            decoded.originalDurationSec.toFixed(1)
          }s total).`,
          "ok",
        );
      }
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

  // ── 3-Stage Off-Main-Thread Pipeline ───────────────────────────────────────

  async function runSeparationAndVad() {
    if (
      state.hasInputError ||
      state.readingFile ||
      !state.mix16k.length ||
      (!state.ready.stage1 && !state.ready.stage2)
    ) {
      return null;
    }
    const myRun = ++state.runSeq;
    const mySrc = state.sourceVersion;
    const d1 = clients.stage1.disposeSeq;
    const d2 = clients.stage2.disposeSeq;
    state.busy.separate = true;
    syncControls();

    const isStale = () =>
      myRun !== state.runSeq || mySrc !== state.sourceVersion || state.pageUnloading;

    try {
      if (state.ready.stage1 && d1 === clients.stage1.disposeSeq) {
        setStatus("Stage 1 · Separating Speech vs Residual Foley with GTCRN (16 kHz STFT)…");
        setBatchProgress(10, 100);
        const copy16 = state.mix16k.slice();
        const res1 = await clients.stage1.request("run", { noisy: copy16 }, [copy16.buffer]);
        if (isStale() || d1 !== clients.stage1.disposeSeq) return null;

        const sep = computeStemSeparation({
          noisy16k: state.mix16k,
          enhanced16k: res1.enhanced,
          original48k: state.mix48k,
        });
        state.speech16k = sep.speech16k;
        state.residual16k = sep.residual16k;
        state.speech48k = sep.speech48k;
        state.residual48k = sep.residual48k;
        state.timings.stage1Ms = Number(res1.ms || 0);
        state.acousticProfile = computeAcousticProfile({
          noisy16k: state.mix16k,
          speech16k: sep.speech16k,
          residual16k: sep.residual16k,
          speechRef16k: state.speechRef16k,
        });
        state.envelopes.speech = computeWaveformEnvelope(sep.speech16k, 320);
        state.envelopes.residual = computeWaveformEnvelope(sep.residual16k, 320);
        state.spectrograms.speech = computeStftSpectrogram(sep.speech16k, STAGE1_RATE, {
          fftSize: 512,
          maxFrames: 220,
        });
        state.spectrograms.residual = computeStftSpectrogram(sep.residual16k, STAGE1_RATE, {
          fftSize: 512,
          maxFrames: 220,
        });
        revokeStemUrls();
        stemAudioPlayer.removeAttribute("data-stem-key");
      }

      if (isStale()) return null;

      if (state.ready.stage2 && d2 === clients.stage2.disposeSeq) {
        setStatus("Stage 2 · Profiling speech vs foley activity windows with Silero VAD v5…");
        const vadInput = state.speech16k?.length ? state.speech16k : state.mix16k;
        const copyVad = vadInput.slice();
        const res2 = await clients.stage2.request(
          "run",
          { pcm: copyVad, opts: { threshold: state.vadThreshold } },
          [copyVad.buffer],
        );
        if (isStale() || d2 !== clients.stage2.disposeSeq) return null;
        state.vadProbs = res2.probs instanceof Float32Array
          ? res2.probs
          : new Float32Array(res2.probs || 0);
        state.vadFrameSec = Number(res2.frameSec) || 512 / STAGE2_RATE;
        state.vadSummary = deriveVadRegions(state.vadProbs, state.vadFrameSec, {
          threshold: state.vadThreshold,
          durationSec: state.durationSec,
        });
        state.timings.stage2Ms = Number(res2.ms || 0);
      }

      if (isStale()) return null;
      setBatchProgress(0, 0);
      renderAll();
      setStatus(
        `Stems & VAD profiled (${
          state.timings.stage1Ms != null ? `GTCRN ${state.timings.stage1Ms} ms` : "no S1"
        }${state.timings.stage2Ms != null ? ` · VAD ${state.timings.stage2Ms} ms` : ""}).`,
        "ok",
      );
      return { acousticProfile: state.acousticProfile, vadSummary: state.vadSummary };
    } catch (err) {
      if (isStale() || isDisposedError(err)) return null;
      setStatus(`Stem / VAD stage failed: ${String(err?.message || err)}`, "err");
      return null;
    } finally {
      if (myRun === state.runSeq) {
        state.busy.separate = false;
        setBatchProgress(0, 0);
        syncControls();
      }
    }
  }

  async function classifyWindowWithClap(stemKey, startSec, endSec, myRun, mySrc, d3) {
    const pcm48 = stemKey === "speech" && state.speech48k?.length
      ? state.speech48k
      : stemKey === "residual" && state.residual48k?.length
      ? state.residual48k
      : state.mix48k;
    const clip = sliceAudioForWindow(pcm48, STAGE3_RATE, startSec, endSec);
    if (!clip.length) throw new Error("Selected audio window is empty.");
    const copy = clip.slice();
    const res = await clients.stage3.request(
      "run",
      { audio: copy, labels: [...state.tags] },
      [copy.buffer],
    );
    if (
      myRun !== state.runSeq ||
      mySrc !== state.sourceVersion ||
      d3 !== clients.stage3.disposeSeq ||
      state.pageUnloading
    ) {
      return null;
    }
    return {
      stem: stemKey,
      stemLabel: stemKey === "speech"
        ? "Isolated Speech"
        : stemKey === "residual"
        ? "Residual Foley"
        : "Original Mix",
      start: startSec,
      end: endSec,
      ranked: rankClapScores(res),
      ms: Number(res.ms || 0),
    };
  }

  async function analyzeSelection(startOverride = null, endOverride = null) {
    if (state.hasInputError || state.readingFile || !state.mix48k.length || !state.ready.stage3) {
      return null;
    }
    if (startOverride != null && endOverride != null) {
      const clamped = clampSelectionRange(startOverride, endOverride, state.durationSec);
      state.selStartSec = clamped.start;
      state.selEndSec = clamped.end;
    }
    const myRun = ++state.runSeq;
    const mySrc = state.sourceVersion;
    const d3 = clients.stage3.disposeSeq;
    state.busy.selection = true;
    syncControls();
    setStatus(
      `Stage 3 · CLAP scoring ${state.activeStem} window [${formatTimeSec(state.selStartSec)}–${
        formatTimeSec(state.selEndSec)
      }]…`,
    );

    try {
      const res = await classifyWindowWithClap(
        state.activeStem,
        state.selStartSec,
        state.selEndSec,
        myRun,
        mySrc,
        d3,
      );
      if (!res) return null;
      state.selectionResult = res;
      state.timings.stage3Ms = res.ms;
      renderAll();
      const top = res.ranked[0];
      setStatus(
        `Window tagged: "${top?.label}" (${((top?.prob || 0) * 100).toFixed(1)}%, cos ${
          (top?.cosine || 0).toFixed(3)
        }, ${res.ms} ms).`,
        "ok",
      );
      return res;
    } catch (err) {
      if (myRun !== state.runSeq || isDisposedError(err)) return null;
      setStatus(`CLAP selection analysis failed: ${String(err?.message || err)}`, "err");
      return null;
    } finally {
      if (myRun === state.runSeq) {
        state.busy.selection = false;
        syncControls();
      }
    }
  }

  async function compareThreeStemsOnSelection() {
    if (state.hasInputError || state.readingFile || !state.mix48k.length || !state.ready.stage3) {
      return null;
    }
    const myRun = ++state.runSeq;
    const mySrc = state.sourceVersion;
    const d3 = clients.stage3.disposeSeq;
    state.busy.selection = true;
    syncControls();

    const stemsToRun = ["mix"];
    if (state.speech48k?.length) stemsToRun.push("speech");
    if (state.residual48k?.length) stemsToRun.push("residual");

    try {
      const results = { mix: null, speech: null, residual: null };
      let totalMs = 0;
      for (let i = 0; i < stemsToRun.length; i++) {
        const key = stemsToRun[i];
        setBatchProgress(i, stemsToRun.length);
        setStatus(`Comparing stems with CLAP (${i + 1}/${stemsToRun.length}: ${key})…`);
        const res = await classifyWindowWithClap(
          key,
          state.selStartSec,
          state.selEndSec,
          myRun,
          mySrc,
          d3,
        );
        if (!res) return null;
        results[key] = res;
        totalMs += res.ms;
        await yieldToMain();
      }
      state.stemComparisons = results;
      state.selectionResult = results[state.activeStem] || results.mix;
      state.timings.stage3Ms = totalMs;
      setBatchProgress(0, 0);
      renderAll();
      setStatus(
        `3-Stem CLAP comparison complete (${totalMs} ms): Mix "${
          results.mix?.ranked?.[0]?.label || "–"
        }" · Speech "${results.speech?.ranked?.[0]?.label || "–"}" · Residual "${
          results.residual?.ranked?.[0]?.label || "–"
        }".`,
        "ok",
      );
      return results;
    } catch (err) {
      if (myRun !== state.runSeq || isDisposedError(err)) return null;
      setStatus(`Stem comparison failed: ${String(err?.message || err)}`, "err");
      return null;
    } finally {
      if (myRun === state.runSeq) {
        state.busy.selection = false;
        setBatchProgress(0, 0);
        syncControls();
      }
    }
  }

  async function runTimelineSweep() {
    if (state.hasInputError || state.readingFile || !state.mix48k.length || !state.ready.stage3) {
      return null;
    }
    const myRun = ++state.runSeq;
    const mySrc = state.sourceVersion;
    const d3 = clients.stage3.disposeSeq;
    state.busy.sweep = true;
    const slices = buildTimelineSlices(state.durationSec, {
      windowSec: DEFAULT_SLICE_WINDOW_SEC,
      hopSec: DEFAULT_SLICE_HOP_SEC,
    });
    state.timelineEvents = [];
    syncControls();

    const isStale = () =>
      myRun !== state.runSeq || mySrc !== state.sourceVersion || state.pageUnloading;
    let totalMs = 0;

    try {
      for (let i = 0; i < slices.length; i++) {
        if (isStale()) return null;
        const sl = slices[i];
        setBatchProgress(i, slices.length);
        setStatus(
          `Stage 3 · Sweeping slice ${i + 1}/${slices.length} (${formatTimeSec(sl.start)}–${
            formatTimeSec(sl.end)
          })…`,
        );

        const speechRatio = speechOverlapRatio(
          sl.start,
          sl.end,
          state.vadSummary?.speechRegions || [],
        );
        const targetStem = state.speech48k?.length && state.residual48k?.length
          ? (speechRatio >= 0.45 ? "speech" : "residual")
          : "mix";

        const res = await classifyWindowWithClap(
          targetStem,
          sl.start,
          sl.end,
          myRun,
          mySrc,
          d3,
        );
        if (!res || isStale()) return null;
        totalMs += res.ms;
        const top = res.ranked[0] || { label: "sound", prob: 0, cosine: 0 };
        const runner = res.ranked[1] || { label: "", prob: 0 };
        state.timelineEvents.push({
          id: sl.id,
          index: sl.index,
          label: `Slice ${sl.index}`,
          start: sl.start,
          end: sl.end,
          stem: targetStem,
          vadSpeechRatio: speechRatio,
          topEvent: top.label,
          topProb: top.prob,
          topCosine: top.cosine,
          runnerUp: runner.label,
          runnerUpProb: runner.prob,
          ranked: res.ranked,
          ms: res.ms,
        });
        state.timings.stage3Ms = totalMs;
        renderCueLedger();
        drawTimeline();
        await yieldToMain();
      }

      if (isStale()) return null;
      setBatchProgress(0, 0);
      renderAll();
      setStatus(
        `Timeline sweep complete: ${state.timelineEvents.length} windows tagged via CLAP (${totalMs} ms).`,
        "ok",
      );
      return state.timelineEvents;
    } catch (err) {
      if (isStale() || isDisposedError(err)) return null;
      setStatus(`Timeline sweep failed: ${String(err?.message || err)}`, "err");
      return null;
    } finally {
      if (myRun === state.runSeq) {
        state.busy.sweep = false;
        setBatchProgress(0, 0);
        syncControls();
      }
    }
  }

  function cancelActiveRun() {
    if (!anyBusy()) return;
    state.runSeq += 1;
    const partialCount = state.timelineEvents.length;
    state.busy.separate = false;
    state.busy.sweep = false;
    state.busy.selection = false;
    setBatchProgress(0, 0);
    renderAll();
    setStatus(
      `Run cancelled mid-sweep (${partialCount} tagged slice${
        partialCount === 1 ? "" : "s"
      } kept intact).`,
    );
  }

  // ── Loader & Model Pack Lifecycle ──────────────────────────────────────────

  function scheduleAutoRun() {
    if (state.autoRunTimer) clearTimeout(state.autoRunTimer);
    state.autoRunTimer = setTimeout(async () => {
      state.autoRunTimer = null;
      if (
        state.packing ||
        state.hasInputError ||
        state.readingFile ||
        anyBusy() ||
        !state.mix16k.length
      ) {
        return;
      }
      if ((state.ready.stage1 && !state.speech16k) || (state.ready.stage2 && !state.vadProbs)) {
        await runSeparationAndVad();
      }
      if (state.ready.stage3 && !state.selectionResult && !anyBusy()) {
        await analyzeSelection();
      }
    }, 50);
  }

  function onStageReady(stageId, info) {
    state.ready[stageId] = true;
    state.stageInfo[stageId] = info;
    syncControls();
    if (state.hasInputError || state.readingFile || state.packing) return;
    scheduleAutoRun();
  }

  function formatSiblingReleaseMessage(releasedId) {
    const releaseTimes = {
      stage1: s1ReleasedAt,
      stage2: s2ReleasedAt,
      stage3: s3ReleasedAt,
    };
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
      return "All loaded models released from memory. Weights stay cached on your device.";
    }
    return `${STAGE_LABELS[releasedId]} released from memory. ${
      remaining.join(" & ")
    } remain ready.`;
  }

  function onStageDispose(stageId) {
    const now = performance.now();
    if (stageId === "stage1") s1ReleasedAt = now;
    if (stageId === "stage2") s2ReleasedAt = now;
    if (stageId === "stage3") s3ReleasedAt = now;

    state.ready[stageId] = false;
    state.stageInfo[stageId] = null;
    if (anyBusy()) {
      state.runSeq += 1;
      state.busy.separate = false;
      state.busy.sweep = false;
      state.busy.selection = false;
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
      state.busy.sweep = false;
      state.busy.selection = false;
      setBatchProgress(0, 0);
    }
    syncControls();
    setStatus(`${STAGE_LABELS[stageId] || stageId} failed: ${String(err?.message || err)}`, "err");
  }

  loaders.stage1 = createModelLoader({
    mount: $("loader-stage1"),
    group: false,
    label: "Stage 1 · GTCRN Denoiser",
    model: {
      modelId: "bitsydarel/gtcrn-onnx",
      runtime: STAGE1_RUNTIME,
      dtype: STAGE1_DTYPE,
      sizeMB: STAGE1_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => clients.stage1.load(onProgress),
    onReady: (info) => onStageReady("stage1", info),
    onError: (err) => onStageError("stage1", err),
    dispose: () => clients.stage1.dispose("Stage 1 GTCRN released from memory"),
    onDispose: () => onStageDispose("stage1"),
  });

  loaders.stage2 = createModelLoader({
    mount: $("loader-stage2"),
    group: false,
    label: "Stage 2 · Silero VAD v5",
    model: {
      modelId: "onnx-community/silero-vad",
      runtime: STAGE2_RUNTIME,
      dtype: STAGE2_DTYPE,
      sizeMB: STAGE2_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => clients.stage2.load(onProgress),
    onReady: (info) => onStageReady("stage2", info),
    onError: (err) => onStageError("stage2", err),
    dispose: () => clients.stage2.dispose("Stage 2 Silero VAD released from memory"),
    onDispose: () => onStageDispose("stage2"),
  });

  loaders.stage3 = createModelLoader({
    mount: $("loader-stage3"),
    group: false,
    label: "Stage 3 · CLAP Event Tagger",
    model: {
      modelId: "Xenova/clap-htsat-unfused",
      runtime: STAGE3_RUNTIME,
      dtype: STAGE3_DTYPE,
      sizeMB: STAGE3_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => clients.stage3.load(onProgress),
    onReady: (info) => onStageReady("stage3", info),
    onError: (err) => onStageError("stage3", err),
    dispose: () => clients.stage3.dispose("Stage 3 CLAP released from memory"),
    onDispose: () => onStageDispose("stage3"),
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
      loaders: [loaders.stage1, loaders.stage2, loaders.stage3],
      title: `Local Audio Engine (~${TOTAL_PACK_SIZE_MB} MB · CPU WASM)`,
      description:
        "GTCRN speech separator (1 MB), Silero voice activity (2 MB), and CLAP sound tagger (160 MB) running locally off the main thread.",
      tuckIndividual: true,
    });
    let packTeardownSeen = false;
    packBar.subscribe((packSnap) => {
      const wasPacking = state.packing;
      const isBusy = packSnap.state === "busy";
      state.packPercent = isBusy && Number.isFinite(packSnap.progress?.percent)
        ? Math.round(packSnap.progress.percent)
        : null;
      if (isBusy) {
        const anyTeardown = Boolean(
          packSnap.loaders?.some((l) => l.operation === "releasing" || l.operation === "clearing"),
        );
        if (anyTeardown) packTeardownSeen = true;
        if (!anyTeardown && !anyBusy()) {
          if (state.packPercent != null) {
            setBatchProgress(state.packPercent, 100);
          } else {
            batchProgressEl.hidden = false;
            batchProgressEl.removeAttribute("value");
          }
          setStatus(
            packSnap.activeStageText ||
              `Loading local audio engine (${packSnap.readyCount}/${packSnap.total} ready)…`,
          );
        }
      }
      state.packing = isBusy;
      syncControls();
      if (wasPacking && !state.packing) {
        setBatchProgress(0, 0);
        const wasTeardown = packTeardownSeen;
        packTeardownSeen = false;
        if (wasTeardown) {
          state.pendingAction = null;
          return;
        }
        const pending = state.pendingAction;
        state.pendingAction = null;
        queueMicrotask(() => {
          if (state.packing || state.hasInputError || state.readingFile || anyBusy()) return;
          if (pending === "separate" && (state.ready.stage1 || state.ready.stage2)) {
            void runSeparationAndVad();
          } else if (pending === "analyze" && state.ready.stage3) {
            void analyzeSelection();
          } else if (pending === "compare" && state.ready.stage3) {
            void compareThreeStemsOnSelection();
          } else if (pending === "sweep" && state.ready.stage3) {
            void runTimelineSweep();
          } else {
            scheduleAutoRun();
          }
        });
      }
    });
  }

  async function ensureSoundEngineAndRun(action) {
    const readyNow = action === "separate"
      ? state.ready.stage1 || state.ready.stage2
      : state.ready.stage3;
    if (readyNow) {
      if (action === "separate") await runSeparationAndVad();
      else if (action === "analyze") await analyzeSelection();
      else if (action === "compare") await compareThreeStemsOnSelection();
      else if (action === "sweep") await runTimelineSweep();
      return;
    }
    if (!packBar?.triggerPrimaryAction) return;
    state.pendingAction = action;
    setStatus(
      `Downloading & initialising local audio engine (~${TOTAL_PACK_SIZE_MB} MB) — 100% on-device…`,
    );
    syncControls();
    await packBar.triggerPrimaryAction();
  }

  // ── UI Event Bindings ──────────────────────────────────────────────────────

  presetRow.replaceChildren(
    ...SOUND_PRESETS.map((p) => {
      const btn = el(
        "button",
        {
          type: "button",
          class: "sl-preset-btn",
          "data-preset-id": p.id,
          "aria-pressed": String(p.id === state.presetId),
        },
        el(
          "span",
          { class: "sl-preset-head" },
          el("strong", { textContent: p.label }),
        ),
        el("span", { class: "sl-preset-sub", textContent: p.badge }),
      );
      btn.addEventListener("click", () => {
        void selectPreset(p.id);
      });
      return btn;
    }),
  );

  tagPresetRow.replaceChildren(
    ...TAG_VOCAB_PRESETS.map((vp) => {
      const btn = el("button", {
        type: "button",
        class: "secondary",
        textContent: vp.label,
      });
      btn.addEventListener("click", () => {
        state.tags = normalizeEventTags(vp.tags);
        if (state.hasInputError || statusEl.classList.contains("err")) {
          clearInputError(state);
          setStatus(`Loaded ${vp.label} tag vocabulary (${state.tags.length} tags).`);
        }
        renderTagChips();
      });
      return btn;
    }),
  );

  tagInput.addEventListener("input", () => {
    if (state.hasInputError || statusEl.classList.contains("err")) {
      clearInputError(state);
      setStatus("Ready to add custom zero-shot sound tag.");
      syncControls();
    }
  });

  tagAddForm.addEventListener("submit", (e) => {
    e.preventDefault();
    const val = tagInput.value.trim();
    if (!val) return;
    if (state.tags.length >= MAX_TAGS) {
      setStatus(`Maximum ${MAX_TAGS} zero-shot CLAP tags reached — remove one first.`, "err");
      return;
    }
    state.tags = normalizeEventTags([...state.tags, val]);
    tagInput.value = "";
    renderTagChips();
  });

  vadThresholdDial.addEventListener("input", () => {
    state.vadThreshold = clampNumber(vadThresholdDial.value, 0.15, 0.85, DEFAULT_VAD_THRESHOLD);
    if (state.vadProbs) {
      state.vadSummary = deriveVadRegions(state.vadProbs, state.vadFrameSec, {
        threshold: state.vadThreshold,
        durationSec: state.durationSec,
      });
    }
    renderDiagnostics();
    syncControls();
    drawTimeline();
  });

  separateBtn.addEventListener("click", () => void ensureSoundEngineAndRun("separate"));
  analyzeSelectionBtn.addEventListener("click", () => void ensureSoundEngineAndRun("analyze"));
  compareStemsBtn.addEventListener("click", () => void ensureSoundEngineAndRun("compare"));
  sweepBtn.addEventListener("click", () => void ensureSoundEngineAndRun("sweep"));
  cancelBtn.addEventListener("click", cancelActiveRun);

  selectFullBtn.addEventListener("click", () => {
    state.selStartSec = 0;
    state.selEndSec = state.durationSec;
    syncControls();
    drawTimeline();
  });

  for (const [key, btn] of Object.entries(stemBtns)) {
    btn.addEventListener("click", () => {
      if (
        (key === "speech" && !state.speech16k?.length) ||
        (key === "residual" && !state.residual16k?.length)
      ) {
        return;
      }
      const wasPlaying = state.playing;
      const pos = state.playheadSec;
      state.activeStem = key;
      syncStemAudioElement();
      syncControls();
      drawTimeline();
      if (wasPlaying) startAudition({ fromSec: pos, unmute: false });
    });
  }

  playAuditionBtn.addEventListener("click", () => {
    if (state.playing) stopAudition({ resetToStart: false });
    else startAudition({ fromSec: state.playheadSec, unmute: true });
  });
  stopAuditionBtn.addEventListener("click", () => stopAudition({ resetToStart: true }));
  muteToggleBtn.addEventListener("click", () => {
    state.auditionMuted = !state.auditionMuted;
    stemAudioPlayer.muted = state.auditionMuted;
    if (state.auditionMuted && state.playing) stopAudition({ resetToStart: false });
    syncControls();
  });
  loopSelectionToggle.addEventListener("change", () => {
    state.loopSelection = Boolean(loopSelectionToggle.checked);
    if (state.playing) startAudition({ fromSec: state.selStartSec, unmute: false });
  });

  dlMixWavBtn.addEventListener("click", () => {
    if (!state.mix16k.length) return;
    const wav = encodeWav16BitMono(state.mix16k, STAGE1_RATE);
    triggerBlobDownload("sound-lab-original-mix-16k.wav", wav, "audio/wav");
  });
  dlSpeechWavBtn.addEventListener("click", () => {
    if (!state.speech16k?.length) return;
    const wav = encodeWav16BitMono(state.speech16k, STAGE1_RATE);
    triggerBlobDownload("sound-lab-isolated-speech-16k.wav", wav, "audio/wav");
  });
  dlResidualWavBtn.addEventListener("click", () => {
    if (!state.residual16k?.length) return;
    const wav = encodeWav16BitMono(state.residual16k, STAGE1_RATE);
    triggerBlobDownload("sound-lab-residual-foley-16k.wav", wav, "audio/wav");
  });

  // Canvas pointer scrubbing + brushed window selection
  let brushing = false;
  let brushAnchorSec = 0;

  function clientXToTime(clientX) {
    const rect = timelineCanvas.getBoundingClientRect();
    const geom = computeTimelineGeometry(rect.width || 680, rect.height || 312);
    const ratio = clampNumber(
      (clientX - rect.left - geom.plotX) / Math.max(1, geom.plotW),
      0,
      1,
      0,
    );
    return ratio * state.durationSec;
  }

  timelineCanvas.addEventListener("pointerdown", (e) => {
    if (!state.durationSec || state.hasInputError) return;
    brushing = true;
    brushAnchorSec = clientXToTime(e.clientX);
    state.playheadSec = brushAnchorSec;
    timelineCanvas.setPointerCapture?.(e.pointerId);
    syncControls();
    drawTimeline();
  });

  timelineCanvas.addEventListener("pointermove", (e) => {
    if (!brushing) return;
    const cur = clientXToTime(e.clientX);
    if (Math.abs(cur - brushAnchorSec) >= 0.08) {
      const clamped = clampSelectionRange(brushAnchorSec, cur, state.durationSec);
      state.selStartSec = clamped.start;
      state.selEndSec = clamped.end;
    }
    state.playheadSec = cur;
    syncControls();
    drawTimeline();
  });

  const endBrush = () => {
    brushing = false;
  };
  timelineCanvas.addEventListener("pointerup", endBrush);
  timelineCanvas.addEventListener("pointercancel", endBrush);

  timelineCanvas.addEventListener("keydown", (e) => {
    if (!state.durationSec || state.hasInputError) return;
    if (e.key === " ") {
      e.preventDefault();
      playAuditionBtn.click();
    } else if (e.key === "ArrowLeft" && e.shiftKey) {
      e.preventDefault();
      const c = clampSelectionRange(state.selStartSec, state.selEndSec - 0.25, state.durationSec);
      state.selStartSec = c.start;
      state.selEndSec = c.end;
      syncControls();
      drawTimeline();
    } else if (e.key === "ArrowRight" && e.shiftKey) {
      e.preventDefault();
      const c = clampSelectionRange(state.selStartSec, state.selEndSec + 0.25, state.durationSec);
      state.selStartSec = c.start;
      state.selEndSec = c.end;
      syncControls();
      drawTimeline();
    } else if (e.key === "ArrowLeft") {
      e.preventDefault();
      state.playheadSec = clampNumber(state.playheadSec - 0.5, 0, state.durationSec, 0);
      syncControls();
      drawTimeline();
    } else if (e.key === "ArrowRight") {
      e.preventDefault();
      state.playheadSec = clampNumber(state.playheadSec + 0.5, 0, state.durationSec, 0);
      syncControls();
      drawTimeline();
    } else if (e.key === "Home") {
      e.preventDefault();
      state.playheadSec = 0;
      syncControls();
      drawTimeline();
    } else if (e.key === "End") {
      e.preventDefault();
      state.playheadSec = state.durationSec;
      syncControls();
      drawTimeline();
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
      stopAudition({ resetToStart: true });
      setStatus("Requesting microphone access…");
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
        setStatus("Recording microphone (up to 15s) — click Stop Mic when finished.");
      }
    } catch (err) {
      const msg = err?.name === "NotAllowedError"
        ? "Microphone permission denied. Use a preset scene or upload a local audio file."
        : err?.name === "NotFoundError"
        ? "No microphone device detected. Use a preset scene or upload a local audio file."
        : `Microphone capture failed: ${String(err?.message || err)}`;
      setStatus(msg, "err");
      syncControls();
    }
  });

  // File upload & window drag-drop (preventDefault() without stopPropagation() + capture cleanup)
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
      return;
    }
    const active = document.activeElement;
    if (
      active &&
      (active.tagName === "TEXTAREA" || active.tagName === "INPUT" || active.isContentEditable)
    ) {
      return;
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
  function exportRows() {
    if (state.timelineEvents.length) return state.timelineEvents;
    if (state.selectionResult) {
      const top = state.selectionResult.ranked[0] || { label: "sound", prob: 0, cosine: 0 };
      const runner = state.selectionResult.ranked[1] || { label: "", prob: 0 };
      return [
        {
          index: 1,
          label: "Selection",
          start: state.selectionResult.start,
          end: state.selectionResult.end,
          stem: state.selectionResult.stem,
          vadSpeechRatio: speechOverlapRatio(
            state.selectionResult.start,
            state.selectionResult.end,
            state.vadSummary?.speechRegions || [],
          ),
          topEvent: top.label,
          topProb: top.prob,
          topCosine: top.cosine,
          runnerUp: runner.label,
          runnerUpProb: runner.prob,
          ranked: state.selectionResult.ranked,
        },
      ];
    }
    return [];
  }

  function buildExport(kind) {
    if (state.hasInputError || state.readingFile || !state.mix16k.length) return null;
    const rows = exportRows();
    if (kind === "csv") {
      return {
        filename: "sound-lab-cue-ledger.csv",
        mime: "text/csv;charset=utf-8",
        content: formatCueLedgerCsv(rows),
      };
    }
    if (kind === "txt") {
      return {
        filename: "sound-lab-audacity-labels.txt",
        mime: "text/plain;charset=utf-8",
        content: formatAudacityLabelTrack(rows),
      };
    }
    if (kind === "srt") {
      return {
        filename: "sound-lab-events.srt",
        mime: "application/x-subrip;charset=utf-8",
        content: formatEventSrt(rows),
      };
    }
    return {
      filename: "sound-lab-telemetry.json",
      mime: "application/json;charset=utf-8",
      content: formatSoundLabJson({
        sourceTitle: state.sourceTitle,
        presetId: state.presetId,
        durationSec: state.durationSec,
        tags: state.tags,
        vadThreshold: state.vadThreshold,
        acousticProfile: state.acousticProfile,
        vadSummary: state.vadSummary,
        stemComparisons: state.stemComparisons,
        timelineEvents: state.timelineEvents,
        selectionResult: state.selectionResult,
        timings: state.timings,
        stageInfo: state.stageInfo,
      }),
    };
  }

  copyLedgerBtn.addEventListener("click", async () => {
    const exp = buildExport("csv");
    if (!exp) return;
    try {
      if (!navigator.clipboard?.writeText) {
        throw new Error("Clipboard API unavailable in this browser context.");
      }
      await navigator.clipboard.writeText(exp.content);
      setStatus("Copied OWASP-safe Cue Ledger (.csv) to clipboard.", "ok");
    } catch (err) {
      setStatus(`Clipboard copy failed: ${String(err?.message || err)}`, "err");
    }
  });
  exportCsvBtn.addEventListener("click", () => {
    const exp = buildExport("csv");
    if (exp) triggerBlobDownload(exp.filename, exp.content, exp.mime);
  });
  exportTxtBtn.addEventListener("click", () => {
    const exp = buildExport("txt");
    if (exp) triggerBlobDownload(exp.filename, exp.content, exp.mime);
  });
  exportSrtBtn.addEventListener("click", () => {
    const exp = buildExport("srt");
    if (exp) triggerBlobDownload(exp.filename, exp.content, exp.mime);
  });
  exportJsonBtn.addEventListener("click", () => {
    const exp = buildExport("json");
    if (exp) triggerBlobDownload(exp.filename, exp.content, exp.mime);
  });

  const resizeObserver = typeof ResizeObserver === "function"
    ? new ResizeObserver(() => drawTimeline())
    : null;
  resizeObserver?.observe(timelineCanvas);
  const darkMq = globalThis.matchMedia?.("(prefers-color-scheme: dark)");
  darkMq?.addEventListener?.("change", () => drawTimeline());

  const webMcp = registerSoundLabWebMcpTools({
    getSnapshot: () => ({
      sourceTitle: state.sourceTitle,
      presetId: state.presetId,
      durationSec: state.durationSec,
      activeStem: state.activeStem,
      auditionMuted: state.auditionMuted,
      tags: [...state.tags],
      ready: { ...state.ready },
      acousticProfile: state.acousticProfile,
      vadSummary: state.vadSummary,
      selectionResult: state.selectionResult,
      stemComparisons: state.stemComparisons,
      timelineEvents: state.timelineEvents,
    }),
    selectPreset: (id) => selectPreset(id),
    setTags: (tags) => {
      const next = normalizeEventTags(tags);
      if (next.length < MIN_TAGS) {
        return { ok: false, error: `Provide at least ${MIN_TAGS} distinct tags.` };
      }
      state.tags = next;
      renderTagChips();
      return { ok: true, tags: [...state.tags] };
    },
    analyzeSelection: (s, e) => analyzeSelection(s, e),
    buildExport: (kind) => buildExport(kind),
  });

  window.addEventListener("pagehide", () => {
    state.pageUnloading = true;
    if (state.autoRunTimer) clearTimeout(state.autoRunTimer);
    stopAudition({ resetToStart: false });
    micGuard.abort({ unloaded: true });
    webMcp.cleanup();
    resizeObserver?.disconnect();
    if (sharedAudioCtx) {
      try {
        void sharedAudioCtx.close();
      } catch {
        // Ignore AudioContext close errors.
      }
      sharedAudioCtx = null;
    }
    revokeStemUrls();
    for (const url of [...pendingBlobUrls]) revokeUrl(url);
    clients.stage1.dispose("Page unloading");
    clients.stage2.dispose("Page unloading");
    clients.stage3.dispose("Page unloading");
  });

  // Boot default procedural acoustic testbed scene
  void selectPreset(SOUND_PRESETS[0].id);

  return {
    state,
    clients,
    loaders,
    packBar,
    micGuard,
    selectPreset,
    handleIncomingFiles,
    runSeparationAndVad,
    analyzeSelection,
    compareThreeStemsOnSelection,
    runTimelineSweep,
    cancelActiveRun,
    buildExport,
  };
}
