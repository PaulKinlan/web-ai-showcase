// Subtext & Prosody Coach Controller (/showcases/prosody-coach/, standalone PWA: tone.webai.show)
// Chains 3 CPU WebAssembly audio models (~83.8 MB total) strictly off the main thread:
//   Stage 1: ./voice-reader-worker.js              (pipecat-ai/voice-reader rc6-tiny fp32, 53.38 MB, BSD-2-Clause)
//   Stage 2: ../../models/silero-vad/worker.js     (onnx-community/silero-vad fp32, 2.2 MB, MIT)
//   Stage 3: ../../models/moonshine-tiny/worker.js (onnx-community/moonshine-tiny-ONNX q8, 28.18 MB, MIT)
//
// Zero DOM access at module top level so Node unit tests can import StageWorkerClient,
// WORKER_URLS, isDisposedError, yieldToMain, and registerProsodyCoachWebMcpTools cleanly.

import {
  buildCoachingReportJson,
  buildCoachingReportMarkdown,
  buildSlidingWindows,
  clamp,
  COACH_PRESETS,
  computeWaveformEnvelope,
  evaluateWindowCoaching,
  extractPausesFromVad,
  formatPercent,
  formatTimeSec,
  FULL_PACK_SIZE_MB,
  getPresetById,
  LEDGERED_AUDIO_CLIPS,
  MAX_CLIP_DURATION_SEC,
  MAX_MIC_DURATION_SEC,
  MAX_UPLOAD_BYTES,
  MOONSHINE_SIZE_MB,
  parseWavToMono16k,
  resampleTo16k,
  rmsDb,
  SAMPLE_RATE,
  sanitizePcm,
  SILERO_VAD_SIZE_MB,
  speedResample,
  summarizeSessionCoaching,
  synthesizeProsodyProbe,
  TONE_LABELS,
  VOICE_READER_SARCASM_THRESHOLD,
  VOICE_READER_SIZE_MB,
} from "./prosody-core.mjs";

export const WORKER_URLS = Object.freeze({
  voiceReader: new URL("./voice-reader-worker.js", import.meta.url),
  sileroVad: new URL("../../models/silero-vad/worker.js", import.meta.url),
  moonshine: new URL("../../models/moonshine-tiny/worker.js", import.meta.url),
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

// ── Lifecycle-Safe FIFO Stage Worker Client ──────────────────────────────────

export class StageWorkerClient {
  constructor({
    label,
    workerUrl,
    workerFactory = null,
    resultTypes = ["result"],
    supportsDispose = true,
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
    const loadWaiters = this._loadWaiters.splice(0);
    for (const w of loadWaiters) w.reject(err);

    const queued = this._queue.splice(0);
    for (const q of queued) q.reject(err);

    const pending = [...this._pending.values()];
    this._pending.clear();
    this._inFlight = null;
    for (const p of pending) p.reject(err);
  }

  _onMessage(msg, worker) {
    if (!msg || typeof msg !== "object" || this.worker !== worker) return;

    if (msg.type === "progress") {
      const payload = msg.p || msg;
      const st = String(payload?.status || "");
      if (st === "analyze") {
        if (typeof this.onInferenceProgress === "function") this.onInferenceProgress(payload);
      } else if (typeof this.onProgress === "function") {
        this.onProgress(payload);
      }
      return;
    }

    if (msg.type === "ready") {
      this.ready = true;
      this.readyInfo = msg;
      this._loading = false;
      const waiters = this._loadWaiters.splice(0);
      for (const w of waiters) w.resolve(msg);
      this._drainQueue();
      return;
    }

    if (msg.type === "disposed") return;

    if (msg.type === "error") {
      const err = new Error(msg.message || `${this.label} inference failed`);
      if (msg.id != null && this._pending.has(msg.id)) {
        const entry = this._pending.get(msg.id);
        this._pending.delete(msg.id);
        if (this._inFlight === entry) this._inFlight = null;
        entry.reject(err);
        this._drainQueue();
        return;
      }
      if (this._loading || this._loadWaiters.length > 0) {
        this._loading = false;
        const waiters = this._loadWaiters.splice(0);
        for (const w of waiters) w.reject(err);
        return;
      }
      if (this._inFlight) {
        const cur = this._inFlight;
        this._pending.delete(cur.id);
        this._inFlight = null;
        cur.reject(err);
        this._drainQueue();
      }
      return;
    }

    if (this._resultTypes.has(msg.type)) {
      let entry = null;
      if (msg.id != null && this._pending.has(msg.id)) {
        entry = this._pending.get(msg.id);
        this._pending.delete(msg.id);
      } else if (this._inFlight) {
        entry = this._inFlight;
        this._pending.delete(entry.id);
      }
      if (entry) {
        if (this._inFlight === entry) this._inFlight = null;
        entry.resolve(msg);
        this._drainQueue();
      }
    }
  }

  _drainQueue() {
    if (this._inFlight || this._queue.length === 0) return;
    const next = this._queue.shift();
    if (!this.worker || !this.ready) {
      next.reject(makeDisposedError(`${this.label} released before request started`));
      this._drainQueue();
      return;
    }
    const id = ++this._id;
    const entry = { id, resolve: next.resolve, reject: next.reject };
    this._inFlight = entry;
    this._pending.set(id, entry);
    try {
      this.worker.postMessage({ ...next.payload, id }, next.transfer || []);
    } catch (err) {
      this._pending.delete(id);
      this._inFlight = null;
      next.reject(err instanceof Error ? err : new Error(String(err)));
      this._drainQueue();
    }
  }

  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) return Promise.resolve(this.readyInfo || { device: "wasm" });
    const worker = this._ensureWorker();
    const shouldPost = !this._loading;
    this._loading = true;
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (shouldPost) {
        try {
          worker.postMessage({ type: "load" });
        } catch (err) {
          this._loading = false;
          const waiters = this._loadWaiters.splice(0);
          for (const w of waiters) w.reject(err);
        }
      }
    });
  }

  request(payload, transfer = []) {
    if (!this.worker || !this.ready) {
      return Promise.reject(makeDisposedError(`${this.label} is not loaded yet`));
    }
    return new Promise((resolve, reject) => {
      this._queue.push({ payload, transfer, resolve, reject });
      this._drainQueue();
    });
  }

  async dispose(reason = "Model released from memory") {
    this.disposeSeq += 1;
    const prev = this.worker;
    this._teardown(prev, makeDisposedError(reason), { sendDispose: true });
  }
}

// ── WebMCP Imperative Tool Registration (agentic-javascript-tools) ───────────

export function registerProsodyCoachWebMcpTools(handlers, contextOverride = null) {
  const ctx =
    contextOverride ||
    (typeof document !== "undefined" && document.modelContext) ||
    (typeof navigator !== "undefined" && navigator.modelContext) ||
    null;

  if (!ctx || typeof ctx.registerTool !== "function") {
    return { registered: [], cleanup: () => {} };
  }

  const ac = new AbortController();
  const defs = [
    {
      name: "inspect_prosody_coach",
      description:
        "Inspect current Subtext & Prosody Coach preset, sliding-window tone/sarcasm/arousal/speech-rate readouts, Silero VAD pauses, and Word-vs-Tone mismatch flags.",
      inputSchema: { type: "object", properties: {} },
      annotations: { readOnlyHint: true },
      execute() {
        return handlers.getState();
      },
    },
    {
      name: "set_prosody_coach_controls",
      description:
        "Switch starter preset, change timeline view mode (timeline | quadrant | cadence), or adjust calibration thresholds (stepSec, sarcasmThreshold, minPauseGapSec).",
      inputSchema: {
        type: "object",
        properties: {
          presetId: { type: "string", enum: COACH_PRESETS.map((p) => p.id) },
          viewMode: { type: "string", enum: ["timeline", "quadrant", "cadence"] },
          stepSec: { type: "number", minimum: 1.0, maximum: 4.0 },
          sarcasmThreshold: { type: "number", minimum: 0.04, maximum: 0.35 },
          minPauseGapSec: { type: "number", minimum: 0.25, maximum: 1.0 },
        },
      },
      execute(input) {
        return handlers.applyControls(input || {});
      },
    },
    {
      name: "export_prosody_coaching_report",
      description:
        "Export the timestamped Subtext & Prosody Coaching Report as Markdown (.md) or OWASP-safe structured telemetry (.json).",
      inputSchema: {
        type: "object",
        properties: {
          format: { type: "string", enum: ["md", "json"] },
        },
      },
      annotations: { readOnlyHint: true },
      execute(input) {
        return handlers.exportReport(input?.format === "json" ? "json" : "md");
      },
    },
  ];

  const registered = [];
  for (const def of defs) {
    try {
      ctx.registerTool(def, { signal: ac.signal });
      registered.push(def.name);
    } catch {
      // Ignore duplicate/unsupported registration outside WebMCP-enabled browsers.
    }
  }

  return {
    registered,
    cleanup() {
      ac.abort();
    },
  };
}

// ── Main Interactive Coaching Desk Controller ────────────────────────────────

export function initProsodyCoach({
  createModelLoader,
  createModelPack,
  initStudioBar,
  hydrateShowCode,
  doc = document,
}) {
  if (typeof initStudioBar === "function") initStudioBar();
  if (typeof hydrateShowCode === "function") hydrateShowCode();

  // DOM References
  const workspaceFrame = doc.getElementById("workspaceFrame");
  const presetStrip = doc.getElementById("presetStrip");
  const audioFileInput = doc.getElementById("audioFileInput");
  const recordMicBtn = doc.getElementById("recordMicBtn");
  const runCoachBtn = doc.getElementById("runCoachBtn");

  const viewModeGroup = doc.getElementById("viewModeGroup");
  const scopeModeReadout = doc.getElementById("scopeModeReadout");
  const scopeSignalReadout = doc.getElementById("scopeSignalReadout");
  const timelineCanvas = doc.getElementById("timelineCanvas");
  const timelineFallback = doc.getElementById("timelineFallback");
  const timelineLegend = doc.getElementById("timelineLegend");

  const playBtn = doc.getElementById("playBtn");
  const stopBtn = doc.getElementById("stopBtn");
  const loopBtn = doc.getElementById("loopBtn");
  const activeWindowTag = doc.getElementById("activeWindowTag");
  const timeReadout = doc.getElementById("timeReadout");

  const stepRange = doc.getElementById("stepRange");
  const stepOut = doc.getElementById("stepOut");
  const sarcasmRange = doc.getElementById("sarcasmRange");
  const sarcasmOut = doc.getElementById("sarcasmOut");
  const pauseRange = doc.getElementById("pauseRange");
  const pauseOut = doc.getElementById("pauseOut");

  const coachStatus = doc.getElementById("coachStatus");
  const pipelineProgress = doc.getElementById("pipelineProgress");
  const sourceCredit = doc.getElementById("sourceCredit");

  const previewReportBtn = doc.getElementById("previewReportBtn");
  const exportMdBtn = doc.getElementById("exportMdBtn");
  const exportJsonBtn = doc.getElementById("exportJsonBtn");

  const summaryBadge = doc.getElementById("summaryBadge");
  const metricToneVal = doc.getElementById("metricToneVal");
  const metricMismatchVal = doc.getElementById("metricMismatchVal");
  const metricRateVal = doc.getElementById("metricRateVal");
  const metricVadVal = doc.getElementById("metricVadVal");
  const coachingTakeaway = doc.getElementById("coachingTakeaway");

  const radarQuadrantTag = doc.getElementById("radarQuadrantTag");
  const radarCanvas = doc.getElementById("radarCanvas");
  const radarFallback = doc.getElementById("radarFallback");
  const toneBarList = doc.getElementById("toneBarList");
  const miniSarcasmCell = doc.getElementById("miniSarcasmCell");
  const miniSarcasmVal = doc.getElementById("miniSarcasmVal");
  const miniArousalVal = doc.getElementById("miniArousalVal");
  const miniRateCell = doc.getElementById("miniRateCell");
  const miniRateVal = doc.getElementById("miniRateVal");
  const miniLaughVal = doc.getElementById("miniLaughVal");

  const ledgerFilterGroup = doc.getElementById("ledgerFilterGroup");
  const windowLedger = doc.getElementById("windowLedger");

  const diagVoiceReader = doc.getElementById("diagVoiceReader");
  const diagVad = doc.getElementById("diagVad");
  const diagMoonshine = doc.getElementById("diagMoonshine");
  const diagIntegrity = doc.getElementById("diagIntegrity");

  const loaderVoiceReaderMount = doc.getElementById("loader-voice-reader");
  const loaderVadMount = doc.getElementById("loader-vad");
  const loaderMoonshineMount = doc.getElementById("loader-moonshine");
  const packMount = doc.querySelector("[data-model-pack]");

  const exportDialog = doc.getElementById("exportDialog");
  const exportDialogPreview = doc.getElementById("exportDialogPreview");
  const dialogTabMd = doc.getElementById("dialogTabMd");
  const dialogTabJson = doc.getElementById("dialogTabJson");
  const copyReportDialogBtn = doc.getElementById("copyReportDialogBtn");
  const downloadMdDialogBtn = doc.getElementById("downloadMdDialogBtn");
  const downloadJsonDialogBtn = doc.getElementById("downloadJsonDialogBtn");
  const exportDialogCloseBtn = doc.getElementById("exportDialogCloseBtn");
  const exportDialogDoneBtn = doc.getElementById("exportDialogDoneBtn");

  // Application State
  const state = {
    presetId: COACH_PRESETS[0].id,
    sourceLabel: COACH_PRESETS[0].label,
    sourceAttribution: LEDGERED_AUDIO_CLIPS.jfk.attribution,
    rawClips: new Map(), // clipKey -> Float32Array @ 16 kHz
    pcm: null,
    durationSec: 0,
    envelope: null,

    // Calibration controls
    viewMode: "timeline", // timeline | quadrant | cadence
    ledgerFilter: "all", // all | flagged
    stepSec: 2.0,
    sarcasmThreshold: VOICE_READER_SARCASM_THRESHOLD, // 0.0679 rc6-tiny default
    minPauseGapSec: 0.4,
    dialogFormat: "md",

    // Real 3-stage outputs (null until neural inference finishes — never faked!)
    vadRaw: null, // { probs, frameSec, segments, ms, durationS, speechRatio }
    vadSummary: null,
    rawReadings: null, // Pipecat Voice Reader per-window outputs
    rawTranscripts: null, // Moonshine Tiny per-window text strings
    turns: [], // evaluated coaching turns
    summary: null,
    selectedWindowIdx: 0,

    // Playback & live mic state
    audioCtx: null,
    playHandle: null,
    playheadSec: 0,
    loopPlayback: false,
    rafId: 0,

    recording: false,
    micStream: null,
    micRecorder: null,
    micChunks: [],
    micTimerId: 0,
    micStartMs: 0,
    micAnalyser: null,
    micAnimId: 0,
    micLiveDb: -60,

    // Worker & pipeline lifecycle
    busy: false,
    epoch: 0,
    ready: { voiceReader: false, sileroVad: false, moonshine: false },
    timings: {
      voiceReaderMs: 0,
      avgWindowMs: 0,
      vadMs: 0,
      moonshineMs: 0,
      nanCount: 0,
    },
  };

  // Worker Clients
  const voiceReaderClient = new StageWorkerClient({
    label: "Pipecat Voice Reader",
    workerUrl: WORKER_URLS.voiceReader,
    resultTypes: ["result"],
    supportsDispose: true,
  });
  const sileroVadClient = new StageWorkerClient({
    label: "Silero VAD v5",
    workerUrl: WORKER_URLS.sileroVad,
    resultTypes: ["result"],
    supportsDispose: false,
  });
  const moonshineClient = new StageWorkerClient({
    label: "Moonshine Tiny ASR",
    workerUrl: WORKER_URLS.moonshine,
    resultTypes: ["result"],
    supportsDispose: true,
  });

  function setStatus(text, tone = "") {
    coachStatus.textContent = text;
    coachStatus.className = tone ? `status ${tone}` : "status";
  }

  function setProgress(pct) {
    if (pct == null || pct < 0) {
      pipelineProgress.hidden = true;
      pipelineProgress.value = 0;
    } else {
      pipelineProgress.hidden = false;
      pipelineProgress.value = clamp(Math.round(pct), 0, 100);
    }
  }

  function readThemeTokens() {
    const cs = getComputedStyle(doc.documentElement);
    return {
      bg: cs.getPropertyValue("--bg-raised").trim() || "rgb(255 255 255)",
      bgSub: cs.getPropertyValue("--bg-secondary").trim() || "rgb(242 239 232)",
      ink: cs.getPropertyValue("--color").trim() || "rgb(25 24 22)",
      muted: cs.getPropertyValue("--muted").trim() || "rgb(87 83 78)",
      border: cs.getPropertyValue("--border").trim() || "rgb(226 221 211)",
      accent: cs.getPropertyValue("--accent").trim() || "rgb(63 53 232)",
      good: cs.getPropertyValue("--good").trim() || "rgb(21 108 50)",
      bad: cs.getPropertyValue("--bad").trim() || "rgb(180 35 24)",
      warn: cs.getPropertyValue("--warn").trim() || "rgb(138 90 0)",
      mono: cs.getPropertyValue("--font-mono").trim() || "ui-monospace, monospace",
      body: cs.getPropertyValue("--font-body").trim() || "system-ui, sans-serif",
    };
  }

  function toneColor(toneLabel, tokens) {
    if (toneLabel === "positive") return tokens.good;
    if (toneLabel === "frustrated") return tokens.bad;
    if (toneLabel === "sad") return tokens.accent;
    return tokens.muted;
  }

  // ── Tone Distribution Bars (Safe DOM Construction) ──────────────────────────
  const toneBarRefs = new Map();
  function buildToneBars() {
    const frag = doc.createDocumentFragment();
    for (const key of TONE_LABELS) {
      const li = doc.createElement("li");
      li.className = "pc-tone-row";

      const name = doc.createElement("span");
      name.className = "pc-tone-name";
      name.textContent = key;

      const track = doc.createElement("div");
      track.className = "pc-tone-track";
      const fill = doc.createElement("div");
      fill.className = `pc-tone-fill is-${key}`;
      track.append(fill);

      const val = doc.createElement("span");
      val.className = "pc-tone-val";
      val.textContent = "—";

      li.append(name, track, val);
      frag.append(li);
      toneBarRefs.set(key, { fill, val });
    }
    toneBarList.replaceChildren(frag);
  }
  buildToneBars();

  // ── Preset Cartridge Buttons ────────────────────────────────────────────────
  function renderPresetButtons() {
    const frag = doc.createDocumentFragment();
    for (const preset of COACH_PRESETS) {
      const btn = doc.createElement("button");
      btn.type = "button";
      btn.className = "pc-preset-btn";
      btn.dataset.preset = preset.id;
      btn.setAttribute("aria-pressed", String(state.presetId === preset.id));

      const strong = doc.createElement("strong");
      strong.textContent = preset.label;
      const sub = doc.createElement("span");
      sub.textContent = preset.subtitle;
      btn.append(strong, sub);

      btn.addEventListener("click", () => {
        void selectPreset(preset.id);
      });
      frag.append(btn);
    }
    presetStrip.replaceChildren(frag);
  }

  // ── Audio Fixture Loading, Custom Upload & Live Mic Practice ───────────────

  async function fetchLedgeredClip(clipKey) {
    if (state.rawClips.has(clipKey)) return state.rawClips.get(clipKey);
    const meta = LEDGERED_AUDIO_CLIPS[clipKey];
    if (!meta) throw new Error(`Unknown clip key: ${clipKey}`);
    const url = new URL(meta.path, import.meta.url);
    const resp = await fetch(url);
    if (!resp.ok) throw new Error(`Failed to fetch starter audio (${resp.status})`);
    const ab = await resp.arrayBuffer();
    const decoded = parseWavToMono16k(ab);
    state.rawClips.set(clipKey, decoded.pcm);
    return decoded.pcm;
  }

  function clearAnalysisResults() {
    state.vadRaw = null;
    state.vadSummary = null;
    state.rawReadings = null;
    state.rawTranscripts = null;
    state.turns = [];
    state.summary = null;
    state.selectedWindowIdx = 0;
  }

  function loadClipIntoDesk(pcm, { presetId, label, attribution, statusMsg }) {
    stopPlayback({ resetHead: true });
    const { pcm: clean } = sanitizePcm(pcm);
    const maxSamples = Math.round(MAX_CLIP_DURATION_SEC * SAMPLE_RATE);
    const bounded = clean.length > maxSamples ? clean.subarray(0, maxSamples) : clean;

    state.presetId = presetId;
    state.sourceLabel = label;
    state.sourceAttribution = attribution;
    state.pcm = bounded;
    state.durationSec = bounded.length / SAMPLE_RATE;
    state.envelope = computeWaveformEnvelope(bounded, 320);
    state.playheadSec = 0;
    clearAnalysisResults();

    if (statusMsg) setStatus(statusMsg);
    renderPresetButtons();
    syncUi();
  }

  async function selectPreset(presetId) {
    const preset = getPresetById(presetId);
    const myEpoch = ++state.epoch;
    stopMicCapture();
    setStatus(`Loading ${preset.label}…`);
    try {
      let pcm;
      let attribution;
      if (preset.kind === "procedural") {
        pcm = synthesizeProsodyProbe();
        attribution =
          "Deterministic client-side Web Audio formant cadence probe (zero external audio files; ideal for pause-timing & synthetic-speech honesty checks).";
      } else {
        const base = await fetchLedgeredClip(preset.clipKey);
        if (myEpoch !== state.epoch) return;
        pcm = preset.speedRate !== 1.0 ? speedResample(base, preset.speedRate) : base.slice();
        attribution = LEDGERED_AUDIO_CLIPS[preset.clipKey].attribution;
      }

      loadClipIntoDesk(pcm, {
        presetId: preset.id,
        label: preset.label,
        attribution,
        statusMsg: allModelsReady()
          ? `${preset.label} loaded (${(pcm.length / SAMPLE_RATE).toFixed(1)} s). Press Run Prosody Coach to analyze.`
          : `${preset.label} loaded (${(pcm.length / SAMPLE_RATE).toFixed(1)} s). Press Download & Coach (~${FULL_PACK_SIZE_MB.toFixed(1)} MB) to run all 3 local models.`,
      });
    } catch (err) {
      if (myEpoch !== state.epoch) return;
      setStatus(`Could not load starter audio: ${err?.message || err}`, "err");
    }
  }

  async function decodeAudioFileTo16k(file) {
    if (!file) throw new Error("No audio file provided.");
    if (file.size > MAX_UPLOAD_BYTES) {
      throw new Error(`Audio file exceeds ${(MAX_UPLOAD_BYTES / 1e6).toFixed(0)} MB limit.`);
    }
    const ab = await file.arrayBuffer();
    try {
      return parseWavToMono16k(ab).pcm;
    } catch {
      const AC = globalThis.AudioContext || globalThis.webkitAudioContext;
      if (!AC) throw new Error("Browser Web Audio decoder is unavailable.");
      const ctx = new AC();
      try {
        const audioBuf = await ctx.decodeAudioData(ab.slice(0));
        const ch0 = audioBuf.getChannelData(0);
        const mono = new Float32Array(audioBuf.length);
        if (audioBuf.numberOfChannels === 1) {
          mono.set(ch0);
        } else {
          for (let c = 0; c < audioBuf.numberOfChannels; c++) {
            const ch = audioBuf.getChannelData(c);
            for (let i = 0; i < audioBuf.length; i++) mono[i] += ch[i] / audioBuf.numberOfChannels;
          }
        }
        return resampleTo16k(mono, audioBuf.sampleRate);
      } finally {
        await ctx.close?.().catch(() => {});
      }
    }
  }

  async function handleUploadedFile(file) {
    stopMicCapture();
    const myEpoch = ++state.epoch;
    setStatus(`Decoding ${file.name} locally…`);
    try {
      const pcm = await decodeAudioFileTo16k(file);
      if (myEpoch !== state.epoch) return;
      if (pcm.length < Math.round(0.4 * SAMPLE_RATE)) {
        throw new Error("Clip is shorter than 0.4 s — please provide at least one spoken phrase.");
      }
      loadClipIntoDesk(pcm, {
        presetId: "custom-upload",
        label: file.name,
        attribution: `Local uploaded recording (${file.name}, ${(pcm.length / SAMPLE_RATE).toFixed(1)} s @ 16 kHz mono — never leaves your device).`,
        statusMsg: `Loaded ${file.name} (${(pcm.length / SAMPLE_RATE).toFixed(1)} s). Press ${allModelsReady() ? "Run Prosody Coach" : `Download & Coach (~${FULL_PACK_SIZE_MB.toFixed(1)} MB)`} to analyze.`,
      });
    } catch (err) {
      if (myEpoch !== state.epoch) return;
      setStatus(`Audio upload error: ${err?.message || err}`, "err");
    }
  }

  function stopMicCapture() {
    if (state.micTimerId) {
      clearTimeout(state.micTimerId);
      state.micTimerId = 0;
    }
    if (state.micAnimId) {
      cancelAnimationFrame(state.micAnimId);
      state.micAnimId = 0;
    }
    if (state.micRecorder && state.micRecorder.state !== "inactive") {
      try {
        state.micRecorder.stop();
      } catch {
        // Ignore recorder stop errors.
      }
    }
    if (state.micStream) {
      for (const t of state.micStream.getTracks()) t.stop();
      state.micStream = null;
    }
    state.micRecorder = null;
    state.micAnalyser = null;
    state.recording = false;
  }

  async function toggleMicPractice() {
    if (state.recording) {
      if (state.micRecorder && state.micRecorder.state !== "inactive") {
        state.micRecorder.stop();
      } else {
        stopMicCapture();
        syncUi();
      }
      return;
    }

    if (!navigator.mediaDevices || typeof navigator.mediaDevices.getUserMedia !== "function") {
      setStatus(
        "Microphone capture is unavailable in this browser context. Use a starter clip or Upload Audio instead.",
        "err",
      );
      return;
    }

    stopPlayback({ resetHead: false });
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const AC = globalThis.AudioContext || globalThis.webkitAudioContext;
      const ctx = new AC();
      const src = ctx.createMediaStreamSource(stream);
      const analyser = ctx.createAnalyser();
      analyser.fftSize = 1024;
      src.connect(analyser);

      const recorder = new MediaRecorder(stream);
      const chunks = [];
      state.micStream = stream;
      state.micRecorder = recorder;
      state.micChunks = chunks;
      state.micAnalyser = analyser;
      state.micStartMs = performance.now();
      state.recording = true;
      syncUi();

      const levelBuf = new Float32Array(analyser.fftSize);
      const tickVu = () => {
        if (!state.recording || !state.micAnalyser) return;
        state.micAnalyser.getFloatTimeDomainData(levelBuf);
        state.micLiveDb = rmsDb(levelBuf);
        const elapsed = (performance.now() - state.micStartMs) / 1000;
        setStatus(
          `Recording practice take (${elapsed.toFixed(1)}s / ${MAX_MIC_DURATION_SEC}s · ${state.micLiveDb.toFixed(0)} dBFS) — click Stop Recording when done.`,
        );
        state.micAnimId = requestAnimationFrame(tickVu);
      };
      state.micAnimId = requestAnimationFrame(tickVu);

      recorder.addEventListener("dataavailable", (ev) => {
        if (ev.data && ev.data.size > 0) chunks.push(ev.data);
      });

      recorder.addEventListener("stop", async () => {
        const mime = recorder.mimeType || "audio/webm";
        stopMicCapture();
        await ctx.close?.().catch(() => {});
        syncUi();
        if (!chunks.length) {
          setStatus("Microphone recording ended with no audio captured.", "err");
          return;
        }
        try {
          const blob = new Blob(chunks, { type: mime });
          const file = new File([blob], "mic-practice-take.webm", { type: mime });
          const pcm = await decodeAudioFileTo16k(file);
          loadClipIntoDesk(pcm, {
            presetId: "mic-practice",
            label: "Live Mic Practice Take",
            attribution: `Recorded locally via microphone (${(pcm.length / SAMPLE_RATE).toFixed(1)} s @ 16 kHz mono — zero bytes uploaded).`,
            statusMsg: `Captured ${(pcm.length / SAMPLE_RATE).toFixed(1)} s practice take. Press ${allModelsReady() ? "Run Prosody Coach" : `Download & Coach (~${FULL_PACK_SIZE_MB.toFixed(1)} MB)`} to coach your delivery.`,
          });
        } catch (err) {
          setStatus(`Could not decode recorded take: ${err?.message || err}`, "err");
        }
      });

      recorder.start();
      state.micTimerId = setTimeout(() => {
        if (state.recording && recorder.state !== "inactive") recorder.stop();
      }, MAX_MIC_DURATION_SEC * 1000);
    } catch (err) {
      stopMicCapture();
      syncUi();
      setStatus(
        `Microphone access unavailable or denied (${err?.name || "PermissionError"}). Use a starter clip or Upload Audio.`,
        "err",
      );
    }
  }

  // ── Web Audio Playback & Synced Playhead ────────────────────────────────────

  function ensureAudioContext() {
    if (!state.audioCtx) {
      const AC = globalThis.AudioContext || globalThis.webkitAudioContext;
      if (AC) state.audioCtx = new AC();
    }
    return state.audioCtx;
  }

  function stopPlayback({ resetHead = false } = {}) {
    if (state.rafId) {
      cancelAnimationFrame(state.rafId);
      state.rafId = 0;
    }
    if (state.playHandle) {
      try {
        state.playHandle.src.onended = null;
        state.playHandle.src.stop();
      } catch {
        // Ignore already-stopped source.
      }
      state.playHandle = null;
    }
    if (resetHead) state.playheadSec = 0;
    syncUi();
  }

  async function togglePlayback() {
    if (!state.pcm || state.pcm.length === 0) return;
    if (state.playHandle) {
      stopPlayback({ resetHead: false });
      return;
    }
    const ctx = ensureAudioContext();
    if (!ctx) {
      setStatus("Web Audio playback is unavailable in this browser.", "err");
      return;
    }
    if (ctx.state === "suspended") await ctx.resume();

    const buf = ctx.createBuffer(1, state.pcm.length, SAMPLE_RATE);
    buf.getChannelData(0).set(state.pcm);
    const src = ctx.createBufferSource();
    src.buffer = buf;
    src.loop = state.loopPlayback;
    src.connect(ctx.destination);

    const startOffset = state.playheadSec >= state.durationSec - 0.08 ? 0 : state.playheadSec;
    const startTime = ctx.currentTime;
    src.start(0, startOffset);

    state.playHandle = { src, startTime, startOffset };
    src.onended = () => {
      if (state.playHandle && state.playHandle.src === src && !state.loopPlayback) {
        state.playHandle = null;
        state.playheadSec = state.durationSec;
        syncUi();
      }
    };

    const tick = () => {
      if (!state.playHandle || !state.audioCtx) return;
      const elapsed = state.audioCtx.currentTime - state.playHandle.startTime;
      const rawPos = state.playHandle.startOffset + elapsed;
      state.playheadSec = state.loopPlayback
        ? rawPos % Math.max(0.01, state.durationSec)
        : clamp(rawPos, 0, state.durationSec);
      selectWindowForTime(state.playheadSec);
      paintTimelineCanvas();
      paintRadarCanvas();
      timeReadout.textContent = `${formatTimeSec(state.playheadSec)} / ${formatTimeSec(state.durationSec)}`;
      state.rafId = requestAnimationFrame(tick);
    };
    state.rafId = requestAnimationFrame(tick);
    syncUi();
  }

  function selectWindowForTime(sec) {
    if (!state.turns.length) return;
    let bestIdx = 0;
    let bestDist = Infinity;
    for (let i = 0; i < state.turns.length; i++) {
      const t = state.turns[i];
      const dist = Math.abs(t.centerSec - sec);
      if (dist < bestDist) {
        bestDist = dist;
        bestIdx = i;
      }
    }
    if (bestIdx !== state.selectedWindowIdx) {
      state.selectedWindowIdx = bestIdx;
      updateActiveWindowReadouts();
      highlightSelectedLedgerCard();
    }
  }

  // ── Recalculate Coaching Evaluations Without Re-running Neural Models ───────

  function recomputeCoachingEvaluations() {
    if (!state.rawReadings || !state.rawTranscripts) return;
    const vadSummary = extractPausesFromVad(
      state.vadRaw?.segments || [],
      state.durationSec,
      state.minPauseGapSec,
    );
    state.vadSummary = vadSummary;

    state.turns = state.rawReadings.map((reading, i) => {
      const pausesInWindow = vadSummary.pauses.filter(
        (p) => p.startSec >= reading.startSec && p.endSec <= reading.endSec,
      );
      return evaluateWindowCoaching(
        {
          index: reading.index,
          startSec: reading.startSec,
          endSec: reading.endSec,
          centerSec: Number(((reading.startSec + reading.endSec) / 2).toFixed(2)),
        },
        state.rawTranscripts[i] || "",
        reading,
        pausesInWindow,
        { sarcasmThreshold: state.sarcasmThreshold },
      );
    });
    state.summary = summarizeSessionCoaching(state.turns, vadSummary);
    state.selectedWindowIdx = clamp(state.selectedWindowIdx, 0, Math.max(0, state.turns.length - 1));
  }

  // ── Shared Model Loaders + Model Pack (Literal modelIds, tuckIndividual) ────

  function allModelsReady() {
    return state.ready.voiceReader && state.ready.sileroVad && state.ready.moonshine;
  }

  const voiceReaderLoader = createModelLoader({
    mount: loaderVoiceReaderMount,
    group: false,
    label: "Stage 1 · Pipecat Voice Reader rc6-tiny",
    model: {
      modelId: "pipecat-ai/voice-reader",
      runtime: "onnxruntime-web",
      dtype: "fp32",
      sizeMB: VOICE_READER_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => voiceReaderClient.load(onProgress),
    onReady: () => {
      state.ready.voiceReader = true;
      syncUi();
    },
    onError: (err) => {
      state.ready.voiceReader = false;
      setStatus(`Voice Reader load error: ${String(err?.message || err)}`, "err");
      syncUi();
    },
    dispose: () => voiceReaderClient.dispose("Pipecat Voice Reader released from memory"),
    onDispose: () => {
      state.ready.voiceReader = false;
      syncUi();
    },
  });

  const sileroVadLoader = createModelLoader({
    mount: loaderVadMount,
    group: false,
    label: "Stage 2 · Silero VAD v5",
    model: {
      modelId: "onnx-community/silero-vad",
      runtime: "onnxruntime-web",
      dtype: "fp32",
      sizeMB: SILERO_VAD_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => sileroVadClient.load(onProgress),
    onReady: () => {
      state.ready.sileroVad = true;
      syncUi();
    },
    onError: (err) => {
      state.ready.sileroVad = false;
      setStatus(`Silero VAD load error: ${String(err?.message || err)}`, "err");
      syncUi();
    },
    dispose: () => sileroVadClient.dispose("Silero VAD released from memory"),
    onDispose: () => {
      state.ready.sileroVad = false;
      syncUi();
    },
  });

  const moonshineLoader = createModelLoader({
    mount: loaderMoonshineMount,
    group: false,
    label: "Stage 3 · Moonshine Tiny ASR",
    model: {
      modelId: "onnx-community/moonshine-tiny-ONNX",
      runtime: "transformers.js",
      dtype: "q8",
      sizeMB: MOONSHINE_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => moonshineClient.load(onProgress),
    onReady: () => {
      state.ready.moonshine = true;
      syncUi();
    },
    onError: (err) => {
      state.ready.moonshine = false;
      setStatus(`Moonshine Tiny load error: ${String(err?.message || err)}`, "err");
      syncUi();
    },
    dispose: () => moonshineClient.dispose("Moonshine Tiny released from memory"),
    onDispose: () => {
      state.ready.moonshine = false;
      syncUi();
    },
  });

  const modelPack =
    packMount && typeof createModelPack === "function"
      ? createModelPack({
        mount: packMount,
        loaders: [voiceReaderLoader, sileroVadLoader, moonshineLoader],
        title: `Prosody Coach Engine (~${FULL_PACK_SIZE_MB.toFixed(1)} MB CPU WASM · 3 Models)`,
        description:
          "Cached privately in your browser for Pipecat Voice Reader rc6-tiny prosody scoring, Silero VAD v5 pause tracking, and Moonshine Tiny English transcription.",
        tuckIndividual: true,
      })
      : null;

  modelPack?.subscribe?.(() => {
    syncUi();
  });

  function waitUntilNotChecking(controller, timeoutMs = 4500) {
    const snap = controller?.getSnapshot?.();
    if (!snap || snap.state !== "checking") return Promise.resolve(snap);
    return new Promise((resolve) => {
      let done = false;
      let unsub = () => {};
      const finish = (nextSnap) => {
        if (done) return;
        done = true;
        clearTimeout(timer);
        unsub();
        resolve(nextSnap);
      };
      const timer = setTimeout(() => finish(controller?.getSnapshot?.()), timeoutMs);
      unsub =
        controller.subscribe?.((nextSnap) => {
          if (nextSnap && nextSnap.state !== "checking") finish(nextSnap);
        }) || (() => {});
    });
  }

  async function ensurePackReady() {
    if (allModelsReady()) return true;
    if (!modelPack) return false;
    setStatus(
      `Downloading & initializing 3 local CPU WASM models (~${FULL_PACK_SIZE_MB.toFixed(1)} MB)…`,
    );
    setProgress(5);
    await waitUntilNotChecking(modelPack);
    if (allModelsReady()) return true;

    const unsub =
      modelPack.subscribe?.((snap) => {
        if (!snap || !state.busy) return;
        if (Number.isFinite(snap.overallPct) && snap.overallPct > 0) {
          setProgress(Math.round(snap.overallPct * 0.45));
        }
        if (snap.statusText && snap.state === "busy") {
          setStatus(snap.statusText);
        }
      }) || (() => {});
    try {
      await modelPack.triggerPrimaryAction();
    } finally {
      unsub();
    }
    return allModelsReady();
  }

  // ── Full 3-Stage Chained Speech Coaching Pipeline ───────────────────────────

  async function runCoachingPipeline() {
    if (state.busy || !state.pcm || state.pcm.length === 0) return;
    stopPlayback({ resetHead: false });
    const myEpoch = ++state.epoch;
    state.busy = true;
    syncUi();

    try {
      const packOk = await ensurePackReady();
      if (!packOk || myEpoch !== state.epoch) {
        if (myEpoch === state.epoch) {
          setStatus("Model pack did not finish initializing. Check #engine-models below and retry.", "err");
        }
        return;
      }

      const windows = buildSlidingWindows(state.durationSec, { stepSec: state.stepSec });

      // Stage 2: Silero VAD v5 speech activity & pause boundaries
      setStatus("Step 1/3 · Detecting speech turns & hesitation gaps (Silero VAD v5)…");
      setProgress(48);
      const vadPcm = state.pcm.slice();
      const vadRes = await sileroVadClient.request(
        {
          type: "run",
          pcm: vadPcm,
          opts: { threshold: 0.45, minSpeechMs: 220, minSilenceMs: 120, speechPadMs: 30 },
        },
        [vadPcm.buffer],
      );
      if (myEpoch !== state.epoch) return;
      state.vadRaw = vadRes;
      state.timings.vadMs = vadRes.ms || 0;

      await yieldToMain();
      if (myEpoch !== state.epoch) return;

      // Stage 1: Pipecat Voice Reader rc6-tiny across all sliding 8s windows
      setStatus(`Step 2/3 · Scoring vocal tone, sarcasm & speech rate across ${windows.length} window${windows.length > 1 ? "s" : ""} (Pipecat Voice Reader)…`);
      setProgress(62);
      voiceReaderClient.onInferenceProgress = (p) => {
        if (myEpoch === state.epoch && Number.isFinite(p?.progress)) {
          setProgress(62 + p.progress * 0.18);
        }
      };
      const vrPcm = state.pcm.slice();
      const vrRes = await voiceReaderClient.request(
        { type: "analyzeWindows", pcm: vrPcm, windows },
        [vrPcm.buffer],
      );
      if (myEpoch !== state.epoch) return;
      state.rawReadings = vrRes.readings || [];
      state.timings.voiceReaderMs = vrRes.totalMs || 0;
      state.timings.avgWindowMs = vrRes.avgWindowMs || 0;
      state.timings.nanCount = vrRes.nanCount || 0;

      await yieldToMain();
      if (myEpoch !== state.epoch) return;

      // Stage 3: Moonshine Tiny English ASR per sliding window (Silero VAD trims leading/trailing dead air)
      setStatus(`Step 3/3 · Transcribing ${windows.length} sliding window${windows.length > 1 ? "s" : ""} (Moonshine Tiny)…`);
      const vadSegments = Array.isArray(vadRes?.segments) ? vadRes.segments : [];
      const transcripts = [];
      let moonshineTotalMs = 0;
      for (let i = 0; i < windows.length; i++) {
        if (myEpoch !== state.epoch) return;
        const w = windows[i];
        // Trim leading/trailing silence inside [w.startSec, w.endSec] using Silero VAD segments
        let asrStartSec = w.startSec;
        let asrEndSec = w.endSec;
        const overlapping = vadSegments.filter((seg) => seg.end > w.startSec + 0.05 && seg.start < w.endSec - 0.05);
        if (overlapping.length > 0) {
          asrStartSec = Math.max(w.startSec, overlapping[0].start - 0.1);
          asrEndSec = Math.min(w.endSec, overlapping[overlapping.length - 1].end + 0.1);
          if (asrEndSec - asrStartSec < 0.35) {
            asrStartSec = w.startSec;
            asrEndSec = w.endSec;
          }
        }
        const s0 = Math.max(0, Math.floor(asrStartSec * SAMPLE_RATE));
        const s1 = Math.min(state.pcm.length, Math.ceil(asrEndSec * SAMPLE_RATE));
        const slice = state.pcm.subarray(s0, s1).slice();
        const asrRes = await moonshineClient.request(
          {
            type: "transcribe",
            audio: slice,
            audioDur: slice.length / SAMPLE_RATE,
            numBeams: 1,
          },
          [slice.buffer],
        );
        if (myEpoch !== state.epoch) return;
        transcripts.push(asrRes.text || "");
        moonshineTotalMs += asrRes.ms || 0;
        state.timings.nanCount += asrRes.nanCount || 0;
        setProgress(80 + Math.round(((i + 1) / windows.length) * 20));
        await yieldToMain();
      }
      state.rawTranscripts = transcripts;
      state.timings.moonshineMs = moonshineTotalMs;

      recomputeCoachingEvaluations();
      // Auto-select the highest-signal window (first mismatch or sarcasm cue, else window 0)
      const firstFlagIdx = state.turns.findIndex(
        (t) => t.status === "mismatch" || t.status === "sarcasm",
      );
      state.selectedWindowIdx = firstFlagIdx >= 0 ? firstFlagIdx : 0;
      if (state.turns[state.selectedWindowIdx]) {
        state.playheadSec = state.turns[state.selectedWindowIdx].centerSec;
      }

      setProgress(null);
      setStatus(
        `Analyzed ${state.turns.length} window${state.turns.length > 1 ? "s" : ""} on CPU WASM (Voice Reader ${state.timings.voiceReaderMs} ms · VAD ${state.timings.vadMs} ms · Moonshine ${state.timings.moonshineMs} ms · ${state.timings.nanCount} NaN).`,
        "ok",
      );
    } catch (err) {
      setProgress(null);
      if (!isDisposedError(err)) {
        setStatus(`Prosody coaching pipeline failed: ${err?.message || err}`, "err");
      }
    } finally {
      state.busy = false;
      syncUi();
    }
  }

  // ── HiDPI Timeline / Circumplex / Cadence Canvas Renderer ───────────────────

  function setupHiDpiCanvas(canvas, logicalW, logicalH) {
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(240, Math.round(rect.width || logicalW));
    const h = Math.max(180, Math.round(rect.height || logicalH));
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, w, h };
  }

  function renderLegendItems(items) {
    const frag = doc.createDocumentFragment();
    for (const item of items) {
      const span = doc.createElement("span");
      span.className = "pc-legend-item";
      const sw = doc.createElement("span");
      sw.className = item.cls ? `pc-swatch ${item.cls}` : "pc-swatch";
      sw.setAttribute("aria-hidden", "true");
      span.append(sw, doc.createTextNode(item.label));
      frag.append(span);
    }
    timelineLegend.replaceChildren(frag);
  }

  function paintTimelineCanvas() {
    const tokens = readThemeTokens();
    const { ctx, w, h } = setupHiDpiCanvas(timelineCanvas, 680, 280);
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = tokens.bg;
    ctx.fillRect(0, 0, w, h);

    if (state.viewMode === "quadrant") {
      paintQuadrantView(ctx, w, h, tokens);
      return;
    }
    if (state.viewMode === "cadence") {
      paintCadenceView(ctx, w, h, tokens);
      return;
    }
    paintProsodyTimelineView(ctx, w, h, tokens);
  }

  function paintProsodyTimelineView(ctx, w, h, tokens) {
    const padL = 12;
    const padR = 12;
    const plotW = Math.max(40, w - padL - padR);
    const dur = Math.max(0.1, state.durationSec || 1);
    const xOf = (sec) => padL + clamp(sec / dur, 0, 1) * plotW;

    const ribbonTop = 10;
    const ribbonH = 24;
    const waveTop = ribbonTop + ribbonH + 10;
    const availH = Math.max(120, h - waveTop - 22);
    const waveH = Math.round(availH * 0.56);
    const waveMid = waveTop + waveH / 2;
    const curveTop = waveTop + waveH + 10;
    const curveH = Math.max(44, h - curveTop - 18);

    // Subtle horizontal track dividers
    ctx.strokeStyle = tokens.border;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(padL, waveTop - 5);
    ctx.lineTo(padL + plotW, waveTop - 5);
    ctx.moveTo(padL, curveTop - 5);
    ctx.lineTo(padL + plotW, curveTop - 5);
    ctx.stroke();

    // 1. Non-overlapping Sliding-Window Tone Ribbon (partitioned by window center midpoints)
    if (state.turns.length > 0) {
      for (let i = 0; i < state.turns.length; i++) {
        const t = state.turns[i];
        const segStart = i === 0 ? 0 : (state.turns[i - 1].centerSec + t.centerSec) / 2;
        const segEnd = i === state.turns.length - 1 ? dur : (t.centerSec + state.turns[i + 1].centerSec) / 2;
        const x0 = xOf(segStart);
        const x1 = xOf(segEnd);
        const segW = Math.max(4, x1 - x0);
        const isSel = i === state.selectedWindowIdx;

        ctx.save();
        ctx.globalAlpha = isSel ? 0.3 : 0.16;
        ctx.fillStyle = toneColor(t.dominantTone, tokens);
        ctx.fillRect(x0, ribbonTop, segW, ribbonH);
        ctx.restore();

        ctx.strokeStyle = isSel ? tokens.accent : tokens.border;
        ctx.lineWidth = isSel ? 2 : 1;
        ctx.strokeRect(x0 + 0.5, ribbonTop + 0.5, Math.max(3, segW - 1), ribbonH - 1);

        ctx.fillStyle = tokens.ink;
        ctx.font = `600 10px ${tokens.mono}`;
        ctx.textAlign = "center";
        const cx = x0 + segW / 2;
        const fullLbl = `W${i + 1} · ${t.dominantTone}`;
        if (segW >= 92) {
          ctx.fillText(fullLbl, cx, ribbonTop + 15);
        } else if (segW >= 28) {
          ctx.fillText(`W${i + 1}`, cx, ribbonTop + 15);
        }
      }

      // Subtle highlight band on waveform showing the selected window's full [startSec, endSec] span
      const selTurn = state.turns[state.selectedWindowIdx];
      if (selTurn) {
        const sx0 = xOf(selTurn.startSec);
        const sx1 = xOf(selTurn.endSec);
        ctx.save();
        ctx.globalAlpha = 0.08;
        ctx.fillStyle = tokens.accent;
        ctx.fillRect(sx0, waveTop, Math.max(4, sx1 - sx0), waveH);
        ctx.restore();
      }
    } else {
      ctx.fillStyle = tokens.bgSub;
      ctx.fillRect(padL, ribbonTop, plotW, ribbonH);
      ctx.fillStyle = tokens.muted;
      ctx.font = `500 10px ${tokens.mono}`;
      ctx.textAlign = "left";
      ctx.fillText("Tone Ribbon · Press Download & Coach to score windows", padL + 8, ribbonTop + 15);
    }

    // 2. Silero VAD voiced regions + pause bands behind waveform
    if (state.vadSummary) {
      for (const seg of state.vadSummary.segments) {
        const x0 = xOf(seg.start);
        const x1 = xOf(seg.end);
        ctx.save();
        ctx.globalAlpha = 0.08;
        ctx.fillStyle = tokens.good;
        ctx.fillRect(x0, waveTop, Math.max(2, x1 - x0), waveH);
        ctx.restore();
      }
      for (const p of state.vadSummary.pauses) {
        const x0 = xOf(p.startSec);
        const x1 = xOf(p.endSec);
        ctx.save();
        ctx.globalAlpha = 0.2;
        ctx.fillStyle = tokens.warn;
        ctx.fillRect(x0, waveTop, Math.max(4, x1 - x0), waveH);
        ctx.restore();
      }
    }

    // 3. Waveform envelope
    if (state.envelope) {
      const { buckets, mins, maxs } = state.envelope;
      const barW = plotW / buckets;
      ctx.fillStyle = tokens.ink;
      ctx.save();
      ctx.globalAlpha = 0.72;
      for (let b = 0; b < buckets; b++) {
        const x = padL + b * barW;
        const yHi = waveMid - maxs[b] * (waveH * 0.45);
        const yLo = waveMid - mins[b] * (waveH * 0.45);
        ctx.fillRect(x, yHi, Math.max(1, barW - 0.5), Math.max(1.5, yLo - yHi));
      }
      ctx.restore();
    }

    // Center line
    ctx.strokeStyle = tokens.border;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(padL, waveMid);
    ctx.lineTo(padL + plotW, waveMid);
    ctx.stroke();

    // 4. Lower Track: Arousal Curve + Sarcasm Gate Markers
    ctx.fillStyle = tokens.muted;
    ctx.font = `500 10px ${tokens.mono}`;
    ctx.textAlign = "left";
    ctx.fillText("Arousal (0–100%) & Sarcasm / Mismatch Cues", padL + 2, curveTop + 10);

    if (state.turns.length > 0) {
      const yArousal = (v) => curveTop + curveH - clamp(v, 0, 1) * (curveH - 16);
      ctx.strokeStyle = tokens.accent;
      ctx.lineWidth = 2.4;
      ctx.beginPath();
      state.turns.forEach((t, idx) => {
        const x = xOf(t.centerSec);
        const y = yArousal(t.arousal);
        if (idx === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();

      for (let i = 0; i < state.turns.length; i++) {
        const t = state.turns[i];
        const x = xOf(t.centerSec);
        const y = yArousal(t.arousal);
        const isSel = i === state.selectedWindowIdx;

        ctx.beginPath();
        ctx.arc(x, y, isSel ? 6 : 4.2, 0, Math.PI * 2);
        ctx.fillStyle = t.status === "mismatch"
          ? tokens.bad
          : t.sarcasmFlagged
          ? tokens.warn
          : tokens.accent;
        ctx.fill();
        if (isSel) {
          ctx.strokeStyle = tokens.ink;
          ctx.lineWidth = 2;
          ctx.stroke();
        }
      }
    }

    // Playhead vertical line
    const px = xOf(state.playheadSec);
    ctx.strokeStyle = tokens.accent;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(px, ribbonTop);
    ctx.lineTo(px, h - 18);
    ctx.stroke();

    // Time ticks along bottom
    ctx.fillStyle = tokens.muted;
    ctx.font = `500 10px ${tokens.mono}`;
    ctx.textAlign = "left";
    ctx.fillText("0:00", padL, h - 5);
    ctx.textAlign = "center";
    ctx.fillText(formatTimeSec(dur / 2), padL + plotW / 2, h - 5);
    ctx.textAlign = "right";
    ctx.fillText(formatTimeSec(dur), padL + plotW, h - 5);

    scopeModeReadout.textContent = "8s Sliding-Window Prosody Timeline · 16 kHz Mono";
    renderLegendItems([
      { label: "Positive", cls: "is-good" },
      { label: "Frustrated / Mismatch", cls: "is-bad" },
      { label: "Arousal / Sad", cls: "" },
      { label: "Pause / Sarcasm", cls: "is-warn" },
    ]);
  }

  function paintQuadrantView(ctx, w, h, tokens) {
    const padL = 44;
    const padR = 24;
    const padT = 24;
    const padB = 34;
    const plotW = Math.max(80, w - padL - padR);
    const plotH = Math.max(80, h - padT - padB);
    const midX = padL + plotW / 2;
    const midY = padT + plotH / 2;

    // Quadrant tints
    ctx.save();
    ctx.globalAlpha = 0.06;
    ctx.fillStyle = tokens.bad;
    ctx.fillRect(padL, padT, plotW / 2, plotH / 2); // Top-left: Tense/Charged
    ctx.fillStyle = tokens.good;
    ctx.fillRect(midX, padT, plotW / 2, plotH / 2); // Top-right: Warm & Energized
    ctx.fillStyle = tokens.accent;
    ctx.fillRect(padL, midY, plotW / 2, plotH / 2); // Bottom-left: Flat/Deflated
    ctx.fillStyle = tokens.muted;
    ctx.fillRect(midX, midY, plotW / 2, plotH / 2); // Bottom-right: Calm & Steady
    ctx.restore();

    // Outer frame & axes
    ctx.strokeStyle = tokens.border;
    ctx.lineWidth = 1;
    ctx.strokeRect(padL, padT, plotW, plotH);
    ctx.beginPath();
    ctx.moveTo(midX, padT);
    ctx.lineTo(midX, padT + plotH);
    ctx.moveTo(padL, midY);
    ctx.lineTo(padL + plotW, midY);
    ctx.stroke();

    // Quadrant labels
    ctx.fillStyle = tokens.muted;
    ctx.font = `600 10px ${tokens.mono}`;
    ctx.textAlign = "left";
    ctx.fillText("TENSE / CHARGED", padL + 8, padT + 15);
    ctx.fillText("FLAT / DEFLATED", padL + 8, padT + plotH - 8);
    ctx.textAlign = "right";
    ctx.fillText("WARM & ENERGIZED", padL + plotW - 8, padT + 15);
    ctx.fillText("CALM & STEADY", padL + plotW - 8, padT + plotH - 8);

    // Axis titles
    ctx.textAlign = "center";
    ctx.fillText("Valence: Negative (−1)  ←  Neutral (0)  →  Positive (+1)", padL + plotW / 2, h - 10);
    ctx.save();
    ctx.translate(14, padT + plotH / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText("Arousal (0 → 1)", 0, 0);
    ctx.restore();

    if (state.turns.length === 0) {
      ctx.fillStyle = tokens.muted;
      ctx.font = `500 12px ${tokens.body}`;
      ctx.textAlign = "center";
      ctx.fillText("Run Prosody Coach to plot window trajectories on the Arousal × Valence map.", midX, midY - 6);
    } else {
      const xOf = (val) => padL + ((clamp(val, -1, 1) + 1) / 2) * plotW;
      const yOf = (aro) => padT + (1 - clamp(aro, 0, 1)) * plotH;

      // Trajectory polyline
      ctx.strokeStyle = tokens.accent;
      ctx.lineWidth = 2;
      ctx.beginPath();
      state.turns.forEach((t, idx) => {
        const x = xOf(t.valence);
        const y = yOf(t.arousal);
        if (idx === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();

      // Numbered window nodes
      for (let i = 0; i < state.turns.length; i++) {
        const t = state.turns[i];
        const x = xOf(t.valence);
        const y = yOf(t.arousal);
        const isSel = i === state.selectedWindowIdx;
        const r = isSel ? 11 : 8.5;

        ctx.beginPath();
        ctx.arc(x, y, r, 0, Math.PI * 2);
        ctx.fillStyle = t.status === "mismatch"
          ? tokens.bad
          : t.sarcasmFlagged
          ? tokens.warn
          : toneColor(t.dominantTone, tokens);
        ctx.fill();
        if (isSel) {
          ctx.strokeStyle = tokens.ink;
          ctx.lineWidth = 2.5;
          ctx.stroke();
        }
        ctx.fillStyle = tokens.bg;
        ctx.font = `700 10px ${tokens.mono}`;
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(String(i + 1), x, y);
        ctx.textBaseline = "alphabetic";
      }
    }

    scopeModeReadout.textContent = "Arousal × Valence Circumplex · Numbered Window Trajectory";
    renderLegendItems([
      { label: "Warm / Positive", cls: "is-good" },
      { label: "Tense / Mismatch", cls: "is-bad" },
      { label: "Sarcasm Cue", cls: "is-warn" },
      { label: "Neutral", cls: "is-muted" },
    ]);
  }

  function paintCadenceView(ctx, w, h, tokens) {
    const padL = 42;
    const padR = 16;
    const padT = 22;
    const padB = 34;
    const plotW = Math.max(80, w - padL - padR);
    const plotH = Math.max(80, h - padT - padB);
    const dur = Math.max(0.1, state.durationSec || 1);
    const xOf = (sec) => padL + clamp(sec / dur, 0, 1) * plotW;

    // Target conversational band (3.0 - 4.8 syl/s on 0..8 syl/s Y-axis)
    const maxRate = 8.0;
    const yRate = (r) => padT + (1 - clamp(r / maxRate, 0, 1)) * plotH;

    const bandTop = yRate(4.8);
    const bandBot = yRate(3.0);
    ctx.save();
    ctx.globalAlpha = 0.1;
    ctx.fillStyle = tokens.good;
    ctx.fillRect(padL, bandTop, plotW, bandBot - bandTop);
    ctx.restore();

    ctx.strokeStyle = tokens.border;
    ctx.lineWidth = 1;
    ctx.strokeRect(padL, padT, plotW, plotH);

    // Y-axis grid labels
    ctx.fillStyle = tokens.muted;
    ctx.font = `500 10px ${tokens.mono}`;
    ctx.textAlign = "right";
    for (const tick of [2, 4, 6]) {
      const y = yRate(tick);
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(padL + plotW, y);
      ctx.stroke();
      ctx.fillText(`${tick} s/s`, padL - 6, y + 3);
    }

    ctx.textAlign = "left";
    ctx.fillText("Conversational target (3.0–4.8 syl/s)", padL + 6, bandTop + 12);

    // Silero VAD pauses as vertical amber bars
    if (state.vadSummary) {
      for (const p of state.vadSummary.pauses) {
        const x0 = xOf(p.startSec);
        const x1 = xOf(p.endSec);
        ctx.save();
        ctx.globalAlpha = 0.25;
        ctx.fillStyle = tokens.warn;
        ctx.fillRect(x0, padT, Math.max(5, x1 - x0), plotH);
        ctx.restore();
      }
    }

    // Speech rate bars per window
    if (state.turns.length > 0) {
      for (let i = 0; i < state.turns.length; i++) {
        const t = state.turns[i];
        const cx = xOf(t.centerSec);
        const y = yRate(t.speechRate);
        const barW = Math.max(14, Math.min(34, plotW / Math.max(3, state.turns.length * 1.4)));
        const isSel = i === state.selectedWindowIdx;

        ctx.fillStyle = t.speechRate > 5.0
          ? tokens.bad
          : t.speechRate < 2.8
          ? tokens.accent
          : tokens.good;
        ctx.save();
        ctx.globalAlpha = isSel ? 0.9 : 0.6;
        ctx.fillRect(cx - barW / 2, y, barW, padT + plotH - y);
        ctx.restore();

        if (isSel) {
          ctx.strokeStyle = tokens.ink;
          ctx.lineWidth = 2;
          ctx.strokeRect(cx - barW / 2, y, barW, padT + plotH - y);
        }

        ctx.fillStyle = tokens.ink;
        ctx.font = `600 10px ${tokens.mono}`;
        ctx.textAlign = "center";
        ctx.fillText(`${t.speechRate.toFixed(1)}`, cx, Math.max(padT + 11, y - 4));
      }
    } else {
      ctx.fillStyle = tokens.muted;
      ctx.font = `500 12px ${tokens.body}`;
      ctx.textAlign = "center";
      ctx.fillText("Run Prosody Coach to measure syllables/sec and Silero VAD hesitation pauses.", padL + plotW / 2, padT + plotH / 2);
    }

    // Playhead
    const px = xOf(state.playheadSec);
    ctx.strokeStyle = tokens.accent;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(px, padT);
    ctx.lineTo(px, padT + plotH);
    ctx.stroke();

    ctx.fillStyle = tokens.muted;
    ctx.font = `500 10px ${tokens.mono}`;
    ctx.textAlign = "left";
    ctx.fillText("0:00", padL, h - 10);
    ctx.textAlign = "right";
    ctx.fillText(formatTimeSec(dur), padL + plotW, h - 10);

    scopeModeReadout.textContent = "Speech Cadence (Syllables/s) & Silero VAD Pause Gaps";
    renderLegendItems([
      { label: "Conversational (3–4.8)", cls: "is-good" },
      { label: "Rushed (>5.0)", cls: "is-bad" },
      { label: "Deliberate (<2.8)", cls: "" },
      { label: "VAD Pause Gap", cls: "is-warn" },
    ]);
  }

  // ── 6-Axis Prosody & Subtext Spider Radar Renderer ──────────────────────────

  function paintRadarCanvas() {
    const tokens = readThemeTokens();
    const { ctx, w, h } = setupHiDpiCanvas(radarCanvas, 280, 240);
    ctx.clearRect(0, 0, w, h);

    const cx = w / 2;
    const cy = h / 2 + 2;
    const maxR = Math.min(w, h) * 0.29;
    const axes = [
      { label: "Positive", get: (t) => t.tone.positive },
      { label: "Arousal", get: (t) => t.arousal },
      { label: "Sarcasm", get: (t) => clamp(t.sarcasm * 5, 0, 1) },
      { label: "Frustrated", get: (t) => t.tone.frustrated },
      { label: "Upset", get: (t) => t.upset },
      { label: "Laughter", get: (t) => t.laughter },
    ];
    const n = axes.length;

    // Concentric hexagonal guide rings
    ctx.strokeStyle = tokens.border;
    ctx.lineWidth = 1;
    for (const frac of [0.33, 0.66, 1.0]) {
      ctx.beginPath();
      for (let i = 0; i < n; i++) {
        const ang = -Math.PI / 2 + (i * 2 * Math.PI) / n;
        const x = cx + Math.cos(ang) * maxR * frac;
        const y = cy + Math.sin(ang) * maxR * frac;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.closePath();
      ctx.stroke();
    }

    // Spokes & axis labels (bounded cleanly inside canvas frame)
    ctx.font = `600 10px ${tokens.mono}`;
    for (let i = 0; i < n; i++) {
      const ang = -Math.PI / 2 + (i * 2 * Math.PI) / n;
      const x = cx + Math.cos(ang) * maxR;
      const y = cy + Math.sin(ang) * maxR;
      ctx.strokeStyle = tokens.border;
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.lineTo(x, y);
      ctx.stroke();

      const cosA = Math.cos(ang);
      const lx = clamp(cx + cosA * (maxR + 14), 8, w - 8);
      const ly = clamp(cy + Math.sin(ang) * (maxR + 14), 12, h - 10);
      ctx.fillStyle = tokens.muted;
      ctx.textAlign = Math.abs(cosA) < 0.2 ? "center" : cosA > 0 ? "left" : "right";
      ctx.textBaseline = "middle";
      ctx.fillText(axes[i].label, lx, ly);
    }

    const active = state.turns[state.selectedWindowIdx] || null;
    if (!active) {
      ctx.fillStyle = tokens.muted;
      ctx.font = `500 11px ${tokens.mono}`;
      ctx.textAlign = "center";
      ctx.fillText("Awaiting inference", cx, cy);
      return;
    }

    // Filled polygon
    const fillCol = active.status === "mismatch"
      ? tokens.bad
      : active.sarcasmFlagged
      ? tokens.warn
      : tokens.accent;

    ctx.beginPath();
    for (let i = 0; i < n; i++) {
      const ang = -Math.PI / 2 + (i * 2 * Math.PI) / n;
      const val = clamp(axes[i].get(active), 0.04, 1);
      const x = cx + Math.cos(ang) * maxR * val;
      const y = cy + Math.sin(ang) * maxR * val;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.closePath();
    ctx.save();
    ctx.globalAlpha = 0.22;
    ctx.fillStyle = fillCol;
    ctx.fill();
    ctx.restore();
    ctx.strokeStyle = fillCol;
    ctx.lineWidth = 2.2;
    ctx.stroke();

    // Vertex dots
    for (let i = 0; i < n; i++) {
      const ang = -Math.PI / 2 + (i * 2 * Math.PI) / n;
      const val = clamp(axes[i].get(active), 0.04, 1);
      const x = cx + Math.cos(ang) * maxR * val;
      const y = cy + Math.sin(ang) * maxR * val;
      ctx.beginPath();
      ctx.arc(x, y, 3.6, 0, Math.PI * 2);
      ctx.fillStyle = fillCol;
      ctx.fill();
    }
  }

  // ── Side-by-Side Window Ledger & Active Readout DOM Updaters ────────────────

  function updateActiveWindowReadouts() {
    const active = state.turns[state.selectedWindowIdx] || null;
    if (!active) {
      activeWindowTag.textContent = "No window analyzed";
      activeWindowTag.className = "pc-readout-tag";
      radarQuadrantTag.textContent = "Awaiting Stage 1";
      radarQuadrantTag.className = "pc-readout-tag";
      for (const key of TONE_LABELS) {
        const ref = toneBarRefs.get(key);
        if (ref) {
          ref.fill.style.inlineSize = "0%";
          ref.val.textContent = "—";
        }
      }
      miniSarcasmVal.textContent = "—";
      miniSarcasmCell.className = "pc-mini-cell";
      miniArousalVal.textContent = "—";
      miniRateVal.textContent = "—";
      miniRateCell.className = "pc-mini-cell";
      miniLaughVal.textContent = "—";
      radarFallback.textContent = "Six-axis prosody radar awaits live Pipecat Voice Reader inference.";
      return;
    }

    activeWindowTag.textContent = `W${active.index + 1} · ${formatTimeSec(active.startSec)}–${formatTimeSec(active.endSec)}`;
    activeWindowTag.className =
      active.status === "mismatch"
        ? "pc-readout-tag is-bad"
        : active.sarcasmFlagged
        ? "pc-readout-tag is-warn"
        : "pc-readout-tag is-accent";

    radarQuadrantTag.textContent = active.quadrant.label;
    radarQuadrantTag.className =
      active.quadrant.id === "tense-charged"
        ? "pc-readout-tag is-bad"
        : active.quadrant.id === "warm-energized"
        ? "pc-readout-tag is-good"
        : "pc-readout-tag is-accent";

    for (const key of TONE_LABELS) {
      const ref = toneBarRefs.get(key);
      const v = clamp(active.tone?.[key] || 0, 0, 1);
      if (ref) {
        ref.fill.style.inlineSize = `${(v * 100).toFixed(1)}%`;
        ref.val.textContent = formatPercent(v);
      }
    }

    miniSarcasmVal.textContent = active.sarcasmFlagged
      ? `${formatPercent(active.sarcasm, 1)} (Flag)`
      : formatPercent(active.sarcasm, 1);
    miniSarcasmCell.className = active.sarcasmFlagged ? "pc-mini-cell is-warn" : "pc-mini-cell";

    const valSign = active.valence >= 0 ? "+" : "";
    miniArousalVal.textContent = `${formatPercent(active.arousal)} / ${valSign}${Math.round(active.valence * 100)}%`;

    miniRateVal.textContent = `${active.speechRate.toFixed(1)} syl/s`;
    miniRateCell.className = active.speechRate > 5.2 ? "pc-mini-cell is-warn" : "pc-mini-cell";

    miniLaughVal.textContent = `${formatPercent(active.laughter)} / ${formatPercent(active.upset)}`;

    radarFallback.textContent =
      `Window ${active.index + 1} (${formatTimeSec(active.startSec)}–${formatTimeSec(active.endSec)}): ` +
      `dominant tone ${active.dominantTone} (${formatPercent(active.dominantToneScore)}), ` +
      `arousal ${formatPercent(active.arousal)}, sarcasm ${formatPercent(active.sarcasm, 1)}, ` +
      `speech rate ${active.speechRate.toFixed(1)} syllables per second.`;
  }

  function highlightSelectedLedgerCard() {
    for (const card of windowLedger.querySelectorAll("li.pc-turn-card")) {
      const idx = Number(card.dataset.windowIdx);
      card.classList.toggle("is-selected", idx === state.selectedWindowIdx);
    }
  }

  function renderWindowLedger() {
    if (!state.turns.length) {
      const li = doc.createElement("li");
      li.className = "pc-ledger-empty";
      li.textContent =
        "Press Download & Coach to inspect side-by-side Moonshine Tiny transcripts and Pipecat Voice Reader prosody windows.";
      windowLedger.replaceChildren(li);
      return;
    }

    const visible = state.ledgerFilter === "flagged"
      ? state.turns.filter((t) => t.status !== "aligned")
      : state.turns;

    if (!visible.length) {
      const li = doc.createElement("li");
      li.className = "pc-ledger-empty";
      li.textContent =
        "No mismatch, sarcasm, or pacing alerts in this clip under the current thresholds. Switch to All Windows to inspect every turn.";
      windowLedger.replaceChildren(li);
      return;
    }

    const frag = doc.createDocumentFragment();
    for (const t of visible) {
      const li = doc.createElement("li");
      li.className = t.index === state.selectedWindowIdx ? "pc-turn-card is-selected" : "pc-turn-card";
      li.dataset.windowIdx = String(t.index);
      li.dataset.status = t.status;

      const head = doc.createElement("div");
      head.className = "pc-turn-head";

      const jumpBtn = doc.createElement("button");
      jumpBtn.type = "button";
      jumpBtn.className = "secondary pc-turn-jump";
      jumpBtn.textContent = `W${t.index + 1} · ${formatTimeSec(t.startSec)}–${formatTimeSec(t.endSec)}`;
      jumpBtn.setAttribute(
        "aria-label",
        `Inspect window ${t.index + 1} from ${formatTimeSec(t.startSec)} to ${formatTimeSec(t.endSec)}`,
      );
      jumpBtn.addEventListener("click", () => {
        state.selectedWindowIdx = t.index;
        state.playheadSec = t.centerSec;
        syncUi();
      });

      const badge = doc.createElement("span");
      badge.className =
        t.status === "mismatch"
          ? "pc-readout-tag is-bad"
          : t.status === "sarcasm" || t.status === "tension"
          ? "pc-readout-tag is-warn"
          : t.status === "aligned"
          ? "pc-readout-tag is-good"
          : "pc-readout-tag is-accent";
      badge.textContent = t.badge;

      head.append(jumpBtn, badge);

      const cols = doc.createElement("div");
      cols.className = "pc-compare-cols";

      // Left cell: What You Said (Moonshine Tiny)
      const leftBox = doc.createElement("div");
      leftBox.className = "pc-compare-box";
      const leftLbl = doc.createElement("span");
      leftLbl.className = "pc-compare-label";
      leftLbl.textContent = `What You Said · ${t.lexical.label}`;
      const quote = doc.createElement("p");
      quote.className = "pc-transcript-quote";
      quote.textContent = t.transcript ? `"${t.transcript}"` : "(No English speech transcribed in window)";
      leftBox.append(leftLbl, quote);

      // Right cell: How You Sounded (Pipecat Voice Reader + Silero VAD)
      const rightBox = doc.createElement("div");
      rightBox.className = "pc-compare-box";
      const rightLbl = doc.createElement("span");
      rightLbl.className = "pc-compare-label";
      rightLbl.textContent = "How You Sounded · Pipecat";
      const sound = doc.createElement("p");
      sound.className = "pc-sound-line";
      sound.textContent =
        `${t.dominantTone} ${formatPercent(t.dominantToneScore)} · ` +
        `arousal ${formatPercent(t.arousal)} · ` +
        `sarcasm ${formatPercent(t.sarcasm, 1)} · ` +
        `${t.speechRate.toFixed(1)} syl/s` +
        (t.pauseCount > 0 ? ` · ${t.pauseCount} pause${t.pauseCount > 1 ? "s" : ""}` : "");
      rightBox.append(rightLbl, sound);

      cols.append(leftBox, rightBox);

      const cue = doc.createElement("p");
      cue.className = "pc-turn-cue";
      cue.textContent = t.headline;

      li.append(head, cols, cue);
      frag.append(li);
    }
    windowLedger.replaceChildren(frag);
  }

  // ── Full UI Synchronization ─────────────────────────────────────────────────

  function syncUi() {
    const hasAudio = Boolean(state.pcm && state.pcm.length > 0);
    const hasAnalysis = state.turns.length > 0;
    const readyAll = allModelsReady();

    runCoachBtn.disabled = state.busy || !hasAudio || state.recording;
    runCoachBtn.textContent = state.busy
      ? "Coaching Delivery…"
      : readyAll
      ? "Run Prosody Coach"
      : `Download & Coach (~${FULL_PACK_SIZE_MB.toFixed(1)} MB)`;

    recordMicBtn.setAttribute("aria-pressed", String(state.recording));
    recordMicBtn.textContent = state.recording ? "Stop Recording" : "Record Mic";
    recordMicBtn.disabled = state.busy;

    playBtn.disabled = !hasAudio || state.recording;
    playBtn.setAttribute("aria-pressed", String(Boolean(state.playHandle)));
    playBtn.textContent = state.playHandle ? "Pause" : "Play Clip";
    stopBtn.disabled = !hasAudio || (!state.playHandle && state.playheadSec <= 0);
    loopBtn.setAttribute("aria-pressed", String(state.loopPlayback));

    previewReportBtn.disabled = !hasAnalysis;
    exportMdBtn.disabled = !hasAnalysis;
    exportJsonBtn.disabled = !hasAnalysis;

    stepOut.textContent = `${state.stepSec.toFixed(1)} s`;
    sarcasmOut.textContent = formatPercent(state.sarcasmThreshold, 1);
    pauseOut.textContent = `${state.minPauseGapSec.toFixed(2)} s`;

    timeReadout.textContent = `${formatTimeSec(state.playheadSec)} / ${formatTimeSec(state.durationSec)}`;
    timelineCanvas.setAttribute("aria-valuemax", String(Number(state.durationSec.toFixed(1)) || 1));
    timelineCanvas.setAttribute("aria-valuenow", String(Number(state.playheadSec.toFixed(1))));
    timelineCanvas.setAttribute(
      "aria-valuetext",
      `${formatTimeSec(state.playheadSec)} of ${formatTimeSec(state.durationSec)}`,
    );

    scopeSignalReadout.textContent = hasAudio
      ? `${state.sourceLabel} · ${state.durationSec.toFixed(1)} s · ${rmsDb(state.pcm).toFixed(1)} dBFS`
      : "No audio loaded";
    sourceCredit.textContent = state.sourceAttribution || "";

    for (const btn of viewModeGroup.querySelectorAll("button[data-view]")) {
      btn.setAttribute("aria-pressed", String(btn.dataset.view === state.viewMode));
    }
    for (const btn of ledgerFilterGroup.querySelectorAll("button[data-filter]")) {
      btn.setAttribute("aria-pressed", String(btn.dataset.filter === state.ledgerFilter));
    }

    // Executive Coaching Summary
    if (hasAnalysis && state.summary) {
      metricToneVal.textContent = state.summary.dominantTone;
      metricMismatchVal.textContent = `${state.summary.mismatchCount} / ${state.turns.length}`;
      metricRateVal.textContent = `${state.summary.avgSpeechRate.toFixed(1)} syl/s`;
      metricVadVal.textContent = `${formatPercent(state.vadSummary?.speechRatio || 0)} · ${state.vadSummary?.pauseCount ?? 0}p`;
      coachingTakeaway.textContent = state.summary.takeaway;

      if (state.summary.mismatchCount > 0) {
        summaryBadge.textContent = `${state.summary.mismatchCount} Mismatch${state.summary.mismatchCount > 1 ? "es" : ""}`;
        summaryBadge.className = "pc-readout-tag is-bad";
      } else if (state.summary.sarcasmCount > 0) {
        summaryBadge.textContent = `${state.summary.sarcasmCount} Sarcasm Cue${state.summary.sarcasmCount > 1 ? "s" : ""}`;
        summaryBadge.className = "pc-readout-tag is-warn";
      } else {
        summaryBadge.textContent = "Delivery Aligned";
        summaryBadge.className = "pc-readout-tag is-good";
      }
      timelineFallback.textContent =
        `${state.sourceLabel} (${state.durationSec.toFixed(1)} s): ` +
        `${state.turns.length} windows analyzed; dominant tone ${state.summary.dominantTone}; ` +
        `${state.summary.mismatchCount} Word-vs-Tone mismatches; average speech rate ${state.summary.avgSpeechRate.toFixed(1)} syllables per second.`;
    } else {
      metricToneVal.textContent = "Awaiting run";
      metricMismatchVal.textContent = "—";
      metricRateVal.textContent = "—";
      metricVadVal.textContent = "—";
      summaryBadge.textContent = "Awaiting Analysis";
      summaryBadge.className = "pc-readout-tag";
      coachingTakeaway.textContent =
        "Run Prosody Coach to chain Silero VAD pause detection, Moonshine Tiny English transcription, and Pipecat Voice Reader prosody scoring across sliding 8-second windows.";
    }

    // Engine Diagnostics
    diagVoiceReader.textContent = state.timings.voiceReaderMs > 0
      ? `${state.timings.voiceReaderMs} ms (${state.timings.avgWindowMs} ms/win)`
      : state.ready.voiceReader
      ? "Ready (WASM fp32)"
      : "Not loaded";
    diagVad.textContent = state.timings.vadMs > 0
      ? `${state.timings.vadMs} ms (${state.vadSummary?.segments?.length || 0} turns)`
      : state.ready.sileroVad
      ? "Ready (WASM fp32)"
      : "Not loaded";
    diagMoonshine.textContent = state.timings.moonshineMs > 0
      ? `${state.timings.moonshineMs} ms (q8 WASM)`
      : state.ready.moonshine
      ? "Ready (WASM q8)"
      : "Not loaded";
    diagIntegrity.textContent = `${state.timings.nanCount} NaN · 16 kHz mono`;

    updateActiveWindowReadouts();
    renderWindowLedger();
    paintTimelineCanvas();
    paintRadarCanvas();
  }

  // ── OWASP-Safe Report Preview Dialog & Downloads ────────────────────────────

  function buildCurrentReport(format = "md") {
    const args = {
      sourceLabel: state.sourceLabel,
      presetId: state.presetId,
      durationSec: state.durationSec,
      sarcasmThreshold: state.sarcasmThreshold,
      stepSec: state.stepSec,
      minPauseGapSec: state.minPauseGapSec,
      summary: state.summary,
      vadSummary: state.vadSummary,
      turns: state.turns,
      timings: state.timings,
    };
    return format === "json"
      ? buildCoachingReportJson(args)
      : buildCoachingReportMarkdown(args);
  }

  function refreshExportDialog() {
    dialogTabMd.setAttribute("aria-pressed", String(state.dialogFormat === "md"));
    dialogTabJson.setAttribute("aria-pressed", String(state.dialogFormat === "json"));
    exportDialogPreview.textContent = buildCurrentReport(state.dialogFormat);
  }

  function openExportDialogFallback() {
    refreshExportDialog();
    if (!exportDialog.open && typeof exportDialog.showModal === "function") {
      exportDialog.showModal();
    }
  }

  function triggerBlobDownload(blob, filename) {
    const url = URL.createObjectURL(blob);
    const a = doc.createElement("a");
    a.href = url;
    a.download = filename;
    doc.body.append(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  function downloadMarkdownReport() {
    if (!state.turns.length) return;
    const md = buildCurrentReport("md");
    const slug = String(state.presetId || "clip").replace(/[^a-z0-9-]+/gi, "-").toLowerCase();
    const fname = `prosody-coach-${slug}-report.md`;
    triggerBlobDownload(new Blob([md], { type: "text/markdown; charset=utf-8" }), fname);
    setStatus(`Exported ${fname}.`, "ok");
  }

  function downloadJsonReport() {
    if (!state.turns.length) return;
    const json = buildCurrentReport("json");
    const slug = String(state.presetId || "clip").replace(/[^a-z0-9-]+/gi, "-").toLowerCase();
    const fname = `prosody-coach-${slug}-telemetry.json`;
    triggerBlobDownload(new Blob([json], { type: "application/json; charset=utf-8" }), fname);
    setStatus(`Exported ${fname}.`, "ok");
  }

  // ── Event Wiring ────────────────────────────────────────────────────────────

  runCoachBtn.addEventListener("click", () => {
    void runCoachingPipeline();
  });

  recordMicBtn.addEventListener("click", () => {
    void toggleMicPractice();
  });

  audioFileInput.addEventListener("change", (e) => {
    const file = e.target.files?.[0];
    if (file) void handleUploadedFile(file);
    e.target.value = "";
  });

  playBtn.addEventListener("click", () => {
    void togglePlayback();
  });

  stopBtn.addEventListener("click", () => {
    stopPlayback({ resetHead: true });
  });

  loopBtn.addEventListener("click", () => {
    state.loopPlayback = !state.loopPlayback;
    if (state.playHandle) state.playHandle.src.loop = state.loopPlayback;
    syncUi();
  });

  for (const btn of viewModeGroup.querySelectorAll("button[data-view]")) {
    btn.addEventListener("click", () => {
      state.viewMode = btn.dataset.view;
      syncUi();
    });
  }

  for (const btn of ledgerFilterGroup.querySelectorAll("button[data-filter]")) {
    btn.addEventListener("click", () => {
      state.ledgerFilter = btn.dataset.filter;
      syncUi();
    });
  }

  stepRange.addEventListener("input", () => {
    state.stepSec = clamp(Number(stepRange.value) || 2.0, 1.0, 4.0);
    stepOut.textContent = `${state.stepSec.toFixed(1)} s`;
  });

  sarcasmRange.addEventListener("input", () => {
    state.sarcasmThreshold = clamp(Number(sarcasmRange.value) || VOICE_READER_SARCASM_THRESHOLD, 0.04, 0.35);
    recomputeCoachingEvaluations();
    syncUi();
  });

  pauseRange.addEventListener("input", () => {
    state.minPauseGapSec = clamp(Number(pauseRange.value) || 0.4, 0.25, 1.0);
    recomputeCoachingEvaluations();
    syncUi();
  });

  // Declarative Export Dialog + progressive fallback
  previewReportBtn.addEventListener("click", () => {
    refreshExportDialog();
    if (!("commandForElement" in HTMLButtonElement.prototype)) {
      openExportDialogFallback();
    }
  });
  for (const closeBtn of [exportDialogCloseBtn, exportDialogDoneBtn]) {
    closeBtn.addEventListener("click", () => {
      if (!("commandForElement" in HTMLButtonElement.prototype) && exportDialog.open) {
        exportDialog.close();
      }
    });
  }
  exportDialog.addEventListener("click", (ev) => {
    if (ev.target === exportDialog && exportDialog.open) exportDialog.close();
  });
  dialogTabMd.addEventListener("click", () => {
    state.dialogFormat = "md";
    refreshExportDialog();
  });
  dialogTabJson.addEventListener("click", () => {
    state.dialogFormat = "json";
    refreshExportDialog();
  });
  copyReportDialogBtn.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(exportDialogPreview.textContent || "");
      copyReportDialogBtn.textContent = "Copied";
      setTimeout(() => {
        copyReportDialogBtn.textContent = "Copy";
      }, 1500);
    } catch {
      setStatus("Clipboard copy blocked by browser permissions — use Download .MD or .JSON.", "err");
    }
  });
  exportMdBtn.addEventListener("click", downloadMarkdownReport);
  exportJsonBtn.addEventListener("click", downloadJsonReport);
  downloadMdDialogBtn.addEventListener("click", downloadMarkdownReport);
  downloadJsonDialogBtn.addEventListener("click", downloadJsonReport);

  // Canvas pointer scrubbing & quadrant point selection
  function handleCanvasPointer(ev) {
    if (!state.pcm || state.durationSec <= 0) return;
    const rect = timelineCanvas.getBoundingClientRect();
    const relX = ev.clientX - rect.left;
    const relY = ev.clientY - rect.top;

    if (state.viewMode === "quadrant" && state.turns.length > 0) {
      const padL = 44;
      const padR = 24;
      const padT = 24;
      const padB = 34;
      const plotW = Math.max(80, rect.width - padL - padR);
      const plotH = Math.max(80, rect.height - padT - padB);
      let bestIdx = state.selectedWindowIdx;
      let bestD = Infinity;
      for (let i = 0; i < state.turns.length; i++) {
        const t = state.turns[i];
        const x = padL + ((clamp(t.valence, -1, 1) + 1) / 2) * plotW;
        const y = padT + (1 - clamp(t.arousal, 0, 1)) * plotH;
        const d = Math.hypot(relX - x, relY - y);
        if (d < bestD) {
          bestD = d;
          bestIdx = i;
        }
      }
      state.selectedWindowIdx = bestIdx;
      state.playheadSec = state.turns[bestIdx].centerSec;
      syncUi();
      return;
    }

    const padL = state.viewMode === "cadence" ? 42 : 14;
    const padR = state.viewMode === "cadence" ? 16 : 14;
    const frac = clamp((relX - padL) / Math.max(1, rect.width - padL - padR), 0, 1);
    state.playheadSec = frac * state.durationSec;
    selectWindowForTime(state.playheadSec);
    if (state.playHandle) {
      stopPlayback({ resetHead: false });
      void togglePlayback();
    } else {
      syncUi();
    }
  }

  let scrubbing = false;
  timelineCanvas.addEventListener("pointerdown", (ev) => {
    scrubbing = true;
    timelineCanvas.setPointerCapture?.(ev.pointerId);
    handleCanvasPointer(ev);
  });
  timelineCanvas.addEventListener("pointermove", (ev) => {
    if (scrubbing && state.viewMode !== "quadrant") handleCanvasPointer(ev);
  });
  timelineCanvas.addEventListener("pointerup", () => {
    scrubbing = false;
  });
  timelineCanvas.addEventListener("keydown", (ev) => {
    if (!state.pcm) return;
    if (ev.key === "ArrowRight") {
      ev.preventDefault();
      state.playheadSec = clamp(state.playheadSec + 0.5, 0, state.durationSec);
      selectWindowForTime(state.playheadSec);
      syncUi();
    } else if (ev.key === "ArrowLeft") {
      ev.preventDefault();
      state.playheadSec = clamp(state.playheadSec - 0.5, 0, state.durationSec);
      selectWindowForTime(state.playheadSec);
      syncUi();
    } else if (ev.key === " " || ev.key === "Enter") {
      ev.preventDefault();
      void togglePlayback();
    }
  });

  // Drag-and-drop audio upload onto workspace
  workspaceFrame.addEventListener("dragover", (ev) => {
    ev.preventDefault();
    workspaceFrame.dataset.dropHover = "true";
  });
  workspaceFrame.addEventListener("dragleave", () => {
    delete workspaceFrame.dataset.dropHover;
  });
  workspaceFrame.addEventListener("drop", (ev) => {
    ev.preventDefault();
    delete workspaceFrame.dataset.dropHover;
    const file = ev.dataTransfer?.files?.[0];
    if (file) void handleUploadedFile(file);
  });

  // PWA file_handlers launchQueue consumer
  if (globalThis.launchQueue && typeof globalThis.launchQueue.setConsumer === "function") {
    globalThis.launchQueue.setConsumer(async (launchParams) => {
      const handle = launchParams?.files?.[0];
      if (!handle || typeof handle.getFile !== "function") return;
      try {
        const file = await handle.getFile();
        if (file) await handleUploadedFile(file);
      } catch (err) {
        setStatus(`Could not open launched audio file: ${err?.message || err}`, "err");
      }
    });
  }

  // Responsive theme & layout redraws
  const ro = new ResizeObserver(() => {
    paintTimelineCanvas();
    paintRadarCanvas();
  });
  ro.observe(timelineCanvas);
  ro.observe(radarCanvas);
  const darkMq = window.matchMedia?.("(prefers-color-scheme: dark)");
  darkMq?.addEventListener?.("change", () => {
    paintTimelineCanvas();
    paintRadarCanvas();
  });

  // WebMCP registration
  const webMcp = registerProsodyCoachWebMcpTools({
    getState: () => ({
      presetId: state.presetId,
      sourceLabel: state.sourceLabel,
      durationSec: Number(state.durationSec.toFixed(2)),
      viewMode: state.viewMode,
      stepSec: state.stepSec,
      sarcasmThreshold: state.sarcasmThreshold,
      minPauseGapSec: state.minPauseGapSec,
      analyzedWindowCount: state.turns.length,
      summary: state.summary,
      timings: state.timings,
    }),
    applyControls: ({ presetId, viewMode, stepSec, sarcasmThreshold, minPauseGapSec }) => {
      if (presetId && COACH_PRESETS.some((p) => p.id === presetId)) {
        void selectPreset(presetId);
      }
      if (viewMode && ["timeline", "quadrant", "cadence"].includes(viewMode)) {
        state.viewMode = viewMode;
      }
      if (Number.isFinite(stepSec)) {
        state.stepSec = clamp(stepSec, 1.0, 4.0);
        stepRange.value = String(state.stepSec);
      }
      if (Number.isFinite(sarcasmThreshold)) {
        state.sarcasmThreshold = clamp(sarcasmThreshold, 0.04, 0.35);
        sarcasmRange.value = String(state.sarcasmThreshold);
      }
      if (Number.isFinite(minPauseGapSec)) {
        state.minPauseGapSec = clamp(minPauseGapSec, 0.25, 1.0);
        pauseRange.value = String(state.minPauseGapSec);
      }
      recomputeCoachingEvaluations();
      syncUi();
      return {
        ok: true,
        presetId: state.presetId,
        viewMode: state.viewMode,
        stepSec: state.stepSec,
        sarcasmThreshold: state.sarcasmThreshold,
        minPauseGapSec: state.minPauseGapSec,
      };
    },
    exportReport: (fmt) => buildCurrentReport(fmt),
  });

  window.addEventListener("pagehide", () => {
    stopMicCapture();
    stopPlayback({ resetHead: false });
    webMcp.cleanup();
    ro.disconnect();
  });

  // Boot
  renderPresetButtons();
  syncUi();
  void selectPreset(COACH_PRESETS[0].id);

  return { state, runCoachingPipeline, selectPreset, stopPlayback };
}
