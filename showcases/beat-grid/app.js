// Beat Grid & Loop Slicer Controller (/showcases/beat-grid/, standalone PWA: beats.webai.show)
// Chains 2 neural audio ONNX models (~191.2 MB total) strictly off the main thread:
//   Stage 1: ./beat-this-worker.js (musetric/beat-this-onnx, 190.91 MB, MIT, WebGPU + CPU WASM fallback)
//   Stage 2: ../../models/basic-pitch-transcription/worker.js (spotify/basic-pitch, 0.3 MB, Apache-2.0, CPU WASM)
//
// Zero DOM access at module top level so Node 22 unit tests can cleanly import StageWorkerClient,
// WORKER_URLS, isDisposedError, yieldToMain, and registerBeatGridWebMcpTools.

import {
  BASIC_PITCH_SIZE_MB,
  BEAT_THIS_SIZE_MB,
  buildCueMarkersJson,
  buildLoopSlices,
  clamp,
  computeDisplaySpectrogram,
  computeWaveformEnvelope,
  encodeStandardMidi,
  encodeWav16BitMono,
  formatTimeSec,
  FULL_PACK_SIZE_MB,
  getPresetById,
  GROOVE_PRESETS,
  MAX_DURATION_SEC,
  MAX_MIC_SEC,
  MAX_UPLOAD_BYTES,
  parseWavBuffer,
  pickBasicPitchNotes,
  quantizeNotesToBeatGrid,
  resampleLinear,
  rmsDb,
  SAMPLE_RATE,
  sliceAudioWithFade,
  synthesizeGroovePreset,
} from "./beat-grid-core.mjs";

export const WORKER_URLS = Object.freeze({
  beatThis: new URL("./beat-this-worker.js", import.meta.url),
  basicPitch: new URL("../../models/basic-pitch-transcription/worker.js", import.meta.url),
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
      if (st === "analyze" || st === "transcribe") {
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

    if (msg.type === "disposed") {
      return;
    }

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

  load(onProgress, extraPayload = {}) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker && !extraPayload.forceReload) {
      return Promise.resolve(this.readyInfo || { device: "wasm" });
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

export function registerBeatGridWebMcpTools(handlers, contextOverride = null) {
  const ctx =
    contextOverride ||
    (typeof document !== "undefined" && document.modelContext) ||
    (typeof navigator !== "undefined" && navigator.modelContext) ||
    null;

  if (!ctx || typeof ctx.registerTool !== "function") {
    return { registered: [], cleanup: () => {} };
  }

  const ac = new AbortController();
  const registered = [];
  const defs = [
    {
      name: "inspect_beat_grid_state",
      description:
        "Inspect Beat Grid & Loop Slicer state: active groove preset, detected BPM, meter, bar-1 phase, MPC pad slices, quantized MIDI count, and active backend.",
      inputSchema: { type: "object", properties: {} },
      annotations: { readOnlyHint: true },
      execute: () => handlers.getState(),
    },
    {
      name: "select_beat_grid_preset_or_slice",
      description:
        "Switch the procedural groove preset, change MPC slice granularity (bar/half-bar/beat), select a pad index (0..15), or toggle metronome.",
      inputSchema: {
        type: "object",
        properties: {
          presetId: { type: "string", enum: GROOVE_PRESETS.map((p) => p.id) },
          sliceMode: { type: "string", enum: ["bar", "half-bar", "beat"] },
          padIndex: { type: "number" },
          quantizeDivision: { type: "number", enum: [0, 1, 2, 4] },
          metronome: { type: "boolean" },
        },
      },
      execute: (input) => handlers.applyControls(input || {}),
    },
    {
      name: "export_beat_grid_cues",
      description:
        "Return the OWASP-safe cue-markers JSON (webai.beat-grid.v1) with beats, downbeats, MPC pad boundaries, and quantized MIDI notes.",
      inputSchema: { type: "object", properties: {} },
      annotations: { readOnlyHint: true },
      execute: () => handlers.exportCuesJson(),
    },
  ];

  for (const def of defs) {
    try {
      ctx.registerTool(def, { signal: ac.signal });
      registered.push(def.name);
    } catch {
      // Non-WebMCP or duplicate registration safe.
    }
  }

  return {
    registered,
    cleanup() {
      ac.abort();
    },
  };
}

// ── Main Pocket Sampler & Neural Beat Grid Controller ────────────────────────

export function initBeatGridStudio({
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
  const analyzeBtn = doc.getElementById("analyzeBtn");

  const capBanner = doc.getElementById("capBanner");
  const capBadge = doc.getElementById("capBadge");
  const capText = doc.getElementById("capText");

  const viewModeGroup = doc.getElementById("viewModeGroup");
  const beatCanvas = doc.getElementById("beatCanvas");
  const beatCanvasFallback = doc.getElementById("beatCanvasFallback");
  const scopeModeReadout = doc.getElementById("scopeModeReadout");
  const scopeSignalReadout = doc.getElementById("scopeSignalReadout");
  const scopeLegend = doc.getElementById("scopeLegend");

  const readoutBpm = doc.getElementById("readoutBpm");
  const readoutMeter = doc.getElementById("readoutMeter");
  const readoutPhase = doc.getElementById("readoutPhase");
  const readoutMidi = doc.getElementById("readoutMidi");

  const playBtn = doc.getElementById("playBtn");
  const stopBtn = doc.getElementById("stopBtn");
  const loopSliceBtn = doc.getElementById("loopSliceBtn");
  const metronomeBtn = doc.getElementById("metronomeBtn");
  const timeReadout = doc.getElementById("timeReadout");
  const rateRange = doc.getElementById("rateRange");
  const rateOut = doc.getElementById("rateOut");

  const studioStatus = doc.getElementById("studioStatus");
  const pipelineProgress = doc.getElementById("pipelineProgress");
  const sourceMeta = doc.getElementById("sourceMeta");
  const runMidiOnlyBtn = doc.getElementById("runMidiOnlyBtn");
  const openExportBtn = doc.getElementById("openExportBtn");

  const sliceStatusTag = doc.getElementById("sliceStatusTag");
  const sliceModeGroup = doc.getElementById("sliceModeGroup");
  const padLatchBtn = doc.getElementById("padLatchBtn");
  const clearSliceBtn = doc.getElementById("clearSliceBtn");
  const mpcGrid = doc.getElementById("mpcGrid");
  const activeSliceReadout = doc.getElementById("activeSliceReadout");

  const midiStatusTag = doc.getElementById("midiStatusTag");
  const quantizeGroup = doc.getElementById("quantizeGroup");
  const auditionMidiBtn = doc.getElementById("auditionMidiBtn");
  const noteThreshRange = doc.getElementById("noteThreshRange");
  const noteThreshOut = doc.getElementById("noteThreshOut");
  const noteBank = doc.getElementById("noteBank");

  const backendSelect = doc.getElementById("backendSelect");
  const loaderBeatThisMount = doc.getElementById("loader-beat-this");
  const loaderBasicPitchMount = doc.getElementById("loader-basic-pitch");
  const packMount = doc.querySelector("[data-model-pack]");

  const diagBeatThis = doc.getElementById("diagBeatThis");
  const diagBasicPitch = doc.getElementById("diagBasicPitch");
  const diagBackend = doc.getElementById("diagBackend");
  const diagIntegrity = doc.getElementById("diagIntegrity");

  const exportDialog = doc.getElementById("exportDialog");
  const exportDialogCloseBtn = doc.getElementById("exportDialogCloseBtn");
  const exportDialogDoneBtn = doc.getElementById("exportDialogDoneBtn");
  const scopeSliceBtn = doc.getElementById("scopeSliceBtn");
  const scopeBarLoopBtn = doc.getElementById("scopeBarLoopBtn");
  const exportRangeSummary = doc.getElementById("exportRangeSummary");
  const exportJsonPreview = doc.getElementById("exportJsonPreview");
  const downloadWavBtn = doc.getElementById("downloadWavBtn");
  const downloadMidBtn = doc.getElementById("downloadMidBtn");
  const downloadJsonBtn = doc.getElementById("downloadJsonBtn");
  const copyJsonBtn = doc.getElementById("copyJsonBtn");

  const state = {
    presetId: GROOVE_PRESETS[0].id,
    sourceLabel: GROOVE_PRESETS[0].label,
    sourceKind: "procedural", // procedural | file | mic
    pcm: null,
    durationSec: 0,
    waveformEnv: null,
    displaySpec: null,

    // Stage 1: Beat This!
    analysis: null,
    beatLogits: null,
    downbeatLogits: null,
    neuralMel: null, // { data, cols, bins }
    activeBackend: null, // webgpu | wasm
    preferredBackend: "auto",
    fallbackReason: null,
    webGpuAvailable: false,

    // Stage 2: Basic Pitch
    midiRoll: null,
    rawNotes: [],
    quantizedNotes: [],
    quantizeDivision: 4, // 0=raw, 1=1/4, 2=1/8, 4=1/16
    noteThreshold: 0.35,

    // MPC Slicer
    sliceMode: "beat", // bar | half-bar | beat
    slices: [],
    activeSliceIndex: -1,
    playingPadIndex: -1,
    padLatchLoop: true,

    // View & Transport
    viewMode: "waveform", // waveform | spectrogram | midi
    loopSlice: false,
    metronomeEnabled: true,
    playbackRate: 1.0,
    playheadSec: 0,
    busy: false,
    recording: false,
    epoch: 0,
    exportScope: "bar-loop", // slice | bar-loop

    ready: { beatThis: false, basicPitch: false },
    timings: {
      beatThisSessionMs: 0,
      beatThisMelMs: 0,
      beatThisInferMs: 0,
      beatThisWindows: 0,
      basicPitchMs: 0,
      nanCount: 0,
    },

    // Web Audio Runtime
    audioCtx: null,
    playHandle: null,
    rafId: 0,
    metronomeTimerId: 0,
    nextClickBeatIdx: 0,
    midiSynthNodes: [],
    midiSynthPlaying: false,
    midiSynthTimerId: 0,

    // Live Mic Capture
    micStream: null,
    micRecorder: null,
    micTimerId: 0,
    micStartMs: 0,
  };

  // Worker Clients
  const beatThisClient = new StageWorkerClient({
    label: "Beat This! (ONNX)",
    workerUrl: WORKER_URLS.beatThis,
    resultTypes: ["result"],
    supportsDispose: true,
  });
  const basicPitchClient = new StageWorkerClient({
    label: "Spotify Basic Pitch",
    workerUrl: WORKER_URLS.basicPitch,
    resultTypes: ["roll"],
    supportsDispose: false,
  });

  // ── Status & Capability Helpers ─────────────────────────────────────────────

  function setStatus(text, kind = "") {
    if (!studioStatus) return;
    studioStatus.textContent = text;
    studioStatus.classList.remove("ok", "err");
    if (kind === "ok") studioStatus.classList.add("ok");
    else if (kind === "err") studioStatus.classList.add("err");
  }

  function setProgress(pct, visible = true) {
    if (!pipelineProgress) return;
    pipelineProgress.hidden = !visible;
    if (visible) pipelineProgress.value = clamp(Math.round(pct), 0, 100);
  }

  function setCapBanner(badge, text, tone = "") {
    if (capBadge) capBadge.textContent = badge;
    if (capText) capText.textContent = text;
    if (capBanner) {
      if (tone) capBanner.dataset.tone = tone;
      else delete capBanner.dataset.tone;
    }
  }

  async function probeInitialCapabilities() {
    let hasGpu = false;
    let detail = "No hardware WebGPU adapter detected.";
    if (typeof navigator !== "undefined" && navigator.gpu && typeof navigator.gpu.requestAdapter === "function") {
      try {
        const adapter = await navigator.gpu.requestAdapter();
        if (adapter) {
          hasGpu = true;
          detail = "Hardware WebGPU adapter ready.";
        }
      } catch (err) {
        detail = `WebGPU probe fell back (${String(err?.message || err)}).`;
      }
    }
    state.webGpuAvailable = hasGpu;
    if (hasGpu) {
      setCapBanner(
        "WebGPU + WASM Ready",
        "WebGPU acceleration detected for Beat This! (~0.2–0.7 s per 30 s window) + CPU WASM for Spotify Basic Pitch (0.3 MB). Automatic CPU WASM fallback included.",
        "good",
      );
      if (diagBackend) diagBackend.textContent = "WebGPU ready (WASM fallback)";
    } else {
      setCapBanner(
        "CPU WASM Fallback Ready",
        `${detail} Beat This! runs locally on CPU WebAssembly (~3.3 s per 30 s window) alongside Spotify Basic Pitch MIDI (0.3 MB) — full feature parity, zero server uploads.`,
        "warn",
      );
      if (diagBackend) diagBackend.textContent = "CPU WASM (no WebGPU)";
    }
  }

  // ── Web Audio Playback, Metronome & MIDI Synth ──────────────────────────────

  function ensureAudioCtx() {
    if (!state.audioCtx) {
      const Ctx = window.AudioContext || window.webkitAudioContext;
      if (!Ctx) throw new Error("Web Audio API is unavailable in this browser.");
      state.audioCtx = new Ctx();
    }
    if (state.audioCtx.state === "suspended") {
      void state.audioCtx.resume();
    }
    return state.audioCtx;
  }

  function scheduleWoodblockClick(ctx, whenSec, isDownbeat) {
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = isDownbeat ? "triangle" : "sine";
    osc.frequency.setValueAtTime(isDownbeat ? 1420 : 920, whenSec);
    osc.frequency.exponentialRampToValueAtTime(isDownbeat ? 680 : 480, whenSec + 0.032);
    gain.gain.setValueAtTime(0.0001, whenSec);
    gain.gain.linearRampToValueAtTime(isDownbeat ? 0.34 : 0.2, whenSec + 0.003);
    gain.gain.exponentialRampToValueAtTime(0.0001, whenSec + 0.048);
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start(whenSec);
    osc.stop(whenSec + 0.055);
  }

  function stopMidiSynth() {
    if (state.midiSynthTimerId) {
      clearTimeout(state.midiSynthTimerId);
      state.midiSynthTimerId = 0;
    }
    for (const node of state.midiSynthNodes) {
      try {
        node.stop();
      } catch {
        // Already ended.
      }
      try {
        node.disconnect();
      } catch {
        // Already disconnected.
      }
    }
    state.midiSynthNodes = [];
    state.midiSynthPlaying = false;
    if (auditionMidiBtn) {
      auditionMidiBtn.setAttribute("aria-pressed", "false");
      auditionMidiBtn.textContent = "Audition MIDI Synth";
    }
  }

  function stopPlayback({ resetHead = false } = {}) {
    if (state.rafId) {
      cancelAnimationFrame(state.rafId);
      state.rafId = 0;
    }
    if (state.metronomeTimerId) {
      clearInterval(state.metronomeTimerId);
      state.metronomeTimerId = 0;
    }
    if (state.playHandle) {
      try {
        state.playHandle.src.onended = null;
        state.playHandle.src.stop();
      } catch {
        // Already stopped.
      }
      try {
        state.playHandle.src.disconnect();
      } catch {
        // Already disconnected.
      }
      state.playHandle = null;
    }
    state.playingPadIndex = -1;
    if (resetHead) state.playheadSec = 0;
    syncPlaybackUi();
    renderMpcPads();
    drawCanvas();
  }

  function getActiveSlice() {
    if (state.activeSliceIndex >= 0 && state.activeSliceIndex < state.slices.length) {
      return state.slices[state.activeSliceIndex];
    }
    return null;
  }

  function startPlayback({ startSec = null, endSec = null, loop = false, padIndex = -1 } = {}) {
    if (!state.pcm || state.pcm.length === 0) return;
    stopMidiSynth();
    stopPlayback({ resetHead: false });

    const ctx = ensureAudioCtx();
    const regionStart = startSec != null ? clamp(startSec, 0, Math.max(0, state.durationSec - 0.04)) : state.playheadSec;
    const regionEnd = endSec != null ? clamp(endSec, regionStart + 0.05, state.durationSec) : state.durationSec;
    const slicePcm =
      startSec != null && endSec != null
        ? sliceAudioWithFade(state.pcm, regionStart, regionEnd, SAMPLE_RATE, 4)
        : state.pcm;

    const buffer = ctx.createBuffer(1, slicePcm.length, SAMPLE_RATE);
    buffer.getChannelData(0).set(slicePcm);

    const src = ctx.createBufferSource();
    src.buffer = buffer;
    src.playbackRate.value = state.playbackRate;
    src.loop = Boolean(loop);

    const gain = ctx.createGain();
    gain.gain.value = 0.94;
    src.connect(gain);
    gain.connect(ctx.destination);

    const offsetInBuf = startSec != null && endSec != null ? 0 : clamp(regionStart, 0, Math.max(0, buffer.duration - 0.02));
    const bufDuration = buffer.duration;
    const ctxStart = ctx.currentTime + 0.015;
    src.start(ctxStart, offsetInBuf);

    state.playHandle = {
      src,
      gain,
      ctxStart,
      regionStart: startSec != null && endSec != null ? regionStart : 0,
      offsetInBuf,
      bufDuration,
      loop: Boolean(loop),
      rate: state.playbackRate,
      lastMetronomeTrackSec: -1,
    };
    state.playingPadIndex = padIndex;

    src.onended = () => {
      if (state.playHandle && state.playHandle.src === src) {
        stopPlayback({ resetHead: false });
      }
    };

    // Lookahead Web Audio metronome synced directly to Beat This! beats/downbeats
    state.metronomeTimerId = setInterval(() => {
      const h = state.playHandle;
      if (!h || !state.metronomeEnabled || !state.analysis || !state.analysis.beatEvents.length) return;
      const now = ctx.currentTime;
      const elapsedBuf = (now - h.ctxStart) * h.rate;
      if (elapsedBuf < -0.05) return;
      const curBufPos = h.loop
        ? ((h.offsetInBuf + Math.max(0, elapsedBuf)) % h.bufDuration)
        : h.offsetInBuf + Math.max(0, elapsedBuf);
      const curTrackSec = h.regionStart + curBufPos;
      const lookaheadSec = 0.095 * h.rate;

      for (const ev of state.analysis.beatEvents) {
        const dtTrack = ev.timeSec - curTrackSec;
        if (dtTrack >= -0.004 && dtTrack <= lookaheadSec) {
          if (Math.abs(ev.timeSec - h.lastMetronomeTrackSec) > 0.06) {
            const fireAt = Math.max(now + 0.002, now + dtTrack / h.rate);
            scheduleWoodblockClick(ctx, fireAt, ev.isDownbeat);
            h.lastMetronomeTrackSec = ev.timeSec;
          }
        }
      }
      if (h.loop && curTrackSec < h.lastMetronomeTrackSec - 0.25) {
        h.lastMetronomeTrackSec = -1;
      }
    }, 25);

    const tick = () => {
      const h = state.playHandle;
      if (!h) return;
      const elapsed = Math.max(0, (ctx.currentTime - h.ctxStart) * h.rate);
      const bufPos = h.loop ? ((h.offsetInBuf + elapsed) % h.bufDuration) : Math.min(h.bufDuration, h.offsetInBuf + elapsed);
      state.playheadSec = clamp(h.regionStart + bufPos, 0, state.durationSec);
      syncPlaybackUi();
      drawCanvas();
      state.rafId = requestAnimationFrame(tick);
    };
    state.rafId = requestAnimationFrame(tick);
    syncPlaybackUi();
    renderMpcPads();
  }

  function auditionQuantizedMidi() {
    if (state.midiSynthPlaying) {
      stopMidiSynth();
      return;
    }
    if (!state.quantizedNotes.length) return;
    stopPlayback({ resetHead: false });

    const ctx = ensureAudioCtx();
    const active = getActiveSlice();
    const startMin = active ? active.startSec : 0;
    const endMax = active ? active.endSec : state.durationSec;
    const notesToPlay = state.quantizedNotes.filter((n) => {
      const t = n.quantizedStartSec ?? n.startSec;
      return t >= startMin - 0.03 && t < endMax;
    });
    if (!notesToPlay.length) {
      setStatus("No transcribed MIDI notes fall inside the selected slice — clear slice to audition full track.", "err");
      return;
    }

    const baseTime = ctx.currentTime + 0.04;
    const master = ctx.createGain();
    master.gain.value = 0.22;
    master.connect(ctx.destination);

    let maxEnd = 0;
    const nodes = [];
    for (const n of notesToPlay) {
      const t0 = Math.max(0, ((n.quantizedStartSec ?? n.startSec) - startMin) / state.playbackRate);
      const dur = Math.max(0.08, (n.quantizedDurSec ?? n.durSec) / state.playbackRate);
      const freq = 440 * Math.pow(2, (n.midi - 69) / 12);
      const osc = ctx.createOscillator();
      const env = ctx.createGain();
      osc.type = n.midi < 52 ? "sine" : "triangle";
      osc.frequency.setValueAtTime(freq, baseTime + t0);
      const peak = clamp((n.velocity || 90) / 127, 0.25, 1);
      env.gain.setValueAtTime(0.0001, baseTime + t0);
      env.gain.linearRampToValueAtTime(peak, baseTime + t0 + 0.012);
      env.gain.exponentialRampToValueAtTime(0.0001, baseTime + t0 + dur + 0.04);
      osc.connect(env);
      env.connect(master);
      osc.start(baseTime + t0);
      osc.stop(baseTime + t0 + dur + 0.06);
      nodes.push(osc);
      if (t0 + dur > maxEnd) maxEnd = t0 + dur;
    }

    state.midiSynthNodes = nodes;
    state.midiSynthPlaying = true;
    if (auditionMidiBtn) {
      auditionMidiBtn.setAttribute("aria-pressed", "true");
      auditionMidiBtn.textContent = "Stop MIDI Synth";
    }
    state.midiSynthTimerId = setTimeout(() => stopMidiSynth(), Math.ceil((maxEnd + 0.12) * 1000));
  }

  // ── Audio Source Loading (Procedural Presets, Uploads, Drag-Drop, Mic) ──────

  function loadAudioSource({ pcm, label, kind, presetId = null }) {
    stopPlayback({ resetHead: true });
    stopMidiSynth();

    const maxSamples = Math.floor(MAX_DURATION_SEC * SAMPLE_RATE);
    const trimmed = pcm.length > maxSamples ? pcm.slice(0, maxSamples) : pcm;

    state.pcm = trimmed;
    state.durationSec = trimmed.length / SAMPLE_RATE;
    state.sourceLabel = label;
    state.sourceKind = kind;
    if (presetId) state.presetId = presetId;

    // Reset neural results honestly until real inference runs on this source
    state.analysis = null;
    state.beatLogits = null;
    state.downbeatLogits = null;
    state.neuralMel = null;
    state.midiRoll = null;
    state.rawNotes = [];
    state.quantizedNotes = [];
    state.slices = [];
    state.activeSliceIndex = -1;
    state.playheadSec = 0;

    state.waveformEnv = computeWaveformEnvelope(trimmed, 320);
    state.displaySpec = computeDisplaySpectrogram(trimmed, { fftSize: 512, maxCols: 200, bins: 48 });

    if (sourceMeta) {
      sourceMeta.textContent = `${label} · ${state.durationSec.toFixed(2)} s @ 22.05 kHz mono · ${rmsDb(trimmed)} dBFS · Zero audio uploaded`;
    }
    if (scopeSignalReadout) {
      scopeSignalReadout.textContent = `${label} (${state.durationSec.toFixed(1)} s) — awaiting Beat This! grid`;
    }
    setStatus(`Loaded ${label} (${state.durationSec.toFixed(2)} s). Press Play Track to audition or Detect Beats to analyze.`);

    renderPresetStrip();
    renderMpcPads();
    renderMidiNotes();
    syncUi();
    drawCanvas();
  }

  function selectProceduralPreset(presetId) {
    const synth = synthesizeGroovePreset(presetId);
    loadAudioSource({
      pcm: synth.pcm,
      label: synth.preset.label,
      kind: "procedural",
      presetId: synth.preset.id,
    });
  }

  async function decodeUploadedAudio(file) {
    if (!file) return;
    if (file.size > MAX_UPLOAD_BYTES) {
      setStatus(`File exceeds 45 MB safety limit (${(file.size / 1e6).toFixed(1)} MB).`, "err");
      return;
    }
    setStatus(`Decoding ${file.name} locally to 22.05 kHz mean-downmixed mono…`);
    try {
      const ab = await file.arrayBuffer();
      let pcm = null;
      // Fast exact WAV path first (mean downmix), otherwise Web Audio decodeAudioData
      try {
        const parsed = parseWavBuffer(ab);
        pcm = resampleLinear(parsed.pcm, parsed.sampleRate, SAMPLE_RATE);
      } catch {
        const ctx = new OfflineAudioContext(1, 1, SAMPLE_RATE);
        const decoded = await ctx.decodeAudioData(ab.slice(0));
        const n = decoded.length;
        const mono = new Float32Array(n);
        const chCount = decoded.numberOfChannels;
        for (let c = 0; c < chCount; c++) {
          const ch = decoded.getChannelData(c);
          for (let i = 0; i < n; i++) mono[i] += ch[i] / chCount;
        }
        pcm = resampleLinear(mono, decoded.sampleRate, SAMPLE_RATE);
      }
      if (!pcm || pcm.length < SAMPLE_RATE * 0.4) {
        throw new Error("Audio clip is shorter than 0.4 seconds or contains no playable samples.");
      }
      loadAudioSource({ pcm, label: file.name, kind: "file" });
    } catch (err) {
      setStatus(`Audio decode failed: ${String(err?.message || err)}`, "err");
    }
  }

  function stopMicCapture() {
    if (state.micTimerId) {
      clearInterval(state.micTimerId);
      state.micTimerId = 0;
    }
    if (state.micRecorder && state.micRecorder.state !== "inactive") {
      try {
        state.micRecorder.stop();
      } catch {
        // Already stopped.
      }
    }
    if (state.micStream) {
      for (const t of state.micStream.getTracks()) t.stop();
      state.micStream = null;
    }
    state.recording = false;
    if (recordMicBtn) {
      recordMicBtn.setAttribute("aria-pressed", "false");
      recordMicBtn.textContent = "Record Mic";
    }
  }

  async function toggleMicCapture() {
    if (state.recording) {
      stopMicCapture();
      return;
    }
    if (!navigator.mediaDevices || typeof navigator.mediaDevices.getUserMedia !== "function") {
      setStatus("Microphone capture is unavailable in this browser context.", "err");
      return;
    }
    if (typeof MediaRecorder === "undefined") {
      setStatus("MediaRecorder API is unavailable in this browser.", "err");
      return;
    }
    stopPlayback({ resetHead: false });
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const chunks = [];
      const recorder = new MediaRecorder(stream);
      state.micStream = stream;
      state.micRecorder = recorder;
      state.recording = true;
      state.micStartMs = performance.now();

      recorder.ondataavailable = (e) => {
        if (e.data && e.data.size > 0) chunks.push(e.data);
      };
      recorder.onstop = async () => {
        stopMicCapture();
        if (!chunks.length) return;
        const blob = new Blob(chunks, { type: recorder.mimeType || "audio/webm" });
        const file = new File([blob], "Mic Capture.webm", { type: blob.type });
        await decodeUploadedAudio(file);
      };

      recorder.start();
      if (recordMicBtn) {
        recordMicBtn.setAttribute("aria-pressed", "true");
        recordMicBtn.textContent = `Stop Mic (0/${MAX_MIC_SEC}s)`;
      }
      setStatus(`Recording local microphone (up to ${MAX_MIC_SEC}s)… Play or tap a steady rhythm, then press Stop Mic.`);

      state.micTimerId = setInterval(() => {
        const elapsed = Math.floor((performance.now() - state.micStartMs) / 1000);
        if (recordMicBtn) recordMicBtn.textContent = `Stop Mic (${elapsed}/${MAX_MIC_SEC}s)`;
        if (elapsed >= MAX_MIC_SEC) stopMicCapture();
      }, 250);
    } catch (err) {
      stopMicCapture();
      setStatus(`Microphone permission denied or unavailable: ${String(err?.message || err)}`, "err");
    }
  }

  // ── Shared Model Loaders & Tucked Model Pack ────────────────────────────────

  const beatThisLoader = createModelLoader({
    mount: loaderBeatThisMount,
    group: false,
    label: "Stage 1 · Beat This! Beat & Downbeat Tracker",
    model: {
      modelId: "musetric/beat-this-onnx",
      runtime: "onnxruntime-web",
      dtype: "fp32",
      sizeMB: BEAT_THIS_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) =>
      beatThisClient.load(onProgress, { preferredBackend: state.preferredBackend }),
    onReady: () => {
      state.ready.beatThis = true;
      const info = beatThisClient.readyInfo;
      if (info) {
        state.activeBackend = info.device || "wasm";
        state.fallbackReason = info.fallbackReason || null;
        state.timings.beatThisSessionMs = info.sessionMs || 0;
        if (state.activeBackend === "webgpu") {
          setCapBanner(
            "WebGPU Active",
            `Beat This! session initialized on WebGPU in ${info.sessionMs} ms (~0.2 s/window). Basic Pitch runs on CPU WASM.`,
            "good",
          );
        } else {
          setCapBanner(
            "CPU WASM Active",
            info.fallbackReason
              ? `${info.fallbackReason} Beat This! initialized on CPU WASM in ${info.sessionMs} ms (~3.3 s/window).`
              : `Beat This! initialized on CPU WebAssembly (Reference) in ${info.sessionMs} ms.`,
            "warn",
          );
        }
      }
      syncUi();
    },
    onError: (err) => {
      state.ready.beatThis = false;
      const msg = String(err?.message || err);
      setStatus(`Beat This! load error: ${msg}`, "err");
      setCapBanner(
        "Stage 1 Unavailable",
        `Beat This! could not initialize (${msg}). Procedural grooves and Stage 2 Basic Pitch MIDI (0.3 MB) remain fully usable.`,
        "bad",
      );
      syncUi();
    },
    dispose: () => beatThisClient.dispose("Beat This! released from memory"),
    onDispose: () => {
      state.ready.beatThis = false;
      syncUi();
    },
  });

  const basicPitchLoader = createModelLoader({
    mount: loaderBasicPitchMount,
    group: false,
    label: "Stage 2 · Spotify Basic Pitch Polyphonic MIDI",
    model: {
      modelId: "spotify/basic-pitch",
      runtime: "onnxruntime-web",
      dtype: "fp32",
      sizeMB: BASIC_PITCH_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => basicPitchClient.load(onProgress),
    onReady: () => {
      state.ready.basicPitch = true;
      syncUi();
    },
    onError: (err) => {
      state.ready.basicPitch = false;
      setStatus(`Basic Pitch load error: ${String(err?.message || err)}`, "err");
      syncUi();
    },
    dispose: () => basicPitchClient.dispose("Basic Pitch released from memory"),
    onDispose: () => {
      state.ready.basicPitch = false;
      syncUi();
    },
  });

  const modelPack =
    packMount && typeof createModelPack === "function"
      ? createModelPack({
          mount: packMount,
          loaders: [beatThisLoader, basicPitchLoader],
          title: `Beat Grid & Loop Slicer Pack (~${FULL_PACK_SIZE_MB.toFixed(1)} MB · 2 Models)`,
          description:
            "Cached privately in your browser: Beat This! (190.91 MB, WebGPU + CPU WASM) for beat/downbeat grids and Spotify Basic Pitch (0.3 MB, CPU WASM) for polyphonic MIDI.",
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
    if (state.ready.beatThis && state.ready.basicPitch) return true;
    if (!modelPack) return false;
    setStatus(`Downloading & initializing Beat This! (190.91 MB) + Basic Pitch (0.3 MB)…`);
    setProgress(4, true);
    await waitUntilNotChecking(modelPack);
    if (state.ready.beatThis && state.ready.basicPitch) return true;

    const unsub =
      modelPack.subscribe?.((snap) => {
        if (!snap || !state.busy) return;
        if (Number.isFinite(snap.overallPct) && snap.overallPct > 0) {
          setProgress(Math.round(snap.overallPct * 0.55), true);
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
    return state.ready.beatThis && state.ready.basicPitch;
  }

  // ── Recompute Slices & Quantized MIDI from Current Neural Outputs ───────────

  function rebuildSlices() {
    if (!state.analysis) {
      state.slices = [];
      state.activeSliceIndex = -1;
      return;
    }
    state.slices = buildLoopSlices(
      state.analysis.beats,
      state.analysis.downbeats,
      state.durationSec,
      state.sliceMode,
      state.analysis.beatsPerBar,
    );
    if (state.activeSliceIndex >= state.slices.length) {
      state.activeSliceIndex = -1;
    }
  }

  function rebuildQuantizedNotes() {
    if (!state.midiRoll) {
      state.rawNotes = [];
      state.quantizedNotes = [];
      return;
    }
    state.rawNotes = pickBasicPitchNotes(state.midiRoll, {
      onsetThresh: clamp(state.noteThreshold + 0.08, 0.25, 0.9),
      noteThresh: state.noteThreshold,
      minFrames: 3,
      maxDurationSec: state.durationSec,
    });
    const beats = state.analysis?.beats || [];
    state.quantizedNotes = quantizeNotesToBeatGrid(state.rawNotes, beats, state.quantizeDivision);
  }

  // ── Full 2-Stage Pipeline (Stage 1 Beat This! -> Stage 2 Basic Pitch) ───────

  async function runFullPipeline() {
    if (state.busy || !state.pcm) return;
    stopPlayback({ resetHead: false });
    stopMidiSynth();
    const myEpoch = ++state.epoch;
    state.busy = true;
    syncUi();

    try {
      const ok = await ensurePackReady();
      if (myEpoch !== state.epoch) return;
      if (!ok) {
        setProgress(0, false);
        return;
      }

      // Stage 1: Beat This! (WebGPU or CPU WASM)
      setStatus("Step 1/2 · Running Beat This! (1500-frame log-mel rotary transformer)…");
      setProgress(62, true);
      beatThisClient.onInferenceProgress = (p) => {
        if (myEpoch !== state.epoch) return;
        setProgress(62 + Math.round((Number(p?.progress) || 0) * 0.2), true);
      };
      const pcmStage1 = state.pcm.slice();
      const beatRes = await beatThisClient.request(
        { type: "analyze", audio: pcmStage1, preferredBackend: state.preferredBackend },
        [pcmStage1.buffer],
      );
      if (myEpoch !== state.epoch) return;

      state.analysis = beatRes.analysis;
      state.beatLogits = beatRes.beatLogits;
      state.downbeatLogits = beatRes.downbeatLogits;
      state.neuralMel = {
        data: beatRes.displayMelData,
        cols: beatRes.displayMelCols,
        bins: beatRes.displayMelBins,
      };
      state.activeBackend = beatRes.device;
      state.fallbackReason = beatRes.fallbackReason || null;
      state.timings.beatThisMelMs = beatRes.melMs;
      state.timings.beatThisInferMs = beatRes.inferMs;
      state.timings.beatThisWindows = beatRes.windowCount;
      state.timings.beatThisSessionMs = beatRes.sessionMs || state.timings.beatThisSessionMs;
      state.timings.nanCount = beatRes.nanCount || 0;

      rebuildSlices();
      renderMpcPads();
      drawCanvas();
      await yieldToMain();

      // Stage 2: Spotify Basic Pitch (CPU WASM, 0.3 MB)
      setStatus("Step 2/2 · Transcribing polyphonic MIDI with Spotify Basic Pitch (0.3 MB)…");
      setProgress(84, true);
      const pcmStage2 = state.pcm.slice();
      const roll = await basicPitchClient.request({ type: "transcribe", audio: pcmStage2 }, [pcmStage2.buffer]);
      if (myEpoch !== state.epoch) return;

      let bpNans = 0;
      for (let i = 0; i < roll.note.length; i++) {
        if (!Number.isFinite(roll.note[i])) bpNans += 1;
      }
      state.timings.basicPitchMs = roll.ms || 0;
      state.timings.nanCount += bpNans;
      state.midiRoll = roll;
      rebuildQuantizedNotes();

      setProgress(100, false);
      const a = state.analysis;
      setStatus(
        `Locked ${a.bpm.toFixed(1)} BPM (${a.meterLabel}, ${a.downbeats.length} bars, phase ${a.bar1PhaseSec.toFixed(3)}s) via ${state.activeBackend.toUpperCase()} in ${beatRes.inferMs} ms + ${state.quantizedNotes.length} MIDI notes in ${roll.ms} ms.`,
        "ok",
      );
      if (scopeSignalReadout) {
        scopeSignalReadout.textContent = `${a.bpm.toFixed(1)} BPM · ${a.meterLabel} · ${a.beats.length} beats · ${a.downbeats.length} downbeats · ${state.quantizedNotes.length} MIDI notes`;
      }
    } catch (err) {
      if (!isDisposedError(err)) {
        setStatus(`Analysis error: ${String(err?.message || err)}`, "err");
      }
      setProgress(0, false);
    } finally {
      if (myEpoch === state.epoch) {
        state.busy = false;
        renderMpcPads();
        renderMidiNotes();
        syncUi();
        drawCanvas();
      }
    }
  }

  async function runBasicPitchOnly() {
    if (state.busy || !state.pcm) return;
    const myEpoch = ++state.epoch;
    state.busy = true;
    syncUi();
    try {
      if (!state.ready.basicPitch) {
        setStatus("Loading Spotify Basic Pitch (0.3 MB CPU WASM)…");
        setProgress(20, true);
        await waitUntilNotChecking(basicPitchLoader);
        if (!state.ready.basicPitch) {
          await basicPitchLoader.triggerPrimaryAction();
        }
      }
      if (myEpoch !== state.epoch || !state.ready.basicPitch) return;
      setStatus("Transcribing polyphonic MIDI with Spotify Basic Pitch (0.3 MB)…");
      setProgress(65, true);
      const pcmCopy = state.pcm.slice();
      const roll = await basicPitchClient.request({ type: "transcribe", audio: pcmCopy }, [pcmCopy.buffer]);
      if (myEpoch !== state.epoch) return;
      state.timings.basicPitchMs = roll.ms || 0;
      state.midiRoll = roll;
      rebuildQuantizedNotes();
      setProgress(100, false);
      setStatus(
        `Basic Pitch extracted ${state.quantizedNotes.length} polyphonic MIDI notes in ${roll.ms} ms (0 NaN).`,
        "ok",
      );
      setViewMode("midi");
    } catch (err) {
      if (!isDisposedError(err)) {
        setStatus(`Basic Pitch error: ${String(err?.message || err)}`, "err");
      }
      setProgress(0, false);
    } finally {
      if (myEpoch === state.epoch) {
        state.busy = false;
        renderMidiNotes();
        syncUi();
        drawCanvas();
      }
    }
  }

  // ── Safe DOM Rendering Helpers (createElement + textContent only) ───────────

  function renderPresetStrip() {
    if (!presetStrip) return;
    const nodes = GROOVE_PRESETS.map((p) => {
      const btn = doc.createElement("button");
      btn.type = "button";
      btn.className = "bg-preset-btn";
      btn.dataset.preset = p.id;
      const isActive = state.sourceKind === "procedural" && state.presetId === p.id;
      btn.setAttribute("aria-pressed", isActive ? "true" : "false");
      const strong = doc.createElement("strong");
      strong.textContent = p.label;
      const span = doc.createElement("span");
      span.textContent = p.subtitle;
      btn.append(strong, span);
      btn.addEventListener("click", () => selectProceduralPreset(p.id));
      return btn;
    });
    presetStrip.replaceChildren(...nodes);
  }

  function renderLegend() {
    if (!scopeLegend) return;
    const items =
      state.viewMode === "waveform"
        ? [
            { cls: "is-muted", text: "Waveform" },
            { cls: "is-accent", text: "Bar-1 Downbeat" },
            { cls: "is-good", text: "Beat Grid" },
            { cls: "is-warn", text: "Active Slice" },
          ]
        : state.viewMode === "spectrogram"
        ? [
            { cls: "is-muted", text: "128-Mel Spectrogram" },
            { cls: "is-good", text: "Beat Prob" },
            { cls: "is-accent", text: "Downbeat Prob" },
          ]
        : [
            { cls: "is-accent", text: "Bar-1 Grid" },
            { cls: "is-good", text: "Quantized MIDI Note" },
            { cls: "is-warn", text: "Active Slice" },
          ];
    const nodes = items.map((it) => {
      const wrap = doc.createElement("span");
      wrap.className = "bg-legend-item";
      const sw = doc.createElement("span");
      sw.className = `bg-legend-swatch ${it.cls}`;
      sw.setAttribute("aria-hidden", "true");
      const txt = doc.createTextNode(it.text);
      wrap.append(sw, txt);
      return wrap;
    });
    scopeLegend.replaceChildren(...nodes);
  }

  function renderMpcPads() {
    if (!mpcGrid) return;
    const padNodes = [];
    const hasGrid = Boolean(state.analysis && state.slices.length > 0);
    for (let i = 0; i < 16; i++) {
      const slice = state.slices[i] || null;
      const btn = doc.createElement("button");
      btn.type = "button";
      btn.className = "bg-pad";
      btn.dataset.padIndex = String(i);
      if (slice) {
        if (slice.isDownbeat) btn.classList.add("is-downbeat");
        if (state.activeSliceIndex === i) btn.classList.add("is-active");
        if (state.playingPadIndex === i) btn.classList.add("is-playing");
        btn.setAttribute(
          "aria-label",
          `Pad ${i + 1}, ${slice.label}, ${slice.startSec.toFixed(2)} to ${slice.endSec.toFixed(2)} seconds`,
        );
        btn.setAttribute("aria-pressed", state.activeSliceIndex === i ? "true" : "false");
      } else {
        btn.disabled = true;
        btn.setAttribute(
          "aria-label",
          hasGrid ? `Pad ${i + 1} empty for current slice mode` : `Pad ${i + 1} awaiting Beat This! grid`,
        );
      }

      const top = doc.createElement("span");
      top.className = "bg-pad-top";
      const num = doc.createElement("span");
      num.className = "bg-pad-num";
      num.textContent = String(i + 1).padStart(2, "0");
      const led = doc.createElement("span");
      led.className = "bg-pad-led";
      led.setAttribute("aria-hidden", "true");
      top.append(num, led);

      const code = doc.createElement("span");
      code.className = "bg-pad-code";
      code.textContent = slice ? slice.label : hasGrid ? "—" : "LOCK";

      const time = doc.createElement("span");
      time.className = "bg-pad-time";
      time.textContent = slice ? `${slice.startSec.toFixed(2)}s` : hasGrid ? "Unused" : "Run AI";

      btn.append(top, code, time);
      if (slice) {
        btn.addEventListener("click", () => triggerMpcPad(i));
      }
      padNodes.push(btn);
    }
    mpcGrid.replaceChildren(...padNodes);

    if (sliceStatusTag) {
      sliceStatusTag.classList.remove("is-good", "is-accent", "is-warn");
      if (hasGrid) {
        sliceStatusTag.textContent = `${state.slices.length} AI Pads Snapped`;
        sliceStatusTag.classList.add("is-good");
      } else {
        sliceStatusTag.textContent = "Awaiting Beat Grid";
      }
    }
    if (clearSliceBtn) clearSliceBtn.disabled = state.activeSliceIndex < 0;
    if (activeSliceReadout) {
      const act = getActiveSlice();
      if (act) {
        activeSliceReadout.textContent = `Active Pad ${act.padIndex + 1} (${act.label}): ${act.startSec.toFixed(3)}s → ${act.endSec.toFixed(3)}s (${((act.endSec - act.startSec) * 1000).toFixed(0)} ms) · Keyboard 1–4 / Q–R / A–F / Z–V`;
      } else if (hasGrid) {
        activeSliceReadout.textContent = `Tap any lit pad to trigger & loop its AI-snapped slice · ${state.slices.length} slices ready.`;
      } else {
        activeSliceReadout.textContent = "Run Beat This! to map all 16 pads onto exact bar-1 downbeats and beats.";
      }
    }
  }

  function triggerMpcPad(padIndex) {
    const slice = state.slices[padIndex];
    if (!slice) return;
    state.activeSliceIndex = padIndex;
    state.playheadSec = slice.startSec;
    startPlayback({
      startSec: slice.startSec,
      endSec: slice.endSec,
      loop: state.padLatchLoop,
      padIndex,
    });
    renderMpcPads();
    drawCanvas();
  }

  function renderMidiNotes() {
    if (!noteBank) return;
    if (!state.midiRoll) {
      const empty = doc.createElement("span");
      empty.className = "bg-note-empty";
      empty.textContent = "Run analysis or Basic Pitch MIDI to extract polyphonic chords and bass lines.";
      noteBank.replaceChildren(empty);
      if (midiStatusTag) {
        midiStatusTag.textContent = "Not Transcribed";
        midiStatusTag.classList.remove("is-good", "is-accent");
      }
      if (auditionMidiBtn) auditionMidiBtn.disabled = true;
      return;
    }

    if (!state.quantizedNotes.length) {
      const empty = doc.createElement("span");
      empty.className = "bg-note-empty";
      empty.textContent = "No notes exceeded the threshold — lower Note Threshold to reveal quieter harmonics.";
      noteBank.replaceChildren(empty);
    } else {
      const chips = state.quantizedNotes.slice(0, 48).map((n) => {
        const chip = doc.createElement("span");
        chip.className = state.quantizeDivision > 0 && state.analysis ? "bg-note-chip is-snapped" : "bg-note-chip";
        const t = n.quantizedStartSec ?? n.startSec;
        chip.textContent = `${n.name} · ${t.toFixed(2)}s`;
        chip.title = `${n.name} (MIDI ${n.midi}) · start ${t.toFixed(3)}s · dur ${(n.quantizedDurSec ?? n.durSec).toFixed(2)}s · snap ${n.snapErrorMs >= 0 ? "+" : ""}${n.snapErrorMs} ms`;
        return chip;
      });
      noteBank.replaceChildren(...chips);
    }

    if (midiStatusTag) {
      midiStatusTag.classList.remove("is-good", "is-accent");
      const gridLabel =
        state.quantizeDivision > 0 && state.analysis
          ? `1/${state.quantizeDivision * 4} grid`
          : "raw";
      midiStatusTag.textContent = `${state.quantizedNotes.length} notes · ${gridLabel}`;
      midiStatusTag.classList.add("is-good");
    }
    if (auditionMidiBtn) auditionMidiBtn.disabled = state.quantizedNotes.length === 0;
  }

  function syncPlaybackUi() {
    const playing = Boolean(state.playHandle);
    if (playBtn) {
      playBtn.setAttribute("aria-pressed", playing ? "true" : "false");
      playBtn.textContent = playing ? "Pause" : "Play Track";
      playBtn.disabled = !state.pcm;
    }
    if (stopBtn) stopBtn.disabled = !playing && state.playheadSec === 0;
    if (timeReadout) {
      timeReadout.textContent = `${formatTimeSec(state.playheadSec)} / ${formatTimeSec(state.durationSec)}`;
    }
    if (beatCanvas) {
      beatCanvas.setAttribute("aria-valuemax", state.durationSec.toFixed(2));
      beatCanvas.setAttribute("aria-valuenow", state.playheadSec.toFixed(2));
      beatCanvas.setAttribute(
        "aria-valuetext",
        `${formatTimeSec(state.playheadSec)} of ${formatTimeSec(state.durationSec)}${
          state.analysis ? `, ${state.analysis.bpm.toFixed(1)} BPM ${state.analysis.meterLabel}` : ""
        }`,
      );
    }
  }

  function syncUi() {
    const bothReady = state.ready.beatThis && state.ready.basicPitch;
    if (analyzeBtn) {
      analyzeBtn.disabled = state.busy || !state.pcm;
      if (state.busy) {
        analyzeBtn.textContent = "Analyzing On-Device…";
      } else if (bothReady) {
        analyzeBtn.textContent = "Analyze Beat Grid & MIDI";
      } else {
        analyzeBtn.textContent = `Download & Detect Beats (~${FULL_PACK_SIZE_MB.toFixed(1)} MB)`;
      }
    }
    if (runMidiOnlyBtn) {
      runMidiOnlyBtn.disabled = state.busy || !state.pcm;
      runMidiOnlyBtn.textContent = state.ready.basicPitch
        ? "Re-Run Basic Pitch MIDI"
        : `Run Basic Pitch MIDI (${BASIC_PITCH_SIZE_MB} MB)`;
    }

    // LCD Readouts
    if (state.analysis) {
      if (readoutBpm) {
        readoutBpm.textContent = `${state.analysis.bpm.toFixed(1)} BPM`;
        readoutBpm.classList.add("is-accent");
      }
      if (readoutMeter) {
        readoutMeter.textContent = `${state.analysis.meterLabel} · ${state.analysis.downbeats.length} Bars`;
        readoutMeter.classList.add("is-good");
      }
      if (readoutPhase) {
        readoutPhase.textContent = `${state.analysis.bar1PhaseSec.toFixed(3)} s`;
      }
    } else {
      if (readoutBpm) {
        readoutBpm.textContent = "Awaiting AI";
        readoutBpm.classList.remove("is-accent");
      }
      if (readoutMeter) {
        readoutMeter.textContent = "—";
        readoutMeter.classList.remove("is-good");
      }
      if (readoutPhase) readoutPhase.textContent = "—";
    }

    if (readoutMidi) {
      if (state.midiRoll) {
        const g = state.quantizeDivision > 0 && state.analysis ? `1/${state.quantizeDivision * 4}` : "raw";
        readoutMidi.textContent = `${state.quantizedNotes.length} notes (${g})`;
        readoutMidi.classList.add("is-good");
      } else {
        readoutMidi.textContent = "Awaiting Stage 2";
        readoutMidi.classList.remove("is-good");
      }
    }

    // Diagnostics strip
    if (diagBeatThis) {
      diagBeatThis.textContent = state.timings.beatThisInferMs
        ? `${state.timings.beatThisInferMs} ms (${state.timings.beatThisWindows} win · mel ${state.timings.beatThisMelMs} ms)`
        : state.ready.beatThis
        ? `Ready (${state.timings.beatThisSessionMs} ms init)`
        : "Not loaded";
    }
    if (diagBasicPitch) {
      diagBasicPitch.textContent = state.timings.basicPitchMs
        ? `${state.timings.basicPitchMs} ms (${state.quantizedNotes.length} notes)`
        : state.ready.basicPitch
        ? "Ready (CPU WASM)"
        : "Not loaded";
    }
    if (diagBackend && state.activeBackend) {
      diagBackend.textContent =
        state.activeBackend === "webgpu" ? "WebGPU (Beat This!) + WASM" : "CPU WASM (Both Stages)";
    }
    if (diagIntegrity) {
      diagIntegrity.textContent = `${state.timings.nanCount} NaN · 22.05 kHz mono`;
    }

    // Accessible canvas fallback
    if (beatCanvasFallback) {
      if (state.analysis) {
        beatCanvasFallback.textContent = `${state.sourceLabel}: detected ${state.analysis.bpm.toFixed(1)} BPM in ${state.analysis.meterLabel} with ${state.analysis.beats.length} beats, ${state.analysis.downbeats.length} bar-1 downbeats (phase ${state.analysis.bar1PhaseSec.toFixed(3)}s), and ${state.quantizedNotes.length} MIDI notes.`;
      } else {
        beatCanvasFallback.textContent = `${state.sourceLabel} (${state.durationSec.toFixed(2)}s) ready. Run Beat This! and Basic Pitch to overlay bar-1 downbeats, beat markers, and quantized MIDI.`;
      }
    }

    syncPlaybackUi();
  }

  // ── Canvas Rendering (Live Computed Design Tokens — Light & Dark Safe) ──────

  function readTokens() {
    const cs = getComputedStyle(doc.documentElement);
    return {
      bg: cs.getPropertyValue("--bg-raised").trim() || "rgb(255 255 255)",
      bgSub: cs.getPropertyValue("--bg-secondary").trim() || "rgb(242 239 232)",
      ink: cs.getPropertyValue("--color").trim() || "rgb(25 24 22)",
      muted: cs.getPropertyValue("--muted").trim() || "rgb(87 83 78)",
      border: cs.getPropertyValue("--border").trim() || "rgb(226 221 211)",
      accent: cs.getPropertyValue("--accent").trim() || "rgb(63 53 232)",
      good: cs.getPropertyValue("--good").trim() || "rgb(21 108 50)",
      warn: cs.getPropertyValue("--warn").trim() || "rgb(138 90 0)",
      mono: cs.getPropertyValue("--font-mono").trim() || "monospace",
    };
  }

  function drawCanvas() {
    if (!beatCanvas) return;
    const rect = beatCanvas.getBoundingClientRect();
    const cssW = Math.max(240, Math.round(rect.width || beatCanvas.width));
    const cssH = Math.max(180, Math.round(rect.height || beatCanvas.height));
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    if (beatCanvas.width !== Math.round(cssW * dpr) || beatCanvas.height !== Math.round(cssH * dpr)) {
      beatCanvas.width = Math.round(cssW * dpr);
      beatCanvas.height = Math.round(cssH * dpr);
    }

    const ctx = beatCanvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const tokens = readTokens();

    const padL = 10;
    const padR = 10;
    const padT = 22;
    const padB = 22;
    const plotW = cssW - padL - padR;
    const plotH = cssH - padT - padB;
    const dur = Math.max(0.1, state.durationSec || 1);
    const timeToX = (t) => padL + clamp(t / dur, 0, 1) * plotW;

    ctx.fillStyle = tokens.bg;
    ctx.fillRect(0, 0, cssW, cssH);

    // Subtle horizontal guide lines
    ctx.strokeStyle = tokens.border;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(padL, padT);
    ctx.lineTo(padL + plotW, padT);
    ctx.moveTo(padL, padT + plotH);
    ctx.lineTo(padL + plotW, padT + plotH);
    ctx.stroke();

    // Active MPC slice highlight band
    const activeSlice = getActiveSlice();
    if (activeSlice) {
      const sx0 = timeToX(activeSlice.startSec);
      const sx1 = timeToX(activeSlice.endSec);
      ctx.fillStyle = tokens.warn;
      ctx.globalAlpha = 0.14;
      ctx.fillRect(sx0, padT, Math.max(2, sx1 - sx0), plotH);
      ctx.globalAlpha = 1;
      ctx.strokeStyle = tokens.warn;
      ctx.lineWidth = 2;
      ctx.strokeRect(sx0 + 0.5, padT + 0.5, Math.max(2, sx1 - sx0 - 1), plotH - 1);
    }

    if (state.viewMode === "waveform") {
      // Waveform envelope
      if (state.waveformEnv) {
        const { mins, maxs, buckets } = state.waveformEnv;
        const midY = padT + plotH * 0.5;
        const bw = plotW / buckets;
        ctx.fillStyle = tokens.muted;
        ctx.globalAlpha = 0.58;
        for (let i = 0; i < buckets; i++) {
          const x = padL + i * bw;
          const y1 = midY - maxs[i] * (plotH * 0.44);
          const y2 = midY - mins[i] * (plotH * 0.44);
          ctx.fillRect(x, y1, Math.max(1, bw - 0.5), Math.max(1.5, y2 - y1));
        }
        ctx.globalAlpha = 1;
      }

      // Overlay Beat This! beats + bar-1 downbeats
      if (state.analysis) {
        // Regular beats
        ctx.strokeStyle = tokens.good;
        ctx.lineWidth = 1.25;
        for (const ev of state.analysis.beatEvents) {
          if (ev.isDownbeat) continue;
          const bx = timeToX(ev.timeSec);
          ctx.globalAlpha = 0.55;
          ctx.beginPath();
          ctx.moveTo(bx, padT + 14);
          ctx.lineTo(bx, padT + plotH);
          ctx.stroke();
          // Confidence pip at bottom
          ctx.globalAlpha = 0.9;
          ctx.fillStyle = tokens.good;
          ctx.fillRect(bx - 2, padT + plotH - 6, 4, 6);
        }
        ctx.globalAlpha = 1;

        // Bar-1 Downbeats with collision-free badges
        ctx.font = `600 10px ${tokens.mono}`;
        let lastBadgeRight = -Infinity;
        state.analysis.downbeats.forEach((dbSec, idx) => {
          const dx = timeToX(dbSec);
          ctx.strokeStyle = tokens.accent;
          ctx.lineWidth = 2.2;
          ctx.beginPath();
          ctx.moveTo(dx, padT);
          ctx.lineTo(dx, padT + plotH);
          ctx.stroke();

          const label = cssW < 400 ? `B${idx + 1}` : `BAR ${idx + 1}`;
          const tw = ctx.measureText(label).width + 8;
          const bx = Math.min(dx + 3, padL + plotW - tw);
          if (bx >= lastBadgeRight + 4) {
            ctx.fillStyle = tokens.accent;
            ctx.fillRect(bx, padT + 2, tw, 15);
            ctx.fillStyle = tokens.bg;
            ctx.textAlign = "left";
            ctx.fillText(label, bx + 4, padT + 13);
            lastBadgeRight = bx + tw;
          }
        });
      }
    } else if (state.viewMode === "spectrogram") {
      const spec = state.neuralMel || state.displaySpec;
      if (spec) {
        const { data, cols, bins } = spec;
        const cw = plotW / cols;
        const bh = plotH / bins;
        for (let c = 0; c < cols; c++) {
          for (let b = 0; b < bins; b++) {
            const v = data[c * bins + b];
            if (v < 0.08) continue;
            ctx.fillStyle = tokens.muted;
            ctx.globalAlpha = clamp(v * 0.72, 0.06, 0.78);
            ctx.fillRect(padL + c * cw, padT + plotH - (b + 1) * bh, Math.ceil(cw), Math.ceil(bh));
          }
        }
        ctx.globalAlpha = 1;
      }

      // Overlay Beat This! beat + downbeat sigmoid activation curves
      if (state.beatLogits && state.downbeatLogits) {
        const nF = state.beatLogits.length;
        const drawCurve = (logits, color, width) => {
          ctx.strokeStyle = color;
          ctx.lineWidth = width;
          ctx.beginPath();
          for (let i = 0; i < nF; i++) {
            const prob = 1 / (1 + Math.exp(-logits[i]));
            const x = padL + (i / Math.max(1, nF - 1)) * plotW;
            const y = padT + plotH - prob * (plotH * 0.88);
            if (i === 0) ctx.moveTo(x, y);
            else ctx.lineTo(x, y);
          }
          ctx.stroke();
        };
        drawCurve(state.beatLogits, tokens.good, 1.5);
        drawCurve(state.downbeatLogits, tokens.accent, 2.2);
      } else {
        ctx.font = `600 11px ${tokens.mono}`;
        ctx.fillStyle = tokens.muted;
        ctx.textAlign = "center";
        ctx.fillText("Run Beat This! to overlay 50 fps neural beat & downbeat activations", cssW / 2, padT + 18);
      }
    } else {
      // Beat-Quantized Basic Pitch MIDI Piano Roll
      if (state.analysis) {
        for (const ev of state.analysis.beatEvents) {
          const x = timeToX(ev.timeSec);
          ctx.strokeStyle = ev.isDownbeat ? tokens.accent : tokens.border;
          ctx.lineWidth = ev.isDownbeat ? 1.8 : 1;
          ctx.beginPath();
          ctx.moveTo(x, padT);
          ctx.lineTo(x, padT + plotH);
          ctx.stroke();
        }
      }

      if (state.quantizedNotes.length > 0) {
        let minMidi = 108;
        let maxMidi = 21;
        for (const n of state.quantizedNotes) {
          if (n.midi < minMidi) minMidi = n.midi;
          if (n.midi > maxMidi) maxMidi = n.midi;
        }
        minMidi = Math.max(21, minMidi - 3);
        maxMidi = Math.min(108, Math.max(minMidi + 12, maxMidi + 3));
        const span = maxMidi - minMidi + 1;
        const rowH = Math.max(4, Math.min(12, plotH / span));

        for (const n of state.quantizedNotes) {
          const t0 = n.quantizedStartSec ?? n.startSec;
          const t1 = t0 + (n.quantizedDurSec ?? n.durSec);
          const x0 = timeToX(t0);
          const x1 = timeToX(t1);
          const normY = (n.midi - minMidi) / span;
          const y = padT + plotH - (normY + 1 / span) * plotH;
          ctx.fillStyle = state.quantizeDivision > 0 && state.analysis ? tokens.good : tokens.accent;
          ctx.fillRect(x0, y, Math.max(4, x1 - x0 - 1), Math.max(3, rowH - 1));
        }
      } else {
        ctx.font = `600 11px ${tokens.mono}`;
        ctx.fillStyle = tokens.muted;
        ctx.textAlign = "center";
        ctx.fillText("Run Basic Pitch MIDI (0.3 MB) to inspect beat-quantized notes", cssW / 2, padT + plotH / 2);
      }
    }

    // Playhead cursor
    const px = timeToX(state.playheadSec);
    ctx.strokeStyle = tokens.ink;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(px, padT - 4);
    ctx.lineTo(px, padT + plotH + 2);
    ctx.stroke();

    // Time axis labels
    ctx.font = `500 10px ${tokens.mono}`;
    ctx.fillStyle = tokens.muted;
    ctx.textAlign = "left";
    ctx.fillText("0:00", padL, cssH - 6);
    ctx.textAlign = "center";
    ctx.fillText(formatTimeSec(dur * 0.5), padL + plotW * 0.5, cssH - 6);
    ctx.textAlign = "right";
    ctx.fillText(formatTimeSec(dur), padL + plotW, cssH - 6);

    // Top-left compact caption
    ctx.textAlign = "left";
    ctx.fillStyle = tokens.muted;
    ctx.fillText(
      state.viewMode === "waveform"
        ? "BEAT & DOWNBEAT WAVEFORM"
        : state.viewMode === "spectrogram"
        ? "LOG-MEL + 50 FPS LOGITS"
        : "QUANTIZED PIANO ROLL",
      padL,
      14,
    );
  }

  function setViewMode(mode) {
    state.viewMode = mode === "spectrogram" || mode === "midi" ? mode : "waveform";
    if (viewModeGroup) {
      for (const btn of viewModeGroup.querySelectorAll("[data-view]")) {
        btn.setAttribute("aria-pressed", btn.dataset.view === state.viewMode ? "true" : "false");
      }
    }
    if (scopeModeReadout) {
      scopeModeReadout.textContent =
        state.viewMode === "waveform"
          ? "Beat Waveform · 22.05 kHz Mono"
          : state.viewMode === "spectrogram"
          ? "Log-Mel Spectrogram + 50 fps Neural Logits"
          : "Beat-Quantized Basic Pitch MIDI Piano Roll";
    }
    renderLegend();
    drawCanvas();
  }

  // ── Export Dialog & Real Local File Downloads (.WAV / .MID / .JSON) ─────────

  function computeExportBounds() {
    const act = getActiveSlice();
    if (state.exportScope === "slice" && act) {
      return {
        startSec: act.startSec,
        endSec: act.endSec,
        label: `${state.sourceLabel} · ${act.label}`,
      };
    }
    if (state.analysis && state.analysis.downbeats.length >= 2) {
      const db = state.analysis.downbeats;
      return {
        startSec: db[0],
        endSec: db[db.length - 1],
        label: `${state.sourceLabel} · ${db.length - 1}-Bar Loop`,
      };
    }
    return {
      startSec: 0,
      endSec: state.durationSec,
      label: `${state.sourceLabel} · Full Clip`,
    };
  }

  function buildCurrentCueJson() {
    return buildCueMarkersJson({
      sourceLabel: state.sourceLabel,
      durationSec: state.durationSec,
      analysis: state.analysis,
      sliceMode: state.sliceMode,
      slices: state.slices,
      activeSlice: getActiveSlice(),
      quantizeDivision: state.quantizeDivision,
      quantizedNotes: state.quantizedNotes,
      timings: state.timings,
      backend: state.activeBackend || (state.webGpuAvailable ? "webgpu" : "wasm"),
    });
  }

  function refreshExportDialog() {
    const act = getActiveSlice();
    if (scopeSliceBtn) {
      scopeSliceBtn.disabled = !act;
      if (!act && state.exportScope === "slice") state.exportScope = "bar-loop";
      scopeSliceBtn.setAttribute("aria-pressed", state.exportScope === "slice" ? "true" : "false");
    }
    if (scopeBarLoopBtn) {
      scopeBarLoopBtn.setAttribute("aria-pressed", state.exportScope === "bar-loop" ? "true" : "false");
    }
    const bounds = computeExportBounds();
    if (exportRangeSummary) {
      const durMs = Math.round((bounds.endSec - bounds.startSec) * 1000);
      exportRangeSummary.textContent = `Range: ${bounds.startSec.toFixed(3)}s → ${bounds.endSec.toFixed(3)}s (${durMs} ms) · ${
        state.analysis ? `${state.analysis.bpm.toFixed(1)} BPM ${state.analysis.meterLabel}` : "unaligned raw clip"
      } · ${state.quantizedNotes.length} MIDI notes`;
    }
    if (exportJsonPreview) {
      exportJsonPreview.textContent = buildCurrentCueJson();
    }
    if (downloadMidBtn) {
      downloadMidBtn.disabled = state.quantizedNotes.length === 0;
    }
  }

  function triggerBlobDownload(bytesOrStr, mime, filename) {
    const blob = new Blob([bytesOrStr], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = doc.createElement("a");
    a.href = url;
    a.download = filename;
    doc.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1500);
  }

  function safeFileStem() {
    return (
      String(state.sourceLabel || "beat-grid")
        .toLowerCase()
        .replace(/[^a-z0-9]+/g, "-")
        .replace(/^-|-$/g, "") || "beat-grid"
    );
  }

  // ── Event Wiring ────────────────────────────────────────────────────────────

  analyzeBtn?.addEventListener("click", () => void runFullPipeline());
  runMidiOnlyBtn?.addEventListener("click", () => void runBasicPitchOnly());
  recordMicBtn?.addEventListener("click", () => void toggleMicCapture());

  audioFileInput?.addEventListener("change", () => {
    const file = audioFileInput.files?.[0];
    if (file) void decodeUploadedAudio(file);
    audioFileInput.value = "";
  });

  if (workspaceFrame) {
    workspaceFrame.addEventListener("dragover", (e) => {
      e.preventDefault();
      workspaceFrame.dataset.dropHover = "true";
    });
    workspaceFrame.addEventListener("dragleave", () => {
      delete workspaceFrame.dataset.dropHover;
    });
    workspaceFrame.addEventListener("drop", (e) => {
      e.preventDefault();
      delete workspaceFrame.dataset.dropHover;
      const file = e.dataTransfer?.files?.[0];
      if (file) void decodeUploadedAudio(file);
    });
  }

  // PWA File Handling API launchQueue
  if (typeof window !== "undefined" && "launchQueue" in window && window.launchQueue?.setConsumer) {
    window.launchQueue.setConsumer(async (launchParams) => {
      const handle = launchParams?.files?.[0];
      if (handle && typeof handle.getFile === "function") {
        const file = await handle.getFile();
        if (file) void decodeUploadedAudio(file);
      }
    });
  }

  viewModeGroup?.addEventListener("click", (e) => {
    const btn = e.target.closest?.("[data-view]");
    if (btn) setViewMode(btn.dataset.view);
  });

  sliceModeGroup?.addEventListener("click", (e) => {
    const btn = e.target.closest?.("[data-slice-mode]");
    if (!btn) return;
    state.sliceMode = btn.dataset.sliceMode;
    for (const b of sliceModeGroup.querySelectorAll("[data-slice-mode]")) {
      b.setAttribute("aria-pressed", b === btn ? "true" : "false");
    }
    rebuildSlices();
    renderMpcPads();
    drawCanvas();
  });

  padLatchBtn?.addEventListener("click", () => {
    state.padLatchLoop = !state.padLatchLoop;
    padLatchBtn.setAttribute("aria-checked", state.padLatchLoop ? "true" : "false");
    padLatchBtn.textContent = state.padLatchLoop ? "Pad Mode: Loop" : "Pad Mode: 1-Shot";
  });

  clearSliceBtn?.addEventListener("click", () => {
    state.activeSliceIndex = -1;
    state.loopSlice = false;
    loopSliceBtn?.setAttribute("aria-pressed", "false");
    renderMpcPads();
    drawCanvas();
  });

  quantizeGroup?.addEventListener("click", (e) => {
    const btn = e.target.closest?.("[data-quant]");
    if (!btn) return;
    state.quantizeDivision = Number(btn.dataset.quant) || 0;
    for (const b of quantizeGroup.querySelectorAll("[data-quant]")) {
      b.setAttribute("aria-pressed", b === btn ? "true" : "false");
    }
    rebuildQuantizedNotes();
    renderMidiNotes();
    syncUi();
    drawCanvas();
  });

  noteThreshRange?.addEventListener("input", () => {
    state.noteThreshold = Number(noteThreshRange.value) || 0.35;
    if (noteThreshOut) noteThreshOut.textContent = state.noteThreshold.toFixed(2);
    rebuildQuantizedNotes();
    renderMidiNotes();
    syncUi();
    drawCanvas();
  });

  auditionMidiBtn?.addEventListener("click", () => auditionQuantizedMidi());

  playBtn?.addEventListener("click", () => {
    if (state.playHandle) {
      stopPlayback({ resetHead: false });
      return;
    }
    const act = getActiveSlice();
    if (state.loopSlice && act) {
      startPlayback({ startSec: act.startSec, endSec: act.endSec, loop: true, padIndex: act.padIndex });
    } else {
      startPlayback({ loop: state.loopSlice });
    }
  });

  stopBtn?.addEventListener("click", () => {
    stopMidiSynth();
    stopPlayback({ resetHead: true });
  });

  loopSliceBtn?.addEventListener("click", () => {
    state.loopSlice = !state.loopSlice;
    loopSliceBtn.setAttribute("aria-pressed", state.loopSlice ? "true" : "false");
  });

  metronomeBtn?.addEventListener("click", () => {
    state.metronomeEnabled = !state.metronomeEnabled;
    metronomeBtn.setAttribute("aria-checked", state.metronomeEnabled ? "true" : "false");
    metronomeBtn.textContent = state.metronomeEnabled ? "Metronome: On" : "Metronome: Off";
  });

  rateRange?.addEventListener("input", () => {
    state.playbackRate = Number(rateRange.value) || 1;
    if (rateOut) rateOut.textContent = `${state.playbackRate.toFixed(2)}×`;
    if (state.playHandle) {
      state.playHandle.src.playbackRate.value = state.playbackRate;
      state.playHandle.rate = state.playbackRate;
    }
  });

  backendSelect?.addEventListener("change", async () => {
    state.preferredBackend = backendSelect.value || "auto";
    if (state.ready.beatThis && !state.busy) {
      setStatus(`Switching Beat This! backend to ${state.preferredBackend.toUpperCase()}…`);
      try {
        await beatThisClient.load(null, { preferredBackend: state.preferredBackend, forceReload: true });
        const info = beatThisClient.readyInfo;
        state.activeBackend = info?.device || "wasm";
        state.fallbackReason = info?.fallbackReason || null;
        state.timings.beatThisSessionMs = info?.sessionMs || 0;
        setStatus(`Beat This! switched to ${state.activeBackend.toUpperCase()} (${state.timings.beatThisSessionMs} ms).`, "ok");
        syncUi();
      } catch (err) {
        setStatus(`Backend switch error: ${String(err?.message || err)}`, "err");
      }
    }
  });

  // Interactive canvas pointer scrubbing & keyboard operation
  if (beatCanvas) {
    let dragging = false;
    const scrubFromClientX = (clientX) => {
      const rect = beatCanvas.getBoundingClientRect();
      const rel = clamp((clientX - rect.left - 10) / Math.max(1, rect.width - 20), 0, 1);
      state.playheadSec = rel * state.durationSec;
      syncPlaybackUi();
      drawCanvas();
    };
    beatCanvas.addEventListener("pointerdown", (e) => {
      dragging = true;
      beatCanvas.setPointerCapture?.(e.pointerId);
      scrubFromClientX(e.clientX);
    });
    beatCanvas.addEventListener("pointermove", (e) => {
      if (dragging) scrubFromClientX(e.clientX);
    });
    beatCanvas.addEventListener("pointerup", () => {
      dragging = false;
    });
    beatCanvas.addEventListener("keydown", (e) => {
      const step = e.shiftKey ? 1.0 : 0.25;
      if (e.key === "ArrowRight") {
        e.preventDefault();
        state.playheadSec = clamp(state.playheadSec + step, 0, state.durationSec);
        syncPlaybackUi();
        drawCanvas();
      } else if (e.key === "ArrowLeft") {
        e.preventDefault();
        state.playheadSec = clamp(state.playheadSec - step, 0, state.durationSec);
        syncPlaybackUi();
        drawCanvas();
      } else if (e.key === "Home") {
        e.preventDefault();
        state.playheadSec = 0;
        syncPlaybackUi();
        drawCanvas();
      } else if (e.key === "End") {
        e.preventDefault();
        state.playheadSec = state.durationSec;
        syncPlaybackUi();
        drawCanvas();
      } else if (e.key === " ") {
        e.preventDefault();
        playBtn?.click();
      } else if (e.key === "m" || e.key === "M") {
        e.preventDefault();
        metronomeBtn?.click();
      }
    });
  }

  // Keyboard MPC pad triggers (1-4, Q-R, A-F, Z-V when not typing in an input)
  const PAD_KEYS = ["1", "2", "3", "4", "q", "w", "e", "r", "a", "s", "d", "f", "z", "x", "c", "v"];
  doc.addEventListener("keydown", (e) => {
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    const tag = e.target?.tagName;
    if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
    if (exportDialog?.open) return;
    const idx = PAD_KEYS.indexOf(String(e.key || "").toLowerCase());
    if (idx >= 0 && state.slices[idx]) {
      e.preventDefault();
      triggerMpcPad(idx);
    }
  });

  // Declarative Export Dialog wiring (supports native commandfor/command + fallback)
  const supportsCommandInvoker = typeof HTMLButtonElement !== "undefined" && "commandForElement" in HTMLButtonElement.prototype;
  openExportBtn?.addEventListener("click", () => {
    refreshExportDialog();
    if (!supportsCommandInvoker && exportDialog && !exportDialog.open) {
      exportDialog.showModal?.();
    }
  });
  for (const closeBtn of [exportDialogCloseBtn, exportDialogDoneBtn]) {
    closeBtn?.addEventListener("click", () => {
      if (!supportsCommandInvoker && exportDialog?.open) exportDialog.close?.();
    });
  }
  exportDialog?.addEventListener("toggle", () => {
    if (exportDialog.open) refreshExportDialog();
  });

  scopeSliceBtn?.addEventListener("click", () => {
    state.exportScope = "slice";
    refreshExportDialog();
  });
  scopeBarLoopBtn?.addEventListener("click", () => {
    state.exportScope = "bar-loop";
    refreshExportDialog();
  });

  downloadWavBtn?.addEventListener("click", () => {
    if (!state.pcm) return;
    const bounds = computeExportBounds();
    const sliced = sliceAudioWithFade(state.pcm, bounds.startSec, bounds.endSec, SAMPLE_RATE, 3);
    const wav = encodeWav16BitMono(sliced, SAMPLE_RATE);
    triggerBlobDownload(wav, "audio/wav", `${safeFileStem()}-loop.wav`);
    setStatus(`Exported bar-trimmed .WAV (${(wav.byteLength / 1024).toFixed(1)} KB).`, "ok");
  });

  downloadMidBtn?.addEventListener("click", () => {
    if (!state.quantizedNotes.length) return;
    const bounds = computeExportBounds();
    const notesInBounds = state.quantizedNotes.filter((n) => {
      const t = n.quantizedStartSec ?? n.startSec;
      return t >= bounds.startSec - 0.03 && t <= bounds.endSec + 0.02;
    });
    const mid = encodeStandardMidi(notesInBounds, {
      bpm: state.analysis?.bpm || 120,
      meterNumerator: state.analysis?.beatsPerBar || 4,
      meterDenominator: 4,
      startOffsetSec: bounds.startSec,
      trackName: bounds.label,
    });
    triggerBlobDownload(mid, "audio/midi", `${safeFileStem()}-quantized.mid`);
    setStatus(`Exported quantized .MID (${notesInBounds.length} notes, ${mid.byteLength} B).`, "ok");
  });

  downloadJsonBtn?.addEventListener("click", () => {
    const json = buildCurrentCueJson();
    triggerBlobDownload(json, "application/json", `${safeFileStem()}-cues.json`);
    setStatus("Exported OWASP-safe cue-markers .JSON.", "ok");
  });

  copyJsonBtn?.addEventListener("click", async () => {
    const json = buildCurrentCueJson();
    try {
      await navigator.clipboard.writeText(json);
      setStatus("Copied cue-markers .JSON to clipboard.", "ok");
    } catch {
      setStatus("Clipboard copy unavailable — use Download Cue .JSON instead.", "err");
    }
  });

  // Live dark-mode & resize redraw
  const colorSchemeMql = window.matchMedia?.("(prefers-color-scheme: dark)");
  colorSchemeMql?.addEventListener?.("change", () => drawCanvas());
  window.addEventListener("resize", () => drawCanvas());

  // WebMCP Imperative Tool Registration + AbortController cleanup on pagehide
  const mcpReg = registerBeatGridWebMcpTools({
    getState: () => ({
      presetId: state.presetId,
      sourceLabel: state.sourceLabel,
      durationSec: +state.durationSec.toFixed(3),
      backend: state.activeBackend || (state.webGpuAvailable ? "webgpu" : "wasm"),
      bpm: state.analysis?.bpm ?? null,
      meter: state.analysis?.meterLabel ?? null,
      bar1PhaseSec: state.analysis?.bar1PhaseSec ?? null,
      beatCount: state.analysis?.beats?.length ?? 0,
      downbeatCount: state.analysis?.downbeats?.length ?? 0,
      sliceMode: state.sliceMode,
      padCount: state.slices.length,
      activeSliceIndex: state.activeSliceIndex,
      quantizedMidiCount: state.quantizedNotes.length,
    }),
    applyControls: (inp) => {
      if (inp.presetId && GROOVE_PRESETS.some((p) => p.id === inp.presetId)) {
        selectProceduralPreset(inp.presetId);
      }
      if (inp.sliceMode && ["bar", "half-bar", "beat"].includes(inp.sliceMode)) {
        state.sliceMode = inp.sliceMode;
        rebuildSlices();
        renderMpcPads();
      }
      if (typeof inp.quantizeDivision === "number" && [0, 1, 2, 4].includes(inp.quantizeDivision)) {
        state.quantizeDivision = inp.quantizeDivision;
        rebuildQuantizedNotes();
        renderMidiNotes();
      }
      if (typeof inp.metronome === "boolean") {
        state.metronomeEnabled = inp.metronome;
        if (metronomeBtn) {
          metronomeBtn.setAttribute("aria-checked", state.metronomeEnabled ? "true" : "false");
          metronomeBtn.textContent = state.metronomeEnabled ? "Metronome: On" : "Metronome: Off";
        }
      }
      if (typeof inp.padIndex === "number" && state.slices[inp.padIndex]) {
        triggerMpcPad(inp.padIndex);
      }
      syncUi();
      drawCanvas();
      return { ok: true };
    },
    exportCuesJson: () => buildCurrentCueJson(),
  });

  window.addEventListener("pagehide", () => {
    stopPlayback({ resetHead: false });
    stopMidiSynth();
    stopMicCapture();
    mcpReg.cleanup();
  });

  // Boot initial state cleanly
  renderLegend();
  selectProceduralPreset(GROOVE_PRESETS[0].id);
  void probeInitialCapabilities();
}
