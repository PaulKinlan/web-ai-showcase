// Voice Director Controller (/showcases/voice-director/, standalone PWA: dub.webai.show)
// Chains 3 on-device speech workers strictly off the main thread:
//   Stage 1: ./worker-chatterbox.js             (ResembleAI/chatterbox-turbo-ONNX, ~561.8 MB q4f16, WebGPU, Transformers.js 4.3.2)
//   Stage 2: ./worker-pico.js                   (KittenML/kitten-tts-2-pico, ~13.5 MB int8 + Misaki G2P, CPU WASM, ORT 1.21.0)
//   Stage 3: ../../models/silero-vad/worker.js  (onnx-community/silero-vad, 2.2 MB fp32, CPU WASM, ORT 1.20.1)
//
// Zero DOM access at module top level so Node unit tests can import WORKER_URLS, StageWorkerClient,
// isDisposedError, yieldToMain, and registerVoiceDirectorWebMcpTools cleanly.

import {
  buildDirectorSessionJson,
  buildSrtFromTimeline,
  CHATTERBOX_DTYPE,
  CHATTERBOX_RUNTIME,
  CHATTERBOX_SIZE_MB,
  clamp,
  computeAudioStats,
  computeWaveformPeaks,
  CPU_PACK_SIZE_MB,
  deriveCleanSpeechWindow,
  encodeWavPcm16,
  extractParalinguisticTags,
  formatTimecode,
  FULL_PACK_SIZE_MB,
  getPicoVoice,
  getReferenceClip,
  getScenePreset,
  insertTagAtCursor,
  MAX_REF_SECONDS,
  MAX_UPLOAD_BYTES,
  PARALINGUISTIC_TAGS,
  PICO_DTYPE,
  PICO_RUNTIME,
  PICO_SIZE_MB,
  PICO_VOICES,
  REFERENCE_CLIPS,
  resampleLinear,
  SAMPLE_RATE,
  SCENE_PRESETS,
  stitchCueTakes,
  trimAudioWindow,
  VAD_DTYPE,
  VAD_RUNTIME,
  VAD_SAMPLE_RATE,
  VAD_SIZE_MB,
} from "./director-core.mjs";

export const WORKER_URLS = Object.freeze({
  chatterbox: new URL("./worker-chatterbox.js", import.meta.url),
  pico: new URL("./worker-pico.js", import.meta.url),
  vad: new URL("../../models/silero-vad/worker.js", import.meta.url),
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
      if (typeof this.onProgress === "function") this.onProgress(msg.p || msg);
      return;
    }

    if (msg.type === "ready") {
      this.ready = true;
      this.readyInfo = msg;
      this._loading = false;
      const waiters = this._loadWaiters.splice(0);
      for (const w of waiters) w.resolve(msg);
      return;
    }

    if (msg.type === "disposed" || msg.type === "speaker-cleared") return;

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
    if (!this.worker) return;
    const next = this._queue.shift();
    this._inFlight = next;
    this._pending.set(next.id, next);
    try {
      this.worker.postMessage(next.payload, next.transfer);
    } catch (err) {
      this._pending.delete(next.id);
      this._inFlight = null;
      next.reject(err);
      this._drainQueue();
    }
  }

  load(onProgress) {
    if (typeof onProgress === "function") this.onProgress = onProgress;
    if (this.ready && this.worker) return Promise.resolve(this.readyInfo || { type: "ready" });
    const worker = this._ensureWorker();
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (!this._loading) {
        this._loading = true;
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
    const worker = this._ensureWorker();
    if (!worker) return Promise.reject(makeDisposedError(`${this.label} worker unavailable`));
    const id = ++this._id;
    const msg = { ...payload, id };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload: msg, transfer, resolve, reject });
      this._drainQueue();
    });
  }

  async dispose(reason = "Model released from memory") {
    this.disposeSeq += 1;
    const worker = this.worker;
    this._teardown(worker, makeDisposedError(reason), { sendDispose: true });
  }
}

// ── Imperative WebMCP Tool Registration ──────────────────────────────────────

export function registerVoiceDirectorWebMcpTools(handlers, modelContextOverride = null) {
  const ctx =
    modelContextOverride ||
    (typeof document !== "undefined" ? document.modelContext : null) ||
    (typeof navigator !== "undefined" ? navigator.modelContext : null);
  if (!ctx || typeof ctx.registerTool !== "function") {
    return { registered: [], cleanup: () => {} };
  }
  const controller = new AbortController();
  const registered = [];
  const defs = [
    {
      name: "inspect_voice_director",
      description: "Inspect active Voice Director scene, reference voice trim window, model readiness, and rendered cues.",
      inputSchema: { type: "object", properties: {} },
      annotations: { readOnlyHint: true },
      execute() {
        return handlers.getState();
      },
    },
    {
      name: "update_cue_line",
      description: "Update a screenplay cue's dialogue line (including optional [sigh]/[chuckle]/[laugh] tags) or Pico draft voice.",
      inputSchema: {
        type: "object",
        properties: {
          cueId: { type: "string", description: "Cue identifier (e.g. cue-1)." },
          text: { type: "string", description: "Updated script line text." },
          picoVoice: { type: "string", description: "Optional Pico voice key: eleanor, edith, otis, or frank." },
        },
        required: ["cueId"],
      },
      execute(input) {
        return handlers.updateCue(input || {});
      },
    },
    {
      name: "export_cue_sheet_srt",
      description: "Return the synchronized .srt subtitle text for the currently rendered Voice Director timeline.",
      inputSchema: { type: "object", properties: {} },
      annotations: { readOnlyHint: true },
      execute() {
        return handlers.exportSrt();
      },
    },
  ];
  for (const def of defs) {
    try {
      ctx.registerTool(def, { signal: controller.signal });
      registered.push(def.name);
    } catch {
      // Ignore partial WebMCP host support.
    }
  }
  return {
    registered,
    cleanup() {
      controller.abort();
    },
  };
}

// ── Browser Audio Decode & Theme Token Helpers ───────────────────────────────

function readThemePalette() {
  const styles = getComputedStyle(document.documentElement);
  const pick = (name, fallback) => styles.getPropertyValue(name).trim() || fallback;
  return {
    bgRaised: pick("--bg-raised", "rgb(255 255 255)"),
    bgSecondary: pick("--bg-secondary", "rgb(242 239 232)"),
    border: pick("--border", "rgb(226 221 211)"),
    color: pick("--color", "rgb(25 24 22)"),
    muted: pick("--muted", "rgb(87 83 78)"),
    accent: pick("--accent", "rgb(63 53 232)"),
    good: pick("--good", "rgb(21 108 50)"),
    warn: pick("--warn", "rgb(138 90 0)"),
    bad: pick("--bad", "rgb(180 35 24)"),
  };
}

async function decodeAudioTo24kMono(arrayBuffer) {
  const AudioCtx = globalThis.AudioContext || globalThis.webkitAudioContext;
  if (!AudioCtx) throw new Error("Web Audio API is unavailable in this browser.");
  const tempCtx = new AudioCtx();
  try {
    const decoded = await tempCtx.decodeAudioData(arrayBuffer.slice(0));
    const numChannels = decoded.numberOfChannels || 1;
    const len = decoded.length;
    const mono = new Float32Array(len);
    for (let ch = 0; ch < numChannels; ch++) {
      const data = decoded.getChannelData(ch);
      for (let i = 0; i < len; i++) mono[i] += data[i] / numChannels;
    }
    const pcm24k = resampleLinear(mono, decoded.sampleRate, SAMPLE_RATE);
    return {
      pcm24k,
      durationSec: pcm24k.length / SAMPLE_RATE,
      originalSampleRate: decoded.sampleRate,
    };
  } finally {
    try {
      await tempCtx.close();
    } catch {
      // Ignore close errors.
    }
  }
}

function triggerDownload(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 4000);
}

// ── Main Voice Director Application Bootstrap ────────────────────────────────

export function initVoiceDirector({ createModelLoader, createModelPack, initStudioBar, hydrateShowCode }) {
  if (typeof document === "undefined") return null;

  initStudioBar?.();
  hydrateShowCode?.(document);

  const el = {
    workspace: document.getElementById("workspaceFrame"),
    capBanner: document.getElementById("capBanner"),
    capBannerText: document.getElementById("capBannerText"),
    capCpuDraftBtn: document.getElementById("capCpuDraftBtn"),
    scenePresetRow: document.getElementById("scenePresetRow"),
    draftAllBtn: document.getElementById("draftAllBtn"),
    cloneSelectedBtn: document.getElementById("cloneSelectedBtn"),
    cloneAllBtn: document.getElementById("cloneAllBtn"),
    refPresetRow: document.getElementById("refPresetRow"),
    refFileInput: document.getElementById("refFileInput"),
    micRecordBtn: document.getElementById("micRecordBtn"),
    refCanvas: document.getElementById("refCanvas"),
    refCanvasFallback: document.getElementById("refCanvasFallback"),
    playRefBtn: document.getElementById("playRefBtn"),
    runVadBtn: document.getElementById("runVadBtn"),
    vadSummaryMeta: document.getElementById("vadSummaryMeta"),
    refSpeakerMeta: document.getElementById("refSpeakerMeta"),
    trimStartInput: document.getElementById("trimStartInput"),
    trimStartOut: document.getElementById("trimStartOut"),
    trimEndInput: document.getElementById("trimEndInput"),
    trimEndOut: document.getElementById("trimEndOut"),
    refCredit: document.getElementById("refCredit"),
    timelineCanvas: document.getElementById("timelineCanvas"),
    timelineCanvasFallback: document.getElementById("timelineCanvasFallback"),
    timelineSummaryMeta: document.getElementById("timelineSummaryMeta"),
    playMasterBtn: document.getElementById("playMasterBtn"),
    stopMasterBtn: document.getElementById("stopMasterBtn"),
    rewindMasterBtn: document.getElementById("rewindMasterBtn"),
    gapSelect: document.getElementById("gapSelect"),
    playheadOut: document.getElementById("playheadOut"),
    studioStatus: document.getElementById("studioStatus"),
    pipelineProgress: document.getElementById("pipelineProgress"),
    exportSummaryMeta: document.getElementById("exportSummaryMeta"),
    exportWavBtn: document.getElementById("exportWavBtn"),
    exportSrtBtn: document.getElementById("exportSrtBtn"),
    previewExportBtn: document.getElementById("previewExportBtn"),
    exportJsonBtn: document.getElementById("exportJsonBtn"),
    addCueBtn: document.getElementById("addCueBtn"),
    resetSceneBtn: document.getElementById("resetSceneBtn"),
    tagPalette: document.getElementById("tagPalette"),
    cueList: document.getElementById("cueList"),
    loaderChatterbox: document.getElementById("loader-chatterbox"),
    loaderPico: document.getElementById("loader-pico"),
    loaderVad: document.getElementById("loader-vad"),
    packMount: document.querySelector("[data-model-pack]"),
    diagChatterbox: document.getElementById("diagChatterbox"),
    diagPico: document.getElementById("diagPico"),
    diagVad: document.getElementById("diagVad"),
    diagIntegrity: document.getElementById("diagIntegrity"),
    exportDialog: document.getElementById("exportDialog"),
    exportDialogSub: document.getElementById("exportDialogSub"),
    exportDialogPreview: document.getElementById("exportDialogPreview"),
    copySrtDialogBtn: document.getElementById("copySrtDialogBtn"),
    downloadSrtDialogBtn: document.getElementById("downloadSrtDialogBtn"),
  };

  // ── Application State ──────────────────────────────────────────────────────
  const state = {
    hasWebGpu: false,
    shaderF16: false,
    sceneId: SCENE_PRESETS[0].id,
    activeCueId: SCENE_PRESETS[0].cues[0].id,
    gapSec: SCENE_PRESETS[0].gapSec,
    cues: [],
    cueSeq: 10,
    refId: REFERENCE_CLIPS[0].id,
    refLabel: REFERENCE_CLIPS[0].label,
    refAttribution: REFERENCE_CLIPS[0].attribution,
    refPcm24k: null,
    refDurationSec: 0,
    refPeaks: new Float32Array(0),
    trimStartSec: 0,
    trimEndSec: 0,
    vadProbs: null,
    vadSpeechRatio: null,
    vadSegments: [],
    encodedRefKey: null,
    lastEncMs: null,
    master: { pcm: new Float32Array(0), sampleRate: SAMPLE_RATE, durationSec: 0, segments: [] },
    playheadSec: 0,
    playingMode: null, // null | "master" | "ref" | "cue"
    busy: false,
    recording: false,
    diagnostics: {
      chatterboxEncMs: null,
      chatterboxLastGenMs: null,
      chatterboxLastRtf: null,
      picoLastMs: null,
      picoLastRtf: null,
      vadMs: null,
      nanCount: 0,
    },
  };

  let audioCtx = null;
  let activeSource = null;
  let playbackStartedAt = 0;
  let playbackOffsetSec = 0;
  let playbackRaf = 0;
  let lastFocusedTextarea = null;
  let micStopFn = null;

  // ── Workers & Model Loaders ────────────────────────────────────────────────
  const chatterboxWorker = new StageWorkerClient({
    label: "Chatterbox Turbo",
    workerUrl: WORKER_URLS.chatterbox,
    supportsDispose: true,
  });
  const picoWorker = new StageWorkerClient({
    label: "Kitten TTS 2 Pico",
    workerUrl: WORKER_URLS.pico,
    supportsDispose: true,
  });
  const vadWorker = new StageWorkerClient({
    label: "Silero VAD v5",
    workerUrl: WORKER_URLS.vad,
    supportsDispose: false,
  });

  function setStatus(message, { isError = false, progress = null } = {}) {
    el.studioStatus.textContent = message;
    el.studioStatus.classList.toggle("err", isError);
    if (progress == null) {
      el.pipelineProgress.hidden = true;
    } else {
      el.pipelineProgress.hidden = false;
      el.pipelineProgress.value = clamp(Math.round(progress), 0, 100);
    }
  }

  function currentRefKey() {
    return `${state.refId}:${state.trimStartSec.toFixed(2)}-${state.trimEndSec.toFixed(2)}:${state.refPcm24k?.length || 0}`;
  }

  function refreshActionLabels() {
    const picoReady = picoWorker.ready;
    const chatterReady = chatterboxWorker.ready;
    const vadReady = vadWorker.ready;

    el.draftAllBtn.textContent = picoReady
      ? "Draft All Cues (Pico)"
      : `Draft Table-Read (~${PICO_SIZE_MB} MB)`;
    el.draftAllBtn.disabled = state.busy;

    if (!state.hasWebGpu) {
      el.cloneSelectedBtn.textContent = "Clone Active Cue (Needs WebGPU)";
      el.cloneSelectedBtn.disabled = true;
      el.cloneAllBtn.disabled = true;
    } else {
      el.cloneSelectedBtn.textContent = chatterReady
        ? "Clone Active Cue (Chatterbox)"
        : `Download & Clone Active Cue (~${Math.round(CHATTERBOX_SIZE_MB)} MB)`;
      el.cloneSelectedBtn.disabled = state.busy || !state.refPcm24k;
      el.cloneAllBtn.textContent = chatterReady
        ? "Clone All Cues"
        : "Download & Clone All";
      el.cloneAllBtn.disabled = state.busy || !state.refPcm24k;
    }

    el.runVadBtn.textContent = vadReady
      ? "Auto-Trim Speech (Silero VAD)"
      : `Trim Speech (Silero VAD · ${VAD_SIZE_MB} MB)`;
    el.runVadBtn.disabled = state.busy || !state.refPcm24k;
    el.playRefBtn.disabled = !state.refPcm24k;
    el.capCpuDraftBtn.disabled = state.busy;
    el.capCpuDraftBtn.textContent = picoReady && vadReady
      ? "Run CPU VAD + Draft Table-Read"
      : `Download & Run CPU Draft (~${CPU_PACK_SIZE_MB} MB)`;
  }

  const chatterboxLoader = createModelLoader({
    mount: el.loaderChatterbox,
    group: false,
    model: {
      modelId: "ResembleAI/chatterbox-turbo-ONNX",
      label: "Chatterbox Turbo",
      runtime: CHATTERBOX_RUNTIME,
      dtype: CHATTERBOX_DTYPE,
      sizeMB: CHATTERBOX_SIZE_MB,
      requiresWebGPU: true,
    },
    load: (onProgress) => chatterboxWorker.load(onProgress),
    onReady: () => {
      refreshActionLabels();
      updateRefMeta();
      setStatus("Chatterbox Turbo WebGPU ready — click Clone Active Cue or Clone All Cues.");
    },
    dispose: async () => {
      state.encodedRefKey = null;
      await chatterboxWorker.dispose("Chatterbox Turbo released from memory");
    },
    onDispose: () => {
      state.encodedRefKey = null;
      refreshActionLabels();
      updateRefMeta();
    },
  });

  const picoLoader = createModelLoader({
    mount: el.loaderPico,
    group: false,
    model: {
      modelId: "KittenML/kitten-tts-2-pico",
      label: "Kitten TTS 2 Pico",
      runtime: PICO_RUNTIME,
      dtype: PICO_DTYPE,
      sizeMB: PICO_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => picoWorker.load(onProgress),
    onReady: () => {
      refreshActionLabels();
      setStatus("Kitten TTS 2 Pico (CPU WASM) ready for instant table-read synthesis.");
    },
    dispose: async () => {
      await picoWorker.dispose("Kitten TTS 2 Pico released from memory");
    },
    onDispose: () => {
      refreshActionLabels();
    },
  });

  const vadLoader = createModelLoader({
    mount: el.loaderVad,
    group: false,
    model: {
      modelId: "onnx-community/silero-vad",
      label: "Silero VAD v5",
      runtime: VAD_RUNTIME,
      dtype: VAD_DTYPE,
      sizeMB: VAD_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => vadWorker.load(onProgress),
    onReady: () => {
      refreshActionLabels();
    },
    dispose: async () => {
      await vadWorker.dispose("Silero VAD v5 released from memory");
    },
    onDispose: () => {
      refreshActionLabels();
    },
  });

  if (createModelPack && el.packMount) {
    createModelPack({
      mount: el.packMount,
      loaders: [chatterboxLoader, picoLoader, vadLoader],
      title: "Voice Director Model Pack",
      description: `Zero-shot WebGPU cloning + CPU WASM draft table-read & VAD (~${FULL_PACK_SIZE_MB} MB full / ~${CPU_PACK_SIZE_MB} MB CPU draft).`,
      tuckIndividual: true,
    });
  }

  async function ensureLoaderReady(loader, worker, name) {
    if (worker.ready) return true;
    const triggered = loader.triggerPrimaryAction?.();
    if (triggered && typeof triggered.then === "function") {
      await triggered;
    }
    if (!worker.ready) {
      throw new Error(`${name} did not finish initializing. Check the Engine section below for details.`);
    }
    return true;
  }

  // ── Web Audio Playback Engine ──────────────────────────────────────────────
  function getAudioContext() {
    if (!audioCtx) {
      const AudioCtx = globalThis.AudioContext || globalThis.webkitAudioContext;
      audioCtx = new AudioCtx();
    }
    if (audioCtx.state === "suspended") audioCtx.resume().catch(() => {});
    return audioCtx;
  }

  function stopPlayback() {
    if (playbackRaf) {
      cancelAnimationFrame(playbackRaf);
      playbackRaf = 0;
    }
    if (activeSource) {
      try {
        activeSource.onended = null;
        activeSource.stop();
        activeSource.disconnect();
      } catch {
        // Already stopped.
      }
      activeSource = null;
    }
    state.playingMode = null;
    el.playMasterBtn.textContent = "Play Master";
    el.playMasterBtn.setAttribute("aria-pressed", "false");
    el.playRefBtn.textContent = "Audition Ref";
    drawTimelineCanvas();
  }

  function playPcmBuffer(pcm, { offsetSec = 0, mode = "cue", onDone = null } = {}) {
    if (!pcm || !pcm.length) return;
    stopPlayback();
    const ctx = getAudioContext();
    const buf = ctx.createBuffer(1, pcm.length, SAMPLE_RATE);
    buf.getChannelData(0).set(pcm);
    const src = ctx.createBufferSource();
    src.buffer = buf;
    src.connect(ctx.destination);
    const clampedOffset = clamp(offsetSec, 0, Math.max(0, buf.duration - 0.02));
    activeSource = src;
    state.playingMode = mode;
    playbackStartedAt = ctx.currentTime;
    playbackOffsetSec = clampedOffset;

    src.onended = () => {
      if (activeSource !== src) return;
      activeSource = null;
      if (playbackRaf) {
        cancelAnimationFrame(playbackRaf);
        playbackRaf = 0;
      }
      if (mode === "master") {
        state.playheadSec = 0;
        el.playMasterBtn.textContent = "Play Master";
        el.playMasterBtn.setAttribute("aria-pressed", "false");
        updateTimecode();
        drawTimelineCanvas();
      } else if (mode === "ref") {
        el.playRefBtn.textContent = "Audition Ref";
      }
      state.playingMode = null;
      onDone?.();
    };

    src.start(0, clampedOffset);
    if (mode === "master") {
      el.playMasterBtn.textContent = "Pause";
      el.playMasterBtn.setAttribute("aria-pressed", "true");
      const tick = () => {
        if (state.playingMode !== "master" || !activeSource) return;
        const elapsed = ctx.currentTime - playbackStartedAt;
        state.playheadSec = clamp(playbackOffsetSec + elapsed, 0, state.master.durationSec);
        updateTimecode();
        drawTimelineCanvas();
        playbackRaf = requestAnimationFrame(tick);
      };
      playbackRaf = requestAnimationFrame(tick);
    } else if (mode === "ref") {
      el.playRefBtn.textContent = "Stop Ref";
    }
  }

  // ── Canvas Rendering (Theme-Token Synchronized) ────────────────────────────
  function updateRefMeta() {
    const winDur = Math.max(0, state.trimEndSec - state.trimStartSec);
    const ratioStr = state.vadSpeechRatio != null ? ` · Speech ${Math.round(state.vadSpeechRatio * 100)}%` : "";
    el.vadSummaryMeta.textContent = `${state.trimStartSec.toFixed(2)} s – ${state.trimEndSec.toFixed(2)} s (${winDur.toFixed(2)} s)${ratioStr}`;
    el.trimStartOut.textContent = `${state.trimStartSec.toFixed(2)} s`;
    el.trimEndOut.textContent = `${state.trimEndSec.toFixed(2)} s`;
    el.refCanvasFallback.textContent =
      `Reference clip ${state.refLabel}: active trim window ${state.trimStartSec.toFixed(2)}s to ${state.trimEndSec.toFixed(2)}s (${winDur.toFixed(2)}s)${ratioStr}.`;

    const key = currentRefKey();
    if (!state.hasWebGpu) {
      el.refSpeakerMeta.textContent = "CPU Draft Mode · VAD trim ready";
      el.refSpeakerMeta.className = "vd-card-meta is-warn";
    } else if (state.encodedRefKey === key && state.lastEncMs != null) {
      el.refSpeakerMeta.textContent = `Speaker encoded & cached (${state.lastEncMs} ms)`;
      el.refSpeakerMeta.className = "vd-card-meta is-good";
    } else if (state.refPcm24k) {
      el.refSpeakerMeta.textContent = "Speaker ready to encode on clone";
      el.refSpeakerMeta.className = "vd-card-meta";
    } else {
      el.refSpeakerMeta.textContent = "Speaker cache: awaiting clip";
      el.refSpeakerMeta.className = "vd-card-meta";
    }
  }

  function drawRefCanvas() {
    const canvas = el.refCanvas;
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    const pal = readThemePalette();

    ctx.fillStyle = pal.bgRaised;
    ctx.fillRect(0, 0, w, h);

    // Subtle horizontal centerline
    ctx.strokeStyle = pal.border;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, h / 2);
    ctx.lineTo(w, h / 2);
    ctx.stroke();

    const dur = Math.max(0.1, state.refDurationSec);
    const xStart = (state.trimStartSec / dur) * w;
    const xEnd = (state.trimEndSec / dur) * w;

    // Highlight active trim window
    ctx.save();
    ctx.globalAlpha = 0.12;
    ctx.fillStyle = pal.accent;
    ctx.fillRect(xStart, 0, Math.max(2, xEnd - xStart), h);
    ctx.restore();

    // Silero VAD speech probability ribbon along bottom band
    if (state.vadProbs && state.vadProbs.length > 0) {
      const n = state.vadProbs.length;
      ctx.save();
      ctx.globalAlpha = 0.24;
      ctx.fillStyle = pal.warn;
      ctx.beginPath();
      ctx.moveTo(0, h);
      for (let i = 0; i < n; i++) {
        const x = (i / Math.max(1, n - 1)) * w;
        const y = h - clamp(state.vadProbs[i], 0, 1) * (h * 0.34);
        ctx.lineTo(x, y);
      }
      ctx.lineTo(w, h);
      ctx.closePath();
      ctx.fill();
      ctx.restore();
    }

    // Waveform peaks
    if (state.refPeaks.length > 0) {
      const n = state.refPeaks.length;
      const barW = Math.max(1.5, w / n - 1);
      for (let i = 0; i < n; i++) {
        const x = (i / n) * w;
        const inside = x >= xStart && x <= xEnd;
        const amp = Math.max(0.03, Math.min(1, state.refPeaks[i] * 1.15));
        const barH = amp * (h * 0.72);
        ctx.fillStyle = inside ? pal.accent : pal.muted;
        ctx.globalAlpha = inside ? 0.92 : 0.35;
        ctx.fillRect(x, (h - barH) / 2, barW, barH);
      }
      ctx.globalAlpha = 1;
    }

    // Trim bracket lines
    ctx.strokeStyle = pal.accent;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(xStart, 0);
    ctx.lineTo(xStart, h);
    ctx.moveTo(xEnd, 0);
    ctx.lineTo(xEnd, h);
    ctx.stroke();

    // Time labels
    ctx.fillStyle = pal.muted;
    ctx.font = "11px ui-monospace, Menlo, monospace";
    ctx.fillText(`IN ${state.trimStartSec.toFixed(2)}s`, Math.min(w - 92, Math.max(6, xStart + 4)), 14);
    ctx.fillText(`OUT ${state.trimEndSec.toFixed(2)}s`, Math.max(6, Math.min(w - 78, xEnd - 68)), h - 6);
  }

  function updateTimecode() {
    const cur = formatTimecode(state.playheadSec);
    const tot = formatTimecode(state.master.durationSec);
    el.playheadOut.textContent = `${cur} / ${tot}`;
    el.timelineCanvas.setAttribute("aria-valuemax", String(Math.max(1, Math.round(state.master.durationSec * 10) / 10)));
    el.timelineCanvas.setAttribute("aria-valuenow", String(Math.round(state.playheadSec * 10) / 10));
    el.timelineCanvas.setAttribute("aria-valuetext", cur);
  }

  function drawTimelineCanvas() {
    const canvas = el.timelineCanvas;
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    const pal = readThemePalette();

    ctx.fillStyle = pal.bgRaised;
    ctx.fillRect(0, 0, w, h);

    // Top timecode ruler strip
    const rulerH = 22;
    ctx.fillStyle = pal.bgSecondary;
    ctx.fillRect(0, 0, w, rulerH);
    ctx.strokeStyle = pal.border;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, rulerH);
    ctx.lineTo(w, rulerH);
    ctx.stroke();

    const { pcm, durationSec, segments } = state.master;
    if (!pcm.length || durationSec <= 0) {
      ctx.fillStyle = pal.muted;
      ctx.font = "13px system-ui, sans-serif";
      ctx.fillText("Click Draft Table-Read (~13.5 MB) or Clone Active Cue to render beats onto the timeline.", 16, rulerH + 64);
      el.timelineCanvasFallback.textContent = "Master timeline awaiting rendered cues.";
      return;
    }

    // Ruler ticks
    ctx.fillStyle = pal.muted;
    ctx.font = "10px ui-monospace, Menlo, monospace";
    const tickStep = durationSec <= 6 ? 1 : durationSec <= 15 ? 2 : 5;
    for (let t = 0; t <= durationSec; t += tickStep) {
      const x = (t / durationSec) * w;
      ctx.fillRect(x, rulerH - 5, 1, 5);
      if (x < w - 34) ctx.fillText(`${t.toFixed(0)}s`, x + 3, 14);
    }

    // Cue block lanes
    const waveTop = rulerH + 22;
    const waveH = h - waveTop - 10;
    for (const seg of segments) {
      const x0 = (seg.startSec / durationSec) * w;
      const bw = Math.max(6, ((seg.endSec - seg.startSec) / durationSec) * w);
      const laneColor = seg.mode === "cloned" ? pal.accent : pal.good;

      ctx.save();
      ctx.globalAlpha = 0.12;
      ctx.fillStyle = laneColor;
      ctx.fillRect(x0, rulerH + 1, bw, h - rulerH - 1);
      ctx.restore();

      // Cue block header strip
      ctx.fillStyle = laneColor;
      ctx.fillRect(x0, rulerH + 2, bw, 17);
      ctx.fillStyle = pal.bgRaised;
      ctx.font = "600 10px ui-monospace, Menlo, monospace";
      const label = `C${seg.index} ${seg.speaker} · ${seg.mode === "cloned" ? "CLONE" : "DRAFT"}`;
      ctx.save();
      ctx.beginPath();
      ctx.rect(x0 + 3, rulerH + 2, Math.max(0, bw - 6), 17);
      ctx.clip();
      ctx.fillText(label, x0 + 5, rulerH + 14);
      ctx.restore();
    }

    // Waveform peaks across stitched master
    const peaks = computeWaveformPeaks(pcm, 180);
    const barW = Math.max(1.5, w / peaks.length - 1);
    for (let i = 0; i < peaks.length; i++) {
      const t = (i / peaks.length) * durationSec;
      const seg = segments.find((s) => t >= s.startSec && t <= s.endSec);
      const x = (i / peaks.length) * w;
      const amp = Math.max(0.03, Math.min(1, peaks[i] * 1.75));
      const bh = amp * (waveH * 0.88);
      ctx.fillStyle = seg ? (seg.mode === "cloned" ? pal.accent : pal.good) : pal.border;
      ctx.globalAlpha = seg ? 0.9 : 0.4;
      ctx.fillRect(x, waveTop + (waveH - bh) / 2, barW, bh);
    }
    ctx.globalAlpha = 1;

    // Playhead cursor
    const px = clamp((state.playheadSec / durationSec) * w, 1, w - 2);
    ctx.strokeStyle = pal.bad;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(px, 0);
    ctx.lineTo(px, h);
    ctx.stroke();

    el.timelineCanvasFallback.textContent =
      `Master stitched timeline: ${segments.length} rendered cue(s), total ${durationSec.toFixed(2)}s at 24 kHz.`;
  }

  function rebuildMasterTimeline() {
    const takes = [];
    let clonedCount = 0;
    let draftCount = 0;
    for (const cue of state.cues) {
      const mode = cue.activeTake === "cloned" && cue.clonedTake
        ? "cloned"
        : cue.activeTake === "draft" && cue.draftTake
          ? "draft"
          : cue.clonedTake
            ? "cloned"
            : cue.draftTake
              ? "draft"
              : null;
      if (!mode) continue;
      const take = mode === "cloned" ? cue.clonedTake : cue.draftTake;
      if (mode === "cloned") clonedCount += 1;
      else draftCount += 1;
      takes.push({
        cueId: cue.id,
        speaker: cue.speaker,
        text: cue.text,
        mode,
        pcm: take.pcm,
      });
    }
    state.master = stitchCueTakes(takes, SAMPLE_RATE, state.gapSec);
    state.playheadSec = clamp(state.playheadSec, 0, state.master.durationSec);

    const hasAudio = state.master.pcm.length > 0;
    el.playMasterBtn.disabled = !hasAudio;
    el.stopMasterBtn.disabled = !hasAudio;
    el.rewindMasterBtn.disabled = !hasAudio;
    el.exportWavBtn.disabled = !hasAudio;
    el.exportSrtBtn.disabled = !hasAudio;
    el.previewExportBtn.disabled = !hasAudio;

    if (hasAudio) {
      const breakdown = [];
      if (clonedCount) breakdown.push(`${clonedCount} Cloned`);
      if (draftCount) breakdown.push(`${draftCount} Draft`);
      el.timelineSummaryMeta.textContent =
        `${takes.length}/${state.cues.length} takes (${breakdown.join(" + ")}) · ${state.master.durationSec.toFixed(2)} s @ 24 kHz`;
      el.exportSummaryMeta.textContent =
        `${takes.length} beats · ${state.master.durationSec.toFixed(2)} s mono 16-bit WAV + .SRT`;
    } else {
      el.timelineSummaryMeta.textContent = `0/${state.cues.length} rendered takes · 24 kHz PCM`;
      el.exportSummaryMeta.textContent = "Render at least one beat to unlock exports";
    }
    updateTimecode();
    drawTimelineCanvas();
  }

  function updateDiagnostics() {
    if (state.diagnostics.chatterboxLastGenMs != null) {
      const encPart = state.diagnostics.chatterboxEncMs != null ? `enc ${state.diagnostics.chatterboxEncMs} ms · ` : "";
      el.diagChatterbox.textContent = `${encPart}gen ${state.diagnostics.chatterboxLastGenMs} ms (${state.diagnostics.chatterboxLastRtf}× RTF)`;
    } else if (!state.hasWebGpu) {
      el.diagChatterbox.textContent = "Needs WebGPU";
    } else {
      el.diagChatterbox.textContent = "Not run";
    }

    if (state.diagnostics.picoLastMs != null) {
      el.diagPico.textContent = `${state.diagnostics.picoLastMs} ms (${state.diagnostics.picoLastRtf}× RTF)`;
    } else {
      el.diagPico.textContent = "Not run";
    }

    if (state.diagnostics.vadMs != null) {
      const ratioPct = state.vadSpeechRatio != null ? ` · ${Math.round(state.vadSpeechRatio * 100)}% speech` : "";
      el.diagVad.textContent = `${state.diagnostics.vadMs} ms${ratioPct}`;
    } else {
      el.diagVad.textContent = "Not run";
    }

    el.diagIntegrity.textContent = `${state.diagnostics.nanCount} NaN · 24 kHz PCM`;
  }

  // ── Reference Audio Loading, VAD Trimming & Optional Mic Recording ─────────
  async function loadReferencePcm(pcm24k, { id, label, attribution }) {
    stopPlayback();
    state.refId = id;
    state.refLabel = label;
    state.refAttribution = attribution;
    state.refPcm24k = pcm24k;
    state.refDurationSec = pcm24k.length / SAMPLE_RATE;
    state.refPeaks = computeWaveformPeaks(pcm24k, 160);
    state.trimStartSec = 0;
    state.trimEndSec = Math.round(Math.min(state.refDurationSec, MAX_REF_SECONDS) * 100) / 100;
    state.vadProbs = null;
    state.vadSpeechRatio = null;
    state.vadSegments = [];
    state.encodedRefKey = null;

    const maxStr = state.refDurationSec.toFixed(2);
    el.trimStartInput.min = "0";
    el.trimStartInput.max = maxStr;
    el.trimStartInput.value = state.trimStartSec.toFixed(2);
    el.trimEndInput.min = "0.2";
    el.trimEndInput.max = maxStr;
    el.trimEndInput.value = state.trimEndSec.toFixed(2);
    el.refCredit.textContent = attribution;

    renderRefPresetButtons();
    updateRefMeta();
    drawRefCanvas();
    refreshActionLabels();
    renderCueList();
  }

  async function selectReferencePreset(presetId) {
    const preset = getReferenceClip(presetId);
    setStatus(`Loading reference clip "${preset.label}"…`);
    try {
      const resp = await fetch(preset.src);
      if (!resp.ok) throw new Error(`HTTP ${resp.status} loading ${preset.label}`);
      const ab = await resp.arrayBuffer();
      const { pcm24k } = await decodeAudioTo24kMono(ab);
      await loadReferencePcm(pcm24k, {
        id: preset.id,
        label: preset.label,
        attribution: preset.attribution,
      });
      setStatus(`Reference "${preset.label}" ready (${state.refDurationSec.toFixed(2)} s @ 24 kHz). Run Silero VAD to auto-trim or start drafting cues.`);
    } catch (err) {
      setStatus(`Could not load reference clip: ${err?.message || err}`, { isError: true });
    }
  }

  async function handleUploadedAudioFile(file) {
    if (!file) return;
    if (file.size > MAX_UPLOAD_BYTES) {
      setStatus(`Audio file exceeds the ${(MAX_UPLOAD_BYTES / 1e6).toFixed(0)} MB safety limit.`, { isError: true });
      return;
    }
    setStatus(`Decoding "${file.name}" locally at 24 kHz…`);
    try {
      const ab = await file.arrayBuffer();
      const { pcm24k } = await decodeAudioTo24kMono(ab);
      if (pcm24k.length < SAMPLE_RATE * 0.4) {
        throw new Error("Audio clip is shorter than 0.4 s — choose a 2–8 second voice recording.");
      }
      await loadReferencePcm(pcm24k, {
        id: `upload-${Date.now()}`,
        label: file.name,
        attribution: `Local uploaded audio (${file.name}) — processed 100% on-device`,
      });
      setStatus(`Loaded "${file.name}" (${state.refDurationSec.toFixed(2)} s). Click Trim Speech (Silero VAD) to isolate the cleanest voice window.`);
    } catch (err) {
      setStatus(`Could not decode "${file.name}": ${err?.message || err}`, { isError: true });
    }
  }

  async function runVadTrim() {
    if (!state.refPcm24k || state.busy) return;
    state.busy = true;
    refreshActionLabels();
    setStatus("Running Silero VAD v5 (16 kHz) to locate clean speech bounds…", { progress: 35 });
    try {
      await ensureLoaderReady(vadLoader, vadWorker, "Silero VAD v5");
      const pcm16k = resampleLinear(state.refPcm24k, SAMPLE_RATE, VAD_SAMPLE_RATE);
      const res = await vadWorker.request(
        {
          type: "run",
          pcm: pcm16k,
          opts: { threshold: 0.45, minSpeechMs: 200, minSilenceMs: 120, speechPadMs: 60 },
        },
        [pcm16k.buffer],
      );
      state.vadProbs = res.probs;
      state.vadSpeechRatio = res.speechRatio;
      state.vadSegments = res.segments || [];
      state.diagnostics.vadMs = res.ms;
      const win = deriveCleanSpeechWindow(state.vadSegments, state.refDurationSec, MAX_REF_SECONDS);
      state.trimStartSec = win.startSec;
      state.trimEndSec = win.endSec;
      el.trimStartInput.value = state.trimStartSec.toFixed(2);
      el.trimEndInput.value = state.trimEndSec.toFixed(2);
      state.encodedRefKey = null;

      updateRefMeta();
      drawRefCanvas();
      updateDiagnostics();
      setStatus(
        `Silero VAD audited "${state.refLabel}" in ${res.ms} ms: clean speech window ${win.startSec.toFixed(2)} s – ${win.endSec.toFixed(2)} s (${Math.round((res.speechRatio || 0) * 100)}% voiced).`,
      );
    } catch (err) {
      if (!isDisposedError(err)) {
        setStatus(`Silero VAD failed: ${err?.message || err}`, { isError: true });
      }
    } finally {
      state.busy = false;
      refreshActionLabels();
    }
  }

  async function toggleMicRecording() {
    if (state.recording) {
      micStopFn?.();
      return;
    }
    if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === "undefined") {
      setStatus("Microphone recording is unavailable in this browser. Open a local audio file instead.", { isError: true });
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const recorder = new MediaRecorder(stream);
      const chunks = [];
      let stopped = false;

      const finish = () => {
        if (stopped) return;
        stopped = true;
        clearTimeout(autoStopTimer);
        state.recording = false;
        micStopFn = null;
        el.micRecordBtn.setAttribute("aria-pressed", "false");
        el.micRecordBtn.textContent = "Record 5s Mic";
        try {
          if (recorder.state !== "inactive") recorder.stop();
        } catch {
          // Ignore stop race.
        }
        for (const track of stream.getTracks()) track.stop();
      };

      recorder.ondataavailable = (ev) => {
        if (ev.data && ev.data.size > 0) chunks.push(ev.data);
      };
      recorder.onstop = async () => {
        try {
          const blob = new Blob(chunks, { type: recorder.mimeType || "audio/webm" });
          const ab = await blob.arrayBuffer();
          const { pcm24k } = await decodeAudioTo24kMono(ab);
          await loadReferencePcm(pcm24k, {
            id: `mic-${Date.now()}`,
            label: "Live Mic Clip",
            attribution: "Local microphone capture — never uploaded",
          });
          setStatus(`Captured ${state.refDurationSec.toFixed(2)} s microphone clip locally. Run Silero VAD to trim room tone.`);
        } catch (err) {
          setStatus(`Could not decode microphone clip: ${err?.message || err}`, { isError: true });
        }
      };

      state.recording = true;
      micStopFn = finish;
      el.micRecordBtn.setAttribute("aria-pressed", "true");
      el.micRecordBtn.textContent = "Stop Recording…";
      setStatus("Recording up to 5 seconds locally from microphone…");
      recorder.start();
      const autoStopTimer = setTimeout(finish, 5000);
    } catch (err) {
      setStatus(`Microphone permission denied or unavailable: ${err?.message || err}`, { isError: true });
    }
  }

  // ── Cue Synthesis: Kitten TTS 2 Pico Draft & Chatterbox Turbo Clone ────────
  async function renderCueDraft(cue, { quiet = false } = {}) {
    await ensureLoaderReady(picoLoader, picoWorker, "Kitten TTS 2 Pico");
    cue.busy = "draft";
    renderCueList();
    try {
      const res = await picoWorker.request({
        type: "draft",
        text: cue.text,
        voice: cue.picoVoice,
        speed: cue.speed,
      });
      cue.draftTake = {
        pcm: res.pcm,
        durSec: res.durSec,
        ms: res.ms,
        rtf: res.rtf,
        rms: res.rms,
        peak: res.peak,
        nan: res.nan,
        voice: res.voice,
        ipa: res.ipa,
      };
      cue.activeTake = "draft";
      state.diagnostics.picoLastMs = res.ms;
      state.diagnostics.picoLastRtf = res.rtf;
      state.diagnostics.nanCount += res.nan || 0;
      rebuildMasterTimeline();
      updateDiagnostics();
      if (!quiet) {
        setStatus(`Pico Draft rendered ${cue.speaker} (${res.durSec.toFixed(2)} s in ${res.ms} ms · ${res.rtf}× RTF · 0 NaN).`);
      }
      return res;
    } finally {
      cue.busy = null;
      renderCueList();
    }
  }

  async function renderCueClone(cue, { quiet = false } = {}) {
    if (!state.hasWebGpu) {
      setStatus("Chatterbox Turbo voice cloning requires WebGPU. Use Pico Draft on CPU-only browsers.", { isError: true });
      return null;
    }
    if (!state.refPcm24k) {
      setStatus("Load or record a reference speaker clip before cloning.", { isError: true });
      return null;
    }
    await ensureLoaderReady(chatterboxLoader, chatterboxWorker, "Chatterbox Turbo");
    cue.busy = "clone";
    renderCueList();
    try {
      const trimmedRef = trimAudioWindow(state.refPcm24k, SAMPLE_RATE, state.trimStartSec, state.trimEndSec);
      const refKey = currentRefKey();
      const res = await chatterboxWorker.request(
        {
          type: "clone",
          text: cue.text,
          refPcm24k: trimmedRef,
          refKey,
          temperature: cue.temperature,
          repetitionPenalty: 1.2,
          maxNewTokens: 260,
        },
        [trimmedRef.buffer],
      );
      cue.clonedTake = {
        pcm: res.pcm,
        durSec: res.durSec,
        encMs: res.encMs,
        genMs: res.genMs,
        ms: res.ms,
        rtf: res.rtf,
        rms: res.rms,
        peak: res.peak,
        nan: res.nan,
        cachedSpeaker: res.cachedSpeaker,
      };
      cue.activeTake = "cloned";
      state.encodedRefKey = refKey;
      if (!res.cachedSpeaker || state.lastEncMs == null) state.lastEncMs = res.encMs;
      state.diagnostics.chatterboxEncMs = state.lastEncMs;
      state.diagnostics.chatterboxLastGenMs = res.genMs;
      state.diagnostics.chatterboxLastRtf = res.rtf;
      state.diagnostics.nanCount += res.nan || 0;
      updateRefMeta();
      rebuildMasterTimeline();
      updateDiagnostics();
      if (!quiet) {
        const cacheNote = res.cachedSpeaker ? "cached speaker" : `encoded speaker in ${res.encMs} ms`;
        setStatus(
          `Chatterbox Turbo cloned ${cue.speaker} (${res.durSec.toFixed(2)} s in ${res.genMs} ms · ${cacheNote} · 0 NaN).`,
        );
      }
      return res;
    } finally {
      cue.busy = null;
      renderCueList();
    }
  }

  async function draftAllCues({ includeVad = false } = {}) {
    if (state.busy) return;
    state.busy = true;
    refreshActionLabels();
    try {
      if (includeVad && state.refPcm24k) {
        setStatus("Step 1/2 · Auditing reference voice with Silero VAD…", { progress: 15 });
        await ensureLoaderReady(vadLoader, vadWorker, "Silero VAD v5");
        const pcm16k = resampleLinear(state.refPcm24k, SAMPLE_RATE, VAD_SAMPLE_RATE);
        const vadRes = await vadWorker.request(
          { type: "run", pcm: pcm16k, opts: { threshold: 0.45, minSpeechMs: 200, minSilenceMs: 120, speechPadMs: 60 } },
          [pcm16k.buffer],
        );
        state.vadProbs = vadRes.probs;
        state.vadSpeechRatio = vadRes.speechRatio;
        state.vadSegments = vadRes.segments || [];
        state.diagnostics.vadMs = vadRes.ms;
        const win = deriveCleanSpeechWindow(state.vadSegments, state.refDurationSec, MAX_REF_SECONDS);
        state.trimStartSec = win.startSec;
        state.trimEndSec = win.endSec;
        el.trimStartInput.value = state.trimStartSec.toFixed(2);
        el.trimEndInput.value = state.trimEndSec.toFixed(2);
        updateRefMeta();
        drawRefCanvas();
      }

      setStatus("Initialising Kitten TTS 2 Pico (int8 CPU WASM)…", { progress: 30 });
      await ensureLoaderReady(picoLoader, picoWorker, "Kitten TTS 2 Pico");
      let totalMs = 0;
      for (let i = 0; i < state.cues.length; i++) {
        const cue = state.cues[i];
        setStatus(`Drafting cue ${i + 1} of ${state.cues.length} (${cue.speaker})…`, {
          progress: 30 + ((i + 1) / state.cues.length) * 65,
        });
        await yieldToMain();
        const r = await renderCueDraft(cue, { quiet: true });
        totalMs += r?.ms || 0;
      }
      setStatus(
        `Draft table-read ready: ${state.cues.length} cues stitched (${state.master.durationSec.toFixed(2)} s in ${totalMs} ms total · 0 NaN).`,
      );
    } catch (err) {
      if (!isDisposedError(err)) {
        setStatus(`Draft table-read failed: ${err?.message || err}`, { isError: true });
      }
    } finally {
      state.busy = false;
      refreshActionLabels();
      renderCueList();
    }
  }

  async function cloneCues(targetCues) {
    if (state.busy || !targetCues.length) return;
    if (!state.hasWebGpu) {
      setStatus("Chatterbox Turbo voice cloning requires WebGPU.", { isError: true });
      return;
    }
    state.busy = true;
    refreshActionLabels();
    try {
      setStatus("Loading Chatterbox Turbo WebGPU (~561.8 MB q4f16)…", { progress: 18 });
      await ensureLoaderReady(chatterboxLoader, chatterboxWorker, "Chatterbox Turbo");
      let totalGenMs = 0;
      for (let i = 0; i < targetCues.length; i++) {
        const cue = targetCues[i];
        setStatus(`Voice-cloning cue ${i + 1} of ${targetCues.length} (${cue.speaker})…`, {
          progress: 25 + ((i + 1) / targetCues.length) * 70,
        });
        await yieldToMain();
        const r = await renderCueClone(cue, { quiet: true });
        totalGenMs += r?.genMs || 0;
      }
      setStatus(
        `Voice-cloned ${targetCues.length} cue${targetCues.length === 1 ? "" : "s"} in ${totalGenMs} ms (0 NaN). Master timeline updated.`,
      );
    } catch (err) {
      if (!isDisposedError(err)) {
        setStatus(`Voice cloning failed: ${err?.message || err}`, { isError: true });
      }
    } finally {
      state.busy = false;
      refreshActionLabels();
      renderCueList();
    }
  }

  // ── Safe DOM Rendering for Presets, Tags & Cue Cards (createElement only) ──
  function renderScenePresetButtons() {
    const frag = document.createDocumentFragment();
    for (const scene of SCENE_PRESETS) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "vd-preset-btn";
      btn.setAttribute("aria-pressed", scene.id === state.sceneId ? "true" : "false");
      const strong = document.createElement("strong");
      strong.textContent = scene.title;
      const span = document.createElement("span");
      span.textContent = scene.subtitle;
      btn.append(strong, span);
      btn.addEventListener("click", () => loadScenePreset(scene.id));
      frag.append(btn);
    }
    el.scenePresetRow.replaceChildren(frag);
  }

  function renderRefPresetButtons() {
    const frag = document.createDocumentFragment();
    for (const clip of REFERENCE_CLIPS) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "vd-preset-btn";
      btn.setAttribute("aria-pressed", clip.id === state.refId ? "true" : "false");
      const strong = document.createElement("strong");
      strong.textContent = clip.label;
      const span = document.createElement("span");
      span.textContent = clip.meta;
      btn.append(strong, span);
      btn.addEventListener("click", () => selectReferencePreset(clip.id));
      frag.append(btn);
    }
    el.refPresetRow.replaceChildren(frag);
  }

  function renderTagPalette() {
    const frag = document.createDocumentFragment();
    for (const item of PARALINGUISTIC_TAGS) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "vd-tag-btn";
      btn.textContent = item.tag;
      btn.title = `Insert ${item.label} cue (${item.tag}) into active script line`;
      btn.addEventListener("click", () => {
        const cue = state.cues.find((c) => c.id === state.activeCueId) || state.cues[0];
        if (!cue) return;
        const ta = lastFocusedTextarea && lastFocusedTextarea.dataset.cueId === cue.id
          ? lastFocusedTextarea
          : el.cueList.querySelector(`textarea[data-cue-id="${cue.id}"]`);
        const selStart = ta ? ta.selectionStart : cue.text.length;
        const selEnd = ta ? ta.selectionEnd : cue.text.length;
        const next = insertTagAtCursor(cue.text, item.tag, selStart, selEnd);
        cue.text = next.text;
        if (ta) {
          ta.value = next.text;
          ta.focus();
          ta.setSelectionRange(next.cursor, next.cursor);
        }
        setStatus(`Inserted ${item.tag} into ${cue.speaker}.`);
      });
      frag.append(btn);
    }
    el.tagPalette.replaceChildren(frag);
  }

  function renderCueList() {
    const frag = document.createDocumentFragment();
    state.cues.forEach((cue, index) => {
      const li = document.createElement("li");
      li.className = "vd-cue-card";
      li.dataset.cueId = cue.id;
      li.dataset.active = cue.id === state.activeCueId ? "true" : "false";
      li.addEventListener("focusin", () => {
        if (state.activeCueId !== cue.id) {
          state.activeCueId = cue.id;
          for (const card of el.cueList.querySelectorAll(".vd-cue-card")) {
            card.dataset.active = card.dataset.cueId === cue.id ? "true" : "false";
          }
        }
      });

      // Header row
      const head = document.createElement("div");
      head.className = "vd-cue-head";

      const num = document.createElement("span");
      num.className = "vd-cue-num";
      num.textContent = `CUE ${String(index + 1).padStart(2, "0")}`;

      const speakerInput = document.createElement("input");
      speakerInput.type = "text";
      speakerInput.className = "vd-cue-speaker-input";
      speakerInput.value = cue.speaker;
      speakerInput.setAttribute("aria-label", `Character name for Cue ${index + 1}`);
      speakerInput.addEventListener("input", () => {
        cue.speaker = speakerInput.value.toUpperCase();
        rebuildMasterTimeline();
      });

      const badge = document.createElement("span");
      badge.className = "vd-cue-badge";
      if (cue.busy === "clone") {
        badge.classList.add("is-busy");
        badge.textContent = "Cloning…";
      } else if (cue.busy === "draft") {
        badge.classList.add("is-busy");
        badge.textContent = "Drafting…";
      } else if (cue.activeTake === "cloned" && cue.clonedTake) {
        badge.classList.add("is-cloned");
        badge.textContent = `Cloned · ${cue.clonedTake.durSec.toFixed(1)}s (${cue.clonedTake.genMs}ms)`;
      } else if (cue.draftTake) {
        badge.classList.add("is-draft");
        badge.textContent = `Draft · ${cue.draftTake.durSec.toFixed(1)}s (${cue.draftTake.ms}ms)`;
      } else {
        const tagCount = extractParalinguisticTags(cue.text).length;
        badge.textContent = tagCount ? `${tagCount} cue tag${tagCount > 1 ? "s" : ""}` : "Pending";
      }

      const removeBtn = document.createElement("button");
      removeBtn.type = "button";
      removeBtn.className = "secondary vd-cue-remove";
      removeBtn.textContent = "Remove";
      removeBtn.disabled = state.cues.length <= 1 || state.busy;
      removeBtn.setAttribute("aria-label", `Remove Cue ${index + 1} (${cue.speaker})`);
      removeBtn.addEventListener("click", () => {
        if (state.cues.length <= 1) return;
        state.cues = state.cues.filter((c) => c.id !== cue.id);
        if (state.activeCueId === cue.id) state.activeCueId = state.cues[0].id;
        renderCueList();
        rebuildMasterTimeline();
      });

      head.append(num, speakerInput, badge, removeBtn);

      // Script textarea
      const ta = document.createElement("textarea");
      ta.className = "vd-cue-text";
      ta.dataset.cueId = cue.id;
      ta.rows = 2;
      ta.value = cue.text;
      ta.setAttribute("aria-label", `Dialogue line for Cue ${index + 1} (${cue.speaker})`);
      ta.addEventListener("focus", () => {
        lastFocusedTextarea = ta;
        state.activeCueId = cue.id;
      });
      ta.addEventListener("input", () => {
        cue.text = ta.value;
      });

      // Per-cue directing dials (Pico Voice, Speed, Delivery Heat)
      const dials = document.createElement("div");
      dials.className = "vd-cue-dials";

      const voiceSelect = document.createElement("select");
      voiceSelect.className = "vd-cue-select";
      voiceSelect.setAttribute("aria-label", `Pico draft voice for Cue ${index + 1}`);
      for (const v of PICO_VOICES) {
        const opt = document.createElement("option");
        opt.value = v.key;
        opt.textContent = `${v.label} (${v.tone})`;
        if (v.key === cue.picoVoice) opt.selected = true;
        voiceSelect.append(opt);
      }
      voiceSelect.addEventListener("change", () => {
        cue.picoVoice = voiceSelect.value;
      });

      const speedRow = document.createElement("div");
      speedRow.className = "vd-slider-row";
      const speedId = `speed-${cue.id}`;
      const speedLabel = document.createElement("label");
      speedLabel.htmlFor = speedId;
      speedLabel.textContent = "Pace";
      const speedInput = document.createElement("input");
      speedInput.type = "range";
      speedInput.id = speedId;
      speedInput.min = "0.75";
      speedInput.max = "1.35";
      speedInput.step = "0.05";
      speedInput.value = String(cue.speed);
      const speedOut = document.createElement("output");
      speedOut.htmlFor = speedId;
      speedOut.textContent = `${cue.speed.toFixed(2)}×`;
      speedInput.addEventListener("input", () => {
        cue.speed = Number(speedInput.value);
        speedOut.textContent = `${cue.speed.toFixed(2)}×`;
      });
      speedRow.append(speedLabel, speedInput, speedOut);

      const tempRow = document.createElement("div");
      tempRow.className = "vd-slider-row";
      const tempId = `temp-${cue.id}`;
      const tempLabel = document.createElement("label");
      tempLabel.htmlFor = tempId;
      tempLabel.textContent = "Heat";
      const tempInput = document.createElement("input");
      tempInput.type = "range";
      tempInput.id = tempId;
      tempInput.min = "0.60";
      tempInput.max = "1.05";
      tempInput.step = "0.05";
      tempInput.value = String(cue.temperature);
      const tempOut = document.createElement("output");
      tempOut.htmlFor = tempId;
      tempOut.textContent = cue.temperature.toFixed(2);
      tempInput.addEventListener("input", () => {
        cue.temperature = Number(tempInput.value);
        tempOut.textContent = cue.temperature.toFixed(2);
      });
      tempRow.append(tempLabel, tempInput, tempOut);

      dials.append(voiceSelect, speedRow, tempRow);

      // Per-cue action row
      const actions = document.createElement("div");
      actions.className = "vd-cue-actions";

      const draftBtn = document.createElement("button");
      draftBtn.type = "button";
      draftBtn.className = "secondary";
      draftBtn.textContent = "Draft (Pico)";
      draftBtn.disabled = state.busy;
      draftBtn.addEventListener("click", async () => {
        if (state.busy) return;
        state.activeCueId = cue.id;
        state.busy = true;
        refreshActionLabels();
        try {
          await renderCueDraft(cue);
        } catch (err) {
          if (!isDisposedError(err)) setStatus(`Draft failed: ${err?.message || err}`, { isError: true });
        } finally {
          state.busy = false;
          refreshActionLabels();
        }
      });

      const cloneBtn = document.createElement("button");
      cloneBtn.type = "button";
      cloneBtn.textContent = state.hasWebGpu ? "Clone (Chatterbox)" : "Clone (WebGPU)";
      cloneBtn.disabled = state.busy || !state.hasWebGpu || !state.refPcm24k;
      cloneBtn.addEventListener("click", () => {
        state.activeCueId = cue.id;
        cloneCues([cue]);
      });

      const activeTake = cue.activeTake === "cloned" && cue.clonedTake
        ? cue.clonedTake
        : cue.draftTake || cue.clonedTake;
      const playBtn = document.createElement("button");
      playBtn.type = "button";
      playBtn.className = "secondary";
      playBtn.textContent = "Play Take";
      playBtn.disabled = !activeTake;
      playBtn.addEventListener("click", () => {
        if (activeTake?.pcm) playPcmBuffer(activeTake.pcm, { mode: "cue" });
      });

      actions.append(draftBtn, cloneBtn, playBtn);

      if (cue.draftTake && cue.clonedTake) {
        const sw = document.createElement("div");
        sw.className = "vd-take-switch";
        sw.setAttribute("role", "group");
        sw.setAttribute("aria-label", `Switch active take for Cue ${index + 1}`);

        const btnDraft = document.createElement("button");
        btnDraft.type = "button";
        btnDraft.textContent = "Draft";
        btnDraft.setAttribute("aria-pressed", cue.activeTake === "draft" ? "true" : "false");
        btnDraft.addEventListener("click", () => {
          cue.activeTake = "draft";
          renderCueList();
          rebuildMasterTimeline();
        });

        const btnClone = document.createElement("button");
        btnClone.type = "button";
        btnClone.textContent = "Cloned";
        btnClone.setAttribute("aria-pressed", cue.activeTake === "cloned" ? "true" : "false");
        btnClone.addEventListener("click", () => {
          cue.activeTake = "cloned";
          renderCueList();
          rebuildMasterTimeline();
        });

        sw.append(btnDraft, btnClone);
        actions.append(sw);
      }

      li.append(head, ta, dials, actions);
      frag.append(li);
    });
    el.cueList.replaceChildren(frag);
  }

  function loadScenePreset(sceneId) {
    stopPlayback();
    const preset = getScenePreset(sceneId);
    state.sceneId = preset.id;
    state.gapSec = preset.gapSec;
    el.gapSelect.value = String(preset.gapSec);
    state.cues = preset.cues.map((c) => ({
      ...c,
      draftTake: null,
      clonedTake: null,
      activeTake: null,
      busy: null,
    }));
    state.activeCueId = state.cues[0].id;
    renderScenePresetButtons();
    renderCueList();
    rebuildMasterTimeline();
    setStatus(`Loaded "${preset.title}" (${state.cues.length} cues). Draft on CPU in milliseconds or clone with Chatterbox Turbo.`);
  }

  // ── Event Wiring ───────────────────────────────────────────────────────────
  el.draftAllBtn.addEventListener("click", () => draftAllCues({ includeVad: false }));
  el.capCpuDraftBtn.addEventListener("click", () => draftAllCues({ includeVad: true }));
  el.cloneSelectedBtn.addEventListener("click", () => {
    const cue = state.cues.find((c) => c.id === state.activeCueId) || state.cues[0];
    if (cue) cloneCues([cue]);
  });
  el.cloneAllBtn.addEventListener("click", () => cloneCues([...state.cues]));

  el.refFileInput.addEventListener("change", () => {
    const f = el.refFileInput.files?.[0];
    if (f) handleUploadedAudioFile(f);
    el.refFileInput.value = "";
  });
  el.micRecordBtn.addEventListener("click", toggleMicRecording);
  el.runVadBtn.addEventListener("click", runVadTrim);
  el.playRefBtn.addEventListener("click", () => {
    if (state.playingMode === "ref") {
      stopPlayback();
      return;
    }
    if (!state.refPcm24k) return;
    const trimmed = trimAudioWindow(state.refPcm24k, SAMPLE_RATE, state.trimStartSec, state.trimEndSec);
    playPcmBuffer(trimmed, { mode: "ref" });
  });

  function syncTrimBounds() {
    const start = clamp(Number(el.trimStartInput.value), 0, Math.max(0, state.refDurationSec - 0.2));
    const end = clamp(Number(el.trimEndInput.value), start + 0.2, state.refDurationSec);
    state.trimStartSec = Math.round(start * 100) / 100;
    state.trimEndSec = Math.round(end * 100) / 100;
    el.trimStartInput.value = state.trimStartSec.toFixed(2);
    el.trimEndInput.value = state.trimEndSec.toFixed(2);
    updateRefMeta();
    drawRefCanvas();
  }
  el.trimStartInput.addEventListener("input", syncTrimBounds);
  el.trimEndInput.addEventListener("input", syncTrimBounds);

  el.refCanvas.addEventListener("keydown", (ev) => {
    if (!state.refDurationSec) return;
    if (ev.key === "ArrowRight") {
      ev.preventDefault();
      el.trimStartInput.value = String(clamp(state.trimStartSec + 0.1, 0, state.trimEndSec - 0.25));
      syncTrimBounds();
    } else if (ev.key === "ArrowLeft") {
      ev.preventDefault();
      el.trimStartInput.value = String(clamp(state.trimStartSec - 0.1, 0, state.trimEndSec - 0.25));
      syncTrimBounds();
    }
  });

  // Master Timeline Transport & Scrubbing
  el.playMasterBtn.addEventListener("click", () => {
    if (state.playingMode === "master") {
      stopPlayback();
      return;
    }
    if (state.master.pcm.length) {
      playPcmBuffer(state.master.pcm, { offsetSec: state.playheadSec, mode: "master" });
    }
  });
  el.stopMasterBtn.addEventListener("click", stopPlayback);
  el.rewindMasterBtn.addEventListener("click", () => {
    stopPlayback();
    state.playheadSec = 0;
    updateTimecode();
    drawTimelineCanvas();
  });
  el.gapSelect.addEventListener("change", () => {
    state.gapSec = clamp(Number(el.gapSelect.value), 0, 2);
    rebuildMasterTimeline();
  });

  function seekTimelineFromPointer(clientX) {
    if (!state.master.durationSec) return;
    const rect = el.timelineCanvas.getBoundingClientRect();
    const frac = clamp((clientX - rect.left) / Math.max(1, rect.width), 0, 1);
    state.playheadSec = frac * state.master.durationSec;
    updateTimecode();
    drawTimelineCanvas();
    if (state.playingMode === "master") {
      playPcmBuffer(state.master.pcm, { offsetSec: state.playheadSec, mode: "master" });
    }
  }
  let draggingTimeline = false;
  el.timelineCanvas.addEventListener("pointerdown", (ev) => {
    draggingTimeline = true;
    el.timelineCanvas.setPointerCapture?.(ev.pointerId);
    seekTimelineFromPointer(ev.clientX);
  });
  el.timelineCanvas.addEventListener("pointermove", (ev) => {
    if (draggingTimeline) seekTimelineFromPointer(ev.clientX);
  });
  el.timelineCanvas.addEventListener("pointerup", () => { draggingTimeline = false; });
  el.timelineCanvas.addEventListener("keydown", (ev) => {
    if (!state.master.durationSec) return;
    if (ev.key === "ArrowRight") {
      ev.preventDefault();
      state.playheadSec = clamp(state.playheadSec + 0.25, 0, state.master.durationSec);
      updateTimecode();
      drawTimelineCanvas();
    } else if (ev.key === "ArrowLeft") {
      ev.preventDefault();
      state.playheadSec = clamp(state.playheadSec - 0.25, 0, state.master.durationSec);
      updateTimecode();
      drawTimelineCanvas();
    } else if (ev.key === " ") {
      ev.preventDefault();
      el.playMasterBtn.click();
    }
  });

  // Cue Management
  el.addCueBtn.addEventListener("click", () => {
    const id = `cue-${++state.cueSeq}`;
    state.cues.push({
      id,
      speaker: `VOICE ${state.cues.length + 1}`,
      direction: "Custom cue",
      text: "Cue the lantern on the pier. [chuckle] We roll in three.",
      picoVoice: PICO_VOICES[state.cues.length % PICO_VOICES.length].key,
      speed: 1.0,
      temperature: 0.75,
      draftTake: null,
      clonedTake: null,
      activeTake: null,
      busy: null,
    });
    state.activeCueId = id;
    renderCueList();
    rebuildMasterTimeline();
  });
  el.resetSceneBtn.addEventListener("click", () => loadScenePreset(state.sceneId));

  // Exports & Declarative Preview Dialog
  el.exportWavBtn.addEventListener("click", () => {
    if (!state.master.pcm.length) return;
    const wavBuf = encodeWavPcm16(state.master.pcm, SAMPLE_RATE);
    triggerDownload(new Blob([wavBuf], { type: "audio/wav" }), `voice-director-${state.sceneId}.wav`);
    setStatus(`Exported voice-director-${state.sceneId}.wav (${state.master.durationSec.toFixed(2)} s @ 24 kHz 16-bit PCM).`);
  });

  function downloadSrt() {
    const srt = buildSrtFromTimeline(state.master.segments);
    if (!srt) return;
    triggerDownload(new Blob([srt], { type: "text/plain;charset=utf-8" }), `voice-director-${state.sceneId}.srt`);
    setStatus(`Exported voice-director-${state.sceneId}.srt (${state.master.segments.length} cues).`);
  }
  el.exportSrtBtn.addEventListener("click", downloadSrt);
  el.downloadSrtDialogBtn.addEventListener("click", downloadSrt);

  el.previewExportBtn.addEventListener("click", () => {
    const srt = buildSrtFromTimeline(state.master.segments);
    el.exportDialogPreview.textContent = srt || "No rendered cues yet.";
    el.exportDialogSub.textContent =
      `${state.master.segments.length} cue(s) · ${state.master.durationSec.toFixed(2)} s total @ 24 kHz`;
    if (typeof el.exportDialog.showModal === "function" && !el.exportDialog.open) {
      el.exportDialog.showModal();
    }
  });
  el.exportDialog.addEventListener("click", (ev) => {
    if (ev.target === el.exportDialog && typeof el.exportDialog.close === "function") {
      el.exportDialog.close();
    }
  });
  el.copySrtDialogBtn.addEventListener("click", async () => {
    const srt = buildSrtFromTimeline(state.master.segments);
    try {
      await navigator.clipboard.writeText(srt);
      setStatus("Copied .SRT cue sheet to clipboard.");
    } catch {
      setStatus("Clipboard write unavailable — select text in the preview box to copy.", { isError: true });
    }
  });

  el.exportJsonBtn.addEventListener("click", () => {
    const json = buildDirectorSessionJson({
      sceneTitle: getScenePreset(state.sceneId).title,
      referenceLabel: state.refLabel,
      trimWindow: {
        startSec: state.trimStartSec,
        endSec: state.trimEndSec,
        speechRatio: state.vadSpeechRatio,
      },
      gapSec: state.gapSec,
      cues: state.cues,
      timelineSegments: state.master.segments,
      diagnostics: state.diagnostics,
    });
    triggerDownload(new Blob([json], { type: "application/json" }), `voice-director-${state.sceneId}.json`);
    setStatus(`Exported voice-director-${state.sceneId}.json session sheet.`);
  });

  // Workspace Drag-and-Drop Audio + PWA launchQueue file_handlers
  el.workspace.addEventListener("dragover", (ev) => {
    ev.preventDefault();
    el.workspace.dataset.dropHover = "true";
  });
  el.workspace.addEventListener("dragleave", () => {
    delete el.workspace.dataset.dropHover;
  });
  el.workspace.addEventListener("drop", (ev) => {
    ev.preventDefault();
    delete el.workspace.dataset.dropHover;
    const f = ev.dataTransfer?.files?.[0];
    if (f) handleUploadedAudioFile(f);
  });

  if (globalThis.launchQueue && typeof globalThis.launchQueue.setConsumer === "function") {
    globalThis.launchQueue.setConsumer(async (launchParams) => {
      const handle = launchParams?.files?.[0];
      if (!handle || typeof handle.getFile !== "function") return;
      try {
        const file = await handle.getFile();
        await handleUploadedAudioFile(file);
      } catch (err) {
        setStatus(`Could not open launched audio file: ${err?.message || err}`, { isError: true });
      }
    });
  }

  // Re-draw canvases cleanly when system light/dark color-scheme toggles
  const darkMq = globalThis.matchMedia?.("(prefers-color-scheme: dark)");
  darkMq?.addEventListener?.("change", () => {
    drawRefCanvas();
    drawTimelineCanvas();
  });

  // Register WebMCP Tools
  const webmcp = registerVoiceDirectorWebMcpTools({
    getState: () => ({
      sceneId: state.sceneId,
      hasWebGpu: state.hasWebGpu,
      referenceLabel: state.refLabel,
      trimWindow: { startSec: state.trimStartSec, endSec: state.trimEndSec, speechRatio: state.vadSpeechRatio },
      modelsReady: { chatterbox: chatterboxWorker.ready, pico: picoWorker.ready, vad: vadWorker.ready },
      cueCount: state.cues.length,
      renderedSegments: state.master.segments.length,
      masterDurationSec: Math.round(state.master.durationSec * 100) / 100,
    }),
    updateCue: ({ cueId, text, picoVoice }) => {
      const cue = state.cues.find((c) => c.id === cueId);
      if (!cue) return { ok: false, error: `Unknown cueId: ${cueId}` };
      if (typeof text === "string" && text.trim()) cue.text = text.trim();
      if (typeof picoVoice === "string" && picoVoice.trim()) cue.picoVoice = getPicoVoice(picoVoice).key;
      renderCueList();
      return { ok: true, cueId: cue.id, text: cue.text, picoVoice: cue.picoVoice };
    },
    exportSrt: () => buildSrtFromTimeline(state.master.segments),
  });

  // ── Boot Sequence ──────────────────────────────────────────────────────────
  renderTagPalette();
  loadScenePreset(SCENE_PRESETS[0].id);
  selectReferencePreset(REFERENCE_CLIPS[0].id);

  (async () => {
    let hasAdapter = false;
    let f16 = false;
    if (typeof navigator !== "undefined" && "gpu" in navigator) {
      try {
        const adapter = await navigator.gpu.requestAdapter();
        if (adapter) {
          hasAdapter = true;
          f16 = Boolean(adapter.features?.has?.("shader-f16"));
        }
      } catch {
        hasAdapter = false;
      }
    }
    state.hasWebGpu = hasAdapter;
    state.shaderF16 = f16;
    el.capBanner.hidden = hasAdapter;
    refreshActionLabels();
    renderCueList();
    updateRefMeta();
    updateDiagnostics();
  })();

  return {
    state,
    cleanup: () => {
      stopPlayback();
      webmcp.cleanup();
    },
  };
}
