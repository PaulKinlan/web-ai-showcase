// Voice Lock Booth Controller (/showcases/voice-lock/, standalone PWA: isolate.webai.show)
// Chains 3 CPU WebAssembly audio models (~54.25 MB total) strictly off the main thread:
//   Stage 1: ./voxlock-worker.js     (arbazsiddiqui/voxlock v2 fp16, 49.84 MB, Apache-2.0)
//   Stage 2: ./backchannel-worker.js (pipecat-ai/backchannel-detector fp32, 3.87 MB, BSD-2-Clause)
//   Stage 3: ../../models/gtcrn-speech-enhancement/worker.js (bitsydarel/gtcrn-onnx, 0.54 MB, Apache-2.0)
//
// Zero DOM access at module top level so Node 22 unit tests can import StageWorkerClient,
// WORKER_URLS, isDisposedError, yieldToMain, and registerVoiceLockWebMcpTools cleanly.

import {
  BACKCHANNEL_SIZE_MB,
  blendSignals,
  BOOTH_SCENARIOS,
  buildScenarioAudio,
  buildSessionTelemetryJson,
  clamp,
  computeSpectrogram,
  computeWaveformEnvelope,
  encodeWav16BitMono,
  ENROLL_CAPTURE_SAMPLES,
  ENROLL_CAPTURE_SEC,
  evaluateTurnTakingPolicy,
  fitVoxLockEnrollment,
  formatTimeSec,
  FULL_PACK_SIZE_MB,
  getScenarioById,
  GTCRN_SIZE_MB,
  INTENT_LABELS,
  LEDGERED_AUDIO_CLIPS,
  MAX_DURATION_SEC,
  MAX_UPLOAD_BYTES,
  measureIsolationMetrics,
  parseWavBuffer,
  resampleTo16k,
  rmsDb,
  SAMPLE_RATE,
  VOXLOCK_SAMPLE_SAMPLES,
  VOXLOCK_SIZE_MB,
} from "./voice-lock-core.mjs";

export const WORKER_URLS = Object.freeze({
  voxlock: new URL("./voxlock-worker.js", import.meta.url),
  backchannel: new URL("./backchannel-worker.js", import.meta.url),
  gtcrn: new URL("../../models/gtcrn-speech-enhancement/worker.js", import.meta.url),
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
      if (st === "isolate" || st === "analyze" || st === "enhance") {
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

export function registerVoiceLockWebMcpTools(handlers, contextOverride = null) {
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
      name: "inspect_voice_lock_telemetry",
      description:
        "Inspect current Voice Lock Booth speaker isolation metrics, 5s voiceprint status, and Pipecat backchannel vs barge-in decisions.",
      inputSchema: { type: "object", properties: {} },
      annotations: { readOnlyHint: true },
      execute() {
        return handlers.getState();
      },
    },
    {
      name: "set_voice_lock_controls",
      description:
        "Adjust Room Mix vs Locked Voice blend (0-100%), toggle Stage 3 GTCRN polish, switch scenario, or update the floor interruption threshold (0.40-0.90).",
      inputSchema: {
        type: "object",
        properties: {
          scenarioId: { type: "string", enum: BOOTH_SCENARIOS.map((s) => s.id) },
          blendPct: { type: "number", minimum: 0, maximum: 100 },
          polishEnabled: { type: "boolean" },
          floorThreshold: { type: "number", minimum: 0.4, maximum: 0.9 },
        },
      },
      execute(input) {
        return handlers.applyControls(input || {});
      },
    },
    {
      name: "export_voice_lock_report",
      description:
        "Return the structured JSON session telemetry report comparing Room Mix vs Locked Voice isolation and turn-taking.",
      inputSchema: { type: "object", properties: {} },
      annotations: { readOnlyHint: true },
      execute() {
        return handlers.exportTelemetry();
      },
    },
  ];

  const registered = [];
  for (const def of defs) {
    try {
      ctx.registerTool(def, { signal: ac.signal });
      registered.push(def.name);
    } catch {
      // Ignore duplicate/unsupported registration in non-WebMCP environments
    }
  }
  return {
    registered,
    cleanup() {
      ac.abort();
    },
  };
}

// ── Main Interactive Pocket Hardware Console Controller ──────────────────────

export function initVoiceLockBooth({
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
  const scenarioStrip = doc.getElementById("scenarioStrip");
  const roomFileInput = doc.getElementById("roomFileInput");
  const enrollFileInput = doc.getElementById("enrollFileInput");
  const runLockBtn = doc.getElementById("runLockBtn");

  const viewModeGroup = doc.getElementById("viewModeGroup");
  const scopeCanvas = doc.getElementById("scopeCanvas");
  const scopeFallbackDesc = doc.getElementById("scopeFallbackDesc");
  const scopeModeReadout = doc.getElementById("scopeModeReadout");
  const scopeSignalReadout = doc.getElementById("scopeSignalReadout");
  const scopeLegend = doc.getElementById("scopeLegend");

  const blendRange = doc.getElementById("blendRange");
  const blendOut = doc.getElementById("blendOut");
  const blendSnapGroup = doc.getElementById("blendSnapGroup");

  const playBtn = doc.getElementById("playBtn");
  const stopBtn = doc.getElementById("stopBtn");
  const loopBtn = doc.getElementById("loopBtn");
  const auditionEnrollBtn = doc.getElementById("auditionEnrollBtn");
  const polishSwitchBtn = doc.getElementById("polishSwitchBtn");
  const timeReadout = doc.getElementById("timeReadout");

  const boothStatus = doc.getElementById("boothStatus");
  const pipelineProgress = doc.getElementById("pipelineProgress");
  const sourceCredit = doc.getElementById("sourceCredit");
  const exportWavBtn = doc.getElementById("exportWavBtn");
  const exportJsonBtn = doc.getElementById("exportJsonBtn");

  const enrollStatusTag = doc.getElementById("enrollStatusTag");
  const enrollFillReadout = doc.getElementById("enrollFillReadout");
  const enrollRmsReadout = doc.getElementById("enrollRmsReadout");
  const enrollLedBar = doc.getElementById("enrollLedBar");
  const enrollWindowMeta = doc.getElementById("enrollWindowMeta");
  const enrollVectorMeta = doc.getElementById("enrollVectorMeta");
  const recordMicBtn = doc.getElementById("recordMicBtn");
  const swapTargetBtn = doc.getElementById("swapTargetBtn");

  const bargeHeaderTag = doc.getElementById("bargeHeaderTag");
  const mixLampCard = doc.getElementById("mixLampCard");
  const mixLampState = doc.getElementById("mixLampState");
  const mixLampSub = doc.getElementById("mixLampSub");
  const lockedLampCard = doc.getElementById("lockedLampCard");
  const lockedLampState = doc.getElementById("lockedLampState");
  const lockedLampSub = doc.getElementById("lockedLampSub");
  const probList = doc.getElementById("probList");
  const agentSpeakingCheck = doc.getElementById("agentSpeakingCheck");
  const floorThreshInput = doc.getElementById("floorThreshInput");
  const floorThreshOut = doc.getElementById("floorThreshOut");

  const metricCutVal = doc.getElementById("metricCutVal");
  const metricCorrVal = doc.getElementById("metricCorrVal");
  const metricSavedVal = doc.getElementById("metricSavedVal");
  const metricPolishVal = doc.getElementById("metricPolishVal");

  const diagVoxlock = doc.getElementById("diagVoxlock");
  const diagBackchannel = doc.getElementById("diagBackchannel");
  const diagGtcrn = doc.getElementById("diagGtcrn");
  const diagIntegrity = doc.getElementById("diagIntegrity");

  const loaderVoxlockMount = doc.getElementById("loader-voxlock");
  const loaderBackchannelMount = doc.getElementById("loader-backchannel");
  const loaderGtcrnMount = doc.getElementById("loader-gtcrn");
  const packMount = doc.querySelector("[data-model-pack]");

  // Application State
  const state = {
    scenarioId: BOOTH_SCENARIOS[0].id,
    targetKey: BOOTH_SCENARIOS[0].defaultTarget,
    targetLabel: "Speaker A (Studio)",
    sourceLabel: "Café Crosstalk",
    rawFixtures: { speakerA: null, speakerB: null },
    enrollClip: null,
    enrollFit: null,
    roomMix: null,
    targetTrack: null,
    bystanderOnlyRanges: [],
    lockedVoice: null,
    polishedVoice: null,
    mixEnv: null,
    lockedEnv: null,
    mixSpec: null,
    lockedSpec: null,
    mixTurnFrames: null,
    lockedTurnFrames: null,
    mixPolicy: null,
    lockedPolicy: null,
    isolationMetrics: null,
    gtcrnDeltaDb: null,

    viewMode: "waveform", // waveform | spectrogram | turn
    blend: 1.0, // 0 = Room Mix, 1 = Locked Voice
    polishEnabled: true,
    agentSpeaking: true,
    floorThreshold: 0.7,
    loopPlayback: false,
    busy: false,
    recording: false,
    epoch: 0,

    ready: { voxlock: false, backchannel: false, gtcrn: false },
    timings: {
      enrollMs: 0,
      chunkMs: 0,
      rtf: 0,
      backchannelMixMs: 0,
      backchannelLockedMs: 0,
      avgChunkMs: 0,
      gtcrnMs: 0,
      nanCount: 0,
      voiceShapes: null,
    },

    // Web Audio dual-gain real-time crossfade playback state
    audioCtx: null,
    playHandle: null, // { mode, startTime, offsetSec, durationSec, srcMix, srcLock, gainMix, gainLock }
    playheadSec: 0,
    rafId: 0,

    // Live 5s Mic Enrollment state
    micStream: null,
    micRecorder: null,
    micTimerId: 0,
    micStartMs: 0,
    micAnalyser: null,
    micAnimId: 0,
    micLiveLevelDb: -60,
  };

  // Worker clients
  const voxlockClient = new StageWorkerClient({
    label: "VoxLock v2 fp16",
    workerUrl: WORKER_URLS.voxlock,
    resultTypes: ["result"],
    supportsDispose: true,
  });
  const backchannelClient = new StageWorkerClient({
    label: "Pipecat Backchannel Detector",
    workerUrl: WORKER_URLS.backchannel,
    resultTypes: ["result"],
    supportsDispose: true,
  });
  const gtcrnClient = new StageWorkerClient({
    label: "GTCRN Speech Denoiser",
    workerUrl: WORKER_URLS.gtcrn,
    resultTypes: ["result"],
    supportsDispose: false,
  });

  function setStatus(text, tone = "") {
    boothStatus.textContent = text;
    boothStatus.className = tone ? `status ${tone}` : "status";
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

  function activeIsolatedPcm() {
    if (state.polishEnabled && state.polishedVoice) return state.polishedVoice;
    return state.lockedVoice;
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
    };
  }

  // ── Enrollment 10-Segment LED Meter ─────────────────────────────────────────
  const ledSegs = [];
  for (let i = 0; i < 10; i++) {
    const seg = doc.createElement("span");
    seg.className = "vl-led-seg";
    seg.setAttribute("aria-hidden", "true");
    ledSegs.push(seg);
    enrollLedBar.append(seg);
  }

  function renderEnrollmentMeter() {
    if (state.recording) {
      const elapsed = clamp((performance.now() - state.micStartMs) / 1000, 0, ENROLL_CAPTURE_SEC);
      const filled = Math.ceil((elapsed / ENROLL_CAPTURE_SEC) * 10);
      for (let i = 0; i < 10; i++) {
        ledSegs[i].className = i < filled ? "vl-led-seg is-recording" : "vl-led-seg";
      }
      enrollStatusTag.textContent = "Recording Mic";
      enrollStatusTag.className = "vl-readout-tag is-bad";
      enrollFillReadout.textContent = `${elapsed.toFixed(1)}s / ${ENROLL_CAPTURE_SEC.toFixed(1)}s`;
      enrollRmsReadout.textContent = `${state.micLiveLevelDb.toFixed(1)} dBFS`;
      enrollWindowMeta.textContent = "Capturing 16 kHz target voiceprint…";
      return;
    }

    const fit = state.enrollFit;
    const dur = fit ? fit.durationSec : 0;
    const filledCount = clamp(Math.round((Math.min(dur, ENROLL_CAPTURE_SEC) / ENROLL_CAPTURE_SEC) * 10), 0, 10);
    const winStartSeg = fit && dur > 0 ? Math.floor((fit.startSample / SAMPLE_RATE / Math.max(dur, ENROLL_CAPTURE_SEC)) * 10) : 0;
    const winEndSeg = fit && dur > 0 ? Math.min(10, Math.ceil((fit.endSample / SAMPLE_RATE / Math.max(dur, ENROLL_CAPTURE_SEC)) * 10)) : 6;

    for (let i = 0; i < 10; i++) {
      let cls = "vl-led-seg";
      if (i < filledCount) {
        cls = i >= winStartSeg && i < winEndSeg ? "vl-led-seg is-window" : "vl-led-seg is-filled";
      }
      ledSegs[i].className = cls;
    }

    if (state.lockedVoice && state.timings.voiceShapes) {
      enrollStatusTag.textContent = "Voiceprint Locked";
      enrollStatusTag.className = "vl-readout-tag is-good";
      const s = state.timings.voiceShapes;
      enrollVectorMeta.textContent = `enroll_n [${s.enroll_n.join("×")}] · k/v [${s.k.join("×")}] · ${state.timings.enrollMs} ms`;
    } else if (fit) {
      enrollStatusTag.textContent = "Sample Loaded";
      enrollStatusTag.className = "vl-readout-tag is-accent";
      enrollVectorMeta.textContent = `${state.targetLabel} · Ready for 3.0s enroll_fp16`;
    } else {
      enrollStatusTag.textContent = "Awaiting Sample";
      enrollStatusTag.className = "vl-readout-tag";
      enrollVectorMeta.textContent = "Target voiceprint not yet extracted";
    }

    enrollFillReadout.textContent = `${dur.toFixed(1)}s / ${ENROLL_CAPTURE_SEC.toFixed(1)}s`;
    enrollRmsReadout.textContent = fit ? `${fit.rmsDb.toFixed(1)} dBFS` : "— dBFS";
    if (fit) {
      const s0 = (fit.startSample / SAMPLE_RATE).toFixed(2);
      const s1 = (fit.endSample / SAMPLE_RATE).toFixed(2);
      enrollWindowMeta.textContent = fit.padded
        ? `Padded to 3.00s (48,000 samples) for enroll_fp16`
        : `Voiced 3.0s slice: ${s0}s–${s1}s (${VOXLOCK_SAMPLE_SAMPLES.toLocaleString()} samples)`;
    }
  }

  // ── 5-Class Backchannel / Barge-In Probability Bars ─────────────────────────
  const probRefs = new Map();
  function buildProbBars() {
    const frag = doc.createDocumentFragment();
    const items = [
      ...INTENT_LABELS,
      { key: "vad", label: "User VAD", group: "vad", hint: "active speech gate" },
    ];
    for (const item of items) {
      const li = doc.createElement("li");
      li.className = "vl-prob-row";

      const name = doc.createElement("span");
      name.className = "vl-prob-name";
      name.textContent = item.label;
      name.title = item.hint;

      const track = doc.createElement("div");
      track.className = "vl-prob-track";
      const fill = doc.createElement("div");
      fill.className =
        item.group === "backchannel"
          ? "vl-prob-fill is-bc"
          : item.group === "floor"
          ? "vl-prob-fill is-floor"
          : item.group === "idle"
          ? "vl-prob-fill is-idle"
          : "vl-prob-fill";
      track.append(fill);

      const val = doc.createElement("span");
      val.className = "vl-prob-val";
      val.textContent = "—";

      li.append(name, track, val);
      frag.append(li);
      probRefs.set(item.key, { fill, val });
    }
    probList.replaceChildren(frag);
  }
  buildProbBars();

  function frameAtTime(frames, sec) {
    if (!frames || frames.length === 0) return null;
    const idx = clamp(Math.floor(sec / 0.02), 0, frames.length - 1);
    return frames[idx];
  }

  function pickRepresentativeFrame(frames) {
    if (!frames || frames.length === 0) return null;
    // During playback/scrubbing, show exact live playhead frame; when stopped at 0, show peak active speech frame
    if (state.playHandle || state.playheadSec > 0.05) {
      return frameAtTime(frames, state.playheadSec);
    }
    let best = frames[0];
    let bestScore = -1;
    for (const f of frames) {
      const s = f.vad * (0.4 + Math.max(f.pFloor, f.pBackchannel));
      if (s > bestScore) {
        bestScore = s;
        best = f;
      }
    }
    return best;
  }

  function recomputeTurnPolicies() {
    const opts = {
      floorThreshold: state.floorThreshold,
      backchannelThreshold: 0.52,
      vadThreshold: 0.5,
      minFloorHoldFrames: 3,
      bystanderOnlyRanges: state.bystanderOnlyRanges,
    };
    state.mixPolicy = state.mixTurnFrames ? evaluateTurnTakingPolicy(state.mixTurnFrames, opts) : null;
    state.lockedPolicy = state.lockedTurnFrames ? evaluateTurnTakingPolicy(state.lockedTurnFrames, opts) : null;
  }

  function renderTurnPanel() {
    const mixP = state.mixPolicy;
    const lockP = state.lockedPolicy;

    if (!mixP || !lockP) {
      bargeHeaderTag.textContent = "Awaiting Stage 2";
      bargeHeaderTag.className = "vl-readout-tag";
      mixLampCard.dataset.verdict = "listening";
      mixLampState.textContent = "Not analyzed";
      mixLampSub.textContent = "Run Lock Voice to audit Room Mix";
      lockedLampCard.dataset.verdict = "listening";
      lockedLampState.textContent = "Not analyzed";
      lockedLampSub.textContent = "Run Lock Voice to audit Locked Voice";
      for (const { fill, val } of probRefs.values()) {
        fill.style.inlineSize = "0%";
        val.textContent = "—";
      }
      return;
    }

    mixLampCard.dataset.verdict = mixP.verdict;
    mixLampState.textContent = mixP.verdictLabel;
    mixLampSub.textContent =
      mixP.bystanderBargeSec > 0
        ? `${mixP.bargeInSec.toFixed(1)}s floor trip (${mixP.bystanderBargeSec.toFixed(1)}s bystander)`
        : `p(Floor) ${(mixP.peakFloor * 100).toFixed(0)}% · ${mixP.bargeInSec.toFixed(1)}s floor trip`;

    lockedLampCard.dataset.verdict = lockP.verdict;
    lockedLampState.textContent = lockP.verdictLabel;
    lockedLampSub.textContent =
      mixP.bystanderBargeSec > 0
        ? `${lockP.bargeInSec.toFixed(1)}s target only (${lockP.bystanderBargeSec.toFixed(1)}s bystander)`
        : `p(Floor) ${(lockP.peakFloor * 100).toFixed(0)}% · p(BC) ${(lockP.peakBackchannel * 100).toFixed(0)}%`;

    const bystanderBlockedSec = Math.max(0, +(mixP.bystanderBargeSec - lockP.bystanderBargeSec).toFixed(2));
    const bystanderBlockedPct =
      mixP.bystanderBargeSec > 0.05
        ? Math.round((bystanderBlockedSec / mixP.bystanderBargeSec) * 100)
        : 0;
    if (mixP.verdict === "barge-in" && lockP.verdict !== "barge-in") {
      bargeHeaderTag.textContent =
        lockP.verdict === "backchannel" ? "Saved · Backchannel Only" : "False Barge-In Blocked";
      bargeHeaderTag.className = "vl-readout-tag is-good";
    } else if (bystanderBlockedPct >= 50) {
      bargeHeaderTag.textContent = `${bystanderBlockedPct}% Bystander Barge-In Cut`;
      bargeHeaderTag.className = "vl-readout-tag is-good";
    } else if (lockP.verdict === "barge-in") {
      bargeHeaderTag.textContent = "Target Barge-In Caught";
      bargeHeaderTag.className = "vl-readout-tag is-bad";
    } else if (lockP.verdict === "backchannel") {
      bargeHeaderTag.textContent = "Backchannel · Keep Talking";
      bargeHeaderTag.className = "vl-readout-tag is-good";
    } else {
      bargeHeaderTag.textContent = "Floor Calm";
      bargeHeaderTag.className = "vl-readout-tag is-accent";
    }

    // Show probabilities for active monitor side (blend < 0.5 -> Room Mix, >= 0.5 -> Locked Voice)
    const activeFrames = state.blend < 0.5 ? state.mixTurnFrames : state.lockedTurnFrames;
    const f = pickRepresentativeFrame(activeFrames);
    if (f) {
      const vals = {
        continuer: f.continuer,
        assessment: f.assessment,
        negative: f.negative,
        floor_take: f.floorTake,
        non_speech: f.nonSpeech,
        vad: f.vad,
      };
      for (const [k, v] of Object.entries(vals)) {
        const ref = probRefs.get(k);
        if (!ref) continue;
        const pct = clamp(Math.round(v * 100), 0, 100);
        ref.fill.style.inlineSize = `${pct}%`;
        ref.val.textContent = `${pct}%`;
      }
    }
  }

  // ── Oscilloscope / A/B Spectrogram / Turn-Timeline HiDPI Canvas Renderer ───

  function paintCanvas() {
    const tokens = readThemeTokens();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const rect = scopeCanvas.getBoundingClientRect();
    const cssW = Math.max(300, Math.round(rect.width || 680));
    const cssH = Math.max(220, Math.round(rect.height || 272));
    if (scopeCanvas.width !== Math.round(cssW * dpr) || scopeCanvas.height !== Math.round(cssH * dpr)) {
      scopeCanvas.width = Math.round(cssW * dpr);
      scopeCanvas.height = Math.round(cssH * dpr);
    }
    const ctx = scopeCanvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    // Background & instrument grid
    ctx.fillStyle = tokens.bg;
    ctx.fillRect(0, 0, cssW, cssH);

    const padL = 12;
    const padR = 12;
    const padT = 22;
    const padB = 20;
    const plotW = cssW - padL - padR;
    const plotH = cssH - padT - padB;
    const dur = state.roomMix ? state.roomMix.length / SAMPLE_RATE : 1;

    // Subtle vertical time grid
    ctx.strokeStyle = tokens.border;
    ctx.lineWidth = 1;
    const secStep = dur > 8 ? 2 : 1;
    for (let s = 0; s <= dur; s += secStep) {
      const x = Math.round(padL + (s / dur) * plotW) + 0.5;
      ctx.beginPath();
      ctx.moveTo(x, padT);
      ctx.lineTo(x, cssH - padB);
      ctx.stroke();

      ctx.fillStyle = tokens.muted;
      ctx.font = `10px ${tokens.mono}`;
      ctx.textAlign = s === 0 ? "left" : "center";
      ctx.fillText(`${s}s`, x, cssH - 6);
    }

    // Highlight ground-truth bystander-only intervals on scenarios
    if (state.bystanderOnlyRanges && state.bystanderOnlyRanges.length > 0) {
      ctx.fillStyle = tokens.bgSub;
      for (const [s0, s1] of state.bystanderOnlyRanges) {
        const x0 = padL + (s0 / dur) * plotW;
        const x1 = padL + (s1 / dur) * plotW;
        ctx.fillRect(x0, padT, Math.max(2, x1 - x0), plotH);
        ctx.fillStyle = tokens.muted;
        ctx.font = `10px ${tokens.mono}`;
        ctx.textAlign = "left";
        ctx.fillText("BYSTANDER ONLY", x0 + 4, padT + 12);
        ctx.fillStyle = tokens.bgSub;
      }
    }

    if (state.viewMode === "waveform") {
      const halfH = plotH * 0.48;
      const topMid = padT + halfH * 0.5;
      const botTop = padT + plotH * 0.52;
      const botMid = botTop + halfH * 0.5;

      // Center divider
      ctx.strokeStyle = tokens.border;
      ctx.beginPath();
      ctx.moveTo(padL, padT + plotH * 0.5);
      ctx.lineTo(padL + plotW, padT + plotH * 0.5);
      ctx.stroke();

      // Lane labels (compact on narrow mobile canvas to prevent edge clipping)
      const narrow = cssW < 400;
      ctx.font = `600 10px ${tokens.mono}`;
      ctx.textAlign = "left";
      ctx.fillStyle = tokens.muted;
      ctx.fillText(narrow ? "CH A · ROOM MIX" : "CH A · ROOM MIX (UNPROCESSED)", padL + 4, padT - 6);
      ctx.fillStyle = state.lockedVoice ? tokens.accent : tokens.muted;
      const chBLabel = state.lockedVoice
        ? narrow
          ? `CH B · LOCKED (${state.polishEnabled && state.polishedVoice ? "VL+GTCRN" : "VOXLOCK"})`
          : `CH B · LOCKED VOICE (${state.polishEnabled && state.polishedVoice ? "VOXLOCK + GTCRN" : "VOXLOCK"})`
        : narrow
        ? "CH B · LOCKED (PRESS LOCK VOICE)"
        : "CH B · LOCKED VOICE (AWAITING LOCK)";
      ctx.fillText(chBLabel, padL + 4, botTop + 11);

      // Draw Room Mix waveform (top lane)
      if (state.mixEnv) {
        const { mins, maxs, buckets } = state.mixEnv;
        const bw = plotW / buckets;
        ctx.fillStyle = tokens.muted;
        ctx.globalAlpha = 0.72;
        for (let i = 0; i < buckets; i++) {
          const x = padL + i * bw;
          const y1 = topMid - maxs[i] * (halfH * 0.44);
          const y2 = topMid - mins[i] * (halfH * 0.44);
          ctx.fillRect(x, y1, Math.max(1, bw - 0.5), Math.max(1.5, y2 - y1));
        }
        ctx.globalAlpha = 1;
      }

      // Draw Locked Voice waveform (bottom lane)
      const isoEnv = state.lockedEnv;
      if (isoEnv) {
        const { mins, maxs, buckets } = isoEnv;
        const bw = plotW / buckets;
        ctx.fillStyle = tokens.accent;
        for (let i = 0; i < buckets; i++) {
          const x = padL + i * bw;
          const y1 = botMid - maxs[i] * (halfH * 0.44);
          const y2 = botMid - mins[i] * (halfH * 0.44);
          ctx.fillRect(x, y1, Math.max(1, bw - 0.5), Math.max(1.5, y2 - y1));
        }
      } else {
        ctx.strokeStyle = tokens.border;
        ctx.beginPath();
        ctx.moveTo(padL, botMid);
        ctx.lineTo(padL + plotW, botMid);
        ctx.stroke();
      }

      // Overlay Pipecat barge-in / backchannel markers on bottom lane (collision-free labels on narrow screens)
      if (state.lockedPolicy) {
        ctx.font = `600 9px ${tokens.mono}`;
        let lastLabelRightX = -Infinity;
        const maxRightX = padL + plotW - 2;
        for (const ev of state.lockedPolicy.events) {
          const ex = padL + (ev.triggerSec / dur) * plotW;
          const color = ev.type === "barge-in" ? tokens.bad : tokens.good;
          ctx.strokeStyle = color;
          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.moveTo(ex, botTop + 14);
          ctx.lineTo(ex, cssH - padB);
          ctx.stroke();

          const label = ev.type === "barge-in" ? "BARGE-IN" : "BACKCHANNEL";
          const labelW = ctx.measureText(label).width;
          let drawX = ex + 4;
          let align = "left";
          let labelLeft = drawX;
          let labelRight = drawX + labelW;
          if (labelRight > maxRightX) {
            drawX = ex - 4;
            align = "right";
            labelRight = drawX;
            labelLeft = drawX - labelW;
          }
          if (labelLeft >= Math.max(padL + 2, lastLabelRightX + 6) && labelRight <= maxRightX) {
            ctx.fillStyle = color;
            ctx.textAlign = align;
            ctx.fillText(label, drawX, cssH - padB - 4);
            lastLabelRightX = labelRight;
          }
        }
      }
    } else if (state.viewMode === "spectrogram") {
      // Real STFT A/B Spectrogram (top = Room Mix, bottom = Locked Voice)
      const halfH = Math.floor(plotH * 0.47);
      const botTop = padT + Math.floor(plotH * 0.53);

      const drawSpec = (spec, yTop, h, tintColor) => {
        if (!spec) return;
        const { data, cols, bins } = spec;
        const cw = plotW / cols;
        const bh = h / bins;
        for (let c = 0; c < cols; c++) {
          for (let b = 0; b < bins; b++) {
            const v = data[c * bins + b];
            if (v < 0.08) continue;
            ctx.fillStyle = tintColor;
            ctx.globalAlpha = clamp(v * 0.92, 0.06, 0.95);
            const x = padL + c * cw;
            const y = yTop + h - (b + 1) * bh;
            ctx.fillRect(x, y, Math.ceil(cw), Math.ceil(bh));
          }
        }
        ctx.globalAlpha = 1;
      };

      ctx.font = `600 10px ${tokens.mono}`;
      ctx.textAlign = "left";
      ctx.fillStyle = tokens.muted;
      ctx.fillText("STFT A · ROOM MIX (0–6.8 kHz)", padL + 4, padT - 6);
      drawSpec(state.mixSpec, padT, halfH, tokens.muted);

      ctx.fillStyle = state.lockedSpec ? tokens.accent : tokens.muted;
      ctx.fillText(
        state.lockedSpec
          ? "STFT B · LOCKED VOICE (BYSTANDER HARMONICS STRIPPED)"
          : "STFT B · AWAITING VOXLOCK ISOLATION",
        padL + 4,
        botTop - 4,
      );
      if (state.lockedSpec) {
        drawSpec(state.lockedSpec, botTop, halfH, tokens.accent);
      } else {
        ctx.fillStyle = tokens.bgSub;
        ctx.fillRect(padL, botTop, plotW, halfH);
      }
    } else {
      // Turn Timeline: Pipecat Room Mix p(Floor) vs Locked Voice p(Floor) & p(Backchannel)
      ctx.font = `600 10px ${tokens.mono}`;
      ctx.textAlign = "left";
      ctx.fillStyle = tokens.muted;
      ctx.fillText(
        `PIPECAT TURN-TAKING · FLOOR GATE ${(state.floorThreshold * 100).toFixed(0)}% (20 ms FRAMES)`,
        padL + 4,
        padT - 6,
      );

      // Threshold horizontal rule
      const yThresh = padT + (1 - state.floorThreshold) * plotH;
      ctx.strokeStyle = tokens.warn;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(padL, yThresh);
      ctx.lineTo(padL + plotW, yThresh);
      ctx.stroke();

      ctx.fillStyle = tokens.warn;
      ctx.font = `600 9px ${tokens.mono}`;
      ctx.textAlign = "right";
      ctx.fillText(`GATE ${state.floorThreshold.toFixed(2)}`, padL + plotW - 4, yThresh - 4);

      const plotCurve = (frames, getter, color, width, alpha = 1) => {
        if (!frames || frames.length < 2) return;
        ctx.strokeStyle = color;
        ctx.lineWidth = width;
        ctx.globalAlpha = alpha;
        ctx.beginPath();
        for (let i = 0; i < frames.length; i++) {
          const x = padL + (frames[i].t / dur) * plotW;
          const y = padT + (1 - clamp(getter(frames[i]), 0, 1)) * plotH;
          if (i === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.stroke();
        ctx.globalAlpha = 1;
      };

      if (state.mixTurnFrames && state.lockedTurnFrames) {
        // Room Mix floor-take probability (muted/bad reference showing false barge-ins)
        plotCurve(state.mixTurnFrames, (f) => (f.vad >= 0.5 ? f.pFloor : 0), tokens.muted, 1.5, 0.72);
        // Locked Voice p(Backchannel) (green)
        plotCurve(state.lockedTurnFrames, (f) => (f.vad >= 0.5 ? f.pBackchannel : 0), tokens.good, 2, 0.95);
        // Locked Voice p(Floor) (bad/red)
        plotCurve(state.lockedTurnFrames, (f) => (f.vad >= 0.5 ? f.pFloor : 0), tokens.bad, 2.2, 0.95);
      } else {
        ctx.fillStyle = tokens.muted;
        ctx.font = `12px ${tokens.mono}`;
        ctx.textAlign = "center";
        ctx.fillText("Click Lock Voice to compute 20 ms Pipecat curves", padL + plotW / 2, padT + plotH / 2);
      }
    }

    // Playhead cursor
    if (dur > 0) {
      const px = padL + clamp(state.playheadSec / dur, 0, 1) * plotW;
      ctx.strokeStyle = tokens.ink;
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.moveTo(px, padT);
      ctx.lineTo(px, cssH - padB);
      ctx.stroke();
    }
  }

  function updateLegend() {
    const items =
      state.viewMode === "turn"
        ? [
          { cls: "is-mix", label: "Room p(Floor)" },
          { cls: "is-barge", label: "Locked p(Floor)" },
          { cls: "is-bc", label: "Locked p(BC)" },
        ]
        : [
          { cls: "is-mix", label: "Room Mix" },
          { cls: "is-locked", label: "Locked Voice" },
          { cls: "is-barge", label: "Barge-In" },
        ];
    const frag = doc.createDocumentFragment();
    for (const it of items) {
      const wrap = doc.createElement("span");
      wrap.className = "vl-legend-item";
      const sw = doc.createElement("span");
      sw.className = `vl-swatch ${it.cls}`;
      sw.setAttribute("aria-hidden", "true");
      wrap.append(sw, doc.createTextNode(it.label));
      frag.append(wrap);
    }
    scopeLegend.replaceChildren(frag);
  }

  // ── UI Synchronization ──────────────────────────────────────────────────────

  function syncUi() {
    const hasMix = Boolean(state.roomMix && state.roomMix.length > 0);
    const hasLocked = Boolean(state.lockedVoice && state.lockedVoice.length > 0);
    const allReady = state.ready.voxlock && state.ready.backchannel && state.ready.gtcrn;
    const dur = hasMix ? state.roomMix.length / SAMPLE_RATE : 0;

    runLockBtn.disabled = state.busy || !hasMix || state.recording;
    runLockBtn.textContent = state.busy
      ? "Isolating Voice…"
      : allReady
      ? "Lock Target Voice"
      : `Download & Lock Voice (~${FULL_PACK_SIZE_MB.toFixed(1)} MB)`;

    playBtn.disabled = !hasMix || state.recording;
    playBtn.textContent = state.playHandle && state.playHandle.mode === "mix" ? "Pause" : "Play Blend";
    playBtn.setAttribute("aria-pressed", state.playHandle && state.playHandle.mode === "mix" ? "true" : "false");
    stopBtn.disabled = !state.playHandle;
    loopBtn.setAttribute("aria-pressed", state.loopPlayback ? "true" : "false");
    auditionEnrollBtn.disabled = !state.enrollClip || state.recording;
    auditionEnrollBtn.setAttribute(
      "aria-pressed",
      state.playHandle && state.playHandle.mode === "enroll" ? "true" : "false",
    );
    polishSwitchBtn.setAttribute("aria-checked", state.polishEnabled ? "true" : "false");
    polishSwitchBtn.textContent = state.polishEnabled ? "GTCRN Polish: On" : "GTCRN Polish: Off";

    exportWavBtn.disabled = !hasLocked;
    exportJsonBtn.disabled = !hasLocked;
    swapTargetBtn.disabled = state.busy || !state.rawFixtures.speakerA || !state.rawFixtures.speakerB;
    recordMicBtn.disabled = state.busy;
    recordMicBtn.setAttribute("aria-pressed", state.recording ? "true" : "false");
    recordMicBtn.textContent = state.recording ? "Stop Mic" : "Record 5s Mic";

    const blendPct = Math.round(state.blend * 100);
    blendRange.value = String(blendPct);
    blendOut.textContent = hasLocked
      ? blendPct === 0
        ? "0% · Room Mix"
        : blendPct === 100
        ? "100% · Locked Voice"
        : `${blendPct}% Locked`
      : "Room Mix (Lock to blend)";
    for (const btn of blendSnapGroup.querySelectorAll("button[data-blend]")) {
      btn.setAttribute("aria-pressed", Number(btn.dataset.blend) === blendPct ? "true" : "false");
    }

    for (const btn of viewModeGroup.querySelectorAll("button[data-view]")) {
      btn.setAttribute("aria-pressed", btn.dataset.view === state.viewMode ? "true" : "false");
    }

    timeReadout.textContent = `${formatTimeSec(state.playheadSec)} / ${formatTimeSec(dur)}`;
    scopeCanvas.setAttribute("aria-valuemax", String(+dur.toFixed(2)));
    scopeCanvas.setAttribute("aria-valuenow", String(+state.playheadSec.toFixed(2)));
    scopeCanvas.setAttribute("aria-valuetext", `${formatTimeSec(state.playheadSec)} of ${formatTimeSec(dur)}`);

    scopeModeReadout.textContent =
      state.viewMode === "waveform"
        ? "Dual-Trace Oscilloscope · 16 kHz Mono"
        : state.viewMode === "spectrogram"
        ? "A/B STFT Spectrogram · 256-pt Radix-2 FFT"
        : "Pipecat Turn-Taking Curves · 20 ms Resolution";

    scopeSignalReadout.textContent = hasLocked
      ? `${state.targetLabel} · ${state.isolationMetrics?.bystanderCutDb != null ? `${state.isolationMetrics.bystanderCutDb >= 0 ? "-" : "+"}${Math.abs(state.isolationMetrics.bystanderCutDb).toFixed(1)} dB bystander` : "Isolated"}`
      : `${state.sourceLabel} · ${dur.toFixed(1)}s loaded`;

    // Acoustic Metrics
    if (state.isolationMetrics) {
      const m = state.isolationMetrics;
      metricCutVal.textContent = m.bystanderCutDb != null ? `${m.bystanderCutDb.toFixed(1)} dB` : "—";
      metricCorrVal.textContent = m.targetCorr != null ? `${m.targetCorr.toFixed(3)}` : `${m.lockedDb} dBFS`;
    } else {
      metricCutVal.textContent = "Awaiting lock";
      metricCorrVal.textContent = "—";
    }
    if (state.mixPolicy && state.lockedPolicy) {
      if (state.mixPolicy.bystanderBargeSec > 0.05) {
        const cutPct = Math.round(
          (Math.max(0, state.mixPolicy.bystanderBargeSec - state.lockedPolicy.bystanderBargeSec) /
            state.mixPolicy.bystanderBargeSec) *
            100,
        );
        metricSavedVal.textContent = `${cutPct}% cut (${state.mixPolicy.bystanderBargeSec.toFixed(1)}s → ${state.lockedPolicy.bystanderBargeSec.toFixed(1)}s)`;
      } else {
        metricSavedVal.textContent = `${state.mixPolicy.bargeInSec.toFixed(1)}s → ${state.lockedPolicy.bargeInSec.toFixed(1)}s`;
      }
    } else {
      metricSavedVal.textContent = "—";
    }
    if (state.polishedVoice) {
      metricPolishVal.textContent = state.polishEnabled
        ? `On · ${state.timings.gtcrnMs} ms`
        : "Bypassed (VoxLock raw)";
    } else {
      metricPolishVal.textContent = state.polishEnabled ? "Armed (0.54 MB)" : "Off";
    }

    // Engine Diagnostics
    diagVoxlock.textContent = state.timings.chunkMs
      ? `Enroll ${state.timings.enrollMs} ms · Chunk ${state.timings.chunkMs} ms (${state.timings.rtf}× RTF)`
      : state.ready.voxlock
      ? `Ready (${VOXLOCK_SIZE_MB} MB fp16)`
      : "Not loaded";
    diagBackchannel.textContent = state.timings.backchannelLockedMs
      ? `${state.timings.backchannelLockedMs} ms (${state.timings.avgChunkMs} ms/40ms)`
      : state.ready.backchannel
      ? `Ready (${BACKCHANNEL_SIZE_MB} MB fp32)`
      : "Not loaded";
    diagGtcrn.textContent = state.timings.gtcrnMs
      ? `${state.timings.gtcrnMs} ms · 512-pt STFT`
      : state.ready.gtcrn
      ? `Ready (${GTCRN_SIZE_MB} MB fp32)`
      : "Not loaded";
    diagIntegrity.textContent = `${state.timings.nanCount} NaN · 16 kHz mono`;

    // Sync accessible canvas fallback text (expose-canvas-content-to-browser-features)
    scopeFallbackDesc.textContent = hasLocked
      ? `Voice Lock Booth oscilloscope for ${state.sourceLabel}: ${state.targetLabel} isolated with ${
        state.isolationMetrics?.bystanderCutDb != null ? `${state.isolationMetrics.bystanderCutDb} dB bystander suppression` : "target voice lock"
      }, Room Mix verdict "${state.mixPolicy?.verdictLabel || "pending"}", Locked Voice verdict "${state.lockedPolicy?.verdictLabel || "pending"}".`
      : `Voice Lock Booth oscilloscope displaying ${state.sourceLabel} (${dur.toFixed(1)}s 16 kHz mono room mix) awaiting VoxLock speaker isolation.`;

    renderEnrollmentMeter();
    renderTurnPanel();
    updateLegend();
    paintCanvas();
  }

  function renderScenarioButtons() {
    const frag = doc.createDocumentFragment();
    for (const sc of BOOTH_SCENARIOS) {
      const btn = doc.createElement("button");
      btn.type = "button";
      btn.className = "vl-scenario-btn";
      btn.dataset.scenario = sc.id;
      btn.setAttribute("aria-pressed", state.scenarioId === sc.id ? "true" : "false");

      const strong = doc.createElement("strong");
      strong.textContent = sc.label;
      const sub = doc.createElement("span");
      sub.textContent = sc.subtitle;
      btn.append(strong, sub);

      btn.addEventListener("click", () => {
        applyScenario(sc.id);
      });
      frag.append(btn);
    }
    scenarioStrip.replaceChildren(frag);
  }

  // ── Web Audio Dual-Gain Real-Time Crossfade Playback ────────────────────────

  function ensureAudioContext() {
    if (!state.audioCtx) {
      const AC = window.AudioContext || window.webkitAudioContext;
      state.audioCtx = new AC({ sampleRate: SAMPLE_RATE });
    }
    return state.audioCtx;
  }

  function stopPlayback({ resetHead = false } = {}) {
    if (state.rafId) {
      cancelAnimationFrame(state.rafId);
      state.rafId = 0;
    }
    if (state.playHandle) {
      const h = state.playHandle;
      state.playHandle = null;
      try {
        h.srcMix?.stop();
      } catch { /* ignore */ }
      try {
        h.srcLock?.stop();
      } catch { /* ignore */ }
      try {
        h.srcMix?.disconnect();
        h.srcLock?.disconnect();
        h.gainMix?.disconnect();
        h.gainLock?.disconnect();
      } catch { /* ignore */ }
    }
    if (resetHead) state.playheadSec = 0;
    syncUi();
  }

  function updateLiveCrossfadeGains() {
    if (!state.playHandle || state.playHandle.mode !== "mix") return;
    const ctx = state.audioCtx;
    if (!ctx) return;
    const now = ctx.currentTime;
    const hasLocked = Boolean(activeIsolatedPcm());
    const alpha = hasLocked ? clamp(state.blend, 0, 1) : 0;
    state.playHandle.gainMix.gain.setTargetAtTime(1 - alpha, now, 0.015);
    if (state.playHandle.gainLock) {
      state.playHandle.gainLock.gain.setTargetAtTime(alpha, now, 0.015);
    }
  }

  async function startPlayback(mode = "mix") {
    const pcmA = mode === "enroll" ? state.enrollClip : state.roomMix;
    if (!pcmA || pcmA.length === 0) return;

    if (state.playHandle && state.playHandle.mode === mode) {
      stopPlayback({ resetHead: false });
      return;
    }
    stopPlayback({ resetHead: false });

    const ctx = ensureAudioContext();
    if (ctx.state === "suspended") await ctx.resume();

    const durationSec = pcmA.length / SAMPLE_RATE;
    const offsetSec = mode === "enroll" ? 0 : state.playheadSec >= durationSec - 0.05 ? 0 : state.playheadSec;

    const bufA = ctx.createBuffer(1, pcmA.length, SAMPLE_RATE);
    bufA.copyToChannel(pcmA, 0);
    const srcMix = ctx.createBufferSource();
    srcMix.buffer = bufA;
    srcMix.loop = mode === "mix" && state.loopPlayback;

    const gainMix = ctx.createGain();
    let srcLock = null;
    let gainLock = null;

    const isoPcm = mode === "mix" ? activeIsolatedPcm() : null;
    if (isoPcm && isoPcm.length > 0) {
      const bufB = ctx.createBuffer(1, isoPcm.length, SAMPLE_RATE);
      bufB.copyToChannel(isoPcm, 0);
      srcLock = ctx.createBufferSource();
      srcLock.buffer = bufB;
      srcLock.loop = state.loopPlayback;
      gainLock = ctx.createGain();

      const alpha = clamp(state.blend, 0, 1);
      gainMix.gain.value = 1 - alpha;
      gainLock.gain.value = alpha;
      srcLock.connect(gainLock).connect(ctx.destination);
    } else {
      gainMix.gain.value = 1;
    }

    srcMix.connect(gainMix).connect(ctx.destination);

    const startTime = ctx.currentTime;
    const handle = { mode, startTime, offsetSec, durationSec, srcMix, srcLock, gainMix, gainLock };
    state.playHandle = handle;

    srcMix.addEventListener("ended", () => {
      if (state.playHandle === handle && !srcMix.loop) {
        state.playheadSec = 0;
        stopPlayback({ resetHead: true });
      }
    });

    srcMix.start(startTime, offsetSec);
    if (srcLock) srcLock.start(startTime, offsetSec);

    const tick = () => {
      if (state.playHandle !== handle) return;
      const elapsed = ctx.currentTime - handle.startTime;
      if (mode === "mix") {
        const raw = handle.offsetSec + elapsed;
        state.playheadSec = handle.srcMix.loop ? raw % handle.durationSec : Math.min(raw, handle.durationSec);
      }
      timeReadout.textContent = `${formatTimeSec(state.playheadSec)} / ${formatTimeSec(handle.durationSec)}`;
      paintCanvas();
      renderTurnPanel();
      state.rafId = requestAnimationFrame(tick);
    };
    syncUi();
    state.rafId = requestAnimationFrame(tick);
  }

  // ── Scenario & Custom Audio Loading ─────────────────────────────────────────

  function clearInferenceOutputs() {
    state.lockedVoice = null;
    state.polishedVoice = null;
    state.lockedEnv = null;
    state.lockedSpec = null;
    state.mixTurnFrames = null;
    state.lockedTurnFrames = null;
    state.mixPolicy = null;
    state.lockedPolicy = null;
    state.isolationMetrics = null;
    state.gtcrnDeltaDb = null;
    state.timings.enrollMs = 0;
    state.timings.chunkMs = 0;
    state.timings.rtf = 0;
    state.timings.backchannelMixMs = 0;
    state.timings.backchannelLockedMs = 0;
    state.timings.gtcrnMs = 0;
    state.timings.voiceShapes = null;
  }

  function applyScenario(scenarioId, targetOverride = null) {
    if (!state.rawFixtures.speakerA || !state.rawFixtures.speakerB) return;
    stopPlayback({ resetHead: true });
    state.epoch += 1;
    clearInferenceOutputs();

    const built = buildScenarioAudio(
      scenarioId,
      state.rawFixtures.speakerA,
      state.rawFixtures.speakerB,
      targetOverride,
    );
    state.scenarioId = built.scenario.id;
    state.targetKey = built.targetKey;
    state.targetLabel = built.targetLabel;
    state.sourceLabel = built.scenario.label;
    state.enrollClip = built.enrollClip;
    state.enrollFit = fitVoxLockEnrollment(built.enrollClip);
    state.roomMix = built.roomMix;
    state.targetTrack = built.targetTrack;
    state.bystanderOnlyRanges = built.bystanderOnlyRanges;
    state.agentSpeaking = built.scenario.agentSpeaking;
    agentSpeakingCheck.checked = state.agentSpeaking;

    state.mixEnv = computeWaveformEnvelope(state.roomMix, 320);
    state.mixSpec = computeSpectrogram(state.roomMix);

    sourceCredit.textContent = `${built.scenario.description} Audio sources: ${LEDGERED_AUDIO_CLIPS.speakerA.attribution} + ${LEDGERED_AUDIO_CLIPS.speakerB.attribution}.`;
    renderScenarioButtons();
    setStatus(
      `${built.scenario.label} ready (${built.durationSec.toFixed(1)}s room mix + ${state.enrollFit.durationSec.toFixed(1)}s voiceprint). Press ${
        state.ready.voxlock && state.ready.backchannel ? "Lock Target Voice" : "Download & Lock Voice"
      } to isolate ${built.targetLabel}.`,
    );
    syncUi();
  }

  async function loadInitialFixtures() {
    try {
      const [bufA, bufB] = await Promise.all([
        fetch(LEDGERED_AUDIO_CLIPS.speakerA.path).then((r) => {
          if (!r.ok) throw new Error(`Clip A HTTP ${r.status}`);
          return r.arrayBuffer();
        }),
        fetch(LEDGERED_AUDIO_CLIPS.speakerB.path).then((r) => {
          if (!r.ok) throw new Error(`Clip B HTTP ${r.status}`);
          return r.arrayBuffer();
        }),
      ]);
      state.rawFixtures.speakerA = parseWavBuffer(bufA).pcm;
      state.rawFixtures.speakerB = parseWavBuffer(bufB).pcm;
      applyScenario(BOOTH_SCENARIOS[0].id);
    } catch (err) {
      setStatus(`Failed to load starter audio clips: ${err?.message || err}`, "err");
    }
  }

  async function decodeUploadedAudioFile(file) {
    if (!file) throw new Error("No audio file selected.");
    if (file.size > MAX_UPLOAD_BYTES) {
      throw new Error(`Audio file exceeds 32 MB limit (${(file.size / 1e6).toFixed(1)} MB).`);
    }
    const ab = await file.arrayBuffer();
    // Fast native path for standard RIFF WAV; Web Audio fallback for MP3/M4A/OGG/FLAC/WebM
    try {
      const parsed = parseWavBuffer(ab);
      return parsed.pcm.slice(0, MAX_DURATION_SEC * SAMPLE_RATE);
    } catch {
      const ctx = ensureAudioContext();
      const decoded = await ctx.decodeAudioData(ab.slice(0));
      const ch0 = decoded.getChannelData(0);
      let mono = ch0;
      if (decoded.numberOfChannels > 1) {
        mono = new Float32Array(decoded.length);
        for (let c = 0; c < decoded.numberOfChannels; c++) {
          const ch = decoded.getChannelData(c);
          for (let i = 0; i < decoded.length; i++) mono[i] += ch[i] / decoded.numberOfChannels;
        }
      }
      return resampleTo16k(mono, decoded.sampleRate).slice(0, MAX_DURATION_SEC * SAMPLE_RATE);
    }
  }

  async function handleCustomRoomFile(file) {
    try {
      stopPlayback({ resetHead: true });
      setStatus(`Decoding ${file.name} to 16 kHz mono…`);
      const pcm = await decodeUploadedAudioFile(file);
      if (pcm.length < 1600) throw new Error("Audio clip is too short (< 0.1 s).");
      state.epoch += 1;
      clearInferenceOutputs();
      state.roomMix = pcm;
      state.targetTrack = null;
      state.bystanderOnlyRanges = [];
      state.sourceLabel = file.name;
      state.mixEnv = computeWaveformEnvelope(pcm, 320);
      state.mixSpec = computeSpectrogram(pcm);
      sourceCredit.textContent = `Custom room audio: ${file.name} (${(pcm.length / SAMPLE_RATE).toFixed(2)}s @ 16 kHz mono, 100% local).`;
      setStatus(`Loaded ${file.name} (${(pcm.length / SAMPLE_RATE).toFixed(1)}s). Click Lock Target Voice to isolate.`, "ok");
      syncUi();
    } catch (err) {
      setStatus(`Could not load audio file: ${err?.message || err}`, "err");
    }
  }

  async function handleCustomEnrollFile(file) {
    try {
      stopPlayback({ resetHead: false });
      setStatus(`Decoding voiceprint ${file.name}…`);
      const pcm = await decodeUploadedAudioFile(file);
      if (pcm.length < 8000) throw new Error("Voiceprint sample must be at least 0.5 s long (3–5 s recommended).");
      state.epoch += 1;
      clearInferenceOutputs();
      state.enrollClip = pcm.slice(0, ENROLL_CAPTURE_SAMPLES);
      state.enrollFit = fitVoxLockEnrollment(state.enrollClip);
      state.targetLabel = `Custom (${file.name})`;
      setStatus(
        `Enrolled ${state.enrollFit.durationSec.toFixed(1)}s voiceprint from ${file.name}. Press Lock Target Voice to isolate.`,
        "ok",
      );
      syncUi();
    } catch (err) {
      setStatus(`Could not load voiceprint clip: ${err?.message || err}`, "err");
    }
  }

  // ── Live 5-Second Microphone Enrollment Capture ─────────────────────────────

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
      } catch { /* ignore */ }
    }
    if (state.micStream) {
      for (const track of state.micStream.getTracks()) track.stop();
      state.micStream = null;
    }
    state.recording = false;
    syncUi();
  }

  async function toggleMicEnrollment() {
    if (state.recording) {
      stopMicCapture();
      return;
    }
    if (!navigator.mediaDevices || typeof navigator.mediaDevices.getUserMedia !== "function") {
      setStatus("Microphone capture is not available in this browser context. Upload a 3–5s clip instead.", "err");
      return;
    }
    stopPlayback({ resetHead: false });
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false },
      });
      state.micStream = stream;
      state.recording = true;
      state.micStartMs = performance.now();

      const ctx = ensureAudioContext();
      if (ctx.state === "suspended") await ctx.resume();
      const src = ctx.createMediaStreamSource(stream);
      const analyser = ctx.createAnalyser();
      analyser.fftSize = 512;
      src.connect(analyser);
      state.micAnalyser = analyser;
      const timeBuf = new Float32Array(analyser.fftSize);

      const chunks = [];
      const recorder = new MediaRecorder(stream);
      state.micRecorder = recorder;
      recorder.addEventListener("dataavailable", (e) => {
        if (e.data && e.data.size > 0) chunks.push(e.data);
      });
      recorder.addEventListener("stop", async () => {
        try {
          src.disconnect();
        } catch { /* ignore */ }
        if (chunks.length === 0) return;
        try {
          const blob = new Blob(chunks, { type: recorder.mimeType || "audio/webm" });
          const ab = await blob.arrayBuffer();
          const decoded = await ctx.decodeAudioData(ab);
          const mono16k = resampleTo16k(decoded.getChannelData(0), decoded.sampleRate).slice(
            0,
            ENROLL_CAPTURE_SAMPLES,
          );
          if (mono16k.length < 8000) {
            setStatus("Recording too short — speak for 3–5 seconds to lock your voiceprint.", "err");
            return;
          }
          state.epoch += 1;
          clearInferenceOutputs();
          state.enrollClip = mono16k;
          state.enrollFit = fitVoxLockEnrollment(mono16k);
          state.targetLabel = "Live Mic Voiceprint";
          setStatus(
            `Captured ${state.enrollFit.durationSec.toFixed(1)}s live microphone voiceprint (${state.enrollFit.rmsDb} dBFS). Press Lock Target Voice.`,
            "ok",
          );
          syncUi();
        } catch (err) {
          setStatus(`Could not decode mic recording: ${err?.message || err}`, "err");
        }
      });

      recorder.start(100);
      setStatus("Recording 5.0s target voiceprint from microphone… speak clearly now.");
      syncUi();

      const animateMeter = () => {
        if (!state.recording) return;
        analyser.getFloatTimeDomainData(timeBuf);
        state.micLiveLevelDb = clamp(rmsDb(timeBuf), -60, 0);
        renderEnrollmentMeter();
        state.micAnimId = requestAnimationFrame(animateMeter);
      };
      state.micAnimId = requestAnimationFrame(animateMeter);

      state.micTimerId = setTimeout(() => {
        stopMicCapture();
      }, Math.round(ENROLL_CAPTURE_SEC * 1000));
    } catch (err) {
      stopMicCapture();
      setStatus(`Microphone permission denied or unavailable: ${err?.message || err}`, "err");
    }
  }

  // ── Shared Model Loaders & Model Pack (lib/model-loader.js, literal modelIds) ─

  const voxlockLoader = createModelLoader({
    mount: loaderVoxlockMount,
    group: false,
    label: "Stage 1 · VoxLock v2 fp16 Target-Speaker Isolator",
    model: {
      modelId: "arbazsiddiqui/voxlock",
      runtime: "onnxruntime-web",
      dtype: "fp16",
      sizeMB: VOXLOCK_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => voxlockClient.load(onProgress),
    onReady: () => {
      state.ready.voxlock = true;
      syncUi();
    },
    onError: (err) => {
      state.ready.voxlock = false;
      setStatus(`VoxLock load error: ${String(err?.message || err)}`, "err");
      syncUi();
    },
    dispose: () => voxlockClient.dispose("VoxLock released from memory"),
    onDispose: () => {
      state.ready.voxlock = false;
      syncUi();
    },
  });

  const backchannelLoader = createModelLoader({
    mount: loaderBackchannelMount,
    group: false,
    label: "Stage 2 · Pipecat Backchannel & Barge-In Detector",
    model: {
      modelId: "pipecat-ai/backchannel-detector",
      runtime: "onnxruntime-web",
      dtype: "fp32",
      sizeMB: BACKCHANNEL_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => backchannelClient.load(onProgress),
    onReady: () => {
      state.ready.backchannel = true;
      syncUi();
    },
    onError: (err) => {
      state.ready.backchannel = false;
      setStatus(`Backchannel detector load error: ${String(err?.message || err)}`, "err");
      syncUi();
    },
    dispose: () => backchannelClient.dispose("Backchannel detector released from memory"),
    onDispose: () => {
      state.ready.backchannel = false;
      syncUi();
    },
  });

  const gtcrnLoader = createModelLoader({
    mount: loaderGtcrnMount,
    group: false,
    label: "Stage 3 · GTCRN Speech Denoiser Polish",
    model: {
      modelId: "bitsydarel/gtcrn-onnx",
      runtime: "onnxruntime-web",
      dtype: "fp32",
      sizeMB: GTCRN_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => gtcrnClient.load(onProgress),
    onReady: () => {
      state.ready.gtcrn = true;
      syncUi();
    },
    onError: (err) => {
      state.ready.gtcrn = false;
      setStatus(`GTCRN load error: ${String(err?.message || err)}`, "err");
      syncUi();
    },
    dispose: () => gtcrnClient.dispose("GTCRN denoiser released from memory"),
    onDispose: () => {
      state.ready.gtcrn = false;
      syncUi();
    },
  });

  const modelPack =
    packMount && typeof createModelPack === "function"
      ? createModelPack({
        mount: packMount,
        loaders: [voxlockLoader, backchannelLoader, gtcrnLoader],
        title: `Voice Lock Booth Engine (~${FULL_PACK_SIZE_MB.toFixed(1)} MB CPU WASM · 3 Models)`,
        description:
          "Cached privately in your browser for VoxLock v2 fp16 speaker isolation, Pipecat Backchannel & Barge-In detection, and GTCRN speech polish.",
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

  // ── Full 3-Stage Chained Neural Pipeline ────────────────────────────────────

  async function ensurePackReady() {
    if (state.ready.voxlock && state.ready.backchannel && state.ready.gtcrn) return true;
    if (!modelPack) return false;
    setStatus(
      `Downloading & initializing 3 local CPU WASM models (~${FULL_PACK_SIZE_MB.toFixed(1)} MB)…`,
    );
    setProgress(5);
    await waitUntilNotChecking(modelPack);
    if (state.ready.voxlock && state.ready.backchannel && state.ready.gtcrn) return true;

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
    return state.ready.voxlock && state.ready.backchannel && state.ready.gtcrn;
  }

  async function runFullLockPipeline() {
    if (state.busy || !state.roomMix || !state.enrollFit) return;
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

      // Stage 1: VoxLock v2 fp16 target-speaker voice isolation
      setStatus(`Step 1/3 · Enrolling ${state.targetLabel} & isolating target voice (VoxLock v2 fp16)…`);
      setProgress(15);
      voxlockClient.onInferenceProgress = (p) => {
        if (myEpoch === state.epoch && Number.isFinite(p?.progress)) {
          setProgress(15 + p.progress * 0.52);
        }
      };

      const mixCopy = state.roomMix.slice();
      const enrollCopy = state.enrollFit.enroll3s.slice();
      const vlRes = await voxlockClient.request(
        { type: "isolate", mix: mixCopy, enroll3s: enrollCopy },
        [mixCopy.buffer, enrollCopy.buffer],
      );
      if (myEpoch !== state.epoch) return;

      state.lockedVoice = vlRes.isolated;
      state.timings.enrollMs = vlRes.enrollMs;
      state.timings.chunkMs = vlRes.chunkMs;
      state.timings.rtf = vlRes.rtf;
      state.timings.voiceShapes = vlRes.voiceShapes;
      state.timings.nanCount = vlRes.nans || 0;

      await yieldToMain();
      if (myEpoch !== state.epoch) return;

      // Stage 3: GTCRN Speech Denoiser polish on isolated voice (0.54 MB)
      setStatus("Step 2/3 · Applying Stage 3 GTCRN broadcast room-tone polish (0.54 MB)…");
      setProgress(72);
      const gtcrnInput = state.lockedVoice.slice();
      const gtRes = await gtcrnClient.request(
        { type: "run", noisy: gtcrnInput },
        [gtcrnInput.buffer],
      );
      if (myEpoch !== state.epoch) return;

      state.polishedVoice = gtRes.enhanced;
      state.timings.gtcrnMs = gtRes.ms || 0;

      // Refresh visualizers off active isolated output
      const finalIso = activeIsolatedPcm();
      state.lockedEnv = computeWaveformEnvelope(finalIso, 320);
      state.lockedSpec = computeSpectrogram(finalIso);
      state.isolationMetrics = measureIsolationMetrics(state.roomMix, finalIso, {
        targetTrack: state.targetTrack,
        bystanderOnlyRanges: state.bystanderOnlyRanges,
      });

      await yieldToMain();
      if (myEpoch !== state.epoch) return;

      // Stage 2: Pipecat Backchannel & Barge-In Detector on BOTH Room Mix and Locked Voice
      setStatus("Step 3/3 · Auditing Room Mix vs Locked Voice with Pipecat Backchannel Detector…");
      setProgress(86);

      const mixAuditPcm = state.roomMix.slice();
      const bcMixRes = await backchannelClient.request(
        { type: "analyze", pcm: mixAuditPcm, agentSpeaking: state.agentSpeaking },
        [mixAuditPcm.buffer],
      );
      if (myEpoch !== state.epoch) return;

      const lockAuditPcm = finalIso.slice();
      const bcLockRes = await backchannelClient.request(
        { type: "analyze", pcm: lockAuditPcm, agentSpeaking: state.agentSpeaking },
        [lockAuditPcm.buffer],
      );
      if (myEpoch !== state.epoch) return;

      state.mixTurnFrames = bcMixRes.frames;
      state.lockedTurnFrames = bcLockRes.frames;
      state.timings.backchannelMixMs = bcMixRes.totalMs;
      state.timings.backchannelLockedMs = bcLockRes.totalMs;
      state.timings.avgChunkMs = bcLockRes.avgChunkMs;
      state.timings.nanCount += (bcMixRes.nans || 0) + (bcLockRes.nans || 0);

      recomputeTurnPolicies();
      setProgress(null);

      const cutText =
        state.isolationMetrics.bystanderCutDb != null
          ? `${state.isolationMetrics.bystanderCutDb.toFixed(1)} dB bystander suppression`
          : "target voice isolated";
      setStatus(
        `Locked onto ${state.targetLabel} (${cutText}, ${state.timings.enrollMs} ms enroll + ${state.timings.chunkMs} ms isolate, ${state.timings.nanCount} NaN). Drag the crossfader or press Play Blend.`,
        "ok",
      );
    } catch (err) {
      setProgress(null);
      if (!isDisposedError(err)) {
        setStatus(`Voice lock pipeline failed: ${err?.message || err}`, "err");
      }
    } finally {
      state.busy = false;
      syncUi();
    }
  }

  async function reauditTurnTakingOnly() {
    if (state.busy || !state.ready.backchannel || !state.roomMix || !state.lockedVoice) return;
    const myEpoch = state.epoch;
    try {
      const mixPcm = state.roomMix.slice();
      const isoPcm = activeIsolatedPcm().slice();
      const [rMix, rLock] = await Promise.all([
        backchannelClient.request({ type: "analyze", pcm: mixPcm, agentSpeaking: state.agentSpeaking }, [mixPcm.buffer]),
        backchannelClient.request({ type: "analyze", pcm: isoPcm, agentSpeaking: state.agentSpeaking }, [isoPcm.buffer]),
      ]);
      if (myEpoch !== state.epoch) return;
      state.mixTurnFrames = rMix.frames;
      state.lockedTurnFrames = rLock.frames;
      state.timings.backchannelMixMs = rMix.totalMs;
      state.timings.backchannelLockedMs = rLock.totalMs;
      recomputeTurnPolicies();
      syncUi();
    } catch (err) {
      if (!isDisposedError(err)) setStatus(`Backchannel re-audit failed: ${err?.message || err}`, "err");
    }
  }

  // ── Exports (.WAV & .JSON) ──────────────────────────────────────────────────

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

  function exportLockedWav() {
    const iso = activeIsolatedPcm();
    if (!state.roomMix || !iso) return;
    const outPcm = blendSignals(state.roomMix, iso, state.blend);
    const wavBytes = encodeWav16BitMono(outPcm, SAMPLE_RATE);
    const pct = Math.round(state.blend * 100);
    const fname = `voice-lock-${state.scenarioId}-${pct}pct.wav`;
    triggerBlobDownload(new Blob([wavBytes], { type: "audio/wav" }), fname);
    setStatus(`Exported ${fname} (${(wavBytes.byteLength / 1024).toFixed(1)} KB, 16 kHz mono WAV).`, "ok");
  }

  function buildReportString() {
    return buildSessionTelemetryJson({
      scenarioId: state.scenarioId,
      targetLabel: state.targetLabel,
      blend: state.blend,
      polishEnabled: state.polishEnabled,
      agentSpeaking: state.agentSpeaking,
      floorThreshold: state.floorThreshold,
      enrollMeta: state.enrollFit
        ? {
          durationSec: state.enrollFit.durationSec,
          rmsDb: state.enrollFit.rmsDb,
          voiceShapes: state.timings.voiceShapes,
        }
        : null,
      isolationMetrics: state.isolationMetrics,
      mixTurnPolicy: state.mixPolicy,
      lockedTurnPolicy: state.lockedPolicy,
      timings: state.timings,
    });
  }

  function exportTelemetryJson() {
    const json = buildReportString();
    const fname = `voice-lock-${state.scenarioId}-telemetry.json`;
    triggerBlobDownload(new Blob([json], { type: "application/json" }), fname);
    setStatus(`Exported ${fname}.`, "ok");
  }

  // ── Wire Interactive Controls ───────────────────────────────────────────────

  runLockBtn.addEventListener("click", () => {
    void runFullLockPipeline();
  });

  roomFileInput.addEventListener("change", (e) => {
    const file = e.target.files?.[0];
    if (file) void handleCustomRoomFile(file);
    e.target.value = "";
  });

  enrollFileInput.addEventListener("change", (e) => {
    const file = e.target.files?.[0];
    if (file) void handleCustomEnrollFile(file);
    e.target.value = "";
  });

  recordMicBtn.addEventListener("click", () => {
    void toggleMicEnrollment();
  });

  swapTargetBtn.addEventListener("click", () => {
    const nextTarget = state.targetKey === "speakerA" ? "speakerB" : "speakerA";
    applyScenario(state.scenarioId, nextTarget);
  });

  for (const btn of viewModeGroup.querySelectorAll("button[data-view]")) {
    btn.addEventListener("click", () => {
      state.viewMode = btn.dataset.view;
      syncUi();
    });
  }

  blendRange.addEventListener("input", () => {
    state.blend = clamp(Number(blendRange.value) / 100, 0, 1);
    updateLiveCrossfadeGains();
    syncUi();
  });

  for (const btn of blendSnapGroup.querySelectorAll("button[data-blend]")) {
    btn.addEventListener("click", () => {
      state.blend = clamp(Number(btn.dataset.blend) / 100, 0, 1);
      updateLiveCrossfadeGains();
      syncUi();
    });
  }

  playBtn.addEventListener("click", () => {
    void startPlayback("mix");
  });

  stopBtn.addEventListener("click", () => {
    stopPlayback({ resetHead: true });
  });

  loopBtn.addEventListener("click", () => {
    state.loopPlayback = !state.loopPlayback;
    if (state.playHandle && state.playHandle.mode === "mix") {
      state.playHandle.srcMix.loop = state.loopPlayback;
      if (state.playHandle.srcLock) state.playHandle.srcLock.loop = state.loopPlayback;
    }
    syncUi();
  });

  auditionEnrollBtn.addEventListener("click", () => {
    void startPlayback("enroll");
  });

  polishSwitchBtn.addEventListener("click", () => {
    state.polishEnabled = !state.polishEnabled;
    const active = activeIsolatedPcm();
    if (active) {
      state.lockedEnv = computeWaveformEnvelope(active, 320);
      state.lockedSpec = computeSpectrogram(active);
      state.isolationMetrics = measureIsolationMetrics(state.roomMix, active, {
        targetTrack: state.targetTrack,
        bystanderOnlyRanges: state.bystanderOnlyRanges,
      });
      if (state.playHandle && state.playHandle.mode === "mix") {
        void startPlayback("mix");
      }
    }
    syncUi();
  });

  agentSpeakingCheck.addEventListener("change", () => {
    state.agentSpeaking = agentSpeakingCheck.checked;
    void reauditTurnTakingOnly();
  });

  floorThreshInput.addEventListener("input", () => {
    state.floorThreshold = clamp(Number(floorThreshInput.value), 0.4, 0.9);
    floorThreshOut.textContent = state.floorThreshold.toFixed(2);
    recomputeTurnPolicies();
    syncUi();
  });

  exportWavBtn.addEventListener("click", exportLockedWav);
  exportJsonBtn.addEventListener("click", exportTelemetryJson);

  // Canvas pointer scrubbing & keyboard control
  function seekFromPointer(ev) {
    if (!state.roomMix) return;
    const rect = scopeCanvas.getBoundingClientRect();
    const frac = clamp((ev.clientX - rect.left - 12) / Math.max(1, rect.width - 24), 0, 1);
    const dur = state.roomMix.length / SAMPLE_RATE;
    state.playheadSec = frac * dur;
    if (state.playHandle && state.playHandle.mode === "mix") {
      void startPlayback("mix");
    } else {
      syncUi();
    }
  }

  let scrubbing = false;
  scopeCanvas.addEventListener("pointerdown", (ev) => {
    scrubbing = true;
    scopeCanvas.setPointerCapture?.(ev.pointerId);
    seekFromPointer(ev);
  });
  scopeCanvas.addEventListener("pointermove", (ev) => {
    if (scrubbing) seekFromPointer(ev);
  });
  scopeCanvas.addEventListener("pointerup", () => {
    scrubbing = false;
  });
  scopeCanvas.addEventListener("keydown", (ev) => {
    if (!state.roomMix) return;
    const dur = state.roomMix.length / SAMPLE_RATE;
    if (ev.key === "ArrowRight") {
      ev.preventDefault();
      state.playheadSec = clamp(state.playheadSec + 0.25, 0, dur);
      syncUi();
    } else if (ev.key === "ArrowLeft") {
      ev.preventDefault();
      state.playheadSec = clamp(state.playheadSec - 0.25, 0, dur);
      syncUi();
    } else if (ev.key === " " || ev.key === "Enter") {
      ev.preventDefault();
      void startPlayback("mix");
    }
  });

  // Drag-and-drop room audio onto workspace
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
    if (file) void handleCustomRoomFile(file);
  });

  // PWA file_handlers launchQueue consumer
  if (globalThis.launchQueue && typeof globalThis.launchQueue.setConsumer === "function") {
    globalThis.launchQueue.setConsumer(async (launchParams) => {
      const handle = launchParams?.files?.[0];
      if (!handle || typeof handle.getFile !== "function") return;
      try {
        const file = await handle.getFile();
        if (file) await handleCustomRoomFile(file);
      } catch (err) {
        setStatus(`Could not open launched audio file: ${err?.message || err}`, "err");
      }
    });
  }

  // Repaint on theme or container resize
  const ro = new ResizeObserver(() => paintCanvas());
  ro.observe(scopeCanvas);
  const darkMq = window.matchMedia?.("(prefers-color-scheme: dark)");
  darkMq?.addEventListener?.("change", () => paintCanvas());

  // WebMCP registration
  const webMcp = registerVoiceLockWebMcpTools({
    getState: () => ({
      scenarioId: state.scenarioId,
      targetLabel: state.targetLabel,
      blendPct: Math.round(state.blend * 100),
      polishEnabled: state.polishEnabled,
      floorThreshold: state.floorThreshold,
      hasIsolatedVoice: Boolean(state.lockedVoice),
      isolationMetrics: state.isolationMetrics,
      mixVerdict: state.mixPolicy?.verdict || null,
      lockedVerdict: state.lockedPolicy?.verdict || null,
    }),
    applyControls: ({ scenarioId, blendPct, polishEnabled, floorThreshold }) => {
      if (scenarioId && BOOTH_SCENARIOS.some((s) => s.id === scenarioId)) {
        applyScenario(scenarioId);
      }
      if (Number.isFinite(blendPct)) {
        state.blend = clamp(blendPct / 100, 0, 1);
        updateLiveCrossfadeGains();
      }
      if (typeof polishEnabled === "boolean") state.polishEnabled = polishEnabled;
      if (Number.isFinite(floorThreshold)) {
        state.floorThreshold = clamp(floorThreshold, 0.4, 0.9);
        floorThreshInput.value = String(state.floorThreshold);
        floorThreshOut.textContent = state.floorThreshold.toFixed(2);
        recomputeTurnPolicies();
      }
      syncUi();
      return {
        ok: true,
        scenarioId: state.scenarioId,
        blendPct: Math.round(state.blend * 100),
        polishEnabled: state.polishEnabled,
        floorThreshold: state.floorThreshold,
      };
    },
    exportTelemetry: () => buildReportString(),
  });

  window.addEventListener("pagehide", () => {
    stopMicCapture();
    stopPlayback({ resetHead: false });
    webMcp.cleanup();
    ro.disconnect();
  });

  // Boot
  renderScenarioButtons();
  syncUi();
  void loadInitialFixtures();

  return { state, runFullLockPipeline, applyScenario, stopPlayback };
}
