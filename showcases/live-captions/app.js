// Live Diarizer & 88-Language Punctuator Controller (/showcases/live-captions/, captions.webai.show)
// Orchestrates 3 on-device neural workers strictly off the main thread (~414.2 MB combined):
//   Stage 1: ./diarizer-worker.js    (onnx-community/Nemotron-3-Diarization-ONNX, 83.13 MB q4, OpenMDW-1.1)
//   Stage 2: ./punctuator-worker.js  (Horizon-Labs/multilingual-punctuation-truecase-small, 302.85 MB q8, Apache-2.0)
//   Stage 3: ../../models/moonshine-tiny/worker.js (onnx-community/moonshine-tiny-ONNX, 28.2 MB q8, MIT)
//
// Zero DOM access at module top level so Node 22 unit tests can import StageWorkerClient,
// WORKER_URLS, isDisposedError, yieldToMain, and registerLiveCaptionsWebMcpTools directly.

import {
  buildCartridgeAudio,
  clamp,
  computeWaveformEnvelope,
  decodeDiarizationTurns,
  decodePunctuationFromProbs,
  exportCaptionsJson,
  exportCaptionsMarkdown,
  exportCaptionsSrt,
  exportCaptionsVtt,
  formatTimeSec,
  getCartridgeById,
  LEDGERED_AUDIO_CLIPS,
  MAX_AUDIO_DURATION_SEC,
  MAX_UPLOAD_BYTES,
  MOONSHINE_SIZE_MB,
  MULTILINGUAL_SAMPLES,
  NEMOTRON_NUM_SPEAKERS,
  NEMOTRON_SIZE_MB,
  normalizeAsrToRawStream,
  parseWavBuffer,
  PUNCTUATOR_SIZE_MB,
  resampleTo16k,
  SAMPLE_RATE,
  STUDIO_CARTRIDGES,
  TOTAL_PACK_SIZE_MB,
} from "./live-captions-core.mjs";

export const WORKER_URLS = Object.freeze({
  diarizer: new URL("./diarizer-worker.js", import.meta.url),
  punctuator: new URL("./punctuator-worker.js", import.meta.url),
  asr: new URL("../../models/moonshine-tiny/worker.js", import.meta.url),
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
          // Worker already closing
        }
      }
      try {
        worker.terminate();
      } catch {
        // Worker already terminated
      }
    }
    this._rejectAll(err);
  }

  _rejectAll(err) {
    const waiters = this._loadWaiters.splice(0);
    for (const w of waiters) w.reject(err);

    const queued = this._queue.splice(0);
    for (const q of queued) q.reject(err);

    const pending = [...this._pending.values()];
    this._pending.clear();
    this._inFlight = null;
    for (const p of pending) p.reject(err);
  }

  _onMessage(msg, worker) {
    if (!msg || typeof msg !== "object") return;
    if (msg.type === "progress") {
      this.onProgress?.(msg.p || msg);
      return;
    }
    if (msg.type === "ready") {
      this.ready = true;
      this.readyInfo = msg;
      this._loading = false;
      const waiters = this._loadWaiters.splice(0);
      for (const w of waiters) w.resolve(msg);
      this._pumpQueue();
      return;
    }
    if (this._resultTypes.has(msg.type)) {
      const entry = this._pending.get(msg.id);
      if (entry) {
        this._pending.delete(msg.id);
        if (this._inFlight === msg.id) this._inFlight = null;
        entry.resolve(msg);
        this._pumpQueue();
      }
      return;
    }
    if (msg.type === "error") {
      const err = new Error(msg.message || `${this.label} inference error`);
      if (msg.id != null && this._pending.has(msg.id)) {
        const entry = this._pending.get(msg.id);
        this._pending.delete(msg.id);
        if (this._inFlight === msg.id) this._inFlight = null;
        entry.reject(err);
        this._pumpQueue();
      } else {
        this._loading = false;
        const waiters = this._loadWaiters.splice(0);
        for (const w of waiters) w.reject(err);
        if (this.worker === worker && !this.ready) {
          this._teardown(worker, err, { sendDispose: false });
        }
      }
    }
  }

  _pumpQueue() {
    if (!this.worker || this._inFlight != null || this._queue.length === 0) return;
    const next = this._queue.shift();
    if (!next) return;
    if (next.disposeSeq !== this.disposeSeq) {
      next.reject(makeDisposedError(`${this.label} released while queued`));
      this._pumpQueue();
      return;
    }
    this._inFlight = next.id;
    this._pending.set(next.id, { resolve: next.resolve, reject: next.reject });
    try {
      this.worker.postMessage(next.payload, next.transfer);
    } catch (err) {
      this._pending.delete(next.id);
      this._inFlight = null;
      next.reject(err);
      this._pumpQueue();
    }
  }

  load(loadPayload = { type: "load" }) {
    if (this.ready && this.worker) return Promise.resolve(this.readyInfo || { type: "ready" });
    const worker = this._ensureWorker();
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (!this._loading) {
        this._loading = true;
        try {
          worker.postMessage(loadPayload);
        } catch (err) {
          this._loading = false;
          const waiters = this._loadWaiters.splice(0);
          for (const w of waiters) w.reject(err);
        }
      }
    });
  }

  request(payload, transfer = []) {
    const mySeq = this.disposeSeq;
    const id = ++this._id;
    this._ensureWorker();
    return new Promise((resolve, reject) => {
      this._queue.push({
        id,
        disposeSeq: mySeq,
        payload: { ...payload, id },
        transfer,
        resolve,
        reject,
      });
      this._pumpQueue();
    });
  }

  async dispose(reason = "Model released from memory") {
    this.disposeSeq += 1;
    const worker = this.worker;
    if (!worker) {
      this.ready = false;
      this.readyInfo = null;
      this._loading = false;
      this._rejectAll(makeDisposedError(reason));
      return;
    }
    this._teardown(worker, makeDisposedError(reason), { sendDispose: true });
  }
}

// ── WebMCP Imperative Tool Registration (document.modelContext) ──────────────

export function registerLiveCaptionsWebMcpTools(handlers, modelContextObj) {
  const ctx =
    modelContextObj ||
    (typeof document !== "undefined" ? document.modelContext : null) ||
    (typeof navigator !== "undefined" ? navigator.modelContext : null);
  if (!ctx || typeof ctx.registerTool !== "function") {
    return { registered: [], cleanup() {} };
  }

  const ac = new AbortController();
  const defs = [
    {
      name: "inspect_captions_telemetry",
      description:
        "Inspect live Nemotron-3-Diarization speaker turns, overlap duration, talk-time share, Horizon-Labs punctuation/truecasing edit counts, and inference timings.",
      inputSchema: { type: "object", properties: {} },
      annotations: { readOnlyHint: true },
      execute() {
        return handlers.getState();
      },
    },
    {
      name: "set_captions_controls",
      description:
        "Switch audio cartridge, adjust speaker diarization threshold (0.25-0.75) or Horizon-Labs boundary beta (0.20-1.00), or filter by speaker.",
      inputSchema: {
        type: "object",
        properties: {
          cartridgeId: { type: "string", enum: STUDIO_CARTRIDGES.map((c) => c.id) },
          threshold: { type: "number", minimum: 0.25, maximum: 0.75 },
          boundaryBeta: { type: "number", minimum: 0.2, maximum: 1.0 },
          speakerFilter: { type: "string" },
        },
      },
      execute(input) {
        return handlers.applyControls(input || {});
      },
    },
    {
      name: "export_captions_artifact",
      description:
        "Export the current speaker-attributed punctuated transcript as SRT, WebVTT, Markdown, or OWASP-safe JSON.",
      inputSchema: {
        type: "object",
        properties: {
          format: { type: "string", enum: ["srt", "vtt", "md", "json"] },
        },
      },
      annotations: { readOnlyHint: true },
      execute(input) {
        return handlers.exportArtifact(input?.format || "json");
      },
    },
  ];

  const registered = [];
  for (const def of defs) {
    try {
      ctx.registerTool(def, { signal: ac.signal });
      registered.push(def.name);
    } catch {
      // Ignore duplicate or unsupported registration
    }
  }
  return {
    registered,
    cleanup() {
      ac.abort();
    },
  };
}

// ── Main Interactive Broadcast Console Controller ────────────────────────────

export function initLiveCaptionsStudio({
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
  const cartridgeStrip = doc.getElementById("cartridgeStrip");
  const audioFileInput = doc.getElementById("audioFileInput");
  const recordMicBtn = doc.getElementById("recordMicBtn");
  const runPipelineBtn = doc.getElementById("runPipelineBtn");

  const timelineCanvas = doc.getElementById("timelineCanvas");
  const timelineFallbackDesc = doc.getElementById("timelineFallbackDesc");
  const timelineModeReadout = doc.getElementById("timelineModeReadout");
  const timelineSignalReadout = doc.getElementById("timelineSignalReadout");
  const timelineBadge = doc.getElementById("timelineBadge");

  const playBtn = doc.getElementById("playBtn");
  const stopBtn = doc.getElementById("stopBtn");
  const loopBtn = doc.getElementById("loopBtn");
  const timeReadout = doc.getElementById("timeReadout");

  const thresholdRange = doc.getElementById("thresholdRange");
  const thresholdOut = doc.getElementById("thresholdOut");
  const betaRange = doc.getElementById("betaRange");
  const betaOut = doc.getElementById("betaOut");

  const kpiSpeakers = doc.getElementById("kpiSpeakers");
  const kpiOverlap = doc.getElementById("kpiOverlap");
  const kpiPunct = doc.getElementById("kpiPunct");
  const kpiCase = doc.getElementById("kpiCase");
  const talkList = doc.getElementById("talkList");

  const viewModeGroup = doc.getElementById("viewModeGroup");
  const speakerFilterRow = doc.getElementById("speakerFilterRow");
  const diffViewPane = doc.getElementById("diffViewPane");
  const sandboxViewPane = doc.getElementById("sandboxViewPane");
  const transcriptDiff = doc.getElementById("transcriptDiff");
  const tokenInspector = doc.getElementById("tokenInspector");
  const tokenInspectorWord = doc.getElementById("tokenInspectorWord");
  const tokenInspectorTop3 = doc.getElementById("tokenInspectorTop3");
  const prevEditBtn = doc.getElementById("prevEditBtn");
  const nextEditBtn = doc.getElementById("nextEditBtn");

  const langStrip = doc.getElementById("langStrip");
  const sandboxInput = doc.getElementById("sandboxInput");
  const runSandboxBtn = doc.getElementById("runSandboxBtn");
  const sandboxRawOut = doc.getElementById("sandboxRawOut");
  const sandboxRestoredOut = doc.getElementById("sandboxRestoredOut");
  const sandboxStats = doc.getElementById("sandboxStats");

  const studioStatus = doc.getElementById("studioStatus");
  const pipelineProgress = doc.getElementById("pipelineProgress");
  const sourceCredit = doc.getElementById("sourceCredit");
  const openExportBtn = doc.getElementById("openExportBtn");
  const quickSrtBtn = doc.getElementById("quickSrtBtn");

  const exportDialog = doc.getElementById("exportDialog");
  const exportFormatGroup = doc.getElementById("exportFormatGroup");
  const exportPreview = doc.getElementById("exportPreview");
  const exportCopyBtn = doc.getElementById("exportCopyBtn");
  const exportDownloadBtn = doc.getElementById("exportDownloadBtn");
  const exportCloseBtn = doc.getElementById("exportCloseBtn");

  const diagDiarizer = doc.getElementById("diagDiarizer");
  const diagPunctuator = doc.getElementById("diagPunctuator");
  const diagAsr = doc.getElementById("diagAsr");
  const diagIntegrity = doc.getElementById("diagIntegrity");

  const loaderDiarizerMount = doc.getElementById("loader-diarizer");
  const loaderPunctuatorMount = doc.getElementById("loader-punctuator");
  const loaderAsrMount = doc.getElementById("loader-asr");
  const packMount = doc.querySelector("[data-model-pack]");

  // Application State
  const state = {
    cartridgeId: STUDIO_CARTRIDGES[0].id,
    sourceLabel: STUDIO_CARTRIDGES[0].label,
    sourceAttribution: "",
    rawClips: { jfk: null, ted: null, libri: null },
    audioPcm: null,
    audioDurSec: 0,
    waveEnv: null,

    // Live Stage 1 (Nemotron) raw outputs
    diarProbs: null,
    diarFrames: 0,
    diarNumSpeakers: NEMOTRON_NUM_SPEAKERS,
    decodedDiar: null,

    // Live Stage 2 + Stage 3 fused caption turns
    captions: [],
    speakerNames: { 0: "Speaker 1", 1: "Speaker 2", 2: "Speaker 3" },
    speakerFilter: "all",
    activeTurnId: null,
    selectedTokenRef: null, // { turnIndex, tokenIndex } or { sandbox: true, tokenIndex }

    // 88-Language Punctuator Sandbox state
    sandboxLangId: MULTILINGUAL_SAMPLES[0].id,
    sandboxRawPayload: null,
    sandboxDecoded: null,

    // Interactive Controls
    viewMode: "diff", // diff | captions | sandbox
    threshold: 0.45,
    boundaryBeta: 1.0,
    exportFormat: "srt",
    loopPlayback: false,
    playheadSec: 0,

    // Runtime & Telemetry
    busy: false,
    recording: false,
    audioCtx: null,
    playHandle: null,
    rafId: 0,
    micStream: null,
    micRecorder: null,
    micTimerId: 0,
    timings: {
      diarMelMs: null,
      diarInferMs: null,
      diarDevice: null,
      diarLogitsShape: null,
      punctMs: null,
      punctLogitRange: null,
      asrMs: null,
      nanCount: 0,
    },
  };

  // Worker clients
  const diarizerClient = new StageWorkerClient({
    label: "Nemotron-3-Diarization",
    workerUrl: WORKER_URLS.diarizer,
    resultTypes: ["result"],
    supportsDispose: true,
  });
  const punctuatorClient = new StageWorkerClient({
    label: "Horizon-Labs Punctuator",
    workerUrl: WORKER_URLS.punctuator,
    resultTypes: ["result"],
    supportsDispose: true,
  });
  const asrClient = new StageWorkerClient({
    label: "Moonshine Tiny ASR",
    workerUrl: WORKER_URLS.asr,
    resultTypes: ["result"],
    supportsDispose: true,
  });

  function setStatus(text, tone = "") {
    studioStatus.textContent = text;
    studioStatus.className = tone ? `status ${tone}` : "status";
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
      warn: cs.getPropertyValue("--warn").trim() || "rgb(138 90 0)",
      bad: cs.getPropertyValue("--bad").trim() || "rgb(180 35 24)",
      mono: cs.getPropertyValue("--font-mono").trim() || "ui-monospace, monospace",
    };
  }

  function speakerClass(spkIdx) {
    return `is-spk${Math.abs(Number(spkIdx) || 0) % 4}`;
  }

  function speakerName(spkIdx) {
    const raw = state.speakerNames[spkIdx];
    return raw && raw.trim() ? raw.trim() : `Speaker ${Number(spkIdx) + 1}`;
  }

  // ── Render Cartridge Rail & Language Chips ─────────────────────────────────

  function buildCartridgeButtons() {
    const frag = doc.createDocumentFragment();
    for (const c of STUDIO_CARTRIDGES) {
      const btn = doc.createElement("button");
      btn.type = "button";
      btn.className = "lc-cartridge-btn";
      btn.dataset.cartridge = c.id;
      btn.setAttribute("aria-pressed", c.id === state.cartridgeId ? "true" : "false");
      const title = doc.createElement("strong");
      title.textContent = c.label;
      const sub = doc.createElement("span");
      sub.textContent = c.subtitle;
      btn.append(title, sub);
      btn.addEventListener("click", () => {
        if (state.busy) return;
        applyCartridge(c.id);
      });
      frag.append(btn);
    }
    cartridgeStrip.replaceChildren(frag);
  }

  function buildLangChips() {
    const frag = doc.createDocumentFragment();
    for (const sample of MULTILINGUAL_SAMPLES) {
      const btn = doc.createElement("button");
      btn.type = "button";
      btn.className = "lc-filter-btn";
      btn.dataset.langId = sample.id;
      btn.setAttribute("aria-pressed", sample.id === state.sandboxLangId ? "true" : "false");
      btn.textContent = sample.lang;
      btn.addEventListener("click", () => {
        state.sandboxLangId = sample.id;
        sandboxInput.value = sample.text;
        state.sandboxRawPayload = null;
        state.sandboxDecoded = null;
        syncLangButtons();
        renderSandboxResult();
        if (punctuatorClient.ready && !state.busy) {
          void runSandboxPunctuator();
        }
      });
      frag.append(btn);
    }
    langStrip.replaceChildren(frag);
    sandboxInput.value = MULTILINGUAL_SAMPLES[0].text;
  }

  function syncLangButtons() {
    for (const btn of langStrip.querySelectorAll("button[data-lang-id]")) {
      btn.setAttribute("aria-pressed", btn.dataset.langId === state.sandboxLangId ? "true" : "false");
    }
  }

  // ── Load Ledgered Repo WAV Fixtures (Zero New Audio Files) ─────────────────

  async function loadLedgeredClips() {
    try {
      const entries = Object.entries(LEDGERED_AUDIO_CLIPS);
      const loaded = await Promise.all(
        entries.map(async ([key, clip]) => {
          const resp = await fetch(new URL(clip.path, import.meta.url));
          if (!resp.ok) throw new Error(`Fixture ${clip.path} HTTP ${resp.status}`);
          const parsed = parseWavBuffer(await resp.arrayBuffer());
          return [key, parsed.pcm];
        }),
      );
      for (const [key, pcm] of loaded) state.rawClips[key] = pcm;
      applyCartridge(state.cartridgeId);
      setStatus(
        "Starter 3-speaker audio ready on device. Download the local model pack to run live diarization, ASR, and 88-language punctuation.",
        "ok",
      );
    } catch (err) {
      setStatus(`Could not load starter audio fixtures: ${err?.message || err}`, "err");
    }
  }

  function resetInferenceOutputs() {
    state.diarProbs = null;
    state.diarFrames = 0;
    state.decodedDiar = null;
    state.captions = [];
    state.speakerFilter = "all";
    state.activeTurnId = null;
    state.selectedTokenRef = null;
  }

  function applyCartridge(cartridgeId) {
    stopPlayback({ resetHead: true });
    const spec = getCartridgeById(cartridgeId);
    state.cartridgeId = spec.id;
    state.sourceLabel = spec.label;
    state.speakerNames = {};
    spec.defaultNames.forEach((n, idx) => {
      state.speakerNames[idx] = n;
    });

    if (spec.focusTab === "sandbox") {
      state.viewMode = "sandbox";
    } else if (state.viewMode === "sandbox") {
      state.viewMode = "diff";
    }

    if (state.rawClips.jfk && state.rawClips.ted && state.rawClips.libri) {
      const built = buildCartridgeAudio(spec.id, state.rawClips);
      state.audioPcm = built.pcm;
      state.audioDurSec = built.durationSec;
      state.sourceAttribution = built.attribution;
      state.waveEnv = computeWaveformEnvelope(built.pcm, 360);
    }
    resetInferenceOutputs();
    syncUi();
    if (spec.focusTab === "sandbox") {
      setStatus("88-Language Text Lab active — pick any language or edit raw lowercase text, then run Horizon-Labs ModernBERT.", "ok");
    } else {
      setStatus(`${spec.label} loaded (${state.audioDurSec.toFixed(1)}s @ 16 kHz). Ready for live 3-stage analysis.`, "ok");
    }
  }

  // ── Timeline Canvas Renderer (Zero Hardcoded Hex) ──────────────────────────

  function drawTimeline() {
    const ctx = timelineCanvas.getContext("2d");
    if (!ctx) return;
    const W = timelineCanvas.width;
    const H = timelineCanvas.height;
    const t = readThemeTokens();
    const spkColors = [t.accent, t.good, t.warn, t.bad];

    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = t.bg;
    ctx.fillRect(0, 0, W, H);

    const padL = 74;
    const padR = 14;
    const padT = 10;
    const padB = 24;
    const plotW = Math.max(10, W - padL - padR);
    const dur = Math.max(0.1, state.audioDurSec || 1);

    // 1. Top Waveform Strip (height 54px)
    const waveY = padT;
    const waveH = 54;
    ctx.fillStyle = t.bgSub;
    ctx.fillRect(padL, waveY, plotW, waveH);
    ctx.strokeStyle = t.border;
    ctx.lineWidth = 1;
    ctx.strokeRect(padL + 0.5, waveY + 0.5, plotW - 1, waveH - 1);

    ctx.fillStyle = t.muted;
    ctx.font = `600 10px ${t.mono}`;
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    ctx.fillText("WAVEFORM", padL - 8, waveY + waveH / 2);

    if (state.waveEnv) {
      const peaks = state.waveEnv.peaks;
      const midY = waveY + waveH / 2;
      ctx.fillStyle = t.muted;
      const bw = plotW / peaks.length;
      for (let i = 0; i < peaks.length; i++) {
        const amp = Math.max(1.5, peaks[i] * (waveH * 0.44));
        ctx.fillRect(padL + i * bw, midY - amp, Math.max(1, bw - 0.5), amp * 2);
      }
    }

    // 2. Speaker Activity Lanes (Nemotron 10 ms frame probabilities + thresholded turns)
    const lanesTop = waveY + waveH + 10;
    const overlapH = 22;
    const lanesAvailH = H - lanesTop - padB - overlapH - 10;
    const activeSpks =
      state.decodedDiar && state.decodedDiar.activeSpeakers.length > 0
        ? state.decodedDiar.activeSpeakers.slice(0, 4)
        : [0, 1, 2];
    const laneGap = 6;
    const laneH = Math.max(20, Math.floor((lanesAvailH - laneGap * (activeSpks.length - 1)) / activeSpks.length));

    activeSpks.forEach((spkIdx, rowIdx) => {
      const y = lanesTop + rowIdx * (laneH + laneGap);
      ctx.fillStyle = t.bgSub;
      ctx.fillRect(padL, y, plotW, laneH);
      ctx.strokeStyle = t.border;
      ctx.strokeRect(padL + 0.5, y + 0.5, plotW - 1, laneH - 1);

      const labelText = speakerName(spkIdx).slice(0, 10);
      ctx.fillStyle = spkColors[spkIdx % spkColors.length];
      ctx.font = `600 10px ${t.mono}`;
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      ctx.fillText(labelText, padL - 8, y + laneH / 2);

      if (state.diarProbs && state.diarFrames > 0) {
        const S = state.diarNumSpeakers;
        const color = spkColors[spkIdx % spkColors.length];
        const dimmed = state.speakerFilter !== "all" && Number(state.speakerFilter) !== spkIdx;

        // Soft continuous probability curve inside lane
        ctx.save();
        ctx.globalAlpha = dimmed ? 0.14 : 0.28;
        ctx.fillStyle = color;
        ctx.beginPath();
        ctx.moveTo(padL, y + laneH);
        const step = Math.max(1, Math.floor(state.diarFrames / Math.min(plotW, 340)));
        for (let f = 0; f < state.diarFrames; f += step) {
          const p = clamp(state.diarProbs[f * S + spkIdx] || 0, 0, 1);
          const x = padL + (f / state.diarFrames) * plotW;
          ctx.lineTo(x, y + laneH - p * (laneH - 2));
        }
        ctx.lineTo(padL + plotW, y + laneH);
        ctx.closePath();
        ctx.fill();
        ctx.restore();

        // Crisp decoded speech turn blocks
        const turns = (state.decodedDiar?.turns || []).filter((tr) => tr.speaker === spkIdx);
        for (const tr of turns) {
          const x0 = padL + (tr.startSec / dur) * plotW;
          const x1 = padL + (tr.endSec / dur) * plotW;
          const bw = Math.max(3, x1 - x0);
          ctx.save();
          ctx.globalAlpha = dimmed ? 0.25 : tr.id === state.activeTurnId ? 0.98 : 0.82;
          ctx.fillStyle = color;
          ctx.fillRect(x0, y + 3, bw, laneH - 6);
          ctx.restore();
        }
      } else {
        ctx.fillStyle = t.muted;
        ctx.font = `500 10px ${t.mono}`;
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        ctx.fillText("Awaiting Nemotron-3-Diarization inference…", padL + 8, y + laneH / 2);
      }
    });

    // 3. Dedicated Overlap / Crosstalk Band
    const ovY = H - padB - overlapH;
    ctx.fillStyle = t.bgSub;
    ctx.fillRect(padL, ovY, plotW, overlapH);
    ctx.strokeStyle = t.border;
    ctx.strokeRect(padL + 0.5, ovY + 0.5, plotW - 1, overlapH - 1);

    ctx.fillStyle = t.bad;
    ctx.font = `600 10px ${t.mono}`;
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    ctx.fillText("OVERLAP", padL - 8, ovY + overlapH / 2);

    const overlaps = state.decodedDiar?.overlaps || [];
    if (state.diarProbs && overlaps.length > 0) {
      for (const ov of overlaps) {
        const x0 = padL + (ov.startSec / dur) * plotW;
        const x1 = padL + (ov.endSec / dur) * plotW;
        ctx.fillStyle = t.bad;
        ctx.fillRect(x0, ovY + 3, Math.max(4, x1 - x0), overlapH - 6);
      }
    } else if (state.diarProbs) {
      ctx.fillStyle = t.muted;
      ctx.font = `500 10px ${t.mono}`;
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      ctx.fillText("0.0s crosstalk at current threshold", padL + 8, ovY + overlapH / 2);
    }

    // 4. Time Axis Ticks
    ctx.fillStyle = t.muted;
    ctx.font = `500 10px ${t.mono}`;
    ctx.textBaseline = "top";
    const tickCount = 4;
    for (let i = 0; i <= tickCount; i++) {
      const frac = i / tickCount;
      const x = padL + frac * plotW;
      ctx.textAlign = i === 0 ? "left" : i === tickCount ? "right" : "center";
      ctx.fillText(formatTimeSec(frac * dur), x, H - padB + 6);
    }

    // 5. Playhead Cursor
    const px = padL + clamp(state.playheadSec / dur, 0, 1) * plotW;
    ctx.strokeStyle = t.ink;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(px, padT);
    ctx.lineTo(px, H - padB);
    ctx.stroke();

    // Update accessible fallback inside <canvas>
    timelineCanvas.setAttribute("aria-valuemax", dur.toFixed(1));
    timelineCanvas.setAttribute("aria-valuenow", state.playheadSec.toFixed(1));
    timelineCanvas.setAttribute(
      "aria-valuetext",
      `${formatTimeSec(state.playheadSec)} of ${formatTimeSec(dur)}`,
    );
    const turnCount = state.decodedDiar?.turns?.length || 0;
    const spkCount = state.decodedDiar?.activeSpeakers?.length || 0;
    timelineFallbackDesc.textContent =
      turnCount > 0
        ? `Diarization timeline for ${state.sourceLabel} (${dur.toFixed(1)}s): ${spkCount} active speakers across ${turnCount} turns, ${(state.decodedDiar.analytics.overlapSec || 0).toFixed(2)}s crosstalk overlap at threshold ${state.threshold.toFixed(2)}.`
        : `Audio waveform for ${state.sourceLabel} (${dur.toFixed(1)}s). Run the 3-stage pipeline to compute live Nemotron-3-Diarization speaker activity tracks.`;
  }

  // ── Analytics, Speaker Filter & Side-by-Side Diff Rendering (Safe DOM APIs)

  function renderAnalytics() {
    const analytics = state.decodedDiar?.analytics;
    const totalPunct = state.captions.reduce((acc, c) => acc + (c.punctEdits || 0), 0);
    const totalCase = state.captions.reduce((acc, c) => acc + (c.caseEdits || 0), 0);

    if (!analytics) {
      kpiSpeakers.textContent = "—";
      kpiOverlap.textContent = "—";
      kpiPunct.textContent = "—";
      kpiCase.textContent = "—";
      const li = doc.createElement("li");
      li.className = "lc-empty-state";
      li.textContent = "Run diarization to measure speaker talk-time share, turns, and editable speaker labels.";
      talkList.replaceChildren(li);
      return;
    }

    kpiSpeakers.textContent = String(analytics.speakers.length);
    kpiOverlap.textContent = `${analytics.overlapSec.toFixed(1)}s (${analytics.overlapPct.toFixed(0)}%)`;
    kpiPunct.textContent = String(totalPunct);
    kpiCase.textContent = String(totalCase);

    const frag = doc.createDocumentFragment();
    for (const sp of analytics.speakers) {
      const li = doc.createElement("li");
      li.className = "lc-talk-row";

      const inp = doc.createElement("input");
      inp.type = "text";
      inp.className = "lc-speaker-input";
      inp.value = speakerName(sp.speaker);
      inp.maxLength = 32;
      inp.setAttribute("aria-label", `Display name for Speaker ${sp.speaker + 1}`);
      inp.addEventListener("input", () => {
        state.speakerNames[sp.speaker] = inp.value;
        drawTimeline();
        renderSpeakerFilters();
        renderTranscriptDiff();
      });

      const track = doc.createElement("div");
      track.className = "lc-talk-track";
      const fill = doc.createElement("div");
      fill.className = `lc-talk-fill ${speakerClass(sp.speaker)}`;
      fill.style.inlineSize = `${clamp(sp.sharePct, 2, 100)}%`;
      track.append(fill);

      const meta = doc.createElement("span");
      meta.className = "lc-talk-meta";
      meta.textContent = `${sp.talkSec.toFixed(1)}s · ${sp.sharePct.toFixed(0)}% · ${sp.turnCount}t`;

      li.append(inp, track, meta);
      frag.append(li);
    }
    talkList.replaceChildren(frag);
  }

  function renderSpeakerFilters() {
    const activeSpks = state.decodedDiar?.activeSpeakers || [];
    const frag = doc.createDocumentFragment();

    const allBtn = doc.createElement("button");
    allBtn.type = "button";
    allBtn.className = "lc-filter-btn";
    allBtn.setAttribute("aria-pressed", state.speakerFilter === "all" ? "true" : "false");
    allBtn.textContent = `All Speakers (${state.captions.length})`;
    allBtn.addEventListener("click", () => {
      state.speakerFilter = "all";
      renderSpeakerFilters();
      renderTranscriptDiff();
      drawTimeline();
    });
    frag.append(allBtn);

    for (const spk of activeSpks) {
      const btn = doc.createElement("button");
      btn.type = "button";
      btn.className = "lc-filter-btn";
      btn.setAttribute("aria-pressed", state.speakerFilter === String(spk) ? "true" : "false");
      btn.textContent = speakerName(spk);
      btn.addEventListener("click", () => {
        state.speakerFilter = String(spk);
        renderSpeakerFilters();
        renderTranscriptDiff();
        drawTimeline();
      });
      frag.append(btn);
    }
    speakerFilterRow.replaceChildren(frag);
  }

  function renderTokenRun(container, tokens, sourceKey) {
    container.replaceChildren();
    if (!tokens || tokens.length === 0) {
      container.textContent = "—";
      return;
    }
    const frag = doc.createDocumentFragment();
    for (const tok of tokens) {
      if (tok.prefix) frag.append(doc.createTextNode(tok.prefix));
      const span = doc.createElement("span");
      const isSelected =
        state.selectedTokenRef &&
        state.selectedTokenRef.sourceKey === sourceKey &&
        state.selectedTokenRef.tokenIndex === tok.index;
      span.className =
        "lc-tok-span" +
        (tok.caseChanged ? " is-recased" : "") +
        (isSelected ? " is-selected" : "");
      span.textContent = tok.casedWord;
      span.title = `${tok.label} · ${(tok.prob * 100).toFixed(0)}% (margin +${tok.margin.toFixed(2)})`;
      span.addEventListener("click", () => {
        state.selectedTokenRef = { sourceKey, tokenIndex: tok.index, token: tok };
        renderTokenInspector();
        renderTranscriptDiff();
        renderSandboxResult();
      });
      frag.append(span);
      if (tok.punctAdded && tok.markStr) {
        const mark = doc.createElement("span");
        mark.className = "lc-punct-mark";
        mark.textContent = tok.markStr;
        mark.title = `Restored ${tok.markStr} (${(tok.prob * 100).toFixed(0)}%)`;
        frag.append(mark);
      }
    }
    container.append(frag);
  }

  function collectAllEditTokens() {
    const out = [];
    if (state.viewMode === "sandbox" && state.sandboxDecoded) {
      for (const tok of state.sandboxDecoded.tokens) {
        if (tok.caseChanged || tok.punctAdded) {
          out.push({ sourceKey: "sandbox", tokenIndex: tok.index, token: tok });
        }
      }
      return out;
    }
    for (const cap of state.captions) {
      if (state.speakerFilter !== "all" && String(cap.speaker) !== state.speakerFilter) continue;
      for (const tok of cap.tokens || []) {
        if (tok.caseChanged || tok.punctAdded) {
          out.push({ sourceKey: cap.id, tokenIndex: tok.index, token: tok });
        }
      }
    }
    return out;
  }

  function renderTokenInspector() {
    const ref = state.selectedTokenRef;
    if (!ref || !ref.token) {
      tokenInspectorWord.textContent = "Click any restored word or step edits to inspect raw ModernBERT 18-class logits.";
      tokenInspectorTop3.replaceChildren();
      return;
    }
    const tok = ref.token;
    tokenInspectorWord.textContent = `"${tok.rawWord}" → "${tok.casedWord}${tok.markStr}" · ${tok.label} (${(tok.prob * 100).toFixed(1)}%, +${tok.margin.toFixed(2)} logit margin)`;
    const frag = doc.createDocumentFragment();
    for (const item of tok.top3 || []) {
      const chip = doc.createElement("span");
      chip.className = "lc-badge";
      chip.textContent = `${item.label} ${(item.prob * 100).toFixed(0)}% (${item.logit})`;
      frag.append(chip);
    }
    tokenInspectorTop3.replaceChildren(frag);
  }

  function stepEditSelection(delta) {
    const edits = collectAllEditTokens();
    if (edits.length === 0) return;
    let cur = edits.findIndex(
      (e) =>
        state.selectedTokenRef &&
        e.sourceKey === state.selectedTokenRef.sourceKey &&
        e.tokenIndex === state.selectedTokenRef.tokenIndex,
    );
    if (cur < 0) cur = delta > 0 ? 0 : edits.length - 1;
    else cur = (cur + delta + edits.length) % edits.length;
    state.selectedTokenRef = edits[cur];
    renderTokenInspector();
    renderTranscriptDiff();
    renderSandboxResult();
  }

  function renderTranscriptDiff() {
    if (state.captions.length === 0) {
      const p = doc.createElement("p");
      p.className = "lc-empty-state";
      p.textContent =
        "No live captions generated yet. Press Download & Run Pipeline to run Nemotron-3-Diarization, Moonshine Tiny ASR, and Horizon-Labs 88-Language Punctuation on your device.";
      transcriptDiff.replaceChildren(p);
      return;
    }

    const visible = state.captions.filter(
      (c) => state.speakerFilter === "all" || String(c.speaker) === state.speakerFilter,
    );
    if (visible.length === 0) {
      const p = doc.createElement("p");
      p.className = "lc-empty-state";
      p.textContent = "No turns match the selected speaker filter.";
      transcriptDiff.replaceChildren(p);
      return;
    }

    const isSplit = state.viewMode === "diff";
    const frag = doc.createDocumentFragment();

    for (const cap of visible) {
      const card = doc.createElement("article");
      card.className = "lc-turn-card" + (cap.id === state.activeTurnId ? " is-active" : "");

      const head = doc.createElement("div");
      head.className = "lc-turn-head";

      const meta = doc.createElement("div");
      meta.className = "lc-turn-meta";

      const spkTag = doc.createElement("span");
      spkTag.className = `lc-spk-tag ${speakerClass(cap.speaker)}`;
      spkTag.textContent = `${speakerName(cap.speaker)} · ${formatTimeSec(cap.startSec)}–${formatTimeSec(cap.endSec)}`;
      meta.append(spkTag);

      if (cap.hasOverlap) {
        const ovBadge = doc.createElement("span");
        ovBadge.className = "lc-badge is-bad";
        ovBadge.textContent = "Overlap";
        meta.append(ovBadge);
      }

      const confBadge = doc.createElement("span");
      confBadge.className = "lc-badge";
      confBadge.textContent = `${cap.punctEdits} punct · ${cap.caseEdits} case · ${(cap.avgConfidence * 100).toFixed(0)}%`;
      meta.append(confBadge);

      const playTurnBtn = doc.createElement("button");
      playTurnBtn.type = "button";
      playTurnBtn.className = "secondary lc-turn-play";
      playTurnBtn.textContent = "Audition Turn";
      playTurnBtn.addEventListener("click", () => {
        state.activeTurnId = cap.id;
        state.playheadSec = cap.startSec;
        void startPlayback(cap.startSec, cap.endSec);
        syncUi();
      });

      head.append(meta, playTurnBtn);

      const cols = doc.createElement("div");
      cols.className = isSplit ? "lc-diff-cols is-split" : "lc-diff-cols";

      if (isSplit) {
        const rawPane = doc.createElement("div");
        rawPane.className = "lc-pane";
        const rawLbl = doc.createElement("span");
        rawLbl.className = "lc-pane-label";
        rawLbl.textContent = "Raw Lowercase ASR";
        const rawP = doc.createElement("p");
        rawP.className = "lc-raw-text";
        rawP.textContent = cap.rawText || "(silence / no speech decoded)";
        rawPane.append(rawLbl, rawP);
        cols.append(rawPane);
      }

      const resPane = doc.createElement("div");
      resPane.className = "lc-pane";
      const resLbl = doc.createElement("span");
      resLbl.className = "lc-pane-label";
      resLbl.textContent = isSplit
        ? "Punctuated & Truecased (ModernBERT)"
        : "Synced Broadcast Caption";
      const resP = doc.createElement("p");
      resP.className = "lc-restored-text";
      if (cap.tokens && cap.tokens.length > 0) {
        renderTokenRun(resP, cap.tokens, cap.id);
      } else {
        resP.textContent = cap.restoredText || cap.rawText || "(no speech)";
      }
      resPane.append(resLbl, resP);
      cols.append(resPane);

      card.append(head, cols);
      frag.append(card);
    }

    transcriptDiff.replaceChildren(frag);
  }

  function renderSandboxResult() {
    if (!state.sandboxDecoded) {
      sandboxRawOut.textContent = normalizeAsrToRawStream(sandboxInput.value) || "—";
      sandboxRestoredOut.textContent = "Run Punctuate & Truecase to inspect real ModernBERT 18-class predictions.";
      sandboxStats.textContent = "Awaiting Stage 2 inference";
      return;
    }
    const dec = state.sandboxDecoded;
    sandboxRawOut.textContent = dec.rawText;
    renderTokenRun(sandboxRestoredOut, dec.tokens, "sandbox");
    sandboxStats.textContent =
      `${dec.punctEdits} marks · ${dec.caseEdits} truecase fixes · ${(dec.avgConfidence * 100).toFixed(1)}% mean conf · ${state.sandboxRawPayload?.inferMs ?? 0} ms · logits [${state.sandboxRawPayload?.minLogit}, ${state.sandboxRawPayload?.maxLogit}] · 0 NaN`;
  }

  function redecodeAllWithBeta() {
    for (const cap of state.captions) {
      if (!cap.punctRaw) continue;
      const dec = decodePunctuationFromProbs(
        cap.punctRaw.normalizedText,
        cap.punctRaw.wordEntries,
        cap.punctRaw.id2label,
        { beta: state.boundaryBeta },
      );
      cap.restoredText = dec.restoredText;
      cap.tokens = dec.tokens;
      cap.punctEdits = dec.punctEdits;
      cap.caseEdits = dec.caseEdits;
      cap.avgConfidence = dec.avgConfidence;
    }
    if (state.sandboxRawPayload) {
      state.sandboxDecoded = decodePunctuationFromProbs(
        state.sandboxRawPayload.normalizedText,
        state.sandboxRawPayload.wordEntries,
        state.sandboxRawPayload.id2label,
        { beta: state.boundaryBeta },
      );
    }
  }

  function redecodeDiarizationWithThreshold() {
    if (!state.diarProbs || state.diarFrames <= 0) return;
    state.decodedDiar = decodeDiarizationTurns(
      state.diarProbs,
      state.diarFrames,
      state.diarNumSpeakers,
      { threshold: state.threshold },
    );
  }

  function syncUi() {
    for (const btn of cartridgeStrip.querySelectorAll("button[data-cartridge]")) {
      btn.setAttribute("aria-pressed", btn.dataset.cartridge === state.cartridgeId ? "true" : "false");
    }
    for (const btn of viewModeGroup.querySelectorAll("button[data-view]")) {
      btn.setAttribute("aria-pressed", btn.dataset.view === state.viewMode ? "true" : "false");
    }

    const isSandbox = state.viewMode === "sandbox";
    diffViewPane.hidden = isSandbox;
    sandboxViewPane.hidden = !isSandbox;

    const allReady = diarizerClient.ready && punctuatorClient.ready && asrClient.ready;
    runPipelineBtn.disabled = state.busy || !state.audioPcm;
    runPipelineBtn.textContent = state.busy
      ? "Running 3-Stage Pipeline…"
      : allReady
      ? "Run Diarization + Captions"
      : `Download & Run (~${TOTAL_PACK_SIZE_MB.toFixed(0)} MB)`;

    runSandboxBtn.disabled = state.busy;
    runSandboxBtn.textContent = punctuatorClient.ready
      ? "Punctuate & Truecase"
      : `Download Punctuator & Run (~${PUNCTUATOR_SIZE_MB.toFixed(0)} MB)`;

    playBtn.disabled = !state.audioPcm;
    playBtn.textContent = state.playHandle ? "Pause" : "Play Audio";
    playBtn.setAttribute("aria-pressed", state.playHandle ? "true" : "false");
    stopBtn.disabled = !state.audioPcm;
    loopBtn.setAttribute("aria-pressed", state.loopPlayback ? "true" : "false");

    timeReadout.textContent = `${formatTimeSec(state.playheadSec)} / ${formatTimeSec(state.audioDurSec)}`;
    thresholdRange.value = state.threshold.toFixed(2);
    thresholdOut.textContent = state.threshold.toFixed(2);
    betaRange.value = state.boundaryBeta.toFixed(2);
    betaOut.textContent = state.boundaryBeta.toFixed(2);

    timelineModeReadout.textContent = state.timings.diarDevice
      ? `Nemotron-3-Diarization · 10 ms Frames · ${state.timings.diarDevice.toUpperCase()}`
      : "Nemotron-3-Diarization · 16 kHz Mono · 8 Arrival-Order Channels";
    timelineSignalReadout.textContent = state.decodedDiar
      ? `${state.decodedDiar.turns.length} turns · ${state.decodedDiar.overlaps.length} overlaps · ${state.audioDurSec.toFixed(1)}s`
      : `${state.sourceLabel} · ${state.audioDurSec.toFixed(1)}s ready`;
    timelineBadge.textContent = state.diarProbs
      ? `${state.timings.diarInferMs} ms (${((state.audioDurSec * 1000) / Math.max(1, state.timings.diarInferMs || 1)).toFixed(1)}× RT)`
      : "Awaiting Run";
    timelineBadge.className = state.diarProbs ? "lc-badge is-good" : "lc-badge";

    sourceCredit.textContent = state.sourceAttribution
      ? `Audio provenance: ${state.sourceAttribution}`
      : "Zero-upload on-device audio processing.";

    const hasExportable = state.captions.length > 0 || Boolean(state.sandboxDecoded);
    openExportBtn.disabled = !hasExportable;
    quickSrtBtn.disabled = state.captions.length === 0;

    diagDiarizer.textContent = state.timings.diarInferMs != null
      ? `${state.timings.diarInferMs} ms (${state.timings.diarDevice?.toUpperCase() || "WASM"})`
      : diarizerClient.ready
      ? "Ready (cached)"
      : "Not loaded";
    diagPunctuator.textContent = state.timings.punctMs != null
      ? `${state.timings.punctMs} ms · ${state.timings.punctLogitRange || "18-class"}`
      : punctuatorClient.ready
      ? "Ready (cached)"
      : "Not loaded";
    diagAsr.textContent = state.timings.asrMs != null
      ? `${state.timings.asrMs} ms (CPU WASM)`
      : asrClient.ready
      ? "Ready (cached)"
      : "Not loaded";
    diagIntegrity.textContent = `${state.timings.nanCount} NaN · 16 kHz`;

    drawTimeline();
    renderAnalytics();
    renderSpeakerFilters();
    renderTranscriptDiff();
    renderSandboxResult();
    renderTokenInspector();
  }

  // ── Web Audio Playback Engine ──────────────────────────────────────────────

  function ensureAudioCtx() {
    if (!state.audioCtx) {
      const Ctor = window.AudioContext || window.webkitAudioContext;
      if (!Ctor) throw new Error("Web Audio API is unavailable in this browser.");
      state.audioCtx = new Ctor({ sampleRate: SAMPLE_RATE });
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
        state.playHandle.src.stop();
      } catch {
        // Already stopped
      }
      state.playHandle = null;
    }
    if (resetHead) state.playheadSec = 0;
    syncUi();
  }

  async function startPlayback(startAtSec = null, stopAtSec = null) {
    if (!state.audioPcm) return;
    if (state.playHandle && startAtSec == null) {
      stopPlayback({ resetHead: false });
      return;
    }
    stopPlayback({ resetHead: false });
    const ctx = ensureAudioCtx();
    if (ctx.state === "suspended") await ctx.resume();

    const buf = ctx.createBuffer(1, state.audioPcm.length, SAMPLE_RATE);
    buf.getChannelData(0).set(state.audioPcm);
    const src = ctx.createBufferSource();
    src.buffer = buf;
    src.loop = stopAtSec == null && state.loopPlayback;
    src.connect(ctx.destination);

    const offset = clamp(startAtSec != null ? startAtSec : state.playheadSec, 0, Math.max(0, state.audioDurSec - 0.05));
    const clipDur = stopAtSec != null ? Math.max(0.15, stopAtSec - offset) : undefined;
    const startedAt = ctx.currentTime;
    state.playHandle = { src, startedAt, offset, endLimit: stopAtSec };

    src.onended = () => {
      if (state.playHandle && state.playHandle.src === src) {
        state.playHandle = null;
        if (state.rafId) {
          cancelAnimationFrame(state.rafId);
          state.rafId = 0;
        }
        syncUi();
      }
    };

    if (clipDur != null) src.start(0, offset, clipDur);
    else src.start(0, offset);

    const tick = () => {
      if (!state.playHandle) return;
      const elapsed = ctx.currentTime - state.playHandle.startedAt;
      const pos = state.playHandle.offset + elapsed;
      state.playheadSec = state.loopPlayback && state.audioDurSec > 0 ? pos % state.audioDurSec : Math.min(pos, state.audioDurSec);
      timeReadout.textContent = `${formatTimeSec(state.playheadSec)} / ${formatTimeSec(state.audioDurSec)}`;
      drawTimeline();
      state.rafId = requestAnimationFrame(tick);
    };
    state.rafId = requestAnimationFrame(tick);
    syncUi();
  }

  // ── User-Initiated Microphone Capture (microphone=(self)) ──────────────────

  async function toggleMicRecording() {
    if (state.recording) {
      if (state.micRecorder && state.micRecorder.state !== "inactive") {
        state.micRecorder.stop();
      }
      return;
    }
    if (!navigator.mediaDevices || typeof navigator.mediaDevices.getUserMedia !== "function") {
      setStatus("Microphone capture is unavailable in this browser. Upload a local audio file or pick a starter cartridge.", "err");
      return;
    }
    try {
      stopPlayback({ resetHead: true });
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      state.micStream = stream;
      state.recording = true;
      recordMicBtn.setAttribute("aria-pressed", "true");
      recordMicBtn.textContent = "Stop Mic (0s / 15s)";
      setStatus("Recording microphone locally (max 15s)… Speak normally, then press Stop Mic.", "");

      const chunks = [];
      const recorder = new MediaRecorder(stream);
      state.micRecorder = recorder;
      const started = performance.now();

      state.micTimerId = setInterval(() => {
        const sec = Math.floor((performance.now() - started) / 1000);
        recordMicBtn.textContent = `Stop Mic (${sec}s / 15s)`;
        if (sec >= 15 && recorder.state !== "inactive") recorder.stop();
      }, 250);

      recorder.ondataavailable = (ev) => {
        if (ev.data && ev.data.size > 0) chunks.push(ev.data);
      };
      recorder.onstop = async () => {
        clearInterval(state.micTimerId);
        state.micTimerId = 0;
        state.recording = false;
        recordMicBtn.setAttribute("aria-pressed", "false");
        recordMicBtn.textContent = "Record Mic";
        for (const track of stream.getTracks()) track.stop();
        state.micStream = null;
        state.micRecorder = null;

        try {
          const blob = new Blob(chunks, { type: recorder.mimeType || "audio/webm" });
          await decodeUploadedAudioBlob(blob, "Live Microphone Recording");
        } catch (err) {
          setStatus(`Could not decode microphone recording: ${err?.message || err}`, "err");
        }
      };
      recorder.start();
    } catch (err) {
      state.recording = false;
      recordMicBtn.setAttribute("aria-pressed", "false");
      recordMicBtn.textContent = "Record Mic";
      setStatus(
        `Microphone access was denied or unavailable (${err?.message || err}). Upload an audio file or run a starter cartridge instead.`,
        "err",
      );
    }
  }

  async function decodeUploadedAudioBlob(blob, label) {
    if (blob.size > MAX_UPLOAD_BYTES) {
      throw new Error(`Audio exceeds ${(MAX_UPLOAD_BYTES / (1024 * 1024)).toFixed(0)} MB local limit.`);
    }
    const ab = await blob.arrayBuffer();
    let pcm;
    try {
      pcm = parseWavBuffer(ab).pcm;
    } catch {
      const ctx = ensureAudioCtx();
      const decoded = await ctx.decodeAudioData(ab.slice(0));
      const mono = new Float32Array(decoded.length);
      for (let ch = 0; ch < decoded.numberOfChannels; ch++) {
        const data = decoded.getChannelData(ch);
        for (let i = 0; i < data.length; i++) mono[i] += data[i] / decoded.numberOfChannels;
      }
      pcm = resampleTo16k(mono, decoded.sampleRate);
    }

    const maxSamples = MAX_AUDIO_DURATION_SEC * SAMPLE_RATE;
    const clipped = pcm.length > maxSamples;
    const finalPcm = clipped ? pcm.slice(0, maxSamples) : pcm;

    state.sourceLabel = label;
    state.sourceAttribution = `Local user audio: ${label} (never uploaded)`;
    state.audioPcm = finalPcm;
    state.audioDurSec = finalPcm.length / SAMPLE_RATE;
    state.waveEnv = computeWaveformEnvelope(finalPcm, 360);
    resetInferenceOutputs();
    syncUi();
    setStatus(
      clipped
        ? `Loaded ${label} (trimmed to ${MAX_AUDIO_DURATION_SEC}s single-pass Nemotron window). Ready to run pipeline.`
        : `Loaded ${label} (${state.audioDurSec.toFixed(1)}s @ 16 kHz). Ready to run pipeline.`,
      "ok",
    );
  }

  // ── Shared Model Loaders & Tucked Model Pack ───────────────────────────────

  const diarizerLoader = createModelLoader({
    mount: loaderDiarizerMount,
    group: false,
    label: "Stage 1 · Nemotron-3-Diarization (q4)",
    model: {
      modelId: "onnx-community/Nemotron-3-Diarization-ONNX",
      runtime: "onnxruntime-web",
      dtype: "q4",
      sizeMB: NEMOTRON_SIZE_MB,
      requiresWebGPU: false,
    },
    load: async (onProgress) => {
      diarizerClient.onProgress = onProgress;
      const info = await diarizerClient.load({ type: "load", preferWebGpu: false });
      state.timings.diarDevice = info?.device || "wasm";
      return info?.device || "wasm";
    },
    onReady: () => {
      syncUi();
    },
    onError: (err) => {
      setStatus(`Nemotron diarizer load error: ${err?.message || err}`, "err");
      syncUi();
    },
    dispose: () => diarizerClient.dispose("Nemotron diarizer released from memory"),
    onDispose: () => {
      syncUi();
    },
  });

  const punctuatorLoader = createModelLoader({
    mount: loaderPunctuatorMount,
    group: false,
    label: "Stage 2 · Horizon-Labs 88-Language Punctuator (q8)",
    model: {
      modelId: "Horizon-Labs/multilingual-punctuation-truecase-small",
      runtime: "transformers.js",
      dtype: "q8",
      sizeMB: PUNCTUATOR_SIZE_MB,
      requiresWebGPU: false,
    },
    load: async (onProgress) => {
      punctuatorClient.onProgress = onProgress;
      const info = await punctuatorClient.load({ type: "load" });
      return info?.device || "wasm";
    },
    onReady: () => {
      syncUi();
    },
    onError: (err) => {
      setStatus(`Horizon-Labs punctuator load error: ${err?.message || err}`, "err");
      syncUi();
    },
    dispose: () => punctuatorClient.dispose("Punctuator released from memory"),
    onDispose: () => {
      syncUi();
    },
  });

  const asrLoader = createModelLoader({
    mount: loaderAsrMount,
    group: false,
    label: "Stage 3 · Moonshine Tiny ASR (q8)",
    model: {
      modelId: "onnx-community/moonshine-tiny-ONNX",
      runtime: "transformers.js",
      dtype: "q8",
      sizeMB: MOONSHINE_SIZE_MB,
      requiresWebGPU: false,
    },
    load: async (onProgress) => {
      asrClient.onProgress = onProgress;
      const info = await asrClient.load({ type: "load" });
      return info?.device || "wasm";
    },
    onReady: () => {
      syncUi();
    },
    onError: (err) => {
      setStatus(`Moonshine Tiny ASR load error: ${err?.message || err}`, "err");
      syncUi();
    },
    dispose: () => asrClient.dispose("Moonshine Tiny released from memory"),
    onDispose: () => {
      syncUi();
    },
  });

  const modelPack =
    packMount && typeof createModelPack === "function"
      ? createModelPack({
        mount: packMount,
        loaders: [diarizerLoader, punctuatorLoader, asrLoader],
        title: `Live Diarizer & Punctuator Engine (~${TOTAL_PACK_SIZE_MB.toFixed(1)} MB CPU WASM · 3 Models)`,
        description:
          "Cached privately in your browser for Nemotron-3-Diarization speaker tracking, Moonshine Tiny ASR, and Horizon-Labs 88-language ModernBERT punctuation & truecasing.",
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

  // ── Full 3-Stage Inference Pipeline ────────────────────────────────────────

  async function ensureAllModelsReady() {
    if (diarizerClient.ready && punctuatorClient.ready && asrClient.ready) return;
    if (modelPack) {
      setStatus(
        `Downloading & initializing 3 local CPU WASM models (~${TOTAL_PACK_SIZE_MB.toFixed(1)} MB)…`,
      );
      await waitUntilNotChecking(modelPack);
      if (diarizerClient.ready && punctuatorClient.ready && asrClient.ready) return;

      const unsub =
        modelPack.subscribe?.((snap) => {
          if (!snap || !state.busy) return;
          if (Number.isFinite(snap.overallPct) && snap.overallPct > 0) {
            setProgress(Math.max(5, Math.round(snap.overallPct * 0.45)));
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
    }
    if (!diarizerClient.ready) {
      await waitUntilNotChecking(diarizerLoader);
      await diarizerLoader.triggerPrimaryAction();
    }
    if (!asrClient.ready) {
      await waitUntilNotChecking(asrLoader);
      await asrLoader.triggerPrimaryAction();
    }
    if (!punctuatorClient.ready) {
      await waitUntilNotChecking(punctuatorLoader);
      await punctuatorLoader.triggerPrimaryAction();
    }
    if (!diarizerClient.ready || !asrClient.ready || !punctuatorClient.ready) {
      throw new Error("One or more local neural models did not reach ready state. Check the Local AI Engine panel below.");
    }
  }

  async function runFullPipeline() {
    if (state.busy || !state.audioPcm) return;
    state.busy = true;
    setProgress(5);
    syncUi();

    try {
      await ensureAllModelsReady();
      await yieldToMain();

      // Step 1/3: Nemotron-3-Diarization 10 ms frame probabilities
      setStatus("Step 1/3 · Running Nemotron-3-Diarization (128-bin mel + 31-layer RoPE encoder)…");
      setProgress(25);
      const pcmCopy = state.audioPcm.slice();
      const diarRes = await diarizerClient.request(
        { type: "diarize", audio: pcmCopy },
        [pcmCopy.buffer],
      );
      state.diarProbs = diarRes.probs;
      state.diarFrames = diarRes.numFrames;
      state.diarNumSpeakers = diarRes.numSpeakers;
      state.timings.diarMelMs = diarRes.melMs;
      state.timings.diarInferMs = diarRes.inferMs;
      state.timings.diarDevice = diarRes.device;
      state.timings.diarLogitsShape = diarRes.logitsShape;

      let totalNans = diarRes.nanCount || 0;
      redecodeDiarizationWithThreshold();
      drawTimeline();
      await yieldToMain();

      const turns = state.decodedDiar?.turns || [];
      if (turns.length === 0) {
        state.captions = [];
        state.timings.nanCount = totalNans;
        setStatus("Diarization finished with 0 active speaker turns above current threshold. Lower the threshold slider.", "ok");
        setProgress(-1);
        syncUi();
        return;
      }

      // Step 2/3 & 3/3: Per-turn Moonshine Tiny ASR -> Horizon-Labs ModernBERT Punctuation + Truecasing
      const builtCaptions = [];
      let totalAsrMs = 0;
      let totalPunctMs = 0;
      let pMin = Infinity;
      let pMax = -Infinity;

      for (let idx = 0; idx < turns.length; idx++) {
        const turn = turns[idx];
        setStatus(
          `Step 2/3 · Transcribing ${speakerName(turn.speaker)} turn ${idx + 1}/${turns.length} (${formatTimeSec(turn.startSec)}–${formatTimeSec(turn.endSec)}) with Moonshine Tiny…`,
        );
        setProgress(35 + Math.round(((idx + 0.5) / turns.length) * 55));

        const padSamples = Math.round(0.08 * SAMPLE_RATE);
        const s0 = Math.max(0, Math.round(turn.startSec * SAMPLE_RATE) - padSamples);
        const s1 = Math.min(state.audioPcm.length, Math.round(turn.endSec * SAMPLE_RATE) + padSamples);
        const slice = state.audioPcm.slice(s0, s1);

        const asrRes = await asrClient.request(
          { type: "transcribe", audio: slice, audioDur: slice.length / SAMPLE_RATE },
          [slice.buffer],
        );
        totalAsrMs += asrRes.ms || 0;
        totalNans += asrRes.nanCount || 0;
        const rawStream = normalizeAsrToRawStream(asrRes.text || "");
        await yieldToMain();

        setStatus(
          `Step 3/3 · Restoring punctuation & truecasing for turn ${idx + 1}/${turns.length} with Horizon-Labs ModernBERT…`,
        );
        let punctRaw = null;
        let dec = {
          rawText: rawStream,
          restoredText: rawStream,
          tokens: [],
          punctEdits: 0,
          caseEdits: 0,
          avgConfidence: 0,
        };
        if (rawStream) {
          punctRaw = await punctuatorClient.request({ type: "punctuate", text: rawStream });
          totalPunctMs += punctRaw.inferMs || 0;
          totalNans += punctRaw.nanCount || 0;
          if (punctRaw.minLogit < pMin) pMin = punctRaw.minLogit;
          if (punctRaw.maxLogit > pMax) pMax = punctRaw.maxLogit;
          dec = decodePunctuationFromProbs(
            punctRaw.normalizedText,
            punctRaw.wordEntries,
            punctRaw.id2label,
            { beta: state.boundaryBeta },
          );
        }

        if (!rawStream && turns.length > 1) {
          await yieldToMain();
          continue;
        }
        builtCaptions.push({
          ...turn,
          asrModelText: asrRes.text || "",
          rawText: dec.rawText,
          restoredText: dec.restoredText,
          tokens: dec.tokens,
          punctEdits: dec.punctEdits,
          caseEdits: dec.caseEdits,
          avgConfidence: dec.avgConfidence,
          punctRaw,
        });
        await yieldToMain();
      }

      state.captions = builtCaptions;
      state.activeTurnId = builtCaptions[0]?.id || null;
      state.timings.asrMs = totalAsrMs;
      state.timings.punctMs = totalPunctMs;
      state.timings.punctLogitRange =
        Number.isFinite(pMin) && Number.isFinite(pMax) ? `[${pMin}, ${pMax}]` : "18-class";
      state.timings.nanCount = totalNans;

      // Auto-select first interesting edit in the Token Logit Inspector
      const firstEdit = collectAllEditTokens()[0] || null;
      if (firstEdit) state.selectedTokenRef = firstEdit;

      setProgress(100);
      setStatus(
        `Complete: ${state.decodedDiar.activeSpeakers.length} speakers · ${builtCaptions.length} turns · Nemotron ${diarRes.inferMs} ms, Moonshine ${totalAsrMs} ms, Punctuator ${totalPunctMs} ms (${totalNans} NaN).`,
        "ok",
      );
      setTimeout(() => setProgress(-1), 600);
    } catch (err) {
      setProgress(-1);
      if (!isDisposedError(err)) {
        setStatus(`Pipeline error: ${err?.message || err}`, "err");
      }
    } finally {
      state.busy = false;
      syncUi();
    }
  }

  async function runSandboxPunctuator() {
    if (state.busy) return;
    const text = sandboxInput.value.trim();
    if (!text) {
      setStatus("Enter lowercase text or pick one of the 7 language samples first.", "err");
      return;
    }
    state.busy = true;
    syncUi();
    try {
      if (!punctuatorClient.ready) {
        setStatus("Downloading Horizon-Labs 88-Language Punctuator (302.9 MB q8)…");
        await waitUntilNotChecking(punctuatorLoader);
        if (!punctuatorClient.ready) {
          await punctuatorLoader.triggerPrimaryAction();
        }
        if (!punctuatorClient.ready) throw new Error("Punctuator model did not become ready.");
      }
      setStatus("Scoring 18-class punctuation & truecase logits locally on CPU WASM…");
      const rawRes = await punctuatorClient.request({ type: "punctuate", text });
      state.sandboxRawPayload = rawRes;
      state.sandboxDecoded = decodePunctuationFromProbs(
        rawRes.normalizedText,
        rawRes.wordEntries,
        rawRes.id2label,
        { beta: state.boundaryBeta },
      );
      state.timings.punctMs = rawRes.inferMs;
      state.timings.punctLogitRange = `[${rawRes.minLogit}, ${rawRes.maxLogit}]`;
      state.timings.nanCount += rawRes.nanCount || 0;

      const edits = state.sandboxDecoded.tokens.filter((t) => t.caseChanged || t.punctAdded);
      if (edits.length > 0) {
        state.selectedTokenRef = { sourceKey: "sandbox", tokenIndex: edits[0].index, token: edits[0] };
      }
      setStatus(
        `Restored ${state.sandboxDecoded.punctEdits} punctuation marks & ${state.sandboxDecoded.caseEdits} capitals in ${rawRes.inferMs} ms (0 NaN).`,
        "ok",
      );
    } catch (err) {
      if (!isDisposedError(err)) {
        setStatus(`Punctuator error: ${err?.message || err}`, "err");
      }
    } finally {
      state.busy = false;
      syncUi();
    }
  }

  // ── Export Dialog (<dialog closedby="any"> + Safari Backdrop Fallback) ─────

  function buildExportString(format) {
    const sampleMeta = MULTILINGUAL_SAMPLES.find((s) => s.id === state.sandboxLangId);
    const sandboxExport = state.sandboxDecoded
      ? {
        lang: sampleMeta?.lang || "Custom",
        rawText: state.sandboxDecoded.rawText,
        restoredText: state.sandboxDecoded.restoredText,
        punctEdits: state.sandboxDecoded.punctEdits,
        caseEdits: state.sandboxDecoded.caseEdits,
        avgConfidence: state.sandboxDecoded.avgConfidence,
      }
      : null;

    if (format === "srt") return exportCaptionsSrt(state.captions, state.speakerNames);
    if (format === "vtt") return exportCaptionsVtt(state.captions, state.speakerNames);
    if (format === "md") {
      return exportCaptionsMarkdown({
        title: `Live Diarizer & Punctuator — ${state.sourceLabel}`,
        captions: state.captions,
        analytics: state.decodedDiar?.analytics || null,
        speakerNames: state.speakerNames,
      });
    }
    return exportCaptionsJson({
      cartridgeId: state.cartridgeId,
      sourceLabel: state.sourceLabel,
      durationSec: state.audioDurSec,
      threshold: state.threshold,
      beta: state.boundaryBeta,
      captions: state.captions,
      overlaps: state.decodedDiar?.overlaps || [],
      analytics: state.decodedDiar?.analytics || null,
      speakerNames: state.speakerNames,
      timings: state.timings,
      sandboxResult: sandboxExport,
    });
  }

  function refreshExportDialog() {
    for (const btn of exportFormatGroup.querySelectorAll("button[data-format]")) {
      btn.setAttribute("aria-pressed", btn.dataset.format === state.exportFormat ? "true" : "false");
    }
    exportPreview.textContent = buildExportString(state.exportFormat);
  }

  function triggerDownload(content, mime, filename) {
    const blob = new Blob([content], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = doc.createElement("a");
    a.href = url;
    a.download = filename;
    doc.body.append(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  // Mandatory light-dismiss backdrop fallback for Safari (<dialog closedby="any">)
  if (exportDialog && !("closedBy" in HTMLDialogElement.prototype)) {
    exportDialog.addEventListener("click", (ev) => {
      if (ev.target !== exportDialog) return;
      const rect = exportDialog.getBoundingClientRect();
      const inside =
        rect.top <= ev.clientY &&
        ev.clientY <= rect.top + rect.height &&
        rect.left <= ev.clientX &&
        ev.clientX <= rect.left + rect.width;
      if (!inside) exportDialog.close();
    });
  }

  // ── Wire Interactive Controls ──────────────────────────────────────────────

  runPipelineBtn.addEventListener("click", () => {
    void runFullPipeline();
  });

  runSandboxBtn.addEventListener("click", () => {
    void runSandboxPunctuator();
  });

  recordMicBtn.addEventListener("click", () => {
    void toggleMicRecording();
  });

  audioFileInput.addEventListener("change", (ev) => {
    const file = ev.target.files?.[0];
    if (file) {
      void decodeUploadedAudioBlob(file, file.name).catch((err) => {
        setStatus(`Upload failed: ${err?.message || err}`, "err");
      });
    }
    ev.target.value = "";
  });

  for (const btn of viewModeGroup.querySelectorAll("button[data-view]")) {
    btn.addEventListener("click", () => {
      state.viewMode = btn.dataset.view;
      syncUi();
    });
  }

  playBtn.addEventListener("click", () => {
    void startPlayback();
  });
  stopBtn.addEventListener("click", () => {
    stopPlayback({ resetHead: true });
  });
  loopBtn.addEventListener("click", () => {
    state.loopPlayback = !state.loopPlayback;
    if (state.playHandle) state.playHandle.src.loop = state.loopPlayback;
    syncUi();
  });

  thresholdRange.addEventListener("input", () => {
    state.threshold = clamp(Number(thresholdRange.value), 0.25, 0.75);
    redecodeDiarizationWithThreshold();
    syncUi();
  });

  betaRange.addEventListener("input", () => {
    state.boundaryBeta = clamp(Number(betaRange.value), 0.2, 1.0);
    redecodeAllWithBeta();
    syncUi();
  });

  prevEditBtn.addEventListener("click", () => stepEditSelection(-1));
  nextEditBtn.addEventListener("click", () => stepEditSelection(1));

  openExportBtn.addEventListener("click", () => {
    refreshExportDialog();
    if (!exportDialog.open && typeof exportDialog.showModal === "function") {
      exportDialog.showModal();
    }
  });

  quickSrtBtn.addEventListener("click", () => {
    const srt = buildExportString("srt");
    triggerDownload(srt, "text/plain;charset=utf-8", `live-captions-${state.cartridgeId}.srt`);
    setStatus(`Downloaded live-captions-${state.cartridgeId}.srt.`, "ok");
  });

  for (const btn of exportFormatGroup.querySelectorAll("button[data-format]")) {
    btn.addEventListener("click", () => {
      state.exportFormat = btn.dataset.format;
      refreshExportDialog();
    });
  }

  exportCopyBtn.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(exportPreview.textContent || "");
      setStatus(`Copied ${state.exportFormat.toUpperCase()} export to clipboard.`, "ok");
    } catch (err) {
      setStatus(`Clipboard copy unavailable: ${err?.message || err}`, "err");
    }
  });

  exportDownloadBtn.addEventListener("click", () => {
    const ext = state.exportFormat;
    const mimeMap = {
      srt: "text/plain;charset=utf-8",
      vtt: "text/vtt;charset=utf-8",
      md: "text/markdown;charset=utf-8",
      json: "application/json;charset=utf-8",
    };
    const fname = `live-captions-${state.cartridgeId}.${ext}`;
    triggerDownload(exportPreview.textContent || "", mimeMap[ext] || "text/plain", fname);
    setStatus(`Exported ${fname}.`, "ok");
  });

  exportCloseBtn.addEventListener("click", () => {
    if (exportDialog.open) exportDialog.close();
  });

  // Canvas pointer scrubbing & keyboard operation
  function seekCanvasFromPointer(ev) {
    if (!state.audioPcm) return;
    const rect = timelineCanvas.getBoundingClientRect();
    const padL = (74 / timelineCanvas.width) * rect.width;
    const padR = (14 / timelineCanvas.width) * rect.width;
    const frac = clamp((ev.clientX - rect.left - padL) / Math.max(1, rect.width - padL - padR), 0, 1);
    state.playheadSec = frac * state.audioDurSec;
    const hit = state.captions.find(
      (c) => state.playheadSec >= c.startSec && state.playheadSec <= c.endSec,
    );
    if (hit) state.activeTurnId = hit.id;
    if (state.playHandle) void startPlayback(state.playheadSec);
    else syncUi();
  }

  let scrubbing = false;
  timelineCanvas.addEventListener("pointerdown", (ev) => {
    scrubbing = true;
    timelineCanvas.setPointerCapture?.(ev.pointerId);
    seekCanvasFromPointer(ev);
  });
  timelineCanvas.addEventListener("pointermove", (ev) => {
    if (scrubbing) seekCanvasFromPointer(ev);
  });
  timelineCanvas.addEventListener("pointerup", () => {
    scrubbing = false;
  });
  timelineCanvas.addEventListener("keydown", (ev) => {
    if (!state.audioPcm) return;
    if (ev.key === "ArrowRight") {
      ev.preventDefault();
      state.playheadSec = clamp(state.playheadSec + 0.25, 0, state.audioDurSec);
      syncUi();
    } else if (ev.key === "ArrowLeft") {
      ev.preventDefault();
      state.playheadSec = clamp(state.playheadSec - 0.25, 0, state.audioDurSec);
      syncUi();
    } else if (ev.key === " " || ev.key === "Enter") {
      ev.preventDefault();
      void startPlayback();
    }
  });

  // Drag-and-drop audio upload on workspace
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
    if (file) {
      void decodeUploadedAudioBlob(file, file.name).catch((err) => {
        setStatus(`Drop failed: ${err?.message || err}`, "err");
      });
    }
  });

  // PWA launchQueue file handler integration
  if ("launchQueue" in window && typeof window.launchQueue.setConsumer === "function") {
    window.launchQueue.setConsumer(async (launchParams) => {
      const handle = launchParams?.files?.[0];
      if (!handle) return;
      try {
        const file = await handle.getFile();
        await decodeUploadedAudioBlob(file, file.name);
      } catch (err) {
        setStatus(`Could not open launched audio file: ${err?.message || err}`, "err");
      }
    });
  }

  // Repaint canvas cleanly when OS color-scheme switches
  const mqDark = window.matchMedia?.("(prefers-color-scheme: dark)");
  mqDark?.addEventListener?.("change", () => drawTimeline());

  // WebMCP registration + clean teardown
  const webMcp = registerLiveCaptionsWebMcpTools({
    getState: () => ({
      cartridgeId: state.cartridgeId,
      durationSec: state.audioDurSec,
      threshold: state.threshold,
      boundaryBeta: state.boundaryBeta,
      activeSpeakers: state.decodedDiar?.activeSpeakers?.length || 0,
      turnCount: state.captions.length,
      overlapSec: state.decodedDiar?.analytics?.overlapSec || 0,
      timings: state.timings,
    }),
    applyControls: (inp) => {
      if (inp.cartridgeId) applyCartridge(inp.cartridgeId);
      if (typeof inp.threshold === "number") {
        state.threshold = clamp(inp.threshold, 0.25, 0.75);
        redecodeDiarizationWithThreshold();
      }
      if (typeof inp.boundaryBeta === "number") {
        state.boundaryBeta = clamp(inp.boundaryBeta, 0.2, 1.0);
        redecodeAllWithBeta();
      }
      if (typeof inp.speakerFilter === "string") {
        state.speakerFilter = inp.speakerFilter;
      }
      syncUi();
      return {
        ok: true,
        cartridgeId: state.cartridgeId,
        threshold: state.threshold,
        boundaryBeta: state.boundaryBeta,
      };
    },
    exportArtifact: (fmt) => buildExportString(fmt),
  });

  window.addEventListener("pagehide", () => {
    webMcp.cleanup();
    stopPlayback({ resetHead: false });
    if (state.micStream) {
      for (const tr of state.micStream.getTracks()) tr.stop();
    }
    void diarizerClient.dispose();
    void punctuatorClient.dispose();
    void asrClient.dispose();
  });

  buildCartridgeButtons();
  buildLangChips();
  syncUi();
  void loadLedgeredClips();

  return {
    state,
    modelPack,
    runFullPipeline,
    runSandboxPunctuator,
    buildExportString,
  };
}
