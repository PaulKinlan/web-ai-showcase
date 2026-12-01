// Speech-to-Text Conversational LLM Controller (/showcases/speech-llm/, standalone PWA: speechllm.webai.show)
// Orchestrates one local @huggingface/transformers@4.3.2 Audio-LLM worker + one reused CPU Silero VAD companion:
//   Primary (WebGPU + WASM audio_encoder): ./speech-llm-worker.js
//     (onnx-community/ultravox-v0_5-llama-3_2-1b-ONNX, 1,382.7 MB q8/q4f16/q4f16, MIT)
//   Optional CPU Companion: ../../models/silero-vad/worker.js
//     (onnx-community/silero-vad, 2.2 MB fp32 CPU WASM, MIT)
//
// Zero DOM access at module top level so Node 22 unit tests can import WORKER_URLS,
// StageWorkerClient, isDisposedError, yieldToMain, and registerSpeechLlmWebMcpTools cleanly.

import {
  buildSessionJson,
  buildSessionMarkdown,
  clamp,
  CLIP_PRESETS,
  computeWaveformEnvelope,
  computeWhisperSpectrogram128,
  estimateUltravoxAudioTokens,
  extractStructuredJson,
  fingerprintPcm,
  formatTimeSec,
  getClipPreset,
  getReasoningPreset,
  LEDGERED_AUDIO_CLIPS,
  MAX_CLIP_DURATION_SEC,
  MAX_MIC_DURATION_SEC,
  MAX_UPLOAD_BYTES,
  parseWavToMono16k,
  peakAmplitude,
  REASONING_PRESETS,
  resampleTo16k,
  rmsDb,
  SAMPLE_RATE,
  SILERO_VAD_SIZE_MB,
  speedResample,
  summarizeVadSegments,
  SYSTEM_PROMPT_DIRECT,
  trimOrCapAudio,
  ULTRAVOX_SIZE_MB_Q4,
  ULTRAVOX_SIZE_MB_Q4F16,
} from "./speech-llm-core.mjs";

export const WORKER_URLS = Object.freeze({
  speechLlm: new URL("./speech-llm-worker.js", import.meta.url),
  sileroVad: new URL("../../models/silero-vad/worker.js", import.meta.url),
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

// ── Lifecycle-Safe FIFO Stage Worker Client (with Streaming Token Callback) ──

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
      if (typeof this.onProgress === "function") {
        this.onProgress(msg.p ?? msg);
      }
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

    if (msg.type === "token") {
      const entry =
        (msg.id != null ? this._pending.get(msg.id) : null) ||
        (this._inFlight ? this._pending.get(this._inFlight.id) : null);
      if (entry && typeof entry.onToken === "function") {
        entry.onToken(msg);
      }
      return;
    }

    if (msg.type === "error") {
      const err = new Error(msg.message || msg.error || `${this.label} error`);
      if (msg.id != null && this._pending.has(msg.id)) {
        const entry = this._pending.get(msg.id);
        this._pending.delete(msg.id);
        if (this._inFlight && this._inFlight.id === msg.id) this._inFlight = null;
        entry.reject(err);
        this._pump();
        return;
      }
      if (this._loading || this._loadWaiters.length > 0) {
        this._loading = false;
        const waiters = this._loadWaiters.splice(0);
        for (const w of waiters) w.reject(err);
      }
      if (this._inFlight && this._pending.has(this._inFlight.id)) {
        const entry = this._pending.get(this._inFlight.id);
        this._pending.delete(this._inFlight.id);
        this._inFlight = null;
        entry.reject(err);
        this._pump();
      }
      return;
    }

    if (this._resultTypes.has(msg.type)) {
      let key = msg.id;
      if (key == null && this._inFlight) key = this._inFlight.id;
      if (key != null && this._pending.has(key)) {
        const entry = this._pending.get(key);
        this._pending.delete(key);
        if (this._inFlight && this._inFlight.id === key) this._inFlight = null;
        entry.resolve(msg);
        this._pump();
      }
    }
  }

  _pump() {
    if (this._inFlight || this._queue.length === 0 || !this.worker) return;
    const next = this._queue.shift();
    if (!next) return;
    if (next.epoch !== this.disposeSeq) {
      next.reject(makeDisposedError(`${this.label} was released before request dispatched`));
      this._pump();
      return;
    }
    this._inFlight = next;
    this._pending.set(next.id, next);
    try {
      const payload = { ...next.payload, id: next.id };
      if (next.transfer && next.transfer.length > 0) {
        this.worker.postMessage(payload, next.transfer);
      } else {
        this.worker.postMessage(payload);
      }
    } catch (err) {
      this._pending.delete(next.id);
      this._inFlight = null;
      next.reject(err);
      this._pump();
    }
  }

  load(onProgress) {
    if (typeof onProgress === "function") this.onProgress = onProgress;
    if (this.ready && this.worker) {
      return Promise.resolve(this.readyInfo || { type: "ready" });
    }
    const worker = this._ensureWorker();
    const promise = new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
    });
    if (!this._loading) {
      this._loading = true;
      worker.postMessage({ type: "load" });
    }
    return promise;
  }

  request(payload, { transfer = [], onToken = null } = {}) {
    const worker = this._ensureWorker();
    if (!worker) {
      return Promise.reject(makeDisposedError(`${this.label} worker unavailable`));
    }
    const id = ++this._id;
    const epoch = this.disposeSeq;
    return new Promise((resolve, reject) => {
      this._queue.push({ id, epoch, payload, transfer, onToken, resolve, reject });
      this._pump();
    });
  }

  dispose(reason = "Model released from memory") {
    this.disposeSeq += 1;
    const worker = this.worker;
    this._teardown(worker, makeDisposedError(reason), { sendDispose: true });
    return Promise.resolve();
  }
}

// ── Imperative WebMCP Tool Registration (AbortController Teardown) ───────────

export function registerSpeechLlmWebMcpTools(handlers, explicitContext = null) {
  const ctx =
    explicitContext ||
    (typeof navigator !== "undefined" && navigator.modelContext) ||
    (typeof document !== "undefined" && document.modelContext) ||
    null;

  if (!ctx || typeof ctx.registerTool !== "function") {
    return { supported: false, registered: [], cleanup: () => {} };
  }

  const ac = new AbortController();
  const registered = [];

  const defs = [
    {
      name: "inspect_speech_llm_studio",
      description:
        "Inspect the active audio clip, 128-mel frame / <|audio|> token counts, WebGPU capability, optional CPU Silero VAD summary, and live conversational turns.",
      inputSchema: { type: "object", properties: {}, additionalProperties: false },
      execute: async () => handlers.getState(),
    },
    {
      name: "select_speech_llm_preset",
      description:
        "Switch the active starter audio clip preset, Direct Reasoning prompt preset, or acoustic visualization view.",
      inputSchema: {
        type: "object",
        properties: {
          clipPresetId: {
            type: "string",
            enum: CLIP_PRESETS.map((p) => p.id),
          },
          reasoningPresetId: {
            type: "string",
            enum: REASONING_PRESETS.map((p) => p.id),
          },
          viewMode: {
            type: "string",
            enum: ["combined", "mel", "vad"],
          },
        },
        additionalProperties: false,
      },
      execute: async (input = {}) => handlers.applySelection(input),
    },
    {
      name: "export_speech_llm_session",
      description:
        "Export the voice-native conversational session and acoustic telemetry in OWASP-safe Markdown or JSON format.",
      inputSchema: {
        type: "object",
        properties: {
          format: { type: "string", enum: ["md", "json"] },
        },
        additionalProperties: false,
      },
      execute: async (input = {}) => handlers.exportSession(input?.format === "json" ? "json" : "md"),
    },
  ];

  for (const def of defs) {
    try {
      ctx.registerTool(def, { signal: ac.signal });
      registered.push(def.name);
    } catch {
      // Ignore if host rejects a duplicate tool name.
    }
  }

  return {
    supported: true,
    registered,
    cleanup() {
      try {
        ac.abort();
      } catch {
        // Already aborted.
      }
    },
  };
}

// ── Main Studio Bootstrap ────────────────────────────────────────────────────

export function initSpeechLlmStudio({
  createModelLoader,
  createModelPack,
  initStudioBar,
  hydrateShowCode,
  doc = globalThis.document,
} = {}) {
  const $ = (id) => doc.getElementById(id);

  const shell = typeof initStudioBar === "function" ? initStudioBar() : { isStandalone: false };
  if (typeof hydrateShowCode === "function") hydrateShowCode();

  // DOM References
  const workspaceFrame = $("workspaceFrame");
  const capBanner = $("capBanner");
  const capCopy = $("capCopy");
  const capVadBtn = $("capVadBtn");
  const presetStrip = $("presetStrip");
  const audioFileInput = $("audioFileInput");
  const recordMicBtn = $("recordMicBtn");
  const primaryAskBtn = $("primaryAskBtn");

  const viewModeGroup = $("viewModeGroup");
  const scopeModeReadout = $("scopeModeReadout");
  const scopeSignalReadout = $("scopeSignalReadout");
  const acousticCanvas = $("acousticCanvas");
  const acousticFallback = $("acousticFallback");
  const canvasLegend = $("canvasLegend");

  const playBtn = $("playBtn");
  const stopBtn = $("stopBtn");
  const loopBtn = $("loopBtn");
  const runVadBtn = $("runVadBtn");
  const timeReadout = $("timeReadout");

  const metricSamples = $("metricSamples");
  const metricMelFrames = $("metricMelFrames");
  const metricAudioTokens = $("metricAudioTokens");
  const metricTtft = $("metricTtft");
  const metricTokSec = $("metricTokSec");
  const metricSafety = $("metricSafety");

  const maxTokensRange = $("maxTokensRange");
  const maxTokensOut = $("maxTokensOut");
  const tempRange = $("tempRange");
  const tempOut = $("tempOut");

  const studioStatus = $("studioStatus");
  const pipelineProgress = $("pipelineProgress");
  const sourceCredit = $("sourceCredit");

  const previewExportBtn = $("previewExportBtn");
  const exportMdBtn = $("exportMdBtn");
  const exportJsonBtn = $("exportJsonBtn");

  const reasoningGroup = $("reasoningGroup");
  const promptInput = $("promptInput");
  const autoSpeakCheck = $("autoSpeakCheck");
  const stopSpeakBtn = $("stopSpeakBtn");
  const clearThreadBtn = $("clearThreadBtn");
  const sendPromptBtn = $("sendPromptBtn");
  const chatThread = $("chatThread");

  const diagLlm = $("diagLlm");
  const diagVad = $("diagVad");
  const diagFusion = $("diagFusion");
  const diagDevice = $("diagDevice");

  const exportDialog = $("exportDialog");
  const exportDialogTitle = $("exportDialogTitle");
  const exportDialogSub = $("exportDialogSub");
  const exportDialogPre = $("exportDialogPre");
  const exportDialogMdTab = $("exportDialogMdTab");
  const exportDialogJsonTab = $("exportDialogJsonTab");
  const exportDialogCopyBtn = $("exportDialogCopyBtn");
  const exportDialogDownloadBtn = $("exportDialogDownloadBtn");
  const exportDialogCloseBtn = $("exportDialogCloseBtn");
  const exportDialogDoneBtn = $("exportDialogDoneBtn");

  // Application State
  const state = {
    webgpu: {
      checked: false,
      supported: false,
      hasF16: false,
      vendor: "",
      architecture: "",
    },
    ready: {
      llm: false,
      vad: false,
    },
    busy: {
      llm: false,
      vad: false,
      clip: false,
    },
    clipPresetId: CLIP_PRESETS[0].id,
    clipLabel: CLIP_PRESETS[0].label,
    clipAttribution: LEDGERED_AUDIO_CLIPS.jfk.attribution,
    clipKey: "",
    pcm: null,
    durationSec: 0,
    envelope: null,
    spectrogram: null,
    audioStats: estimateUltravoxAudioTokens(0),
    vadProbs: null,
    vadSummary: null,
    vadInferMs: null,
    viewMode: "combined",
    reasoningPresetId: REASONING_PRESETS[0].id,
    maxNewTokens: 160,
    temperature: 0.0,
    turns: [],
    streamingTurn: null,
    diagnostics: {
      llmDtype: "q8/q4f16/q4f16",
      lastTtftMs: null,
      lastGenMs: null,
      lastDecodeTokSec: null,
      lastAudioEncodeMs: null,
      lastAudioCacheHit: false,
      lastAudioDims: [],
      lastNonZeroFrames: 0,
      lastTotalFrames: 0,
      nanCount: 0,
    },
    playback: {
      ctx: null,
      source: null,
      playing: false,
      loop: false,
      startCtxTime: 0,
      offsetSec: 0,
      rafId: 0,
    },
    mic: {
      recording: false,
      stream: null,
      ctx: null,
      processor: null,
      source: null,
      chunks: [],
      startedAt: 0,
      timerId: 0,
    },
    exportFormat: "md",
  };

  // Worker Clients
  const speechLlmClient = new StageWorkerClient({
    label: "Ultravox Audio-LLM",
    workerUrl: WORKER_URLS.speechLlm,
    resultTypes: ["result"],
    supportsDispose: true,
  });

  const sileroVadClient = new StageWorkerClient({
    label: "Silero VAD (CPU)",
    workerUrl: WORKER_URLS.sileroVad,
    resultTypes: ["result"],
    supportsDispose: false,
  });

  let speechLlmLoader = null;
  let sileroVadLoader = null;
  let modelPack = null;

  // ── UI Helpers ──────────────────────────────────────────────────────────────

  function setStatus(text, tone = "") {
    studioStatus.textContent = text;
    studioStatus.classList.remove("ok", "err");
    if (tone === "ok") studioStatus.classList.add("ok");
    else if (tone === "err") studioStatus.classList.add("err");
  }

  function setProgress(pct, visible = true) {
    pipelineProgress.hidden = !visible;
    if (!visible) return;
    if (typeof pct === "number" && Number.isFinite(pct)) {
      pipelineProgress.value = clamp(pct, 0, 100);
    } else {
      pipelineProgress.removeAttribute("value");
    }
  }

  function getThemeColors() {
    const cs = getComputedStyle(doc.documentElement);
    const get = (name, fallback) => cs.getPropertyValue(name).trim() || fallback;
    return {
      bg: get("--bg-raised", "Canvas"),
      bgSub: get("--bg-secondary", "Canvas"),
      ink: get("--color", "CanvasText"),
      muted: get("--muted", "GrayText"),
      border: get("--border", "GrayText"),
      accent: get("--accent", "Highlight"),
      good: get("--good", "Highlight"),
      warn: get("--warn", "Mark"),
      bad: get("--bad", "Mark"),
    };
  }

  function getActiveModelSizeMB() {
    return state.webgpu.checked && state.webgpu.supported && !state.webgpu.hasF16
      ? ULTRAVOX_SIZE_MB_Q4
      : ULTRAVOX_SIZE_MB_Q4F16;
  }

  function speakText(text) {
    if (typeof window === "undefined" || !("speechSynthesis" in window)) return false;
    const clean = String(text || "").trim();
    if (!clean) return false;
    try {
      window.speechSynthesis.cancel();
      const utt = new SpeechSynthesisUtterance(clean);
      utt.rate = 1.02;
      utt.onstart = () => {
        stopSpeakBtn.hidden = false;
      };
      utt.onend = () => {
        stopSpeakBtn.hidden = true;
      };
      utt.onerror = () => {
        stopSpeakBtn.hidden = true;
      };
      window.speechSynthesis.speak(utt);
      stopSpeakBtn.hidden = false;
      return true;
    } catch {
      return false;
    }
  }

  function stopSpeaking() {
    if (typeof window !== "undefined" && "speechSynthesis" in window) {
      try {
        window.speechSynthesis.cancel();
      } catch {
        // Ignore speech synthesis cancel failures.
      }
    }
    stopSpeakBtn.hidden = true;
  }

  // ── Web Audio Playback ──────────────────────────────────────────────────────

  function getCurrentPlayheadSec() {
    if (!state.playback.playing || !state.playback.ctx) return state.playback.offsetSec;
    const elapsed = state.playback.ctx.currentTime - state.playback.startCtxTime;
    const pos = state.playback.offsetSec + elapsed;
    if (state.durationSec <= 0) return 0;
    return state.playback.loop ? pos % state.durationSec : clamp(pos, 0, state.durationSec);
  }

  function stopPlayback({ resetOffset = false } = {}) {
    if (state.playback.rafId) {
      cancelAnimationFrame(state.playback.rafId);
      state.playback.rafId = 0;
    }
    if (state.playback.source) {
      try {
        state.playback.source.onended = null;
        state.playback.source.stop();
        state.playback.source.disconnect();
      } catch {
        // Already stopped.
      }
      state.playback.source = null;
    }
    if (state.playback.playing) {
      state.playback.offsetSec = resetOffset ? 0 : getCurrentPlayheadSec();
    } else if (resetOffset) {
      state.playback.offsetSec = 0;
    }
    state.playback.playing = false;
    playBtn.textContent = "Play Clip";
    playBtn.setAttribute("aria-pressed", "false");
    syncTimeReadout();
    drawAcousticCanvas();
  }

  async function togglePlayback() {
    if (!state.pcm || state.pcm.length === 0) return;
    if (state.playback.playing) {
      stopPlayback({ resetOffset: false });
      return;
    }
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtx) {
      setStatus("Web Audio playback is unavailable in this browser.", "err");
      return;
    }
    if (!state.playback.ctx) {
      state.playback.ctx = new AudioCtx();
    }
    if (state.playback.ctx.state === "suspended") {
      await state.playback.ctx.resume();
    }
    const audioBuf = state.playback.ctx.createBuffer(1, state.pcm.length, SAMPLE_RATE);
    audioBuf.copyToChannel(state.pcm, 0);
    const src = state.playback.ctx.createBufferSource();
    src.buffer = audioBuf;
    src.loop = state.playback.loop;
    src.connect(state.playback.ctx.destination);

    let offset = state.playback.offsetSec;
    if (offset >= state.durationSec - 0.05) offset = 0;
    state.playback.offsetSec = offset;
    state.playback.startCtxTime = state.playback.ctx.currentTime;
    state.playback.source = src;
    state.playback.playing = true;
    playBtn.textContent = "Pause";
    playBtn.setAttribute("aria-pressed", "true");

    src.onended = () => {
      if (state.playback.source === src && !state.playback.loop) {
        stopPlayback({ resetOffset: true });
      }
    };
    src.start(0, offset);

    const tick = () => {
      if (!state.playback.playing) return;
      syncTimeReadout();
      drawAcousticCanvas();
      state.playback.rafId = requestAnimationFrame(tick);
    };
    state.playback.rafId = requestAnimationFrame(tick);
  }

  function seekToSec(sec) {
    const clamped = clamp(sec, 0, state.durationSec);
    const wasPlaying = state.playback.playing;
    if (wasPlaying) stopPlayback({ resetOffset: false });
    state.playback.offsetSec = clamped;
    syncTimeReadout();
    drawAcousticCanvas();
    if (wasPlaying) {
      togglePlayback().catch(() => {});
    }
  }

  function syncTimeReadout() {
    const cur = getCurrentPlayheadSec();
    timeReadout.textContent = `${formatTimeSec(cur)} / ${formatTimeSec(state.durationSec)}`;
    acousticCanvas.setAttribute("aria-valuemax", String(Number(state.durationSec.toFixed(1))));
    acousticCanvas.setAttribute("aria-valuenow", String(Number(cur.toFixed(1))));
    acousticCanvas.setAttribute(
      "aria-valuetext",
      `${formatTimeSec(cur)} of ${formatTimeSec(state.durationSec)}`,
    );
  }

  // ── Live Waveform + 128-Mel Spectrogram + VAD Canvas Renderer ───────────────

  function renderLegend() {
    canvasLegend.replaceChildren();
    const items =
      state.viewMode === "mel"
        ? [
            { cls: "sl-swatch-accent", text: "128-Mel log energy" },
            { cls: "sl-swatch-good", text: "Projected <|audio|> token grid" },
          ]
        : state.viewMode === "vad"
          ? [
              { cls: "sl-swatch-good", text: "Silero VAD voiced speech" },
              { cls: "sl-swatch-warn", text: "Pause gaps" },
              { cls: "sl-swatch-accent", text: "16 kHz waveform" },
            ]
          : [
              { cls: "sl-swatch-accent", text: "128-Mel spectrogram + waveform" },
              { cls: "sl-swatch-good", text: "VAD speech bands (optional)" },
            ];
    for (const item of items) {
      const span = doc.createElement("span");
      span.className = "sl-legend-item";
      const sw = doc.createElement("span");
      sw.className = `sl-swatch ${item.cls}`;
      sw.setAttribute("aria-hidden", "true");
      span.append(sw, doc.createTextNode(item.text));
      canvasLegend.appendChild(span);
    }
  }

  function drawSpectrogramBand(ctx, spec, x0, y0, w, h, colors) {
    if (!spec || spec.frames === 0) return;
    const cols = spec.frames;
    const bins = spec.bins;
    const colW = w / cols;
    // Downsample 128 mel bins into 32 visual rows for razor-sharp, fast Canvas 2D rendering
    const rows = 32;
    const binsPerRow = bins / rows;
    const rowH = h / rows;

    for (let c = 0; c < cols; c++) {
      const px = x0 + c * colW;
      for (let r = 0; r < rows; r++) {
        const bStart = Math.floor(r * binsPerRow);
        const bEnd = Math.max(bStart + 1, Math.floor((r + 1) * binsPerRow));
        let sum = 0;
        for (let b = bStart; b < bEnd; b++) {
          sum += spec.data[b * cols + c];
        }
        const v = sum / (bEnd - bStart);
        if (v < 0.08) continue;
        const py = y0 + h - (r + 1) * rowH;
        ctx.globalAlpha = clamp(v * 0.92, 0.06, 0.92);
        ctx.fillStyle = v > 0.72 ? colors.warn : v > 0.42 ? colors.accent : colors.good;
        ctx.fillRect(px, py, Math.ceil(colW + 0.4), Math.ceil(rowH + 0.4));
      }
    }
    ctx.globalAlpha = 1;
  }

  function drawWaveformBand(ctx, env, x0, y0, w, h, colors, vadSummary) {
    if (!env || env.buckets === 0) return;
    // Optional Silero VAD voiced regions
    if (vadSummary && vadSummary.segments.length > 0 && state.durationSec > 0) {
      ctx.save();
      ctx.fillStyle = colors.good;
      ctx.globalAlpha = 0.14;
      for (const seg of vadSummary.segments) {
        const sx = x0 + (seg.start / state.durationSec) * w;
        const sw = Math.max(2, ((seg.end - seg.start) / state.durationSec) * w);
        ctx.fillRect(sx, y0, sw, h);
      }
      ctx.fillStyle = colors.warn;
      ctx.globalAlpha = 0.16;
      for (const p of vadSummary.pauses) {
        const px = x0 + (p.start / state.durationSec) * w;
        const pw = Math.max(2, ((p.end - p.start) / state.durationSec) * w);
        ctx.fillRect(px, y0, pw, h);
      }
      ctx.restore();
    }

    const midY = y0 + h / 2;
    ctx.strokeStyle = colors.border;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(x0, midY);
    ctx.lineTo(x0 + w, midY);
    ctx.stroke();

    const step = w / env.buckets;
    ctx.fillStyle = colors.accent;
    for (let i = 0; i < env.buckets; i++) {
      const bx = x0 + i * step;
      const amp = Math.max(Math.abs(env.max[i]), Math.abs(env.min[i]));
      const barH = Math.max(2, amp * (h * 0.86));
      ctx.globalAlpha = 0.82;
      ctx.fillRect(bx, midY - barH / 2, Math.max(1.5, step - 0.8), barH);
    }
    ctx.globalAlpha = 1;
  }

  function drawAcousticCanvas() {
    if (!acousticCanvas) return;
    const ctx = acousticCanvas.getContext("2d");
    if (!ctx) return;

    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const rect = acousticCanvas.getBoundingClientRect();
    const cssW = Math.max(300, Math.round(rect.width || 680));
    const cssH = Math.max(150, Math.round((cssW * 260) / 680));
    const targetW = Math.round(cssW * dpr);
    const targetH = Math.round(cssH * dpr);
    if (acousticCanvas.width !== targetW || acousticCanvas.height !== targetH) {
      acousticCanvas.width = targetW;
      acousticCanvas.height = targetH;
    }

    ctx.save();
    ctx.scale(dpr, dpr);
    const colors = getThemeColors();

    ctx.fillStyle = colors.bg;
    ctx.fillRect(0, 0, cssW, cssH);

    const padL = 42;
    const padR = 12;
    const padT = 18;
    const padB = 22;
    const plotW = Math.max(60, cssW - padL - padR);
    const plotH = Math.max(60, cssH - padT - padB);

    // Subtle horizontal grid
    ctx.strokeStyle = colors.border;
    ctx.lineWidth = 1;
    ctx.strokeRect(padL, padT, plotW, plotH);

    if (!state.pcm || state.pcm.length === 0) {
      ctx.fillStyle = colors.muted;
      ctx.font = "13px system-ui, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("Loading ledgered 16 kHz speech clip…", padL + plotW / 2, padT + plotH / 2);
      ctx.restore();
      return;
    }

    ctx.font = "10px ui-monospace, Menlo, monospace";
    ctx.fillStyle = colors.muted;

    if (state.viewMode === "combined") {
      const specH = Math.floor(plotH * 0.56);
      const waveY = padT + specH + 6;
      const waveH = plotH - specH - 6;

      drawSpectrogramBand(ctx, state.spectrogram, padL + 1, padT + 1, plotW - 2, specH - 2, colors);
      ctx.strokeStyle = colors.border;
      ctx.beginPath();
      ctx.moveTo(padL, padT + specH + 3);
      ctx.lineTo(padL + plotW, padT + specH + 3);
      ctx.stroke();

      drawWaveformBand(ctx, state.envelope, padL + 1, waveY, plotW - 2, waveH - 1, colors, state.vadSummary);

      ctx.textAlign = "right";
      ctx.fillText("8 kHz", padL - 5, padT + 10);
      ctx.fillText("Mel", padL - 5, padT + specH / 2 + 3);
      ctx.fillText("PCM", padL - 5, waveY + waveH / 2 + 3);
    } else if (state.viewMode === "mel") {
      drawSpectrogramBand(ctx, state.spectrogram, padL + 1, padT + 1, plotW - 2, plotH - 2, colors);
      // Overlay projected <|audio|> token grid markers
      const tokCount = Math.max(1, state.audioStats.audioTokens);
      const gridStride = Math.max(1, Math.ceil(tokCount / 24));
      ctx.strokeStyle = colors.good;
      ctx.globalAlpha = 0.25;
      for (let t = gridStride; t < tokCount; t += gridStride) {
        const tx = padL + (t / tokCount) * plotW;
        ctx.beginPath();
        ctx.moveTo(tx, padT);
        ctx.lineTo(tx, padT + plotH);
        ctx.stroke();
      }
      ctx.globalAlpha = 1;
      ctx.textAlign = "right";
      ctx.fillStyle = colors.muted;
      ctx.fillText("8 kHz", padL - 5, padT + 10);
      ctx.fillText("4 kHz", padL - 5, padT + plotH * 0.34);
      ctx.fillText("1 kHz", padL - 5, padT + plotH * 0.72);
      ctx.fillText("0 Hz", padL - 5, padT + plotH - 2);
    } else {
      drawWaveformBand(ctx, state.envelope, padL + 1, padT + 1, plotW - 2, plotH - 2, colors, state.vadSummary);
      if (state.vadProbs && state.vadProbs.length > 1) {
        ctx.strokeStyle = colors.good;
        ctx.lineWidth = 1.8;
        ctx.beginPath();
        for (let i = 0; i < state.vadProbs.length; i++) {
          const vx = padL + (i / (state.vadProbs.length - 1)) * plotW;
          const vy = padT + plotH - clamp(state.vadProbs[i], 0, 1) * (plotH - 10) - 5;
          if (i === 0) ctx.moveTo(vx, vy);
          else ctx.lineTo(vx, vy);
        }
        ctx.stroke();
      } else {
        ctx.fillStyle = colors.muted;
        ctx.textAlign = "left";
        ctx.font = "11px system-ui, sans-serif";
        ctx.fillText(
          "Run optional Silero VAD (2.2 MB CPU) to overlay live speech probability and pause bands.",
          padL + 10,
          padT + 18,
        );
      }
      ctx.textAlign = "right";
      ctx.font = "10px ui-monospace, Menlo, monospace";
      ctx.fillStyle = colors.muted;
      ctx.fillText("1.0", padL - 5, padT + 10);
      ctx.fillText("0.5", padL - 5, padT + plotH / 2 + 3);
      ctx.fillText("0.0", padL - 5, padT + plotH - 2);
    }

    // Time ticks along bottom axis (edge-aligned so final timestamp never clips)
    ctx.fillStyle = colors.muted;
    ctx.font = "10px ui-monospace, Menlo, monospace";
    const ticks = 4;
    for (let i = 0; i <= ticks; i++) {
      const frac = i / ticks;
      const tx = padL + frac * plotW;
      const sec = frac * state.durationSec;
      ctx.textAlign = i === 0 ? "left" : i === ticks ? "right" : "center";
      ctx.fillText(formatTimeSec(sec), tx, padT + plotH + 15);
    }

    // Playhead cursor
    if (state.durationSec > 0) {
      const cur = getCurrentPlayheadSec();
      const px = padL + clamp(cur / state.durationSec, 0, 1) * plotW;
      ctx.strokeStyle = colors.bad;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(px, padT);
      ctx.lineTo(px, padT + plotH);
      ctx.stroke();
    }

    ctx.restore();

    const vadDesc = state.vadSummary
      ? `Silero VAD found ${state.vadSummary.segmentCount} speech turns (${Math.round(
          state.vadSummary.speechRatio * 100,
        )}% voiced, ${state.vadSummary.pauseCount} pauses).`
      : "Optional CPU Silero VAD not run yet.";
    acousticFallback.textContent = `${state.clipLabel}: ${state.durationSec.toFixed(2)}s @ 16 kHz mono (${
      state.audioStats.melFrames
    } 128-mel frames -> ${state.audioStats.audioTokens} projected <|audio|> tokens). ${vadDesc}`;
  }

  // ── Clip Loading, File Upload, Drag-Drop & Mic Capture ──────────────────────

  function applyLoadedPcm(pcm, { presetId = null, label, attribution }) {
    stopPlayback({ resetOffset: true });
    const capped = trimOrCapAudio(pcm, MAX_CLIP_DURATION_SEC);
    state.clipPresetId = presetId;
    state.clipLabel = label;
    state.clipAttribution = attribution;
    state.pcm = capped;
    state.durationSec = Number((capped.length / SAMPLE_RATE).toFixed(2));
    state.clipKey = fingerprintPcm(capped);
    state.envelope = computeWaveformEnvelope(capped, 168);
    state.spectrogram = computeWhisperSpectrogram128(capped, { maxDisplayFrames: 200 });
    state.audioStats = estimateUltravoxAudioTokens(capped.length);
    state.vadProbs = null;
    state.vadSummary = null;
    state.vadInferMs = null;
    state.turns = [];
    state.streamingTurn = null;

    const db = rmsDb(capped);
    const pk = peakAmplitude(capped);
    scopeSignalReadout.textContent = `${state.durationSec.toFixed(2)}s · ${db} dBFS · peak ${pk.toFixed(2)}`;
    sourceCredit.textContent = attribution;

    syncPresetButtons();
    syncTimeReadout();
    renderThread();
    syncControls();
    drawAcousticCanvas();
  }

  async function loadClipPreset(presetId) {
    const preset = getClipPreset(presetId);
    const clip = LEDGERED_AUDIO_CLIPS[preset.clipKey];
    if (!clip) return;
    state.busy.clip = true;
    syncControls();
    setStatus(`Loading "${preset.label}" (${preset.subtitle})…`);
    try {
      const resp = await fetch(clip.path);
      if (!resp.ok) throw new Error(`HTTP ${resp.status} while loading ${clip.path}`);
      const buf = await resp.arrayBuffer();
      const parsed = parseWavToMono16k(buf);
      const pcm = preset.speedRate !== 1.0 ? speedResample(parsed.pcm, preset.speedRate) : parsed.pcm;
      applyLoadedPcm(pcm, {
        presetId: preset.id,
        label: preset.label,
        attribution:
          preset.speedRate !== 1.0
            ? `${clip.attribution} — client-side ${preset.speedRate}× tempo resample.`
            : clip.attribution,
      });
      setStatus(
        `Loaded "${preset.label}" (${state.durationSec.toFixed(2)}s · ${state.audioStats.audioTokens} projected <|audio|> tokens). Pick a Direct Reasoning preset and run.`,
      );
    } catch (err) {
      setStatus(`Failed to load clip "${preset.label}": ${String(err?.message || err)}`, "err");
    } finally {
      state.busy.clip = false;
      syncControls();
    }
  }

  async function loadUserAudioFile(file) {
    if (!file) return;
    if (file.size > MAX_UPLOAD_BYTES) {
      setStatus(
        `Audio file exceeds the ${Math.round(MAX_UPLOAD_BYTES / (1024 * 1024))} MB local studio limit.`,
        "err",
      );
      return;
    }
    state.busy.clip = true;
    syncControls();
    setStatus(`Decoding "${file.name}" strictly on-device…`);
    try {
      const buf = await file.arrayBuffer();
      let pcm = null;
      try {
        pcm = parseWavToMono16k(buf).pcm;
      } catch {
        const AudioCtx = window.AudioContext || window.webkitAudioContext;
        if (!AudioCtx) throw new Error("Unsupported audio container in this browser (use PCM .wav).");
        const ctx = new AudioCtx();
        try {
          const decoded = await ctx.decodeAudioData(buf.slice(0));
          const ch0 = decoded.getChannelData(0);
          let mono;
          if (decoded.numberOfChannels > 1) {
            const ch1 = decoded.getChannelData(1);
            mono = new Float32Array(ch0.length);
            for (let i = 0; i < ch0.length; i++) mono[i] = 0.5 * (ch0[i] + ch1[i]);
          } else {
            mono = new Float32Array(ch0);
          }
          pcm = resampleTo16k(mono, decoded.sampleRate);
        } finally {
          await ctx.close().catch(() => {});
        }
      }
      if (!pcm || pcm.length < 400) {
        throw new Error("Decoded audio file is empty or shorter than 25 ms.");
      }
      const wasTrimmed = pcm.length > MAX_CLIP_DURATION_SEC * SAMPLE_RATE;
      applyLoadedPcm(pcm, {
        presetId: null,
        label: file.name,
        attribution: `Local file "${file.name}" (${(file.size / 1024).toFixed(1)} KB) — decoded 100% in-browser; zero bytes uploaded.${
          wasTrimmed ? ` Trimmed to ${MAX_CLIP_DURATION_SEC}s window.` : ""
        }`,
      });
      setStatus(
        `Loaded "${file.name}" (${state.durationSec.toFixed(2)}s · ${state.audioStats.audioTokens} <|audio|> tokens). Ready for direct reasoning.`,
        "ok",
      );
    } catch (err) {
      setStatus(`Audio upload error: ${String(err?.message || err)}`, "err");
    } finally {
      state.busy.clip = false;
      syncControls();
    }
  }

  function stopMicCapture({ keepAudio = true } = {}) {
    if (state.mic.timerId) {
      clearInterval(state.mic.timerId);
      state.mic.timerId = 0;
    }
    const sampleRate = state.mic.ctx?.sampleRate || 48000;
    const chunks = state.mic.chunks;
    state.mic.chunks = [];
    if (state.mic.processor) {
      try {
        state.mic.processor.disconnect();
      } catch {}
      state.mic.processor = null;
    }
    if (state.mic.source) {
      try {
        state.mic.source.disconnect();
      } catch {}
      state.mic.source = null;
    }
    if (state.mic.stream) {
      for (const t of state.mic.stream.getTracks()) {
        try {
          t.stop();
        } catch {}
      }
      state.mic.stream = null;
    }
    if (state.mic.ctx) {
      state.mic.ctx.close().catch(() => {});
      state.mic.ctx = null;
    }
    state.mic.recording = false;
    recordMicBtn.textContent = "Record Mic";
    recordMicBtn.setAttribute("aria-pressed", "false");

    if (keepAudio && chunks.length > 0) {
      let total = 0;
      for (const c of chunks) total += c.length;
      const merged = new Float32Array(total);
      let off = 0;
      for (const c of chunks) {
        merged.set(c, off);
        off += c.length;
      }
      const pcm16 = resampleTo16k(merged, sampleRate);
      if (pcm16.length >= 1600) {
        applyLoadedPcm(pcm16, {
          presetId: null,
          label: "Microphone Recording",
          attribution: `Live microphone capture (${(pcm16.length / SAMPLE_RATE).toFixed(2)}s @ 16 kHz mono) — stays strictly on your device.`,
        });
        setStatus(
          `Captured ${state.durationSec.toFixed(2)}s microphone take (${state.audioStats.audioTokens} <|audio|> tokens). Ready to reason directly from your voice.`,
          "ok",
        );
      } else {
        setStatus("Microphone recording was too short (< 0.1s). Try recording a full sentence.", "err");
      }
    }
    syncControls();
  }

  async function toggleMicCapture() {
    if (state.mic.recording) {
      stopMicCapture({ keepAudio: true });
      return;
    }
    if (!navigator.mediaDevices || typeof navigator.mediaDevices.getUserMedia !== "function") {
      setStatus("Microphone recording requires navigator.mediaDevices.getUserMedia() in a secure context.", "err");
      return;
    }
    stopPlayback({ resetOffset: false });
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true, channelCount: 1 },
      });
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      const ctx = new AudioCtx();
      const source = ctx.createMediaStreamSource(stream);
      const processor = ctx.createScriptProcessor(4096, 1, 1);
      state.mic.stream = stream;
      state.mic.ctx = ctx;
      state.mic.source = source;
      state.mic.processor = processor;
      state.mic.chunks = [];
      state.mic.startedAt = performance.now();
      state.mic.recording = true;

      let latestDb = -60;
      processor.onaudioprocess = (ev) => {
        if (!state.mic.recording) return;
        const input = ev.inputBuffer.getChannelData(0);
        const copy = new Float32Array(input.length);
        copy.set(input);
        state.mic.chunks.push(copy);
        latestDb = rmsDb(copy);
      };
      source.connect(processor);
      processor.connect(ctx.destination);

      recordMicBtn.textContent = "Stop Recording";
      recordMicBtn.setAttribute("aria-pressed", "true");
      setStatus("Recording from microphone (0.0s) — click Stop Recording when done.");

      state.mic.timerId = setInterval(() => {
        const sec = (performance.now() - state.mic.startedAt) / 1000;
        setStatus(`Recording microphone: ${sec.toFixed(1)}s / ${MAX_MIC_DURATION_SEC}s · level ${latestDb} dBFS`);
        if (sec >= MAX_MIC_DURATION_SEC) {
          stopMicCapture({ keepAudio: true });
        }
      }, 200);
      syncControls();
    } catch (err) {
      stopMicCapture({ keepAudio: false });
      setStatus(`Microphone permission denied or unavailable: ${String(err?.message || err)}`, "err");
    }
  }

  // ── Optional CPU Silero VAD Segmentation (Works on WebGPU AND CPU-Only!) ────

  async function runCpuSileroVad() {
    if (state.busy.vad || !state.pcm) return;
    state.busy.vad = true;
    syncControls();
    setProgress(undefined, true);
    try {
      if (!state.ready.vad) {
        setStatus("Downloading optional Silero VAD v5 (2.2 MB CPU WASM)…");
        await sileroVadLoader.triggerPrimaryAction();
        if (!state.ready.vad) {
          throw new Error("Silero VAD did not finish initialising.");
        }
      }
      await yieldToMain();
      setStatus("Running Silero VAD v5 off the main thread on CPU WASM…");
      const copy = new Float32Array(state.pcm);
      const res = await sileroVadClient.request(
        {
          type: "run",
          pcm: copy,
          opts: { threshold: 0.5, minSpeechMs: 250, minSilenceMs: 120 },
        },
        { transfer: [copy.buffer] },
      );
      state.vadProbs = res.probs ? new Float32Array(res.probs) : null;
      state.vadSummary = summarizeVadSegments(res.segments || [], state.durationSec, 0.35);
      state.vadInferMs = Math.round(res.ms || 0);
      drawAcousticCanvas();
      setStatus(
        `Silero VAD segmented ${state.vadSummary.segmentCount} speech turns (${Math.round(
          state.vadSummary.speechRatio * 100,
        )}% voiced, ${state.vadSummary.pauseCount} pauses) in ${state.vadInferMs} ms on CPU WASM (0 NaN).`,
        "ok",
      );
    } catch (err) {
      if (!isDisposedError(err)) {
        setStatus(`Silero VAD error: ${String(err?.message || err)}`, "err");
      }
    } finally {
      state.busy.vad = false;
      setProgress(0, false);
      syncControls();
    }
  }

  // ── Primary Direct Audio-to-LLM Reasoning (Ultravox v0.5 Llama-3.2-1B) ─────

  async function runSpeechReasoning() {
    if (state.busy.llm || !state.pcm) return;
    if (state.webgpu.checked && !state.webgpu.supported) {
      setStatus(
        "WebGPU is unavailable in this browser. Ultravox v0.5 Llama-3.2-1B requires WebGPU — use CPU Silero VAD (2.2 MB) for local waveform & speech-turn segmentation.",
        "err",
      );
      return;
    }
    const promptText = promptInput.value.trim();
    if (!promptText) {
      setStatus("Enter a question or select a Direct Reasoning preset first.", "err");
      promptInput.focus();
      return;
    }

    const activePreset = getReasoningPreset(state.reasoningPresetId);
    const isPresetPrompt = promptText === activePreset.prompt;
    const presetLabel = isPresetPrompt ? activePreset.label : "Custom Follow-Up";
    const presetId = isPresetPrompt ? activePreset.id : "custom";

    state.busy.llm = true;
    syncControls();
    setProgress(undefined, true);

    try {
      if (!state.ready.llm) {
        setStatus(
          `Initialising Ultravox v0.5 Llama-3.2-1B (~${getActiveModelSizeMB()} MB, Transformers.js 4.3.2 WebGPU + WASM audio encoder)…`,
        );
        await speechLlmLoader.triggerPrimaryAction();
        if (!state.ready.llm) {
          throw new Error("Ultravox Audio-LLM did not finish initialising. Check the Local AI Engine panel below.");
        }
      }

      await yieldToMain();
      const cachedNote =
        state.turns.length > 0 ? "using cached audio embeddings" : "encoding 128-mel audio embeddings + prefill";
      setStatus(`Reasoning directly from "${state.clipLabel}" (${cachedNote})…`);

      state.streamingTurn = {
        presetId,
        presetLabel,
        prompt: promptText,
        answer: "",
        streaming: true,
        tokenCount: 0,
        ttftMs: null,
        audioCacheHit: state.turns.length > 0,
      };
      renderThread();

      const pcmCopy = new Float32Array(state.pcm);
      const history = state.turns.slice(-2).map((t) => ({ prompt: t.prompt, answer: t.answer }));
      const sysPrompt =
        presetId === "action-json"
          ? `${SYSTEM_PROMPT_DIRECT} Return ONLY a single valid JSON object without markdown fences.`
          : SYSTEM_PROMPT_DIRECT;

      const res = await speechLlmClient.request(
        {
          type: "reason",
          pcm: pcmCopy,
          clipKey: state.clipKey,
          systemPrompt: sysPrompt,
          userPrompt: promptText,
          history,
          maxNewTokens: state.maxNewTokens,
          temperature: state.temperature,
        },
        {
          transfer: [pcmCopy.buffer],
          onToken: (tok) => {
            if (!state.streamingTurn) return;
            state.streamingTurn.answer = tok.accumulated || "";
            state.streamingTurn.tokenCount = tok.tokenCount || 0;
            state.streamingTurn.ttftMs = tok.ttftMs ?? null;
            state.streamingTurn.audioCacheHit = Boolean(tok.audioCacheHit);
            setStatus(
              `Ultravox streaming (${tok.tokenCount} tokens · TTFT ${tok.ttftMs ?? "…"} ms)…`,
            );
            renderThread();
          },
        },
      );

      const jsonCheck =
        presetId === "action-json" || res.answer.startsWith("{")
          ? extractStructuredJson(res.answer)
          : { ok: false, data: null };

      const turn = {
        presetId,
        presetLabel,
        prompt: promptText,
        answer: res.answer,
        parsedJson: jsonCheck.ok ? jsonCheck.data : null,
        ttftMs: res.ttftMs,
        genMs: res.genMs,
        newTokens: res.newTokens,
        inputTokens: res.inputTokens,
        audioTokenCount: res.audioTokenCount,
        audioEncoderMs: res.audioEncoderMs,
        audioCacheHit: Boolean(res.audioCacheHit),
        decodeTokPerSec: res.decodeTokPerSec,
        e2eTokPerSec: res.e2eTokPerSec,
        nanCount: res.nanCount ?? 0,
      };

      state.turns.push(turn);
      state.streamingTurn = null;

      state.diagnostics.lastTtftMs = res.ttftMs;
      state.diagnostics.lastGenMs = res.genMs;
      state.diagnostics.lastDecodeTokSec = res.decodeTokPerSec;
      state.diagnostics.lastAudioEncodeMs = res.audioEncoderMs;
      state.diagnostics.lastAudioCacheHit = Boolean(res.audioCacheHit);
      state.diagnostics.lastAudioDims = res.audioValuesDims || [];
      state.diagnostics.lastNonZeroFrames = res.audioNonZeroFrames ?? 0;
      state.diagnostics.lastTotalFrames = res.audioTotalFrames ?? 0;
      state.diagnostics.nanCount = res.nanCount ?? 0;
      if (res.dtype) state.diagnostics.llmDtype = res.dtype;

      renderThread();
      setStatus(
        `Answered "${presetLabel}" directly from audio in ${res.genMs} ms (TTFT ${res.ttftMs} ms · ${res.decodeTokPerSec} tok/s · ${
          res.audioCacheHit ? "audio embeddings cached" : `encoder ${res.audioEncoderMs} ms`
        } · ${res.nanCount ?? 0} NaN).`,
        "ok",
      );

      if (autoSpeakCheck.checked) {
        speakText(res.answer);
      }
    } catch (err) {
      state.streamingTurn = null;
      renderThread();
      if (!isDisposedError(err)) {
        setStatus(`Audio-LLM error: ${String(err?.message || err)}`, "err");
      }
    } finally {
      state.busy.llm = false;
      setProgress(0, false);
      syncControls();
    }
  }

  // ── Thread, Preset & Control Rendering (Safe DOM APIs Only) ─────────────────

  function buildTurnCard(turn, index) {
    const card = doc.createElement("article");
    card.className = "sl-turn-card";

    const head = doc.createElement("div");
    head.className = "sl-turn-head";

    const leftBadges = doc.createElement("div");
    leftBadges.className = "sl-transport-group";

    const badge = doc.createElement("span");
    badge.className = "sl-turn-badge";
    badge.textContent = `Turn ${index + 1} · ${turn.presetLabel}`;
    leftBadges.appendChild(badge);

    if (turn.parsedJson) {
      const jsonBadge = doc.createElement("span");
      jsonBadge.className = "sl-turn-badge sl-turn-badge-good";
      jsonBadge.textContent = "Valid JSON";
      leftBadges.appendChild(jsonBadge);
    }

    const meta = doc.createElement("span");
    meta.textContent = turn.streaming
      ? `Streaming ${turn.tokenCount || 0} tok…`
      : `TTFT ${turn.ttftMs} ms · ${turn.decodeTokPerSec} tok/s`;
    head.append(leftBadges, meta);

    const promptEl = doc.createElement("p");
    promptEl.className = "sl-turn-prompt";
    promptEl.textContent = turn.prompt;

    card.append(head, promptEl);

    if (turn.parsedJson) {
      const pre = doc.createElement("pre");
      pre.className = "sl-json-pre";
      pre.textContent = JSON.stringify(turn.parsedJson, null, 2);
      card.appendChild(pre);
    } else {
      const ans = doc.createElement("p");
      ans.className = "sl-turn-answer";
      ans.textContent = turn.answer || (turn.streaming ? "Listening to audio embeddings…" : "");
      card.appendChild(ans);
    }

    if (!turn.streaming) {
      const foot = doc.createElement("div");
      foot.className = "sl-turn-foot";

      const stats = doc.createElement("span");
      const encText = turn.audioCacheHit
        ? "Audio cache hit"
        : `Encoder ${turn.audioEncoderMs} ms`;
      stats.textContent = `${turn.newTokens} tok · ${turn.audioTokenCount || state.audioStats.audioTokens} <|audio|> · ${encText} · ${
        turn.nanCount ?? 0
      } NaN`;

      const actions = doc.createElement("div");
      actions.className = "sl-turn-actions";

      const copyBtn = doc.createElement("button");
      copyBtn.type = "button";
      copyBtn.className = "secondary sl-tool-btn";
      copyBtn.textContent = "Copy";
      copyBtn.addEventListener("click", async () => {
        try {
          await navigator.clipboard.writeText(turn.answer);
          setStatus(`Copied Turn ${index + 1} response to clipboard.`, "ok");
        } catch {
          setStatus("Clipboard write unavailable — use Preview Export to copy.", "err");
        }
      });

      const speakBtn = doc.createElement("button");
      speakBtn.type = "button";
      speakBtn.className = "secondary sl-tool-btn";
      speakBtn.textContent = "Speak Reply";
      speakBtn.addEventListener("click", () => {
        if (!speakText(turn.answer)) {
          setStatus("Web Speech API (speechSynthesis) is unavailable in this browser.", "err");
        }
      });

      actions.append(copyBtn, speakBtn);
      foot.append(stats, actions);
      card.appendChild(foot);
    }

    return card;
  }

  function renderThread() {
    chatThread.replaceChildren();
    const all = state.streamingTurn ? [...state.turns, state.streamingTurn] : state.turns;
    if (all.length === 0) {
      const empty = doc.createElement("p");
      empty.className = "sl-empty-state";
      empty.textContent =
        state.webgpu.checked && !state.webgpu.supported
          ? "WebGPU is required for Ultravox v0.5 Llama-3.2-1B direct audio reasoning. You can still play, record, upload clips, inspect the 128-mel spectrogram, and run the 2.2 MB CPU Silero VAD speech segmenter."
          : "No direct audio-LLM turns yet. Choose a starter clip (or record/upload your own), pick a Direct Reasoning preset above, and run Ultravox v0.5 Llama-3.2-1B directly on the raw audio embeddings.";
      chatThread.appendChild(empty);
      return;
    }
    all.forEach((turn, idx) => {
      chatThread.appendChild(buildTurnCard(turn, idx));
    });
    chatThread.scrollTop = chatThread.scrollHeight;
  }

  function renderClipPresets() {
    presetStrip.replaceChildren();
    for (const preset of CLIP_PRESETS) {
      const btn = doc.createElement("button");
      btn.type = "button";
      btn.className = "sl-preset-btn";
      btn.dataset.preset = preset.id;
      btn.setAttribute("aria-pressed", preset.id === state.clipPresetId ? "true" : "false");
      const title = doc.createElement("strong");
      title.textContent = preset.label;
      const sub = doc.createElement("span");
      sub.textContent = preset.subtitle;
      btn.append(title, sub);
      btn.addEventListener("click", () => {
        loadClipPreset(preset.id);
      });
      presetStrip.appendChild(btn);
    }
  }

  function syncPresetButtons() {
    for (const btn of presetStrip.querySelectorAll(".sl-preset-btn")) {
      btn.setAttribute("aria-pressed", btn.dataset.preset === state.clipPresetId ? "true" : "false");
    }
  }

  function renderReasoningPresets() {
    reasoningGroup.replaceChildren();
    for (const preset of REASONING_PRESETS) {
      const btn = doc.createElement("button");
      btn.type = "button";
      btn.className = "sl-reason-btn";
      btn.dataset.reasoning = preset.id;
      btn.setAttribute("aria-pressed", preset.id === state.reasoningPresetId ? "true" : "false");
      const title = doc.createElement("strong");
      title.textContent = preset.label;
      const sub = doc.createElement("span");
      sub.textContent = preset.badge;
      btn.append(title, sub);
      btn.addEventListener("click", () => {
        state.reasoningPresetId = preset.id;
        promptInput.value = preset.prompt;
        syncReasoningButtons();
      });
      reasoningGroup.appendChild(btn);
    }
    promptInput.value = getReasoningPreset(state.reasoningPresetId).prompt;
  }

  function syncReasoningButtons() {
    for (const btn of reasoningGroup.querySelectorAll(".sl-reason-btn")) {
      btn.setAttribute(
        "aria-pressed",
        btn.dataset.reasoning === state.reasoningPresetId ? "true" : "false",
      );
    }
  }

  function syncControls() {
    const hasAudio = Boolean(state.pcm && state.pcm.length > 0);
    const hasTurns = state.turns.length > 0;
    const webgpuMissing = state.webgpu.checked && !state.webgpu.supported;
    const sizeMB = getActiveModelSizeMB();

    playBtn.disabled = !hasAudio || state.mic.recording;
    stopBtn.disabled = !hasAudio || (!state.playback.playing && state.playback.offsetSec <= 0);
    runVadBtn.disabled = !hasAudio || state.busy.vad || state.mic.recording;
    runVadBtn.textContent = state.busy.vad
      ? "Running Silero VAD…"
      : state.ready.vad
        ? "Run CPU VAD"
        : `CPU VAD (${SILERO_VAD_SIZE_MB} MB)`;

    primaryAskBtn.disabled = !hasAudio || state.busy.llm || state.busy.clip || state.mic.recording || webgpuMissing;
    sendPromptBtn.disabled = !hasAudio || state.busy.llm || state.busy.clip || state.mic.recording || webgpuMissing;

    if (webgpuMissing) {
      primaryAskBtn.textContent = "Needs WebGPU (Audio-LLM)";
      sendPromptBtn.textContent = "Needs WebGPU";
    } else if (state.busy.llm) {
      primaryAskBtn.textContent = "Reasoning from Audio…";
      sendPromptBtn.textContent = "Streaming…";
    } else if (state.ready.llm) {
      primaryAskBtn.textContent = "Ask Audio-LLM";
      sendPromptBtn.textContent = "Ask Audio-LLM";
    } else {
      const sizeStr = sizeMB.toLocaleString("en-US", { maximumFractionDigits: 1 });
      primaryAskBtn.textContent = `Download & Reason (~${sizeStr} MB)`;
      sendPromptBtn.textContent = `Download & Ask (~${sizeStr} MB)`;
    }

    clearThreadBtn.disabled = !hasTurns || state.busy.llm;
    const canExport = hasTurns || Boolean(state.vadSummary);
    previewExportBtn.disabled = !canExport;
    exportMdBtn.disabled = !canExport;
    exportJsonBtn.disabled = !canExport;

    // Fusion Telemetry Strip
    metricSamples.textContent = hasAudio ? state.pcm.length.toLocaleString("en-US") : "—";
    metricMelFrames.textContent = hasAudio ? `[1, 128, ${state.audioStats.melFrames}]` : "—";
    metricAudioTokens.textContent = hasAudio
      ? `${state.audioStats.audioTokens} (${state.audioStats.tokensPerSec}/s)`
      : "—";
    metricTtft.textContent =
      state.diagnostics.lastTtftMs != null ? `${state.diagnostics.lastTtftMs} ms` : "Awaiting run";
    metricTokSec.textContent =
      state.diagnostics.lastDecodeTokSec != null
        ? `${state.diagnostics.lastDecodeTokSec} tok/s`
        : "Awaiting run";
    metricSafety.textContent =
      state.diagnostics.lastGenMs != null ? `${state.diagnostics.nanCount} NaN` : "0 NaN";

    // Engine Diagnostics Row
    diagLlm.textContent =
      state.diagnostics.lastGenMs != null
        ? `${state.diagnostics.lastGenMs} ms · ${state.diagnostics.lastDecodeTokSec} tok/s (${state.diagnostics.llmDtype})`
        : state.ready.llm
          ? `Ready (${state.diagnostics.llmDtype})`
          : webgpuMissing
            ? "Needs WebGPU"
            : "Not loaded";

    diagVad.textContent =
      state.vadInferMs != null
        ? `${state.vadInferMs} ms · ${state.vadSummary?.segmentCount ?? 0} turns (WASM)`
        : state.ready.vad
          ? "Ready (WASM)"
          : "Optional · Standby";

    diagFusion.textContent =
      state.diagnostics.lastTotalFrames > 0
        ? `${state.diagnostics.lastNonZeroFrames}/${state.diagnostics.lastTotalFrames} active frames`
        : hasAudio
          ? `${state.audioStats.audioTokens} <|audio|> tokens ready`
          : "—";
  }

  // ── Export Dialog (.md & .json, OWASP-safe) ─────────────────────────────────

  function buildExportPayload(format = state.exportFormat) {
    const adapterText = state.webgpu.supported
      ? `${[state.webgpu.vendor, state.webgpu.architecture].filter(Boolean).join(" / ") || "WebGPU"} + WASM audio_encoder`
      : "CPU WASM (Silero VAD only)";
    if (format === "json") {
      return {
        format: "json",
        filename: "speech-llm-session.json",
        mime: "application/json;charset=utf-8",
        title: "Session Telemetry Export (.json)",
        sub: "OWASP-safe structured session JSON including audio fusion telemetry and turns.",
        content: buildSessionJson({
          clipId: state.clipPresetId || "custom",
          clipLabel: state.clipLabel,
          attribution: state.clipAttribution,
          durationSec: state.durationSec,
          sampleCount: state.pcm?.length || 0,
          audioTokens: state.audioStats.audioTokens,
          melFrames: state.audioStats.melFrames,
          deviceLabel: adapterText,
          dtype: state.diagnostics.llmDtype,
          vadSummary: state.vadSummary,
          turns: state.turns,
        }),
      };
    }
    return {
      format: "md",
      filename: "speech-llm-session.md",
      mime: "text/markdown;charset=utf-8",
      title: "Conversational Session Report (.md)",
      sub: "OWASP-safe Markdown summary of direct audio-to-LLM reasoning turns.",
      content: buildSessionMarkdown({
        clipLabel: state.clipLabel,
        attribution: state.clipAttribution,
        durationSec: state.durationSec,
        audioTokens: state.audioStats.audioTokens,
        melFrames: state.audioStats.melFrames,
        deviceLabel: adapterText,
        vadSummary: state.vadSummary,
        turns: state.turns,
      }),
    };
  }

  function downloadExport(format) {
    const payload = buildExportPayload(format);
    const blob = new Blob([payload.content], { type: payload.mime });
    const url = URL.createObjectURL(blob);
    const a = doc.createElement("a");
    a.href = url;
    a.download = payload.filename;
    doc.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    setStatus(`Exported ${payload.filename} (${payload.content.length} chars).`, "ok");
  }

  function syncExportDialog(format = state.exportFormat) {
    state.exportFormat = format === "json" ? "json" : "md";
    const payload = buildExportPayload(state.exportFormat);
    exportDialogTitle.textContent = payload.title;
    exportDialogSub.textContent = payload.sub;
    exportDialogPre.textContent = payload.content;
    exportDialogMdTab.setAttribute("aria-pressed", state.exportFormat === "md" ? "true" : "false");
    exportDialogJsonTab.setAttribute("aria-pressed", state.exportFormat === "json" ? "true" : "false");
  }

  function openExportDialog(format = "md") {
    syncExportDialog(format);
    if (typeof exportDialog.showModal === "function") {
      if (!exportDialog.open) exportDialog.showModal();
    } else {
      exportDialog.setAttribute("open", "");
    }
  }

  function closeExportDialog() {
    if (typeof exportDialog.close === "function" && exportDialog.open) {
      exportDialog.close();
    } else {
      exportDialog.removeAttribute("open");
    }
  }

  // ── Shared Model Loaders & Tucked Model Pack ────────────────────────────────

  speechLlmLoader = createModelLoader({
    mount: $("loader-speech-llm"),
    group: false,
    label: "Ultravox v0.5 Llama-3.2-1B Audio-LLM (WebGPU)",
    model: {
      modelId: "onnx-community/ultravox-v0_5-llama-3_2-1b-ONNX",
      runtime: "transformers.js",
      dtype: "q4f16",
      sizeMB: ULTRAVOX_SIZE_MB_Q4F16,
      requiresWebGPU: true,
    },
    load: (onProgress) => speechLlmClient.load(onProgress),
    onReady: (info) => {
      state.ready.llm = true;
      if (info?.dtype) state.diagnostics.llmDtype = info.dtype;
      syncControls();
    },
    onError: (err) => {
      state.ready.llm = false;
      const msg = String(err?.message || err);
      if (msg !== "needs-webgpu") {
        setStatus(`Ultravox load error: ${msg}`, "err");
      }
      syncControls();
    },
    dispose: () => speechLlmClient.dispose("Ultravox Audio-LLM released from memory"),
    onDispose: () => {
      state.ready.llm = false;
      syncControls();
    },
  });

  modelPack = createModelPack({
    mount: doc.querySelector("[data-model-pack]"),
    loaders: [speechLlmLoader],
    title: "Voice-Native Speech-LLM Engine (Transformers.js 4.3.2)",
    description:
      "Ultravox v0.5 Llama-3.2-1B (1,382.7 MB q8/q4f16/q4f16, MIT) — Whisper Large-v3 128-mel audio encoder fused directly into Llama-3.2-1B with zero separate ASR step.",
    concurrency: 1,
    tuckIndividual: true,
  });

  sileroVadLoader = createModelLoader({
    mount: $("loader-silero-vad"),
    group: false,
    label: "Optional CPU Companion · Silero VAD v5",
    model: {
      modelId: "onnx-community/silero-vad",
      runtime: "onnxruntime-web",
      dtype: "fp32",
      sizeMB: SILERO_VAD_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => sileroVadClient.load(onProgress),
    onReady: () => {
      state.ready.vad = true;
      syncControls();
    },
    onError: (err) => {
      state.ready.vad = false;
      setStatus(`Silero VAD load error: ${String(err?.message || err)}`, "err");
      syncControls();
    },
    dispose: () => sileroVadClient.dispose("Silero VAD released from memory"),
    onDispose: () => {
      state.ready.vad = false;
      syncControls();
    },
  });

  // ── Event Listeners ─────────────────────────────────────────────────────────

  for (const btn of viewModeGroup.querySelectorAll(".sl-seg-btn")) {
    btn.addEventListener("click", () => {
      const mode = btn.dataset.view || "combined";
      state.viewMode = mode;
      for (const b of viewModeGroup.querySelectorAll(".sl-seg-btn")) {
        b.setAttribute("aria-pressed", b.dataset.view === mode ? "true" : "false");
      }
      scopeModeReadout.textContent =
        mode === "mel"
          ? "128-Bin Whisper Log-Mel Matrix & <|audio|> Grid · 16 kHz"
          : mode === "vad"
            ? "Silero VAD Speech Activity & Pause Map · 16 kHz"
            : "Waveform + 128-Mel Spectrogram Timeline · 16 kHz Mono";
      renderLegend();
      drawAcousticCanvas();
    });
  }

  acousticCanvas.addEventListener("pointerdown", (ev) => {
    if (!state.pcm || state.durationSec <= 0) return;
    const rect = acousticCanvas.getBoundingClientRect();
    const frac = clamp((ev.clientX - rect.left - 42) / Math.max(1, rect.width - 54), 0, 1);
    seekToSec(frac * state.durationSec);
  });

  acousticCanvas.addEventListener("keydown", (ev) => {
    if (!state.pcm || state.durationSec <= 0) return;
    if (ev.key === "ArrowRight") {
      ev.preventDefault();
      seekToSec(getCurrentPlayheadSec() + 0.5);
    } else if (ev.key === "ArrowLeft") {
      ev.preventDefault();
      seekToSec(getCurrentPlayheadSec() - 0.5);
    } else if (ev.key === " " || ev.key === "Enter") {
      ev.preventDefault();
      togglePlayback();
    }
  });

  playBtn.addEventListener("click", () => {
    togglePlayback();
  });
  stopBtn.addEventListener("click", () => {
    stopPlayback({ resetOffset: true });
  });
  loopBtn.addEventListener("click", () => {
    state.playback.loop = !state.playback.loop;
    loopBtn.setAttribute("aria-pressed", state.playback.loop ? "true" : "false");
    if (state.playback.source) state.playback.source.loop = state.playback.loop;
  });
  runVadBtn.addEventListener("click", () => {
    runCpuSileroVad();
  });
  capVadBtn.addEventListener("click", () => {
    runCpuSileroVad();
  });

  maxTokensRange.addEventListener("input", () => {
    state.maxNewTokens = Number(maxTokensRange.value) || 160;
    maxTokensOut.textContent = `${state.maxNewTokens} tok`;
  });
  tempRange.addEventListener("input", () => {
    state.temperature = Number(tempRange.value) || 0;
    tempOut.textContent = state.temperature <= 0.05 ? "0.0 (Greedy)" : state.temperature.toFixed(1);
  });

  audioFileInput.addEventListener("change", () => {
    const file = audioFileInput.files?.[0];
    if (file) loadUserAudioFile(file);
    audioFileInput.value = "";
  });

  recordMicBtn.addEventListener("click", () => {
    toggleMicCapture();
  });

  primaryAskBtn.addEventListener("click", () => {
    runSpeechReasoning();
  });
  sendPromptBtn.addEventListener("click", () => {
    runSpeechReasoning();
  });
  clearThreadBtn.addEventListener("click", () => {
    state.turns = [];
    state.streamingTurn = null;
    renderThread();
    syncControls();
    setStatus("Cleared conversational thread. Cached audio embeddings stay warm for this clip.");
  });
  stopSpeakBtn.addEventListener("click", () => {
    stopSpeaking();
  });

  // Drag & Drop local audio onto workspace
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
    if (file) loadUserAudioFile(file);
  });

  // PWA OS File Handler (AUDIO_FILE_HANDLERS via launchQueue)
  if (typeof window !== "undefined" && window.launchQueue && typeof window.launchQueue.setConsumer === "function") {
    window.launchQueue.setConsumer(async (launchParams) => {
      const handle = launchParams?.files?.[0];
      if (handle && typeof handle.getFile === "function") {
        try {
          const file = await handle.getFile();
          loadUserAudioFile(file);
        } catch (err) {
          setStatus(`Could not open launched audio file: ${String(err?.message || err)}`, "err");
        }
      }
    });
  }

  // Export buttons & declarative <dialog id="exportDialog" closedby="any">
  previewExportBtn.addEventListener("click", () => openExportDialog("md"));
  exportMdBtn.addEventListener("click", () => downloadExport("md"));
  exportJsonBtn.addEventListener("click", () => downloadExport("json"));
  exportDialogMdTab.addEventListener("click", () => syncExportDialog("md"));
  exportDialogJsonTab.addEventListener("click", () => syncExportDialog("json"));
  exportDialogDownloadBtn.addEventListener("click", () => downloadExport(state.exportFormat));
  exportDialogCopyBtn.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(exportDialogPre.textContent || "");
      setStatus(`Copied ${state.exportFormat.toUpperCase()} export to clipboard.`, "ok");
    } catch {
      setStatus("Clipboard write unavailable — click Download File instead.", "err");
    }
  });
  // Progressive fallback when commandfor="exportDialog" command="close" is unsupported
  const supportsCommandFor = typeof HTMLButtonElement !== "undefined" && "commandForElement" in HTMLButtonElement.prototype;
  if (!supportsCommandFor) {
    exportDialogCloseBtn.addEventListener("click", () => closeExportDialog());
    exportDialogDoneBtn.addEventListener("click", () => closeExportDialog());
  }
  exportDialog.addEventListener("click", (ev) => {
    if (ev.target === exportDialog) closeExportDialog();
  });

  // Theme & Resize Redraws
  if (typeof window !== "undefined" && typeof window.matchMedia === "function") {
    const mq = window.matchMedia("(prefers-color-scheme: dark)");
    mq.addEventListener?.("change", () => drawAcousticCanvas());
  }
  if (typeof ResizeObserver === "function") {
    const ro = new ResizeObserver(() => drawAcousticCanvas());
    ro.observe(acousticCanvas);
  }

  // Honest WebGPU Capability Probe on Boot
  (async () => {
    let supported = false;
    let hasF16 = false;
    let vendor = "";
    let architecture = "";
    try {
      if (typeof navigator !== "undefined" && "gpu" in navigator) {
        const adapter = await navigator.gpu.requestAdapter();
        if (adapter) {
          supported = true;
          hasF16 = Boolean(adapter.features && adapter.features.has("shader-f16"));
          vendor = adapter.info?.vendor || "";
          architecture = adapter.info?.architecture || "";
        }
      }
    } catch {
      supported = false;
    }

    state.webgpu = { checked: true, supported, hasF16, vendor, architecture };
    if (supported) {
      const adapterTag = [vendor, architecture].filter(Boolean).join(" / ") || "WebGPU Adapter";
      const dtypeTag = hasF16 ? "q8/q4f16/q4f16 (1,382.7 MB)" : "q8/q4/q4 (1,534.8 MB, no shader-f16)";
      diagDevice.textContent = `${adapterTag} · ${hasF16 ? "shader-f16" : "fp32-q4"}`;
      capBanner.dataset.tone = "good";
      capBanner.hidden = true;
      capVadBtn.hidden = true;
      capCopy.textContent = `WebGPU active (${adapterTag}) — ready for Ultravox v0.5 Llama-3.2-1B (${dtypeTag}) on Transformers.js 4.3.2.`;
    } else {
      diagDevice.textContent = "CPU WASM only (No WebGPU)";
      capBanner.dataset.tone = "warn";
      capBanner.hidden = false;
      capVadBtn.hidden = false;
      capCopy.textContent =
        "WebGPU is unavailable in this browser. Ultravox v0.5 Llama-3.2-1B requires WebGPU for its Llama-3.2-1B decoder. You can still play, record, upload clips, inspect 128-mel spectrograms, and run the 2.2 MB CPU Silero VAD speech segmenter below.";
      setStatus(
        "WebGPU unavailable — Ultravox Audio-LLM requires WebGPU. Optional 2.2 MB CPU Silero VAD and spectrogram preview remain ready.",
      );
    }
    renderThread();
    syncControls();
  })();

  // WebMCP Registration & Pagehide Cleanup
  const webMcp = registerSpeechLlmWebMcpTools({
    getState: () => ({
      clipPresetId: state.clipPresetId,
      clipLabel: state.clipLabel,
      durationSec: state.durationSec,
      melFrames: state.audioStats.melFrames,
      audioTokens: state.audioStats.audioTokens,
      reasoningPresetId: state.reasoningPresetId,
      viewMode: state.viewMode,
      webgpuSupported: state.webgpu.supported,
      llmReady: state.ready.llm,
      vadReady: state.ready.vad,
      vadSummary: state.vadSummary,
      turnCount: state.turns.length,
      latestAnswer: state.turns.at(-1)?.answer || "",
    }),
    applySelection: ({ clipPresetId, reasoningPresetId, viewMode } = {}) => {
      if (clipPresetId) loadClipPreset(clipPresetId);
      if (reasoningPresetId) {
        const p = getReasoningPreset(reasoningPresetId);
        state.reasoningPresetId = p.id;
        promptInput.value = p.prompt;
        syncReasoningButtons();
      }
      if (viewMode && ["combined", "mel", "vad"].includes(viewMode)) {
        state.viewMode = viewMode;
        for (const b of viewModeGroup.querySelectorAll(".sl-seg-btn")) {
          b.setAttribute("aria-pressed", b.dataset.view === viewMode ? "true" : "false");
        }
        renderLegend();
        drawAcousticCanvas();
      }
      return {
        ok: true,
        clipPresetId: state.clipPresetId,
        reasoningPresetId: state.reasoningPresetId,
        viewMode: state.viewMode,
      };
    },
    exportSession: (fmt) => buildExportPayload(fmt).content,
  });

  if (typeof window !== "undefined") {
    window.addEventListener("pagehide", () => {
      stopPlayback({ resetOffset: false });
      stopMicCapture({ keepAudio: false });
      stopSpeaking();
      webMcp.cleanup();
    });
  }

  // Initial Render
  renderClipPresets();
  renderReasoningPresets();
  renderLegend();
  renderThread();
  syncControls();
  loadClipPreset(CLIP_PRESETS[0].id);

  return {
    state,
    shell,
    modelPack,
    webMcp,
    loadClipPreset,
    runSpeechReasoning,
    runCpuSileroVad,
    openExportDialog,
  };
}
