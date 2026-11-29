// Voice Copilot Studio Controller (/showcases/voice-copilot/, standalone PWA: copilot.webai.show)
// Chains 5 audited browser-native CPU-WASM workers strictly off the main thread:
//   Stage 1 · Silero VAD v5 Activity & Barge-In Gate: ../../models/silero-vad/worker.js
//   Stage 2 · Smart-Turn v3 End-of-Turn Endpointer:   ../../models/smart-turn-v3/worker.js
//   Stage 3 · Moonshine Tiny ASR Transcriber:         ../../models/moonshine-tiny/worker.js
//   Stage 4 · DeBERTa-v3 Zero-Shot Tool Router:       ../../models/deberta-v3-xsmall-zeroshot-v1-1-all-33/worker.js
//   Stage 5 · KittenTTS Nano 0.8 Voice Synthesizer:   ../../models/kitten-tts-nano-0-8/worker.js
//
// Zero DOM access at module top level so Node unit tests can import WORKER_URLS, StageWorkerClient,
// isDisposedError, createMicGuard, clearInputError, and registerVoiceCopilotWebMcpTools cleanly.

import {
  buildBuiltinAiPrompt,
  BUILTIN_AI_TOOL_SCHEMA,
  clampNumber,
  computeAcousticRingBins,
  createInitialWorkspace,
  DEBERTA_DTYPE,
  DEBERTA_MODEL_ID,
  DEBERTA_RUNTIME,
  DEBERTA_SIZE_MB,
  DEFAULT_BARGE_IN_THRESHOLD,
  DEFAULT_TURN_THRESHOLD,
  DEFAULT_VAD_THRESHOLD,
  encodeWav16BitMono,
  executeToolCall,
  formatClockTimer,
  formatCurrencyAmount,
  formatDurationShort,
  formatSessionJson,
  formatTraceCsv,
  formatWorkspaceMarkdown,
  KITTEN_DTYPE,
  KITTEN_MODEL_ID,
  KITTEN_RUNTIME,
  KITTEN_SIZE_MB,
  KITTEN_VOICES,
  MAX_UPLOAD_BYTES,
  mergeBuiltinAiToolCall,
  MOONSHINE_DTYPE,
  MOONSHINE_MODEL_ID,
  MOONSHINE_RUNTIME,
  MOONSHINE_SIZE_MB,
  NLI_LABEL_TO_TOOL,
  parseToolSlots,
  resampleLinear,
  SILERO_DTYPE,
  SILERO_MODEL_ID,
  SILERO_RUNTIME,
  SILERO_SIZE_MB,
  sliceAndPadAudio,
  SMART_TURN_DTYPE,
  SMART_TURN_MODEL_ID,
  SMART_TURN_RUNTIME,
  SMART_TURN_SIZE_MB,
  SPEECH_SAMPLE_RATE,
  TOOL_HYPOTHESIS_TEMPLATE,
  TOOL_INTENTS,
  TOTAL_PACK_SIZE_MB,
  TTS_SAMPLE_RATE,
  VOICE_PRESETS,
} from "./copilot-core.mjs";

export const WORKER_URLS = Object.freeze({
  stage1: new URL("../../models/silero-vad/worker.js", import.meta.url),
  stage2: new URL("../../models/smart-turn-v3/worker.js", import.meta.url),
  stage3: new URL("../../models/moonshine-tiny/worker.js", import.meta.url),
  stage4: new URL(
    "../../models/deberta-v3-xsmall-zeroshot-v1-1-all-33/worker.js",
    import.meta.url,
  ),
  stage5: new URL("../../models/kitten-tts-nano-0-8/worker.js", import.meta.url),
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
        this.disposeSeq += 1;
        this._teardown(worker, err, { sendDispose: false });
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

// ── Race-Free Live Microphone Capture Guard (echoCancellation + pagehide) ───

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
  maxDurationSec = 10,
} = {}) {
  const resolveGUM = getUserMedia ||
    ((constraints) => {
      if (typeof navigator === "undefined" || !navigator.mediaDevices?.getUserMedia) {
        return Promise.reject(
          new Error("Live microphone capture requires a secure context with getUserMedia."),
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
    get stream() {
      return stream;
    },
    isSupported() {
      const hasGum = Boolean(
        getUserMedia ||
          (typeof navigator !== "undefined" && navigator.mediaDevices?.getUserMedia),
      );
      return hasGum && typeof RecorderCtor === "function";
    },
    async start({ onStream, onComplete, onStateChange } = {}) {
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
        capturedStream = await resolveGUM({
          audio: {
            echoCancellation: true,
            noiseSuppression: true,
            autoGainControl: true,
          },
        });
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
        onStream?.(capturedStream, gen);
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

// ── WebMCP Registration (2-arg registerTool(def, { signal }) + AbortController) ─

export function registerVoiceCopilotWebMcpTools(
  api,
  { doc = globalThis.document, nav = globalThis.navigator, controller = null } = {},
) {
  const mc = nav?.modelContext || doc?.modelContext;
  if (!mc || typeof mc.registerTool !== "function") {
    return { registered: [], controller: null, cleanup: () => {} };
  }
  const ac = controller || new AbortController();
  const signal = ac.signal;

  const toolDefs = [
    {
      name: "add_task",
      description:
        "Add a new task to the Voice Copilot workspace with optional due label and priority.",
      inputSchema: {
        type: "object",
        properties: {
          title: { type: "string", description: "Task description" },
          due: { type: "string", description: "Due timeframe such as Today or Friday" },
          priority: { type: "string", enum: ["normal", "high"] },
        },
        required: ["title"],
      },
      execute: async (args = {}) => api.addTask(args),
    },
    {
      name: "complete_task",
      description:
        "Mark an open task in the Voice Copilot workspace as complete by id or title query.",
      inputSchema: {
        type: "object",
        properties: {
          taskId: { type: "string", description: "Optional task ID (e.g. task-1)" },
          query: { type: "string", description: "Optional fuzzy title query" },
        },
      },
      execute: async (args = {}) => api.completeTask(args),
    },
    {
      name: "add_expense",
      description: "Log an expense entry in the Voice Copilot workspace ledger.",
      inputSchema: {
        type: "object",
        properties: {
          amount: { type: "number", minimum: 0.01 },
          currency: { type: "string", enum: ["USD", "EUR", "GBP"] },
          category: { type: "string" },
          memo: { type: "string" },
        },
        required: ["amount", "memo"],
      },
      execute: async (args = {}) => api.addExpense(args),
    },
    {
      name: "export_workspace",
      description:
        "Export the current Voice Copilot workspace, turn trace, and 5-model telemetry as JSON or Markdown.",
      inputSchema: {
        type: "object",
        properties: {
          format: { type: "string", enum: ["json", "md", "csv"] },
        },
      },
      execute: async ({ format = "json" } = {}) => api.exportWorkspace(format),
    },
  ];

  const registered = [];
  for (const def of toolDefs) {
    try {
      mc.registerTool(def, { signal });
      registered.push(def.name);
    } catch {
      // Ignore duplicate registration or partial UA support.
    }
  }

  return {
    registered,
    controller: ac,
    cleanup() {
      ac.abort();
      if (typeof mc.unregisterTool === "function") {
        for (const name of registered) {
          try {
            mc.unregisterTool(name);
          } catch {
            // Already removed by signal abort.
          }
        }
      }
    },
  };
}

// ── DOM & Canvas Utilities (Zero innerHTML, Zero Raw Hex) ────────────────────

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v == null || v === false) continue;
    if (k === "class") node.className = v;
    else if (k === "textContent") node.textContent = String(v);
    else if (k === "value") node.value = String(v);
    else if (k === "disabled") node.disabled = Boolean(v);
    else if (k === "checked") node.checked = Boolean(v);
    else node.setAttribute(k, v === true ? "" : String(v));
  }
  for (const c of children) {
    if (c == null) continue;
    node.append(typeof c === "string" ? document.createTextNode(c) : c);
  }
  return node;
}

function readThemePalette() {
  const cs = getComputedStyle(document.documentElement);
  return {
    bg: cs.getPropertyValue("--bg-raised").trim() || "rgb(255 255 255)",
    bgSecondary: cs.getPropertyValue("--bg-secondary").trim() || "rgb(242 239 232)",
    text: cs.getPropertyValue("--color").trim() || "rgb(25 24 22)",
    muted: cs.getPropertyValue("--muted").trim() || "rgb(87 83 78)",
    border: cs.getPropertyValue("--border").trim() || "rgb(226 221 211)",
    accent: cs.getPropertyValue("--accent").trim() || "rgb(63 53 232)",
    good: cs.getPropertyValue("--good").trim() || "rgb(21 108 50)",
    warn: cs.getPropertyValue("--warn").trim() || "rgb(138 90 0)",
    bad: cs.getPropertyValue("--bad").trim() || "rgb(180 35 24)",
  };
}

function setupCanvasDpr(canvas, cssW, cssH) {
  const dpr = Math.min(2, globalThis.devicePixelRatio || 1);
  const targetW = Math.round(cssW * dpr);
  const targetH = Math.round(cssH * dpr);
  if (canvas.width !== targetW || canvas.height !== targetH) {
    canvas.width = targetW;
    canvas.height = targetH;
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return ctx;
}

// ── OPFS / localStorage Workspace Persistence ────────────────────────────────

const WORKSPACE_STORAGE_KEY = "webai-voice-copilot-workspace-v1";
const OPFS_FILE_NAME = "voice-copilot-workspace.json";

async function loadPersistedWorkspace() {
  try {
    if (navigator.storage?.getDirectory) {
      const root = await navigator.storage.getDirectory();
      const handle = await root.getFileHandle(OPFS_FILE_NAME);
      const file = await handle.getFile();
      const parsed = JSON.parse(await file.text());
      if (parsed && Array.isArray(parsed.tasks)) {
        return { workspace: parsed, storeMode: "OPFS" };
      }
    }
  } catch {
    // OPFS empty or unavailable; try localStorage fallback.
  }
  try {
    const raw = globalThis.localStorage?.getItem(WORKSPACE_STORAGE_KEY);
    if (raw) {
      const parsed = JSON.parse(raw);
      if (parsed && Array.isArray(parsed.tasks)) {
        return { workspace: parsed, storeMode: "localStorage" };
      }
    }
  } catch {
    // Storage restricted; use in-memory starter workspace.
  }
  return { workspace: createInitialWorkspace(), storeMode: "Memory" };
}

async function persistWorkspace(workspace) {
  const payload = JSON.stringify(workspace);
  try {
    globalThis.localStorage?.setItem(WORKSPACE_STORAGE_KEY, payload);
  } catch {
    // Ignore localStorage quota/private errors.
  }
  try {
    if (navigator.storage?.getDirectory) {
      const root = await navigator.storage.getDirectory();
      const handle = await root.getFileHandle(OPFS_FILE_NAME, { create: true });
      const writable = await handle.createWritable();
      await writable.write(payload);
      await writable.close();
      return "OPFS";
    }
  } catch {
    // OPFS unsupported in this context.
  }
  return "localStorage";
}

export function resolveSpeakRunAction(activePresetId, inputText, presets = VOICE_PRESETS) {
  const active = presets.find((p) => p.id === activePresetId) || presets[0];
  const trimmed = String(inputText ?? "").trim();
  if (!trimmed || (active && trimmed === active.utterance)) {
    return {
      mode: "preset",
      presetId: active?.id || presets[0].id,
      text: active?.utterance || "",
    };
  }
  return { mode: "custom", presetId: null, text: trimmed };
}

// ── Main Studio Controller ───────────────────────────────────────────────────

export function initVoiceCopilot({ createModelLoader, createModelPack, initStudioBar }) {
  const $ = (id) => document.getElementById(id);

  initStudioBar?.({ active: "showcases" });

  // DOM References
  const presetRow = $("presetRow");
  const utteranceInput = $("utteranceInput");
  const speakRunBtn = $("speakRunBtn");
  const micBtn = $("micBtn");
  const bargeInBtn = $("bargeInBtn");
  const audioFileInput = $("audioFileInput");
  const typedRunBtn = $("typedRunBtn");
  const autoPlayToggle = $("autoPlayToggle");
  const builtinAiToggle = $("builtinAiToggle");
  const builtinAiPill = $("builtinAiPill");
  const statusEl = $("copilotStatus");
  const sourceMetaPill = $("sourceMetaPill");
  const pipelineProgress = $("pipelineProgress");
  const workspaceFrame = $("workspaceFrame");

  const wfEls = {
    s1: { tile: $("wfStage1"), val: $("wfStage1Val"), sub: $("wfStage1Sub") },
    s2: { tile: $("wfStage2"), val: $("wfStage2Val"), sub: $("wfStage2Sub") },
    s3: { tile: $("wfStage3"), val: $("wfStage3Val"), sub: $("wfStage3Sub") },
    s4: { tile: $("wfStage4"), val: $("wfStage4Val"), sub: $("wfStage4Sub") },
    s5: { tile: $("wfStage5"), val: $("wfStage5Val"), sub: $("wfStage5Sub") },
  };

  const ringCanvas = $("ringCanvas");
  const dialCanvas = $("dialCanvas");
  const ringStatePill = $("ringStatePill");
  const stageBeacon = $("stageBeacon");
  const acousticStage = $("acousticStage");
  const stageHintText = $("stageHintText");
  const turnStatePill = $("turnStatePill");
  const transcriptBox = $("transcriptBox");
  const nliListEl = $("nliList");
  const toolCallPre = $("toolCallPre");
  const replyAudioPlayer = $("replyAudioPlayer");
  const replyTextPill = $("replyTextPill");
  const voiceSelect = $("voiceSelect");
  const speedRange = $("speedRange");
  const speedOut = $("speedOut");
  const turnThresholdRange = $("turnThresholdRange");
  const turnThresholdOut = $("turnThresholdOut");
  const bargeRange = $("bargeRange");
  const bargeOut = $("bargeOut");

  const persistPill = $("persistPill");
  const taskListEl = $("taskList");
  const timerListEl = $("timerList");
  const expenseListEl = $("expenseList");
  const expenseTotalPill = $("expenseTotalPill");
  const notesArea = $("notesArea");
  const traceListEl = $("traceList");
  const manualTaskForm = $("manualTaskForm");
  const manualTaskInput = $("manualTaskInput");
  const manualExpenseForm = $("manualExpenseForm");
  const manualExpAmount = $("manualExpAmount");
  const manualExpMemo = $("manualExpMemo");
  const resetWorkspaceBtn = $("resetWorkspaceBtn");
  const tabCountTasks = $("tabCountTasks");
  const tabCountTimers = $("tabCountTimers");
  const tabCountExpenses = $("tabCountExpenses");
  const tabCountNotes = $("tabCountNotes");
  const tabCountHistory = $("tabCountHistory");
  const wsTabButtons = [...document.querySelectorAll('[role="tab"][data-ws-tab]')];
  const wsTabPanels = [...document.querySelectorAll('[role="tabpanel"][data-ws-panel]')];

  const dlJsonBtn = $("dlJsonBtn");
  const dlMdBtn = $("dlMdBtn");
  const dlCsvBtn = $("dlCsvBtn");
  const dlWavBtn = $("dlWavBtn");

  const STAGE_LABELS = {
    stage1: "Stage 1 · Silero VAD v5",
    stage2: "Stage 2 · Smart-Turn v3",
    stage3: "Stage 3 · Moonshine Tiny ASR",
    stage4: "Stage 4 · DeBERTa-v3 Zero-Shot",
    stage5: "Stage 5 · KittenTTS Nano 0.8",
  };

  let s1ReleasedAt = -Infinity;
  let s2ReleasedAt = -Infinity;
  let s3ReleasedAt = -Infinity;
  let s4ReleasedAt = -Infinity;
  let s5ReleasedAt = -Infinity;

  const state = {
    activePresetId: VOICE_PRESETS[0].id,
    utterance: VOICE_PRESETS[0].utterance,
    voice: KITTEN_VOICES[0].alias,
    speed: 1.0,
    vadThreshold: DEFAULT_VAD_THRESHOLD,
    turnThreshold: DEFAULT_TURN_THRESHOLD,
    bargeInThreshold: DEFAULT_BARGE_IN_THRESHOLD,
    autoPlayReply: true,
    useBuiltinAi: true,
    builtinAiAvailability: "checking",
    persistMode: "Memory",
    packing: false,
    packPercent: null,
    pendingAction: null,
    activeWsTab: "tasks",
    synthesizing: false,
    running: false,
    speakingReply: false,
    bargeInTriggered: false,
    hasInputError: false,
    inputErrorMsg: null,
    readingFile: false,
    pageUnloading: false,
    runSeq: 0,
    autoRunDone: false,
    autoRunTimer: null,
    floorLabel: "Ready",
    ringBins: new Float32Array(36),
    liveMicVadProb: 0,
    ready: { stage1: false, stage2: false, stage3: false, stage4: false, stage5: false },
    stageInfo: { stage1: null, stage2: null, stage3: null, stage4: null, stage5: null },
    stageSnap: { stage1: null, stage2: null, stage3: null, stage4: null, stage5: null },
    latestRun: null,
    latestReplyWav: null,
    workspace: createInitialWorkspace(),
  };

  const pendingBlobUrls = new Set();
  function trackBlobUrl(url) {
    if (url) pendingBlobUrls.add(url);
    return url;
  }
  function revokeBlobUrl(url) {
    if (url && pendingBlobUrls.has(url)) {
      URL.revokeObjectURL(url);
      pendingBlobUrls.delete(url);
    }
  }

  let audioCtx = null;
  let activeSourceNode = null;
  let micStreamNode = null;
  let micProcessorNode = null;
  let micStreamMuteGain = null;

  function ensureAudioContext() {
    if (!audioCtx) {
      const AC = globalThis.AudioContext || globalThis.webkitAudioContext;
      if (AC) audioCtx = new AC();
    }
    return audioCtx;
  }

  function setStatus(msg, tone = "") {
    statusEl.textContent = msg;
    statusEl.classList.remove("ok", "err");
    if (tone === "ok") statusEl.classList.add("ok");
    if (tone === "err") statusEl.classList.add("err");
  }

  function setPipelineProgress(done, total) {
    if (!total || done <= 0) {
      pipelineProgress.hidden = true;
      pipelineProgress.value = 0;
      return;
    }
    pipelineProgress.hidden = false;
    pipelineProgress.max = total;
    pipelineProgress.value = done;
  }

  function setWaterfallTile(key, stateTag, valueText, subText) {
    const ref = wfEls[key];
    if (!ref) return;
    ref.tile.dataset.stageState = stateTag;
    ref.val.textContent = valueText;
    ref.sub.textContent = subText;
  }

  function resetWaterfall() {
    setWaterfallTile("s1", "idle", state.ready.stage1 ? "Ready" : "Waiting", "Silero VAD 2.24 MB");
    setWaterfallTile("s2", "idle", state.ready.stage2 ? "Ready" : "Waiting", "Smart-Turn 8.6 MB");
    setWaterfallTile("s3", "idle", state.ready.stage3 ? "Ready" : "Waiting", "Moonshine 28.2 MB");
    setWaterfallTile("s4", "idle", state.ready.stage4 ? "Ready" : "Waiting", "DeBERTa 95.9 MB");
    setWaterfallTile("s5", "idle", state.ready.stage5 ? "Ready" : "Waiting", "KittenTTS 27.65 MB");
  }

  // ── Barge-In & Audio Playback Control ──────────────────────────────────────

  function stopAssistantSpeech({ bargeIn = false } = {}) {
    if (activeSourceNode) {
      try {
        activeSourceNode.onended = null;
        activeSourceNode.stop();
      } catch {
        // Already stopped.
      }
      activeSourceNode = null;
    }
    try {
      replyAudioPlayer.pause();
    } catch {
      // Ignore pause errors.
    }
    const wasSpeaking = state.speakingReply;
    state.speakingReply = false;
    if (bargeIn) {
      state.bargeInTriggered = true;
      state.floorLabel = "Interrupted";
      ringStatePill.textContent = "Interrupted";
      ringStatePill.className = "vc-meta-chip is-warn";
      if (wasSpeaking) {
        setStatus(
          "Interrupted — assistant speech stopped immediately.",
          "ok",
        );
      } else {
        setStatus("Assistant speech silenced.", "ok");
      }
      drawRingCanvas();
    }
    syncControls();
  }

  async function playReplyPcm(pcm24k, sampleRate = TTS_SAMPLE_RATE) {
    stopAssistantSpeech({ bargeIn: false });
    if (!pcm24k || !pcm24k.length) return;
    const ctx = ensureAudioContext();
    if (!ctx) return;
    try {
      if (ctx.state === "suspended") await ctx.resume();
      const buffer = ctx.createBuffer(1, pcm24k.length, sampleRate);
      buffer.copyToChannel(pcm24k, 0);
      const src = ctx.createBufferSource();
      src.buffer = buffer;
      src.connect(ctx.destination);
      activeSourceNode = src;
      state.speakingReply = true;
      state.bargeInTriggered = false;
      state.floorLabel = "Speaking";
      ringStatePill.textContent = "Speaking";
      ringStatePill.className = "vc-meta-chip is-active";
      syncControls();
      drawRingCanvas();
      src.onended = () => {
        if (activeSourceNode === src) activeSourceNode = null;
        if (state.speakingReply) {
          state.speakingReply = false;
          state.floorLabel = "Ready";
          ringStatePill.textContent = "Ready";
          ringStatePill.className = "vc-meta-chip";
          drawRingCanvas();
          syncControls();
        }
      };
      src.start();
    } catch {
      state.speakingReply = false;
      syncControls();
    }
  }

  // ── Canvas Renderers (Sculptural Acoustic Ring + Smart-Turn Dial) ──────────

  function resolveAcousticStageState() {
    if (state.speakingReply) {
      return {
        key: "speaking",
        label: "Speaking — Tap to Interrupt",
        hint: "KittenTTS 24 kHz active · Tap ring or press Interrupt to barge in",
      };
    }
    if (micGuard.active) {
      return {
        key: "listening",
        label: "Listening",
        hint: "Live mic open · Silero VAD gating speech at 16 kHz",
      };
    }
    if (state.latestRun?.heldFloor && !state.running) {
      return {
        key: "holding",
        label: "Smart-Turn Holding Mid-Thought",
        hint: "Speaker paused mid-sentence · Holding the floor until turn completes",
      };
    }
    if (state.running || state.synthesizing) {
      return {
        key: "thinking",
        label: "Thinking",
        hint: "Running Silero VAD → Smart-Turn v3 → Moonshine ASR → DeBERTa-v3 locally",
      };
    }
    if (state.packing) {
      const pct = state.packPercent != null ? ` (${state.packPercent}%)` : "";
      return {
        key: "thinking",
        label: `Loading Local AI${pct}`,
        hint: "Downloading and initialising 5 CPU-WASM voice models locally",
      };
    }
    return {
      key: "ready",
      label: "Ready",
      hint: "Ready · Silero VAD 16 kHz · Smart-Turn v3 · Moonshine · DeBERTa · KittenTTS",
    };
  }

  function syncStageVisualState() {
    const stage = resolveAcousticStageState();
    if (stageBeacon) stageBeacon.dataset.stageState = stage.key;
    if (acousticStage) acousticStage.dataset.stageState = stage.key;
    if (ringStatePill) {
      ringStatePill.textContent = stage.label;
      ringStatePill.className = stage.key === "holding"
        ? "vc-meta-chip is-warn"
        : stage.key === "ready"
        ? "vc-meta-chip"
        : "vc-meta-chip is-active";
    }
    if (stageHintText) stageHintText.textContent = stage.hint;
  }

  function drawRingCanvas() {
    if (!ringCanvas) return;
    syncStageVisualState();
    const w = 380;
    const h = 200;
    const ctx = setupCanvasDpr(ringCanvas, w, h);
    const pal = readThemePalette();
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = pal.bg;
    ctx.fillRect(0, 0, w, h);

    const cx = w / 2;
    const cy = h / 2 - 2;
    const baseR = 46;
    const bins = state.ringBins;
    const count = bins.length;
    const reduced = globalThis.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches;
    const stage = resolveAcousticStageState();

    let ringColor = pal.accent;
    if (state.bargeInTriggered || stage.key === "holding") ringColor = pal.warn;
    else if (state.speakingReply) ringColor = pal.good;
    else if (micGuard.active) ringColor = pal.bad;

    // Subtle concentric studio telemetry circles
    ctx.save();
    ctx.strokeStyle = pal.border;
    ctx.lineWidth = 1;
    for (const rOff of [baseR - 14, baseR, baseR + 28, baseR + 46]) {
      ctx.beginPath();
      ctx.arc(cx, cy, rOff, 0, Math.PI * 2);
      ctx.stroke();
    }
    ctx.restore();

    // Sculptural radial acoustic spectrum bars
    ctx.strokeStyle = ringColor;
    ctx.lineWidth = 3.2;
    ctx.lineCap = "round";
    for (let i = 0; i < count; i++) {
      const angle = (i / count) * Math.PI * 2 - Math.PI / 2;
      const idleWave = 0.14 + 0.08 * Math.sin(i * 0.7);
      const rawBin = bins[i] || 0;
      const amp = rawBin > 0.02 ? (reduced ? Math.min(0.65, rawBin) : rawBin) : idleWave;
      const len = 7 + amp * 30;
      const x0 = cx + Math.cos(angle) * (baseR + 4);
      const y0 = cy + Math.sin(angle) * (baseR + 4);
      const x1 = cx + Math.cos(angle) * (baseR + 4 + len);
      const y1 = cy + Math.sin(angle) * (baseR + 4 + len);
      ctx.beginPath();
      ctx.moveTo(x0, y0);
      ctx.lineTo(x1, y1);
      ctx.stroke();
    }

    // Center telemetry readout
    ctx.fillStyle = pal.text;
    ctx.font = '600 13px "SF Mono", ui-monospace, Menlo, monospace';
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(
      state.latestRun?.vadSpeechRatio != null
        ? `VAD ${Math.round(state.latestRun.vadSpeechRatio * 100)}%`
        : micGuard.active
        ? `MIC ${Math.round(state.liveMicVadProb * 100)}%`
        : "16 kHz",
      cx,
      cy - 5,
    );
    ctx.fillStyle = pal.muted;
    ctx.font = '500 10.5px "Avenir Next", system-ui, -apple-system, sans-serif';
    ctx.fillText(
      stage.key === "speaking" ? "Tap to interrupt" : state.floorLabel || "Ready",
      cx,
      cy + 12,
    );
  }

  function drawTurnDialCanvas() {
    if (!dialCanvas) return;
    const w = 260;
    const h = 150;
    const ctx = setupCanvasDpr(dialCanvas, w, h);
    const pal = readThemePalette();
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = pal.bg;
    ctx.fillRect(0, 0, w, h);

    const cx = w / 2;
    const cy = 104;
    const r = 62;
    const prob = state.latestRun?.turnProb;
    const complete = state.latestRun?.turnComplete;

    // Background arc
    ctx.lineWidth = 12;
    ctx.lineCap = "round";
    ctx.strokeStyle = pal.bgSecondary;
    ctx.beginPath();
    ctx.arc(cx, cy, r, Math.PI, Math.PI * 2);
    ctx.stroke();

    // Threshold tick
    const threshAngle = Math.PI + clampNumber(state.turnThreshold, 0.1, 0.95, 0.5) * Math.PI;
    ctx.strokeStyle = pal.muted;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(cx + Math.cos(threshAngle) * (r - 10), cy + Math.sin(threshAngle) * (r - 10));
    ctx.lineTo(cx + Math.cos(threshAngle) * (r + 10), cy + Math.sin(threshAngle) * (r + 10));
    ctx.stroke();

    if (prob != null && Number.isFinite(prob)) {
      ctx.strokeStyle = complete ? pal.good : pal.warn;
      ctx.lineWidth = 12;
      ctx.beginPath();
      ctx.arc(cx, cy, r, Math.PI, Math.PI + clampNumber(prob, 0, 1, 0) * Math.PI);
      ctx.stroke();
    }

    ctx.fillStyle = pal.text;
    ctx.font = '700 20px "SF Mono", ui-monospace, Menlo, monospace';
    ctx.textAlign = "center";
    ctx.fillText(prob != null ? `${(prob * 100).toFixed(1)}%` : "–", cx, cy - 14);

    ctx.fillStyle = prob == null ? pal.muted : complete ? pal.good : pal.warn;
    ctx.font = '600 11px "Avenir Next", system-ui, -apple-system, sans-serif';
    ctx.fillText(
      prob == null
        ? "Awaiting Smart-Turn v3"
        : complete
        ? "Turn complete · Execute tool"
        : "Mid-thought · Holding floor",
      cx,
      cy + 20,
    );
  }

  // ── Renderers (NLI Bars, Workspace, Trace) ─────────────────────────────────

  function renderNliAndToolCall() {
    const run = state.latestRun;
    if (!run) {
      transcriptBox.textContent =
        "Speak, upload audio, or try a command below to see your live transcript and reply.";
      nliListEl.replaceChildren();
      toolCallPre.textContent = '{\n  "status": "awaiting_turn"\n}';
      return;
    }

    transcriptBox.textContent = run.heldFloor
      ? `[Smart-Turn v3 held floor — p(complete)=${(run.turnProb * 100).toFixed(1)}% < ${
        (state.turnThreshold * 100).toFixed(0)
      }%] Waiting for user to finish mid-thought pause…`
      : run.transcript || "(no speech transcribed)";

    const rows = Array.isArray(run.nliScores) ? run.nliScores : [];
    nliListEl.replaceChildren(
      ...rows.map((row, idx) => {
        const toolName = NLI_LABEL_TO_TOOL[row.label] || row.label;
        const pct = Math.round(clampNumber(row.score, 0, 1, 0) * 1000) / 10;
        const rowEl = el(
          "div",
          { class: `vc-nli-row${idx === 0 ? " is-winner" : ""}` },
          el("span", { textContent: toolName }),
          el(
            "div",
            { class: "vc-nli-bar-track" },
            el("div", { class: "vc-nli-bar-fill", style: `inline-size: ${pct}%` }),
          ),
          el("span", { textContent: `${pct.toFixed(1)}%` }),
        );
        return rowEl;
      }),
    );

    toolCallPre.textContent = JSON.stringify(
      run.heldFloor
        ? {
          decision: "HOLD_FLOOR",
          turnProbability: Number(run.turnProb?.toFixed(4) ?? 0),
          threshold: state.turnThreshold,
          reason: "Speaker paused mid-thought; Stage 3/4/5 skipped until turn completes.",
        }
        : {
          tool: run.toolCall?.tool || null,
          arguments: run.toolCall?.args || {},
          router: run.routerSource || "deberta-v3-xsmall-zeroshot",
          spokenReply: run.replyText || "",
        },
      null,
      2,
    );
  }

  function activateWorkspaceTab(tabName) {
    if (!tabName || !wsTabButtons.length) return;
    state.activeWsTab = tabName;
    for (const btn of wsTabButtons) {
      const active = btn.dataset.wsTab === tabName;
      btn.setAttribute("aria-selected", String(active));
      btn.tabIndex = active ? 0 : -1;
      btn.classList.toggle("is-active", active);
    }
    for (const panel of wsTabPanels) {
      panel.hidden = panel.dataset.wsPanel !== tabName;
    }
  }

  function renderWorkspace() {
    const ws = state.workspace;
    persistPill.textContent = `Saved · ${state.persistMode}`;
    if (tabCountTasks) tabCountTasks.textContent = String(ws.tasks.filter((t) => !t.done).length);
    if (tabCountTimers) tabCountTimers.textContent = String(ws.timers.length);
    if (tabCountExpenses) tabCountExpenses.textContent = String(ws.expenses.length);
    if (tabCountNotes) tabCountNotes.textContent = String(ws.notes.length);
    if (tabCountHistory) tabCountHistory.textContent = String(ws.trace.length);

    // Tasks
    taskListEl.replaceChildren(
      ...ws.tasks.map((t) => {
        const cb = el("input", {
          type: "checkbox",
          class: "vc-task-check",
          checked: t.done,
          "aria-label": `Toggle task ${t.title}`,
        });
        cb.addEventListener("change", () => {
          t.done = Boolean(cb.checked);
          void saveWorkspace();
          renderWorkspace();
        });
        const delBtn = el("button", {
          type: "button",
          class: "secondary",
          textContent: "Delete",
          "aria-label": `Delete task ${t.title}`,
        });
        delBtn.addEventListener("click", () => {
          ws.tasks = ws.tasks.filter((x) => x.id !== t.id);
          void saveWorkspace();
          renderWorkspace();
        });
        return el(
          "li",
          { class: `vc-item${t.done ? " is-done" : ""}` },
          el(
            "div",
            { class: "vc-item-main" },
            cb,
            el(
              "div",
              {},
              el("div", { class: "vc-item-title", textContent: t.title }),
              el("div", {
                class: "vc-item-meta",
                textContent: `Due: ${t.due} · Priority: ${t.priority}`,
              }),
            ),
          ),
          delBtn,
        );
      }),
    );

    // Timers
    timerListEl.replaceChildren(
      ...ws.timers.map((tm) => {
        const toggleBtn = el("button", {
          type: "button",
          class: "secondary",
          textContent: tm.running ? "Pause" : "Start",
          "aria-label": `${tm.running ? "Pause" : "Start"} timer ${tm.label}`,
        });
        toggleBtn.addEventListener("click", () => {
          if (tm.remainingSec <= 0) tm.remainingSec = tm.durationSec;
          tm.running = !tm.running;
          void saveWorkspace();
          renderWorkspace();
        });
        const rmBtn = el("button", {
          type: "button",
          class: "secondary",
          textContent: "Remove",
          "aria-label": `Remove timer ${tm.label}`,
        });
        rmBtn.addEventListener("click", () => {
          ws.timers = ws.timers.filter((x) => x.id !== tm.id);
          void saveWorkspace();
          renderWorkspace();
        });
        return el(
          "li",
          { class: "vc-item" },
          el(
            "div",
            { class: "vc-item-main" },
            el(
              "span",
              {
                class: `vc-clock-readout${tm.running ? " is-running" : ""}`,
                textContent: formatClockTimer(tm.remainingSec),
              },
            ),
            el(
              "div",
              {},
              el("div", { class: "vc-item-title", textContent: tm.label }),
              el("div", {
                class: "vc-item-meta",
                textContent: `${formatDurationShort(tm.durationSec)} total · ${
                  tm.running ? "Running" : "Paused"
                }`,
              }),
            ),
          ),
          el("div", { class: "vc-action-row" }, toggleBtn, rmBtn),
        );
      }),
    );

    // Expenses
    const totalSpend = ws.expenses.reduce((acc, e) => acc + (Number(e.amount) || 0), 0);
    expenseTotalPill.textContent = `Total: ${formatCurrencyAmount(totalSpend)}`;
    expenseListEl.replaceChildren(
      ...ws.expenses.map((exp) => {
        const rmBtn = el("button", {
          type: "button",
          class: "secondary",
          textContent: "Remove",
          "aria-label": `Remove expense ${exp.memo}`,
        });
        rmBtn.addEventListener("click", () => {
          ws.expenses = ws.expenses.filter((x) => x.id !== exp.id);
          void saveWorkspace();
          renderWorkspace();
        });
        return el(
          "li",
          { class: "vc-item" },
          el(
            "div",
            { class: "vc-item-main" },
            el("span", {
              class: "vc-amount-readout",
              textContent: formatCurrencyAmount(exp.amount, exp.currency),
            }),
            el(
              "div",
              {},
              el("div", { class: "vc-item-title", textContent: exp.memo }),
              el("div", { class: "vc-item-meta", textContent: exp.category }),
            ),
          ),
          rmBtn,
        );
      }),
    );

    // Notes
    const joinedNotes = ws.notes.join("\n");
    if (notesArea.value !== joinedNotes) notesArea.value = joinedNotes;

    // Trace
    traceListEl.replaceChildren(
      ...(ws.trace.length
        ? ws.trace.slice(0, 6).map((tr) =>
          el(
            "li",
            { class: "vc-item" },
            el(
              "div",
              {},
              el("div", {
                class: "vc-item-title",
                textContent: tr.tool
                  ? `${tr.tool} — ${tr.effectSummary}`
                  : `FLOOR HELD (p=${((tr.turnProb || 0) * 100).toFixed(1)}%)`,
              }),
              el("div", {
                class: "vc-item-meta",
                textContent: tr.transcript ? `"${tr.transcript}"` : "Mid-thought pause preserved",
              }),
            ),
          )
        )
        : [
          el(
            "li",
            { class: "vc-item" },
            el("span", { class: "vc-item-meta", textContent: "No voice turns executed yet." }),
          ),
        ]),
    );
  }

  async function saveWorkspace() {
    state.persistMode = await persistWorkspace(state.workspace);
    persistPill.textContent = `Saved · ${state.persistMode}`;
  }

  function syncControls() {
    const busy = state.running || state.readingFile || state.synthesizing;
    const allVoiceReady = state.ready.stage1 &&
      state.ready.stage2 &&
      state.ready.stage3 &&
      state.ready.stage4 &&
      state.ready.stage5;
    const canActivatePack = Boolean(packBar);
    const packBusy = state.packing;
    const pctSuffix = packBusy && state.packPercent != null ? ` (${state.packPercent}%)` : "";

    speakRunBtn.disabled = busy || packBusy || (!allVoiceReady && !canActivatePack);
    if (packBusy) {
      speakRunBtn.textContent = `Loading AI${pctSuffix}…`;
    } else if (!allVoiceReady) {
      speakRunBtn.textContent = `Enable AI & Speak (~${Math.round(TOTAL_PACK_SIZE_MB)} MB)`;
    } else {
      speakRunBtn.textContent = "Speak";
    }

    typedRunBtn.disabled = busy || packBusy || (!state.ready.stage4 && !canActivatePack);
    typedRunBtn.textContent = packBusy
      ? "Loading…"
      : !state.ready.stage4
      ? "Enable AI & Run"
      : "Run";

    micBtn.disabled = busy || packBusy || !micGuard.isSupported() ||
      (!state.ready.stage1 && !canActivatePack);
    micBtn.classList.toggle("is-recording", micGuard.active);
    micBtn.setAttribute("aria-pressed", String(micGuard.active));
    micBtn.textContent = micGuard.active
      ? "Stop Mic"
      : !state.ready.stage1
      ? "Enable AI & Mic"
      : "Live Mic";
    bargeInBtn.disabled = !state.speakingReply && !micGuard.active;

    dlJsonBtn.disabled = false;
    dlMdBtn.disabled = false;
    dlCsvBtn.disabled = false;
    dlWavBtn.disabled = !state.latestReplyWav;

    speedOut.textContent = `${state.speed.toFixed(2)}×`;
    turnThresholdOut.textContent = state.turnThreshold.toFixed(2);
    bargeOut.textContent = state.bargeInThreshold.toFixed(2);

    for (const btn of presetRow.querySelectorAll("button[data-preset-id]")) {
      btn.setAttribute("aria-pressed", String(btn.dataset.presetId === state.activePresetId));
      btn.disabled = busy || packBusy;
    }
    syncStageVisualState();
  }

  // ── Chrome Built-in AI (`LanguageModel`) Honest Probe & Optional Upgrade ───

  async function probeBuiltinAi() {
    const LM = globalThis.LanguageModel;
    if (!LM || typeof LM.availability !== "function") {
      state.builtinAiAvailability = "unavailable";
      builtinAiPill.textContent = "Built-in AI: Unavailable (using local router)";
      builtinAiPill.className = "vc-meta-chip";
      return;
    }
    try {
      const avail = await LM.availability({
        expectedInputs: [{ type: "text", languages: ["en"] }],
        expectedOutputs: [{ type: "text", languages: ["en"] }],
      });
      state.builtinAiAvailability = String(avail || "unavailable");
      if (avail === "available") {
        builtinAiPill.textContent = "Built-in AI: Available (0 MB)";
        builtinAiPill.className = "vc-meta-chip is-active";
      } else if (avail === "downloadable" || avail === "downloading") {
        builtinAiPill.textContent = `Built-in AI: ${avail}`;
        builtinAiPill.className = "vc-meta-chip";
      } else {
        builtinAiPill.textContent = "Built-in AI: Unavailable (using local router)";
        builtinAiPill.className = "vc-meta-chip";
      }
    } catch {
      state.builtinAiAvailability = "unavailable";
      builtinAiPill.textContent = "Built-in AI: Unavailable (using local router)";
      builtinAiPill.className = "vc-meta-chip";
    }
  }

  async function tryEnhanceWithBuiltinAi(transcript, nliToolCall) {
    if (!state.useBuiltinAi || state.builtinAiAvailability !== "available") {
      return {
        toolCall: nliToolCall,
        customReply: null,
        routerSource: "deberta-v3-xsmall-zeroshot",
      };
    }
    const LM = globalThis.LanguageModel;
    if (!LM || typeof LM.create !== "function") {
      return {
        toolCall: nliToolCall,
        customReply: null,
        routerSource: "deberta-v3-xsmall-zeroshot",
      };
    }
    let session = null;
    try {
      session = await LM.create({
        initialPrompts: [
          {
            role: "system",
            content:
              "Extract structured workspace tool arguments from the voice transcript and write a concise spoken reply.",
          },
        ],
        expectedInputs: [{ type: "text", languages: ["en"] }],
        expectedOutputs: [{ type: "text", languages: ["en"] }],
      });
      const raw = await session.prompt(buildBuiltinAiPrompt(transcript, state.workspace), {
        responseConstraint: BUILTIN_AI_TOOL_SCHEMA,
      });
      const parsed = JSON.parse(raw);
      const merged = mergeBuiltinAiToolCall(nliToolCall, parsed, state.workspace, transcript);
      return {
        toolCall: merged.toolCall,
        customReply: merged.customReply,
        routerSource: "deberta-v3 + Chrome Built-in LanguageModel",
      };
    } catch {
      return {
        toolCall: nliToolCall,
        customReply: null,
        routerSource: "deberta-v3-xsmall-zeroshot",
      };
    } finally {
      try {
        session?.destroy?.();
      } catch {
        // Ignore destroy errors.
      }
    }
  }

  // ── Audio File Decoding to 16 kHz Mono PCM ─────────────────────────────────

  async function decodeAudioBlobTo16k(blobOrBuf) {
    const ab = blobOrBuf instanceof ArrayBuffer ? blobOrBuf : await blobOrBuf.arrayBuffer();
    const ctx = ensureAudioContext();
    if (!ctx) throw new Error("Web Audio API is unavailable in this browser.");
    const decoded = await ctx.decodeAudioData(ab.slice(0));
    const mono = decoded.getChannelData(0);
    return {
      pcm16k: resampleLinear(mono, decoded.sampleRate, SPEECH_SAMPLE_RATE),
      durationSec: decoded.duration,
    };
  }

  // ── 5-Stage Neural Voice Agent Pipeline ────────────────────────────────────

  async function runStage4And5FromTranscript(
    transcript,
    {
      myRun,
      timings = { vadMs: 0, turnMs: 0, asrMs: 0 },
      turnMeta = { prob: 1, complete: true, speechRatio: 1 },
      playAudio = true,
    } = {},
  ) {
    const isStale = () => myRun !== state.runSeq || state.pageUnloading;
    const d4 = clients.stage4.disposeSeq;
    const d5 = clients.stage5.disposeSeq;

    // Stage 4: DeBERTa-v3 Zero-Shot Tool Intent Classification
    setWaterfallTile("s4", "running", "Routing…", "DeBERTa Zero-Shot");
    setStatus("Stage 4 · DeBERTa-v3 routing spoken intent across 6 workspace tools…");
    setPipelineProgress(4, 5);
    await yieldToMain();

    const nliRes = await clients.stage4.request("classify", {
      text: transcript,
      labels: TOOL_INTENTS.map((t) => t.nliLabel),
      hypothesisTemplate: TOOL_HYPOTHESIS_TEMPLATE,
      multiLabel: false,
    });
    if (isStale() || d4 !== clients.stage4.disposeSeq) return null;

    timings.nliMs = nliRes.ms ?? 0;
    const topScored = nliRes.scored?.[0];
    const toolName = NLI_LABEL_TO_TOOL[topScored?.label] || "summarize_workspace";
    const baseToolCall = parseToolSlots(toolName, transcript, state.workspace);
    const enhanced = await tryEnhanceWithBuiltinAi(transcript, baseToolCall);

    setWaterfallTile(
      "s4",
      "done",
      `${timings.nliMs} ms`,
      `${enhanced.toolCall.tool} (${Math.round((topScored?.score || 0) * 100)}%)`,
    );

    // Execute Workspace Tool Mutation
    const { nextWorkspace, replyText: deterministicReply, effectSummary } = executeToolCall(
      state.workspace,
      enhanced.toolCall,
    );
    const spokenReply = enhanced.customReply || deterministicReply;

    // Stage 5: KittenTTS Nano 0.8 Spoken Reply Synthesis
    let ttsRes = null;
    if (state.ready.stage5) {
      setWaterfallTile("s5", "running", "Speaking…", `KittenTTS (${state.voice})`);
      setStatus(`Stage 5 · KittenTTS (${state.voice}) synthesizing spoken reply…`);
      setPipelineProgress(5, 5);
      await yieldToMain();

      ttsRes = await clients.stage5.request("synthesize", {
        text: spokenReply,
        opts: { voice: state.voice, speed: state.speed, normalize: true },
      });
      if (isStale() || d5 !== clients.stage5.disposeSeq) return null;

      timings.ttsMs = ttsRes.ms ?? 0;
      setWaterfallTile(
        "s5",
        "done",
        `${timings.ttsMs} ms`,
        `${ttsRes.durSec?.toFixed(2) ?? "0.00"}s · ${state.voice}`,
      );

      if (ttsRes.wav) {
        const wavBytes = ttsRes.wav instanceof Uint8Array ? ttsRes.wav : new Uint8Array(ttsRes.wav);
        state.latestReplyWav = wavBytes;
        const oldUrl = replyAudioPlayer.dataset.blobUrl;
        const nextUrl = trackBlobUrl(
          URL.createObjectURL(new Blob([wavBytes], { type: "audio/wav" })),
        );
        replyAudioPlayer.src = nextUrl;
        replyAudioPlayer.dataset.blobUrl = nextUrl;
        if (oldUrl) revokeBlobUrl(oldUrl);
      }
      replyTextPill.textContent = spokenReply;
      replyTextPill.className = "vc-reply-text";
    } else {
      timings.ttsMs = 0;
      setWaterfallTile("s5", "idle", "Released", "Load voice model for audio");
      replyTextPill.textContent = `${spokenReply} (text only)`;
      replyTextPill.className = "vc-reply-text is-muted";
    }

    const traceEntry = {
      id: `turn-${Date.now()}`,
      timestamp: new Date().toISOString(),
      transcript,
      turnProb: turnMeta.prob,
      turnComplete: turnMeta.complete,
      tool: enhanced.toolCall.tool,
      args: enhanced.toolCall.args,
      nliScore: topScored?.score ?? 1,
      effectSummary,
      replyText: spokenReply,
      timings: { ...timings },
    };
    nextWorkspace.trace.unshift(traceEntry);
    state.workspace = nextWorkspace;
    await saveWorkspace();

    state.latestRun = {
      heldFloor: false,
      transcript,
      vadSpeechRatio: turnMeta.speechRatio,
      turnProb: turnMeta.prob,
      turnComplete: turnMeta.complete,
      nliScores: nliRes.scored || [],
      toolCall: enhanced.toolCall,
      routerSource: enhanced.routerSource,
      replyText: spokenReply,
      effectSummary,
      timings,
    };

    renderNliAndToolCall();
    const toolToTab = {
      add_task: "tasks",
      complete_task: "tasks",
      start_timer: "timers",
      add_expense: "expenses",
      append_note: "notes",
      summarize_workspace: "history",
    };
    const nextTab = toolToTab[enhanced.toolCall?.tool];
    if (nextTab) activateWorkspaceTab(nextTab);
    renderWorkspace();
    drawRingCanvas();
    drawTurnDialCanvas();
    setPipelineProgress(0, 0);

    const totalMs = (timings.vadMs || 0) +
      (timings.turnMs || 0) +
      (timings.asrMs || 0) +
      (timings.nliMs || 0) +
      (timings.ttsMs || 0);
    setStatus(
      `Executed ${enhanced.toolCall.tool} (${effectSummary}) in ${totalMs} ms total local inference.`,
      "ok",
    );

    if (playAudio && state.autoPlayReply && ttsRes?.pcm) {
      const pcm24 = ttsRes.pcm instanceof Float32Array ? ttsRes.pcm : new Float32Array(ttsRes.pcm);
      void playReplyPcm(pcm24, ttsRes.rate || TTS_SAMPLE_RATE);
    }

    return state.latestRun;
  }

  async function runAudioPipeline(pcm16k, { sourceLabel = "Voice Input", playAudio = true } = {}) {
    if (!state.ready.stage1 || !state.ready.stage2 || !state.ready.stage3 || !state.ready.stage4) {
      setStatus("Load Stages 1–4 before running the voice pipeline.", "err");
      return null;
    }
    if (state.running || state.pageUnloading) return null;

    stopAssistantSpeech({ bargeIn: false });
    state.running = true;
    state.bargeInTriggered = false;
    state.runSeq += 1;
    const myRun = state.runSeq;
    const d1 = clients.stage1.disposeSeq;
    const d2 = clients.stage2.disposeSeq;
    const d3 = clients.stage3.disposeSeq;
    const isStale = () => myRun !== state.runSeq || state.pageUnloading;

    state.ringBins = computeAcousticRingBins(pcm16k, 36);
    state.floorLabel = "Listening";
    ringStatePill.textContent = "Listening";
    ringStatePill.className = "vc-meta-chip is-active";
    drawRingCanvas();
    syncControls();

    const timings = { vadMs: 0, turnMs: 0, asrMs: 0, nliMs: 0, ttsMs: 0 };

    try {
      // Stage 1: Silero VAD v5
      setWaterfallTile("s1", "running", "Scanning…", "Silero VAD v5");
      setStatus(
        `Stage 1 · Silero VAD scanning ${sourceLabel} (${(pcm16k.length / 16000).toFixed(2)}s)…`,
      );
      setPipelineProgress(1, 5);
      await yieldToMain();

      const vadBuf = pcm16k.slice();
      const vadRes = await clients.stage1.request(
        "run",
        { pcm: vadBuf, opts: { threshold: state.vadThreshold } },
        [vadBuf.buffer],
      );
      if (isStale() || d1 !== clients.stage1.disposeSeq) return null;
      timings.vadMs = vadRes.ms ?? 0;
      const speechRatio = Number(vadRes.speechRatio ?? 0);
      const segCount = vadRes.segments?.length ?? 0;
      setWaterfallTile(
        "s1",
        "done",
        `${timings.vadMs} ms`,
        `${Math.round(speechRatio * 100)}% speech · ${segCount} seg`,
      );

      if (speechRatio <= 0.001 && segCount === 0) {
        state.floorLabel = "Silence";
        ringStatePill.textContent = "No speech";
        ringStatePill.className = "vc-meta-chip";
        state.latestRun = {
          heldFloor: false,
          transcript: "(no human speech detected above VAD threshold)",
          vadSpeechRatio: 0,
          turnProb: null,
          turnComplete: false,
          nliScores: [],
          toolCall: null,
          replyText: "",
          timings,
        };
        renderNliAndToolCall();
        drawRingCanvas();
        drawTurnDialCanvas();
        setPipelineProgress(0, 0);
        setStatus("Silero VAD detected silence only — Stages 2–5 skipped honestly.", "ok");
        return state.latestRun;
      }

      // Stage 2: Smart-Turn v3 Semantic Endpointing
      setWaterfallTile("s2", "running", "Endpointing…", "Smart-Turn v3");
      setStatus("Stage 2 · Smart-Turn v3 evaluating semantic end-of-turn prosody…");
      setPipelineProgress(2, 5);
      await yieldToMain();

      const turnBuf = pcm16k.slice();
      const turnRes = await clients.stage2.request(
        "predict",
        {
          pcm: turnBuf,
          opts: {
            sr: SPEECH_SAMPLE_RATE,
            threshold: state.turnThreshold,
            paddingMode: "left",
            includeMelPreview: false,
          },
        },
        [turnBuf.buffer],
      );
      if (isStale() || d2 !== clients.stage2.disposeSeq) return null;

      timings.turnMs = turnRes.ms ?? 0;
      const turnProb = Number(turnRes.prob ?? 0);
      const turnComplete = Boolean(turnRes.complete);

      if (!turnComplete) {
        setWaterfallTile(
          "s2",
          "held",
          `${timings.turnMs} ms · HELD`,
          `p=${(turnProb * 100).toFixed(1)}% < ${(state.turnThreshold * 100).toFixed(0)}%`,
        );
        setWaterfallTile("s3", "idle", "Skipped", "Waiting for turn end");
        setWaterfallTile("s4", "idle", "Skipped", "Waiting for turn end");
        setWaterfallTile("s5", "idle", "Skipped", "Floor held");
        turnStatePill.textContent = `Holding · ${(turnProb * 100).toFixed(0)}%`;
        turnStatePill.className = "vc-meta-chip is-warn";
        state.floorLabel = "Holding turn";
        ringStatePill.textContent = "Holding turn";
        ringStatePill.className = "vc-meta-chip is-warn";

        const heldTrace = {
          id: `turn-${Date.now()}`,
          timestamp: new Date().toISOString(),
          transcript: "",
          turnProb,
          turnComplete: false,
          tool: null,
          effectSummary: "Smart-Turn v3 held floor (mid-thought pause)",
          replyText: "",
          timings: { ...timings },
        };
        state.workspace.trace.unshift(heldTrace);
        await saveWorkspace();

        state.latestRun = {
          heldFloor: true,
          transcript: "",
          vadSpeechRatio: speechRatio,
          turnProb,
          turnComplete: false,
          nliScores: [],
          toolCall: null,
          replyText: "",
          timings,
        };
        renderNliAndToolCall();
        renderWorkspace();
        drawRingCanvas();
        drawTurnDialCanvas();
        setPipelineProgress(0, 0);
        setStatus(
          `Smart-Turn v3 held the floor (INCOMPLETE · p=${
            (turnProb * 100).toFixed(1)
          }%) — waiting for speaker to finish.`,
          "ok",
        );
        return state.latestRun;
      }

      setWaterfallTile(
        "s2",
        "done",
        `${timings.turnMs} ms`,
        `COMPLETE · ${(turnProb * 100).toFixed(1)}%`,
      );
      turnStatePill.textContent = `Complete · ${(turnProb * 100).toFixed(0)}%`;
      turnStatePill.className = "vc-meta-chip is-active";

      // Stage 3: Moonshine Tiny ASR
      setWaterfallTile("s3", "running", "Transcribing…", "Moonshine Tiny q8");
      setStatus("Stage 3 · Moonshine Tiny transcribing 16 kHz speech…");
      setPipelineProgress(3, 5);
      await yieldToMain();

      const asrBuf = pcm16k.slice();
      const asrRes = await clients.stage3.request(
        "transcribe",
        { audio: asrBuf, audioDur: pcm16k.length / SPEECH_SAMPLE_RATE, numBeams: 1 },
        [asrBuf.buffer],
      );
      if (isStale() || d3 !== clients.stage3.disposeSeq) return null;

      timings.asrMs = asrRes.ms ?? 0;
      const transcript = String(asrRes.text || "").trim();
      setWaterfallTile(
        "s3",
        "done",
        `${timings.asrMs} ms`,
        `${asrRes.tokens ?? "–"} tok · ${asrRes.speedup ? asrRes.speedup.toFixed(1) + "×" : "ok"}`,
      );

      if (!transcript) {
        state.latestRun = {
          heldFloor: false,
          transcript: "(empty Moonshine transcript)",
          vadSpeechRatio: speechRatio,
          turnProb,
          turnComplete: true,
          nliScores: [],
          toolCall: null,
          replyText: "",
          timings,
        };
        renderNliAndToolCall();
        drawRingCanvas();
        drawTurnDialCanvas();
        setPipelineProgress(0, 0);
        setStatus("Moonshine Tiny returned an empty transcript — no tool executed.", "ok");
        return state.latestRun;
      }

      return await runStage4And5FromTranscript(transcript, {
        myRun,
        timings,
        turnMeta: { prob: turnProb, complete: true, speechRatio },
        playAudio,
      });
    } catch (err) {
      if (isStale() || isDisposedError(err)) return null;
      setPipelineProgress(0, 0);
      setStatus(`Voice pipeline failed: ${String(err?.message || err)}`, "err");
      return null;
    } finally {
      if (myRun === state.runSeq) {
        state.running = false;
        syncControls();
      }
    }
  }

  async function runSpokenUtterance(
    text,
    {
      sourceLabel = "Custom Spoken Command",
      trimFrac = 1.0,
      trailingSilenceSec = 0.25,
      playAudio = true,
    } = {},
  ) {
    const spokenText = String(text || "").trim();
    if (!spokenText) {
      setStatus("Enter a spoken command before running.", "err");
      return null;
    }
    if (state.running || state.synthesizing || state.readingFile || state.pageUnloading) {
      return null;
    }
    if (!state.ready.stage5) {
      setStatus(
        "Load Stage 5 (KittenTTS) to synthesize spoken command audio, or type a command below.",
        "err",
      );
      return null;
    }

    clearInputError(state);
    stopAssistantSpeech({ bargeIn: false });
    state.synthesizing = true;
    syncControls();
    let pcm16 = null;
    try {
      setStatus(`Synthesizing spoken command waveform with KittenTTS (${state.voice})…`);
      const ttsInput = await clients.stage5.request("synthesize", {
        text: spokenText,
        opts: { voice: state.voice, speed: state.speed, normalize: true },
      });
      const pcm24 = ttsInput.pcm instanceof Float32Array
        ? ttsInput.pcm
        : new Float32Array(ttsInput.pcm || []);
      const pcm16Raw = resampleLinear(pcm24, ttsInput.rate || TTS_SAMPLE_RATE, SPEECH_SAMPLE_RATE);
      pcm16 = sliceAndPadAudio(pcm16Raw, {
        trimFrac,
        trailingSilenceSec,
        sampleRate: SPEECH_SAMPLE_RATE,
      });
    } catch (err) {
      if (!isDisposedError(err)) {
        setStatus(`Spoken preset synthesis failed: ${String(err?.message || err)}`, "err");
      }
      return null;
    } finally {
      state.synthesizing = false;
      syncControls();
    }
    return await runAudioPipeline(pcm16, { sourceLabel, playAudio });
  }

  async function runPreset(presetId, { playAudio = true } = {}) {
    if (state.running || state.synthesizing || state.readingFile || state.pageUnloading) {
      return null;
    }
    const preset = VOICE_PRESETS.find((p) => p.id === presetId) || VOICE_PRESETS[0];
    state.activePresetId = preset.id;
    state.utterance = preset.utterance;
    utteranceInput.value = preset.utterance;
    clearInputError(state);
    sourceMetaPill.textContent = preset.label;
    syncControls();

    if (preset.kind === "audio-url") {
      state.synthesizing = true;
      syncControls();
      let pcm16k = null;
      try {
        setStatus(`Loading ledgered human speech clip (${preset.label})…`);
        const url = new URL(preset.url, import.meta.url).href;
        const resp = await fetch(url);
        if (!resp.ok) throw new Error(`HTTP ${resp.status} loading ${preset.url}`);
        ({ pcm16k } = await decodeAudioBlobTo16k(await resp.arrayBuffer()));
      } catch (err) {
        setStatus(`Could not load preset clip: ${String(err?.message || err)}`, "err");
        return null;
      } finally {
        state.synthesizing = false;
        syncControls();
      }
      return await runAudioPipeline(pcm16k, { sourceLabel: preset.label, playAudio });
    }

    return await runSpokenUtterance(preset.utterance, {
      sourceLabel: preset.label,
      trimFrac: preset.trimFrac ?? 1.0,
      trailingSilenceSec: preset.trailingSilenceSec ?? 0.25,
      playAudio,
    });
  }

  async function runTypedCommand(rawText) {
    const text = String(rawText || "").trim();
    if (!text) {
      setStatus("Enter a command in the text box to route via DeBERTa-v3.", "err");
      return null;
    }
    if (!state.ready.stage4) {
      setStatus("Load Stage 4 (DeBERTa-v3 Zero-Shot) first.", "err");
      return null;
    }
    if (state.running || state.pageUnloading) return null;
    clearInputError(state);
    stopAssistantSpeech({ bargeIn: false });
    state.running = true;
    state.runSeq += 1;
    const myRun = state.runSeq;
    syncControls();
    setWaterfallTile("s1", "idle", "Text bypass", "Typed fallback");
    setWaterfallTile("s2", "idle", "Text bypass", "Typed fallback");
    setWaterfallTile("s3", "idle", "Text bypass", "Typed fallback");
    try {
      return await runStage4And5FromTranscript(text, {
        myRun,
        timings: { vadMs: 0, turnMs: 0, asrMs: 0 },
        turnMeta: { prob: 1, complete: true, speechRatio: 1 },
        playAudio: true,
      });
    } catch (err) {
      if (!isDisposedError(err)) {
        setStatus(`Typed command routing failed: ${String(err?.message || err)}`, "err");
      }
      return null;
    } finally {
      if (myRun === state.runSeq) {
        state.running = false;
        syncControls();
      }
    }
  }

  // ── File Upload / Drag-Drop / Paste Guard ──────────────────────────────────

  function handleInputError(err) {
    state.hasInputError = true;
    state.inputErrorMsg = String(err?.message || err || "Audio decode failed");
    state.readingFile = false;
    setPipelineProgress(0, 0);
    setStatus(state.inputErrorMsg, "err");
    syncControls();
  }

  async function handleFiles(fileList) {
    const file = Array.from(fileList || [])[0];
    if (!file) return;
    if (state.readingFile || state.running || state.synthesizing) {
      setStatus("Wait for the active voice turn to finish before loading a new file.", "err");
      return;
    }

    clearInputError(state);
    state.readingFile = true;
    syncControls();

    try {
      if (file.size > MAX_UPLOAD_BYTES) {
        throw new Error(
          `Audio file (${(file.size / 1e6).toFixed(1)} MB) exceeds the ${
            MAX_UPLOAD_BYTES / 1e6
          } MB local limit.`,
        );
      }
      setStatus(`Decoding ${file.name} locally at 16 kHz…`);
      const { pcm16k, durationSec } = await decodeAudioBlobTo16k(file);
      if (!pcm16k.length) {
        throw new Error(`No audio samples decoded from ${file.name}.`);
      }
      sourceMetaPill.textContent = `${file.name} · ${durationSec.toFixed(1)}s`;
      await runAudioPipeline(pcm16k, { sourceLabel: file.name, playAudio: true });
    } catch (err) {
      handleInputError(err);
    } finally {
      state.readingFile = false;
      audioFileInput.value = "";
      syncControls();
    }
  }

  // ── Stage Worker Clients, Loaders & Model Pack ─────────────────────────────

  const clients = {
    stage1: new StageWorkerClient({
      label: STAGE_LABELS.stage1,
      workerUrl: WORKER_URLS.stage1,
      resultTypes: ["result", "stream-ready", "stream"],
      supportsDispose: false,
    }),
    stage2: new StageWorkerClient({
      label: STAGE_LABELS.stage2,
      workerUrl: WORKER_URLS.stage2,
      resultTypes: ["result"],
      supportsDispose: true,
    }),
    stage3: new StageWorkerClient({
      label: STAGE_LABELS.stage3,
      workerUrl: WORKER_URLS.stage3,
      resultTypes: ["result"],
      supportsDispose: true,
    }),
    stage4: new StageWorkerClient({
      label: STAGE_LABELS.stage4,
      workerUrl: WORKER_URLS.stage4,
      resultTypes: ["result"],
      supportsDispose: true,
    }),
    stage5: new StageWorkerClient({
      label: STAGE_LABELS.stage5,
      workerUrl: WORKER_URLS.stage5,
      resultTypes: ["result"],
      supportsDispose: true,
    }),
  };

  const loaders = {};
  let packBar = null;

  function scheduleAutoRun() {
    if (state.autoRunDone || state.autoRunTimer) return;
    if (
      !state.ready.stage1 ||
      !state.ready.stage2 ||
      !state.ready.stage3 ||
      !state.ready.stage4 ||
      !state.ready.stage5
    ) {
      return;
    }
    state.autoRunTimer = setTimeout(() => {
      state.autoRunTimer = null;
      if (
        state.autoRunDone || state.packing || state.hasInputError || state.readingFile ||
        state.running
      ) {
        return;
      }
      state.autoRunDone = true;
      void runPreset(state.activePresetId, { playAudio: false });
    }, 80);
  }

  function onStageReady(stageId, info) {
    state.ready[stageId] = true;
    state.stageInfo[stageId] = info;
    resetWaterfall();
    syncControls();
    if (!state.packing && !state.hasInputError && !state.readingFile) {
      scheduleAutoRun();
    }
  }

  function formatSiblingReleaseMessage(releasedId) {
    const releaseTimes = {
      stage1: s1ReleasedAt,
      stage2: s2ReleasedAt,
      stage3: s3ReleasedAt,
      stage4: s4ReleasedAt,
      stage5: s5ReleasedAt,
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
      return "All 5 voice models released from memory. Cached ONNX weights stay on your device.";
    }
    return `${STAGE_LABELS[releasedId]} released from memory. ${remaining.join(", ")} remain${
      remaining.length === 1 ? "s" : ""
    } ready.`;
  }

  function onStageDispose(stageId) {
    const now = performance.now();
    if (stageId === "stage1") s1ReleasedAt = now;
    if (stageId === "stage2") s2ReleasedAt = now;
    if (stageId === "stage3") s3ReleasedAt = now;
    if (stageId === "stage4") s4ReleasedAt = now;
    if (stageId === "stage5") s5ReleasedAt = now;

    state.ready[stageId] = false;
    state.stageInfo[stageId] = null;
    if (state.running) {
      state.runSeq += 1;
      state.running = false;
      setPipelineProgress(0, 0);
    }
    if (!state.hasInputError) {
      setStatus(formatSiblingReleaseMessage(stageId));
    }
    syncControls();
  }

  function onStageError(stageId, err) {
    state.ready[stageId] = false;
    if (state.running) {
      state.runSeq += 1;
      state.running = false;
      setPipelineProgress(0, 0);
    }
    syncControls();
    setStatus(`${STAGE_LABELS[stageId] || stageId} failed: ${String(err?.message || err)}`, "err");
  }

  loaders.stage1 = createModelLoader({
    mount: $("loader-stage1"),
    group: false,
    label: "Stage 1 · Silero VAD v5",
    model: {
      modelId: "onnx-community/silero-vad",
      runtime: SILERO_RUNTIME,
      dtype: SILERO_DTYPE,
      sizeMB: SILERO_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => clients.stage1.load(onProgress),
    onReady: (info) => onStageReady("stage1", info),
    onError: (err) => onStageError("stage1", err),
    dispose: () => clients.stage1.dispose("Stage 1 Silero VAD released from memory"),
    onDispose: () => onStageDispose("stage1"),
  });

  loaders.stage2 = createModelLoader({
    mount: $("loader-stage2"),
    group: false,
    label: "Stage 2 · Smart-Turn v3",
    model: {
      modelId: "onnx-community/smart-turn-v3-ONNX",
      runtime: SMART_TURN_RUNTIME,
      dtype: SMART_TURN_DTYPE,
      sizeMB: SMART_TURN_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => clients.stage2.load(onProgress),
    onReady: (info) => onStageReady("stage2", info),
    onError: (err) => onStageError("stage2", err),
    dispose: () => clients.stage2.dispose("Stage 2 Smart-Turn v3 released from memory"),
    onDispose: () => onStageDispose("stage2"),
  });

  loaders.stage3 = createModelLoader({
    mount: $("loader-stage3"),
    group: false,
    label: "Stage 3 · Moonshine Tiny",
    model: {
      modelId: "onnx-community/moonshine-tiny-ONNX",
      runtime: MOONSHINE_RUNTIME,
      dtype: MOONSHINE_DTYPE,
      sizeMB: MOONSHINE_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => clients.stage3.load(onProgress),
    onReady: (info) => onStageReady("stage3", info),
    onError: (err) => onStageError("stage3", err),
    dispose: () => clients.stage3.dispose("Stage 3 Moonshine Tiny released from memory"),
    onDispose: () => onStageDispose("stage3"),
  });

  loaders.stage4 = createModelLoader({
    mount: $("loader-stage4"),
    group: false,
    label: "Stage 4 · DeBERTa-v3 NLI",
    model: {
      modelId: "MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33",
      runtime: DEBERTA_RUNTIME,
      dtype: DEBERTA_DTYPE,
      sizeMB: DEBERTA_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => clients.stage4.load(onProgress),
    onReady: (info) => onStageReady("stage4", info),
    onError: (err) => onStageError("stage4", err),
    dispose: () => clients.stage4.dispose("Stage 4 DeBERTa-v3 released from memory"),
    onDispose: () => onStageDispose("stage4"),
  });

  loaders.stage5 = createModelLoader({
    mount: $("loader-stage5"),
    group: false,
    label: "Stage 5 · KittenTTS Nano",
    model: {
      modelId: "KittenML/kitten-tts-nano-0.8-int8",
      runtime: KITTEN_RUNTIME,
      dtype: KITTEN_DTYPE,
      sizeMB: KITTEN_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => clients.stage5.load(onProgress),
    onReady: (info) => onStageReady("stage5", info),
    onError: (err) => onStageError("stage5", err),
    dispose: () => clients.stage5.dispose("Stage 5 KittenTTS released from memory"),
    onDispose: () => onStageDispose("stage5"),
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
      loaders: [loaders.stage1, loaders.stage2, loaders.stage3, loaders.stage4, loaders.stage5],
      title: `Local Voice Models (~${TOTAL_PACK_SIZE_MB} MB · runs on CPU)`,
      description:
        "Downloads and runs speech detection, turn-taking, transcription, command routing, and voice replies locally in your browser.",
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
        if (!anyTeardown && !state.running) {
          const pct = state.packPercent;
          if (pct != null) {
            pipelineProgress.hidden = false;
            pipelineProgress.max = 100;
            pipelineProgress.value = pct;
          } else {
            pipelineProgress.hidden = false;
            pipelineProgress.removeAttribute("value");
          }
          setStatus(
            packSnap.activeStageText ||
              `Loading local voice models (${packSnap.readyCount}/${packSnap.total} ready)…`,
          );
        }
      }
      state.packing = isBusy;
      syncControls();
      drawRingCanvas();
      if (wasPacking && !state.packing) {
        pipelineProgress.hidden = true;
        pipelineProgress.max = 5;
        pipelineProgress.value = 0;
        const wasTeardown = packTeardownSeen;
        packTeardownSeen = false;
        if (wasTeardown) {
          state.pendingAction = null;
          return;
        }
        const pSnap = packBar?.getSnapshot?.();
        if (pSnap?.state === "ready") {
          const pending = state.pendingAction;
          state.pendingAction = null;
          queueMicrotask(() => {
            if (state.packing || state.hasInputError || state.readingFile || state.running) return;
            if (pending) {
              void executePendingVoiceAction(pending);
            } else {
              scheduleAutoRun();
            }
          });
        } else if (state.pendingAction) {
          state.pendingAction = null;
        }
      }
    });
  }

  async function ensurePackAndRun(action) {
    const allVoiceReady = state.ready.stage1 &&
      state.ready.stage2 &&
      state.ready.stage3 &&
      state.ready.stage4 &&
      state.ready.stage5;
    const needsAll = action.type === "speak" || action.type === "preset";
    const readyNow = needsAll
      ? allVoiceReady
      : action.type === "typed"
      ? state.ready.stage4
      : action.type === "mic"
      ? state.ready.stage1
      : allVoiceReady;
    if (readyNow) {
      await executePendingVoiceAction(action);
      return;
    }
    if (!packBar) return;
    state.pendingAction = action;
    setStatus(
      `Downloading & initialising local voice models (~${
        Math.round(TOTAL_PACK_SIZE_MB)
      } MB) — runs 100% locally…`,
    );
    syncControls();
    await packBar.triggerPrimaryAction();
  }

  async function executePendingVoiceAction(action) {
    if (!action) return;
    if (action.type === "preset") {
      await runPreset(action.presetId, { playAudio: true });
      return;
    }
    if (action.type === "speak") {
      const resolved = resolveSpeakRunAction(state.activePresetId, utteranceInput.value);
      if (resolved.mode === "custom") {
        state.activePresetId = null;
        state.utterance = resolved.text;
        sourceMetaPill.textContent = "Custom command";
        syncControls();
        await runSpokenUtterance(resolved.text, { playAudio: true });
        return;
      }
      await runPreset(resolved.presetId, { playAudio: true });
      return;
    }
    if (action.type === "typed") {
      await runTypedCommand(utteranceInput.value);
      return;
    }
    if (action.type === "mic") {
      micBtn.click();
    }
  }

  // ── Live Mic Capture & Streaming Silero VAD Barge-In Tap ───────────────────

  const micGuard = createMicGuard({ maxDurationSec: 10 });

  function teardownLiveMicTap() {
    try {
      micProcessorNode?.disconnect();
      micStreamNode?.disconnect();
      micStreamMuteGain?.disconnect();
    } catch {
      // Ignore disconnect errors.
    }
    micProcessorNode = null;
    micStreamNode = null;
    micStreamMuteGain = null;
  }

  function attachLiveMicVadTap(stream) {
    teardownLiveMicTap();
    const ctx = ensureAudioContext();
    if (!ctx) return;
    try {
      if (ctx.state === "suspended") void ctx.resume();
      micStreamNode = ctx.createMediaStreamSource(stream);
      micProcessorNode = ctx.createScriptProcessor(2048, 1, 1);
      micStreamMuteGain = ctx.createGain();
      micStreamMuteGain.gain.value = 0;

      if (state.ready.stage1) {
        void clients.stage1.request("stream-reset").catch(() => {});
      }

      let vadStreaming = false;
      micProcessorNode.onaudioprocess = (ev) => {
        if (!micGuard.active || state.pageUnloading) return;
        const raw = ev.inputBuffer.getChannelData(0);
        state.ringBins = computeAcousticRingBins(raw, 36);
        drawRingCanvas();

        if (!state.ready.stage1 || vadStreaming) return;
        const pcm16 = resampleLinear(raw, ctx.sampleRate, SPEECH_SAMPLE_RATE);
        if (pcm16.length < 512) return;
        vadStreaming = true;
        const chunk = pcm16.subarray(0, Math.floor(pcm16.length / 512) * 512).slice();
        clients.stage1
          .request("stream-chunk", { pcm: chunk }, [chunk.buffer])
          .then((res) => {
            const p = Number(res?.last ?? 0);
            state.liveMicVadProb = p;
            if (state.speakingReply && p >= state.bargeInThreshold) {
              stopAssistantSpeech({ bargeIn: true });
            }
          })
          .catch(() => {})
          .finally(() => {
            vadStreaming = false;
          });
      };

      micStreamNode.connect(micProcessorNode);
      micProcessorNode.connect(micStreamMuteGain);
      micStreamMuteGain.connect(ctx.destination);
    } catch {
      teardownLiveMicTap();
    }
  }

  micBtn.addEventListener("click", async () => {
    if (micGuard.active) {
      micGuard.stop();
      teardownLiveMicTap();
      return;
    }
    if (!state.ready.stage1 && packBar) {
      void ensurePackAndRun({ type: "mic" });
      return;
    }
    try {
      clearInputError(state);
      stopAssistantSpeech({ bargeIn: false });
      setStatus("Requesting microphone with echoCancellation: true (0 bytes uploaded)…");
      await micGuard.start({
        onStateChange: () => {
          state.floorLabel = micGuard.active ? "Listening (Mic)" : "Idle";
          drawRingCanvas();
          syncControls();
        },
        onStream: (stream) => {
          attachLiveMicVadTap(stream);
        },
        onComplete: async (blob) => {
          teardownLiveMicTap();
          if (state.pageUnloading || !blob || blob.size === 0) return;
          try {
            setStatus("Decoding microphone turn at 16 kHz…");
            const { pcm16k, durationSec } = await decodeAudioBlobTo16k(blob);
            sourceMetaPill.textContent = `Live mic · ${durationSec.toFixed(1)}s`;
            await runAudioPipeline(pcm16k, { sourceLabel: "Live Mic", playAudio: true });
          } catch (err) {
            handleInputError(err);
          }
        },
      });
      if (micGuard.recording) {
        setStatus("🎙 Listening hands-free (max 10s) — click Stop Mic Turn when done.");
      }
    } catch (err) {
      teardownLiveMicTap();
      const msg = err?.name === "NotAllowedError"
        ? "Microphone permission denied. Use Spoken Command Presets or upload an audio file."
        : err?.name === "NotFoundError"
        ? "No microphone detected. Use Spoken Command Presets or upload an audio file."
        : `Microphone capture failed: ${String(err?.message || err)}`;
      setStatus(msg, "err");
      syncControls();
    }
  });

  // ── UI Bindings ────────────────────────────────────────────────────────────

  voiceSelect.replaceChildren(
    ...KITTEN_VOICES.map((v) =>
      el("option", { value: v.alias, textContent: `${v.alias} — ${v.tone}` })
    ),
  );
  voiceSelect.value = state.voice;

  presetRow.replaceChildren(
    ...VOICE_PRESETS.map((p) => {
      const btn = el(
        "button",
        {
          type: "button",
          class: `vc-preset-btn${p.kind === "tts-incomplete" ? " is-incomplete" : ""}`,
          "data-preset-id": p.id,
          "data-preset-kind": p.kind,
          "aria-pressed": String(p.id === state.activePresetId),
          title: p.utterance,
        },
        p.label,
      );
      btn.addEventListener("click", () => {
        state.activePresetId = p.id;
        state.utterance = p.utterance;
        utteranceInput.value = p.utterance;
        sourceMetaPill.textContent = p.label;
        syncControls();
        void ensurePackAndRun({ type: "preset", presetId: p.id });
      });
      return btn;
    }),
  );

  utteranceInput.value = state.utterance;
  utteranceInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !speakRunBtn.disabled) {
      e.preventDefault();
      void ensurePackAndRun({ type: "speak" });
    }
  });
  speakRunBtn.addEventListener("click", () => {
    void ensurePackAndRun({ type: "speak" });
  });

  typedRunBtn.addEventListener("click", () => void ensurePackAndRun({ type: "typed" }));
  bargeInBtn.addEventListener("click", () => stopAssistantSpeech({ bargeIn: true }));
  ringCanvas?.addEventListener("click", () => {
    if (state.speakingReply) stopAssistantSpeech({ bargeIn: true });
  });

  wsTabButtons.forEach((btn, idx) => {
    btn.addEventListener("click", () => activateWorkspaceTab(btn.dataset.wsTab));
    btn.addEventListener("keydown", (e) => {
      let targetIdx = null;
      if (e.key === "ArrowRight") targetIdx = (idx + 1) % wsTabButtons.length;
      else if (e.key === "ArrowLeft") {
        targetIdx = (idx - 1 + wsTabButtons.length) % wsTabButtons.length;
      } else if (e.key === "Home") targetIdx = 0;
      else if (e.key === "End") targetIdx = wsTabButtons.length - 1;
      if (targetIdx !== null) {
        e.preventDefault();
        activateWorkspaceTab(wsTabButtons[targetIdx].dataset.wsTab);
        wsTabButtons[targetIdx].focus();
      }
    });
  });

  autoPlayToggle.addEventListener("change", () => {
    state.autoPlayReply = Boolean(autoPlayToggle.checked);
  });
  builtinAiToggle.addEventListener("change", () => {
    state.useBuiltinAi = Boolean(builtinAiToggle.checked);
  });

  voiceSelect.addEventListener("change", () => {
    state.voice = voiceSelect.value || KITTEN_VOICES[0].alias;
  });
  speedRange.addEventListener("input", () => {
    state.speed = clampNumber(speedRange.value, 0.7, 1.4, 1.0);
    syncControls();
  });
  turnThresholdRange.addEventListener("input", () => {
    state.turnThreshold = clampNumber(turnThresholdRange.value, 0.2, 0.9, DEFAULT_TURN_THRESHOLD);
    drawTurnDialCanvas();
    syncControls();
  });
  bargeRange.addEventListener("input", () => {
    state.bargeInThreshold = clampNumber(bargeRange.value, 0.3, 0.9, DEFAULT_BARGE_IN_THRESHOLD);
    syncControls();
  });

  manualTaskForm.addEventListener("submit", (e) => {
    e.preventDefault();
    const title = manualTaskInput.value.trim();
    if (!title) return;
    const { nextWorkspace } = executeToolCall(state.workspace, {
      tool: "add_task",
      args: { title, due: "Today", priority: "normal" },
    });
    state.workspace = nextWorkspace;
    manualTaskInput.value = "";
    void saveWorkspace();
    renderWorkspace();
  });

  manualExpenseForm.addEventListener("submit", (e) => {
    e.preventDefault();
    const amount = Number(manualExpAmount.value);
    const memo = manualExpMemo.value.trim();
    if (!Number.isFinite(amount) || amount <= 0 || !memo) return;
    const { nextWorkspace } = executeToolCall(state.workspace, {
      tool: "add_expense",
      args: { amount, currency: "USD", category: "General", memo },
    });
    state.workspace = nextWorkspace;
    manualExpAmount.value = "";
    manualExpMemo.value = "";
    void saveWorkspace();
    renderWorkspace();
  });

  notesArea.addEventListener("input", () => {
    state.workspace.notes = notesArea.value
      .split("\n")
      .map((l) => l.trimEnd())
      .filter((l) => l.length > 0);
    void saveWorkspace();
  });

  resetWorkspaceBtn.addEventListener("click", () => {
    state.workspace = createInitialWorkspace();
    void saveWorkspace();
    renderWorkspace();
    setStatus("Workspace reset to starter tasks, timer, expense, and note.", "ok");
  });

  // Timer 1s tick interval
  const timerTickId = setInterval(() => {
    let changed = false;
    for (const tm of state.workspace.timers) {
      if (tm.running && tm.remainingSec > 0) {
        tm.remainingSec = Math.max(0, tm.remainingSec - 1);
        if (tm.remainingSec === 0) tm.running = false;
        changed = true;
      }
    }
    if (changed) {
      renderWorkspace();
    }
  }, 1000);

  // File input, drag-drop (NO stopPropagation; capture cleanup), paste, launchQueue
  let dragDepth = 0;
  function clearDropHover() {
    dragDepth = 0;
    delete workspaceFrame.dataset.dropHover;
  }

  audioFileInput.addEventListener("change", () => {
    clearDropHover();
    const files = Array.from(audioFileInput.files || []);
    if (files.length) void handleFiles(files);
    else audioFileInput.value = "";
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
    void handleFiles(files);
  });

  window.addEventListener("paste", (e) => {
    if (e.defaultPrevented || state.readingFile) return;
    const active = document.activeElement;
    if (
      active &&
      (active.tagName === "INPUT" ||
        active.tagName === "TEXTAREA" ||
        active.tagName === "SELECT" ||
        active.isContentEditable) &&
      active.type !== "file"
    ) {
      return;
    }
    const directFiles = Array.from(e.clipboardData?.files || []).filter(Boolean);
    const itemFiles = directFiles.length ? directFiles : Array.from(e.clipboardData?.items || [])
      .filter((it) => it.kind === "file")
      .map((it) => it.getAsFile?.())
      .filter(Boolean);
    if (itemFiles.length > 0) {
      e.preventDefault();
      void handleFiles(itemFiles);
    }
  });

  if (typeof window !== "undefined" && window.launchQueue?.setConsumer) {
    window.launchQueue.setConsumer(async (launchParams) => {
      const handles = Array.from(launchParams?.files || []);
      if (!handles.length) return;
      try {
        const files = await Promise.all(handles.map((h) => h.getFile()));
        await handleFiles(files);
      } catch (err) {
        handleInputError(err);
      }
    });
  }

  // Real Exports (.json, .md, .csv, .wav)
  function triggerBlobDownload(filename, data, mime) {
    const blob = data instanceof Blob ? data : new Blob([data], { type: mime });
    const url = trackBlobUrl(URL.createObjectURL(blob));
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.append(a);
    a.click();
    a.remove();
    setTimeout(() => revokeBlobUrl(url), 4000);
  }

  function buildExport(format) {
    if (format === "md") {
      return {
        filename: "voice-copilot-workspace.md",
        mime: "text/markdown;charset=utf-8",
        content: formatWorkspaceMarkdown(state.workspace, state.latestRun),
      };
    }
    if (format === "csv") {
      return {
        filename: "voice-copilot-trace.csv",
        mime: "text/csv;charset=utf-8",
        content: formatTraceCsv(state.workspace),
      };
    }
    return {
      filename: "voice-copilot-session.json",
      mime: "application/json;charset=utf-8",
      content: formatSessionJson({
        workspace: state.workspace,
        latestRun: state.latestRun,
        builtinAiStatus: state.builtinAiAvailability,
      }),
    };
  }

  dlJsonBtn.addEventListener("click", () => {
    const exp = buildExport("json");
    triggerBlobDownload(exp.filename, exp.content, exp.mime);
    setStatus(
      "Downloaded Voice Copilot Session JSON (.json) with upstreamModels provenance.",
      "ok",
    );
  });
  dlMdBtn.addEventListener("click", () => {
    const exp = buildExport("md");
    triggerBlobDownload(exp.filename, exp.content, exp.mime);
    setStatus("Downloaded Voice Copilot Workspace & Turn Log (.md).", "ok");
  });
  dlCsvBtn.addEventListener("click", () => {
    const exp = buildExport("csv");
    triggerBlobDownload(exp.filename, exp.content, exp.mime);
    setStatus("Downloaded OWASP-safe Tool Trace & Expenses (.csv).", "ok");
  });
  dlWavBtn.addEventListener("click", () => {
    if (!state.latestReplyWav) return;
    triggerBlobDownload("voice-copilot-reply.wav", state.latestReplyWav, "audio/wav");
    setStatus("Downloaded 24 kHz KittenTTS Assistant Reply (.wav).", "ok");
  });

  // WebMCP Tool Registration (exact 4 workspace tools)
  const webMcp = registerVoiceCopilotWebMcpTools({
    addTask: ({ title, due = "Today", priority = "normal" } = {}) => {
      const { nextWorkspace, replyText, effectSummary } = executeToolCall(state.workspace, {
        tool: "add_task",
        args: { title, due, priority },
      });
      state.workspace = nextWorkspace;
      void saveWorkspace();
      renderWorkspace();
      return { ok: true, effectSummary, replyText, tasks: state.workspace.tasks };
    },
    completeTask: ({ taskId = null, query = "" } = {}) => {
      const parsed = parseToolSlots("complete_task", query || "", state.workspace);
      const { nextWorkspace, replyText, effectSummary } = executeToolCall(state.workspace, {
        tool: "complete_task",
        args: { taskId: taskId || parsed.args.taskId, title: parsed.args.title },
      });
      state.workspace = nextWorkspace;
      void saveWorkspace();
      renderWorkspace();
      return { ok: true, effectSummary, replyText, tasks: state.workspace.tasks };
    },
    addExpense: ({ amount, currency = "USD", category = "General", memo = "Expense" } = {}) => {
      const { nextWorkspace, replyText, effectSummary } = executeToolCall(state.workspace, {
        tool: "add_expense",
        args: { amount, currency, category, memo },
      });
      state.workspace = nextWorkspace;
      void saveWorkspace();
      renderWorkspace();
      return { ok: true, effectSummary, replyText, expenses: state.workspace.expenses };
    },
    exportWorkspace: (format = "json") => buildExport(format),
  });

  const darkMq = globalThis.matchMedia?.("(prefers-color-scheme: dark)");
  darkMq?.addEventListener?.("change", () => {
    drawRingCanvas();
    drawTurnDialCanvas();
  });

  // Deterministic Cleanup on pagehide
  window.addEventListener("pagehide", () => {
    state.pageUnloading = true;
    clearInterval(timerTickId);
    if (state.autoRunTimer) clearTimeout(state.autoRunTimer);
    stopAssistantSpeech({ bargeIn: false });
    teardownLiveMicTap();
    micGuard.abort({ unloaded: true });
    webMcp.cleanup();
    if (audioCtx) {
      try {
        void audioCtx.close();
      } catch {
        // Ignore close errors.
      }
      audioCtx = null;
    }
    for (const url of [...pendingBlobUrls]) revokeBlobUrl(url);
    clients.stage1.dispose("Page unloading");
    clients.stage2.dispose("Page unloading");
    clients.stage3.dispose("Page unloading");
    clients.stage4.dispose("Page unloading");
    clients.stage5.dispose("Page unloading");
  });

  // Boot UI + Workspace + Built-in AI Probe
  void loadPersistedWorkspace().then(({ workspace, storeMode }) => {
    if (state.pageUnloading) return;
    state.workspace = workspace;
    state.persistMode = storeMode;
    renderWorkspace();
  });
  void probeBuiltinAi();
  resetWaterfall();
  renderNliAndToolCall();
  renderWorkspace();
  drawRingCanvas();
  drawTurnDialCanvas();
  syncControls();

  return {
    state,
    clients,
    loaders,
    packBar,
    micGuard,
    runPreset,
    runAudioPipeline,
    runTypedCommand,
    stopAssistantSpeech,
    handleFiles,
    buildExport,
  };
}
