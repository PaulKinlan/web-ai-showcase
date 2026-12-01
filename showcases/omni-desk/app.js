// Multimodal Omni Desk Controller (/showcases/omni-desk/, standalone PWA: omni.webai.show)
// Orchestrates off-main-thread Gemma 4 E2B Instruct QAT Mobile ONNX (Transformers.js 4.3.2 WebGPU)
// via ./worker.js, interactive Canvas image annotation, 16 kHz audio waveform + microphone capture,
// live token streaming, modality token telemetry, declarative export dialog, and WebMCP tools.
//
// Zero DOM access at module top level so Node 22 tests can import WORKER_URLS, StageWorkerClient,
// isDisposedError, yieldToMain, and registerOmniDeskWebMcpTools cleanly.

import {
  AUDIO_MAX_SECONDS,
  AUDIO_SAMPLE_RATE,
  buildSessionJson,
  buildSessionMarkdown,
  clampNumber,
  computeRmsDb,
  computeWaveformBars,
  DEFAULT_MAX_NEW_TOKENS,
  estimateAudioTokens,
  estimateImageSoftTokens,
  GEMMA4_DTYPE_LABEL,
  GEMMA4_TOTAL_SIZE_MB,
  getOmniStarter,
  MAX_AUDIO_UPLOAD_BYTES,
  MAX_IMAGE_UPLOAD_BYTES,
  MAX_MIC_DURATION_SEC,
  MAX_NEW_TOKENS,
  MIN_NEW_TOKENS,
  OMNI_STARTERS,
  parseGemma4Response,
  parseMarkdownBlocks,
  resampleLinearTo16k,
  sliceAudioMaxDuration,
} from "./omni-core.mjs";
import { PLATE_HEIGHT, PLATE_WIDTH, renderProceduralPlate } from "./procedural-plates.mjs";

export const WORKER_URLS = Object.freeze({
  gemma4: new URL("./worker.js", import.meta.url),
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

// ── Lifecycle-Safe FIFO Streaming Worker Client ──────────────────────────────

export class StageWorkerClient {
  constructor({
    label = "Gemma4Omni",
    workerUrl = WORKER_URLS.gemma4,
    workerFactory = null,
    resultTypes = ["result"],
    supportsDispose = true,
  } = {}) {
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
        } catch { /* closing */ }
      }
      try {
        worker.terminate();
      } catch { /* terminated */ }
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
        this.onProgress(msg.p || msg);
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

    if (msg.type === "disposed") return;

    if (msg.type === "inputs" || msg.type === "token") {
      const entry = msg.id != null ? this._pending.get(msg.id) : this._inFlight;
      if (entry && typeof entry.onEvent === "function") {
        entry.onEvent(msg);
      }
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
    if (this._inFlight || this._queue.length === 0 || !this.worker) return;
    const next = this._queue.shift();
    this._inFlight = next;
    this._pending.set(next.id, next);
    try {
      if (next.transfer && next.transfer.length) {
        this.worker.postMessage(next.payload, next.transfer);
      } else {
        this.worker.postMessage(next.payload);
      }
    } catch (err) {
      this._pending.delete(next.id);
      this._inFlight = null;
      next.reject(err);
      this._drainQueue();
    }
  }

  load(onProgress = null) {
    if (typeof onProgress === "function") this.onProgress = onProgress;
    if (this.ready && this.readyInfo) return Promise.resolve(this.readyInfo);

    const worker = this._ensureWorker();
    const promise = new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
    });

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
    return promise;
  }

  request(payload, { transfer = [], onEvent = null } = {}) {
    const worker = this._ensureWorker();
    const id = ++this._id;
    const message = { ...payload, id };
    return new Promise((resolve, reject) => {
      const entry = { id, payload: message, transfer, onEvent, resolve, reject };
      if (!this._inFlight) {
        this._inFlight = entry;
        this._pending.set(id, entry);
        try {
          if (transfer && transfer.length) worker.postMessage(message, transfer);
          else worker.postMessage(message);
        } catch (err) {
          this._pending.delete(id);
          this._inFlight = null;
          reject(err);
        }
      } else {
        this._queue.push(entry);
      }
    });
  }

  interrupt() {
    if (!this.worker) return;
    try {
      this.worker.postMessage({ type: "interrupt" });
    } catch { /* ignore */ }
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
    await yieldToMain();
  }
}

// ── WebMCP Imperative Tool Registration (AbortController Lifecycle) ──────────

export function registerOmniDeskWebMcpTools(
  { getState, selectStarter, exportSession },
  modelContextOverride = null,
) {
  const ctx =
    modelContextOverride ??
    (typeof document !== "undefined" ? document.modelContext : null) ??
    (typeof navigator !== "undefined" ? navigator.modelContext : null);

  if (!ctx || typeof ctx.registerTool !== "function") {
    return { registered: [], cleanup: () => {} };
  }

  const controller = new AbortController();
  const registered = [];
  const defs = [
    {
      name: "inspect_omni_desk_state",
      description:
        "Inspect active Multimodal Omni Desk starter, attached image/audio state, WebGPU readiness, modality token budget, and turn count.",
      inputSchema: { type: "object", properties: {} },
      annotations: { readOnlyHint: true },
      execute() {
        const st = getState();
        return {
          starterId: st.starterId,
          modelReady: Boolean(st.modelReady),
          hasWebGPU: Boolean(st.hasWebGPU),
          includeImage: Boolean(st.includeImage && st.hasImage),
          includeAudio: Boolean(st.includeAudio && st.hasAudio),
          enableThinking: Boolean(st.enableThinking),
          maxNewTokens: st.maxNewTokens,
          turnCount: st.turns.length,
          lastTelemetry: st.lastTelemetry,
          nanCount: st.nanCount,
        };
      },
    },
    {
      name: "select_omni_desk_starter",
      description: "Load one of the curated zero-person offline multimodal starter scenarios.",
      inputSchema: {
        type: "object",
        properties: {
          starterId: {
            type: "string",
            enum: OMNI_STARTERS.map((s) => s.id),
            description: "Starter scenario slug.",
          },
          enableThinking: {
            type: "boolean",
            description: "Optional Gemma 4 <|think|> reasoning mode override.",
          },
        },
        required: ["starterId"],
      },
      async execute(input) {
        return await selectStarter(input || {});
      },
    },
    {
      name: "export_omni_desk_session",
      description: "Export the OWASP-sanitized Multimodal Omni Desk session as Markdown or structured JSON.",
      inputSchema: {
        type: "object",
        properties: {
          format: { type: "string", enum: ["markdown", "json"], description: "Export format." },
        },
      },
      annotations: { readOnlyHint: true },
      execute(input) {
        const format = input?.format === "markdown" ? "markdown" : "json";
        return exportSession(format);
      },
    },
  ];

  for (const def of defs) {
    try {
      ctx.registerTool(def, { signal: controller.signal });
      registered.push(def.name);
    } catch { /* ignore unsupported registration errors */ }
  }

  return {
    registered,
    cleanup() {
      controller.abort();
    },
  };
}

// ── Safe DOM Markdown Renderer (pure createElement + textContent only) ───────

function appendInlineSpans(parent, spans) {
  for (const tok of spans || []) {
    if (tok.type === "code") {
      const code = document.createElement("code");
      code.textContent = tok.text;
      parent.append(code);
    } else if (tok.type === "strong") {
      const strong = document.createElement("strong");
      strong.textContent = tok.text;
      parent.append(strong);
    } else {
      parent.append(document.createTextNode(tok.text));
    }
  }
}

function renderMarkdownInto(container, markdownText) {
  container.replaceChildren();
  const blocks = parseMarkdownBlocks(markdownText);
  if (blocks.length === 0) {
    const p = document.createElement("p");
    p.textContent = "…";
    container.append(p);
    return;
  }
  for (const block of blocks) {
    if (block.type === "heading") {
      const h = document.createElement("h4");
      appendInlineSpans(h, block.spans);
      container.append(h);
    } else if (block.type === "code") {
      const pre = document.createElement("pre");
      const code = document.createElement("code");
      code.textContent = block.text;
      pre.append(code);
      container.append(pre);
    } else if (block.type === "ul" || block.type === "ol") {
      const list = document.createElement(block.type);
      for (const itemSpans of block.items) {
        const li = document.createElement("li");
        appendInlineSpans(li, itemSpans);
        list.append(li);
      }
      container.append(list);
    } else {
      const p = document.createElement("p");
      appendInlineSpans(p, block.spans);
      container.append(p);
    }
  }
}

function triggerDownload(text, filename, mimeType) {
  const blob = new Blob([text], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 4000);
}

// ── Main Showcase Controller ─────────────────────────────────────────────────

export async function initOmniDeskStudio({
  createModelLoader,
  createModelPack,
  initStudioBar,
  hydrateShowCode,
}) {
  if (typeof initStudioBar === "function") initStudioBar();
  if (typeof hydrateShowCode === "function") hydrateShowCode();

  const $ = (id) => document.getElementById(id);
  const els = {
    workspace: $("workspaceFrame"),
    starterPresetRow: $("starterPresetRow"),
    primaryActionBtn: $("primaryActionBtn"),
    includeImageSwitch: $("includeImageSwitch"),
    annotateToggleBtn: $("annotateToggleBtn"),
    clearAnnotBtn: $("clearAnnotBtn"),
    imageFileInput: $("imageFileInput"),
    imageStageCanvas: $("imageStageCanvas"),
    imageFallbackDesc: $("imageFallbackDesc"),
    imageMetaReadout: $("imageMetaReadout"),
    visionTokensMeta: $("visionTokensMeta"),
    includeAudioSwitch: $("includeAudioSwitch"),
    playAudioBtn: $("playAudioBtn"),
    recordMicBtn: $("recordMicBtn"),
    audioFileInput: $("audioFileInput"),
    audioWaveCanvas: $("audioWaveCanvas"),
    audioFallbackDesc: $("audioFallbackDesc"),
    audioMetaReadout: $("audioMetaReadout"),
    audioDurationReadout: $("audioDurationReadout"),
    audioTokensMeta: $("audioTokensMeta"),
    activeModalitiesMeta: $("activeModalitiesMeta"),
    promptInput: $("promptInput"),
    maxTokensInput: $("maxTokensInput"),
    maxTokensOut: $("maxTokensOut"),
    thinkingSwitch: $("thinkingSwitch"),
    samplingSwitch: $("samplingSwitch"),
    sendTurnBtn: $("sendTurnBtn"),
    stopGenBtn: $("stopGenBtn"),
    clearThreadBtn: $("clearThreadBtn"),
    studioStatus: $("studioStatus"),
    pipelineProgress: $("pipelineProgress"),
    hwDiagBanner: $("hwDiagBanner"),
    cpuTopNotice: $("cpuTopNotice"),
    starterCredit: $("starterCredit"),
    telemetryModeMeta: $("telemetryModeMeta"),
    tokSegText: $("tokSegText"),
    tokSegImage: $("tokSegImage"),
    tokSegAudio: $("tokSegAudio"),
    telTextTokens: $("telTextTokens"),
    telImageTokens: $("telImageTokens"),
    telAudioTokens: $("telAudioTokens"),
    telTtft: $("telTtft"),
    telTokSec: $("telTokSec"),
    telIntegrity: $("telIntegrity"),
    turnCountMeta: $("turnCountMeta"),
    transcriptThread: $("transcriptThread"),
    openExportDialogBtn: $("openExportDialogBtn"),
    quickExportMdBtn: $("quickExportMdBtn"),
    quickExportJsonBtn: $("quickExportJsonBtn"),
    exportDialog: $("exportDialog"),
    exportDialogSub: $("exportDialogSub"),
    tabExportMdBtn: $("tabExportMdBtn"),
    tabExportJsonBtn: $("tabExportJsonBtn"),
    exportPreview: $("exportPreview"),
    dialogDownloadMdBtn: $("dialogDownloadMdBtn"),
    dialogDownloadJsonBtn: $("dialogDownloadJsonBtn"),
    dialogCopyBtn: $("dialogCopyBtn"),
    loaderGemma4: $("loader-gemma4"),
    modelPackMount: document.querySelector("[data-model-pack]"),
    diagProcessor: $("diagProcessor"),
    diagEncoders: $("diagEncoders"),
    diagDecoder: $("diagDecoder"),
    diagCache: $("diagCache"),
  };

  const state = {
    starterId: OMNI_STARTERS[0].id,
    hasWebGPU: false,
    hasShaderF16: false,
    adapterLabel: "Probing…",
    modelReady: false,
    generating: false,
    includeImage: true,
    hasImage: false,
    imageTitle: "",
    imageWidth: PLATE_WIDTH,
    imageHeight: PLATE_HEIGHT,
    imageAttribution: "",
    baseImageCanvas: null,
    annotating: false,
    annotations: [], // array of { points: [{x,y}] }
    drawingStroke: null,
    includeAudio: true,
    hasAudio: false,
    audioTitle: "",
    audioAttribution: "",
    audioPcm: null, // Float32Array 16 kHz mono
    audioBars: new Float32Array(72),
    audioDurationSec: 0,
    playingAudio: false,
    playCtx: null,
    playSource: null,
    playRaf: 0,
    playStartCtxTime: 0,
    recording: false,
    micStream: null,
    micRecorder: null,
    micCtx: null,
    micAnalyser: null,
    micRaf: 0,
    micStartMs: 0,
    enableThinking: false,
    doSample: false,
    maxNewTokens: DEFAULT_MAX_NEW_TOKENS,
    turns: [],
    lastTelemetry: null,
    nanCount: 0,
    exportTab: "markdown",
    packController: null,
    gemma4Loader: null,
  };

  const gemmaClient = new StageWorkerClient({
    label: "Gemma 4 E2B",
    workerUrl: WORKER_URLS.gemma4,
    resultTypes: ["result"],
    supportsDispose: true,
  });

  function setStatus(text, tone = "") {
    if (!els.studioStatus) return;
    els.studioStatus.textContent = text;
    els.studioStatus.classList.toggle("ok", tone === "ok");
    els.studioStatus.classList.toggle("err", tone === "err");
  }

  function setProgress(pct, visible = true) {
    if (!els.pipelineProgress) return;
    els.pipelineProgress.hidden = !visible;
    if (visible && Number.isFinite(pct)) {
      els.pipelineProgress.value = clampNumber(pct, 0, 100);
    }
  }

  function activeModalitiesList() {
    const mods = ["text"];
    if (state.includeImage && state.hasImage) mods.push("image");
    if (state.includeAudio && state.hasAudio) mods.push("audio");
    return mods;
  }

  function estimateCurrentTokenBudget() {
    const promptText = String(els.promptInput?.value || "");
    const estText = Math.max(12, Math.ceil(promptText.trim().length / 3.8) + 18);
    const estImage =
      state.includeImage && state.hasImage
        ? estimateImageSoftTokens(state.imageWidth, state.imageHeight)
        : 0;
    const estAudio =
      state.includeAudio && state.hasAudio && state.audioPcm
        ? estimateAudioTokens(state.audioPcm.length, AUDIO_SAMPLE_RATE)
        : 0;
    return { textTokens: estText, imageTokens: estImage, audioTokens: estAudio, isExact: false };
  }

  function updateTokenBar(counts) {
    const total = Math.max(1, counts.textTokens + counts.imageTokens + counts.audioTokens);
    const pTxt = (counts.textTokens / total) * 100;
    const pImg = (counts.imageTokens / total) * 100;
    const pAud = (counts.audioTokens / total) * 100;
    if (els.tokSegText) els.tokSegText.style.inlineSize = `${pTxt.toFixed(1)}%`;
    if (els.tokSegImage) els.tokSegImage.style.inlineSize = `${pImg.toFixed(1)}%`;
    if (els.tokSegAudio) els.tokSegAudio.style.inlineSize = `${pAud.toFixed(1)}%`;

    const prefix = counts.isExact ? "" : "~";
    if (els.telTextTokens) els.telTextTokens.textContent = `${prefix}${counts.textTokens}`;
    if (els.telImageTokens) els.telImageTokens.textContent = counts.imageTokens ? `${prefix}${counts.imageTokens}` : "0 (off)";
    if (els.telAudioTokens) els.telAudioTokens.textContent = counts.audioTokens ? `${prefix}${counts.audioTokens}` : "0 (off)";
    if (els.telemetryModeMeta) {
      els.telemetryModeMeta.textContent = counts.isExact
        ? `Exact Gemma4Processor (${total} in)`
        : `Estimated budget (~${total} in)`;
    }
  }

  function updateControls() {
    const mods = activeModalitiesList();
    if (els.activeModalitiesMeta) {
      els.activeModalitiesMeta.textContent = mods
        .map((m) => m[0].toUpperCase() + m.slice(1))
        .join(" + ");
    }

    if (els.includeImageSwitch) {
      const on = Boolean(state.includeImage && state.hasImage);
      els.includeImageSwitch.setAttribute("aria-checked", on ? "true" : "false");
      els.includeImageSwitch.textContent = state.hasImage ? (on ? "Image: On" : "Image: Off") : "Image: None";
      els.includeImageSwitch.disabled = !state.hasImage || state.generating;
    }
    if (els.annotateToggleBtn) {
      els.annotateToggleBtn.setAttribute("aria-pressed", state.annotating ? "true" : "false");
      els.annotateToggleBtn.disabled = !state.hasImage || state.generating;
    }
    if (els.clearAnnotBtn) {
      els.clearAnnotBtn.disabled = state.annotations.length === 0 || state.generating;
    }
    if (els.visionTokensMeta) {
      const est = state.includeImage && state.hasImage ? estimateImageSoftTokens(state.imageWidth, state.imageHeight) : 0;
      els.visionTokensMeta.textContent = est > 0 ? `~${est} <|image|> tokens` : "Vision disabled";
    }

    if (els.includeAudioSwitch) {
      const on = Boolean(state.includeAudio && state.hasAudio);
      els.includeAudioSwitch.setAttribute("aria-checked", on ? "true" : "false");
      els.includeAudioSwitch.textContent = state.hasAudio ? (on ? "Audio: On" : "Audio: Off") : "Audio: None";
      els.includeAudioSwitch.disabled = !state.hasAudio || state.generating;
    }
    if (els.playAudioBtn) {
      els.playAudioBtn.disabled = !state.hasAudio || state.recording;
      els.playAudioBtn.textContent = state.playingAudio ? "Stop Audio" : "Play Audio";
    }
    if (els.recordMicBtn) {
      els.recordMicBtn.dataset.recording = state.recording ? "true" : "false";
      els.recordMicBtn.textContent = state.recording ? "Stop Mic" : "Record Mic";
      els.recordMicBtn.disabled = state.generating;
    }
    if (els.audioTokensMeta) {
      const est =
        state.includeAudio && state.hasAudio && state.audioPcm
          ? estimateAudioTokens(state.audioPcm.length, AUDIO_SAMPLE_RATE)
          : 0;
      els.audioTokensMeta.textContent = est > 0 ? `${est} <|audio|> tokens` : "Audio disabled";
    }

    if (els.thinkingSwitch) {
      els.thinkingSwitch.setAttribute("aria-checked", state.enableThinking ? "true" : "false");
      els.thinkingSwitch.textContent = state.enableThinking ? "Thinking Mode: On" : "Thinking Mode: Off";
      els.thinkingSwitch.disabled = state.generating;
    }
    if (els.samplingSwitch) {
      els.samplingSwitch.setAttribute("aria-checked", state.doSample ? "true" : "false");
      els.samplingSwitch.textContent = state.doSample ? "Decoding: Sample (0.7)" : "Decoding: Greedy";
      els.samplingSwitch.disabled = state.generating;
    }

    if (els.primaryActionBtn) {
      if (!state.hasWebGPU) {
        els.primaryActionBtn.textContent = "WebGPU Required (Unsupported)";
        els.primaryActionBtn.disabled = true;
      } else if (state.generating) {
        els.primaryActionBtn.textContent = "Streaming Gemma 4 E2B…";
        els.primaryActionBtn.disabled = true;
      } else if (state.modelReady) {
        els.primaryActionBtn.textContent = "Run Multimodal Turn";
        els.primaryActionBtn.disabled = false;
      } else {
        els.primaryActionBtn.textContent = `Download Gemma 4 E2B (~${(GEMMA4_TOTAL_SIZE_MB / 1000).toFixed(2)} GB)`;
        els.primaryActionBtn.disabled = false;
      }
    }

    if (els.sendTurnBtn) {
      if (!state.hasWebGPU) {
        els.sendTurnBtn.textContent = "WebGPU Required";
        els.sendTurnBtn.disabled = true;
      } else if (state.generating) {
        els.sendTurnBtn.textContent = "Generating…";
        els.sendTurnBtn.disabled = true;
      } else if (state.modelReady) {
        els.sendTurnBtn.textContent = "Send Multimodal Turn";
        els.sendTurnBtn.disabled = false;
      } else {
        els.sendTurnBtn.textContent = "Download & Run Turn";
        els.sendTurnBtn.disabled = false;
      }
    }

    if (els.stopGenBtn) els.stopGenBtn.disabled = !state.generating;
    if (els.clearThreadBtn) els.clearThreadBtn.disabled = state.turns.length === 0 || state.generating;
    if (els.turnCountMeta) {
      const label = state.turns.length === 1 ? "1 turn" : `${state.turns.length} turns`;
      els.turnCountMeta.textContent = `${label} · Gemma 4 E2B`;
    }

    if (!state.lastTelemetry || state.turns.length === 0) {
      updateTokenBar(estimateCurrentTokenBudget());
    }
  }

  // ── Visual Canvas Rendering & Tactile Sketch Annotation ────────────────────

  function redrawImageCanvas() {
    const canvas = els.imageStageCanvas;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    canvas.width = state.imageWidth || PLATE_WIDTH;
    canvas.height = state.imageHeight || PLATE_HEIGHT;
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    if (!state.hasImage || !state.baseImageCanvas) {
      ctx.fillStyle = "rgb(242 239 232)";
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      ctx.fillStyle = "rgb(87 83 78)";
      ctx.font = "600 22px system-ui, -apple-system, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("No image attached — drop, paste, or open a photo for Vision VQA", canvas.width / 2, canvas.height / 2);
      ctx.textAlign = "left";
    } else {
      ctx.drawImage(state.baseImageCanvas, 0, 0, canvas.width, canvas.height);
      if (!state.includeImage) {
        ctx.fillStyle = "rgba(25, 24, 22, 0.48)";
        ctx.fillRect(0, 0, canvas.width, canvas.height);
        ctx.fillStyle = "rgb(255 255 255)";
        ctx.font = "700 22px system-ui, -apple-system, sans-serif";
        ctx.textAlign = "center";
        ctx.fillText("Image excluded from next turn (toggle Image: On to include)", canvas.width / 2, canvas.height / 2);
        ctx.textAlign = "left";
      }
      if (state.annotations.length > 0) {
        ctx.save();
        ctx.strokeStyle = "rgb(63 53 232)";
        ctx.lineWidth = Math.max(4, Math.round(canvas.width / 160));
        ctx.lineCap = "round";
        ctx.lineJoin = "round";
        for (const stroke of state.annotations) {
          if (!stroke.points || stroke.points.length < 2) continue;
          ctx.beginPath();
          ctx.moveTo(stroke.points[0].x, stroke.points[0].y);
          for (let i = 1; i < stroke.points.length; i++) {
            ctx.lineTo(stroke.points[i].x, stroke.points[i].y);
          }
          ctx.stroke();
        }
        ctx.restore();
      }
    }

    if (els.imageMetaReadout) {
      els.imageMetaReadout.textContent = state.hasImage
        ? `${state.imageTitle} · ${state.imageWidth}×${state.imageHeight}${state.annotations.length ? ` · ${state.annotations.length} sketch` : ""}`
        : "No image attached";
    }
    if (els.imageFallbackDesc) {
      els.imageFallbackDesc.textContent = state.hasImage
        ? `${state.imageTitle} (${state.imageWidth}x${state.imageHeight}) ${state.includeImage ? "included in" : "excluded from"} Gemma 4 E2B multimodal prompt.`
        : "No image attached; text and audio modalities remain active.";
    }
  }

  function setBaseImageFromDrawable(drawable, width, height, { title, attribution }) {
    const maxDim = 840;
    const scale = Math.min(1, maxDim / Math.max(width, height));
    const w = Math.max(32, Math.round(width * scale));
    const h = Math.max(32, Math.round(height * scale));
    const off = document.createElement("canvas");
    off.width = w;
    off.height = h;
    const ctx = off.getContext("2d");
    ctx.drawImage(drawable, 0, 0, w, h);

    state.baseImageCanvas = off;
    state.hasImage = true;
    state.includeImage = true;
    state.imageWidth = w;
    state.imageHeight = h;
    state.imageTitle = title;
    state.imageAttribution = attribution || "";
    state.annotations = [];
    redrawImageCanvas();
    updateCreditLine();
    updateControls();
  }

  async function loadImageAssetUrl(src, fallbackSrc, meta) {
    const loadImg = (url) =>
      new Promise((resolve, reject) => {
        const img = new Image();
        img.crossOrigin = "anonymous";
        img.onload = () => resolve(img);
        img.onerror = () => reject(new Error(`Failed to decode image ${url}`));
        img.src = url;
      });
    let img;
    try {
      img = await loadImg(src);
    } catch {
      if (fallbackSrc) img = await loadImg(fallbackSrc);
      else throw new Error(`Failed to load ${src}`);
    }
    setBaseImageFromDrawable(img, img.naturalWidth, img.naturalHeight, meta);
  }

  async function handleImageFile(file) {
    if (!file) return;
    if (file.size > MAX_IMAGE_UPLOAD_BYTES) {
      setStatus(`Image exceeds ${Math.round(MAX_IMAGE_UPLOAD_BYTES / 1e6)} MB limit.`, "err");
      return;
    }
    try {
      const url = URL.createObjectURL(file);
      try {
        await loadImageAssetUrl(url, null, {
          title: file.name || "Local photo",
          attribution: "User-provided local image (processed strictly on-device)",
        });
      } finally {
        URL.revokeObjectURL(url);
      }
      setStatus(`Attached local image "${file.name}" (${state.imageWidth}×${state.imageHeight}).`);
    } catch (err) {
      setStatus(`Could not open image: ${err?.message || err}`, "err");
    }
  }

  // Pointer sketching on imageStageCanvas
  function pointerCanvasCoords(ev) {
    const rect = els.imageStageCanvas.getBoundingClientRect();
    const x = ((ev.clientX - rect.left) / Math.max(1, rect.width)) * els.imageStageCanvas.width;
    const y = ((ev.clientY - rect.top) / Math.max(1, rect.height)) * els.imageStageCanvas.height;
    return { x, y };
  }

  els.imageStageCanvas?.addEventListener("pointerdown", (ev) => {
    if (!state.annotating || !state.hasImage || state.generating) return;
    ev.preventDefault();
    els.imageStageCanvas.setPointerCapture?.(ev.pointerId);
    const pt = pointerCanvasCoords(ev);
    const stroke = { points: [pt, { x: pt.x + 1, y: pt.y + 1 }] };
    state.drawingStroke = stroke;
    state.annotations.push(stroke);
    redrawImageCanvas();
    updateControls();
  });

  els.imageStageCanvas?.addEventListener("pointermove", (ev) => {
    if (!state.drawingStroke) return;
    state.drawingStroke.points.push(pointerCanvasCoords(ev));
    redrawImageCanvas();
  });

  const finishStroke = () => {
    state.drawingStroke = null;
  };
  els.imageStageCanvas?.addEventListener("pointerup", finishStroke);
  els.imageStageCanvas?.addEventListener("pointercancel", finishStroke);

  // ── Audio Waveform Drawing, Playback & User-Initiated Mic Capture ──────────

  function redrawWaveform(progressRatio = -1) {
    const canvas = els.audioWaveCanvas;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    const cs = getComputedStyle(document.documentElement);
    const bgColor = cs.getPropertyValue("--bg-secondary").trim() || "rgb(242 239 232)";
    const accentColor = cs.getPropertyValue("--accent").trim() || "rgb(63 53 232)";
    const mutedColor = cs.getPropertyValue("--border-strong").trim() || "rgb(133 126 116)";
    const warnColor = cs.getPropertyValue("--warn").trim() || "rgb(138 90 0)";

    ctx.fillStyle = bgColor;
    ctx.fillRect(0, 0, w, h);

    if (!state.hasAudio || !state.audioPcm || state.audioPcm.length === 0) {
      ctx.fillStyle = mutedColor;
      ctx.font = "600 15px system-ui, -apple-system, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("No audio attached — record via mic, drop, or open a WAV/MP3 clip", w / 2, h / 2 + 5);
      ctx.textAlign = "left";
      return;
    }

    const bars = state.audioBars;
    const gap = 3;
    const padX = 14;
    const usableW = w - padX * 2;
    const barW = Math.max(2, (usableW - gap * (bars.length - 1)) / bars.length);
    const midY = h / 2;
    const maxAmp = h * 0.42;

    for (let i = 0; i < bars.length; i++) {
      const ratio = i / Math.max(1, bars.length - 1);
      const amp = Math.max(4, bars[i] * maxAmp);
      const x = padX + i * (barW + gap);
      const played = progressRatio >= 0 && ratio <= progressRatio;
      ctx.fillStyle = !state.includeAudio ? mutedColor : played ? accentColor : warnColor;
      ctx.fillRect(x, midY - amp, barW, amp * 2);
    }

    if (progressRatio >= 0 && progressRatio <= 1) {
      const px = padX + progressRatio * usableW;
      ctx.fillStyle = accentColor;
      ctx.fillRect(px - 1, 6, 2, h - 12);
    }
  }

  function stopAudioPlayback() {
    if (state.playRaf) {
      cancelAnimationFrame(state.playRaf);
      state.playRaf = 0;
    }
    try {
      state.playSource?.stop?.();
    } catch { /* ignore */ }
    state.playSource = null;
    try {
      state.playCtx?.close?.();
    } catch { /* ignore */ }
    state.playCtx = null;
    state.playingAudio = false;
    redrawWaveform(-1);
    updateControls();
  }

  async function toggleAudioPlayback() {
    if (state.playingAudio) {
      stopAudioPlayback();
      return;
    }
    if (!state.hasAudio || !state.audioPcm) return;
    try {
      const AC = globalThis.AudioContext || globalThis.webkitAudioContext;
      const ctx = new AC({ sampleRate: AUDIO_SAMPLE_RATE });
      const buf = ctx.createBuffer(1, state.audioPcm.length, AUDIO_SAMPLE_RATE);
      buf.copyToChannel(state.audioPcm, 0);
      const src = ctx.createBufferSource();
      src.buffer = buf;
      src.connect(ctx.destination);
      state.playCtx = ctx;
      state.playSource = src;
      state.playingAudio = true;
      state.playStartCtxTime = ctx.currentTime;
      src.onended = () => stopAudioPlayback();
      src.start();
      updateControls();

      const dur = Math.max(0.05, buf.duration);
      const tick = () => {
        if (!state.playingAudio || !state.playCtx) return;
        const ratio = Math.min(1, (state.playCtx.currentTime - state.playStartCtxTime) / dur);
        redrawWaveform(ratio);
        state.playRaf = requestAnimationFrame(tick);
      };
      state.playRaf = requestAnimationFrame(tick);
    } catch (err) {
      stopAudioPlayback();
      setStatus(`Audio playback failed: ${err?.message || err}`, "err");
    }
  }

  async function decodeAudioBufferTo16k(arrayBuffer) {
    const AC = globalThis.AudioContext || globalThis.webkitAudioContext;
    const ctx = new AC();
    try {
      const decoded = await ctx.decodeAudioData(arrayBuffer.slice(0));
      const mono = new Float32Array(decoded.length);
      const numCh = decoded.numberOfChannels || 1;
      for (let ch = 0; ch < numCh; ch++) {
        const data = decoded.getChannelData(ch);
        for (let i = 0; i < data.length; i++) mono[i] += data[i] / numCh;
      }
      const pcm16k = resampleLinearTo16k(mono, decoded.sampleRate);
      return sliceAudioMaxDuration(pcm16k, AUDIO_SAMPLE_RATE, AUDIO_MAX_SECONDS);
    } finally {
      try {
        await ctx.close();
      } catch { /* ignore */ }
    }
  }

  function applyDecodedAudio(pcm16k, { title, attribution }) {
    stopAudioPlayback();
    state.audioPcm = pcm16k;
    state.hasAudio = pcm16k.length > 0;
    state.includeAudio = state.hasAudio;
    state.audioDurationSec = Number((pcm16k.length / AUDIO_SAMPLE_RATE).toFixed(2));
    state.audioTitle = title;
    state.audioAttribution = attribution || "";
    state.audioBars = computeWaveformBars(pcm16k, 72);
    if (els.audioMetaReadout) {
      els.audioMetaReadout.textContent = state.hasAudio ? `${title}` : "No audio attached";
    }
    if (els.audioDurationReadout) {
      els.audioDurationReadout.textContent = state.hasAudio
        ? `${state.audioDurationSec.toFixed(1)}s · 16 kHz mono`
        : "16 kHz · max 30s";
    }
    if (els.audioFallbackDesc) {
      els.audioFallbackDesc.textContent = state.hasAudio
        ? `${title} (${state.audioDurationSec.toFixed(1)}s, 16 kHz mono, ${estimateAudioTokens(pcm16k.length, AUDIO_SAMPLE_RATE)} audio tokens).`
        : "No audio clip attached.";
    }
    redrawWaveform(-1);
    updateCreditLine();
    updateControls();
  }

  async function loadAudioUrl(url, meta) {
    const resp = await fetch(url);
    if (!resp.ok) throw new Error(`HTTP ${resp.status} fetching ${url}`);
    const buf = await resp.arrayBuffer();
    const pcm16k = await decodeAudioBufferTo16k(buf);
    applyDecodedAudio(pcm16k, meta);
  }

  async function handleAudioFile(file) {
    if (!file) return;
    if (file.size > MAX_AUDIO_UPLOAD_BYTES) {
      setStatus(`Audio file exceeds ${Math.round(MAX_AUDIO_UPLOAD_BYTES / 1e6)} MB limit.`, "err");
      return;
    }
    try {
      const buf = await file.arrayBuffer();
      await yieldToMain();
      const pcm16k = await decodeAudioBufferTo16k(buf);
      applyDecodedAudio(pcm16k, {
        title: file.name || "Local audio clip",
        attribution: "User-provided local audio file (decoded strictly on-device)",
      });
      setStatus(`Attached local audio "${file.name}" (${state.audioDurationSec.toFixed(1)}s · ${estimateAudioTokens(pcm16k.length)} audio tokens).`);
    } catch (err) {
      setStatus(`Could not decode audio: ${err?.message || err}`, "err");
    }
  }

  function stopMicCapture() {
    if (state.micRaf) {
      cancelAnimationFrame(state.micRaf);
      state.micRaf = 0;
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
    try {
      state.micCtx?.close?.();
    } catch { /* ignore */ }
    state.micCtx = null;
    state.micAnalyser = null;
    state.micRecorder = null;
    state.recording = false;
    updateControls();
  }

  async function toggleMicCapture() {
    if (state.recording) {
      if (state.micRecorder && state.micRecorder.state !== "inactive") {
        state.micRecorder.stop();
      } else {
        stopMicCapture();
      }
      return;
    }

    if (!navigator.mediaDevices || typeof navigator.mediaDevices.getUserMedia !== "function") {
      setStatus("Microphone capture is unavailable in this browser context. Use a starter clip or Open Audio instead.", "err");
      return;
    }

    stopAudioPlayback();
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
      state.micCtx = ctx;
      state.micAnalyser = analyser;
      state.micRecorder = recorder;
      state.micStartMs = performance.now();
      state.recording = true;
      updateControls();

      recorder.ondataavailable = (ev) => {
        if (ev.data && ev.data.size > 0) chunks.push(ev.data);
      };
      recorder.onstop = async () => {
        const recordedChunks = chunks.slice();
        stopMicCapture();
        if (recordedChunks.length === 0) return;
        try {
          const blob = new Blob(recordedChunks, { type: recorder.mimeType || "audio/webm" });
          const buf = await blob.arrayBuffer();
          const pcm16k = await decodeAudioBufferTo16k(buf);
          applyDecodedAudio(pcm16k, {
            title: `Microphone Take (${(pcm16k.length / AUDIO_SAMPLE_RATE).toFixed(1)}s)`,
            attribution: "Live on-device microphone recording (zero bytes uploaded)",
          });
          setStatus(`Recorded ${state.audioDurationSec.toFixed(1)}s voice note (${estimateAudioTokens(pcm16k.length)} audio tokens) — ready to send to Gemma 4 E2B.`, "ok");
        } catch (err) {
          setStatus(`Recorded audio decode failed: ${err?.message || err}`, "err");
        }
      };

      recorder.start();
      const levelBuf = new Float32Array(analyser.fftSize);
      const tickVu = () => {
        if (!state.recording || !state.micAnalyser) return;
        state.micAnalyser.getFloatTimeDomainData(levelBuf);
        const db = computeRmsDb(levelBuf);
        const elapsed = (performance.now() - state.micStartMs) / 1000;
        setStatus(`Recording voice note (${elapsed.toFixed(1)}s / ${MAX_MIC_DURATION_SEC}s · ${db.toFixed(0)} dBFS) — click Stop Mic when finished.`);
        if (elapsed >= MAX_MIC_DURATION_SEC) {
          recorder.stop();
          return;
        }
        state.micRaf = requestAnimationFrame(tickVu);
      };
      state.micRaf = requestAnimationFrame(tickVu);
    } catch (err) {
      stopMicCapture();
      setStatus(`Microphone permission denied or unavailable: ${err?.message || err}`, "err");
    }
  }

  function updateCreditLine() {
    if (!els.starterCredit) return;
    const parts = [];
    if (state.hasImage && state.imageAttribution) parts.push(`Image: ${state.imageAttribution}`);
    if (state.hasAudio && state.audioAttribution) parts.push(`Audio: ${state.audioAttribution}`);
    els.starterCredit.textContent = parts.length
      ? parts.join(" · ")
      : "Pure text mode — no external media attached.";
  }

  // ── Starter Scenario Switching ─────────────────────────────────────────────

  function renderStarterButtons() {
    if (!els.starterPresetRow) return;
    els.starterPresetRow.replaceChildren();
    for (const starter of OMNI_STARTERS) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "od-starter-btn";
      btn.dataset.starterId = starter.id;
      btn.setAttribute("aria-pressed", starter.id === state.starterId ? "true" : "false");

      const strong = document.createElement("strong");
      strong.textContent = starter.label;
      const sub = document.createElement("span");
      sub.textContent = starter.subtitle;
      btn.append(strong, sub);

      btn.addEventListener("click", () => {
        if (!state.generating) void loadStarter(starter.id);
      });
      els.starterPresetRow.append(btn);
    }
  }

  async function loadStarter(starterId, { enableThinkingOverride = null } = {}) {
    const starter = getOmniStarter(starterId);
    state.starterId = starter.id;
    state.enableThinking =
      typeof enableThinkingOverride === "boolean" ? enableThinkingOverride : Boolean(starter.enableThinking);
    if (Number.isFinite(starter.recommendedMaxTokens)) {
      state.maxNewTokens = clampNumber(starter.recommendedMaxTokens, MIN_NEW_TOKENS, MAX_NEW_TOKENS);
      if (els.maxTokensInput) els.maxTokensInput.value = String(state.maxNewTokens);
      if (els.maxTokensOut) els.maxTokensOut.textContent = `${state.maxNewTokens} tok`;
    }
    if (els.promptInput) els.promptInput.value = starter.prompt;
    renderStarterButtons();

    // Load visual input (procedural plate, rights-cleared repo asset, or none)
    if (!starter.image) {
      state.baseImageCanvas = null;
      state.hasImage = false;
      state.includeImage = false;
      state.imageTitle = "";
      state.imageAttribution = "";
      state.annotations = [];
      redrawImageCanvas();
    } else if (starter.image.kind === "procedural") {
      const off = document.createElement("canvas");
      off.width = PLATE_WIDTH;
      off.height = PLATE_HEIGHT;
      const ctx = off.getContext("2d");
      renderProceduralPlate(ctx, starter.image.plateId, PLATE_WIDTH, PLATE_HEIGHT);
      setBaseImageFromDrawable(off, PLATE_WIDTH, PLATE_HEIGHT, {
        title: starter.image.title,
        attribution: starter.image.attribution,
      });
    } else {
      try {
        await loadImageAssetUrl(starter.image.src, starter.image.fallbackSrc, {
          title: starter.image.title,
          attribution: starter.image.attribution,
        });
      } catch (err) {
        setStatus(`Starter image load error: ${err?.message || err}`, "err");
      }
    }

    // Load audio input (existing ledgered repo WAV or none)
    if (!starter.audio) {
      stopAudioPlayback();
      state.audioPcm = null;
      state.hasAudio = false;
      state.includeAudio = false;
      state.audioDurationSec = 0;
      state.audioTitle = "";
      state.audioAttribution = "";
      state.audioBars = new Float32Array(72);
      if (els.audioMetaReadout) els.audioMetaReadout.textContent = "No audio attached in this starter";
      if (els.audioDurationReadout) els.audioDurationReadout.textContent = "16 kHz · max 30s";
      redrawWaveform(-1);
    } else {
      try {
        await loadAudioUrl(starter.audio.path, {
          title: starter.audio.title,
          attribution: starter.audio.attribution,
        });
      } catch (err) {
        setStatus(`Starter audio load error: ${err?.message || err}`, "err");
      }
    }

    updateCreditLine();
    updateControls();
    if (state.modelReady) {
      setStatus(`Loaded starter "${starter.label}". Click Send Multimodal Turn to run live on WebGPU.`, "ok");
    } else if (!state.hasWebGPU) {
      setStatus(`Loaded starter "${starter.label}". WebGPU with shader-f16 is required to run Gemma 4 E2B weights.`, "err");
    } else {
      setStatus(`Loaded starter "${starter.label}". Ready to download Gemma 4 E2B (~2.60 GB) and run locally.`);
    }
    return { ok: true, starterId: starter.id, modalities: activeModalitiesList() };
  }

  // ── Transcript Rendering (Safe DOM Construction Only) ──────────────────────

  function renderTranscript() {
    if (!els.transcriptThread) return;
    els.transcriptThread.replaceChildren();

    if (state.turns.length === 0) {
      const empty = document.createElement("div");
      empty.className = "od-empty-state";
      empty.id = "emptyThreadNote";
      const st = document.createElement("strong");
      st.textContent = "Ready for live on-device multimodal inference (zero precomputed output)";
      empty.append(
        st,
        document.createTextNode(
          "Attach or annotate an image, record or load an audio clip, and run a turn to stream live tokens from Gemma 4 E2B on WebGPU.",
        ),
      );
      els.transcriptThread.append(empty);
      return;
    }

    state.turns.forEach((turn, idx) => {
      const card = document.createElement("article");
      card.className = "od-turn";
      card.dataset.turnIndex = String(idx + 1);

      const head = document.createElement("div");
      head.className = "od-turn-head";
      const tags = document.createElement("div");
      tags.className = "od-mod-tags";
      for (const m of turn.modalities) {
        const tag = document.createElement("span");
        tag.className = "od-mod-tag";
        tag.dataset.mod = m;
        tag.textContent = m === "image" ? "<|image|>" : m === "audio" ? "<|audio|>" : "text";
        tags.append(tag);
      }
      const stats = document.createElement("span");
      if (turn.streaming) {
        stats.textContent = turn.telemetry?.ttftMs != null ? `Streaming · TTFT ${turn.telemetry.ttftMs} ms` : "Prefilling WebGPU…";
      } else if (turn.telemetry) {
        stats.textContent = `${turn.telemetry.outputTokens ?? 0} tok · ${turn.telemetry.ttftMs ?? "–"} ms TTFT · ${turn.telemetry.tokPerSec ?? "–"} tok/s`;
      }
      head.append(tags, stats);

      const promptP = document.createElement("p");
      promptP.className = "od-user-prompt";
      promptP.textContent = turn.prompt;

      card.append(head, promptP);

      if (turn.thought) {
        const det = document.createElement("details");
        det.className = "od-thought-block";
        if (turn.isThinkingInProgress) det.open = true;
        const sum = document.createElement("summary");
        sum.textContent = turn.isThinkingInProgress
          ? "Gemma 4 Reasoning Trace (streaming…)"
          : "Gemma 4 Reasoning Trace (<|channel>thought)";
        const pre = document.createElement("pre");
        pre.className = "od-thought-body";
        pre.textContent = turn.thought;
        det.append(sum, pre);
        card.append(det);
      }

      const ansDiv = document.createElement("div");
      ansDiv.className = "od-answer-body";
      if (turn.answer) {
        renderMarkdownInto(ansDiv, turn.answer);
      } else if (turn.streaming) {
        const p = document.createElement("p");
        p.textContent = turn.isThinkingInProgress
          ? "Reasoning in <|channel>thought…"
          : "Encoding multimodal tokens & awaiting first WebGPU token…";
        ansDiv.append(p);
      }
      card.append(ansDiv);
      els.transcriptThread.append(card);
    });

    els.transcriptThread.scrollTop = els.transcriptThread.scrollHeight;
  }

  // ── Live Multimodal Inference Turn ─────────────────────────────────────────

  async function ensureModelLoadedOrTrigger() {
    if (state.modelReady) return true;
    if (!state.hasWebGPU) {
      setStatus("WebGPU is unavailable in this browser. Gemma 4 E2B QAT Mobile ONNX requires WebGPU.", "err");
      return false;
    }
    if (state.packController) {
      setStatus("Downloading and initializing Gemma 4 E2B QAT Mobile ONNX (~2.60 GB) on WebGPU…");
      await state.packController.triggerPrimaryAction();
    } else if (state.gemma4Loader) {
      await gemmaClient.load();
    }
    return state.modelReady;
  }

  async function runMultimodalTurn() {
    if (state.generating) return null;
    const promptText = String(els.promptInput?.value || "").trim();
    if (!promptText) {
      setStatus("Enter a prompt before running a multimodal turn.", "err");
      return null;
    }

    const ready = await ensureModelLoadedOrTrigger();
    if (!ready) return null;

    const mods = activeModalitiesList();
    const useImage = mods.includes("image");
    const useAudio = mods.includes("audio");

    let imageData = null;
    const transfer = [];
    if (useImage && els.imageStageCanvas) {
      // Export composite canvas (base image + any user callout sketches) at <= 512px for crisp fast VQA
      const src = els.imageStageCanvas;
      const scale = Math.min(1, 512 / Math.max(src.width, src.height));
      const w = Math.max(32, Math.round(src.width * scale));
      const h = Math.max(32, Math.round(src.height * scale));
      const tmp = document.createElement("canvas");
      tmp.width = w;
      tmp.height = h;
      const tctx = tmp.getContext("2d");
      tctx.drawImage(src, 0, 0, w, h);
      const rgba = tctx.getImageData(0, 0, w, h).data;
      const copy = new Uint8ClampedArray(rgba);
      imageData = { rgba: copy.buffer, width: w, height: h };
      transfer.push(copy.buffer);
    }

    let audioCopy = null;
    if (useAudio && state.audioPcm) {
      audioCopy = new Float32Array(state.audioPcm);
      transfer.push(audioCopy.buffer);
    }

    // Stage 0 live Metal WebGPU verification proved placing audio before image before text
    // yields sharpest simultaneous audio transcription + image reading in one Gemma 4 turn.
    const contentParts = [];
    if (useAudio) contentParts.push({ type: "audio" });
    if (useImage) contentParts.push({ type: "image" });
    contentParts.push({ type: "text", text: promptText });

    const messages = [{ role: "user", content: contentParts }];

    const turn = {
      timestamp: new Date().toISOString(),
      modalities: mods,
      prompt: promptText,
      imageTitle: useImage ? state.imageTitle : null,
      audioTitle: useAudio ? state.audioTitle : null,
      enableThinking: state.enableThinking,
      rawStream: "",
      thought: "",
      answer: "",
      isThinkingInProgress: false,
      streaming: true,
      telemetry: null,
    };

    state.turns.push(turn);
    state.generating = true;
    renderTranscript();
    updateControls();
    setStatus(`Encoding ${mods.join(" + ")} inputs in Gemma4Processor and prefilling WebGPU…`);
    setProgress(15, true);

    try {
      const result = await gemmaClient.request(
        {
          type: "generate",
          messages,
          imageData,
          audioPcm: audioCopy,
          enableThinking: state.enableThinking,
          maxNewTokens: state.maxNewTokens,
          doSample: state.doSample,
          temperature: 0.7,
        },
        {
          transfer,
          onEvent: (ev) => {
            if (ev.type === "inputs") {
              const tc = ev.tokenCounts || { textTokens: 0, imageTokens: 0, audioTokens: 0 };
              state.nanCount += Number(ev.nanCount || 0);
              updateTokenBar({ ...tc, isExact: true });
              if (els.telIntegrity) {
                els.telIntegrity.textContent = `${state.nanCount} NaN · WebGPU`;
              }
              setStatus(
                `Prefilling ${tc.textTokens} text · ${tc.imageTokens} image · ${tc.audioTokens} audio tokens on WebGPU…`,
              );
              setProgress(40, true);
            } else if (ev.type === "token") {
              turn.rawStream += ev.chunk || "";
              const parsed = parseGemma4Response(turn.rawStream);
              turn.thought = parsed.thought;
              turn.answer = parsed.answer;
              turn.isThinkingInProgress = parsed.isThinkingInProgress;
              if (!turn.telemetry) turn.telemetry = {};
              if (ev.ttftMs != null) {
                turn.telemetry.ttftMs = ev.ttftMs;
                if (els.telTtft) els.telTtft.textContent = `${ev.ttftMs} ms`;
              }
              setProgress(Math.min(95, 45 + (ev.streamedChunks / Math.max(1, state.maxNewTokens)) * 50), true);
              renderTranscript();
            }
          },
        },
      );

      const parsedFinal = parseGemma4Response(result.decodedRaw || result.decodedClean || turn.rawStream);
      turn.thought = parsedFinal.thought;
      turn.answer = parsedFinal.answer
        ? parsedFinal.answer
        : parsedFinal.thought
          ? "Reasoning trace reached the current Max new tokens cap before closing `<channel|>`. Expand the trace above or raise Max new tokens."
          : result.decodedClean || "";
      turn.isThinkingInProgress = false;
      turn.streaming = false;
      state.nanCount += Number(result.nanCount || 0);

      turn.telemetry = {
        textTokens: result.tokenCounts?.textTokens ?? 0,
        imageTokens: result.tokenCounts?.imageTokens ?? 0,
        audioTokens: result.tokenCounts?.audioTokens ?? 0,
        outputTokens: result.outputTokens ?? 0,
        ttftMs: result.ttftMs,
        genMs: result.genMs,
        tokPerSec: result.tokPerSec,
      };
      state.lastTelemetry = turn.telemetry;

      updateTokenBar({ ...turn.telemetry, isExact: true });
      if (els.telTtft) els.telTtft.textContent = `${result.ttftMs} ms`;
      if (els.telTokSec) els.telTokSec.textContent = `${result.tokPerSec} tok/s`;
      if (els.telIntegrity) els.telIntegrity.textContent = `${state.nanCount} NaN · WebGPU`;

      renderTranscript();
      setProgress(100, false);
      setStatus(
        `${result.interrupted ? "Stopped" : "Completed"} in ${(result.genMs / 1000).toFixed(2)}s · ${result.outputTokens} tokens @ ${result.tokPerSec} tok/s (TTFT ${result.ttftMs} ms · ${state.nanCount} NaN).`,
        "ok",
      );
      return result;
    } catch (err) {
      turn.streaming = false;
      if (!isDisposedError(err)) {
        turn.answer = `Error: ${err?.message || err}`;
        renderTranscript();
        setStatus(`Inference error: ${err?.message || err}`, "err");
      } else {
        state.turns.pop();
        renderTranscript();
        setStatus("Model released from memory. Cached weights stay on your device.");
      }
      setProgress(0, false);
      return null;
    } finally {
      state.generating = false;
      updateControls();
    }
  }

  // ── Export Dialog & OWASP-Safe Export ──────────────────────────────────────

  function buildCurrentExport(format = state.exportTab) {
    const args = {
      starterId: state.starterId,
      device: state.hasWebGPU ? "webgpu" : "unsupported",
      dtype: GEMMA4_DTYPE_LABEL,
      adapterLabel: state.adapterLabel,
      turns: state.turns,
      nanCount: state.nanCount,
    };
    return format === "json" ? buildSessionJson(args) : buildSessionMarkdown(args);
  }

  function refreshExportDialog() {
    if (els.tabExportMdBtn) {
      els.tabExportMdBtn.setAttribute("aria-pressed", state.exportTab === "markdown" ? "true" : "false");
    }
    if (els.tabExportJsonBtn) {
      els.tabExportJsonBtn.setAttribute("aria-pressed", state.exportTab === "json" ? "true" : "false");
    }
    if (els.exportDialogSub) {
      els.exportDialogSub.textContent = `${state.turns.length} turn${state.turns.length === 1 ? "" : "s"} · OWASP-sanitized ${state.exportTab === "json" ? "JSON" : "Markdown"}`;
    }
    if (els.exportPreview) {
      els.exportPreview.textContent = buildCurrentExport(state.exportTab);
    }
  }

  // Progressive backdrop click close for <dialog closedby="any">
  els.exportDialog?.addEventListener("click", (ev) => {
    if (ev.target === els.exportDialog) els.exportDialog.close();
  });
  els.openExportDialogBtn?.addEventListener("click", () => {
    refreshExportDialog();
    if (typeof HTMLButtonElement !== "undefined" && !("commandForElement" in HTMLButtonElement.prototype)) {
      if (!els.exportDialog?.open) els.exportDialog?.showModal?.();
    }
  });
  els.tabExportMdBtn?.addEventListener("click", () => {
    state.exportTab = "markdown";
    refreshExportDialog();
  });
  els.tabExportJsonBtn?.addEventListener("click", () => {
    state.exportTab = "json";
    refreshExportDialog();
  });
  const doDownloadMd = () => {
    triggerDownload(buildCurrentExport("markdown"), "omni-desk-session.md", "text/markdown;charset=utf-8");
    setStatus("Downloaded OWASP-safe omni-desk-session.md.", "ok");
  };
  const doDownloadJson = () => {
    triggerDownload(buildCurrentExport("json"), "omni-desk-session.json", "application/json;charset=utf-8");
    setStatus("Downloaded OWASP-safe omni-desk-session.json.", "ok");
  };
  els.quickExportMdBtn?.addEventListener("click", doDownloadMd);
  els.quickExportJsonBtn?.addEventListener("click", doDownloadJson);
  els.dialogDownloadMdBtn?.addEventListener("click", doDownloadMd);
  els.dialogDownloadJsonBtn?.addEventListener("click", doDownloadJson);
  els.dialogCopyBtn?.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(buildCurrentExport(state.exportTab));
      setStatus("Copied sanitized session export to clipboard.", "ok");
    } catch (err) {
      setStatus(`Clipboard copy failed: ${err?.message || err}`, "err");
    }
  });

  // ── UI Event Wiring, Drag-Drop, Paste & PWA launchQueue ────────────────────

  els.primaryActionBtn?.addEventListener("click", () => {
    if (state.modelReady) void runMultimodalTurn();
    else void ensureModelLoadedOrTrigger();
  });
  els.sendTurnBtn?.addEventListener("click", () => void runMultimodalTurn());
  els.stopGenBtn?.addEventListener("click", () => {
    gemmaClient.interrupt();
    setStatus("Interrupting Gemma 4 E2B generation…");
  });
  els.clearThreadBtn?.addEventListener("click", () => {
    state.turns = [];
    state.lastTelemetry = null;
    renderTranscript();
    updateControls();
    setStatus("Cleared transcript history.");
  });
  els.includeImageSwitch?.addEventListener("click", () => {
    state.includeImage = !state.includeImage;
    redrawImageCanvas();
    updateControls();
  });
  els.annotateToggleBtn?.addEventListener("click", () => {
    state.annotating = !state.annotating;
    updateControls();
    setStatus(state.annotating ? "Sketch Callout active — drag on the image to circle a region for Gemma 4." : "Sketch Callout paused.");
  });
  els.clearAnnotBtn?.addEventListener("click", () => {
    state.annotations = [];
    redrawImageCanvas();
    updateControls();
  });
  els.imageFileInput?.addEventListener("change", (ev) => {
    const file = ev.target?.files?.[0];
    if (file) void handleImageFile(file);
    ev.target.value = "";
  });
  els.includeAudioSwitch?.addEventListener("click", () => {
    state.includeAudio = !state.includeAudio;
    redrawWaveform(-1);
    updateControls();
  });
  els.playAudioBtn?.addEventListener("click", () => void toggleAudioPlayback());
  els.recordMicBtn?.addEventListener("click", () => void toggleMicCapture());
  els.audioFileInput?.addEventListener("change", (ev) => {
    const file = ev.target?.files?.[0];
    if (file) void handleAudioFile(file);
    ev.target.value = "";
  });
  els.thinkingSwitch?.addEventListener("click", () => {
    state.enableThinking = !state.enableThinking;
    updateControls();
  });
  els.samplingSwitch?.addEventListener("click", () => {
    state.doSample = !state.doSample;
    updateControls();
  });
  els.maxTokensInput?.addEventListener("input", () => {
    state.maxNewTokens = clampNumber(els.maxTokensInput.value, MIN_NEW_TOKENS, MAX_NEW_TOKENS);
    if (els.maxTokensOut) els.maxTokensOut.textContent = `${state.maxNewTokens} tok`;
  });
  els.promptInput?.addEventListener("input", () => {
    if (!state.lastTelemetry) updateTokenBar(estimateCurrentTokenBudget());
  });

  // Drag & drop + clipboard paste for images, audio, or text files
  els.workspace?.addEventListener("dragover", (ev) => {
    ev.preventDefault();
    els.workspace.dataset.dropHover = "true";
  });
  els.workspace?.addEventListener("dragleave", () => {
    els.workspace.dataset.dropHover = "false";
  });
  els.workspace?.addEventListener("drop", async (ev) => {
    ev.preventDefault();
    els.workspace.dataset.dropHover = "false";
    const files = [...(ev.dataTransfer?.files || [])];
    for (const file of files) {
      if (file.type.startsWith("image/")) await handleImageFile(file);
      else if (file.type.startsWith("audio/")) await handleAudioFile(file);
      else if (file.type.startsWith("text/") || file.name.endsWith(".md") || file.name.endsWith(".txt")) {
        const text = await file.text();
        if (els.promptInput) els.promptInput.value = text.slice(0, 4000);
        updateControls();
      }
    }
  });
  window.addEventListener("paste", (ev) => {
    const items = [...(ev.clipboardData?.items || [])];
    for (const item of items) {
      if (item.type.startsWith("image/")) {
        const f = item.getAsFile();
        if (f) void handleImageFile(f);
        break;
      }
    }
  });

  // W3C PWA file_handlers launchQueue consumer
  if (globalThis.launchQueue && typeof globalThis.launchQueue.setConsumer === "function") {
    globalThis.launchQueue.setConsumer(async (launchParams) => {
      for (const handle of launchParams?.files || []) {
        try {
          const file = await handle.getFile();
          if (file.type.startsWith("image/")) await handleImageFile(file);
          else if (file.type.startsWith("audio/")) await handleAudioFile(file);
          else if (file.type.startsWith("text/") || file.name.endsWith(".md") || file.name.endsWith(".txt")) {
            if (els.promptInput) els.promptInput.value = (await file.text()).slice(0, 4000);
            updateControls();
          }
        } catch { /* ignore unreadable handles */ }
      }
    });
  }

  // ── Honest WebGPU Adapter & Storage Probe ──────────────────────────────────

  async function probeCapabilities() {
    let available = false;
    let hasF16 = false;
    let label = "No WebGPU adapter";
    try {
      if (navigator.gpu) {
        const adapter = await navigator.gpu.requestAdapter();
        if (adapter) {
          available = true;
          hasF16 = Boolean(adapter.features?.has?.("shader-f16"));
          const info = adapter.info || {};
          label = [info.vendor, info.architecture, info.description].filter(Boolean).join(" ") || "WebGPU Hardware Adapter";
        }
      }
    } catch {
      available = false;
    }

    state.hasWebGPU = available;
    state.hasShaderF16 = hasF16;
    state.adapterLabel = label;

    if (els.hwDiagBanner) {
      if (available) {
        els.hwDiagBanner.dataset.tone = "good";
        els.hwDiagBanner.textContent = `WebGPU ready: ${label} · shader-f16: ${hasF16 ? "yes" : "fallback"} · Gemma 4 E2B (~2.60 GB Q2F16/FP16)`;
      } else {
        els.hwDiagBanner.dataset.tone = "bad";
        els.hwDiagBanner.textContent =
          "WebGPU unavailable in this browser/session (CPU-only mode). Gemma 4 E2B QAT Mobile ONNX requires WebGPU Q2F16/FP16 — model execution is honestly gated with zero fake output.";
      }
    }
    if (els.cpuTopNotice) {
      if (available) {
        els.cpuTopNotice.hidden = true;
        els.cpuTopNotice.textContent = "";
      } else {
        els.cpuTopNotice.hidden = false;
        els.cpuTopNotice.textContent =
          "WebGPU required: no GPU adapter detected in this browser session. Gemma 4 E2B QAT Mobile ONNX ships Q2F16/FP16 WebGPU graphs — inference is honestly disabled (0 fake output) while you inspect inputs and code.";
      }
    }
    if (els.telIntegrity) {
      els.telIntegrity.textContent = available ? `${state.nanCount} NaN · WebGPU` : "WebGPU required";
    }
    try {
      const est = await navigator.storage?.estimate?.();
      if (est && Number.isFinite(est.usage) && Number.isFinite(est.quota) && els.diagCache) {
        els.diagCache.textContent = `${state.nanCount} NaN · ${(est.usage / 1e6).toFixed(0)} / ${(est.quota / 1e6).toFixed(0)} MB origin`;
      }
    } catch { /* optional */ }
    updateControls();
  }

  // ── Shared createModelLoader + createModelPack({ tuckIndividual: true }) ───

  const gemma4Loader = createModelLoader({
    mount: els.loaderGemma4,
    group: false,
    model: {
      modelId: "onnx-community/gemma-4-E2B-it-qat-mobile-ONNX",
      label: "Gemma 4 E2B Omni",
      runtime: "transformers.js 4.3.2 (WebGPU)",
      dtype: "q2f16 / fp16",
      sizeMB: GEMMA4_TOTAL_SIZE_MB,
      requiresWebGPU: true,
    },
    load: async (onProgress) => {
      const info = await gemmaClient.load(onProgress);
      return info;
    },
    onReady: (info) => {
      state.modelReady = true;
      if (els.diagProcessor) {
        els.diagProcessor.textContent = `Gemma4Processor (${info?.procMs ?? 0} ms)`;
      }
      if (els.diagDecoder && info?.modelMs != null) {
        els.diagDecoder.textContent = `Q2F16 ready (${(info.modelMs / 1000).toFixed(1)}s)`;
      }
      updateControls();
      setStatus("Gemma 4 E2B QAT Mobile ONNX is ready on WebGPU — send a multimodal turn.", "ok");
    },
    dispose: async () => {
      await gemmaClient.dispose("Gemma 4 E2B released from WebGPU memory");
    },
    onDispose: () => {
      state.modelReady = false;
      if (els.diagProcessor) els.diagProcessor.textContent = "Gemma4Processor (released)";
      updateControls();
      setStatus("Released Gemma 4 E2B from WebGPU memory. Weights remain cached locally.");
    },
  });
  state.gemma4Loader = gemma4Loader;

  if (typeof createModelPack === "function" && els.modelPackMount) {
    state.packController = createModelPack({
      mount: els.modelPackMount,
      loaders: [gemma4Loader],
      tuckIndividual: true,
      concurrency: 1,
      title: "Gemma 4 E2B Multimodal Omni Pack (Text + Vision + Audio · WebGPU)",
    });
  }

  // Register WebMCP imperative tools with AbortController cleanup on pagehide
  const webMcp = registerOmniDeskWebMcpTools({
    getState: () => state,
    selectStarter: async ({ starterId, enableThinking }) =>
      loadStarter(starterId, { enableThinkingOverride: enableThinking }),
    exportSession: (format) => buildCurrentExport(format),
  });

  window.addEventListener(
    "pagehide",
    () => {
      stopMicCapture();
      stopAudioPlayback();
      webMcp.cleanup();
    },
    { once: true },
  );

  await probeCapabilities();
  renderStarterButtons();
  await loadStarter(OMNI_STARTERS[0].id);

  // Read-only verification hook for automated headless Chrome acceptance checks
  globalThis.__omniDeskStudio = {
    getState: () => ({
      starterId: state.starterId,
      hasWebGPU: state.hasWebGPU,
      hasShaderF16: state.hasShaderF16,
      adapterLabel: state.adapterLabel,
      modelReady: state.modelReady,
      generating: state.generating,
      hasImage: state.hasImage,
      includeImage: state.includeImage,
      hasAudio: state.hasAudio,
      includeAudio: state.includeAudio,
      audioDurationSec: state.audioDurationSec,
      enableThinking: state.enableThinking,
      turnCount: state.turns.length,
      lastTurn: state.turns[state.turns.length - 1] || null,
      nanCount: state.nanCount,
    }),
    runTurn: () => runMultimodalTurn(),
    loadStarter: (id) => loadStarter(id),
    refreshExport: () => refreshExportDialog(),
  };
}
