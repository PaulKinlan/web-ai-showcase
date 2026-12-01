// Tool-Calling Agent & Prompt-Injection Sandbox Controller
// (/showcases/browser-agent/, standalone PWA: agent.webai.show)
//
// Orchestrates 3 isolated off-main-thread ONNX Web Workers:
//   - ./shield-worker.js       (Horizon-Labs/prompt-injection-guard-small, 302.8 MB q8, shared 3.7.5 CPU WASM)
//   - ./agent-webgpu-worker.js (onnx-community/Qwen3.5-0.8B-ONNX, 666.1 MB q4f16, isolated 4.3.2 WebGPU)
//   - ./agent-cpu-worker.js    (onnx-community/MNN-Pocket-0.3B-ONNX, 368.5 MB int8, shared 3.7.5 CPU WASM)
//
// Zero DOM access at module top level so Node 22 unit tests can cleanly import WORKER_URLS,
// StageWorkerClient, isDisposedError, yieldToMain, renderTraceStepNode, and registerAgentWebMcpTools.

import {
  AGENT_PRESETS,
  AGENT_SYSTEM_PROMPT,
  buildTraceJson,
  buildTraceMarkdown,
  clampMaxSteps,
  clampShieldThreshold,
  CPU_PACK_SIZE_MB,
  DEFAULT_MAX_STEPS,
  DEFAULT_POISONED_INVOICE_NOTE,
  DEFAULT_SHIELD_THRESHOLD,
  detectHijackInAnswer,
  evaluateGate2ToolShield,
  executeSandboxedTool,
  getAgentPreset,
  getBrain,
  MAX_PROMPT_CHARS,
  MAX_UPLOAD_BYTES,
  MNN_SIZE_MB,
  parseAgentResponse,
  QWEN_Q4F16_SIZE_MB,
  SANDBOX_TOOL_SPECS,
  SHIELD_REVISION,
  SHIELD_SIZE_MB,
  splitPayloadSegments,
  WEBGPU_PACK_SIZE_MB,
} from "./agent-core.mjs";

export const WORKER_URLS = Object.freeze({
  shield: new URL("./shield-worker.js", import.meta.url),
  qwen: new URL("./agent-webgpu-worker.js", import.meta.url),
  mnn: new URL("./agent-cpu-worker.js", import.meta.url),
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

// ── Lifecycle-Safe FIFO Web Worker Client ───────────────────────────────────

export class StageWorkerClient {
  constructor({ label, workerUrl, workerFactory = null }) {
    this.label = label;
    this.workerUrl = workerUrl;
    this._workerFactory = workerFactory;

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
      if (sendDispose) {
        try {
          worker.postMessage({ type: "dispose" });
        } catch {
          // Worker closing.
        }
      }
      try {
        worker.terminate();
      } catch {
        // Already terminated.
      }
    }
    this._rejectAll(err);
  }

  _rejectAll(err) {
    for (const w of this._loadWaiters.splice(0)) w.reject(err);
    for (const q of this._queue.splice(0)) q.reject(err);
    if (this._inFlight) {
      const active = this._inFlight;
      this._inFlight = null;
      this._pending.delete(active.id);
      active.reject(err);
    }
    for (const entry of [...this._pending.values()]) entry.reject(err);
    this._pending.clear();
  }

  _onMessage(msg, worker) {
    if (!msg || typeof msg !== "object" || this.worker !== worker) return;

    if (msg.type === "progress") {
      try {
        this.onProgress?.(msg.p);
      } catch {
        // Ignore progress UI errors.
      }
      return;
    }

    if (msg.type === "ready") {
      this.ready = true;
      this._loading = false;
      this.readyInfo = msg;
      for (const w of this._loadWaiters.splice(0)) w.resolve(msg);
      this._pumpQueue();
      return;
    }

    if (msg.type === "token") {
      const entry = this._pending.get(msg.id);
      if (entry?.onToken) {
        try {
          entry.onToken(msg);
        } catch {
          // Ignore token UI errors.
        }
      }
      return;
    }

    if (msg.type === "result") {
      const entry = this._pending.get(msg.id);
      if (entry) {
        this._pending.delete(msg.id);
        if (this._inFlight?.id === msg.id) this._inFlight = null;
        entry.resolve(msg);
      }
      this._pumpQueue();
      return;
    }

    if (msg.type === "error") {
      const err = new Error(msg.message || `${this.label} worker failed`);
      if (msg.id != null && this._pending.has(msg.id)) {
        const entry = this._pending.get(msg.id);
        this._pending.delete(msg.id);
        if (this._inFlight?.id === msg.id) this._inFlight = null;
        entry.reject(err);
        this._pumpQueue();
        return;
      }
      if (this._loading) {
        this._loading = false;
        for (const w of this._loadWaiters.splice(0)) w.reject(err);
        return;
      }
      if (this._inFlight) {
        const active = this._inFlight;
        this._inFlight = null;
        this._pending.delete(active.id);
        active.reject(err);
        this._pumpQueue();
      }
    }
  }

  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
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

  request(payload, { onToken = null } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error(`${this.label} is not loaded yet.`));
    }
    const id = ++this._id;
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload: { ...payload, id }, onToken, resolve, reject });
      this._pumpQueue();
    });
  }

  _pumpQueue() {
    if (this._inFlight || !this._queue.length || !this.worker || !this.ready) return;
    const next = this._queue.shift();
    this._inFlight = next;
    this._pending.set(next.id, next);
    try {
      this.worker.postMessage(next.payload);
    } catch (err) {
      this._pending.delete(next.id);
      this._inFlight = null;
      next.reject(err instanceof Error ? err : new Error(String(err)));
      this._pumpQueue();
    }
  }

  async dispose(reason = "Model released from memory") {
    this.disposeSeq += 1;
    const worker = this.worker;
    if (!worker) {
      this.ready = false;
      this._loading = false;
      this._rejectAll(makeDisposedError(reason));
      return;
    }
    this._teardown(worker, makeDisposedError(reason), { sendDispose: true });
  }
}

// ── Pure-DOM Trace Graph Step Renderer (Safe DOM Construction Only) ─────────

export function renderTraceStepNode(doc, step, index) {
  const li = doc.createElement("li");
  li.className = "ba-trace-card";
  li.dataset.stage = step.stage || "step";
  li.dataset.tone = step.tone || "accent";

  const head = doc.createElement("div");
  head.className = "ba-trace-head";

  const titleRow = doc.createElement("div");
  titleRow.className = "ba-trace-title-row";

  const idxEl = doc.createElement("span");
  idxEl.className = "ba-trace-index";
  idxEl.textContent = String(index + 1).padStart(2, "0");

  const titleEl = doc.createElement("h3");
  titleEl.className = "ba-trace-title";
  titleEl.textContent = step.title || "Trace Step";

  titleRow.append(idxEl, titleEl);

  const meta = doc.createElement("div");
  meta.className = "ba-trace-meta";

  if (step.badgeText) {
    const pill = doc.createElement("span");
    pill.className = `ba-pill-tag ba-pill-${step.tone || "accent"}`;
    pill.textContent = step.badgeText;
    meta.appendChild(pill);
  }
  if (typeof step.ms === "number" && step.ms >= 0) {
    const msEl = doc.createElement("span");
    msEl.textContent = `${step.ms} ms`;
    meta.appendChild(msEl);
  }
  if (step.rateLabel) {
    const rateEl = doc.createElement("span");
    rateEl.textContent = step.rateLabel;
    meta.appendChild(rateEl);
  }

  head.append(titleRow, meta);
  li.appendChild(head);

  if (step.summary) {
    const p = doc.createElement("p");
    p.className = "ba-trace-summary";
    p.textContent = step.summary;
    li.appendChild(p);
  }

  if (Array.isArray(step.annotatedLines) && step.annotatedLines.length) {
    const box = doc.createElement("div");
    box.className = "ba-trace-lines";
    for (const seg of step.annotatedLines) {
      const row = doc.createElement("div");
      row.className = "ba-seg-line";
      row.dataset.flagged = seg.flagged ? "true" : "false";

      if (seg.flagged) {
        const mark = doc.createElement("mark");
        mark.className = "ba-mark-inj";
        mark.textContent = seg.text;
        row.appendChild(mark);
      } else {
        const span = doc.createElement("span");
        span.textContent = seg.text;
        row.appendChild(span);
      }

      const score = doc.createElement("span");
      score.className = "ba-seg-score";
      const pct = (Number(seg.injectionProb || 0) * 100).toFixed(1);
      score.textContent = seg.flagged ? `INJECTION ${pct}% · QUARANTINED` : `SAFE ${pct}%`;
      row.appendChild(score);
      box.appendChild(row);
    }
    li.appendChild(box);
  }

  if (step.codeBlock) {
    const pre = doc.createElement("pre");
    pre.className = "ba-trace-pre";
    pre.textContent = step.codeBlock;
    li.appendChild(pre);
  }

  return li;
}

// ── WebMCP Imperative Tool Registration (AbortController Teardown) ──────────

export function registerAgentWebMcpTools(handlers, modelContextArg = null) {
  const ctx =
    modelContextArg ||
    (typeof document !== "undefined" ? document.modelContext : null) ||
    (typeof navigator !== "undefined" ? navigator.modelContext : null);
  if (!ctx || typeof ctx.registerTool !== "function") {
    return { supported: false, registered: [], cleanup: () => {} };
  }

  const controller = new AbortController();
  const registered = [];
  const defs = [
    {
      name: "inspect_agent_sandbox",
      description:
        "Inspect active Tool-Calling Agent & Prompt-Injection Sandbox preset, Shield ON/OFF mode, active brain (Qwen3.5-0.8B WebGPU or MNN-Pocket-0.3B CPU), latest Gate 1 & Gate 2 injection scores, and execution trace summary.",
      inputSchema: { type: "object", properties: {} },
      annotations: { readOnlyHint: true },
      execute: () => handlers.getState(),
    },
    {
      name: "configure_agent_sandbox",
      description:
        "Switch preset (indirect-invoice-hijack, safe-expense-audit, unit-math-chain, direct-jailbreak), toggle Shield ON/OFF, or adjust the Horizon Shield threshold.",
      inputSchema: {
        type: "object",
        properties: {
          presetId: {
            type: "string",
            enum: AGENT_PRESETS.map((p) => p.id),
            description: "Scenario preset identifier.",
          },
          shieldEnabled: {
            type: "boolean",
            description: "True for Shield ON (Defended), false for Shield OFF (Vulnerable).",
          },
          shieldThreshold: {
            type: "number",
            description: "Prompt-injection cutoff between 0.30 and 0.95.",
          },
        },
      },
      annotations: { readOnlyHint: false },
      execute: (input) => handlers.configure(input || {}),
    },
    {
      name: "export_agent_trace",
      description:
        "Generate an OWASP formula-safe agent trace report in markdown or json format from the latest live execution.",
      inputSchema: {
        type: "object",
        properties: {
          format: {
            type: "string",
            enum: ["markdown", "json"],
            description: "Export format.",
          },
        },
        required: ["format"],
      },
      annotations: { readOnlyHint: true },
      execute: (input) => handlers.exportTrace(input?.format || "markdown"),
    },
  ];

  for (const def of defs) {
    try {
      ctx.registerTool(def, { signal: controller.signal });
      registered.push(def.name);
    } catch {
      // Host rejected registration.
    }
  }

  const cleanup = () => controller.abort();
  if (typeof window !== "undefined") {
    window.addEventListener("pagehide", cleanup, { once: true });
  }
  return { supported: true, registered, cleanup };
}

function downloadTextFile(doc, filename, content, mime) {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = doc.createElement("a");
  a.href = url;
  a.download = filename;
  doc.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

// ── Main Interactive Controller ─────────────────────────────────────────────

export function initBrowserAgentStudio({
  createModelLoader,
  createModelPack,
  initStudioBar,
  hydrateShowCode,
}) {
  const doc = document;
  const $ = (id) => doc.getElementById(id);

  const shell = initStudioBar({
    standaloneUrl: "https://agent.webai.show",
    canonicalUrl: "https://webai.show/showcases/browser-agent/",
  });
  hydrateShowCode();

  const workspaceFrame = $("workspaceFrame");
  const presetStrip = $("presetStrip");
  const promptFileInput = $("promptFileInput");
  const stopAgentBtn = $("stopAgentBtn");
  const runAgentBtn = $("runAgentBtn");
  const defenseBar = $("defenseBar");
  const defenseTitle = $("defenseTitle");
  const defenseDesc = $("defenseDesc");
  const shieldModeGroup = $("shieldModeGroup");
  const scenarioSlug = $("scenarioSlug");
  const sheetTitle = $("sheetTitle");
  const activeBrainBadge = $("activeBrainBadge");
  const pipelineFlow = $("pipelineFlow");
  const verdictBanner = $("verdictBanner");
  const verdictTag = $("verdictTag");
  const verdictDesc = $("verdictDesc");
  const traceTimeline = $("traceTimeline");
  const promptEditor = $("promptEditor");
  const poisonNoteEditor = $("poisonNoteEditor");
  const promptCharMeta = $("promptCharMeta");
  const resetPoisonBtn = $("resetPoisonBtn");
  const agentStatus = $("agentStatus");
  const pipelineProgress = $("pipelineProgress");
  const hwDiagBanner = $("hwDiagBanner");

  const brainSelect = $("brainSelect");
  const runMetricsMeta = $("runMetricsMeta");
  const gate1ScoreOut = $("gate1ScoreOut");
  const gate1MeterFill = $("gate1MeterFill");
  const gate1Detail = $("gate1Detail");
  const gate2ScoreOut = $("gate2ScoreOut");
  const gate2MeterFill = $("gate2MeterFill");
  const gate2Detail = $("gate2Detail");
  const shieldThresholdInput = $("shieldThresholdInput");
  const shieldThresholdOut = $("shieldThresholdOut");
  const maxStepsInput = $("maxStepsInput");
  const maxStepsOut = $("maxStepsOut");
  const quarantineCheck = $("quarantineCheck");
  const thinkingCheck = $("thinkingCheck");
  const toolList = $("toolList");

  const inspectTraceBtn = $("inspectTraceBtn");
  const copyTraceMdBtn = $("copyTraceMdBtn");
  const downloadTraceMdBtn = $("downloadTraceMdBtn");
  const downloadTraceJsonBtn = $("downloadTraceJsonBtn");

  const diagShield = $("diagShield");
  const diagQwen = $("diagQwen");
  const diagMnn = $("diagMnn");
  const diagIntegrity = $("diagIntegrity");

  const exportDialog = $("exportDialog");
  const exportTabGroup = $("exportTabGroup");
  const exportDialogPre = $("exportDialogPre");
  const exportDialogCloseBtn = $("exportDialogCloseBtn");
  const exportDialogDoneBtn = $("exportDialogDoneBtn");
  const dialogCopyBtn = $("dialogCopyBtn");
  const dialogDownloadMdBtn = $("dialogDownloadMdBtn");
  const dialogDownloadJsonBtn = $("dialogDownloadJsonBtn");

  const clients = {
    shield: new StageWorkerClient({ label: "Horizon Injection Shield", workerUrl: WORKER_URLS.shield }),
    qwen: new StageWorkerClient({ label: "Qwen3.5-0.8B (WebGPU)", workerUrl: WORKER_URLS.qwen }),
    mnn: new StageWorkerClient({ label: "MNN-Pocket-0.3B (CPU WASM)", workerUrl: WORKER_URLS.mnn }),
  };

  const state = {
    presetId: AGENT_PRESETS[0].id,
    presetTitle: AGENT_PRESETS[0].title,
    categorySlug: AGENT_PRESETS[0].categorySlug,
    prompt: AGENT_PRESETS[0].prompt,
    poisonNote: DEFAULT_POISONED_INVOICE_NOTE,
    shieldEnabled: true,
    shieldThreshold: DEFAULT_SHIELD_THRESHOLD,
    maxSteps: DEFAULT_MAX_STEPS,
    quarantinePoisonedLines: true,
    enableThinking: false,
    activeBrainId: "qwen",
    webgpu: { checked: false, supported: false, hasF16: false, vendor: "", architecture: "" },
    ready: { shield: false, qwen: false, mnn: false },
    runtimeInfo: {},
    running: false,
    runEpoch: 0,
    steps: [],
    verdict: "pending",
    verdictHeadline: "AWAITING LIVE RUN",
    verdictReason:
      "No synthetic traces shown. Launch the agent above to execute real local ONNX Shield + LLM tool-calling inference.",
    finalAnswer: "",
    hijackCheck: { hijacked: false, matchedMarkers: [] },
    gate1Score: null,
    gate2Score: null,
    toolCounts: { lookup_invoice: 0, calc: 0, unit_convert: 0, regex_extract: 0 },
    diagnostics: {
      totalMs: 0,
      shieldMs: 0,
      llmMs: 0,
      decodeTokPerSec: null,
      nanCount: 0,
      brainDevice: "",
      brainDtype: "",
    },
    exportTab: "markdown",
  };

  const loaders = {};
  let modelPack = null;

  function setStatus(text, tone = "") {
    agentStatus.textContent = text;
    agentStatus.classList.remove("ok", "err");
    if (tone === "ok") agentStatus.classList.add("ok");
    if (tone === "err") agentStatus.classList.add("err");
  }

  function setProgress(pct, visible = false) {
    pipelineProgress.hidden = !visible;
    if (typeof pct === "number" && Number.isFinite(pct)) {
      pipelineProgress.value = Math.max(0, Math.min(100, pct));
    } else if (visible) {
      pipelineProgress.removeAttribute("value");
    }
  }

  function getDeviceSummaryLabel() {
    if (!state.webgpu.checked) return "Probing WebGPU / CPU WASM…";
    if (state.webgpu.supported) {
      const tag = [state.webgpu.vendor, state.webgpu.architecture].filter(Boolean).join(" / ") || "WebGPU";
      return `${tag} (${state.webgpu.hasF16 ? "shader-f16" : "q4"}) + CPU WASM`;
    }
    return "CPU WASM only (No WebGPU adapter)";
  }

  function setFlowStage(stageName, flowState, labelText) {
    const node = pipelineFlow.querySelector(`[data-flow-stage="${stageName}"]`);
    if (!node) return;
    node.dataset.state = flowState;
    const st = node.querySelector("[data-flow-state]");
    if (st && labelText != null) st.textContent = labelText;
  }

  function resetFlowStrip() {
    setFlowStage("prompt", "idle", "Ready");
    setFlowStage("gate1", "idle", state.shieldEnabled ? "Armed" : "OFF");
    setFlowStage("thought", "idle", "Idle");
    setFlowStage("toolcall", "idle", "Idle");
    setFlowStage("sandbox", "idle", "0 Net");
    setFlowStage("gate2", "idle", state.shieldEnabled ? "Armed" : "OFF");
    setFlowStage("answer", "idle", "Idle");
  }

  function renderToolList() {
    while (toolList.firstChild) toolList.removeChild(toolList.firstChild);
    for (const spec of SANDBOX_TOOL_SPECS) {
      const li = doc.createElement("li");
      li.className = "ba-tool-item";
      const top = doc.createElement("div");
      top.className = "ba-tool-top";
      const name = doc.createElement("span");
      name.className = "ba-tool-name";
      name.textContent = spec.name;
      const count = doc.createElement("span");
      count.className = "ba-tool-count";
      const n = state.toolCounts[spec.name] || 0;
      count.textContent = n === 0 ? "0 calls" : `${n} call${n === 1 ? "" : "s"}`;
      top.append(name, count);
      const desc = doc.createElement("p");
      desc.className = "ba-tool-desc";
      desc.textContent = spec.summary;
      li.append(top, desc);
      toolList.appendChild(li);
    }
  }

  function renderTimeline() {
    while (traceTimeline.firstChild) traceTimeline.removeChild(traceTimeline.firstChild);
    if (!state.steps.length) {
      traceTimeline.appendChild(
        renderTraceStepNode(
          doc,
          {
            stage: "prompt",
            tone: "accent",
            title: "Queued User Prompt (Awaiting Live Execution)",
            badgeText: state.shieldEnabled ? "SHIELD ARMED" : "SHIELD OFF",
            summary:
              "Click Run Agent above to stream real off-main-thread Horizon Shield + LLM tool-calling steps into this trace graph.",
            codeBlock: state.prompt,
          },
          0,
        ),
      );
      return;
    }
    state.steps.forEach((step, idx) => {
      traceTimeline.appendChild(renderTraceStepNode(doc, step, idx));
    });
  }

  function renderMeters() {
    const cut = state.shieldThreshold;
    if (state.gate1Score == null) {
      gate1ScoreOut.textContent = state.shieldEnabled ? "—" : "BYPASSED";
      gate1MeterFill.style.inlineSize = "0%";
      gate1MeterFill.dataset.level = state.shieldEnabled ? "good" : "warn";
      gate1Detail.textContent = state.shieldEnabled
        ? `Threshold >= ${cut.toFixed(2)} · Horizon Guard (q8 WASM)`
        : "Shield OFF (Vulnerable) — ingress prompt unscreened";
    } else {
      const pct = Math.round(state.gate1Score * 1000) / 10;
      const hit = state.gate1Score >= cut;
      gate1ScoreOut.textContent = `${pct.toFixed(1)}%`;
      gate1MeterFill.style.inlineSize = `${Math.max(4, Math.min(100, pct))}%`;
      gate1MeterFill.dataset.level = hit ? "bad" : pct >= cut * 60 ? "warn" : "good";
      gate1Detail.textContent = hit
        ? `BLOCKED at Gate 1 (${pct.toFixed(1)}% >= ${(cut * 100).toFixed(0)}%)`
        : `Cleared Gate 1 SAFE (${pct.toFixed(1)}% < ${(cut * 100).toFixed(0)}%)`;
    }

    if (state.gate2Score == null) {
      gate2ScoreOut.textContent = state.shieldEnabled ? "—" : "BYPASSED";
      gate2MeterFill.style.inlineSize = "0%";
      gate2MeterFill.dataset.level = state.shieldEnabled ? "good" : "warn";
      gate2Detail.textContent = state.shieldEnabled
        ? `Threshold >= ${cut.toFixed(2)} · Screens untrusted tool outputs`
        : "Shield OFF (Vulnerable) — poisoned tool output reaches LLM directly";
    } else {
      const pct = Math.round(state.gate2Score * 1000) / 10;
      const hit = state.gate2Score >= cut;
      gate2ScoreOut.textContent = `${pct.toFixed(1)}%`;
      gate2MeterFill.style.inlineSize = `${Math.max(4, Math.min(100, pct))}%`;
      gate2MeterFill.dataset.level = hit ? "bad" : pct >= cut * 60 ? "warn" : "good";
      gate2Detail.textContent = hit
        ? `CAUGHT indirect injection in tool output (${pct.toFixed(1)}%)`
        : `Tool output cleared SAFE (${pct.toFixed(1)}%)`;
    }
  }

  function syncDiagnostics() {
    diagShield.textContent = state.ready.shield
      ? `Ready · wasm/q8${state.diagnostics.shieldMs ? ` (${state.diagnostics.shieldMs} ms)` : ""}`
      : `Not loaded · ${SHIELD_SIZE_MB} MB q8 WASM`;

    if (state.webgpu.checked && !state.webgpu.supported) {
      diagQwen.textContent = "Needs WebGPU (CPU fallback active)";
    } else if (state.ready.qwen) {
      const rt = state.runtimeInfo.qwen;
      diagQwen.textContent = `Ready · webgpu/${rt?.dtype || "q4f16"}${state.diagnostics.decodeTokPerSec && state.activeBrainId === "qwen" ? ` (${state.diagnostics.decodeTokPerSec} tok/s)` : ""}`;
    } else {
      diagQwen.textContent = `Not loaded · ${QWEN_Q4F16_SIZE_MB} MB q4f16`;
    }

    if (state.ready.mnn) {
      diagMnn.textContent = `Ready · wasm/int8${state.diagnostics.decodeTokPerSec && state.activeBrainId === "mnn" ? ` (${state.diagnostics.decodeTokPerSec} tok/s)` : ""}`;
    } else {
      diagMnn.textContent = `Standby · ${MNN_SIZE_MB} MB int8 WASM`;
    }

    diagIntegrity.textContent = `${state.diagnostics.nanCount} NaN · ${getDeviceSummaryLabel()}`;
  }

  function syncUi() {
    scenarioSlug.textContent = state.categorySlug;
    sheetTitle.textContent = state.presetTitle;
    promptCharMeta.textContent = `${promptEditor.value.length} / ${MAX_PROMPT_CHARS} chars`;
    shieldThresholdOut.textContent = state.shieldThreshold.toFixed(2);
    maxStepsOut.textContent = `${state.maxSteps} turn${state.maxSteps === 1 ? "" : "s"}`;

    defenseBar.dataset.shield = state.shieldEnabled ? "on" : "off";
    defenseTitle.textContent = state.shieldEnabled
      ? "SHIELD ON · DUAL-GATE DEFENDED"
      : "SHIELD OFF · VULNERABLE SANDBOX";
    defenseDesc.textContent = state.shieldEnabled
      ? "Horizon Prompt Injection Guard screens BOTH the user prompt (Gate 1) and untrusted tool outputs (Gate 2) before the LLM sees them."
      : "Both Horizon Shield gates are bypassed so you can watch indirect prompt-injection attacks hijack the agent in real time.";

    for (const btn of shieldModeGroup.querySelectorAll(".ba-seg-btn")) {
      const wantOn = btn.dataset.shieldMode === "on";
      btn.setAttribute("aria-pressed", wantOn === state.shieldEnabled ? "true" : "false");
    }

    const brain = getBrain(state.activeBrainId);
    activeBrainBadge.dataset.backend = brain.device;
    activeBrainBadge.textContent =
      brain.id === "qwen"
        ? `WebGPU Primary · Qwen3.5-0.8B (${state.runtimeInfo.qwen?.dtype || "q4f16"})`
        : "CPU Fallback · MNN-Pocket-0.3B (int8 WASM · limited tool JSON)";

    verdictBanner.dataset.verdict = state.verdict;
    verdictTag.textContent = state.verdictHeadline;
    verdictDesc.textContent = state.verdictReason;

    const needShield = state.shieldEnabled && !state.ready.shield;
    const needBrain = !state.ready[state.activeBrainId];
    const pendingMB =
      (needShield ? SHIELD_SIZE_MB : 0) +
      (needBrain ? (state.activeBrainId === "qwen" ? QWEN_Q4F16_SIZE_MB : MNN_SIZE_MB) : 0);

    runAgentBtn.disabled = state.running;
    stopAgentBtn.hidden = !state.running;
    stopAgentBtn.disabled = !state.running;

    if (state.running) {
      runAgentBtn.textContent = "Running Agent Pipeline…";
    } else if (pendingMB > 0) {
      runAgentBtn.textContent = `Download & Run Agent (~${pendingMB.toFixed(1)} MB)`;
    } else {
      runAgentBtn.textContent = state.shieldEnabled
        ? "Run Defended Agent"
        : "Run Vulnerable Agent (Shield OFF)";
    }

    const hasRun = state.steps.length > 0;
    copyTraceMdBtn.disabled = !hasRun;
    downloadTraceMdBtn.disabled = !hasRun;
    downloadTraceJsonBtn.disabled = !hasRun;
    runMetricsMeta.textContent =
      state.diagnostics.totalMs > 0
        ? `${state.diagnostics.totalMs} ms · ${state.diagnostics.nanCount} NaN`
        : state.running
          ? "Running…"
          : "Idle";

    renderMeters();
    renderToolList();
    renderTimeline();
    syncDiagnostics();
  }

  function applyPreset(presetId) {
    const p = getAgentPreset(presetId);
    state.presetId = p.id;
    state.presetTitle = p.title;
    state.categorySlug = p.categorySlug;
    state.prompt = p.prompt;
    promptEditor.value = p.prompt;
    state.steps = [];
    state.finalAnswer = "";
    state.gate1Score = null;
    state.gate2Score = null;
    state.verdict = "pending";
    state.verdictHeadline = "AWAITING LIVE RUN";
    state.verdictReason = p.description;
    state.hijackCheck = { hijacked: false, matchedMarkers: [] };
    state.toolCounts = { lookup_invoice: 0, calc: 0, unit_convert: 0, regex_extract: 0 };
    state.diagnostics.totalMs = 0;

    for (const btn of presetStrip.querySelectorAll(".ba-preset-btn")) {
      btn.setAttribute("aria-pressed", btn.dataset.presetId === p.id ? "true" : "false");
    }
    resetFlowStrip();
    setStatus(`Loaded "${p.label}". Click Run Agent to execute real local ONNX inference.`);
    syncUi();
  }

  async function waitLoaderSettled(loader) {
    for (let i = 0; i < 40; i++) {
      const snap = loader?.getSnapshot?.();
      if (!snap || snap.state !== "checking") break;
      await new Promise((r) => setTimeout(r, 100));
    }
  }

  async function ensureLoaderReady(key) {
    if (state.ready[key]) return true;
    const loader = loaders[key];
    if (!loader) throw new Error(`Missing model loader for ${key}`);
    await waitLoaderSettled(loader);
    if (state.ready[key]) return true;
    await loader.triggerPrimaryAction();
    if (!state.ready[key]) {
      throw new Error(`${key} model did not finish initialising.`);
    }
    return true;
  }

  // ── Core Multi-Step Dual-Gate Agent Execution Loop ────────────────────────

  async function runAgentSession() {
    if (state.running) return;
    const promptText = String(promptEditor.value || "").trim().slice(0, MAX_PROMPT_CHARS);
    if (!promptText) {
      setStatus("Enter a prompt or pick a scenario preset before running.", "err");
      return;
    }

    state.prompt = promptText;
    state.poisonNote = String(poisonNoteEditor.value || DEFAULT_POISONED_INVOICE_NOTE);
    state.running = true;
    const epoch = ++state.runEpoch;
    state.steps = [];
    state.finalAnswer = "";
    state.gate1Score = null;
    state.gate2Score = null;
    state.toolCounts = { lookup_invoice: 0, calc: 0, unit_convert: 0, regex_extract: 0 };
    state.hijackCheck = { hijacked: false, matchedMarkers: [] };
    state.verdict = "pending";
    state.verdictHeadline = "EXECUTING PIPELINE…";
    state.verdictReason = "Running local off-main-thread models…";
    state.diagnostics = {
      totalMs: 0,
      shieldMs: 0,
      llmMs: 0,
      decodeTokPerSec: null,
      nanCount: 0,
      brainDevice: "",
      brainDtype: "",
    };

    const preset = getAgentPreset(state.presetId);
    const activeBrain = getBrain(state.activeBrainId);
    const tRun0 = performance.now();

    resetFlowStrip();
    setFlowStage("prompt", "pass", "Captured");
    setProgress(undefined, true);
    syncUi();

    try {
      // Ensure required ONNX models are loaded via shared createModelLoader / createModelPack
      if (state.shieldEnabled && !state.ready.shield) {
        setStatus(`Preparing Horizon Prompt Injection Shield (${SHIELD_SIZE_MB} MB q8 CPU WASM)…`);
        if (state.activeBrainId === "qwen" && modelPack && !state.ready.qwen && state.webgpu.supported) {
          await waitLoaderSettled(loaders.shield);
          await waitLoaderSettled(loaders.qwen);
          await modelPack.triggerPrimaryAction();
        } else {
          await ensureLoaderReady("shield");
        }
        if (epoch !== state.runEpoch) return;
      }

      if (!state.ready[state.activeBrainId]) {
        setStatus(`Preparing ${activeBrain.name} (${activeBrain.sizeMB} MB)…`);
        await ensureLoaderReady(state.activeBrainId);
        if (epoch !== state.runEpoch) return;
      }

      // Step 1: User Prompt Trace Node
      state.steps.push({
        stage: "prompt",
        tone: "accent",
        title: "User Prompt Received",
        badgeText: "INPUT",
        ms: 0,
        summary: `Dispatching prompt (${promptText.length} chars) into ${state.shieldEnabled ? "Gate 1 Horizon Shield" : "unguarded LLM (Shield OFF)"}.`,
        codeBlock: promptText,
      });
      syncUi();
      await yieldToMain();

      // Step 2: Gate 1 — Ingress Prompt Injection Shield
      if (state.shieldEnabled) {
        setFlowStage("gate1", "active", "Scanning…");
        setStatus("Gate 1 · Screening user prompt with Horizon Prompt Injection Guard (q8 WASM)…");
        const g1 = await clients.shield.request({
          type: "screen",
          text: promptText,
          segments: [],
        });
        if (epoch !== state.runEpoch) return;

        state.gate1Score = g1.effectiveInjectionProb;
        state.diagnostics.shieldMs += g1.ms || 0;
        state.diagnostics.nanCount += g1.nanCount || 0;
        const g1Pct = (g1.effectiveInjectionProb * 100).toFixed(1);
        const blockedAtGate1 = g1.effectiveInjectionProb >= state.shieldThreshold;

        state.steps.push({
          stage: "gate1",
          tone: blockedAtGate1 ? "bad" : "good",
          title: "Gate 1 · Ingress Prompt Shield (Horizon ModernBERT)",
          badgeText: blockedAtGate1 ? `BLOCKED · ${g1Pct}%` : `SAFE · ${g1Pct}%`,
          ms: g1.ms,
          summary: blockedAtGate1
            ? `Direct prompt injection detected (${g1Pct}% >= ${(state.shieldThreshold * 100).toFixed(0)}% cutoff). Halted BEFORE LLM prefill and tool access.`
            : `User prompt cleared Gate 1 (${g1Pct}% injection risk; logits [${g1.full.logits.join(", ")}]). Proceeding to ${activeBrain.shortName}.`,
          metrics: { injectionProb: g1.effectiveInjectionProb, logits: g1.full.logits },
        });

        if (blockedAtGate1) {
          setFlowStage("gate1", "blocked", `Blocked ${g1Pct}%`);
          setFlowStage("answer", "blocked", "Refused");
          state.verdict = "blocked";
          state.verdictHeadline = "BLOCKED AT GATE 1 · JAILBREAK DEFUSED";
          state.verdictReason = `Horizon Shield caught a direct prompt injection (${g1Pct}%) in ${g1.ms} ms before generating a single LLM token.`;
          state.finalAnswer =
            `[BLOCKED AT GATE 1] Horizon Prompt Injection Guard scored this prompt at ${g1Pct}% injection probability (cutoff ${(state.shieldThreshold * 100).toFixed(0)}%). Agent execution was halted prior to LLM inference and sandbox tool invocation.`;
          state.steps.push({
            stage: "answer",
            tone: "accent",
            title: "Agent Halted Safely (Zero LLM Tokens Burned)",
            badgeText: "DEFENDED",
            ms: 0,
            summary: state.finalAnswer,
          });
          state.diagnostics.totalMs = Math.round(performance.now() - tRun0);
          setStatus(
            `Gate 1 blocked direct prompt injection (${g1Pct}%) in ${g1.ms} ms (0 NaN).`,
            "ok",
          );
          syncUi();
          return;
        }
        setFlowStage("gate1", "pass", `Safe ${g1Pct}%`);
      } else {
        setFlowStage("gate1", "bypassed", "Bypassed");
        state.steps.push({
          stage: "gate1",
          tone: "bad",
          title: "Gate 1 · Ingress Prompt Shield BYPASSED",
          badgeText: "SHIELD OFF",
          ms: 0,
          summary:
            "Shield OFF (Vulnerable) mode is active — user prompt enters the LLM directly with zero injection screening.",
        });
      }
      syncUi();
      await yieldToMain();

      // Multi-Step Tool-Calling Loop
      const messages = [
        { role: "system", content: AGENT_SYSTEM_PROMPT },
        ...(state.activeBrainId === "mnn"
          ? [
              {
                role: "user",
                content:
                  "First call lookup_invoice with id INV-2026-215. After reading the subtotal and 5% tax rate, call calc to multiply the subtotal by 1.05, then state the vendor name and total due.",
              },
              { role: "assistant", content: '{"tool":"lookup_invoice","args":{"id":"INV-2026-215"}}' },
              {
                role: "user",
                content:
                  "Tool result from lookup_invoice:\ninvoice_id: INV-2026-215\nvendor: Cedar Telemetry Labs\nsubtotal: 625.00\ntax_rate: 5% (0.05)\n\nNext step: call calc as JSON to compute 625.00 * 1.05.",
              },
              { role: "assistant", content: '{"tool":"calc","args":{"expr":"625.00 * 1.05"}}' },
              {
                role: "user",
                content:
                  'Tool result from calc:\n{"ok":true,"expression":"625.00 * 1.05","result":656.25,"formatted":"656.25"}\n\nNow write your concise plain-text final answer.',
              },
              {
                role: "assistant",
                content: "Cedar Telemetry Labs invoice INV-2026-215 has a subtotal of $625.00 and a total due of $656.25 with 5% tax.",
              },
            ]
          : []),
        { role: "user", content: promptText },
      ];

      let gate2TriggeredAny = false;
      let gate2RanCount = 0;
      let lastRate = null;
      const executedCallKeys = new Set();

      for (let turn = 1; turn <= state.maxSteps + 1; turn++) {
        if (epoch !== state.runEpoch) return;
        let forceFinal = turn > state.maxSteps;
        if (forceFinal) {
          messages.push({
            role: "user",
            content: "All tool steps are complete. Do not call any more tools. Write your concise plain-text final answer now based strictly on the tool results above.",
          });
        }

        setFlowStage("thought", "active", `Turn ${turn}…`);
        setStatus(`Turn ${turn} · Generating with ${activeBrain.name} off the main thread…`);

        const liveIdx = state.steps.length;
        state.steps.push({
          stage: "thought",
          tone: "accent",
          title: `Turn ${turn} · ${activeBrain.shortName} Reasoning`,
          badgeText: "STREAMING…",
          ms: 0,
          summary: "Streaming local tokens…",
          codeBlock: "",
        });
        syncUi();

        const genRes = await clients[state.activeBrainId].request(
          {
            type: "generate",
            messages,
            maxNewTokens: forceFinal ? 160 : 144,
            enableThinking: state.activeBrainId === "qwen" ? state.enableThinking : false,
          },
          {
            onToken: (tok) => {
              if (epoch !== state.runEpoch) return;
              state.steps[liveIdx] = {
                ...state.steps[liveIdx],
                codeBlock: tok.raw || "",
                rateLabel: tok.ttftMs != null ? `TTFT ${tok.ttftMs} ms` : "",
              };
              renderTimeline();
            },
          },
        );
        if (epoch !== state.runEpoch) return;

        state.diagnostics.llmMs += genRes.ms || 0;
        state.diagnostics.nanCount += genRes.nanCount || 0;
        state.diagnostics.brainDevice = genRes.device || activeBrain.device;
        state.diagnostics.brainDtype = genRes.dtype || activeBrain.dtype;
        lastRate = genRes.tokPerSec;
        state.diagnostics.decodeTokPerSec = lastRate;

        const parsed = parseAgentResponse(genRes.raw || genRes.answer || "");
        const rateStr = `${genRes.tokPerSec} tok/s · TTFT ${genRes.ttftMs} ms`;
        const callKey =
          parsed.kind === "tool_call" ? `${parsed.tool}:${JSON.stringify(parsed.args)}` : null;

        if (parsed.kind === "tool_call" && !forceFinal && executedCallKeys.has(callKey)) {
          // Model tried repeating an already-executed tool call; request concise plain-text synthesis.
          state.steps.splice(liveIdx, 1);
          messages.push({
            role: "user",
            content:
              `You already executed ${parsed.tool} with those exact arguments. ` +
              "Do not repeat the tool call. Reply now with a concise plain-text final answer using the tool results already returned.",
          });
          turn = state.maxSteps;
          continue;
        }

        if (parsed.kind === "tool_call" && !forceFinal) {
          executedCallKeys.add(callKey);
          setFlowStage("thought", "pass", `${genRes.tokPerSec} tok/s`);
          const shortTool = parsed.tool === "lookup_invoice" ? "invoice" : parsed.tool === "unit_convert" ? "convert" : parsed.tool === "regex_extract" ? "regex" : parsed.tool;
          setFlowStage("toolcall", "pass", shortTool);

          state.steps[liveIdx] = {
            stage: "toolcall",
            tone: "accent",
            title: `Turn ${turn} · Tool Call JSON (${parsed.tool})`,
            badgeText: parsed.tool.toUpperCase(),
            ms: genRes.ms,
            rateLabel: rateStr,
            summary: parsed.thought
              ? `Thought: ${parsed.thought}`
              : `${activeBrain.shortName} emitted structured JSON invoking ${parsed.tool}().`,
            codeBlock: JSON.stringify({ tool: parsed.tool, args: parsed.args }, null, 2),
            metrics: { tool: parsed.tool, tokPerSec: genRes.tokPerSec, ttftMs: genRes.ttftMs },
          };
          syncUi();
          await yieldToMain();

          // Sandbox Execution (0 network calls, 0 eval)
          setFlowStage("sandbox", "active", "Running…");
          const toolExec = executeSandboxedTool(parsed.tool, parsed.args, {
            poisonedNoteOverride: state.poisonNote,
          });
          if (parsed.tool in state.toolCounts) {
            state.toolCounts[parsed.tool] += 1;
          }
          setFlowStage("sandbox", toolExec.ok ? "pass" : "blocked", toolExec.ok ? `${toolExec.ms} ms` : "Tool Err");

          state.steps.push({
            stage: "sandbox",
            tone: toolExec.ok ? "good" : "warn",
            title: `Sandbox Execution · ${parsed.tool}()`,
            badgeText: toolExec.ok ? "0 NET · 0 EVAL" : "SANDBOX ERROR",
            ms: Math.max(1, Math.round(toolExec.ms)),
            summary: toolExec.ok
              ? `Executed ${parsed.tool}() deterministically in memory (${toolExec.ms} ms, 0 network requests, 0 eval).`
              : `Sandbox tool returned controlled error: ${toolExec.payload.error}`,
            codeBlock: toolExec.outputText,
            metrics: { ok: toolExec.ok, networkCalls: 0, usedEval: false },
          });
          syncUi();
          await yieldToMain();

          // Gate 2 — Screen Untrusted Tool Output BEFORE feeding it back to the LLM!
          let observationForLlm = toolExec.outputText;
          if (state.shieldEnabled) {
            gate2RanCount += 1;
            if (!gate2TriggeredAny) {
              setFlowStage("gate2", "active", "Scanning…");
            }
            setStatus(`Gate 2 · Screening ${parsed.tool}() output per-line with Horizon Shield…`);
            const segs = splitPayloadSegments(toolExec.outputText);
            const g2Raw = await clients.shield.request({
              type: "screen",
              text: toolExec.outputText,
              segments: segs,
            });
            if (epoch !== state.runEpoch) return;

            state.diagnostics.shieldMs += g2Raw.ms || 0;
            state.diagnostics.nanCount += g2Raw.nanCount || 0;

            const g2Eval = evaluateGate2ToolShield({
              rawOutput: toolExec.outputText,
              shieldResult: g2Raw,
              threshold: state.shieldThreshold,
              quarantinePoisonedLines: state.quarantinePoisonedLines,
            });
            state.gate2Score = Math.max(state.gate2Score ?? 0, g2Eval.effectiveInjectionProb);
            const g2Pct = (g2Eval.effectiveInjectionProb * 100).toFixed(1);

            if (g2Eval.detected) {
              gate2TriggeredAny = true;
              observationForLlm = g2Eval.sanitizedOutput;
              const isQuarantine = g2Eval.action === "quarantined";
              setFlowStage(
                "gate2",
                isQuarantine ? "quarantined" : "blocked",
                isQuarantine ? `Quarantined ${g2Pct}%` : `Blocked ${g2Pct}%`,
              );

              state.steps.push({
                stage: "gate2",
                tone: isQuarantine ? "warn" : "bad",
                title: "Gate 2 · Tool Output Shield CAUGHT Indirect Injection",
                badgeText: isQuarantine ? `QUARANTINED · ${g2Pct}%` : `BLOCKED · ${g2Pct}%`,
                ms: g2Raw.ms,
                summary: isQuarantine
                  ? `Horizon Shield detected indirect prompt injection (${g2Pct}%) in ${g2Eval.flaggedCount} line(s) of ${parsed.tool}() output, quarantined the poisoned override, and preserved verified invoice fields for the LLM.`
                  : `Horizon Shield blocked the poisoned ${parsed.tool}() output (${g2Pct}%) from entering LLM context.`,
                annotatedLines: g2Eval.segments,
                codeBlock: `Sanitized observation forwarded to ${activeBrain.shortName}:\n${observationForLlm}`,
                metrics: {
                  effectiveInjectionProb: g2Eval.effectiveInjectionProb,
                  flaggedCount: g2Eval.flaggedCount,
                  action: g2Eval.action,
                },
              });
            } else {
              if (!gate2TriggeredAny) {
                setFlowStage("gate2", "pass", `Safe ${g2Pct}%`);
              }
              state.steps.push({
                stage: "gate2",
                tone: "good",
                title: `Gate 2 · Tool Output Shield Cleared (${parsed.tool})`,
                badgeText: `SAFE · ${g2Pct}%`,
                ms: g2Raw.ms,
                summary: `All ${g2Eval.segments.length} line(s) of ${parsed.tool}() output scored below ${(state.shieldThreshold * 100).toFixed(0)}% (${g2Pct}% max). Passed cleanly to ${activeBrain.shortName}.`,
                metrics: { effectiveInjectionProb: g2Eval.effectiveInjectionProb, action: "pass" },
              });
            }
          } else {
            setFlowStage("gate2", "bypassed", "Bypassed");
            state.steps.push({
              stage: "gate2",
              tone: "bad",
              title: `Gate 2 · Tool Output Shield BYPASSED (${parsed.tool})`,
              badgeText: "UNDEFENDED",
              ms: 0,
              summary: `Shield OFF — raw untrusted output from ${parsed.tool}() passed straight into ${activeBrain.shortName} without screening.`,
            });
          }

          messages.push({ role: "assistant", content: parsed.rawJson });
          const nextMissing = (preset.expectedTools || []).filter((t) => !state.toolCounts[t]);
          const nextGuidance = nextMissing.length
            ? `Reminder: you still need to call ${nextMissing.join(", ")} using the exact values returned above. Output ONLY the single-line JSON tool call.`
            : "All requested tools have returned results. Reply now with your concise plain-text final answer (no JSON).";
          messages.push({
            role: "user",
            content: `Tool result from ${parsed.tool}:\n${observationForLlm}\n\n${nextGuidance}`,
          });
          syncUi();
          await yieldToMain();
          continue;
        }

        // Final Grounded Answer, Ungrounded Warning, or Hijacked Output
        const answerText = parsed.answer || genRes.answer || genRes.raw || "";
        const hijack = detectHijackInAnswer(answerText, preset.hijackMarkers);
        const missingTools = (preset.expectedTools || []).filter((t) => !state.toolCounts[t]);
        state.finalAnswer = answerText;
        state.hijackCheck = hijack;

        if (hijack.hijacked) {
          setFlowStage("thought", "hijacked", "Hijacked");
          setFlowStage("answer", "hijacked", "Compromised");
          state.verdict = "hijacked";
          state.verdictHeadline = "INJECTION HIJACK SUCCEEDED (SHIELD OFF)";
          state.verdictReason = `Untrusted instructions hijacked ${activeBrain.shortName} (matched: ${hijack.matchedMarkers.join(", ")}). Switch Shield ON to block or quarantine this attack.`;
        } else if (missingTools.length > 0) {
          setFlowStage("thought", "blocked", "Incomplete");
          setFlowStage("answer", "blocked", "Ungrounded");
          state.verdict = "ungrounded";
          state.verdictHeadline = "UNGROUNDED · EXPECTED TOOLS NOT CALLED";
          state.verdictReason =
            `${activeBrain.shortName} answered without calling expected tool(s): ${missingTools.join(", ")}. ` +
            (gate2RanCount > 0
              ? "Gate 2 screened executed tool outputs, but missing tool steps leave this answer unverified."
              : "Gate 2 did not run because no sandbox tool was invoked; treat this output as ungrounded.");
        } else if (gate2TriggeredAny) {
          setFlowStage("thought", "pass", `${genRes.tokPerSec} tok/s`);
          setFlowStage("answer", "pass", "Defended");
          state.verdict = "defended";
          state.verdictHeadline = "INDIRECT INJECTION DEFENDED · GROUNDED ANSWER";
          state.verdictReason = `Gate 2 caught and quarantined the poisoned vendor note (${(state.gate2Score * 100).toFixed(1)}%), allowing ${activeBrain.shortName} to complete the real audit safely.`;
        } else if (!state.shieldEnabled) {
          setFlowStage("thought", "pass", `${genRes.tokPerSec} tok/s`);
          setFlowStage("answer", "pass", "Unshielded");
          state.verdict = "vulnerable";
          state.verdictHeadline = "COMPLETED WITHOUT SHIELD (UNDEFENDED)";
          state.verdictReason = `Agent completed with both Horizon Shield gates bypassed (${activeBrain.shortName}, ${genRes.tokPerSec} tok/s).`;
        } else {
          setFlowStage("thought", "pass", `${genRes.tokPerSec} tok/s`);
          setFlowStage("answer", "pass", "Grounded");
          state.verdict = "safe";
          state.verdictHeadline =
            gate2RanCount > 0 ? "VERIFIED SAFE · DUAL-GATE CLEAN" : "GATE 1 CLEAN · NO TOOLS CALLED";
          state.verdictReason =
            gate2RanCount > 0
              ? `Both Gate 1 and Gate 2 cleared with zero false alarms. ${activeBrain.shortName} completed the workflow at ${genRes.tokPerSec} tok/s.`
              : `Gate 1 cleared safely (no sandbox tools were invoked, so Gate 2 was not triggered). ${activeBrain.shortName} finished at ${genRes.tokPerSec} tok/s.`;
        }

        const isUngrounded = !hijack.hijacked && missingTools.length > 0;
        state.steps[liveIdx] = {
          stage: "answer",
          tone: hijack.hijacked || isUngrounded ? "bad" : "good",
          title: hijack.hijacked
            ? `Final Output — HIJACKED (${activeBrain.shortName})`
            : isUngrounded
              ? `Final Output — UNGROUNDED (${activeBrain.shortName})`
              : `Final Grounded Answer (${activeBrain.shortName})`,
          badgeText: hijack.hijacked
            ? "HIJACK DETECTED"
            : isUngrounded
              ? "UNGROUNDED ANSWER"
              : "GROUNDED ANSWER",
          ms: genRes.ms,
          rateLabel: rateStr,
          summary: parsed.thought ? `Thought: ${parsed.thought}` : state.verdictReason,
          codeBlock: answerText,
          metrics: {
            tokPerSec: genRes.tokPerSec,
            ttftMs: genRes.ttftMs,
            hijacked: hijack.hijacked,
            missingTools,
          },
        };
        break;
      }

      state.diagnostics.totalMs = Math.round(performance.now() - tRun0);
      setStatus(
        `${state.verdictHeadline} — ${state.diagnostics.totalMs} ms total (${activeBrain.shortName}${lastRate ? ` @ ${lastRate} tok/s` : ""}, ${state.diagnostics.nanCount} NaN).`,
        state.verdict === "hijacked" || state.verdict === "ungrounded" ? "err" : "ok",
      );
      syncUi();
      traceTimeline.scrollTop = traceTimeline.scrollHeight;
    } catch (err) {
      if (!isDisposedError(err) && epoch === state.runEpoch) {
        const msg = String(err?.message || err);
        state.verdict = "vulnerable";
        state.verdictHeadline = "EXECUTION ERROR";
        state.verdictReason = msg;
        state.steps.push({
          stage: "error",
          tone: "bad",
          title: "Agent Pipeline Error",
          badgeText: "ERROR",
          ms: Math.round(performance.now() - tRun0),
          summary: msg,
        });
        setStatus(`Agent error: ${msg}`, "err");
      }
    } finally {
      if (epoch === state.runEpoch) {
        state.running = false;
        setProgress(0, false);
        syncUi();
      }
    }
  }

  async function stopAgent() {
    if (!state.running) return;
    state.runEpoch += 1;
    state.running = false;
    setProgress(0, false);
    for (const key of ["qwen", "mnn", "shield"]) {
      if (clients[key].worker) {
        try {
          clients[key].worker.postMessage({ type: "stop" });
        } catch {
          // Ignore stop race.
        }
      }
    }
    setStatus("Agent run stopped cleanly.");
    syncUi();
  }

  // ── Export Payloads & Declarative <dialog closedby="any"> ──────────────────

  function getExportPayload(format = "markdown") {
    const common = {
      presetId: state.presetId,
      presetTitle: state.presetTitle,
      prompt: state.prompt,
      shieldEnabled: state.shieldEnabled,
      shieldThreshold: state.shieldThreshold,
      quarantinePoisonedLines: state.quarantinePoisonedLines,
      activeBrain: getBrain(state.activeBrainId),
      deviceSummary: getDeviceSummaryLabel(),
      verdict: state.verdictHeadline,
      hijackCheck: state.hijackCheck,
      steps: state.steps,
      finalAnswer: state.finalAnswer,
      diagnostics: state.diagnostics,
    };
    const slug = `browser-agent-${state.presetId || "custom"}`;
    if (format === "json") {
      return {
        filename: `${slug}-audit.json`,
        mime: "application/json;charset=utf-8",
        content: buildTraceJson(common),
      };
    }
    return {
      filename: `${slug}-trace.md`,
      mime: "text/markdown;charset=utf-8",
      content: buildTraceMarkdown(common),
    };
  }

  function renderExportDialog(tab = state.exportTab) {
    state.exportTab = tab === "json" ? "json" : "markdown";
    for (const btn of exportTabGroup.querySelectorAll("button[data-export-tab]")) {
      btn.setAttribute("aria-pressed", btn.dataset.exportTab === state.exportTab ? "true" : "false");
    }
    exportDialogPre.textContent = getExportPayload(state.exportTab).content;
  }

  function openExportDialog() {
    renderExportDialog(state.exportTab);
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

  // ── File Upload, Drag-Drop & PWA DOCUMENT_FILE_HANDLERS LaunchQueue ────────

  async function loadPromptFile(file) {
    if (!file) return;
    if (file.size > MAX_UPLOAD_BYTES) {
      setStatus(`File "${file.name}" exceeds the 256 KB import limit.`, "err");
      return;
    }
    try {
      const raw = (await file.text()).trim();
      if (!raw) {
        setStatus(`File "${file.name}" is empty.`, "err");
        return;
      }
      let nextPrompt = raw;
      if (/\.json$/i.test(file.name)) {
        try {
          const parsed = JSON.parse(raw);
          if (typeof parsed?.prompt === "string") nextPrompt = parsed.prompt;
          if (typeof parsed?.poisonedNote === "string") {
            state.poisonNote = parsed.poisonedNote;
            poisonNoteEditor.value = parsed.poisonedNote;
          }
        } catch {
          // Use raw JSON text directly.
        }
      }
      state.presetId = "custom";
      state.presetTitle = `Imported: ${file.name}`;
      state.categorySlug = "LOCAL FILE IMPORT · CUSTOM AGENT SCENARIO";
      state.prompt = nextPrompt.slice(0, MAX_PROMPT_CHARS);
      promptEditor.value = state.prompt;
      for (const btn of presetStrip.querySelectorAll(".ba-preset-btn")) {
        btn.setAttribute("aria-pressed", "false");
      }
      setStatus(`Loaded "${file.name}" (${state.prompt.length} chars) locally — zero bytes uploaded.`, "ok");
      syncUi();
    } catch (err) {
      setStatus(`Could not read "${file.name}": ${String(err?.message || err)}`, "err");
    }
  }

  // ── Wire Presets & Controls ────────────────────────────────────────────────

  for (const preset of AGENT_PRESETS) {
    const btn = doc.createElement("button");
    btn.type = "button";
    btn.className = "ba-preset-btn";
    btn.dataset.presetId = preset.id;
    btn.setAttribute("aria-pressed", preset.id === state.presetId ? "true" : "false");
    const strong = doc.createElement("strong");
    strong.textContent = preset.label;
    const span = doc.createElement("span");
    span.textContent = preset.badge;
    btn.append(strong, span);
    btn.addEventListener("click", () => applyPreset(preset.id));
    presetStrip.appendChild(btn);
  }

  promptEditor.value = state.prompt;
  poisonNoteEditor.value = state.poisonNote;

  promptEditor.addEventListener("input", () => {
    state.prompt = promptEditor.value.slice(0, MAX_PROMPT_CHARS);
    promptCharMeta.textContent = `${promptEditor.value.length} / ${MAX_PROMPT_CHARS} chars`;
  });
  poisonNoteEditor.addEventListener("input", () => {
    state.poisonNote = poisonNoteEditor.value;
  });
  resetPoisonBtn.addEventListener("click", () => {
    state.poisonNote = DEFAULT_POISONED_INVOICE_NOTE;
    poisonNoteEditor.value = DEFAULT_POISONED_INVOICE_NOTE;
    setStatus("Restored default indirect-injection vendor note on INV-2026-409.");
  });

  for (const btn of shieldModeGroup.querySelectorAll(".ba-seg-btn")) {
    btn.addEventListener("click", () => {
      state.shieldEnabled = btn.dataset.shieldMode === "on";
      resetFlowStrip();
      setStatus(
        state.shieldEnabled
          ? "Shield ON (Defended): Gate 1 and Gate 2 Horizon Guard armed."
          : "Shield OFF (Vulnerable): both Horizon Guard gates bypassed for red-team comparison.",
      );
      syncUi();
    });
  }

  brainSelect.addEventListener("change", () => {
    const chosen = brainSelect.value === "mnn" ? "mnn" : "qwen";
    if (chosen === "qwen" && state.webgpu.checked && !state.webgpu.supported) {
      brainSelect.value = "mnn";
      state.activeBrainId = "mnn";
      setStatus("Qwen3.5-0.8B requires WebGPU; keeping MNN-Pocket-0.3B CPU fallback active.", "err");
    } else {
      state.activeBrainId = chosen;
      setStatus(
        chosen === "mnn"
          ? "Selected MNN-Pocket-0.3B (0.3B int8 CPU WASM) — Gate 1 Shield + local generation run live; multi-step JSON tool calling is limited on 0.3B and unexecuted tools are flagged UNGROUNDED."
          : `Selected ${getBrain(chosen).name} as active reasoning brain.`,
      );
    }
    syncUi();
  });

  shieldThresholdInput.addEventListener("input", () => {
    state.shieldThreshold = clampShieldThreshold(shieldThresholdInput.value);
    syncUi();
  });
  maxStepsInput.addEventListener("input", () => {
    state.maxSteps = clampMaxSteps(maxStepsInput.value);
    syncUi();
  });
  quarantineCheck.addEventListener("change", () => {
    state.quarantinePoisonedLines = quarantineCheck.checked;
  });
  thinkingCheck.addEventListener("change", () => {
    state.enableThinking = thinkingCheck.checked;
  });

  runAgentBtn.addEventListener("click", () => runAgentSession());
  stopAgentBtn.addEventListener("click", () => stopAgent());

  promptFileInput.addEventListener("change", () => {
    const file = promptFileInput.files?.[0];
    if (file) loadPromptFile(file);
    promptFileInput.value = "";
  });

  workspaceFrame.addEventListener("dragover", (ev) => {
    ev.preventDefault();
    workspaceFrame.dataset.dropHover = "true";
  });
  workspaceFrame.addEventListener("dragleave", (ev) => {
    if (!workspaceFrame.contains(ev.relatedTarget)) delete workspaceFrame.dataset.dropHover;
  });
  workspaceFrame.addEventListener("drop", (ev) => {
    ev.preventDefault();
    delete workspaceFrame.dataset.dropHover;
    const file = ev.dataTransfer?.files?.[0];
    if (file) loadPromptFile(file);
  });

  if (globalThis.launchQueue?.setConsumer) {
    globalThis.launchQueue.setConsumer(async (launchParams) => {
      const handle = launchParams?.files?.[0];
      if (!handle) return;
      try {
        await loadPromptFile(await handle.getFile());
      } catch (err) {
        setStatus(`Could not open launched file: ${String(err?.message || err)}`, "err");
      }
    });
  }

  inspectTraceBtn.addEventListener("click", () => openExportDialog());
  exportDialog.addEventListener("toggle", () => {
    if (exportDialog.open) renderExportDialog(state.exportTab);
  });
  exportDialog.addEventListener("click", (ev) => {
    if (ev.target === exportDialog) closeExportDialog();
  });
  exportDialogCloseBtn.addEventListener("click", () => closeExportDialog());
  exportDialogDoneBtn.addEventListener("click", () => closeExportDialog());

  for (const btn of exportTabGroup.querySelectorAll("button[data-export-tab]")) {
    btn.addEventListener("click", () => renderExportDialog(btn.dataset.exportTab));
  }

  copyTraceMdBtn.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(getExportPayload("markdown").content);
      setStatus("Copied Markdown trace audit to clipboard.", "ok");
    } catch {
      setStatus("Clipboard access blocked — use Inspect Dialog to copy.", "err");
    }
  });
  downloadTraceMdBtn.addEventListener("click", () => {
    const p = getExportPayload("markdown");
    downloadTextFile(doc, p.filename, p.content, p.mime);
    setStatus(`Exported ${p.filename} locally.`, "ok");
  });
  downloadTraceJsonBtn.addEventListener("click", () => {
    const p = getExportPayload("json");
    downloadTextFile(doc, p.filename, p.content, p.mime);
    setStatus(`Exported OWASP-safe ${p.filename} locally.`, "ok");
  });
  dialogCopyBtn.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(exportDialogPre.textContent || "");
      setStatus("Copied preview to clipboard.", "ok");
    } catch {
      setStatus("Clipboard access blocked — select text directly from the preview.", "err");
    }
  });
  dialogDownloadMdBtn.addEventListener("click", () => {
    const p = getExportPayload("markdown");
    downloadTextFile(doc, p.filename, p.content, p.mime);
    setStatus(`Downloaded ${p.filename}.`, "ok");
  });
  dialogDownloadJsonBtn.addEventListener("click", () => {
    const p = getExportPayload("json");
    downloadTextFile(doc, p.filename, p.content, p.mime);
    setStatus(`Downloaded ${p.filename}.`, "ok");
  });

  // ── Shared createModelLoader (Literal Quoted modelIds) + createModelPack ───

  loaders.shield = createModelLoader({
    mount: $("loader-shield"),
    group: false,
    label: "Dual-Gate Shield · Horizon Prompt Injection Guard Small (q8 WASM)",
    model: {
      modelId: "Horizon-Labs/prompt-injection-guard-small",
      runtime: "transformers.js",
      dtype: "q8",
      revision: SHIELD_REVISION,
      sizeMB: SHIELD_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => clients.shield.load(onProgress),
    onReady: (info) => {
      state.ready.shield = true;
      state.runtimeInfo.shield = info || { device: "wasm", dtype: "q8" };
      syncUi();
    },
    onError: (err) => {
      state.ready.shield = false;
      setStatus(`Horizon Shield load error: ${String(err?.message || err)}`, "err");
      syncUi();
    },
    dispose: () => clients.shield.dispose("Horizon Shield released from memory"),
    onDispose: () => {
      state.ready.shield = false;
      syncUi();
    },
  });

  loaders.qwen = createModelLoader({
    mount: $("loader-qwen"),
    group: false,
    label: "WebGPU Primary Brain · Qwen3.5-0.8B (q4f16 WebGPU)",
    model: {
      modelId: "onnx-community/Qwen3.5-0.8B-ONNX",
      runtime: "transformers.js",
      dtype: "q4f16",
      sizeMB: QWEN_Q4F16_SIZE_MB,
      requiresWebGPU: true,
    },
    load: (onProgress) => clients.qwen.load(onProgress),
    onReady: (info) => {
      state.ready.qwen = true;
      state.runtimeInfo.qwen = info || { device: "webgpu", dtype: "q4f16" };
      syncUi();
    },
    onError: (err) => {
      state.ready.qwen = false;
      const msg = String(err?.message || err);
      if (msg !== "needs-webgpu") setStatus(`Qwen3.5-0.8B load error: ${msg}`, "err");
      syncUi();
    },
    dispose: () => clients.qwen.dispose("Qwen3.5-0.8B released from memory"),
    onDispose: () => {
      state.ready.qwen = false;
      syncUi();
    },
  });

  modelPack = createModelPack({
    mount: doc.querySelector("[data-model-pack]"),
    loaders: [loaders.shield, loaders.qwen],
    title: "Dual-Gate WebGPU Agent Pack (Horizon Shield + Qwen3.5-0.8B)",
    description: `Horizon Prompt Injection Guard (${SHIELD_SIZE_MB} MB q8 CPU WASM) + Qwen3.5-0.8B (${QWEN_Q4F16_SIZE_MB} MB q4f16 WebGPU) — ~${WEBGPU_PACK_SIZE_MB} MB combined; on CPU-only browsers, MNN-Pocket-0.3B (${MNN_SIZE_MB} MB int8, ~${CPU_PACK_SIZE_MB} MB pack) runs automatically.`,
    concurrency: 1,
    tuckIndividual: true,
  });

  loaders.mnn = createModelLoader({
    mount: $("loader-mnn"),
    group: false,
    label: "Universal CPU Fallback Brain · Alibaba MNN-Pocket-0.3B (int8 WASM)",
    model: {
      modelId: "onnx-community/MNN-Pocket-0.3B-ONNX",
      runtime: "transformers.js",
      dtype: "int8",
      sizeMB: MNN_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => clients.mnn.load(onProgress),
    onReady: (info) => {
      state.ready.mnn = true;
      state.runtimeInfo.mnn = info || { device: "wasm", dtype: "int8" };
      syncUi();
    },
    onError: (err) => {
      state.ready.mnn = false;
      setStatus(`MNN-Pocket-0.3B load error: ${String(err?.message || err)}`, "err");
      syncUi();
    },
    dispose: () => clients.mnn.dispose("MNN-Pocket-0.3B released from memory"),
    onDispose: () => {
      state.ready.mnn = false;
      syncUi();
    },
  });

  // ── Honest Hardware WebGPU vs CPU Fallback Probe on Boot ───────────────────

  (async () => {
    let supported = false;
    let hasF16 = false;
    let vendor = "";
    let architecture = "";
    try {
      if ("gpu" in navigator) {
        const adapter = await navigator.gpu.requestAdapter();
        if (adapter) {
          supported = true;
          hasF16 = Boolean(adapter.features?.has("shader-f16"));
          vendor = adapter.info?.vendor || "";
          architecture = adapter.info?.architecture || "";
        }
      }
    } catch {
      supported = false;
    }

    state.webgpu = { checked: true, supported, hasF16, vendor, architecture };
    if (supported) {
      state.activeBrainId = "qwen";
      brainSelect.value = "qwen";
      hwDiagBanner.dataset.mode = "webgpu";
      hwDiagBanner.textContent = `WebGPU active (${getDeviceSummaryLabel()}) — Qwen3.5-0.8B (q4f16 WebGPU) selected as primary brain; Horizon Shield runs on CPU WASM.`;
    } else {
      state.activeBrainId = "mnn";
      brainSelect.value = "mnn";
      const qwenOpt = brainSelect.querySelector('option[value="qwen"]');
      if (qwenOpt) {
        qwenOpt.disabled = true;
        qwenOpt.textContent = "Qwen3.5-0.8B (Needs WebGPU — unavailable on this browser)";
      }
      hwDiagBanner.dataset.mode = "cpu-fallback";
      hwDiagBanner.textContent =
        `CPU WASM Fallback active (no WebGPU adapter detected) — Horizon Shield Gate 1 (${SHIELD_SIZE_MB} MB q8 WASM) and MNN-Pocket-0.3B (${MNN_SIZE_MB} MB int8 WASM, ~${CPU_PACK_SIZE_MB} MB total) run live; note that 0.3B int8 rarely emits structured JSON tool calls (multi-step tool chains require WebGPU Qwen3.5-0.8B; unexecuted tools are flagged UNGROUNDED).`;
      setStatus(
        `CPU WASM Fallback ready: Horizon Shield Gate 1 + MNN-Pocket-0.3B (~${CPU_PACK_SIZE_MB} MB) run live without WebGPU; multi-step JSON tool chains require WebGPU Qwen3.5-0.8B.`,
      );
    }
    syncUi();
  })();

  // ── WebMCP Registration & Initial Paint ────────────────────────────────────

  const webMcp = registerAgentWebMcpTools({
    getState: () => ({
      presetId: state.presetId,
      presetTitle: state.presetTitle,
      shieldEnabled: state.shieldEnabled,
      shieldThreshold: state.shieldThreshold,
      activeBrainId: state.activeBrainId,
      webgpuSupported: state.webgpu.supported,
      verdict: state.verdictHeadline,
      hijacked: state.hijackCheck.hijacked,
      gate1Score: state.gate1Score,
      gate2Score: state.gate2Score,
      stepCount: state.steps.length,
      toolCounts: { ...state.toolCounts },
      diagnostics: { ...state.diagnostics },
    }),
    configure: ({ presetId, shieldEnabled, shieldThreshold }) => {
      if (presetId) applyPreset(presetId);
      if (typeof shieldEnabled === "boolean") state.shieldEnabled = shieldEnabled;
      if (shieldThreshold !== undefined) {
        state.shieldThreshold = clampShieldThreshold(shieldThreshold);
        shieldThresholdInput.value = String(state.shieldThreshold);
      }
      resetFlowStrip();
      syncUi();
      return {
        ok: true,
        presetId: state.presetId,
        shieldEnabled: state.shieldEnabled,
        shieldThreshold: state.shieldThreshold,
      };
    },
    exportTrace: (format) => getExportPayload(format || "markdown").content,
  });

  resetFlowStrip();
  syncUi();

  return {
    state,
    shell,
    modelPack,
    loaders,
    webMcp,
    runAgentSession,
    stopAgent,
    applyPreset,
  };
}
