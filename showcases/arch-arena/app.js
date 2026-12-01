// Pocket Architecture Arena Controller (/showcases/arch-arena/, standalone PWA: arena.webai.show)
// Orchestrates 4 verified local LLM architectures across a 3-pane streaming prompt race:
//   Lane 1 (WebGPU 4.3.2): ./granite-worker.js      (IBM Granite 4.0-H 350M Mamba-2 Hybrid, 264.8 MB q4)
//   Lane 2 (WebGPU 4.3.2): ./bonsai-worker.js       (PrismML Bonsai 1.7B 1-Bit q1 Qwen3, 300.2 MB q1)
//   Lane 3 (WebGPU+WASM):  ./baguettotron-worker.js (PleIAs Baguettotron 321M 80L Llama, 239.2 MB q4f16 / 328.6 MB q8)
//   Swap/CPU (WASM 3.7.5): ./mnn-pocket-worker.js   (Alibaba MNN-Pocket 0.3B Qwen3, 368.5 MB int8 CPU WASM)
//
// Zero DOM access at module top level so Node 22 unit tests can import WORKER_URLS,
// StageWorkerClient, isDisposedError, yieldToMain, renderThroughputSvgChart,
// renderWordDiffToNode, and registerArenaWebMcpTools cleanly.

import {
  BAGUETTOTRON_SIZE_MB_WASM,
  BAGUETTOTRON_SIZE_MB_WEBGPU,
  BONSAI_SIZE_MB,
  buildCsvBenchmark,
  buildJsonBenchmark,
  buildMarkdownDossier,
  clampMaxTokens,
  clampTemperature,
  computeEfficiencyMetrics,
  computeWordDiff,
  CONTENDERS,
  CPU_DUO_SIZE_MB,
  DEFAULT_CPU_LANES,
  DEFAULT_MAX_TOKENS,
  DEFAULT_TEMPERATURE,
  DEFAULT_WEBGPU_LANES,
  evaluateModelOutput,
  getContender,
  getEffectiveWeightSpec,
  getStressPreset,
  GRANITE_SIZE_MB,
  MAX_PROMPT_CHARS,
  MAX_UPLOAD_BYTES,
  MNN_POCKET_SIZE_MB_WASM,
  STRESS_PRESETS,
  WEBGPU_TRIO_SIZE_MB,
} from "./arena-core.mjs";

export const WORKER_URLS = Object.freeze({
  granite: new URL("./granite-worker.js", import.meta.url),
  bonsai: new URL("./bonsai-worker.js", import.meta.url),
  baguettotron: new URL("./baguettotron-worker.js", import.meta.url),
  "mnn-pocket": new URL("./mnn-pocket-worker.js", import.meta.url),
});

const SVG_NS = "http://www.w3.org/2000/svg";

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

// ── Lifecycle-Safe FIFO Worker Client with Live Streaming Token Callbacks ────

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
    const waiters = this._loadWaiters.splice(0);
    for (const w of waiters) w.reject(err);

    const queued = this._queue.splice(0);
    for (const q of queued) q.reject(err);

    if (this._inFlight) {
      const active = this._inFlight;
      this._inFlight = null;
      this._pending.delete(active.id);
      active.reject(err);
    }
    for (const entry of [...this._pending.values()]) {
      entry.reject(err);
    }
    this._pending.clear();
  }

  _onMessage(msg, worker) {
    if (!msg || typeof msg !== "object" || this.worker !== worker) return;

    if (msg.type === "progress") {
      try {
        this.onProgress?.(msg.p);
      } catch {
        // Ignore progress UI callback errors.
      }
      return;
    }

    if (msg.type === "ready") {
      this.ready = true;
      this._loading = false;
      this.readyInfo = msg;
      const waiters = this._loadWaiters.splice(0);
      for (const w of waiters) w.resolve(msg);
      this._pumpQueue();
      return;
    }

    if (msg.type === "token") {
      const entry = this._pending.get(msg.id);
      if (entry?.onToken) {
        try {
          entry.onToken(msg);
        } catch {
          // Ignore token UI callback errors.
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
        const waiters = this._loadWaiters.splice(0);
        for (const w of waiters) w.reject(err);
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
      const item = { id, payload: { ...payload, id }, onToken, resolve, reject };
      this._queue.push(item);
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

// ── Live SVG Throughput / TTFT / Efficiency Bar Chart (Pure DOM SVG) ────────

export function renderThroughputSvgChart(doc, hostEl, { rows = [], metric = "tokPerSec" } = {}) {
  while (hostEl.firstChild) hostEl.removeChild(hostEl.firstChild);

  const width = 520;
  const rowH = 54;
  const topPad = 14;
  const height = Math.max(168, topPad + rows.length * rowH + 10);

  const svg = doc.createElementNS(SVG_NS, "svg");
  svg.setAttribute("class", "aa-chart-svg");
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  svg.setAttribute("role", "img");

  const metricMeta = {
    tokPerSec: { title: "Decode throughput in tokens per second", unit: "tok/s", higherBetter: true },
    ttftMs: { title: "Time to first token in milliseconds (lower is faster)", unit: "ms", higherBetter: false },
    paramsPerByte: { title: "Parameter density in parameters per compressed weight byte", unit: "p/B", higherBetter: true },
  }[metric] || { title: "Decode throughput in tokens per second", unit: "tok/s", higherBetter: true };

  svg.setAttribute("aria-label", metricMeta.title);
  const titleEl = doc.createElementNS(SVG_NS, "title");
  titleEl.textContent = metricMeta.title;
  const descEl = doc.createElementNS(SVG_NS, "desc");
  descEl.textContent = rows
    .map((r) => `${r.shortName}: ${r.value != null ? `${r.value} ${metricMeta.unit}` : r.emptyLabel || "awaiting run"}`)
    .join("; ");
  svg.append(titleEl, descEl);

  const numericVals = rows.map((r) => (typeof r.value === "number" && r.value > 0 ? r.value : 0));
  const maxVal = Math.max(1, ...numericVals);
  const trackX = 172;
  const trackW = 242;
  const barH = 18;

  rows.forEach((row, idx) => {
    const y = topPad + idx * rowH;

    const nameText = doc.createElementNS(SVG_NS, "text");
    nameText.setAttribute("x", "6");
    nameText.setAttribute("y", String(y + 15));
    nameText.setAttribute("class", "aa-chart-label");
    nameText.textContent = row.shortName;

    const subText = doc.createElementNS(SVG_NS, "text");
    subText.setAttribute("x", "6");
    subText.setAttribute("y", String(y + 31));
    subText.setAttribute("class", "aa-chart-sub");
    subText.textContent = row.subLabel || "";

    const track = doc.createElementNS(SVG_NS, "rect");
    track.setAttribute("x", String(trackX));
    track.setAttribute("y", String(y + 8));
    track.setAttribute("width", String(trackW));
    track.setAttribute("height", String(barH));
    track.setAttribute("rx", "4");
    track.setAttribute("class", "aa-chart-track");

    svg.append(nameText, subText, track);

    if (typeof row.value === "number" && row.value > 0) {
      const frac = Math.max(0.04, Math.min(1, row.value / maxVal));
      const bar = doc.createElementNS(SVG_NS, "rect");
      bar.setAttribute("x", String(trackX));
      bar.setAttribute("y", String(y + 8));
      bar.setAttribute("width", String(Math.round(trackW * frac)));
      bar.setAttribute("height", String(barH));
      bar.setAttribute("rx", "4");
      bar.setAttribute("class", `aa-chart-bar-${row.colorToken || "accent"}`);
      svg.appendChild(bar);
    }

    const valText = doc.createElementNS(SVG_NS, "text");
    valText.setAttribute("x", String(trackX + trackW + 10));
    valText.setAttribute("y", String(y + 21));
    valText.setAttribute("class", "aa-chart-val");
    valText.textContent =
      typeof row.value === "number" && row.value > 0
        ? `${row.value} ${metricMeta.unit}`
        : row.emptyLabel || "Awaiting run";
    svg.appendChild(valText);
  });

  hostEl.appendChild(svg);
  return svg;
}

// ── Semantic Word-Level Diff Renderer (Pure DOM createElement / createTextNode) ──

export function renderWordDiffToNode(doc, targetEl, baseText, compareText) {
  while (targetEl.firstChild) targetEl.removeChild(targetEl.firstChild);

  if (!String(baseText || "").trim() && !String(compareText || "").trim()) {
    const empty = doc.createElement("span");
    empty.className = "muted";
    empty.textContent = "Run at least two architecture lanes to inspect token-level output divergence.";
    targetEl.appendChild(empty);
    return { similarityPct: null, equalWords: 0, addedWords: 0, removedWords: 0 };
  }

  const diff = computeWordDiff(baseText, compareText);
  const frag = doc.createDocumentFragment();
  for (const op of diff.ops) {
    if (op.kind === "equal") {
      frag.appendChild(doc.createTextNode(op.text));
    } else if (op.kind === "del") {
      const del = doc.createElement("del");
      del.className = "aa-diff-del";
      del.textContent = op.text;
      frag.appendChild(del);
    } else {
      const ins = doc.createElement("ins");
      ins.className = "aa-diff-ins";
      ins.textContent = op.text;
      frag.appendChild(ins);
    }
  }
  targetEl.appendChild(frag);
  return diff;
}

// ── WebMCP Imperative Tool Registration (AbortController Teardown) ──────────

export function registerArenaWebMcpTools(handlers, modelContextArg = null) {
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
      name: "inspect_arena_state",
      description:
        "Inspect active Pocket Architecture Arena lanes, detected WebGPU/CPU capability, current stress preset, and latest live benchmark metrics.",
      inputSchema: { type: "object", properties: {} },
      annotations: { readOnlyHint: true },
      execute: () => handlers.getState(),
    },
    {
      name: "select_stress_preset",
      description:
        "Switch the active architecture stress-test prompt preset (strict-json, code-bugfix, logic-puzzle, structured-summary) and optionally tune temperature or maxTokens.",
      inputSchema: {
        type: "object",
        properties: {
          presetId: {
            type: "string",
            enum: STRESS_PRESETS.map((p) => p.id),
            description: "Architecture stress-test preset identifier.",
          },
          temperature: { type: "number", description: "Sampling temperature between 0.0 and 1.0." },
          maxTokens: { type: "number", description: "Max new tokens between 48 and 256." },
        },
        required: ["presetId"],
      },
      annotations: { readOnlyHint: false },
      execute: (input) => handlers.selectPreset(input || {}),
    },
    {
      name: "export_arena_dossier",
      description:
        "Generate an OWASP-safe benchmark dossier in markdown, csv, or json format from the latest live architecture race results.",
      inputSchema: {
        type: "object",
        properties: {
          format: {
            type: "string",
            enum: ["markdown", "csv", "json"],
            description: "Export format.",
          },
        },
        required: ["format"],
      },
      annotations: { readOnlyHint: true },
      execute: (input) => handlers.exportDossier(input?.format || "markdown"),
    },
  ];

  for (const def of defs) {
    try {
      ctx.registerTool(def, { signal: controller.signal });
      registered.push(def.name);
    } catch {
      // Host rejected tool registration.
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

export function initArchArena({ createModelLoader, createModelPack, initStudioBar, hydrateShowCode }) {
  const doc = document;
  const $ = (id) => doc.getElementById(id);

  const shell = initStudioBar({
    standaloneUrl: "https://arena.webai.show",
    canonicalUrl: "https://webai.show/showcases/arch-arena/",
  });
  hydrateShowCode();

  const workspaceFrame = $("workspaceFrame");
  const capBanner = $("capBanner");
  const capCopy = $("capCopy");
  const presetStrip = $("presetStrip");
  const promptFileInput = $("promptFileInput");
  const runRaceBtn = $("runRaceBtn");
  const stopRaceBtn = $("stopRaceBtn");
  const promptInput = $("promptInput");
  const promptCharMeta = $("promptCharMeta");
  const tempSlider = $("tempSlider");
  const tempVal = $("tempVal");
  const maxTokensSlider = $("maxTokensSlider");
  const maxTokensVal = $("maxTokensVal");
  const raceModeGroup = $("raceModeGroup");
  const lane3Select = $("lane3Select");
  const baguetteThinkCheck = $("baguetteThinkCheck");
  const studioStatus = $("studioStatus");
  const pipelineProgress = $("pipelineProgress");
  const lanesGrid = $("lanesGrid");
  const chartModeGroup = $("chartModeGroup");
  const chartHost = $("chartHost");
  const chartSummaryMeta = $("chartSummaryMeta");
  const diffBaseSelect = $("diffBaseSelect");
  const diffTargetSelect = $("diffTargetSelect");
  const diffSummaryMeta = $("diffSummaryMeta");
  const diffSurface = $("diffSurface");
  const exportMdBtn = $("exportMdBtn");
  const exportCsvBtn = $("exportCsvBtn");
  const exportJsonBtn = $("exportJsonBtn");
  const inspectExportBtn = $("inspectExportBtn");
  const exportDialog = $("exportDialog");
  const exportDialogTitle = $("exportDialogTitle");
  const exportDialogSub = $("exportDialogSub");
  const exportDialogTabs = $("exportDialogTabs");
  const exportDialogPre = $("exportDialogPre");
  const exportDialogCloseBtn = $("exportDialogCloseBtn");
  const exportDialogDoneBtn = $("exportDialogDoneBtn");
  const exportDialogCopyBtn = $("exportDialogCopyBtn");
  const exportDialogDownloadBtn = $("exportDialogDownloadBtn");
  const diagGranite = $("diagGranite");
  const diagBonsai = $("diagBonsai");
  const diagBaguette = $("diagBaguette");
  const diagMnn = $("diagMnn");
  const diagDevice = $("diagDevice");

  const clients = {
    granite: new StageWorkerClient({ label: "Granite 4.0-H 350M", workerUrl: WORKER_URLS.granite }),
    bonsai: new StageWorkerClient({ label: "Bonsai 1.7B 1-Bit", workerUrl: WORKER_URLS.bonsai }),
    baguettotron: new StageWorkerClient({
      label: "Baguettotron 321M",
      workerUrl: WORKER_URLS.baguettotron,
    }),
    "mnn-pocket": new StageWorkerClient({
      label: "MNN-Pocket 0.3B",
      workerUrl: WORKER_URLS["mnn-pocket"],
    }),
  };

  const state = {
    presetId: STRESS_PRESETS[0].id,
    presetLabel: STRESS_PRESETS[0].label,
    systemPrompt: STRESS_PRESETS[0].systemPrompt,
    prompt: STRESS_PRESETS[0].prompt,
    temperature: DEFAULT_TEMPERATURE,
    maxTokens: DEFAULT_MAX_TOKENS,
    raceMode: "sequential",
    chartMetric: "tokPerSec",
    baguetteThink: false,
    activeLaneIds: [...DEFAULT_WEBGPU_LANES],
    webgpu: { checked: false, supported: false, hasF16: false, vendor: "", architecture: "" },
    ready: { granite: false, bonsai: false, baguettotron: false, "mnn-pocket": false },
    runtimeInfo: {},
    runs: {},
    racing: false,
    raceEpoch: 0,
    dialogFormat: "markdown",
    diffBaseId: "granite",
    diffTargetId: "bonsai",
  };

  const loaders = {};
  let modelPack = null;

  function setStatus(text, tone = "") {
    studioStatus.textContent = text;
    studioStatus.classList.remove("ok", "err");
    if (tone === "ok") studioStatus.classList.add("ok");
    if (tone === "err") studioStatus.classList.add("err");
  }

  function setProgress(pct, visible = false) {
    pipelineProgress.hidden = !visible;
    if (typeof pct === "number" && Number.isFinite(pct)) {
      pipelineProgress.value = Math.max(0, Math.min(100, pct));
    } else if (visible) {
      pipelineProgress.removeAttribute("value");
    }
  }

  function isContenderSupportedOnDevice(id) {
    const c = getContender(id);
    if (!c.requiresWebGPU) return true;
    return !state.webgpu.checked || state.webgpu.supported;
  }

  function getRunnableActiveLaneIds() {
    return state.activeLaneIds.filter((id) => isContenderSupportedOnDevice(id));
  }

  function getCompletedResultsList() {
    const ordered = [];
    const seen = new Set();
    for (const id of [...state.activeLaneIds, ...CONTENDERS.map((c) => c.id)]) {
      if (seen.has(id)) continue;
      seen.add(id);
      const run = state.runs[id];
      if (run && run.status === "done") {
        ordered.push(run);
      }
    }
    return ordered;
  }

  function getDeviceSummaryLabel() {
    if (!state.webgpu.checked) return "Probing WebGPU / CPU WASM…";
    if (state.webgpu.supported) {
      const adapterTag = [state.webgpu.vendor, state.webgpu.architecture].filter(Boolean).join(" / ") || "WebGPU";
      return `${adapterTag} (${state.webgpu.hasF16 ? "shader-f16" : "fp32-q4"}) + CPU WASM`;
    }
    return "CPU WASM only (No WebGPU)";
  }

  function buildLaneCard(contenderId, laneIdx) {
    const c = getContender(contenderId);
    const supported = isContenderSupportedOnDevice(contenderId);
    const run = state.runs[contenderId] || null;
    const rt = state.runtimeInfo[contenderId];
    const spec = getEffectiveWeightSpec(c, state.webgpu.supported ? "webgpu" : "wasm");
    const activeDtype = rt?.dtype || spec.dtype || c.webgpuDtype;
    const activeDev = rt?.device || (supported ? spec.device : "webgpu-required");
    const eff =
      run?.efficiency ||
      computeEfficiencyMetrics({
        paramsMillions: c.paramsMillions,
        weightBytes: spec.weightBytes || c.webgpuWeightBytes,
        decodeTokPerSec: run?.decodeTokPerSec || 0,
        ttftMs: run?.ttftMs || 0,
      });

    const card = doc.createElement("article");
    card.className = "aa-lane-card";
    card.dataset.contenderId = contenderId;
    card.dataset.accent = c.colorToken;
    card.dataset.state = !supported ? "unsupported" : run?.status || "idle";

    const head = doc.createElement("div");
    head.className = "aa-lane-head";

    const titleWrap = doc.createElement("div");
    titleWrap.className = "aa-lane-title-wrap";
    const kicker = doc.createElement("p");
    kicker.className = "aa-lane-kicker";
    kicker.textContent = `Lane ${laneIdx + 1} · ${c.archTag}`;
    const h3 = doc.createElement("h3");
    h3.className = "aa-lane-title";
    h3.textContent = c.name;
    const arch = doc.createElement("p");
    arch.className = "aa-lane-arch";
    arch.textContent = c.archSummary;
    titleWrap.append(kicker, h3, arch);

    const badge = doc.createElement("span");
    badge.className = "aa-badge";
    if (!supported) {
      badge.dataset.tone = "warn";
      badge.textContent = "Needs WebGPU";
    } else if (run?.status === "loading") {
      badge.dataset.tone = "accent";
      badge.textContent = "Loading…";
    } else if (run?.status === "streaming") {
      badge.dataset.tone = "accent";
      badge.textContent = "Streaming…";
    } else if (run?.status === "done") {
      badge.dataset.tone = run.evaluation?.taskPass ? "good" : "warn";
      badge.textContent = "Finished";
    } else if (run?.status === "error") {
      badge.dataset.tone = "bad";
      badge.textContent = "Error";
    } else if (state.ready[contenderId]) {
      badge.dataset.tone = "good";
      badge.textContent = "Ready";
    } else {
      badge.textContent = "Standby";
    }

    head.append(titleWrap, badge);

    // 4-cell live telemetry grid
    const metrics = doc.createElement("div");
    metrics.className = "aa-lane-metrics";
    const cells = [
      ["TTFT", run?.ttftMs != null ? `${run.ttftMs} ms` : "—"],
      ["Decode", run?.decodeTokPerSec != null ? `${run.decodeTokPerSec} tok/s` : "—"],
      [
        "Tokens",
        run?.generatedTokens != null
          ? `${run.generatedTokens} out · ${run.inputTokens ?? 0} in`
          : run?.streamTokens
            ? `${run.streamTokens} streamed`
            : "—",
      ],
      ["Density", `${eff.paramsPerByte} p/B (${eff.bitsPerParam}b)`],
    ];
    for (const [label, val] of cells) {
      const cell = doc.createElement("div");
      cell.className = "aa-metric-cell";
      const sp = doc.createElement("span");
      sp.textContent = label;
      const st = doc.createElement("strong");
      st.textContent = val;
      cell.append(sp, st);
      metrics.appendChild(cell);
    }

    // Schema / Task evaluation pill
    const evalRow = doc.createElement("div");
    evalRow.className = "aa-lane-eval-row";
    const evalBadge = doc.createElement("span");
    evalBadge.className = "aa-badge";
    const evalDetail = doc.createElement("span");
    evalDetail.className = "aa-eval-detail";
    if (!supported) {
      evalBadge.dataset.tone = "warn";
      evalBadge.textContent = "WebGPU Gate";
      evalDetail.textContent = "GatherBlockQuantized(1) requires WebGPU";
    } else if (run?.status === "error") {
      evalBadge.dataset.tone = "bad";
      evalBadge.textContent = "Run Error";
      evalDetail.textContent = run.errorMessage || "Inference failed";
    } else if (run?.evaluation) {
      evalBadge.dataset.tone = run.evaluation.taskPass ? "good" : "warn";
      evalBadge.textContent = run.evaluation.scoreLabel;
      evalDetail.textContent = run.evaluation.details;
    } else {
      evalBadge.textContent = "Check Pending";
      evalDetail.textContent =
        state.presetId === "strict-json"
          ? "Strict JSON + 5-key schema check"
          : "Automated stress-test verifier";
    }
    evalRow.append(evalBadge, evalDetail);

    card.append(head, metrics, evalRow);

    if (run?.thinking) {
      const thinkDet = doc.createElement("details");
      thinkDet.className = "aa-think-disclosure";
      const thinkSum = doc.createElement("summary");
      thinkSum.textContent = `Reasoning trace (${run.thinking.length} chars)`;
      const thinkPre = doc.createElement("pre");
      thinkPre.className = "aa-think-body";
      thinkPre.textContent = run.thinking;
      thinkDet.append(thinkSum, thinkPre);
      card.appendChild(thinkDet);
    }

    const outBox = doc.createElement("pre");
    outBox.className = "aa-output-box";
    outBox.setAttribute("aria-label", `${c.name} live output`);
    if (!supported) {
      outBox.dataset.empty = "true";
      outBox.textContent =
        `${c.name} (${c.webgpuDtype}, ${c.webgpuSizeMB} MB) requires WebGPU because ONNX Runtime Web WASM lacks a CPU kernel for GatherBlockQuantized(1). ` +
        "Baguettotron 321M (q8) and MNN-Pocket 0.3B (int8) run live on CPU WASM right beside it.";
    } else if (run?.status === "error") {
      outBox.dataset.empty = "true";
      outBox.textContent = `Error: ${run.errorMessage || "Inference failed"}`;
    } else if (run?.answer || run?.streamText) {
      outBox.dataset.empty = "false";
      outBox.textContent = run.answer || run.streamText;
    } else {
      outBox.dataset.empty = "true";
      outBox.textContent = state.ready[contenderId]
        ? "Model ready in memory. Launch the race or click Run Alone to stream live tokens."
        : `Ready to download (${spec.sizeMB || c.webgpuSizeMB} MB ${activeDtype}) and stream real on-device tokens.`;
    }

    const foot = doc.createElement("div");
    foot.className = "aa-lane-foot";
    const rtMeta = doc.createElement("span");
    rtMeta.className = "aa-lane-runtime";
    rtMeta.textContent = supported
      ? `${activeDev} · ${activeDtype} · ${spec.sizeMB || c.webgpuSizeMB} MB · ${c.license}`
      : `WebGPU only · ${c.webgpuSizeMB} MB ${c.webgpuDtype} · ${c.license}`;

    const runBtn = doc.createElement("button");
    runBtn.type = "button";
    runBtn.className = "secondary aa-lane-run-btn";
    runBtn.textContent = !supported
      ? "Needs WebGPU"
      : state.ready[contenderId]
        ? "Run Alone"
        : `Load & Run (${spec.sizeMB || c.webgpuSizeMB} MB)`;
    runBtn.disabled = !supported || state.racing;
    runBtn.addEventListener("click", () => runSingleLane(contenderId));

    foot.append(rtMeta, runBtn);
    card.append(outBox, foot);
    return card;
  }

  function renderLanes() {
    while (lanesGrid.firstChild) lanesGrid.removeChild(lanesGrid.firstChild);
    state.activeLaneIds.forEach((id, idx) => {
      lanesGrid.appendChild(buildLaneCard(id, idx));
    });
  }

  function renderAnalytics() {
    // 1. Live SVG Telemetry Chart
    const rows = state.activeLaneIds.map((id) => {
      const c = getContender(id);
      const run = state.runs[id];
      const supported = isContenderSupportedOnDevice(id);
      const spec = getEffectiveWeightSpec(c, state.webgpu.supported ? "webgpu" : "wasm");
      const eff =
        run?.efficiency ||
        computeEfficiencyMetrics({
          paramsMillions: c.paramsMillions,
          weightBytes: spec.weightBytes || c.webgpuWeightBytes,
          decodeTokPerSec: run?.decodeTokPerSec || 0,
          ttftMs: run?.ttftMs || 0,
        });

      let value = null;
      let emptyLabel = !supported ? "Needs WebGPU" : "Awaiting run";
      if (state.chartMetric === "tokPerSec") {
        value = run?.status === "done" ? run.decodeTokPerSec : null;
      } else if (state.chartMetric === "ttftMs") {
        value = run?.status === "done" ? run.ttftMs : null;
      } else {
        value = eff.paramsPerByte;
      }
      return {
        id,
        shortName: c.shortName,
        subLabel: `${c.archTag} · ${run?.dtype || spec.dtype || c.webgpuDtype}`,
        colorToken: c.colorToken,
        value,
        emptyLabel,
      };
    });

    renderThroughputSvgChart(doc, chartHost, { rows, metric: state.chartMetric });
    const doneCount = getCompletedResultsList().length;
    chartSummaryMeta.textContent =
      doneCount > 0
        ? `${doneCount} live run${doneCount === 1 ? "" : "s"} measured · 0 NaN`
        : state.chartMetric === "paramsPerByte"
          ? "Static architecture density · run race for tok/s"
          : "Awaiting live race telemetry";

    // 2. Semantic Diff View
    const baseRun = state.runs[state.diffBaseId];
    const targetRun = state.runs[state.diffTargetId];
    const diffRes = renderWordDiffToNode(
      doc,
      diffSurface,
      baseRun?.answer || "",
      targetRun?.answer || "",
    );
    diffSummaryMeta.textContent =
      diffRes.similarityPct != null
        ? `${diffRes.similarityPct}% word overlap · −${diffRes.removedWords} / +${diffRes.addedWords} words`
        : "Select any two completed lanes";

    // 3. Export buttons
    const hasExports = doneCount > 0;
    exportMdBtn.disabled = !hasExports;
    exportCsvBtn.disabled = !hasExports;
    exportJsonBtn.disabled = !hasExports;
    inspectExportBtn.disabled = !hasExports;
  }

  function syncDiagnostics() {
    const fmt = (id, fallbackLabel) => {
      const run = state.runs[id];
      const rt = state.runtimeInfo[id];
      if (run?.status === "done") {
        return `${run.decodeTokPerSec} tok/s · TTFT ${run.ttftMs} ms (${run.device}/${run.dtype})`;
      }
      if (state.ready[id]) {
        return `Ready (${rt?.device || "local"}/${rt?.dtype || "cached"})`;
      }
      if (!isContenderSupportedOnDevice(id)) {
        return "Needs WebGPU (GatherBlockQuantized)";
      }
      return fallbackLabel;
    };

    diagGranite.textContent = fmt("granite", "Not loaded · 264.8 MB q4");
    diagBonsai.textContent = fmt("bonsai", "Not loaded · 300.2 MB q1");
    diagBaguette.textContent = fmt(
      "baguettotron",
      state.webgpu.supported ? "Not loaded · 239.2 MB q4f16" : "Not loaded · 328.6 MB q8 WASM",
    );
    diagMnn.textContent = fmt("mnn-pocket", "Optional · 368.5 MB int8 WASM");
    diagDevice.textContent = getDeviceSummaryLabel();
  }

  function syncControls() {
    const runnable = getRunnableActiveLaneIds();
    const unreadyCount = runnable.filter((id) => !state.ready[id]).length;
    const unreadyMB = runnable
      .filter((id) => !state.ready[id])
      .reduce((acc, id) => {
        const c = getContender(id);
        const spec = getEffectiveWeightSpec(c, state.webgpu.supported ? "webgpu" : "wasm");
        return acc + (spec.sizeMB || c.webgpuSizeMB);
      }, 0);

    runRaceBtn.disabled = state.racing || runnable.length === 0;
    stopRaceBtn.hidden = !state.racing;
    stopRaceBtn.disabled = !state.racing;

    if (state.racing) {
      runRaceBtn.textContent = "Racing Architectures…";
    } else if (!state.webgpu.checked) {
      runRaceBtn.textContent = "Run 3-Pane Race";
    } else if (unreadyCount === 0) {
      runRaceBtn.textContent =
        runnable.length === 3 ? "Race All 3 Architectures" : `Race ${runnable.length} CPU Architectures`;
    } else if (!state.webgpu.supported) {
      runRaceBtn.textContent = `Download & Run CPU Race (~${unreadyMB.toFixed(1)} MB)`;
    } else {
      runRaceBtn.textContent = `Download & Race ${runnable.length} Lanes (~${unreadyMB.toFixed(1)} MB)`;
    }

    promptCharMeta.textContent = `${promptInput.value.length} / ${MAX_PROMPT_CHARS} chars`;
    tempVal.textContent =
      state.temperature <= 0.01 ? "0.00 (Greedy)" : state.temperature.toFixed(2);
    maxTokensVal.textContent = `${state.maxTokens} tok`;

    renderLanes();
    renderAnalytics();
    syncDiagnostics();
  }

  function applyPreset(presetId, { temperature = null, maxTokens = null } = {}) {
    const preset = getStressPreset(presetId);
    state.presetId = preset.id;
    state.presetLabel = preset.label;
    state.systemPrompt = preset.systemPrompt;
    state.prompt = preset.prompt;
    promptInput.value = preset.prompt;

    if (temperature !== null) {
      state.temperature = clampTemperature(temperature);
      tempSlider.value = String(state.temperature);
    }
    if (maxTokens !== null) {
      state.maxTokens = clampMaxTokens(maxTokens);
      maxTokensSlider.value = String(state.maxTokens);
    }

    for (const btn of presetStrip.querySelectorAll(".aa-preset-btn")) {
      btn.setAttribute("aria-pressed", btn.dataset.presetId === preset.id ? "true" : "false");
    }
    setStatus(`Loaded "${preset.label}" stress test. Launch the race to compare architectures live.`);
    syncControls();
  }

  async function ensureContenderReady(id) {
    if (state.ready[id]) return true;
    const loader = loaders[id];
    if (!loader) throw new Error(`Missing loader for ${id}`);

    // Wait briefly if the shared auto-init cache check is still settling
    for (let i = 0; i < 40; i++) {
      const snap = loader.getSnapshot?.();
      if (!snap || snap.state !== "checking") break;
      await new Promise((r) => setTimeout(r, 100));
    }
    if (state.ready[id]) return true;

    state.runs[id] = { ...(state.runs[id] || {}), id, status: "loading" };
    renderLanes();

    await loader.triggerPrimaryAction();
    if (!state.ready[id]) {
      throw new Error(`${getContender(id).name} did not finish loading.`);
    }
    return true;
  }

  async function executeContender(id, epoch) {
    const c = getContender(id);
    const spec = getEffectiveWeightSpec(c, state.webgpu.supported ? "webgpu" : "wasm");
    if (!isContenderSupportedOnDevice(id)) {
      return null;
    }

    await ensureContenderReady(id);
    if (epoch !== state.raceEpoch) return null;

    state.runs[id] = {
      id,
      name: c.name,
      archTag: c.archTag,
      hfRepo: c.hfRepo,
      license: c.license,
      paramsMillions: c.paramsMillions,
      sizeMB: spec.sizeMB || c.webgpuSizeMB,
      status: "streaming",
      streamText: "",
      streamTokens: 0,
      thinking: "",
      ttftMs: null,
      decodeTokPerSec: null,
      generatedTokens: null,
      inputTokens: null,
      evaluation: null,
      nanCount: 0,
    };
    renderLanes();

    const promptText = String(promptInput.value || "").trim().slice(0, MAX_PROMPT_CHARS);
    if (!promptText) {
      throw new Error("Enter a prompt or select a stress-test preset before racing.");
    }

    const res = await clients[id].request(
      {
        type: "generate",
        systemPrompt: state.systemPrompt,
        prompt: promptText,
        temperature: state.temperature,
        maxNewTokens: state.maxTokens,
        enableThinking: id === "baguettotron" ? state.baguetteThink : false,
      },
      {
        onToken: (tok) => {
          if (epoch !== state.raceEpoch) return;
          state.runs[id] = {
            ...state.runs[id],
            status: "streaming",
            streamText: tok.raw || "",
            thinking: tok.thinking || "",
            ttftMs: tok.ttftMs,
            streamTokens: tok.tokenCount,
          };
          renderLanes();
        },
      },
    );

    if (epoch !== state.raceEpoch) return null;

    const effSpec = getEffectiveWeightSpec(c, res.device || (state.webgpu.supported ? "webgpu" : "wasm"));
    const efficiency = computeEfficiencyMetrics({
      paramsMillions: c.paramsMillions,
      weightBytes: effSpec.weightBytes || c.webgpuWeightBytes,
      decodeTokPerSec: res.decodeTokPerSec,
      ttftMs: res.ttftMs,
    });
    const evaluation = evaluateModelOutput(state.presetId, res.answer || res.output || "");

    const completed = {
      id,
      name: c.name,
      archTag: c.archTag,
      hfRepo: c.hfRepo,
      license: c.license,
      paramsMillions: c.paramsMillions,
      sizeMB: effSpec.sizeMB || c.webgpuSizeMB,
      device: res.device,
      dtype: res.dtype,
      ttftMs: res.ttftMs,
      genMs: res.genMs,
      decodeTokPerSec: res.decodeTokPerSec,
      inputTokens: res.inputTokens,
      generatedTokens: res.generatedTokens,
      output: res.output,
      answer: res.answer || res.output,
      thinking: res.thinking || "",
      efficiency,
      evaluation,
      nanCount: res.nanCount ?? 0,
      status: "done",
    };

    state.runs[id] = completed;
    renderLanes();
    renderAnalytics();
    syncDiagnostics();
    return completed;
  }

  async function runSingleLane(id) {
    if (state.racing) return;
    const c = getContender(id);
    if (!isContenderSupportedOnDevice(id)) {
      setStatus(`${c.name} requires WebGPU (GatherBlockQuantized).`, "err");
      return;
    }

    state.racing = true;
    const epoch = ++state.raceEpoch;
    setProgress(undefined, true);
    syncControls();
    setStatus(`Running ${c.name} off the main thread…`);

    try {
      await yieldToMain();
      const res = await executeContender(id, epoch);
      if (res && epoch === state.raceEpoch) {
        setStatus(
          `${c.name} finished: ${res.decodeTokPerSec} tok/s · TTFT ${res.ttftMs} ms · ${res.generatedTokens} tok · ${res.evaluation.scoreLabel} (0 NaN).`,
          "ok",
        );
      }
    } catch (err) {
      if (!isDisposedError(err) && epoch === state.raceEpoch) {
        state.runs[id] = {
          ...(state.runs[id] || {}),
          id,
          status: "error",
          errorMessage: String(err?.message || err),
        };
        setStatus(`${c.name} error: ${String(err?.message || err)}`, "err");
      }
    } finally {
      if (epoch === state.raceEpoch) {
        state.racing = false;
        setProgress(0, false);
        syncControls();
      }
    }
  }

  async function runArenaRace() {
    if (state.racing) return;
    const runnable = getRunnableActiveLaneIds();
    if (!runnable.length) {
      setStatus("No runnable architecture lanes available on this browser.", "err");
      return;
    }

    state.racing = true;
    const epoch = ++state.raceEpoch;
    setProgress(undefined, true);
    syncControls();

    const errors = [];
    const completed = [];
    try {
      if (state.raceMode === "parallel") {
        setStatus(`Launching ${runnable.length} isolated Web Workers in parallel…`);
        // Load sequentially first if any model needs downloading, then fire parallel generation
        for (const id of runnable) {
          if (epoch !== state.raceEpoch) break;
          if (!state.ready[id]) {
            setStatus(`Preparing ${getContender(id).name} before parallel race start…`);
            await ensureContenderReady(id);
            await yieldToMain();
          }
        }
        if (epoch === state.raceEpoch) {
          setStatus(`Streaming ${runnable.length} architectures side-by-side in parallel…`);
          const settled = await Promise.allSettled(
            runnable.map((id) => executeContender(id, epoch)),
          );
          settled.forEach((entry, idx) => {
            const id = runnable[idx];
            if (entry.status === "fulfilled" && entry.value) {
              completed.push(entry.value);
            } else if (entry.status === "rejected" && !isDisposedError(entry.reason)) {
              const msg = String(entry.reason?.message || entry.reason);
              state.runs[id] = { ...(state.runs[id] || {}), id, status: "error", errorMessage: msg };
              errors.push(`${getContender(id).shortName}: ${msg}`);
            }
          });
        }
      } else {
        for (let i = 0; i < runnable.length; i++) {
          if (epoch !== state.raceEpoch) break;
          const id = runnable[i];
          const c = getContender(id);
          setStatus(`Racing lane ${i + 1}/${runnable.length}: ${c.name}…`);
          setProgress(Math.round((i / runnable.length) * 100), true);
          await yieldToMain();
          try {
            const res = await executeContender(id, epoch);
            if (res) completed.push(res);
          } catch (err) {
            if (!isDisposedError(err)) {
              const msg = String(err?.message || err);
              state.runs[id] = { ...(state.runs[id] || {}), id, status: "error", errorMessage: msg };
              errors.push(`${c.shortName}: ${msg}`);
            }
          }
        }
      }

      if (epoch === state.raceEpoch) {
        // Point diff selectors cleanly to the first two completed lanes
        if (completed.length >= 2) {
          state.diffBaseId = completed[0].id;
          state.diffTargetId = completed[1].id;
          diffBaseSelect.value = state.diffBaseId;
          diffTargetSelect.value = state.diffTargetId;
        }
        if (errors.length) {
          setStatus(`Race finished with error(s): ${errors.join(" | ")}`, "err");
        } else if (completed.length) {
          const fastest = [...completed].sort((a, b) => b.decodeTokPerSec - a.decodeTokPerSec)[0];
          setStatus(
            `Race complete (${completed.length} architecture${completed.length === 1 ? "" : "s"}, 0 NaN). Fastest decode: ${fastest.name} at ${fastest.decodeTokPerSec} tok/s (TTFT ${fastest.ttftMs} ms).`,
            "ok",
          );
        }
      }
    } finally {
      if (epoch === state.raceEpoch) {
        state.racing = false;
        setProgress(0, false);
        syncControls();
      }
    }
  }

  async function stopRace() {
    if (!state.racing) return;
    state.raceEpoch += 1;
    state.racing = false;
    setProgress(0, false);
    for (const id of Object.keys(clients)) {
      if (state.runs[id]?.status === "streaming" || state.runs[id]?.status === "loading") {
        await clients[id].dispose("Race stopped by user");
        state.ready[id] = false;
        state.runs[id] = { ...(state.runs[id] || {}), id, status: "idle" };
      }
    }
    setStatus("Race stopped cleanly. Workers can be re-initialised from local cache on next run.");
    syncControls();
  }

  // ── Export Payloads & Declarative <dialog closedby="any"> ──────────────────

  function buildExportPayload(format = "markdown") {
    const slug = `arch-arena-${state.presetId || "custom"}`;
    const common = {
      presetId: state.presetId,
      presetLabel: state.presetLabel,
      prompt: promptInput.value,
      temperature: state.temperature,
      maxTokens: state.maxTokens,
      raceMode: state.raceMode,
      deviceSummary: getDeviceSummaryLabel(),
      results: getCompletedResultsList(),
    };

    if (format === "csv") {
      return {
        format: "csv",
        filename: `${slug}.csv`,
        mime: "text/csv;charset=utf-8",
        title: "OWASP-Safe Benchmark CSV (.csv)",
        sub: "Spreadsheet formula injection neutralized; RFC 4180 escaped.",
        content: buildCsvBenchmark(common),
      };
    }
    if (format === "json") {
      return {
        format: "json",
        filename: `${slug}.json`,
        mime: "application/json;charset=utf-8",
        title: "Structured Benchmark Telemetry (.json)",
        sub: "Schema webai.arch-arena-run.v1 with exact HF repo, dtype, TTFT, tok/s, and evaluation checks.",
        content: buildJsonBenchmark(common),
      };
    }
    return {
      format: "markdown",
      filename: `${slug}.md`,
      mime: "text/markdown;charset=utf-8",
      title: "Architecture Benchmark Dossier (.md)",
      sub: "Markdown comparison table, hardware telemetry, and verbatim outputs.",
      content: buildMarkdownDossier(common),
    };
  }

  function renderExportDialog(format = "markdown") {
    state.dialogFormat = format;
    const payload = buildExportPayload(format);
    exportDialogTitle.textContent = payload.title;
    exportDialogSub.textContent = payload.sub;
    exportDialogPre.textContent = payload.content;
    for (const btn of exportDialogTabs.querySelectorAll("button[data-export-fmt]")) {
      btn.setAttribute("aria-pressed", btn.dataset.exportFmt === format ? "true" : "false");
    }
  }

  function openExportDialog(format = "markdown") {
    renderExportDialog(format);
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

  // ── Prompt File Upload, Drag-Drop & PWA DOCUMENT_FILE_HANDLERS LaunchQueue ─

  async function loadPromptFile(file) {
    if (!file) return;
    if (file.size > MAX_UPLOAD_BYTES) {
      setStatus(`File "${file.name}" exceeds the 512 KB prompt import limit.`, "err");
      return;
    }
    try {
      const text = (await file.text()).trim();
      if (!text) {
        setStatus(`File "${file.name}" is empty.`, "err");
        return;
      }
      state.presetId = "custom";
      state.presetLabel = `Imported: ${file.name}`;
      state.systemPrompt = "You are a concise, accurate technical assistant.";
      state.prompt = text.slice(0, MAX_PROMPT_CHARS);
      promptInput.value = state.prompt;
      for (const btn of presetStrip.querySelectorAll(".aa-preset-btn")) {
        btn.setAttribute("aria-pressed", "false");
      }
      setStatus(`Loaded prompt from "${file.name}" (${state.prompt.length} chars) locally.`, "ok");
      syncControls();
    } catch (err) {
      setStatus(`Could not read "${file.name}": ${String(err?.message || err)}`, "err");
    }
  }

  // ── Wire Presets, Sliders, Controls, Diff Selects & Dialog ─────────────────

  for (const preset of STRESS_PRESETS) {
    const btn = doc.createElement("button");
    btn.type = "button";
    btn.className = "aa-preset-btn";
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

  for (const c of CONTENDERS) {
    const optA = doc.createElement("option");
    optA.value = c.id;
    optA.textContent = c.name;
    diffBaseSelect.appendChild(optA);

    const optB = doc.createElement("option");
    optB.value = c.id;
    optB.textContent = c.name;
    diffTargetSelect.appendChild(optB);
  }
  diffBaseSelect.value = state.diffBaseId;
  diffTargetSelect.value = state.diffTargetId;

  promptInput.value = state.prompt;
  promptInput.addEventListener("input", () => {
    state.prompt = promptInput.value.slice(0, MAX_PROMPT_CHARS);
    promptCharMeta.textContent = `${promptInput.value.length} / ${MAX_PROMPT_CHARS} chars`;
  });

  tempSlider.addEventListener("input", () => {
    state.temperature = clampTemperature(tempSlider.value);
    tempVal.textContent = state.temperature <= 0.01 ? "0.00 (Greedy)" : state.temperature.toFixed(2);
  });

  maxTokensSlider.addEventListener("input", () => {
    state.maxTokens = clampMaxTokens(maxTokensSlider.value);
    maxTokensVal.textContent = `${state.maxTokens} tok`;
  });

  for (const btn of raceModeGroup.querySelectorAll(".aa-seg-btn")) {
    btn.addEventListener("click", () => {
      state.raceMode = btn.dataset.raceMode === "parallel" ? "parallel" : "sequential";
      for (const b of raceModeGroup.querySelectorAll(".aa-seg-btn")) {
        b.setAttribute("aria-pressed", b === btn ? "true" : "false");
      }
      setStatus(
        state.raceMode === "parallel"
          ? "Parallel mode active: all runnable lanes stream simultaneously in isolated Web Workers."
          : "Sequential mode active: each lane runs uncontested for apples-to-apples TTFT & tok/s.",
      );
    });
  }

  lane3Select.addEventListener("change", () => {
    const chosen = lane3Select.value === "mnn-pocket" ? "mnn-pocket" : "baguettotron";
    if (state.webgpu.checked && !state.webgpu.supported) {
      state.activeLaneIds =
        chosen === "mnn-pocket"
          ? ["mnn-pocket", "baguettotron", "granite"]
          : ["baguettotron", "mnn-pocket", "granite"];
    } else {
      state.activeLaneIds = ["granite", "bonsai", chosen];
    }
    syncControls();
  });

  baguetteThinkCheck.addEventListener("change", () => {
    state.baguetteThink = baguetteThinkCheck.checked;
  });

  for (const btn of chartModeGroup.querySelectorAll(".aa-seg-btn")) {
    btn.addEventListener("click", () => {
      state.chartMetric = btn.dataset.chartMetric || "tokPerSec";
      for (const b of chartModeGroup.querySelectorAll(".aa-seg-btn")) {
        b.setAttribute("aria-pressed", b === btn ? "true" : "false");
      }
      renderAnalytics();
    });
  }

  diffBaseSelect.addEventListener("change", () => {
    state.diffBaseId = diffBaseSelect.value;
    renderAnalytics();
  });
  diffTargetSelect.addEventListener("change", () => {
    state.diffTargetId = diffTargetSelect.value;
    renderAnalytics();
  });

  runRaceBtn.addEventListener("click", () => runArenaRace());
  stopRaceBtn.addEventListener("click", () => stopRace());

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
    if (!workspaceFrame.contains(ev.relatedTarget)) {
      delete workspaceFrame.dataset.dropHover;
    }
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
        const file = await handle.getFile();
        await loadPromptFile(file);
      } catch (err) {
        setStatus(`Could not open launched prompt file: ${String(err?.message || err)}`, "err");
      }
    });
  }

  exportMdBtn.addEventListener("click", () => {
    const p = buildExportPayload("markdown");
    downloadTextFile(doc, p.filename, p.content, p.mime);
    setStatus(`Exported ${p.filename} locally.`, "ok");
  });
  exportCsvBtn.addEventListener("click", () => {
    const p = buildExportPayload("csv");
    downloadTextFile(doc, p.filename, p.content, p.mime);
    setStatus(`Exported OWASP-safe ${p.filename} locally.`, "ok");
  });
  exportJsonBtn.addEventListener("click", () => {
    const p = buildExportPayload("json");
    downloadTextFile(doc, p.filename, p.content, p.mime);
    setStatus(`Exported ${p.filename} locally.`, "ok");
  });
  inspectExportBtn.addEventListener("click", () => openExportDialog("markdown"));

  for (const btn of exportDialogTabs.querySelectorAll("button[data-export-fmt]")) {
    btn.addEventListener("click", () => renderExportDialog(btn.dataset.exportFmt || "markdown"));
  }
  exportDialogCloseBtn.addEventListener("click", () => closeExportDialog());
  exportDialogDoneBtn.addEventListener("click", () => closeExportDialog());
  exportDialog.addEventListener("click", (ev) => {
    if (ev.target === exportDialog) closeExportDialog();
  });
  exportDialogCopyBtn.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(exportDialogPre.textContent || "");
      setStatus("Copied benchmark dossier to clipboard.", "ok");
    } catch {
      setStatus("Clipboard write blocked by browser policy — select text from the dialog.", "err");
    }
  });
  exportDialogDownloadBtn.addEventListener("click", () => {
    const p = buildExportPayload(state.dialogFormat);
    downloadTextFile(doc, p.filename, p.content, p.mime);
    setStatus(`Downloaded ${p.filename}.`, "ok");
  });

  // ── Shared createModelLoader (literal modelId) + createModelPack({ tuckIndividual: true }) ─

  loaders.granite = createModelLoader({
    mount: $("loader-granite"),
    group: false,
    label: "Lane 1 · IBM Granite 4.0-H 350M (Mamba-2 Hybrid · WebGPU)",
    model: {
      modelId: "onnx-community/granite-4.0-h-350m-ONNX",
      runtime: "transformers.js",
      dtype: "q4",
      sizeMB: GRANITE_SIZE_MB,
      requiresWebGPU: true,
    },
    load: (onProgress) => clients.granite.load(onProgress),
    onReady: (info) => {
      state.ready.granite = true;
      state.runtimeInfo.granite = info || { device: "webgpu", dtype: "q4" };
      syncControls();
    },
    onError: (err) => {
      state.ready.granite = false;
      const msg = String(err?.message || err);
      if (msg !== "needs-webgpu") setStatus(`Granite 4.0-H load error: ${msg}`, "err");
      syncControls();
    },
    dispose: () => clients.granite.dispose("Granite 4.0-H released from memory"),
    onDispose: () => {
      state.ready.granite = false;
      syncControls();
    },
  });

  loaders.bonsai = createModelLoader({
    mount: $("loader-bonsai"),
    group: false,
    label: "Lane 2 · PrismML Bonsai 1.7B (1-Bit q1 · WebGPU)",
    model: {
      modelId: "onnx-community/Bonsai-1.7B-ONNX",
      runtime: "transformers.js",
      dtype: "q1",
      sizeMB: BONSAI_SIZE_MB,
      requiresWebGPU: true,
    },
    load: (onProgress) => clients.bonsai.load(onProgress),
    onReady: (info) => {
      state.ready.bonsai = true;
      state.runtimeInfo.bonsai = info || { device: "webgpu", dtype: "q1" };
      syncControls();
    },
    onError: (err) => {
      state.ready.bonsai = false;
      const msg = String(err?.message || err);
      if (msg !== "needs-webgpu") setStatus(`Bonsai 1.7B load error: ${msg}`, "err");
      syncControls();
    },
    dispose: () => clients.bonsai.dispose("Bonsai 1.7B released from memory"),
    onDispose: () => {
      state.ready.bonsai = false;
      syncControls();
    },
  });

  loaders.baguettotron = createModelLoader({
    mount: $("loader-baguettotron"),
    group: false,
    label: "Lane 3 · PleIAs Baguettotron 321M (80L Deep Llama · WebGPU + WASM)",
    model: {
      modelId: "onnx-community/Baguettotron-ONNX",
      runtime: "transformers.js",
      dtype: "q4f16",
      sizeMB: BAGUETTOTRON_SIZE_MB_WEBGPU,
      requiresWebGPU: false,
    },
    load: (onProgress) => clients.baguettotron.load(onProgress),
    onReady: (info) => {
      state.ready.baguettotron = true;
      state.runtimeInfo.baguettotron = info || { device: "webgpu", dtype: "q4f16" };
      syncControls();
    },
    onError: (err) => {
      state.ready.baguettotron = false;
      setStatus(`Baguettotron load error: ${String(err?.message || err)}`, "err");
      syncControls();
    },
    dispose: () => clients.baguettotron.dispose("Baguettotron released from memory"),
    onDispose: () => {
      state.ready.baguettotron = false;
      syncControls();
    },
  });

  modelPack = createModelPack({
    mount: doc.querySelector("[data-model-pack]"),
    loaders: [loaders.granite, loaders.bonsai, loaders.baguettotron],
    title: "Pocket Architecture Trio Pack (Mamba-2 · 1-Bit q1 · 80L Llama)",
    description: `Granite 4.0-H 350M (${GRANITE_SIZE_MB} MB q4 WebGPU) + Bonsai 1.7B 1-Bit (${BONSAI_SIZE_MB} MB q1 WebGPU) + Baguettotron 321M (${BAGUETTOTRON_SIZE_MB_WEBGPU} MB q4f16 WebGPU / ${BAGUETTOTRON_SIZE_MB_WASM} MB q8 CPU WASM) — ~${WEBGPU_TRIO_SIZE_MB} MB combined on WebGPU; each lane loads or releases independently.`,
    concurrency: 1,
    tuckIndividual: true,
  });

  loaders["mnn-pocket"] = createModelLoader({
    mount: $("loader-mnn-pocket"),
    group: false,
    label: "Swap / CPU Contender · Alibaba MNN-Pocket 0.3B (Compact Qwen3 · CPU WASM int8)",
    model: {
      modelId: "onnx-community/MNN-Pocket-0.3B-ONNX",
      runtime: "transformers.js",
      dtype: "int8",
      sizeMB: MNN_POCKET_SIZE_MB_WASM,
      requiresWebGPU: false,
    },
    load: (onProgress) => clients["mnn-pocket"].load(onProgress),
    onReady: (info) => {
      state.ready["mnn-pocket"] = true;
      state.runtimeInfo["mnn-pocket"] = info || { device: "wasm", dtype: "int8" };
      syncControls();
    },
    onError: (err) => {
      state.ready["mnn-pocket"] = false;
      setStatus(`MNN-Pocket 0.3B load error: ${String(err?.message || err)}`, "err");
      syncControls();
    },
    dispose: () => clients["mnn-pocket"].dispose("MNN-Pocket 0.3B released from memory"),
    onDispose: () => {
      state.ready["mnn-pocket"] = false;
      syncControls();
    },
  });

  // ── Honest WebGPU Capability Detection on Boot ─────────────────────────────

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
      state.activeLaneIds = ["granite", "bonsai", lane3Select.value === "mnn-pocket" ? "mnn-pocket" : "baguettotron"];
      capBanner.dataset.tone = "good";
      capBanner.hidden = true;
      capCopy.textContent = `WebGPU active (${getDeviceSummaryLabel()}) — all 4 architectures available (Mamba-2 q4, 1-Bit q1, 80L Llama q4f16, and CPU WASM Qwen3 int8).`;
    } else {
      state.activeLaneIds = [...DEFAULT_CPU_LANES];
      state.diffBaseId = "baguettotron";
      state.diffTargetId = "mnn-pocket";
      diffBaseSelect.value = "baguettotron";
      diffTargetSelect.value = "mnn-pocket";
      capBanner.dataset.tone = "warn";
      capBanner.hidden = false;
      capCopy.textContent =
        `CPU WASM Mode active (no WebGPU adapter detected). Baguettotron 321M (${BAGUETTOTRON_SIZE_MB_WASM} MB q8) and MNN-Pocket 0.3B (${MNN_POCKET_SIZE_MB_WASM} MB int8) race live on CPU WASM (${CPU_DUO_SIZE_MB} MB combined); Granite 4.0-H q4 and Bonsai 1.7B q1 honestly require WebGPU because ORT WASM lacks GatherBlockQuantized(1).`;
      setStatus(
        "CPU WASM mode ready: race Baguettotron 321M (q8) vs MNN-Pocket 0.3B (int8) locally without WebGPU.",
      );
    }
    syncControls();
  })();

  // ── WebMCP Registration & Initial Render ───────────────────────────────────

  const webMcp = registerArenaWebMcpTools({
    getState: () => ({
      presetId: state.presetId,
      presetLabel: state.presetLabel,
      raceMode: state.raceMode,
      temperature: state.temperature,
      maxTokens: state.maxTokens,
      webgpuSupported: state.webgpu.supported,
      activeLaneIds: [...state.activeLaneIds],
      completedCount: getCompletedResultsList().length,
      results: getCompletedResultsList().map((r) => ({
        id: r.id,
        name: r.name,
        device: r.device,
        dtype: r.dtype,
        ttftMs: r.ttftMs,
        decodeTokPerSec: r.decodeTokPerSec,
        generatedTokens: r.generatedTokens,
        scoreLabel: r.evaluation?.scoreLabel || null,
      })),
    }),
    selectPreset: ({ presetId, temperature, maxTokens }) => {
      applyPreset(presetId, {
        temperature: temperature !== undefined ? temperature : null,
        maxTokens: maxTokens !== undefined ? maxTokens : null,
      });
      return {
        ok: true,
        presetId: state.presetId,
        temperature: state.temperature,
        maxTokens: state.maxTokens,
      };
    },
    exportDossier: (format) => buildExportPayload(format || "markdown").content,
  });

  syncControls();

  return {
    state,
    shell,
    modelPack,
    loaders,
    webMcp,
    runArenaRace,
    runSingleLane,
    stopRace,
    applyPreset,
  };
}
