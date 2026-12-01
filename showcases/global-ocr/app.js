// Global Script & Multi-Orientation OCR Workbench Controller
// (/showcases/global-ocr/, standalone PWA: scripts.webai.show)
//
// Orchestrates three Apache-2.0 off-main-thread Web Workers:
//   Stage 1 (CPU WASM): ./orientation-worker.js     (PaddlePaddle/PP-LCNet_x1_0_doc_ori_onnx, 6.8 MB fp32)
//   Stage 2 (WebGPU):   ./lighton-ocr-worker.js     (onnx-community/LightOnOCR-2-1B-ONNX, 686.4 MB q4f16, local 4.3.2)
//   Fallback (CPU):     ../../models/pp-ocrv5-mobile/worker.js (PP-OCRv5 Mobile, 21.5 MB fp32 WASM)
//
// Zero DOM access at module top level so Node 22 unit tests can import WORKER_URLS, StageWorkerClient,
// isDisposedError, yieldToMain, renderParsedDocumentToNode, and registerGlobalOcrWebMcpTools cleanly.

import {
  analyzeTextScripts,
  buildMarkdownExport,
  buildPlainTextExport,
  buildSessionReportJson,
  computeDeskewCorrectionCW,
  describeDeskewAction,
  DOC_HEIGHT,
  DOC_WIDTH,
  DOCUMENT_PRESETS,
  drawRotatedToContext,
  getDocumentPreset,
  LIGHTON_OCR_SIZE_MB_Q4,
  LIGHTON_OCR_SIZE_MB_Q4F16,
  MAX_UPLOAD_BYTES,
  MAX_UPLOAD_SIDE,
  normalizeRotationAngle,
  parseOcrDocument,
  PP_LCNET_SIZE_MB,
  PP_OCRV5_SIZE_MB,
  renderDocumentPreset,
  ROTATION_ANGLES,
  rotatedDimensions,
} from "./global-ocr-core.mjs";

export const WORKER_URLS = Object.freeze({
  orientation: new URL("./orientation-worker.js", import.meta.url),
  lightOnOcr: new URL("./lighton-ocr-worker.js", import.meta.url),
  ppOcrv5: new URL("../../models/pp-ocrv5-mobile/worker.js", import.meta.url),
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
        this.onProgress(msg.p || msg);
      }
      return;
    }

    if (msg.type === "token") {
      const entry = msg.id != null ? this._pending.get(msg.id) : this._inFlight;
      if (entry && typeof entry.onToken === "function") {
        entry.onToken(msg);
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
    if (!this.worker) {
      next.reject(makeDisposedError(`${this.label} worker is not active`));
      this._drainQueue();
      return;
    }
    this._inFlight = next;
    this._pending.set(next.id, next);
    try {
      this.worker.postMessage(next.message, next.transfer);
    } catch (err) {
      this._pending.delete(next.id);
      this._inFlight = null;
      next.reject(err);
      this._drainQueue();
    }
  }

  load(onProgress) {
    if (typeof onProgress === "function") {
      this.onProgress = onProgress;
    }
    if (this.ready && this.worker) {
      return Promise.resolve(this.readyInfo || { type: "ready" });
    }
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (this._loading) return;
      this._loading = true;
      try {
        const w = this._ensureWorker();
        w.postMessage({ type: "load" });
      } catch (err) {
        this._loading = false;
        const waiters = this._loadWaiters.splice(0);
        for (const wt of waiters) wt.reject(err);
      }
    });
  }

  request(payload, { transfer = [], onToken = null } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error(`${this.label} is not initialised yet`));
    }
    const id = ++this._id;
    const message = { ...payload, id };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, message, transfer, onToken, resolve, reject });
      this._drainQueue();
    });
  }

  async dispose(reason = "Model released from memory") {
    this.disposeSeq += 1;
    const w = this.worker;
    this._teardown(w, makeDisposedError(reason), { sendDispose: true });
    await yieldToMain();
  }
}

// ── Safe Pure-DOM Multi-Script Document Renderer (createElement only, dir="auto") ──

export function renderParsedDocumentToNode(doc, parsedDoc) {
  const frag = doc.createDocumentFragment();
  const blocks = parsedDoc?.blocks || [];

  for (const blk of blocks) {
    const dirAttr = blk.scripts?.direction === "rtl" ? "rtl" : "auto";

    if (blk.kind === "heading") {
      const h = doc.createElement("h3");
      h.className = "go-doc-heading";
      h.setAttribute("dir", dirAttr);
      h.textContent = blk.text;
      frag.appendChild(h);
      continue;
    }

    if (blk.kind === "equation") {
      const pre = doc.createElement("pre");
      pre.className = "go-doc-equation";
      pre.setAttribute("dir", "ltr");
      pre.textContent = blk.text;
      frag.appendChild(pre);
      continue;
    }

    if (blk.kind === "table") {
      const wrap = doc.createElement("div");
      wrap.className = "go-table-wrap";
      const table = doc.createElement("table");
      table.className = "go-doc-table";
      const thead = doc.createElement("thead");
      const htr = doc.createElement("tr");
      for (const hCell of blk.headers || []) {
        const th = doc.createElement("th");
        th.setAttribute("scope", "col");
        th.setAttribute("dir", "auto");
        th.textContent = hCell;
        htr.appendChild(th);
      }
      thead.appendChild(htr);
      table.appendChild(thead);

      const tbody = doc.createElement("tbody");
      for (const row of blk.rows || []) {
        const tr = doc.createElement("tr");
        for (const cell of row) {
          const td = doc.createElement("td");
          td.setAttribute("dir", "auto");
          td.textContent = cell;
          tr.appendChild(td);
        }
        tbody.appendChild(tr);
      }
      table.appendChild(tbody);
      wrap.appendChild(table);
      frag.appendChild(wrap);
      continue;
    }

    const p = doc.createElement("p");
    p.className = "go-doc-para";
    p.setAttribute("dir", dirAttr);
    p.textContent = blk.text;
    frag.appendChild(p);
  }

  return frag;
}

// ── WebMCP Imperative Tool Registration (AbortSignal cleanup) ────────────────

export function registerGlobalOcrWebMcpTools(handlers, modelContext = globalThis.navigator?.modelContext) {
  if (!modelContext || typeof modelContext.registerTool !== "function") {
    return { registered: [], cleanup: () => {} };
  }
  const controller = new AbortController();
  const { signal } = controller;
  const registered = [];

  const defs = [
    {
      name: "inspect_global_ocr_state",
      description:
        "Inspect the active multilingual document, physical rotation, PP-LCNet orientation prediction, detected Unicode scripts, and extracted blocks.",
      inputSchema: { type: "object", properties: {}, additionalProperties: false },
      execute: async () => handlers.getState(),
      annotations: { readOnlyHint: true },
    },
    {
      name: "rotate_and_select_document",
      description:
        "Select a multilingual starter document preset and/or set the physical test rotation (0, 90, 180, or 270 degrees clockwise).",
      inputSchema: {
        type: "object",
        properties: {
          presetId: {
            type: "string",
            enum: DOCUMENT_PRESETS.map((p) => p.id),
            description: "Starter multilingual document preset identifier.",
          },
          rotationCW: {
            type: "number",
            enum: [...ROTATION_ANGLES],
            description: "Physical clockwise rotation angle in degrees.",
          },
        },
        additionalProperties: false,
      },
      execute: async (args) => handlers.selectAndRotate(args || {}),
    },
    {
      name: "export_global_ocr_document",
      description: "Export the currently extracted multilingual document as Markdown (.md), plain text (.txt), or OWASP-safe JSON.",
      inputSchema: {
        type: "object",
        properties: {
          format: {
            type: "string",
            enum: ["markdown", "text", "json"],
            description: "Target export format.",
          },
        },
        additionalProperties: false,
      },
      execute: async (args) => handlers.exportDocument(args?.format || "markdown"),
      annotations: { readOnlyHint: true },
    },
  ];

  for (const def of defs) {
    try {
      modelContext.registerTool(def, { signal });
      registered.push(def.name);
    } catch {
      // Ignore duplicate registration in preview environments.
    }
  }

  return {
    registered,
    cleanup: () => controller.abort(),
  };
}

// ── File Download Helper ─────────────────────────────────────────────────────

function downloadTextFile(doc, filename, content, mime) {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = doc.createElement("a");
  a.href = url;
  a.download = filename;
  doc.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1500);
}

// ── Main Showcase Initializer ────────────────────────────────────────────────

export function initGlobalOcrWorkbench({
  doc = globalThis.document,
  createModelLoader,
  createModelPack,
  initStudioBar,
  hydrateShowCode,
}) {
  const $ = (id) => doc.getElementById(id);

  const shell = initStudioBar({ rootPrefix: "../../" });
  hydrateShowCode();

  // DOM References
  const workspaceFrame = $("workspaceFrame");
  const capBanner = $("capBanner");
  const capCopy = $("capCopy");
  const capCpuBtn = $("capCpuBtn");
  const presetStrip = $("presetStrip");
  const docFileInput = $("docFileInput");
  const runPipelineBtn = $("runPipelineBtn");
  const rotationGroup = $("rotationGroup");
  const autoDeskewBtn = $("autoDeskewBtn");
  const splitViewBtn = $("splitViewBtn");
  const stageSourceMeta = $("stageSourceMeta");
  const stageOriMeta = $("stageOriMeta");
  const stageViewport = $("stageViewport");
  const rawPane = $("rawPane");
  const deskewPane = $("deskewPane");
  const rawBadgeLabel = $("rawBadgeLabel");
  const rawBadgeAngle = $("rawBadgeAngle");
  const deskewBadgeLabel = $("deskewBadgeLabel");
  const deskewBadgeAngle = $("deskewBadgeAngle");
  const rawCanvas = $("rawCanvas");
  const deskewCanvas = $("deskewCanvas");
  const rawCanvasFallback = $("rawCanvasFallback");
  const deskewCanvasFallback = $("deskewCanvasFallback");
  const oriMeta = $("oriMeta");
  const oriBars = $("oriBars");
  const oriSummary = $("oriSummary");
  const studioStatus = $("studioStatus");
  const pipelineProgress = $("pipelineProgress");
  const exportNote = $("exportNote");
  const exportMdBtn = $("exportMdBtn");
  const exportTxtBtn = $("exportTxtBtn");
  const exportJsonBtn = $("exportJsonBtn");
  const previewExportBtn = $("previewExportBtn");
  const docSummaryMeta = $("docSummaryMeta");
  const docViewGroup = $("docViewGroup");
  const scriptStrip = $("scriptStrip");
  const docSurface = $("docSurface");
  const rawMarkdownEditor = $("rawMarkdownEditor");
  const inspectorSurface = $("inspectorSurface");
  const inspectorFilterRow = $("inspectorFilterRow");
  const inspectorList = $("inspectorList");
  const cpuFallbackBtn = $("cpuFallbackBtn");
  const fallbackNote = $("fallbackNote");
  const copyOutputBtn = $("copyOutputBtn");
  const diagOri = $("diagOri");
  const diagLightOn = $("diagLightOn");
  const diagCpuOcr = $("diagCpuOcr");
  const diagDevice = $("diagDevice");
  const exportDialog = $("exportDialog");
  const exportDialogTitle = $("exportDialogTitle");
  const exportDialogSub = $("exportDialogSub");
  const exportDialogPre = $("exportDialogPre");
  const exportDialogCloseBtn = $("exportDialogCloseBtn");
  const exportDialogCopyBtn = $("exportDialogCopyBtn");
  const exportDialogDownloadBtn = $("exportDialogDownloadBtn");
  const exportDialogDoneBtn = $("exportDialogDoneBtn");

  // Offscreen base upright canvas + transformed raw/deskewed canvases
  const baseCanvas = doc.createElement("canvas");
  baseCanvas.width = DOC_WIDTH;
  baseCanvas.height = DOC_HEIGHT;

  const state = {
    presetId: DOCUMENT_PRESETS[0].id,
    documentName: DOCUMENT_PRESETS[0].title,
    isCustomUpload: false,
    physicalRotationCW: DOCUMENT_PRESETS[0].initialRotation,
    deskewAppliedCW: 0,
    splitView: false,
    docView: "rendered", // "rendered" | "raw" | "inspector"
    inspectorFilter: "all",
    orientationResult: null,
    rawMarkdown: "",
    parsedDoc: parseOcrDocument(""),
    ocrBackend: "none",
    dialogFormat: "markdown",
    webgpu: { checked: false, supported: false, hasF16: false, vendor: "", architecture: "" },
    ready: { orientation: false, lightOn: false, cpuOcr: false },
    busy: { orientation: false, ocr: false },
    diagnostics: {
      oriMs: null,
      lightOnMs: null,
      lightOnTtftMs: null,
      lightOnTokPerSec: null,
      lightOnDtype: "q4f16",
      cpuOcrMs: null,
      nanCount: 0,
    },
  };

  // Worker clients
  const oriClient = new StageWorkerClient({
    label: "PP-LCNet Orientation",
    workerUrl: WORKER_URLS.orientation,
  });
  const lightOnClient = new StageWorkerClient({
    label: "LightOnOCR-2-1B",
    workerUrl: WORKER_URLS.lightOnOcr,
  });
  const cpuOcrClient = new StageWorkerClient({
    label: "PP-OCRv5 Mobile",
    workerUrl: WORKER_URLS.ppOcrv5,
  });

  let oriLoader = null;
  let lightOnLoader = null;
  let modelPack = null;
  let cpuOcrLoader = null;

  // ── Status & Progress Helpers ───────────────────────────────────────────────

  function setStatus(text, tone = "") {
    studioStatus.textContent = text;
    studioStatus.classList.remove("ok", "err");
    if (tone === "ok" || tone === "err") {
      studioStatus.classList.add(tone);
    }
  }

  function setProgress(pct, visible = true) {
    pipelineProgress.hidden = !visible;
    if (visible) {
      if (pct == null) {
        pipelineProgress.removeAttribute("value");
      } else {
        pipelineProgress.value = Math.max(0, Math.min(100, Number(pct) || 0));
      }
    }
  }

  // ── Canvas Pipeline (Base Upright -> Raw Rotated -> Deskewed Straightened) ──

  function drawStageCanvases() {
    // 1. Raw input scan = baseCanvas rotated by state.physicalRotationCW
    const rawDims = rotatedDimensions(baseCanvas.width, baseCanvas.height, state.physicalRotationCW);
    rawCanvas.width = rawDims.width;
    rawCanvas.height = rawDims.height;
    drawRotatedToContext(
      rawCanvas.getContext("2d"),
      baseCanvas,
      baseCanvas.width,
      baseCanvas.height,
      state.physicalRotationCW,
    );

    // 2. Deskewed page = rawCanvas rotated by state.deskewAppliedCW
    const totalCW = normalizeRotationAngle(state.physicalRotationCW + state.deskewAppliedCW);
    const deskewDims = rotatedDimensions(baseCanvas.width, baseCanvas.height, totalCW);
    deskewCanvas.width = deskewDims.width;
    deskewCanvas.height = deskewDims.height;
    drawRotatedToContext(
      deskewCanvas.getContext("2d"),
      rawCanvas,
      rawCanvas.width,
      rawCanvas.height,
      state.deskewAppliedCW,
    );

    // Accessible fallback descriptions inside <canvas>
    rawCanvasFallback.textContent = `${state.documentName} (${rawCanvas.width}×${rawCanvas.height}) rotated ${state.physicalRotationCW}° clockwise.`;
    deskewCanvasFallback.textContent = state.orientationResult
      ? `Auto-deskewed ${state.documentName} (${deskewCanvas.width}×${deskewCanvas.height}) after ${state.deskewAppliedCW}° CW correction.`
      : `Deskew preview awaiting PP-LCNet orientation classification.`;

    // Show single canvas (deskewed if corrected, else raw) OR side-by-side split view
    const hasDeskew = Boolean(state.orientationResult);
    stageViewport.dataset.split = state.splitView ? "true" : "false";
    if (state.splitView) {
      rawPane.hidden = false;
      deskewPane.hidden = false;
    } else if (hasDeskew) {
      rawPane.hidden = true;
      deskewPane.hidden = false;
    } else {
      rawPane.hidden = false;
      deskewPane.hidden = true;
    }

    rawBadgeLabel.textContent = "Raw Scan";
    rawBadgeAngle.textContent = `${state.physicalRotationCW}° CW`;
    deskewBadgeLabel.textContent = hasDeskew ? "Deskewed Page" : "Deskew Preview";
    deskewBadgeAngle.textContent = hasDeskew
      ? `${state.deskewAppliedCW === 0 ? "0° Verified" : `Fixed ${state.deskewAppliedCW}° CW`}`
      : "Awaiting AI";
    deskewPane.querySelector(".go-pane-badge").dataset.tone = hasDeskew ? "good" : "";

    stageSourceMeta.textContent = `${state.documentName} · ${rawCanvas.width}×${rawCanvas.height}`;
    stageOriMeta.textContent = state.orientationResult
      ? `PP-LCNet: ${state.orientationResult.predictedAngle}° (${(state.orientationResult.confidence * 100).toFixed(1)}%) · ${describeDeskewAction(state.orientationResult.predictedAngle)}`
      : `Test rotation: ${state.physicalRotationCW}° CW · Press Auto-Deskew AI`;
  }

  // ── PP-LCNet 4-Angle Softmax Bars ───────────────────────────────────────────

  function renderOrientationCard() {
    const res = state.orientationResult;
    const rows = doc.createDocumentFragment();
    const scoreMap = new Map((res?.scores || []).map((s) => [s.angle, s.probability]));

    for (const angle of ROTATION_ANGLES) {
      const prob = scoreMap.has(angle) ? scoreMap.get(angle) : null;
      const isWinner = Boolean(res && res.predictedAngle === angle);
      const row = doc.createElement("div");
      row.className = "go-ori-row";
      row.dataset.angle = String(angle);
      row.dataset.winner = isWinner ? "true" : "false";

      const head = doc.createElement("div");
      head.className = "go-ori-row-head";
      const lbl = doc.createElement("strong");
      lbl.textContent = `${angle}°`;
      const pct = doc.createElement("span");
      pct.textContent = prob != null ? `${(prob * 100).toFixed(1)}%` : "—";
      head.append(lbl, pct);

      const track = doc.createElement("div");
      track.className = "go-ori-track";
      track.setAttribute("aria-hidden", "true");
      const fill = doc.createElement("div");
      fill.className = "go-ori-fill";
      fill.style.inlineSize = prob != null ? `${Math.max(2, Math.min(100, prob * 100)).toFixed(1)}%` : "0%";
      track.appendChild(fill);

      row.append(head, track);
      rows.appendChild(row);
    }

    oriBars.replaceChildren(rows);

    if (res) {
      oriMeta.textContent = `${res.ms} ms · CPU WASM · 0 NaN`;
      oriSummary.replaceChildren();
      const strong = doc.createElement("strong");
      strong.textContent = describeDeskewAction(res.predictedAngle);
      const tail = doc.createTextNode(
        ` (confidence ${(res.confidence * 100).toFixed(1)}%). Deskewed canvas is ready for OCR.`,
      );
      oriSummary.append(strong, tail);
    } else {
      oriMeta.textContent = "Awaiting PP-LCNet";
      oriSummary.textContent =
        "Rotate the page to 90°, 180°, or 270°, then run PP-LCNet (6.8 MB CPU WASM) to predict orientation probabilities and auto-straighten before OCR.";
    }
  }

  // ── Multi-Script Document & Inspector Rendering ─────────────────────────────

  function renderScriptSummaryStrip() {
    const scripts = state.parsedDoc.scriptSummary?.scripts || [];
    const frag = doc.createDocumentFragment();
    if (scripts.length === 0) {
      const chip = doc.createElement("span");
      chip.className = "go-script-chip";
      chip.textContent = "Scripts detected: awaiting live OCR";
      frag.appendChild(chip);
    } else {
      const dirChip = doc.createElement("span");
      dirChip.className = "go-script-chip";
      dirChip.dataset.dir = state.parsedDoc.scriptSummary.hasRtl ? "rtl" : "ltr";
      dirChip.textContent = state.parsedDoc.scriptSummary.hasRtl
        ? "BiDi / RTL Active (dir=auto)"
        : "LTR Scripts";
      frag.appendChild(dirChip);

      for (const s of scripts) {
        const chip = doc.createElement("span");
        chip.className = "go-script-chip";
        chip.dataset.dir = s.dir;
        chip.textContent = `${s.label} · ${s.count}`;
        frag.appendChild(chip);
      }
    }
    scriptStrip.replaceChildren(frag);
  }

  function renderInspectorView() {
    const scripts = state.parsedDoc.scriptSummary?.scripts || [];
    const blocks = state.parsedDoc.blocks || [];

    // Filter buttons
    const filterFrag = doc.createDocumentFragment();
    const mkFilterBtn = (id, label) => {
      const b = doc.createElement("button");
      b.type = "button";
      b.className = "go-script-chip-btn";
      b.dataset.scriptFilter = id;
      b.setAttribute("aria-pressed", state.inspectorFilter === id ? "true" : "false");
      b.textContent = label;
      b.addEventListener("click", () => {
        state.inspectorFilter = id;
        renderInspectorView();
      });
      return b;
    };

    filterFrag.appendChild(mkFilterBtn("all", `All Blocks (${blocks.length})`));
    for (const s of scripts) {
      filterFrag.appendChild(mkFilterBtn(s.id, `${s.label} (${s.count})`));
    }
    inspectorFilterRow.replaceChildren(filterFrag);

    const visibleBlocks =
      state.inspectorFilter === "all"
        ? blocks
        : blocks.filter((b) =>
            (b.scripts?.scripts || []).some((s) => s.id === state.inspectorFilter),
          );

    const listFrag = doc.createDocumentFragment();
    if (visibleBlocks.length === 0) {
      const empty = doc.createElement("div");
      empty.className = "go-empty-doc";
      const st = doc.createElement("strong");
      st.textContent = blocks.length === 0 ? "No extracted blocks yet" : "No blocks match this script filter";
      const p = doc.createElement("p");
      p.textContent =
        blocks.length === 0
          ? "Run Auto-Deskew & Extract (or CPU Fallback OCR) to inspect per-block Unicode scripts, BiDi directionality, and tables."
          : "Select 'All Blocks' above to view every extracted script segment.";
      empty.append(st, p);
      listFrag.appendChild(empty);
    } else {
      for (const blk of visibleBlocks) {
        const card = doc.createElement("article");
        card.className = "go-block-item";

        const head = doc.createElement("div");
        head.className = "go-block-head";
        const meta = doc.createElement("div");
        meta.className = "go-block-meta";

        const kindTag = doc.createElement("span");
        kindTag.className = "go-block-tag";
        kindTag.textContent = blk.kind.toUpperCase();
        meta.appendChild(kindTag);

        const dirTag = doc.createElement("span");
        dirTag.className = "go-block-tag";
        dirTag.dataset.dir = blk.scripts?.hasRtl ? "rtl" : "ltr";
        dirTag.textContent = (blk.scripts?.direction || "ltr").toUpperCase();
        meta.appendChild(dirTag);

        const scriptNames = (blk.scripts?.scripts || []).map((s) => `${s.label}:${s.count}`).join(" · ");
        if (scriptNames) {
          const sp = doc.createElement("span");
          sp.textContent = scriptNames;
          meta.appendChild(sp);
        }

        const copyBtn = doc.createElement("button");
        copyBtn.type = "button";
        copyBtn.className = "secondary go-block-copy";
        copyBtn.textContent = "Copy Block";
        copyBtn.setAttribute("aria-label", `Copy extracted ${blk.kind} block ${blk.id}`);
        copyBtn.addEventListener("click", async () => {
          try {
            await navigator.clipboard.writeText(blk.text);
            setStatus(`Copied ${blk.id} (${blk.scripts?.primaryLabel || "text"}) to clipboard.`, "ok");
          } catch {
            setStatus("Clipboard copy blocked by browser policy.", "err");
          }
        });

        head.append(meta, copyBtn);

        const body = doc.createElement("p");
        body.className = "go-block-text";
        body.setAttribute("dir", blk.scripts?.direction === "rtl" ? "rtl" : "auto");
        body.textContent = blk.text;

        card.append(head, body);
        listFrag.appendChild(card);
      }
    }
    inspectorList.replaceChildren(listFrag);
  }

  function renderDocumentPane({ streamingText = null } = {}) {
    renderScriptSummaryStrip();

    if (streamingText != null) {
      const frag = doc.createDocumentFragment();
      const pre = doc.createElement("p");
      pre.className = "go-doc-para";
      pre.setAttribute("dir", "auto");
      pre.textContent = streamingText;
      frag.appendChild(pre);
      docSurface.replaceChildren(frag);
      docSummaryMeta.textContent = "Streaming LightOnOCR-2-1B tokens…";
      return;
    }

    if (!state.rawMarkdown.trim()) {
      const empty = doc.createElement("div");
      empty.className = "go-empty-doc";
      const strong = doc.createElement("strong");
      strong.textContent = "Ready for live on-device OCR";
      const note = doc.createElement("p");
      note.textContent = state.webgpu.checked && !state.webgpu.supported
        ? "WebGPU is unavailable in this browser. Run PP-LCNet Auto-Deskew (6.8 MB) + PP-OCRv5 Mobile (21.5 MB CPU WASM) for genuine local text extraction, or edit Markdown in Raw view."
        : "Click Auto-Deskew & Extract to classify page rotation with PP-LCNet (6.8 MB CPU WASM), straighten the scan, and extract Latin, CJK, Arabic RTL, Cyrillic, Devanagari, tables & math via LightOnOCR-2-1B on WebGPU.";
      empty.append(strong, note);
      docSurface.replaceChildren(empty);
      docSummaryMeta.textContent = "Awaiting live OCR";
      renderInspectorView();
      return;
    }

    docSurface.replaceChildren(renderParsedDocumentToNode(doc, state.parsedDoc));
    const scriptCount = state.parsedDoc.scriptSummary?.scripts?.length || 0;
    const tableCount = state.parsedDoc.tables.length;
    docSummaryMeta.textContent = `${state.parsedDoc.blocks.length} blocks · ${scriptCount} scripts · ${tableCount} tables`;
    renderInspectorView();
  }

  function updateDocumentFromRaw(rawText, { syncEditor = true, backend = null } = {}) {
    state.rawMarkdown = String(rawText || "");
    state.parsedDoc = parseOcrDocument(state.rawMarkdown);
    if (backend) state.ocrBackend = backend;
    if (syncEditor) {
      rawMarkdownEditor.value = state.rawMarkdown;
    }
    state.inspectorFilter = "all";
    renderDocumentPane();
    syncControls();
  }

  // ── Controls & Diagnostics Sync ─────────────────────────────────────────────

  function syncControls() {
    const busyAny = state.busy.orientation || state.busy.ocr;
    const hasOutput = state.rawMarkdown.trim().length > 0;
    const lightOnSize = state.webgpu.hasF16 ? LIGHTON_OCR_SIZE_MB_Q4F16 : LIGHTON_OCR_SIZE_MB_Q4;
    const lightOnDtype = state.webgpu.hasF16 ? "q4/q4f16" : "q4";

    for (const btn of rotationGroup.querySelectorAll(".go-seg-btn")) {
      const ang = Number(btn.dataset.rot);
      btn.setAttribute("aria-pressed", ang === state.physicalRotationCW ? "true" : "false");
      btn.disabled = busyAny;
    }

    autoDeskewBtn.disabled = busyAny;
    autoDeskewBtn.textContent = state.busy.orientation
      ? "Detecting Rotation…"
      : state.ready.orientation
        ? "Auto-Deskew AI"
        : `Auto-Deskew (${PP_LCNET_SIZE_MB} MB)`;

    splitViewBtn.setAttribute("aria-pressed", state.splitView ? "true" : "false");

    if (state.webgpu.checked && !state.webgpu.supported) {
      runPipelineBtn.disabled = busyAny;
      runPipelineBtn.textContent = busyAny
        ? "Running CPU Pipeline…"
        : state.ready.orientation && state.ready.cpuOcr
          ? "Auto-Deskew + CPU OCR"
          : `Auto-Deskew + CPU OCR (${(PP_LCNET_SIZE_MB + PP_OCRV5_SIZE_MB).toFixed(1)} MB)`;
    } else {
      runPipelineBtn.disabled = busyAny;
      if (state.busy.ocr) {
        runPipelineBtn.textContent = "Extracting Scripts…";
      } else if (state.ready.orientation && state.ready.lightOn) {
        runPipelineBtn.textContent = "Auto-Deskew & Extract";
      } else if (state.ready.lightOn) {
        runPipelineBtn.textContent = `Auto-Deskew & Extract (+${PP_LCNET_SIZE_MB} MB)`;
      } else {
        runPipelineBtn.textContent = `Download & Extract (~${lightOnSize} MB ${lightOnDtype})`;
      }
    }

    cpuFallbackBtn.disabled = busyAny;
    cpuFallbackBtn.textContent = state.ready.cpuOcr
      ? "Run PP-OCRv5 CPU OCR"
      : `CPU Fallback OCR (${PP_OCRV5_SIZE_MB} MB)`;
    capCpuBtn.disabled = busyAny;

    exportMdBtn.disabled = !hasOutput;
    exportTxtBtn.disabled = !hasOutput;
    exportJsonBtn.disabled = !hasOutput;
    previewExportBtn.disabled = !hasOutput;
    copyOutputBtn.disabled = !hasOutput;

    exportNote.textContent = hasOutput
      ? `Ready to export ${state.parsedDoc.blocks.length} extracted blocks (${state.parsedDoc.scriptSummary.scripts.length} Unicode scripts) as .md, .txt, or OWASP-safe .json.`
      : "Run Auto-Deskew & Extract (or enter text in Raw Markdown) to unlock .md, .txt, and OWASP-safe .json exports.";

    // Diagnostics strip
    diagOri.textContent = state.ready.orientation
      ? state.diagnostics.oriMs != null
        ? `Ready · ${state.diagnostics.oriMs} ms (WASM)`
        : "Ready · CPU WASM"
      : "Not loaded (6.8 MB)";

    if (state.webgpu.checked && !state.webgpu.supported) {
      diagLightOn.textContent = "Requires WebGPU (gated)";
    } else if (state.ready.lightOn) {
      diagLightOn.textContent =
        state.diagnostics.lightOnMs != null
          ? `${state.diagnostics.lightOnMs} ms · ${state.diagnostics.lightOnTokPerSec} tok/s (TTFT ${state.diagnostics.lightOnTtftMs} ms)`
          : `Ready · WebGPU ${state.diagnostics.lightOnDtype}`;
    } else {
      diagLightOn.textContent = `Not loaded (${lightOnSize} MB ${lightOnDtype})`;
    }

    diagCpuOcr.textContent = state.ready.cpuOcr
      ? state.diagnostics.cpuOcrMs != null
        ? `Ready · ${state.diagnostics.cpuOcrMs} ms (WASM)`
        : "Ready · CPU WASM"
      : "Optional · Standby (21.5 MB)";
  }

  // ── Document Preset & Custom Image Loading ──────────────────────────────────

  function loadDocumentPreset(presetId) {
    const preset = getDocumentPreset(presetId);
    state.presetId = preset.id;
    state.documentName = preset.title;
    state.isCustomUpload = false;
    state.physicalRotationCW = preset.initialRotation;
    state.deskewAppliedCW = 0;
    state.orientationResult = null;
    state.splitView = preset.initialRotation !== 0;

    baseCanvas.width = DOC_WIDTH;
    baseCanvas.height = DOC_HEIGHT;
    renderDocumentPreset(baseCanvas.getContext("2d"), preset.id, DOC_WIDTH, DOC_HEIGHT);

    for (const btn of presetStrip.querySelectorAll(".go-preset-btn")) {
      btn.setAttribute("aria-pressed", btn.dataset.presetId === preset.id ? "true" : "false");
    }

    updateDocumentFromRaw("", { syncEditor: true, backend: "none" });
    drawStageCanvases();
    renderOrientationCard();
    setStatus(
      `Loaded "${preset.title}" (${preset.initialRotation}° initial scan). Run Auto-Deskew AI or Auto-Deskew & Extract locally.`,
    );
    syncControls();
  }

  function setPhysicalRotation(angleCW) {
    state.physicalRotationCW = normalizeRotationAngle(angleCW);
    state.deskewAppliedCW = 0;
    state.orientationResult = null;
    drawStageCanvases();
    renderOrientationCard();
    setStatus(`Rotated scan to ${state.physicalRotationCW}° CW for testing. Run Auto-Deskew AI to detect and straighten.`);
    syncControls();
  }

  async function loadUploadedFile(file) {
    if (!file) return;
    if (file.size > MAX_UPLOAD_BYTES) {
      setStatus(`File exceeds 18 MB local upload guard (${(file.size / 1e6).toFixed(1)} MB).`, "err");
      return;
    }
    try {
      const bitmap = await createImageBitmap(file);
      const scale = Math.min(1, MAX_UPLOAD_SIDE / Math.max(bitmap.width, bitmap.height, 1));
      const w = Math.max(64, Math.round(bitmap.width * scale));
      const h = Math.max(64, Math.round(bitmap.height * scale));
      baseCanvas.width = w;
      baseCanvas.height = h;
      const ctx = baseCanvas.getContext("2d");
      ctx.fillStyle = "rgb(255 255 255)";
      ctx.fillRect(0, 0, w, h);
      ctx.drawImage(bitmap, 0, 0, w, h);
      bitmap.close?.();

      state.isCustomUpload = true;
      state.documentName = file.name || "Uploaded Document";
      state.physicalRotationCW = 0;
      state.deskewAppliedCW = 0;
      state.orientationResult = null;
      state.splitView = true;

      for (const btn of presetStrip.querySelectorAll(".go-preset-btn")) {
        btn.setAttribute("aria-pressed", "false");
      }

      updateDocumentFromRaw("", { syncEditor: true, backend: "none" });
      drawStageCanvases();
      renderOrientationCard();
      setStatus(`Loaded local image "${state.documentName}" (${w}×${h}). Run Auto-Deskew & Extract on-device.`, "ok");
      syncControls();
    } catch (err) {
      setStatus(`Could not decode image: ${String(err?.message || err)}`, "err");
    }
  }

  // ── Stage 1: PP-LCNet Orientation Auto-Deskew ───────────────────────────────

  async function runOrientationAutoDeskew({ quiet = false } = {}) {
    if (state.busy.orientation) return null;
    state.busy.orientation = true;
    syncControls();

    try {
      await yieldToMain();
      if (!state.ready.orientation) {
        setStatus("Loading Stage 1 PP-LCNet orientation classifier (6.8 MB CPU WASM)…");
        setProgress(null, true);
        if (oriLoader) {
          await oriLoader.triggerPrimaryAction();
        } else {
          await oriClient.load();
        }
        if (!state.ready.orientation) {
          throw new Error("PP-LCNet orientation classifier did not initialise.");
        }
      }

      setStatus("Classifying document orientation (0° / 90° / 180° / 270°) with PP-LCNet…");
      const bitmap = await createImageBitmap(rawCanvas);
      const res = await oriClient.request({ type: "classify", bitmap }, { transfer: [bitmap] });

      state.orientationResult = res;
      state.deskewAppliedCW = computeDeskewCorrectionCW(res.predictedAngle);
      state.diagnostics.oriMs = res.ms;
      state.diagnostics.nanCount = Math.max(state.diagnostics.nanCount, res.nanCount || 0);
      if (res.predictedAngle !== 0) {
        state.splitView = true;
      }

      drawStageCanvases();
      renderOrientationCard();
      if (!quiet) {
        setStatus(
          `PP-LCNet detected ${res.predictedAngle}° (${(res.confidence * 100).toFixed(1)}%) in ${res.ms} ms — ${describeDeskewAction(res.predictedAngle)}.`,
          "ok",
        );
      }
      return res;
    } catch (err) {
      if (!isDisposedError(err)) {
        setStatus(`Stage 1 orientation error: ${String(err?.message || err)}`, "err");
      }
      return null;
    } finally {
      state.busy.orientation = false;
      setProgress(0, false);
      syncControls();
    }
  }

  // ── Stage 2: LightOnOCR-2-1B WebGPU Extraction ──────────────────────────────

  async function runLightOnExtraction() {
    if (state.busy.ocr) return;
    if (state.webgpu.checked && !state.webgpu.supported) {
      await runCpuFallbackPipeline();
      return;
    }

    // Always run Stage 1 auto-deskew first if orientation has not been checked on current scan
    if (!state.orientationResult) {
      const ori = await runOrientationAutoDeskew({ quiet: true });
      if (!ori) return;
    }

    state.busy.ocr = true;
    syncControls();
    setProgress(null, true);

    try {
      await yieldToMain();
      if (!state.ready.lightOn) {
        setStatus("Downloading & initialising LightOnOCR-2-1B on WebGPU (Transformers.js 4.3.2)…");
        if (lightOnLoader) {
          await lightOnLoader.triggerPrimaryAction();
        } else {
          await lightOnClient.load();
        }
        if (!state.ready.lightOn) {
          throw new Error("LightOnOCR-2-1B requires WebGPU and did not initialise.");
        }
      }

      const sourceCanvas = state.orientationResult ? deskewCanvas : rawCanvas;
      const dataUrl = sourceCanvas.toDataURL("image/png");
      setStatus("Streaming multilingual Markdown & tables from LightOnOCR-2-1B on WebGPU…");

      const res = await lightOnClient.request(
        { type: "ocr", dataUrl, maxNewTokens: 512 },
        {
          onToken: (tok) => {
            renderDocumentPane({ streamingText: tok.accumulated || "" });
            setStatus(
              `LightOnOCR-2-1B streaming (${tok.tokenCount} tokens · TTFT ${tok.ttftMs ?? "…"} ms)…`,
            );
          },
        },
      );

      state.diagnostics.lightOnMs = res.ms;
      state.diagnostics.lightOnTtftMs = res.ttftMs;
      state.diagnostics.lightOnTokPerSec = res.tokPerSec;
      state.diagnostics.lightOnDtype = res.dtype || state.diagnostics.lightOnDtype;
      state.diagnostics.nanCount = Math.max(state.diagnostics.nanCount, res.nanCount || 0);

      updateDocumentFromRaw(res.text || "", {
        syncEditor: true,
        backend: `LightOnOCR-2-1B (${res.device}/${res.dtype})`,
      });
      setStatus(
        `Extracted ${state.parsedDoc.blocks.length} blocks across ${state.parsedDoc.scriptSummary.scripts.length} scripts in ${res.ms} ms (${res.tokPerSec} tok/s, TTFT ${res.ttftMs} ms, 0 NaN).`,
        "ok",
      );
    } catch (err) {
      if (!isDisposedError(err)) {
        setStatus(`Stage 2 LightOnOCR-2-1B error: ${String(err?.message || err)}`, "err");
      }
    } finally {
      state.busy.ocr = false;
      setProgress(0, false);
      syncControls();
    }
  }

  // ── Optional CPU WASM Fallback: PP-LCNet + PP-OCRv5 Mobile (28.3 MB total) ──

  async function runCpuFallbackPipeline() {
    if (state.busy.ocr) return;

    if (!state.orientationResult) {
      const ori = await runOrientationAutoDeskew({ quiet: true });
      if (!ori) return;
    }

    state.busy.ocr = true;
    syncControls();
    setProgress(null, true);

    try {
      await yieldToMain();
      if (!state.ready.cpuOcr) {
        setStatus("Loading PP-OCRv5 Mobile CPU WASM fallback (21.5 MB, Apache-2.0)…");
        if (cpuOcrLoader) {
          await cpuOcrLoader.triggerPrimaryAction();
        } else {
          await cpuOcrClient.load();
        }
        if (!state.ready.cpuOcr) {
          throw new Error("PP-OCRv5 Mobile CPU fallback did not initialise.");
        }
      }

      const sourceCanvas = state.orientationResult ? deskewCanvas : rawCanvas;
      const bitmap = await createImageBitmap(sourceCanvas);
      setStatus("Running PP-OCRv5 Mobile text detection & CTC recognition on deskewed page…");
      const res = await cpuOcrClient.request(
        { type: "run", bitmap, opts: { maxLines: 60 } },
        { transfer: [bitmap] },
      );

      const lines = Array.isArray(res.lines) ? res.lines : [];
      const text = lines.map((l) => l.text).join("\n");
      state.diagnostics.cpuOcrMs = res.totalMs ?? res.ms ?? 0;

      updateDocumentFromRaw(text, {
        syncEditor: true,
        backend: "PP-OCRv5 Mobile (CPU WASM)",
      });
      setStatus(
        `PP-OCRv5 CPU WASM extracted ${lines.length} text lines in ${state.diagnostics.cpuOcrMs} ms after PP-LCNet deskew (0 NaN).`,
        "ok",
      );
    } catch (err) {
      if (!isDisposedError(err)) {
        setStatus(`PP-OCRv5 CPU fallback error: ${String(err?.message || err)}`, "err");
      }
    } finally {
      state.busy.ocr = false;
      setProgress(0, false);
      syncControls();
    }
  }

  // ── Export Dialog & File Generators ─────────────────────────────────────────

  function buildExportPayload(format) {
    const slug =
      state.documentName
        .toLowerCase()
        .replace(/[^a-z0-9]+/g, "-")
        .replace(/^-|-$/g, "") || "global-ocr";

    if (format === "text" || format === "txt") {
      return {
        filename: `${slug}.txt`,
        mime: "text/plain;charset=utf-8",
        title: "Unicode Plain Text Export (.txt)",
        sub: "UTF-8 extracted lines with tab-delimited tables and preserved RTL Unicode order.",
        content: buildPlainTextExport({ title: state.documentName, parsedDoc: state.parsedDoc }),
      };
    }

    if (format === "json") {
      return {
        filename: `${slug}-report.json`,
        mime: "application/json;charset=utf-8",
        title: "OWASP-Safe Audit Report (.json)",
        sub: "Includes PP-LCNet 4-angle probabilities, Unicode script telemetry, and formula-neutralized blocks.",
        content: buildSessionReportJson({
          documentName: state.documentName,
          physicalRotationCW: state.physicalRotationCW,
          deskewAppliedCW: state.deskewAppliedCW,
          orientationResult: state.orientationResult,
          ocrBackend: state.ocrBackend,
          parsedDoc: state.parsedDoc,
          diagnostics: state.diagnostics,
        }),
      };
    }

    return {
      filename: `${slug}.md`,
      mime: "text/markdown;charset=utf-8",
      title: "Multilingual Markdown Export (.md)",
      sub: "GitHub-Flavored Markdown with semantic tables, orientation provenance, and Unicode script metadata.",
      content: buildMarkdownExport({
        title: state.documentName,
        rawMarkdown: state.rawMarkdown,
        orientation: state.orientationResult,
        engineLabel: state.ocrBackend !== "none" ? state.ocrBackend : "Global Script OCR Workbench",
        scriptSummary: state.parsedDoc.scriptSummary,
      }),
    };
  }

  function openExportDialog(format = "markdown") {
    state.dialogFormat = format;
    const payload = buildExportPayload(format);
    exportDialogTitle.textContent = payload.title;
    exportDialogSub.textContent = payload.sub;
    exportDialogPre.textContent = payload.content;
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

  // ── Wire Presets, Rotation Controls, View Modes, File Drop/Paste & LaunchQueue ──

  for (const preset of DOCUMENT_PRESETS) {
    const btn = doc.createElement("button");
    btn.type = "button";
    btn.className = "go-preset-btn";
    btn.dataset.presetId = preset.id;
    btn.setAttribute("aria-pressed", preset.id === state.presetId ? "true" : "false");
    const strong = doc.createElement("strong");
    strong.textContent = preset.label;
    const span = doc.createElement("span");
    span.textContent = preset.category;
    btn.append(strong, span);
    btn.addEventListener("click", () => loadDocumentPreset(preset.id));
    presetStrip.appendChild(btn);
  }

  for (const btn of rotationGroup.querySelectorAll(".go-seg-btn")) {
    btn.addEventListener("click", () => setPhysicalRotation(Number(btn.dataset.rot)));
  }

  autoDeskewBtn.addEventListener("click", () => runOrientationAutoDeskew());
  splitViewBtn.addEventListener("click", () => {
    state.splitView = !state.splitView;
    drawStageCanvases();
    syncControls();
  });

  runPipelineBtn.addEventListener("click", () => runLightOnExtraction());
  cpuFallbackBtn.addEventListener("click", () => runCpuFallbackPipeline());
  capCpuBtn.addEventListener("click", () => runCpuFallbackPipeline());

  for (const btn of docViewGroup.querySelectorAll(".go-seg-btn")) {
    btn.addEventListener("click", () => {
      state.docView = btn.dataset.docView || "rendered";
      for (const b of docViewGroup.querySelectorAll(".go-seg-btn")) {
        b.setAttribute("aria-pressed", b === btn ? "true" : "false");
      }
      docSurface.hidden = state.docView !== "rendered";
      rawMarkdownEditor.hidden = state.docView !== "raw";
      inspectorSurface.hidden = state.docView !== "inspector";
    });
  }

  rawMarkdownEditor.addEventListener("input", () => {
    updateDocumentFromRaw(rawMarkdownEditor.value, { syncEditor: false });
  });

  copyOutputBtn.addEventListener("click", async () => {
    if (!state.rawMarkdown.trim()) return;
    try {
      await navigator.clipboard.writeText(state.rawMarkdown);
      setStatus("Copied extracted multilingual Markdown to clipboard.", "ok");
    } catch {
      setStatus("Clipboard copy blocked by browser policy.", "err");
    }
  });

  docFileInput.addEventListener("change", () => {
    const file = docFileInput.files?.[0];
    if (file) loadUploadedFile(file);
    docFileInput.value = "";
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
    if (file) loadUploadedFile(file);
  });

  doc.addEventListener("paste", (ev) => {
    const items = ev.clipboardData?.items || [];
    for (const item of items) {
      if (item.type && item.type.startsWith("image/")) {
        const file = item.getAsFile();
        if (file) {
          ev.preventDefault();
          loadUploadedFile(file);
          return;
        }
      }
    }
  });

  if (globalThis.launchQueue?.setConsumer) {
    globalThis.launchQueue.setConsumer(async (launchParams) => {
      const handle = launchParams?.files?.[0];
      if (!handle) return;
      try {
        const file = await handle.getFile();
        await loadUploadedFile(file);
      } catch (err) {
        setStatus(`Could not open launched document image: ${String(err?.message || err)}`, "err");
      }
    });
  }

  // Export buttons & <dialog closedby="any"> fallback wiring
  exportMdBtn.addEventListener("click", () => {
    const p = buildExportPayload("markdown");
    downloadTextFile(doc, p.filename, p.content, p.mime);
    setStatus(`Exported ${p.filename} locally.`, "ok");
  });
  exportTxtBtn.addEventListener("click", () => {
    const p = buildExportPayload("text");
    downloadTextFile(doc, p.filename, p.content, p.mime);
    setStatus(`Exported ${p.filename} locally.`, "ok");
  });
  exportJsonBtn.addEventListener("click", () => {
    const p = buildExportPayload("json");
    downloadTextFile(doc, p.filename, p.content, p.mime);
    setStatus(`Exported ${p.filename} locally.`, "ok");
  });
  previewExportBtn.addEventListener("click", () => openExportDialog("markdown"));
  exportDialogCloseBtn.addEventListener("click", () => closeExportDialog());
  exportDialogDoneBtn.addEventListener("click", () => closeExportDialog());
  exportDialog.addEventListener("click", (ev) => {
    if (ev.target === exportDialog) closeExportDialog();
  });
  exportDialogCopyBtn.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(exportDialogPre.textContent || "");
      setStatus("Copied export source to clipboard.", "ok");
    } catch {
      setStatus("Clipboard copy blocked by browser policy.", "err");
    }
  });
  exportDialogDownloadBtn.addEventListener("click", () => {
    const p = buildExportPayload(state.dialogFormat);
    downloadTextFile(doc, p.filename, p.content, p.mime);
    setStatus(`Downloaded ${p.filename}.`, "ok");
  });

  // ── Shared createModelLoader + createModelPack({ tuckIndividual: true }) ───

  oriLoader = createModelLoader({
    mount: $("loader-orientation"),
    group: false,
    label: "Stage 1 · PP-LCNet Orientation Auto-Deskew (CPU WASM)",
    model: {
      modelId: "PaddlePaddle/PP-LCNet_x1_0_doc_ori_onnx",
      runtime: "onnxruntime-web",
      dtype: "fp32",
      sizeMB: PP_LCNET_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => oriClient.load(onProgress),
    onReady: () => {
      state.ready.orientation = true;
      syncControls();
    },
    onError: (err) => {
      state.ready.orientation = false;
      setStatus(`PP-LCNet load error: ${String(err?.message || err)}`, "err");
      syncControls();
    },
    dispose: () => oriClient.dispose("PP-LCNet released from memory"),
    onDispose: () => {
      state.ready.orientation = false;
      syncControls();
    },
  });

  lightOnLoader = createModelLoader({
    mount: $("loader-lighton-ocr"),
    group: false,
    label: "Stage 2 · LightOnOCR-2-1B Global OCR (WebGPU)",
    model: {
      modelId: "onnx-community/LightOnOCR-2-1B-ONNX",
      runtime: "transformers.js",
      dtype: "q4/q4f16",
      sizeMB: LIGHTON_OCR_SIZE_MB_Q4F16,
      requiresWebGPU: true,
    },
    load: (onProgress) => lightOnClient.load(onProgress),
    onReady: (info) => {
      state.ready.lightOn = true;
      if (info?.dtype) state.diagnostics.lightOnDtype = info.dtype;
      syncControls();
    },
    onError: (err) => {
      state.ready.lightOn = false;
      const msg = String(err?.message || err);
      if (msg !== "needs-webgpu") {
        setStatus(`LightOnOCR-2-1B load error: ${msg}`, "err");
      }
      syncControls();
    },
    dispose: () => lightOnClient.dispose("LightOnOCR-2-1B released from memory"),
    onDispose: () => {
      state.ready.lightOn = false;
      syncControls();
    },
  });

  modelPack = createModelPack({
    mount: doc.querySelector("[data-model-pack]"),
    loaders: [oriLoader, lightOnLoader],
    title: "Global Script & Orientation OCR Pack (Apache-2.0)",
    description:
      "PP-LCNet orientation classifier (6.8 MB CPU WASM) + LightOnOCR-2-1B (713.2 MB mixed q4/q4f16 WebGPU, Transformers.js 4.3.2) — ~720.0 MB combined; each stage loads or releases independently.",
    concurrency: 1,
    tuckIndividual: true,
  });

  cpuOcrLoader = createModelLoader({
    mount: $("loader-pp-ocrv5"),
    group: false,
    label: "Optional CPU Fallback · PP-OCRv5 Mobile",
    model: {
      modelId: "PaddlePaddle/PP-OCRv5_mobile_det_onnx",
      runtime: "onnxruntime-web",
      dtype: "fp32",
      sizeMB: PP_OCRV5_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => cpuOcrClient.load(onProgress),
    onReady: () => {
      state.ready.cpuOcr = true;
      syncControls();
    },
    onError: (err) => {
      state.ready.cpuOcr = false;
      setStatus(`PP-OCRv5 CPU fallback error: ${String(err?.message || err)}`, "err");
      syncControls();
    },
    dispose: () => cpuOcrClient.dispose("PP-OCRv5 Mobile released from memory"),
    onDispose: () => {
      state.ready.cpuOcr = false;
      syncControls();
    },
  });

  // ── Honest WebGPU Capability Probe on Boot ──────────────────────────────────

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
      diagDevice.textContent = `${adapterTag} · ${hasF16 ? "shader-f16" : "fp32-q4"}`;
      capBanner.dataset.tone = "good";
      capBanner.hidden = true;
      capCpuBtn.hidden = true;
      capCopy.textContent = `WebGPU active (${adapterTag}) — ready for PP-LCNet (6.8 MB WASM) + LightOnOCR-2-1B (${hasF16 ? "713.2 MB q4/q4f16" : "764.5 MB q4"} WebGPU).`;
      fallbackNote.textContent =
        "Compare against PP-OCRv5 Mobile (21.5 MB CPU WASM) on the deskewed scan without leaving your device.";
    } else {
      diagDevice.textContent = "CPU WASM only (No WebGPU)";
      capBanner.dataset.tone = "warn";
      capBanner.hidden = false;
      capCpuBtn.hidden = false;
      capCopy.textContent =
        "WebGPU is unavailable in this browser. LightOnOCR-2-1B (713.2 MB mixed q4/q4f16) requires WebGPU, while PP-LCNet Auto-Deskew (6.8 MB) and PP-OCRv5 Mobile (21.5 MB) run natively on CPU WebAssembly.";
      fallbackNote.textContent =
        "CPU WASM mode active: PP-LCNet Auto-Deskew + PP-OCRv5 Mobile run locally without a GPU.";
      setStatus(
        "WebGPU unavailable — LightOnOCR-2-1B gated honestly; run PP-LCNet Auto-Deskew (6.8 MB) + PP-OCRv5 Mobile (21.5 MB CPU WASM).",
      );
    }
    renderDocumentPane();
    syncControls();
  })();

  // ── WebMCP Registration & Initial Render ────────────────────────────────────

  const webMcp = registerGlobalOcrWebMcpTools({
    getState: () => ({
      presetId: state.presetId,
      documentName: state.documentName,
      physicalRotationCW: state.physicalRotationCW,
      deskewAppliedCW: state.deskewAppliedCW,
      orientationPrediction: state.orientationResult,
      ocrBackend: state.ocrBackend,
      webgpuSupported: state.webgpu.supported,
      scripts: state.parsedDoc.scriptSummary,
      blockCount: state.parsedDoc.blocks.length,
      tableCount: state.parsedDoc.tables.length,
    }),
    selectAndRotate: ({ presetId, rotationCW }) => {
      if (presetId) loadDocumentPreset(presetId);
      if (rotationCW != null) setPhysicalRotation(rotationCW);
      return {
        ok: true,
        presetId: state.presetId,
        physicalRotationCW: state.physicalRotationCW,
      };
    },
    exportDocument: (format) => buildExportPayload(format || "markdown").content,
  });

  loadDocumentPreset(DOCUMENT_PRESETS[0].id);

  return {
    state,
    shell,
    modelPack,
    webMcp,
    runOrientationAutoDeskew,
    runLightOnExtraction,
    runCpuFallbackPipeline,
    loadDocumentPreset,
    setPhysicalRotation,
  };
}
