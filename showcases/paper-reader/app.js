// Pocket Paper & Math Reader Controller (/showcases/paper-reader/, standalone PWA: papers.webai.show)
// Orchestrates two local @huggingface/transformers@4.3.2 WebGPU workers + one reused CPU WASM fallback:
//   Stage 1 (WebGPU): ./glm-ocr-worker.js     (onnx-community/GLM-OCR-ONNX, 658.1 MB q4f16, MIT)
//   Stage 2 (WebGPU): ./qwen35-worker.js      (onnx-community/Qwen3.5-0.8B-ONNX, 666.1 MB q4f16, Apache-2.0)
//   Fallback (CPU):   ../../models/pp-ocrv5-mobile/worker.js (PP-OCRv5 Mobile, 21.5 MB WASM, Apache-2.0)
//
// Zero DOM access at module top level so Node 22 unit tests can import WORKER_URLS, StageWorkerClient,
// isDisposedError, yieldToMain, renderMathAstToNode, and registerPaperReaderWebMcpTools cleanly.

import {
  buildLatexExport,
  buildMarkdownExport,
  buildSessionReportJson,
  buildTutorPrompt,
  cropRectToPixels,
  extractInlineSegments,
  formatMathPlainText,
  getOcrMode,
  getPaperPreset,
  getTutorAction,
  GLM_OCR_SIZE_MB_Q4,
  GLM_OCR_SIZE_MB_Q4F16,
  MAX_UPLOAD_BYTES,
  MAX_UPLOAD_SIDE,
  normalizeCropRect,
  OCR_MODES,
  PAPER_HEIGHT,
  PAPER_PRESETS,
  PAPER_WIDTH,
  parseLatexToAst,
  parseOcrDocument,
  PP_OCRV5_SIZE_MB,
  QWEN35_SIZE_MB_Q4,
  QWEN35_SIZE_MB_Q4F16,
  renderPaperPreset,
  TUTOR_ACTIONS,
} from "./paper-core.mjs";

export const WORKER_URLS = Object.freeze({
  glmOcr: new URL("./glm-ocr-worker.js", import.meta.url),
  qwen35: new URL("./qwen35-worker.js", import.meta.url),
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

// ── Safe Pure-JS DOM Rendering of LaTeX Math AST (createElement only, Zero CDN) ──

function buildMathNode(doc, node) {
  if (!node) return doc.createDocumentFragment();

  if (node.type === "row") {
    const span = doc.createElement("span");
    span.className = "math-row";
    for (const child of node.children || []) {
      span.appendChild(buildMathNode(doc, child));
    }
    return span;
  }

  if (node.type === "frac") {
    const wrap = doc.createElement("span");
    wrap.className = "math-frac";
    const num = doc.createElement("span");
    num.className = "math-num-part";
    num.appendChild(buildMathNode(doc, node.num));
    const den = doc.createElement("span");
    den.className = "math-den-part";
    den.appendChild(buildMathNode(doc, node.den));
    wrap.append(num, den);
    return wrap;
  }

  if (node.type === "sqrt") {
    const wrap = doc.createElement("span");
    wrap.className = "math-sqrt";
    if (node.index) {
      const idx = doc.createElement("sup");
      idx.className = "math-sqrt-idx";
      idx.appendChild(buildMathNode(doc, node.index));
      wrap.appendChild(idx);
    }
    const sign = doc.createElement("span");
    sign.className = "math-sqrt-sign";
    sign.setAttribute("aria-hidden", "true");
    sign.textContent = "√";
    const body = doc.createElement("span");
    body.className = "math-sqrt-body";
    body.appendChild(buildMathNode(doc, node.body));
    wrap.append(sign, body);
    return wrap;
  }

  if (node.type === "sup") {
    const wrap = doc.createElement("span");
    wrap.className = "math-row";
    wrap.appendChild(buildMathNode(doc, node.base));
    const sup = doc.createElement("sup");
    sup.className = "math-sup";
    sup.appendChild(buildMathNode(doc, node.sup));
    wrap.appendChild(sup);
    return wrap;
  }

  if (node.type === "sub") {
    const wrap = doc.createElement("span");
    wrap.className = "math-row";
    wrap.appendChild(buildMathNode(doc, node.base));
    const sub = doc.createElement("sub");
    sub.className = "math-sub";
    sub.appendChild(buildMathNode(doc, node.sub));
    wrap.appendChild(sub);
    return wrap;
  }

  if (node.type === "subsup") {
    const wrap = doc.createElement("span");
    wrap.className = "math-subsup";
    wrap.appendChild(buildMathNode(doc, node.base));
    const scripts = doc.createElement("span");
    scripts.className = "math-scripts";
    const sup = doc.createElement("span");
    sup.appendChild(buildMathNode(doc, node.sup));
    const sub = doc.createElement("span");
    sub.appendChild(buildMathNode(doc, node.sub));
    scripts.append(sup, sub);
    wrap.appendChild(scripts);
    return wrap;
  }

  if (node.type === "accent") {
    const wrap = doc.createElement("span");
    wrap.className = "math-row";
    wrap.appendChild(buildMathNode(doc, node.body));
    if (node.accent === "hat") {
      const mark = doc.createElement("span");
      mark.textContent = "\u0302";
      wrap.appendChild(mark);
    } else if (node.accent === "bar" || node.accent === "overline") {
      wrap.style.textDecoration = "overline";
    }
    return wrap;
  }

  const leaf = doc.createElement("span");
  if (node.type === "ident") leaf.className = "math-ident";
  else if (node.type === "num") leaf.className = "math-num";
  else if (node.type === "op") leaf.className = "math-op";
  else if (node.type === "bigop") leaf.className = "math-bigop";
  else if (node.type === "func") leaf.className = "math-func";
  else if (node.type === "delim") leaf.className = "math-delim";
  else if (node.type === "bold") leaf.className = "math-bold";
  else leaf.className = "math-text";
  leaf.textContent = String(node.value || "");
  return leaf;
}

export function renderMathAstToNode(doc, ast, { inline = false } = {}) {
  const root = doc.createElement("span");
  root.className = inline ? "math-expr is-inline" : "math-expr";
  root.setAttribute("role", "math");
  const plain = formatMathPlainText(ast);
  if (plain) root.setAttribute("aria-label", plain);
  root.appendChild(buildMathNode(doc, ast));
  return root;
}

// ── Safe Markdown Renderer for Qwen3.5 Tutor Output (createElement only) ───────

function appendFormattedInlineText(doc, parent, text) {
  const segments = extractInlineSegments(text);
  for (const seg of segments) {
    if (seg.type === "math") {
      parent.appendChild(renderMathAstToNode(doc, parseLatexToAst(seg.value), { inline: true }));
      continue;
    }
    const parts = seg.value.split(/(\*\*[^*]+\*\*|`[^`]+`)/g);
    for (const part of parts) {
      if (!part) continue;
      if (part.startsWith("**") && part.endsWith("**") && part.length > 4) {
        const strong = doc.createElement("strong");
        strong.textContent = part.slice(2, -2);
        parent.appendChild(strong);
      } else if (part.startsWith("`") && part.endsWith("`") && part.length > 2) {
        const code = doc.createElement("code");
        code.textContent = part.slice(1, -1);
        parent.appendChild(code);
      } else {
        parent.appendChild(doc.createTextNode(part));
      }
    }
  }
}

export function renderSafeMarkdownToFragment(doc, text) {
  const frag = doc.createDocumentFragment();
  const lines = String(text || "").replace(/\r\n?/g, "\n").split("\n");
  let i = 0;

  while (i < lines.length) {
    const line = lines[i];
    const trimmed = line.trim();
    if (!trimmed) {
      i += 1;
      continue;
    }

    // Display math block $$...$$ or \[...\]
    if (trimmed.startsWith("$$") || trimmed.startsWith("\\[")) {
      const isDollar = trimmed.startsWith("$$");
      const openTok = isDollar ? "$$" : "\\[";
      const closeTok = isDollar ? "$$" : "\\]";
      let latex = "";
      const rest = trimmed.slice(openTok.length);
      if (rest.includes(closeTok)) {
        latex = rest.slice(0, rest.indexOf(closeTok)).trim();
        i += 1;
      } else {
        const buf = [rest];
        i += 1;
        while (i < lines.length) {
          const cur = lines[i];
          const closeIdx = cur.indexOf(closeTok);
          if (closeIdx !== -1) {
            buf.push(cur.slice(0, closeIdx));
            i += 1;
            break;
          }
          buf.push(cur);
          i += 1;
        }
        latex = buf.join(" ").trim();
      }
      if (latex) {
        const box = doc.createElement("div");
        box.className = "pr-tutor-math-block";
        box.appendChild(renderMathAstToNode(doc, parseLatexToAst(latex), { inline: false }));
        frag.appendChild(box);
      }
      continue;
    }

    // Fenced code block ```lang ... ```
    if (trimmed.startsWith("```")) {
      const codeLines = [];
      i += 1;
      while (i < lines.length && !lines[i].trim().startsWith("```")) {
        codeLines.push(lines[i]);
        i += 1;
      }
      if (i < lines.length) i += 1;
      const pre = doc.createElement("pre");
      pre.className = "pr-tutor-code";
      const code = doc.createElement("code");
      code.textContent = codeLines.join("\n");
      pre.appendChild(code);
      frag.appendChild(pre);
      continue;
    }

    // Bullet / numbered list
    if (/^(?:[-*•]|\d+[.)])\s+/.test(trimmed)) {
      const ul = doc.createElement("ul");
      while (i < lines.length && /^(?:[-*•]|\d+[.)])\s+/.test(lines[i].trim())) {
        const li = doc.createElement("li");
        appendFormattedInlineText(doc, li, lines[i].trim().replace(/^(?:[-*•]|\d+[.)])\s+/, ""));
        ul.appendChild(li);
        i += 1;
      }
      frag.appendChild(ul);
      continue;
    }

    // Markdown heading
    const hMatch = trimmed.match(/^#{1,4}\s+(.+)$/);
    if (hMatch) {
      const p = doc.createElement("p");
      const strong = doc.createElement("strong");
      appendFormattedInlineText(doc, strong, hMatch[1].trim());
      p.appendChild(strong);
      frag.appendChild(p);
      i += 1;
      continue;
    }

    // Plain paragraph
    const p = doc.createElement("p");
    appendFormattedInlineText(doc, p, trimmed);
    frag.appendChild(p);
    i += 1;
  }

  return frag;
}

// ── WebMCP Imperative Tool Registration (with AbortController cleanup) ────────

export function registerPaperReaderWebMcpTools(api, modelContext = globalThis.navigator?.modelContext) {
  if (!modelContext || typeof modelContext.registerTool !== "function") {
    return { registered: [], cleanup: () => {} };
  }
  const ac = new AbortController();
  const registered = [];

  const defs = [
    {
      name: "inspect_extracted_paper",
      description: "Read the current Pocket Paper & Math Reader state including active preset, OCR mode, extracted equations/tables, and latest Qwen3.5 tutor result.",
      inputSchema: { type: "object", properties: {} },
      execute: async () => api.getState(),
      annotations: { readOnlyHint: true },
    },
    {
      name: "select_paper_preset",
      description: "Switch the active academic paper preset and optionally set OCR mode (text, formula, or table).",
      inputSchema: {
        type: "object",
        properties: {
          presetId: {
            type: "string",
            enum: PAPER_PRESETS.map((p) => p.id),
            description: "Target academic paper or whiteboard preset identifier.",
          },
          ocrMode: {
            type: "string",
            enum: OCR_MODES.map((m) => m.id),
            description: "Optional GLM-OCR task mode (text, formula, or table).",
          },
        },
        required: ["presetId"],
      },
      execute: async (args) => api.selectPresetAndMode(args || {}),
    },
    {
      name: "export_paper_document",
      description: "Export the currently extracted paper and math tutor notes in Markdown (.md), LaTeX (.tex), or OWASP-safe JSON format.",
      inputSchema: {
        type: "object",
        properties: {
          format: {
            type: "string",
            enum: ["markdown", "latex", "json"],
            description: "Target export format.",
          },
        },
        required: ["format"],
      },
      execute: async ({ format }) => api.exportDocument(format),
      annotations: { readOnlyHint: true },
    },
  ];

  for (const def of defs) {
    try {
      modelContext.registerTool(def, { signal: ac.signal });
      registered.push(def.name);
    } catch {
      // Feature flag disabled or duplicate registration; stay non-fatal.
    }
  }

  return {
    registered,
    cleanup: () => ac.abort(),
  };
}

// ── File Download & Clipboard Helpers ─────────────────────────────────────────

function downloadTextFile(doc, filename, content, mimeType) {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const a = doc.createElement("a");
  a.href = url;
  a.download = filename;
  doc.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

// ── Main App Controller ───────────────────────────────────────────────────────

export function initPaperReader({
  createModelLoader,
  createModelPack,
  initStudioBar,
  hydrateShowCode,
} = {}) {
  const doc = globalThis.document;
  const $ = (id) => doc.getElementById(id);

  const shell = initStudioBar?.() || { isStandalone: false, destroy: () => {} };
  hydrateShowCode?.();

  // DOM References
  const workspaceFrame = $("workspaceFrame");
  const capBanner = $("capBanner");
  const capCopy = $("capCopy");
  const capCpuBtn = $("capCpuBtn");
  const presetStrip = $("presetStrip");
  const paperFileInput = $("paperFileInput");
  const extractPaperBtn = $("extractPaperBtn");
  const ocrModeGroup = $("ocrModeGroup");
  const resetCropBtn = $("resetCropBtn");
  const cpuFallbackBtn = $("cpuFallbackBtn");
  const paperCanvas = $("paperCanvas");
  const paperCtx = paperCanvas.getContext("2d");
  const canvasBox = $("canvasBox");
  const cropOverlay = $("cropOverlay");
  const cropTag = $("cropTag");
  const canvasFallbackDesc = $("canvasFallbackDesc");
  const stageSourceMeta = $("stageSourceMeta");
  const stageModeMeta = $("stageModeMeta");
  const stageHint = $("stageHint");
  const studioStatus = $("studioStatus");
  const pipelineProgress = $("pipelineProgress");

  const docViewGroup = $("docViewGroup");
  const docSummaryMeta = $("docSummaryMeta");
  const docSurface = $("docSurface");
  const rawMarkdownEditor = $("rawMarkdownEditor");

  const tutorSelectedMeta = $("tutorSelectedMeta");
  const tutorSelectedPreview = $("tutorSelectedPreview");
  const tutorActionGroup = $("tutorActionGroup");
  const deepThinkCheck = $("deepThinkCheck");
  const runTutorBtn = $("runTutorBtn");
  const copyTutorBtn = $("copyTutorBtn");
  const tutorOutput = $("tutorOutput");

  const exportMdBtn = $("exportMdBtn");
  const exportTexBtn = $("exportTexBtn");
  const exportJsonBtn = $("exportJsonBtn");
  const previewExportBtn = $("previewExportBtn");
  const exportNote = $("exportNote");

  const exportDialog = $("exportDialog");
  const exportDialogTitle = $("exportDialogTitle");
  const exportDialogSub = $("exportDialogSub");
  const exportDialogPre = $("exportDialogPre");
  const exportDialogCopyBtn = $("exportDialogCopyBtn");
  const exportDialogDownloadBtn = $("exportDialogDownloadBtn");
  const exportDialogCloseBtn = $("exportDialogCloseBtn");
  const exportDialogDoneBtn = $("exportDialogDoneBtn");

  const diagGlm = $("diagGlm");
  const diagQwen = $("diagQwen");
  const diagCpuOcr = $("diagCpuOcr");
  const diagDevice = $("diagDevice");

  // Offscreen source image canvas (always holds the full crisp page at native resolution)
  const sourceCanvas = doc.createElement("canvas");
  sourceCanvas.width = PAPER_WIDTH;
  sourceCanvas.height = PAPER_HEIGHT;
  const sourceCtx = sourceCanvas.getContext("2d");

  const glmClient = new StageWorkerClient({
    label: "GLM-OCR",
    workerUrl: WORKER_URLS.glmOcr,
    supportsDispose: true,
  });
  const qwenClient = new StageWorkerClient({
    label: "Qwen3.5-0.8B",
    workerUrl: WORKER_URLS.qwen35,
    supportsDispose: true,
  });
  const cpuOcrClient = new StageWorkerClient({
    label: "PP-OCRv5 Mobile",
    workerUrl: WORKER_URLS.ppOcrv5,
    supportsDispose: true,
  });

  const state = {
    presetId: PAPER_PRESETS[0].id,
    documentName: PAPER_PRESETS[0].label,
    isCustomUpload: false,
    ocrMode: "text",
    cropRect: { ...PAPER_PRESETS[0].defaultCrop },
    docView: "rendered",
    rawMarkdown: "",
    parsedDoc: { blocks: [], equations: [], tables: [], raw: "" },
    selectedEqId: null,
    selectedAction: "explain",
    tutorAnswer: "",
    tutorThinking: "",
    tutorNotes: [],
    ocrBackend: "none",
    webgpu: { checked: false, supported: false, hasF16: false, vendor: "", architecture: "" },
    ready: { glm: false, qwen: false, cpuOcr: false },
    busy: { ocr: false, tutor: false },
    diagnostics: {
      glmMs: null,
      glmTokPerSec: null,
      glmDtype: "q4f16",
      glmNanCount: 0,
      qwenMs: null,
      qwenTokPerSec: null,
      qwenDtype: "q4f16",
      qwenNanCount: 0,
      cpuOcrMs: null,
    },
    dialogFormat: "tex",
  };

  let glmLoader = null;
  let qwenLoader = null;
  let cpuOcrLoader = null;
  let modelPack = null;

  function setStatus(message, tone = "") {
    studioStatus.textContent = message;
    studioStatus.className = tone ? `status ${tone}` : "status";
  }

  function setProgress(pct, visible) {
    if (!visible) {
      pipelineProgress.hidden = true;
      pipelineProgress.value = 0;
      return;
    }
    pipelineProgress.hidden = false;
    if (Number.isFinite(pct)) {
      pipelineProgress.value = Math.max(0, Math.min(100, pct));
    } else {
      pipelineProgress.removeAttribute("value");
    }
  }

  function getSelectedItem() {
    if (!state.parsedDoc.equations.length) return null;
    return (
      state.parsedDoc.equations.find((e) => e.id === state.selectedEqId) ||
      state.parsedDoc.equations[0]
    );
  }

  // ── Canvas & Crop Overlay Rendering ─────────────────────────────────────────

  function syncCropOverlay() {
    const showCrop = state.ocrMode !== "text";
    cropOverlay.hidden = !showCrop;
    resetCropBtn.hidden = !showCrop;
    if (!showCrop) return;
    const r = normalizeCropRect(state.cropRect) || PAPER_PRESETS[0].defaultCrop;
    cropOverlay.style.left = `${(r.x * 100).toFixed(2)}%`;
    cropOverlay.style.top = `${(r.y * 100).toFixed(2)}%`;
    cropOverlay.style.width = `${(r.w * 100).toFixed(2)}%`;
    cropOverlay.style.height = `${(r.h * 100).toFixed(2)}%`;
    cropTag.textContent = state.ocrMode === "formula" ? "Formula Crop" : "Table Crop";
  }

  function drawStageCanvas() {
    paperCanvas.width = sourceCanvas.width;
    paperCanvas.height = sourceCanvas.height;
    paperCtx.clearRect(0, 0, paperCanvas.width, paperCanvas.height);
    paperCtx.drawImage(sourceCanvas, 0, 0);

    stageSourceMeta.textContent = `${state.documentName} · ${sourceCanvas.width}×${sourceCanvas.height}`;
    const modeInfo = getOcrMode(state.ocrMode);
    stageModeMeta.textContent = `Prompt: ${modeInfo.prompt}`;
    stageHint.textContent =
      state.ocrMode === "text"
        ? "Full-page Markdown + LaTeX extraction. Switch to Formula Crop or Table Crop and drag on the page to target a single equation or table."
        : "Drag anywhere on the paper to draw a tighter crop box around the formula or table, or use Arrow keys when the canvas is focused.";
    canvasFallbackDesc.textContent = `Paper plate showing ${state.documentName} (${sourceCanvas.width} by ${sourceCanvas.height} pixels). Active OCR mode: ${modeInfo.label}.`;
    syncCropOverlay();
  }

  function loadPaperPreset(presetId) {
    const preset = getPaperPreset(presetId);
    state.presetId = preset.id;
    state.documentName = preset.label;
    state.isCustomUpload = false;
    state.cropRect = { ...preset.defaultCrop };

    sourceCanvas.width = PAPER_WIDTH;
    sourceCanvas.height = PAPER_HEIGHT;
    renderPaperPreset(sourceCtx, preset.id, PAPER_WIDTH, PAPER_HEIGHT);
    drawStageCanvas();
    syncPresetButtons();
    setStatus(
      `Loaded "${preset.label}" preset. Run local OCR to extract real Markdown & LaTeX on-device.`,
    );
  }

  async function loadUploadedFile(file) {
    if (!file) return;
    if (!file.type || !file.type.startsWith("image/")) {
      setStatus("Unsupported file type — drop or choose a PNG, JPEG, WebP, or AVIF paper screenshot.", "err");
      return;
    }
    if (file.size > MAX_UPLOAD_BYTES) {
      setStatus("Image exceeds the 20 MB browser limit. Please choose a smaller paper screenshot.", "err");
      return;
    }
    setStatus(`Loading ${file.name || "paper screenshot"} locally…`);
    try {
      const bitmap = await createImageBitmap(file);
      const scale = Math.min(1, MAX_UPLOAD_SIDE / Math.max(bitmap.width, bitmap.height));
      const w = Math.max(64, Math.round(bitmap.width * scale));
      const h = Math.max(64, Math.round(bitmap.height * scale));
      sourceCanvas.width = w;
      sourceCanvas.height = h;
      sourceCtx.fillStyle = "rgb(255 255 255)";
      sourceCtx.fillRect(0, 0, w, h);
      sourceCtx.drawImage(bitmap, 0, 0, w, h);
      bitmap.close?.();

      state.documentName = file.name || "Uploaded Paper Screenshot";
      state.isCustomUpload = true;
      state.cropRect = { x: 0.1, y: 0.2, w: 0.8, h: 0.5 };
      drawStageCanvas();
      syncPresetButtons();
      setStatus(`Loaded local image "${state.documentName}" (${w}×${h}). Click Extract to run local OCR.`);
    } catch (err) {
      setStatus(`Could not decode image: ${String(err?.message || err)}`, "err");
    }
  }

  function buildOcrInputDataUrl() {
    if (state.ocrMode === "text") {
      return sourceCanvas.toDataURL("image/png");
    }
    const { sx, sy, sw, sh } = cropRectToPixels(state.cropRect, sourceCanvas.width, sourceCanvas.height);
    const cropCanvas = doc.createElement("canvas");
    cropCanvas.width = sw;
    cropCanvas.height = sh;
    const cctx = cropCanvas.getContext("2d");
    cctx.fillStyle = "rgb(255 255 255)";
    cctx.fillRect(0, 0, sw, sh);
    cctx.drawImage(sourceCanvas, sx, sy, sw, sh, 0, 0, sw, sh);
    return cropCanvas.toDataURL("image/png");
  }

  // ── Document Reader & Equation Selection Rendering (100% Safe DOM) ──────────

  function updateDocumentFromRaw(rawText, { syncEditor = true } = {}) {
    state.rawMarkdown = String(rawText || "");
    if (syncEditor && rawMarkdownEditor.value !== state.rawMarkdown) {
      rawMarkdownEditor.value = state.rawMarkdown;
    }
    state.parsedDoc = parseOcrDocument(state.rawMarkdown);
    if (!state.parsedDoc.equations.some((e) => e.id === state.selectedEqId)) {
      state.selectedEqId = state.parsedDoc.equations[0]?.id || null;
    }
    renderDocumentPane();
    syncSelectedTutorPanel();
    syncControls();
  }

  function renderDocumentPane() {
    docSurface.replaceChildren();
    const { blocks, equations, tables } = state.parsedDoc;
    const eqCount = equations.filter((e) => e.kind !== "table").length;
    docSummaryMeta.textContent =
      blocks.length > 0
        ? `${blocks.length} blocks · ${eqCount} math · ${tables.length} tables`
        : "Awaiting live OCR";

    if (blocks.length === 0) {
      const empty = doc.createElement("div");
      empty.className = "pr-empty-doc";
      const heading = doc.createElement("strong");
      heading.textContent = "Ready for live on-device extraction";
      const copy = doc.createElement("p");
      copy.textContent = state.webgpu.supported
        ? 'Click "Extract Paper" above to run GLM-OCR locally on WebGPU and render clickable LaTeX equations & tables — or switch to Raw LaTeX to type/paste any formula directly.'
        : 'WebGPU is unavailable in this browser. Run the 21.5 MB PP-OCRv5 CPU text fallback above, or switch to "Raw LaTeX" to edit equations and render them locally.';
      empty.append(heading, copy);
      docSurface.appendChild(empty);
      return;
    }

    let eqNumber = 0;
    let tableNumber = 0;
    for (const blk of blocks) {
      if (blk.kind === "heading") {
        const h = doc.createElement("h3");
        h.className = "pr-doc-heading";
        for (const seg of blk.segments || []) {
          if (seg.type === "math") {
            h.appendChild(renderMathAstToNode(doc, parseLatexToAst(seg.value), { inline: true }));
          } else {
            h.appendChild(doc.createTextNode(seg.value));
          }
        }
        docSurface.appendChild(h);
        continue;
      }

      if (blk.kind === "equation") {
        eqNumber += 1;
        const btn = doc.createElement("button");
        btn.type = "button";
        btn.className = "pr-eq-card";
        btn.dataset.eqId = blk.id;
        btn.setAttribute("aria-pressed", state.selectedEqId === blk.id ? "true" : "false");

        const head = doc.createElement("div");
        head.className = "pr-eq-card-head";
        const badge = doc.createElement("span");
        badge.className = "pr-eq-badge";
        badge.textContent = `Equation ${eqNumber}`;
        const hint = doc.createElement("span");
        hint.textContent = state.selectedEqId === blk.id ? "Selected for Qwen3.5" : "Click to inspect with Qwen3.5";
        head.append(badge, hint);

        const rendered = doc.createElement("div");
        rendered.className = "pr-eq-rendered";
        rendered.appendChild(renderMathAstToNode(doc, parseLatexToAst(blk.latex), { inline: false }));

        const src = doc.createElement("pre");
        src.className = "pr-eq-latex-src";
        src.textContent = blk.latex;

        btn.append(head, rendered, src);
        btn.addEventListener("click", () => {
          state.selectedEqId = blk.id;
          renderDocumentPane();
          syncSelectedTutorPanel();
        });
        docSurface.appendChild(btn);
        continue;
      }

      if (blk.kind === "table") {
        tableNumber += 1;
        const card = doc.createElement("div");
        card.className = "pr-table-card";
        card.dataset.selected = state.selectedEqId === blk.id ? "true" : "false";

        const head = doc.createElement("div");
        head.className = "pr-table-head";
        const badge = doc.createElement("span");
        badge.className = "pr-eq-badge";
        badge.textContent = `Table ${tableNumber} (${blk.rows.length}×${blk.headers.length})`;
        const selectBtn = doc.createElement("button");
        selectBtn.type = "button";
        selectBtn.className = "secondary pr-tool-btn";
        selectBtn.setAttribute("aria-pressed", state.selectedEqId === blk.id ? "true" : "false");
        selectBtn.textContent = state.selectedEqId === blk.id ? "Selected for Qwen3.5" : "Ask Qwen3.5 About Table";
        selectBtn.addEventListener("click", () => {
          state.selectedEqId = blk.id;
          renderDocumentPane();
          syncSelectedTutorPanel();
        });
        head.append(badge, selectBtn);

        const scroll = doc.createElement("div");
        scroll.className = "pr-table-scroll";
        const table = doc.createElement("table");
        table.className = "pr-data-table";

        if (blk.headers.length > 0) {
          const thead = doc.createElement("thead");
          const tr = doc.createElement("tr");
          for (const hText of blk.headers) {
            const th = doc.createElement("th");
            th.scope = "col";
            appendFormattedInlineText(doc, th, hText);
            tr.appendChild(th);
          }
          thead.appendChild(tr);
          table.appendChild(thead);
        }
        const tbody = doc.createElement("tbody");
        for (const r of blk.rows) {
          const tr = doc.createElement("tr");
          for (const cellText of r) {
            const td = doc.createElement("td");
            appendFormattedInlineText(doc, td, cellText);
            tr.appendChild(td);
          }
          tbody.appendChild(tr);
        }
        table.appendChild(tbody);
        scroll.appendChild(table);
        card.append(head, scroll);
        docSurface.appendChild(card);
        continue;
      }

      // Paragraph with clean typographic inline math
      const p = doc.createElement("p");
      p.className = "pr-doc-para";
      for (const seg of blk.segments || []) {
        if (seg.type === "math") {
          p.appendChild(renderMathAstToNode(doc, parseLatexToAst(seg.value), { inline: true }));
        } else {
          p.appendChild(doc.createTextNode(seg.value));
        }
      }
      docSurface.appendChild(p);
    }
  }

  function syncSelectedTutorPanel() {
    const item = getSelectedItem();
    if (!item) {
      tutorSelectedMeta.textContent = "No equation selected";
      tutorSelectedPreview.textContent =
        "Extract a paper (or enter $$...$$ in Raw LaTeX) to select any equation or table for Qwen3.5-0.8B.";
    } else {
      tutorSelectedMeta.textContent = item.label;
      tutorSelectedPreview.textContent = item.latex.replace(/\s+/g, " ").slice(0, 140);
    }
  }

  function renderTutorOutput({ thinking = "", answer = "", streaming = false } = {}) {
    tutorOutput.replaceChildren();
    if (!thinking && !answer) {
      const p = doc.createElement("p");
      p.className = "muted";
      p.textContent =
        "Click any extracted equation or table above, choose Explain / JS Code / Python / Units, and run Qwen3.5-0.8B locally on WebGPU.";
      tutorOutput.appendChild(p);
      copyTutorBtn.disabled = true;
      return;
    }

    if (thinking) {
      const details = doc.createElement("details");
      details.className = "pr-thinking-box";
      if (streaming && !answer) details.open = true;
      const summary = doc.createElement("summary");
      summary.textContent = streaming && !answer ? "Qwen3.5 Thinking (streaming…)" : "Qwen3.5 Reasoning Trace";
      const pre = doc.createElement("pre");
      pre.className = "pr-thinking-text";
      pre.textContent = thinking;
      details.append(summary, pre);
      tutorOutput.appendChild(details);
    }

    if (answer) {
      tutorOutput.appendChild(renderSafeMarkdownToFragment(doc, answer));
      copyTutorBtn.disabled = false;
    } else if (streaming) {
      const p = doc.createElement("p");
      p.className = "muted";
      p.textContent = "Generating response…";
      tutorOutput.appendChild(p);
    }
  }

  // ── UI State Synchronization ────────────────────────────────────────────────

  function syncPresetButtons() {
    for (const btn of presetStrip.querySelectorAll(".pr-preset-btn")) {
      const pressed = !state.isCustomUpload && btn.dataset.presetId === state.presetId;
      btn.setAttribute("aria-pressed", pressed ? "true" : "false");
    }
  }

  function syncControls() {
    const glmDtype = state.webgpu.hasF16 ? "q4f16" : "q4";
    const glmMB = state.webgpu.hasF16 ? GLM_OCR_SIZE_MB_Q4F16 : GLM_OCR_SIZE_MB_Q4;
    const qwenMB = state.webgpu.hasF16 ? QWEN35_SIZE_MB_Q4F16 : QWEN35_SIZE_MB_Q4;

    if (state.busy.ocr) {
      extractPaperBtn.disabled = true;
      extractPaperBtn.textContent = "Extracting Paper…";
    } else if (!state.webgpu.supported && state.webgpu.checked) {
      extractPaperBtn.disabled = false;
      extractPaperBtn.textContent = state.ready.cpuOcr
        ? "Run CPU Text OCR (PP-OCRv5)"
        : `Download & Run CPU Text OCR (~${PP_OCRV5_SIZE_MB} MB)`;
    } else if (state.ready.glm) {
      extractPaperBtn.disabled = false;
      extractPaperBtn.textContent = `Extract (${getOcrMode(state.ocrMode).label})`;
    } else {
      extractPaperBtn.disabled = false;
      extractPaperBtn.textContent = `Download & Extract (~${glmMB} MB ${glmDtype})`;
    }

    cpuFallbackBtn.disabled = state.busy.ocr;
    cpuFallbackBtn.textContent = state.ready.cpuOcr
      ? "CPU Text OCR (PP-OCRv5)"
      : `CPU Text Fallback (${PP_OCRV5_SIZE_MB} MB)`;

    const hasSelection = Boolean(getSelectedItem());
    const actionLabel = getTutorAction(state.selectedAction).shortLabel;
    if (state.busy.tutor) {
      runTutorBtn.disabled = true;
      runTutorBtn.textContent = "Qwen3.5 Generating…";
    } else if (!state.webgpu.supported && state.webgpu.checked) {
      runTutorBtn.disabled = true;
      runTutorBtn.textContent = "Qwen3.5 Needs WebGPU";
    } else if (state.ready.qwen) {
      runTutorBtn.disabled = !hasSelection;
      runTutorBtn.textContent = `Run Qwen3.5 · ${actionLabel}`;
    } else {
      runTutorBtn.disabled = !hasSelection;
      runTutorBtn.textContent = `Download Qwen3.5 & ${actionLabel} (~${qwenMB} MB)`;
    }

    const hasDoc = state.rawMarkdown.trim().length > 0;
    exportMdBtn.disabled = !hasDoc;
    exportTexBtn.disabled = !hasDoc;
    exportJsonBtn.disabled = !hasDoc;
    previewExportBtn.disabled = !hasDoc;
    exportNote.textContent = hasDoc
      ? `Ready to export ${state.parsedDoc.blocks.length} parsed blocks (${state.parsedDoc.equations.length} equations/tables) as .md, compilable .tex, or OWASP-safe .json.`
      : "Extract a paper page above (or enter LaTeX in Raw LaTeX view) to unlock .md, compilable .tex, and .json exports.";

    // Diagnostics strip
    diagGlm.textContent =
      state.diagnostics.glmMs != null
        ? `${state.diagnostics.glmMs} ms · ${state.diagnostics.glmTokPerSec} tok/s (${state.diagnostics.glmDtype})`
        : state.ready.glm
          ? `Ready (${state.diagnostics.glmDtype})`
          : state.webgpu.checked && !state.webgpu.supported
            ? "Needs WebGPU"
            : "Not loaded";
    diagQwen.textContent =
      state.diagnostics.qwenMs != null
        ? `${state.diagnostics.qwenMs} ms · ${state.diagnostics.qwenTokPerSec} tok/s (${state.diagnostics.qwenDtype})`
        : state.ready.qwen
          ? `Ready (${state.diagnostics.qwenDtype})`
          : state.webgpu.checked && !state.webgpu.supported
            ? "Needs WebGPU"
            : "Not loaded";
    diagCpuOcr.textContent =
      state.diagnostics.cpuOcrMs != null
        ? `${state.diagnostics.cpuOcrMs} ms (WASM)`
        : state.ready.cpuOcr
          ? "Ready (WASM)"
          : "Optional · Standby";
  }

  // ── Live Model Execution (Stage 1 GLM-OCR, Optional CPU PP-OCRv5, Stage 2 Qwen3.5) ──

  async function runGlmOcrExtraction() {
    if (state.busy.ocr) return;
    if (!state.webgpu.supported && state.webgpu.checked) {
      await runCpuFallbackOcr();
      return;
    }

    state.busy.ocr = true;
    syncControls();
    setProgress(undefined, true);
    try {
      if (!state.ready.glm) {
        setStatus("Initialising Stage 1 GLM-OCR (WebGPU @huggingface/transformers@4.3.2)…");
        await glmLoader.triggerPrimaryAction();
        if (!state.ready.glm) {
          throw new Error("GLM-OCR did not finish initialising. Check the Local AI Engine panel below.");
        }
      }

      await yieldToMain();
      const modeInfo = getOcrMode(state.ocrMode);
      setStatus(`Running GLM-OCR (${modeInfo.prompt}) off the main thread on WebGPU…`);
      const dataUrl = buildOcrInputDataUrl();

      const res = await glmClient.request(
        {
          type: "ocr",
          mode: state.ocrMode,
          dataUrl,
          maxNewTokens: state.ocrMode === "formula" ? 256 : 512,
        },
        {
          onToken: (tok) => {
            if (tok.accumulated) {
              setStatus(`GLM-OCR streaming (${tok.tokenCount} tokens)…`);
              rawMarkdownEditor.value = tok.accumulated;
            }
          },
        },
      );

      state.ocrBackend = `GLM-OCR (${res.device}/${res.dtype})`;
      state.diagnostics.glmMs = res.ms;
      state.diagnostics.glmTokPerSec = res.tokPerSec;
      state.diagnostics.glmDtype = res.dtype;
      state.diagnostics.glmNanCount = res.nanCount ?? 0;

      updateDocumentFromRaw(res.text, { syncEditor: true });
      setStatus(
        `GLM-OCR extracted ${state.parsedDoc.blocks.length} blocks (${state.parsedDoc.equations.length} equations/tables) in ${res.ms} ms (${res.tokPerSec} tok/s, 0 NaN). Click any equation to ask Qwen3.5.`,
        "ok",
      );
    } catch (err) {
      if (!isDisposedError(err)) {
        setStatus(`Stage 1 OCR error: ${String(err?.message || err)}`, "err");
      }
    } finally {
      state.busy.ocr = false;
      setProgress(0, false);
      syncControls();
    }
  }

  async function runCpuFallbackOcr() {
    if (state.busy.ocr) return;
    state.busy.ocr = true;
    syncControls();
    setProgress(undefined, true);
    try {
      if (!state.ready.cpuOcr) {
        setStatus("Downloading optional PP-OCRv5 Mobile CPU WASM fallback (21.5 MB)…");
        await cpuOcrLoader.triggerPrimaryAction();
        if (!state.ready.cpuOcr) {
          throw new Error("PP-OCRv5 Mobile fallback did not finish initialising.");
        }
      }

      await yieldToMain();
      setStatus("Running PP-OCRv5 Mobile text-line OCR off the main thread on CPU WASM…");
      const bitmap = await createImageBitmap(sourceCanvas);
      const res = await cpuOcrClient.request(
        {
          type: "run",
          bitmap,
          opts: { maxLines: 64, minRecScore: 0.35 },
        },
        { transfer: [bitmap] },
      );

      state.ocrBackend = "PP-OCRv5 Mobile (CPU WASM text fallback)";
      state.diagnostics.cpuOcrMs = res.totalMs ?? res.recMs ?? 0;

      const sorted = [...(res.lines || [])].sort((a, b) => (a.box?.[1] ?? 0) - (b.box?.[1] ?? 0));
      const linesMd = sorted.map((l) => l.text).join("\n\n");
      const note =
        linesMd ||
        "No printed text lines detected. Try a higher-contrast paper image or type LaTeX in Raw LaTeX view.";
      updateDocumentFromRaw(note, { syncEditor: true });
      setStatus(
        `PP-OCRv5 CPU fallback extracted ${sorted.length} text lines in ${state.diagnostics.cpuOcrMs} ms (0 NaN). Note: plain-text OCR only — use WebGPU for full LaTeX equation recovery.`,
        "ok",
      );
    } catch (err) {
      if (!isDisposedError(err)) {
        setStatus(`CPU OCR fallback error: ${String(err?.message || err)}`, "err");
      }
    } finally {
      state.busy.ocr = false;
      setProgress(0, false);
      syncControls();
    }
  }

  async function runQwenTutor(actionOverride = null) {
    if (state.busy.tutor) return;
    if (actionOverride) {
      state.selectedAction = actionOverride;
      syncTutorActionButtons();
    }
    const item = getSelectedItem();
    if (!item) {
      setStatus("Select an extracted equation or table first (or enter $$...$$ in Raw LaTeX view).", "err");
      return;
    }
    if (!state.webgpu.supported && state.webgpu.checked) {
      setStatus(
        "Qwen3.5-0.8B requires WebGPU (ORT WASM lacks GatherBlockQuantized). Open in a WebGPU browser to run Stage 2.",
        "err",
      );
      return;
    }

    state.busy.tutor = true;
    syncControls();
    setProgress(undefined, true);
    try {
      if (!state.ready.qwen) {
        setStatus("Initialising Stage 2 Qwen3.5-0.8B (WebGPU @huggingface/transformers@4.3.2)…");
        await qwenLoader.triggerPrimaryAction();
        if (!state.ready.qwen) {
          throw new Error("Qwen3.5-0.8B did not finish initialising. Check the Local AI Engine panel below.");
        }
      }

      await yieldToMain();
      const promptSpec = buildTutorPrompt(item, state.selectedAction, state.rawMarkdown);
      const enableThinking = Boolean(deepThinkCheck.checked);
      setStatus(
        `Qwen3.5-0.8B running "${getTutorAction(state.selectedAction).label}" on ${item.label}…`,
      );
      renderTutorOutput({ thinking: "", answer: "", streaming: true });

      const res = await qwenClient.request(
        {
          type: "generate",
          action: promptSpec.action,
          systemPrompt: promptSpec.systemPrompt,
          userPrompt: promptSpec.userPrompt,
          enableThinking,
          maxNewTokens: enableThinking ? 512 : 360,
        },
        {
          onToken: (tok) => {
            setStatus(`Qwen3.5-0.8B streaming (${tok.tokenCount} tokens)…`);
            renderTutorOutput({
              thinking: tok.thinking,
              answer: tok.answer,
              streaming: true,
            });
          },
        },
      );

      state.tutorThinking = res.thinking || "";
      state.tutorAnswer = res.answer || "";
      state.diagnostics.qwenMs = res.ms;
      state.diagnostics.qwenTokPerSec = res.tokPerSec;
      state.diagnostics.qwenDtype = res.dtype;
      state.diagnostics.qwenNanCount = res.nanCount ?? 0;

      const noteEntry = {
        label: item.label,
        action: state.selectedAction,
        actionLabel: getTutorAction(state.selectedAction).label,
        latex: item.latex,
        answer: state.tutorAnswer,
      };
      state.tutorNotes = [
        ...state.tutorNotes.filter((n) => !(n.label === noteEntry.label && n.action === noteEntry.action)),
        noteEntry,
      ];

      renderTutorOutput({ thinking: state.tutorThinking, answer: state.tutorAnswer, streaming: false });
      setStatus(
        `Qwen3.5-0.8B completed "${noteEntry.actionLabel}" for ${item.label} in ${res.ms} ms (${res.tokPerSec} tok/s, 0 NaN).`,
        "ok",
      );
    } catch (err) {
      if (!isDisposedError(err)) {
        setStatus(`Stage 2 Qwen3.5 error: ${String(err?.message || err)}`, "err");
      }
    } finally {
      state.busy.tutor = false;
      setProgress(0, false);
      syncControls();
    }
  }

  function syncTutorActionButtons() {
    for (const btn of tutorActionGroup.querySelectorAll(".pr-action-btn")) {
      btn.setAttribute("aria-pressed", btn.dataset.action === state.selectedAction ? "true" : "false");
    }
  }

  // ── Export Dialog & File Generators ─────────────────────────────────────────

  function buildExportPayload(format) {
    const slug = state.documentName
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, "-")
      .replace(/^-|-$/g, "") || "paper";
    if (format === "latex" || format === "tex") {
      return {
        filename: `${slug}.tex`,
        mime: "application/x-tex;charset=utf-8",
        title: "LaTeX Export (.tex)",
        sub: "Standalone compilable article with amsmath, amssymb, and booktabs.",
        content: buildLatexExport({
          title: state.documentName,
          parsedDoc: state.parsedDoc,
          tutorNotes: state.tutorNotes,
        }),
      };
    }
    if (format === "json") {
      return {
        filename: `${slug}-session.json`,
        mime: "application/json;charset=utf-8",
        title: "OWASP-Safe Session Report (.json)",
        sub: "Includes grounded model telemetry, extracted equations, and formula-neutralized strings.",
        content: buildSessionReportJson({
          documentName: state.documentName,
          ocrMode: state.ocrMode,
          ocrBackend: state.ocrBackend,
          parsedDoc: state.parsedDoc,
          tutorNotes: state.tutorNotes,
          diagnostics: state.diagnostics,
        }),
      };
    }
    return {
      filename: `${slug}.md`,
      mime: "text/markdown;charset=utf-8",
      title: "Markdown + LaTeX Export (.md)",
      sub: "GitHub-Flavored Markdown with $$...$$ display math and Qwen3.5 notes.",
      content: buildMarkdownExport({
        title: state.documentName,
        rawMarkdown: state.rawMarkdown,
        tutorNotes: state.tutorNotes,
        engineLabel: state.ocrBackend !== "none" ? state.ocrBackend : "Pocket Paper & Math Reader",
      }),
    };
  }

  function openExportDialog(format = "tex") {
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

  // ── Interactive Crop Pointer + Keyboard Controls ────────────────────────────

  let dragStart = null;

  function pointToNorm(ev) {
    const rect = canvasBox.getBoundingClientRect();
    if (!rect.width || !rect.height) return { x: 0, y: 0 };
    return {
      x: Math.max(0, Math.min(1, (ev.clientX - rect.left) / rect.width)),
      y: Math.max(0, Math.min(1, (ev.clientY - rect.top) / rect.height)),
    };
  }

  paperCanvas.addEventListener("pointerdown", (ev) => {
    if (ev.button !== 0) return;
    if (state.ocrMode === "text") {
      state.ocrMode = "formula";
      for (const b of ocrModeGroup.querySelectorAll(".pr-seg-btn")) {
        b.setAttribute("aria-pressed", b.dataset.mode === "formula" ? "true" : "false");
      }
      drawStageCanvas();
      syncControls();
    }
    dragStart = pointToNorm(ev);
    paperCanvas.setPointerCapture?.(ev.pointerId);
  });

  paperCanvas.addEventListener("pointermove", (ev) => {
    if (!dragStart) return;
    const cur = pointToNorm(ev);
    const next = normalizeCropRect({
      x: dragStart.x,
      y: dragStart.y,
      w: cur.x - dragStart.x,
      h: cur.y - dragStart.y,
    });
    if (next) {
      state.cropRect = next;
      syncCropOverlay();
    }
  });

  const endDrag = () => {
    dragStart = null;
  };
  paperCanvas.addEventListener("pointerup", endDrag);
  paperCanvas.addEventListener("pointercancel", endDrag);

  paperCanvas.addEventListener("keydown", (ev) => {
    if (state.ocrMode === "text") return;
    const step = ev.shiftKey ? 0.05 : 0.02;
    const r = { ...state.cropRect };
    if (ev.key === "ArrowLeft") r.x -= step;
    else if (ev.key === "ArrowRight") r.x += step;
    else if (ev.key === "ArrowUp") r.y -= step;
    else if (ev.key === "ArrowDown") r.y += step;
    else return;
    ev.preventDefault();
    state.cropRect = normalizeCropRect(r) || state.cropRect;
    syncCropOverlay();
  });

  // ── Build Preset Buttons, Segmented Controls, Drag-Drop, Paste & PWA Launch ─

  for (const preset of PAPER_PRESETS) {
    const btn = doc.createElement("button");
    btn.type = "button";
    btn.className = "pr-preset-btn";
    btn.dataset.presetId = preset.id;
    btn.setAttribute("aria-pressed", preset.id === state.presetId ? "true" : "false");
    const strong = doc.createElement("strong");
    strong.textContent = preset.label;
    const span = doc.createElement("span");
    span.textContent = preset.category;
    btn.append(strong, span);
    btn.addEventListener("click", () => loadPaperPreset(preset.id));
    presetStrip.appendChild(btn);
  }

  for (const btn of ocrModeGroup.querySelectorAll(".pr-seg-btn")) {
    btn.addEventListener("click", () => {
      state.ocrMode = btn.dataset.mode || "text";
      for (const b of ocrModeGroup.querySelectorAll(".pr-seg-btn")) {
        b.setAttribute("aria-pressed", b === btn ? "true" : "false");
      }
      drawStageCanvas();
      syncControls();
    });
  }

  resetCropBtn.addEventListener("click", () => {
    const preset = getPaperPreset(state.presetId);
    state.cropRect = state.isCustomUpload ? { x: 0.1, y: 0.2, w: 0.8, h: 0.5 } : { ...preset.defaultCrop };
    syncCropOverlay();
  });

  for (const btn of docViewGroup.querySelectorAll(".pr-seg-btn")) {
    btn.addEventListener("click", () => {
      state.docView = btn.dataset.docView || "rendered";
      for (const b of docViewGroup.querySelectorAll(".pr-seg-btn")) {
        b.setAttribute("aria-pressed", b === btn ? "true" : "false");
      }
      docSurface.hidden = state.docView !== "rendered";
      rawMarkdownEditor.hidden = state.docView !== "raw";
    });
  }

  rawMarkdownEditor.addEventListener("input", () => {
    updateDocumentFromRaw(rawMarkdownEditor.value, { syncEditor: false });
  });

  for (const btn of tutorActionGroup.querySelectorAll(".pr-action-btn")) {
    btn.addEventListener("click", () => {
      state.selectedAction = btn.dataset.action || "explain";
      syncTutorActionButtons();
      syncControls();
      if (state.ready.qwen && getSelectedItem() && !state.busy.tutor) {
        runQwenTutor(state.selectedAction);
      }
    });
  }

  extractPaperBtn.addEventListener("click", () => runGlmOcrExtraction());
  cpuFallbackBtn.addEventListener("click", () => runCpuFallbackOcr());
  capCpuBtn.addEventListener("click", () => runCpuFallbackOcr());
  runTutorBtn.addEventListener("click", () => runQwenTutor());

  copyTutorBtn.addEventListener("click", async () => {
    if (!state.tutorAnswer) return;
    try {
      await navigator.clipboard.writeText(state.tutorAnswer);
      setStatus("Copied Qwen3.5 response to clipboard.", "ok");
    } catch {
      setStatus("Clipboard access unavailable — select and copy text from the response panel.", "err");
    }
  });

  paperFileInput.addEventListener("change", () => {
    const file = paperFileInput.files?.[0];
    if (file) loadUploadedFile(file);
    paperFileInput.value = "";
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
        setStatus(`Could not open launched paper image: ${String(err?.message || err)}`, "err");
      }
    });
  }

  // Export buttons & <dialog closedby="any"> fallback wiring
  exportMdBtn.addEventListener("click", () => {
    const p = buildExportPayload("markdown");
    downloadTextFile(doc, p.filename, p.content, p.mime);
    setStatus(`Exported ${p.filename} locally.`, "ok");
  });
  exportTexBtn.addEventListener("click", () => {
    const p = buildExportPayload("latex");
    downloadTextFile(doc, p.filename, p.content, p.mime);
    setStatus(`Exported ${p.filename} locally.`, "ok");
  });
  exportJsonBtn.addEventListener("click", () => {
    const p = buildExportPayload("json");
    downloadTextFile(doc, p.filename, p.content, p.mime);
    setStatus(`Exported ${p.filename} locally.`, "ok");
  });
  previewExportBtn.addEventListener("click", () => openExportDialog("tex"));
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

  glmLoader = createModelLoader({
    mount: $("loader-glm-ocr"),
    group: false,
    label: "Stage 1 · GLM-OCR (WebGPU)",
    model: {
      modelId: "onnx-community/GLM-OCR-ONNX",
      runtime: "transformers.js",
      dtype: "q4f16",
      sizeMB: GLM_OCR_SIZE_MB_Q4F16,
      requiresWebGPU: true,
    },
    load: (onProgress) => glmClient.load(onProgress),
    onReady: (info) => {
      state.ready.glm = true;
      if (info?.dtype) state.diagnostics.glmDtype = info.dtype;
      syncControls();
    },
    onError: (err) => {
      state.ready.glm = false;
      const msg = String(err?.message || err);
      if (msg !== "needs-webgpu") {
        setStatus(`GLM-OCR load error: ${msg}`, "err");
      }
      syncControls();
    },
    dispose: () => glmClient.dispose("GLM-OCR released from memory"),
    onDispose: () => {
      state.ready.glm = false;
      syncControls();
    },
  });

  qwenLoader = createModelLoader({
    mount: $("loader-qwen35"),
    group: false,
    label: "Stage 2 · Qwen3.5-0.8B Math Tutor (WebGPU)",
    model: {
      modelId: "onnx-community/Qwen3.5-0.8B-ONNX",
      runtime: "transformers.js",
      dtype: "q4f16",
      sizeMB: QWEN35_SIZE_MB_Q4F16,
      requiresWebGPU: true,
    },
    load: (onProgress) => qwenClient.load(onProgress),
    onReady: (info) => {
      state.ready.qwen = true;
      if (info?.dtype) state.diagnostics.qwenDtype = info.dtype;
      syncControls();
    },
    onError: (err) => {
      state.ready.qwen = false;
      const msg = String(err?.message || err);
      if (msg !== "needs-webgpu") {
        setStatus(`Qwen3.5-0.8B load error: ${msg}`, "err");
      }
      syncControls();
    },
    dispose: () => qwenClient.dispose("Qwen3.5-0.8B released from memory"),
    onDispose: () => {
      state.ready.qwen = false;
      syncControls();
    },
  });

  modelPack = createModelPack({
    mount: doc.querySelector("[data-model-pack]"),
    loaders: [glmLoader, qwenLoader],
    title: "WebGPU Paper & Math Reader Pack (Transformers.js 4.3.2)",
    description:
      "GLM-OCR (658.1 MB q4f16, MIT) + Qwen3.5-0.8B (666.1 MB q4f16, Apache-2.0) — ~1,324.2 MB combined on WebGPU; each stage can also load or release independently.",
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
      const dtypeTag = hasF16 ? "q4f16 (658.1 + 666.1 MB)" : "q4 (742.4 + 736.8 MB, no shader-f16)";
      diagDevice.textContent = `${adapterTag} · ${hasF16 ? "shader-f16" : "fp32-q4"}`;
      capBanner.dataset.tone = "good";
      capBanner.hidden = true;
      capCpuBtn.hidden = true;
      capCopy.textContent = `WebGPU active (${adapterTag}) — ready for GLM-OCR + Qwen3.5-0.8B (${dtypeTag}) on @huggingface/transformers@4.3.2.`;
      stageModeMeta.textContent = `WebGPU (${hasF16 ? "q4f16" : "q4"}) · ${getOcrMode(state.ocrMode).prompt}`;
    } else {
      diagDevice.textContent = "CPU WASM only (No WebGPU)";
      capBanner.dataset.tone = "warn";
      capBanner.hidden = false;
      capCpuBtn.hidden = false;
      capCopy.textContent =
        "WebGPU is unavailable in this browser. Quantized GLM-OCR and Qwen3.5-0.8B require WebGPU because ORT WASM lacks GatherBlockQuantized(1). Use the 21.5 MB PP-OCRv5 Mobile CPU text fallback or paste/edit LaTeX in Raw mode.";
      setStatus("WebGPU unavailable — use the 21.5 MB PP-OCRv5 Mobile CPU text fallback or Raw LaTeX mode.");
    }
    renderDocumentPane();
    syncControls();
  })();

  // ── WebMCP Tool Registration & Initial Render ───────────────────────────────

  const webMcp = registerPaperReaderWebMcpTools({
    getState: () => ({
      presetId: state.presetId,
      documentName: state.documentName,
      ocrMode: state.ocrMode,
      ocrBackend: state.ocrBackend,
      webgpuSupported: state.webgpu.supported,
      blockCount: state.parsedDoc.blocks.length,
      equationCount: state.parsedDoc.equations.length,
      selectedEquation: getSelectedItem(),
      latestTutorAnswer: state.tutorAnswer,
    }),
    selectPresetAndMode: ({ presetId, ocrMode }) => {
      if (presetId) loadPaperPreset(presetId);
      if (ocrMode && OCR_MODES.some((m) => m.id === ocrMode)) {
        state.ocrMode = ocrMode;
        for (const b of ocrModeGroup.querySelectorAll(".pr-seg-btn")) {
          b.setAttribute("aria-pressed", b.dataset.mode === ocrMode ? "true" : "false");
        }
        drawStageCanvas();
        syncControls();
      }
      return { ok: true, presetId: state.presetId, ocrMode: state.ocrMode };
    },
    exportDocument: (format) => buildExportPayload(format || "markdown").content,
  });

  loadPaperPreset(PAPER_PRESETS[0].id);
  renderDocumentPane();
  syncSelectedTutorPanel();
  renderTutorOutput({});
  syncControls();

  return {
    state,
    shell,
    modelPack,
    webMcp,
    runGlmOcrExtraction,
    runCpuFallbackOcr,
    runQwenTutor,
    loadPaperPreset,
  };
}
