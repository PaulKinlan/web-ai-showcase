// Local Code Architect & Secret Scanner Controller (/showcases/code-architect/, standalone PWA: code.webai.show)
// Orchestrates 3 real off-main-thread CPU WebAssembly ONNX models via shared ../../lib/webai.js (Transformers.js 3.7.5):
//   Stage 1: ../../models/code-embeddings/worker.js          — jinaai/jina-embeddings-v2-base-code (162 MB q8, Apache-2.0)
//   Stage 2: ../../models/bert-small-pii-detection/worker.js — onnx-community/bert-small-pii-detection-ONNX (28.75 MB q8, Apache-2.0)
//   Stage 3: ./reviewer-worker.js                            — onnx-community/MNN-Pocket-0.3B-ONNX (368.5 MB int8, Apache-2.0)
//
// Zero top-level DOM access so Node 22 unit tests can import WORKER_URLS, StageWorkerClient,
// isDisposedError, yieldToMain, and registerCodeArchitectWebMcpTools cleanly.

import {
  buildGroundedReviewPrompt,
  buildPiiScanChunks,
  buildReviewAuditJson,
  buildReviewMarkdown,
  clamp,
  CODE_EMBED_DTYPE,
  CODE_EMBED_REVISION,
  CODE_EMBED_SIZE_MB,
  DEFAULT_POLICY,
  evaluateArchitectAudit,
  getReviewLens,
  getWorkspacePreset,
  MAX_UPLOAD_BYTES,
  parseCodeWorkspace,
  parseUploadedCodeFile,
  PII_DTYPE,
  PII_REVISION,
  PII_SIZE_MB,
  rankSymbolsByEmbedding,
  REVIEW_LENSES,
  REVIEWER_DTYPE,
  REVIEWER_REVISION,
  REVIEWER_SIZE_MB,
  SHARED_RUNTIME_LABEL,
  TOTAL_PACK_SIZE_MB,
  WORKSPACE_PRESETS,
} from "./architect-core.mjs";

export const WORKER_URLS = Object.freeze({
  embeddings: new URL("../../models/code-embeddings/worker.js", import.meta.url),
  pii: new URL("../../models/bert-small-pii-detection/worker.js", import.meta.url),
  reviewer: new URL("./reviewer-worker.js", import.meta.url),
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

// ── Lifecycle-Safe FIFO Stage Worker Client (with token streaming) ───────────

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
    for (const w of this._loadWaiters.splice(0)) w.reject(err);
    for (const q of this._queue.splice(0)) q.reject(err);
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

    if (msg.type === "token") {
      const entry =
        (msg.id != null && this._pending.get(msg.id)) ||
        (this._inFlight && this._inFlight.id === msg.id ? this._inFlight : null);
      if (entry && typeof entry.onToken === "function") {
        entry.onToken(msg);
      }
      return;
    }

    if (msg.type === "ready") {
      this.ready = true;
      this.readyInfo = msg;
      this._loading = false;
      for (const w of this._loadWaiters.splice(0)) w.resolve(msg);
      return;
    }

    if (msg.type === "disposed") return;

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
        for (const w of this._loadWaiters.splice(0)) w.reject(err);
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
    if (!next) return;
    this._inFlight = next;
    this._pending.set(next.id, next);
    try {
      this.worker.postMessage(next.payload, next.transfer || []);
    } catch (err) {
      this._pending.delete(next.id);
      this._inFlight = null;
      next.reject(err);
      this._drainQueue();
    }
  }

  load(onProgress = null, extra = {}) {
    if (typeof onProgress === "function") this.onProgress = onProgress;
    if (this.ready && this.readyInfo) return Promise.resolve(this.readyInfo);
    const worker = this._ensureWorker();
    const promise = new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
    });
    if (!this._loading) {
      this._loading = true;
      worker.postMessage({ type: "load", ...extra });
    }
    return promise;
  }

  request(payload, { transfer = [], onToken = null } = {}) {
    this._ensureWorker();
    const id = ++this._id;
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload: { ...payload, id }, transfer, onToken, resolve, reject });
      this._drainQueue();
    });
  }

  async dispose(reason = "Model released from memory") {
    this.disposeSeq += 1;
    const worker = this.worker;
    this._teardown(worker, makeDisposedError(reason), { sendDispose: true });
  }

  terminate() {
    this.disposeSeq += 1;
    const worker = this.worker;
    this._teardown(worker, makeDisposedError("Page closed"), { sendDispose: false });
  }
}

// ── WebMCP Imperative Tool Registration ──────────────────────────────────────

export function registerCodeArchitectWebMcpTools(handlers, customContext = null) {
  const ctx =
    customContext ||
    (typeof document !== "undefined" && document.modelContext) ||
    (typeof navigator !== "undefined" && navigator.modelContext) ||
    null;

  if (!ctx || typeof ctx.registerTool !== "function") {
    return { registered: [], cleanup() {} };
  }

  const controller = new AbortController();
  const registered = [];

  const defs = [
    {
      name: "inspect_code_architect_audit",
      description:
        "Inspect the live 3-stage Local Code Architect & Secret Scanner audit state: merge gate verdict, semantic symbol hits, secret/PII redaction count, and MNN-Pocket 0.3B review summary.",
      inputSchema: { type: "object", properties: {} },
      annotations: { readOnlyHint: true },
      execute() {
        const s = handlers.getState();
        const ev = s.evaluation;
        return {
          presetId: s.presetId,
          title: s.title,
          query: s.query,
          audited: s.audited,
          verdict: ev?.verdict || "PENDING",
          rationale: ev?.rationale || "Awaiting 3-stage audit",
          counts: ev?.counts || null,
          topSymbols: (ev?.rankedSymbols || []).slice(0, 3).map((sym) => ({
            name: sym.name,
            file: sym.file,
            line: sym.startLine,
            score: sym.score,
          })),
          reviewOutput: s.reviewOutput,
          modelsReady: s.ready,
          diagnostics: s.diagnostics,
        };
      },
    },
    {
      name: "search_workspace_symbols",
      description:
        "Switch workspace preset or run semantic symbol search over indexed functions/modules using Stage 1 Jina Code Embeddings.",
      inputSchema: {
        type: "object",
        properties: {
          presetId: { type: "string", description: "Optional software engineering preset ID." },
          query: { type: "string", description: "Natural-language or code search query." },
        },
      },
      async execute(args = {}) {
        return handlers.searchSymbols(args);
      },
    },
    {
      name: "export_code_architect_report",
      description:
        "Export the scrubbed safe unified .patch, OWASP-sanitized .md PR review report, or machine-readable .json audit.",
      inputSchema: {
        type: "object",
        properties: {
          format: { type: "string", enum: ["patch", "markdown", "json"] },
          omitRawSecrets: { type: "boolean" },
        },
      },
      annotations: { readOnlyHint: true },
      execute(args = {}) {
        return handlers.exportReport(args);
      },
    },
  ];

  for (const def of defs) {
    try {
      ctx.registerTool(def, { signal: controller.signal });
      registered.push(def.name);
    } catch {
      // Ignore duplicate registration or partial runtime support
    }
  }

  return {
    registered,
    cleanup() {
      controller.abort();
    },
  };
}

// ── Main Showcase Controller ─────────────────────────────────────────────────

export async function initCodeArchitectStudio({
  createModelLoader,
  createModelPack,
  initStudioBar,
  hydrateShowCode,
} = {}) {
  const dom = document;
  const $ = (id) => dom.getElementById(id);

  const shell = typeof initStudioBar === "function" ? initStudioBar() : { destroy() {} };
  if (typeof hydrateShowCode === "function") hydrateShowCode();

  // DOM References
  const workspaceFrame = $("workspaceFrame");
  const presetStrip = $("presetStrip");
  const codeFileInput = $("codeFileInput");
  const auditPrimaryBtn = $("auditPrimaryBtn");

  const symbolQueryInput = $("symbolQueryInput");
  const symbolSearchBtn = $("symbolSearchBtn");
  const queryChipsEl = $("queryChips");
  const rankStripEl = $("rankStrip");
  const symbolIndexMeta = $("symbolIndexMeta");

  const slugKickerEl = $("slugKicker");
  const sheetTitleEl = $("sheetTitle");
  const viewModeGroup = $("viewModeGroup");
  const diffStatsMeta = $("diffStatsMeta");
  const diffViewer = $("diffViewer");

  const editorDetails = $("editorDetails");
  const codeEditor = $("codeEditor");
  const editorCharMeta = $("editorCharMeta");
  const applyEditorBtn = $("applyEditorBtn");

  const architectStatus = $("architectStatus");
  const pipelineProgress = $("pipelineProgress");
  const hwDiagBanner = $("hwDiagBanner");

  const inspectExportBtn = $("inspectExportBtn");
  const copySafePatchBtn = $("copySafePatchBtn");
  const downloadPatchBtn = $("downloadPatchBtn");
  const downloadReviewMdBtn = $("downloadReviewMdBtn");

  const verdictBox = $("verdictBox");
  const verdictLabel = $("verdictLabel");
  const verdictMeta = $("verdictMeta");
  const verdictReason = $("verdictReason");

  const stage1PillVal = $("stage1PillVal");
  const stage2PillVal = $("stage2PillVal");
  const stage3PillVal = $("stage3PillVal");

  const lensGroup = $("lensGroup");
  const regenerateReviewBtn = $("regenerateReviewBtn");
  const reviewOutputEl = $("reviewOutput");
  const reviewTelemetryMeta = $("reviewTelemetryMeta");

  const piiThresholdInput = $("piiThresholdInput");
  const piiThresholdOut = $("piiThresholdOut");
  const maxTokensInput = $("maxTokensInput");
  const maxTokensOut = $("maxTokensOut");
  const blockOnPiiCheck = $("blockOnPiiCheck");
  const redactionStyleGroup = $("redactionStyleGroup");

  const ledgerCountMeta = $("ledgerCountMeta");
  const ledgerFilterGroup = $("ledgerFilterGroup");
  const redactAllBtn = $("redactAllBtn");
  const keepAllBtn = $("keepAllBtn");
  const resetPolicyBtn = $("resetPolicyBtn");
  const findingsList = $("findingsList");

  const diagEmbeddings = $("diagEmbeddings");
  const diagPii = $("diagPii");
  const diagReviewer = $("diagReviewer");
  const diagIntegrity = $("diagIntegrity");

  const exportDialog = $("exportDialog");
  const exportDialogCloseBtn = $("exportDialogCloseBtn");
  const exportDialogDoneBtn = $("exportDialogDoneBtn");
  const exportTabGroup = $("exportTabGroup");
  const omitRawSecretsCheck = $("omitRawSecretsCheck");
  const exportDialogPre = $("exportDialogPre");
  const dialogCopyBtn = $("dialogCopyBtn");
  const dialogDownloadPatchBtn = $("dialogDownloadPatchBtn");
  const dialogDownloadMdBtn = $("dialogDownloadMdBtn");
  const dialogDownloadJsonBtn = $("dialogDownloadJsonBtn");

  // 3 Dedicated Off-Main-Thread Workers
  const embeddingsClient = new StageWorkerClient({
    label: "Jina Code Embeddings",
    workerUrl: WORKER_URLS.embeddings,
    supportsDispose: false,
  });
  const piiClient = new StageWorkerClient({
    label: "BERT-Small PII Scanner",
    workerUrl: WORKER_URLS.pii,
    supportsDispose: true,
  });
  const reviewerClient = new StageWorkerClient({
    label: "MNN-Pocket 0.3B Reviewer",
    workerUrl: WORKER_URLS.reviewer,
    supportsDispose: true,
  });

  // Application State
  const firstPreset = WORKSPACE_PRESETS[0];
  const state = {
    presetId: firstPreset.id,
    title: firstPreset.title,
    slugLabel: firstPreset.slugLabel,
    query: firstPreset.defaultQuery,
    quickQueries: [...firstPreset.quickQueries],
    workspace: parseCodeWorkspace(firstPreset.text, "stripeWebhook.ts"),
    viewMode: "annotated", // "annotated" | "scrubbed"
    ledgerFilter: "all", // "all" | "secret" | "pii" | "symbol"
    exportTab: "patch", // "patch" | "markdown" | "json"
    omitRawSecrets: true,
    activeLineNumber: null,
    audited: false,
    running: false,
    reviewStreaming: false,
    runEpoch: 0,
    hasWebGPU: false,
    adapterDesc: "",
    ready: { embeddings: false, pii: false, reviewer: false },
    policy: { ...DEFAULT_POLICY },
    spanOverrides: {},
    symbolEmbeddings: null,
    rankedSymbols: [],
    neuralPiiSpans: [],
    evaluation: null,
    reviewOutput: "",
    diagnostics: {
      embedMs: null,
      piiMs: null,
      reviewTtftMs: null,
      reviewGenMs: null,
      reviewTokPerSec: null,
      reviewTokens: 0,
      totalMs: null,
      nanCount: 0,
    },
  };

  let studioPack = null;
  let embedLoader = null;
  let piiLoader = null;
  let reviewerLoader = null;

  // ── UI Utility Helpers ─────────────────────────────────────────────────────

  function setStatus(message, kind = "") {
    architectStatus.textContent = message;
    architectStatus.classList.remove("ok", "err");
    if (kind === "ok") architectStatus.classList.add("ok");
    if (kind === "err") architectStatus.classList.add("err");
  }

  function setProgress(pct, visible) {
    pipelineProgress.hidden = !visible;
    if (visible) pipelineProgress.value = clamp(pct, 0, 100);
  }

  function clearCustomHighlight() {
    if (typeof CSS !== "undefined" && CSS.highlights) {
      CSS.highlights.delete("ca-active-focus");
    }
  }

  function applyCustomFocusHighlight(targetEl) {
    clearCustomHighlight();
    if (!targetEl || typeof CSS === "undefined" || !CSS.highlights || typeof Highlight !== "function") {
      return;
    }
    try {
      const walker = dom.createTreeWalker(targetEl, NodeFilter.SHOW_TEXT);
      const ranges = [];
      let node = walker.nextNode();
      while (node) {
        if (node.textContent && node.textContent.trim()) {
          const r = new Range();
          r.setStart(node, 0);
          r.setEnd(node, node.textContent.length);
          ranges.push(r);
        }
        node = walker.nextNode();
      }
      if (ranges.length > 0) {
        CSS.highlights.set("ca-active-focus", new Highlight(...ranges));
      }
    } catch {
      // Ignore range errors on detached nodes
    }
  }

  function triggerBlobDownload(content, filename, mimeType) {
    const blob = new Blob([content], { type: mimeType });
    const url = URL.createObjectURL(blob);
    const a = dom.createElement("a");
    a.href = url;
    a.download = filename;
    dom.body.append(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  async function detectHardwareCapabilities() {
    let gpuAvailable = false;
    let desc = "";
    try {
      if (typeof navigator !== "undefined" && navigator.gpu) {
        const adapter = await navigator.gpu.requestAdapter();
        if (adapter) {
          gpuAvailable = true;
          const info = adapter.info || {};
          desc = [info.vendor, info.architecture].filter(Boolean).join(" ").trim() || "WebGPU adapter";
        }
      }
    } catch {
      gpuAvailable = false;
    }
    state.hasWebGPU = gpuAvailable;
    state.adapterDesc = desc;
    if (gpuAvailable) {
      hwDiagBanner.dataset.mode = "webgpu";
      hwDiagBanner.textContent =
        `Hardware: ${desc} detected · All 3 code architect stages run deterministically on shared Transformers.js 3.7.5 CPU WASM (~${TOTAL_PACK_SIZE_MB.toFixed(1)} MB, 100% Apache-2.0) with zero cloud egress.`;
    } else {
      hwDiagBanner.dataset.mode = "cpu-fallback";
      hwDiagBanner.textContent =
        `Hardware: CPU-only browser mode (no WebGPU adapter) · All 3 stages (Jina Code Embeddings + BERT-Small PII + MNN-Pocket 0.3B int8) run natively on CPU WASM (~${TOTAL_PACK_SIZE_MB.toFixed(1)} MB) with full parity.`;
    }
  }

  function recomputeEvaluation() {
    if (!state.audited) {
      state.evaluation = null;
      return;
    }
    state.evaluation = evaluateArchitectAudit({
      workspace: state.workspace,
      neuralPiiSpans: state.neuralPiiSpans,
      rankedSymbols: state.rankedSymbols,
      policy: state.policy,
      spanOverrides: state.spanOverrides,
    });
  }

  // ── Safe DOM Renderers (createElement + textContent only) ──────────────────

  function renderPresetButtons() {
    presetStrip.replaceChildren();
    for (const p of WORKSPACE_PRESETS) {
      const btn = dom.createElement("button");
      btn.type = "button";
      btn.className = "ca-preset-btn";
      btn.dataset.presetId = p.id;
      btn.setAttribute("aria-pressed", String(state.presetId === p.id));
      const strong = dom.createElement("strong");
      strong.textContent = p.label;
      const span = dom.createElement("span");
      span.textContent = p.tag;
      btn.append(strong, span);
      btn.addEventListener("click", () => {
        loadWorkspace({
          presetId: p.id,
          title: p.title,
          slugLabel: p.slugLabel,
          query: p.defaultQuery,
          quickQueries: [...p.quickQueries],
          text: p.text,
          filename: `${p.id}.diff`,
          autoAuditIfReady: true,
        });
      });
      presetStrip.append(btn);
    }
  }

  function renderQueryChips() {
    queryChipsEl.replaceChildren();
    for (const q of state.quickQueries) {
      const btn = dom.createElement("button");
      btn.type = "button";
      btn.className = "ca-chip-btn";
      btn.textContent = q;
      btn.addEventListener("click", () => {
        state.query = q;
        symbolQueryInput.value = q;
        if (state.symbolEmbeddings && state.ready.embeddings) {
          void runSemanticQueryOnly();
        }
      });
      queryChipsEl.append(btn);
    }
  }

  function renderRankStrip() {
    rankStripEl.replaceChildren();
    if (!state.rankedSymbols.length) {
      symbolIndexMeta.textContent =
        `${state.workspace.symbols.length} symbols parsed · run audit to embed`;
      return;
    }
    symbolIndexMeta.textContent =
      `${state.rankedSymbols.length} symbols indexed (768-d cosine) · ${state.diagnostics.embedMs ?? 0} ms`;

    const topScore = state.rankedSymbols[0]?.score ?? 0;
    for (let i = 0; i < Math.min(3, state.rankedSymbols.length); i += 1) {
      const sym = state.rankedSymbols[i];
      const btn = dom.createElement("button");
      btn.type = "button";
      btn.className = "ca-rank-hit";
      btn.dataset.symbolId = sym.id;
      btn.dataset.top = String(i === 0 && topScore > 0);

      const scoreSpan = dom.createElement("span");
      scoreSpan.className = "ca-rank-score";
      scoreSpan.textContent = sym.score.toFixed(2);

      const labelSpan = dom.createElement("span");
      labelSpan.textContent = `${sym.name} · L${sym.startLine}`;

      btn.append(scoreSpan, labelSpan);
      btn.addEventListener("click", () => focusLineInDiff(sym.startLine));
      rankStripEl.append(btn);
    }
  }

  function renderLineWithMarks(cellEl, line, lineFindings) {
    if (!lineFindings.length) {
      cellEl.textContent = line.text || " ";
      return;
    }
    let cursor = 0;
    const text = line.text;
    for (const sp of lineFindings) {
      const relStart = clamp(sp.start - line.start, 0, text.length);
      const relEnd = clamp(sp.end - line.start, relStart, text.length);
      if (relStart > cursor) {
        cellEl.append(dom.createTextNode(text.slice(cursor, relStart)));
      }
      const mark = dom.createElement("mark");
      mark.className = sp.category === "secret" ? "ca-mark-secret" : "ca-mark-pii";
      mark.dataset.findingId = sp.id;
      mark.dataset.redacted = String(sp.redacted);
      mark.textContent = text.slice(relStart, relEnd);

      const badge = dom.createElement("span");
      badge.className = "ca-mark-badge";
      badge.textContent = sp.redacted ? sp.entity : `${sp.entity} (KEPT)`;
      mark.append(badge);
      cellEl.append(mark);
      cursor = relEnd;
    }
    if (cursor < text.length) {
      cellEl.append(dom.createTextNode(text.slice(cursor)));
    }
  }

  function renderDiffView() {
    slugKickerEl.textContent = state.slugLabel;
    sheetTitleEl.textContent = state.title;
    diffStatsMeta.textContent =
      `${state.workspace.files.length} file${state.workspace.files.length === 1 ? "" : "s"} · ` +
      `${state.workspace.symbols.length} symbols · ${state.workspace.lines.length} lines`;

    diffViewer.replaceChildren();

    if (state.viewMode === "scrubbed") {
      if (!state.audited || !state.evaluation) {
        const banner = dom.createElement("div");
        banner.className = "ca-safe-banner";
        banner.textContent =
          "Run the 3-stage audit above to generate the verified Scrubbed Safe Patch. Zero synthetic redactions are ever shown.";
        diffViewer.append(banner);
        const pre = dom.createElement("pre");
        pre.className = "ca-safe-pre";
        pre.textContent = state.workspace.text;
        diffViewer.append(pre);
        return;
      }

      const ev = state.evaluation;
      const banner = dom.createElement("div");
      banner.className = "ca-safe-banner";
      banner.dataset.verdict = ev.verdictKey;
      const strong = dom.createElement("strong");
      strong.textContent =
        ev.counts.redactedCount > 0
          ? `Scrubbed Safe Patch — ${ev.counts.redactedCount} secret/PII span${ev.counts.redactedCount === 1 ? "" : "s"} safely redacted before Stage 3 review`
          : "Clean Patch — zero hardcoded secrets or PII required redaction";
      banner.append(strong);
      diffViewer.append(banner);

      const pre = dom.createElement("pre");
      pre.className = "ca-safe-pre";
      pre.id = "safePatchPreview";
      pre.textContent = ev.scrubbedPatch;
      diffViewer.append(pre);
      return;
    }

    // Annotated diff/source view
    const findings = state.audited && state.evaluation ? state.evaluation.findings : [];
    const topSym = state.rankedSymbols[0] || null;

    for (const line of state.workspace.lines) {
      const row = dom.createElement("div");
      row.className = "ca-diff-line";
      row.dataset.lineNumber = String(line.lineNumber);
      row.dataset.kind = line.kind;

      const lineFindings = findings.filter((f) => f.start >= line.start && f.start < line.end);
      if (lineFindings.some((f) => f.category === "secret")) {
        row.dataset.hasSecret = "true";
      }
      if (topSym && line.lineNumber >= topSym.startLine && line.lineNumber <= topSym.endLine) {
        row.dataset.topSymbol = "true";
      }
      if (state.activeLineNumber === line.lineNumber) {
        row.dataset.active = "true";
      }

      const ln = dom.createElement("span");
      ln.className = "ca-ln";
      ln.textContent = String(line.lineNumber);

      const cell = dom.createElement("span");
      cell.className = "ca-code-cell";
      renderLineWithMarks(cell, line, lineFindings);

      row.append(ln, cell);
      diffViewer.append(row);
    }
  }

  function focusLineInDiff(lineNumber) {
    state.activeLineNumber = lineNumber;
    if (state.viewMode !== "annotated") {
      state.viewMode = "annotated";
      syncControls();
    }
    renderDiffView();
    const target = diffViewer.querySelector(`[data-line-number="${lineNumber}"]`);
    if (target) {
      target.scrollIntoView({ behavior: "smooth", block: "center" });
      applyCustomFocusHighlight(target.querySelector(".ca-code-cell") || target);
    }
  }

  function renderVerdictAndReview() {
    if (!state.audited || !state.evaluation) {
      verdictBox.dataset.verdict = "pending";
      verdictLabel.textContent = "AWAITING AUDIT";
      const readyCount = [state.ready.embeddings, state.ready.pii, state.ready.reviewer].filter(Boolean).length;
      verdictReason.textContent =
        readyCount === 3
          ? "No synthetic findings shown. Click Run 3-Stage PR Audit above to execute all 3 local ONNX stages."
          : "No synthetic findings shown. Click Download & Audit PR above to execute all 3 local ONNX stages.";
      verdictMeta.textContent = `${readyCount}/3 models ready`;
      stage1PillVal.textContent = `${state.workspace.symbols.length} parsed`;
      stage2PillVal.textContent = "Idle";
      stage3PillVal.textContent = "Idle";
    } else {
      const ev = state.evaluation;
      verdictBox.dataset.verdict = ev.verdictKey;
      verdictLabel.textContent = ev.verdict;
      verdictReason.textContent = ev.rationale;
      verdictMeta.textContent = `${state.diagnostics.totalMs ?? 0} ms · ${state.diagnostics.nanCount} NaN`;
      stage1PillVal.textContent = `${ev.counts.symbolCount} sym · ${state.diagnostics.embedMs ?? 0} ms`;
      stage2PillVal.textContent = `${ev.counts.secretCount} sec · ${ev.counts.piiCount} PII`;
      stage3PillVal.textContent = state.diagnostics.reviewTokPerSec
        ? `${state.diagnostics.reviewTokPerSec} tok/s`
        : state.reviewStreaming
          ? "Streaming…"
          : "Ready";
    }

    if (state.reviewOutput) {
      reviewOutputEl.textContent = state.reviewOutput;
      reviewOutputEl.dataset.empty = "false";
    } else if (state.reviewStreaming) {
      reviewOutputEl.textContent = "Streaming grounded review tokens from MNN-Pocket 0.3B int8…";
      reviewOutputEl.dataset.empty = "false";
    } else {
      reviewOutputEl.textContent =
        "Stage 3 MNN-Pocket 0.3B streams grounded PR review bullets here using Stage 1 retrieved symbols and the Stage 2 scrubbed diff.";
      reviewOutputEl.dataset.empty = "true";
    }

    reviewTelemetryMeta.textContent = state.diagnostics.reviewTokPerSec
      ? `${state.diagnostics.reviewTokens} tok · TTFT ${state.diagnostics.reviewTtftMs} ms · ${state.diagnostics.reviewTokPerSec} tok/s`
      : `Lens: ${getReviewLens(state.policy.reviewLens).label} · Max ${state.policy.maxReviewTokens} tok`;
  }

  function renderFindingsLedger() {
    findingsList.replaceChildren();
    if (!state.audited || !state.evaluation) {
      ledgerCountMeta.textContent = "0 findings";
      const li = dom.createElement("li");
      li.className = "ca-ledger-empty";
      li.textContent =
        "Run a 3-stage PR audit above to inspect hardcoded secrets, neural PII spans, and cosine-ranked symbols.";
      findingsList.append(li);
      return;
    }

    const ev = state.evaluation;
    const filter = state.ledgerFilter;
    const showSymbols = filter === "symbol";

    if (showSymbols) {
      ledgerCountMeta.textContent = `${ev.rankedSymbols.length} symbols`;
      if (!ev.rankedSymbols.length) {
        const li = dom.createElement("li");
        li.className = "ca-ledger-empty";
        li.textContent = "No code symbols indexed yet.";
        findingsList.append(li);
        return;
      }
      for (const sym of ev.rankedSymbols) {
        const li = dom.createElement("li");
        li.className = "ca-finding-item";
        li.dataset.category = "symbol";

        const head = dom.createElement("div");
        head.className = "ca-finding-head";
        const tag = dom.createElement("span");
        tag.className = "ca-inline-tag ca-tag-good";
        tag.textContent = `${sym.kind.toUpperCase()} · COSINE ${sym.score.toFixed(3)}`;
        const loc = dom.createElement("span");
        loc.className = "ca-card-meta";
        loc.textContent = `${sym.file}:${sym.startLine}-${sym.endLine}`;
        head.append(tag, loc);

        const ex = dom.createElement("p");
        ex.className = "ca-finding-excerpt";
        ex.textContent = sym.name;

        const actions = dom.createElement("div");
        actions.className = "ca-finding-actions";
        const focusBtn = dom.createElement("button");
        focusBtn.type = "button";
        focusBtn.className = "secondary";
        focusBtn.textContent = `Focus Line ${sym.startLine}`;
        focusBtn.addEventListener("click", () => focusLineInDiff(sym.startLine));
        actions.append(focusBtn);

        li.append(head, ex, actions);
        findingsList.append(li);
      }
      return;
    }

    const filtered = ev.findings.filter((f) => filter === "all" || f.category === filter);
    ledgerCountMeta.textContent = `${filtered.length} finding${filtered.length === 1 ? "" : "s"}`;

    if (!filtered.length) {
      const li = dom.createElement("li");
      li.className = "ca-ledger-empty";
      li.textContent =
        filter === "all"
          ? "Zero hardcoded secrets or neural PII spans found across this diff."
          : `No ${filter} findings at current threshold.`;
      findingsList.append(li);
      return;
    }

    for (const f of filtered) {
      const li = dom.createElement("li");
      li.className = "ca-finding-item";
      li.dataset.category = f.category;

      const head = dom.createElement("div");
      head.className = "ca-finding-head";
      const tag = dom.createElement("span");
      tag.className = f.category === "secret" ? "ca-inline-tag ca-tag-bad" : "ca-inline-tag ca-tag-accent";
      tag.textContent = `${f.entity} · ${f.score.toFixed(2)}`;
      const loc = dom.createElement("span");
      loc.className = "ca-card-meta";
      loc.textContent = `${f.file}:L${f.lineNumber} · ${String(f.source || "").startsWith("deterministic-") ? "Rule" : "BERT-PII"}`;
      head.append(tag, loc);

      const ex = dom.createElement("p");
      ex.className = "ca-finding-excerpt";
      ex.textContent = f.redacted ? `${f.text}  ->  ${f.replacement}` : `${f.text}  (KEPT)`;

      const actions = dom.createElement("div");
      actions.className = "ca-finding-actions";

      const focusBtn = dom.createElement("button");
      focusBtn.type = "button";
      focusBtn.className = "secondary";
      focusBtn.textContent = "Focus in Diff";
      focusBtn.addEventListener("click", () => focusLineInDiff(f.lineNumber));

      const toggleBtn = dom.createElement("button");
      toggleBtn.type = "button";
      toggleBtn.className = "secondary";
      toggleBtn.textContent = f.redacted ? "Keep Raw" : "Redact Span";
      toggleBtn.addEventListener("click", () => {
        state.spanOverrides[f.id] = f.redacted ? "keep" : "redact";
        refreshAllViews();
      });

      actions.append(focusBtn, toggleBtn);
      li.append(head, ex, actions);
      findingsList.append(li);
    }
  }

  function renderDiagnostics() {
    diagEmbeddings.textContent = state.ready.embeddings
      ? `Ready (q8 WASM${state.diagnostics.embedMs != null ? ` · ${state.diagnostics.embedMs} ms` : ""})`
      : "Not loaded";
    diagPii.textContent = state.ready.pii
      ? `Ready (q8 WASM${state.diagnostics.piiMs != null ? ` · ${state.diagnostics.piiMs} ms` : ""})`
      : "Not loaded";
    diagReviewer.textContent = state.ready.reviewer
      ? `Ready (int8 WASM${state.diagnostics.reviewTokPerSec != null ? ` · ${state.diagnostics.reviewTokPerSec} tok/s` : ""})`
      : "Not loaded";
    diagIntegrity.textContent = `${state.diagnostics.nanCount} NaN · ${SHARED_RUNTIME_LABEL}`;
  }

  function buildActiveExportText() {
    if (state.exportTab === "patch") {
      return state.evaluation?.scrubbedPatch || state.workspace.text;
    }
    if (state.exportTab === "markdown") {
      return buildReviewMarkdown({
        title: state.title,
        query: state.query,
        evaluation: state.evaluation,
        reviewOutput: state.reviewOutput,
        diagnostics: state.diagnostics,
        omitRawSecrets: state.omitRawSecrets,
      });
    }
    return buildReviewAuditJson({
      title: state.title,
      presetId: state.presetId,
      query: state.query,
      evaluation: state.evaluation,
      policy: state.policy,
      reviewOutput: state.reviewOutput,
      diagnostics: state.diagnostics,
      omitRawSecrets: state.omitRawSecrets,
    });
  }

  function refreshExportDialog() {
    for (const btn of exportTabGroup.querySelectorAll("[data-export-tab]")) {
      btn.setAttribute("aria-pressed", String(btn.dataset.exportTab === state.exportTab));
    }
    omitRawSecretsCheck.checked = state.omitRawSecrets;
    exportDialogPre.textContent = buildActiveExportText();
  }

  function syncControls() {
    const allReady = state.ready.embeddings && state.ready.pii && state.ready.reviewer;
    auditPrimaryBtn.disabled = state.running;
    auditPrimaryBtn.textContent = state.running
      ? "Running 3-Stage Audit…"
      : allReady
        ? "Run 3-Stage PR Audit"
        : `Download & Audit PR (~${TOTAL_PACK_SIZE_MB.toFixed(1)} MB)`;

    symbolSearchBtn.disabled = state.running || !state.ready.embeddings;
    regenerateReviewBtn.disabled = state.running || !state.audited || !state.ready.reviewer;

    copySafePatchBtn.disabled = !state.audited;
    downloadPatchBtn.disabled = !state.audited;
    downloadReviewMdBtn.disabled = !state.audited;
    redactAllBtn.disabled = !state.audited || !(state.evaluation?.findings?.length > 0);
    keepAllBtn.disabled = !state.audited || !(state.evaluation?.findings?.length > 0);

    for (const btn of presetStrip.querySelectorAll("[data-preset-id]")) {
      btn.setAttribute("aria-pressed", String(btn.dataset.presetId === state.presetId));
    }
    for (const btn of viewModeGroup.querySelectorAll("[data-view-mode]")) {
      btn.setAttribute("aria-pressed", String(btn.dataset.viewMode === state.viewMode));
    }
    for (const btn of ledgerFilterGroup.querySelectorAll("[data-filter]")) {
      btn.setAttribute("aria-pressed", String(btn.dataset.filter === state.ledgerFilter));
    }
    for (const btn of lensGroup.querySelectorAll("[data-lens]")) {
      btn.setAttribute("aria-pressed", String(btn.dataset.lens === state.policy.reviewLens));
    }
    for (const btn of redactionStyleGroup.querySelectorAll("[data-redaction-style]")) {
      btn.setAttribute("aria-pressed", String(btn.dataset.redactionStyle === state.policy.redactionStyle));
    }

    piiThresholdInput.value = state.policy.piiThreshold.toFixed(2);
    piiThresholdOut.textContent = state.policy.piiThreshold.toFixed(2);
    maxTokensInput.value = String(state.policy.maxReviewTokens);
    maxTokensOut.textContent = `${state.policy.maxReviewTokens}`;
    blockOnPiiCheck.checked = state.policy.blockOnPii;
  }

  function refreshAllViews() {
    recomputeEvaluation();
    renderRankStrip();
    renderDiffView();
    renderVerdictAndReview();
    renderFindingsLedger();
    renderDiagnostics();
    syncControls();
    if (exportDialog.open) refreshExportDialog();
  }

  // ── Workspace Loading ──────────────────────────────────────────────────────

  function loadWorkspace({
    presetId,
    title,
    slugLabel,
    query,
    quickQueries,
    text,
    filename = "workspace.diff",
    autoAuditIfReady = false,
  }) {
    state.runEpoch += 1;
    state.presetId = presetId;
    state.title = title;
    state.slugLabel = slugLabel;
    state.query = query || "security bugs hardcoded secrets and performance risks";
    state.quickQueries = quickQueries || [
      "security bugs and SQL injection risks",
      "hardcoded API keys and authentication tokens",
      "performance bottleneck or memory leak",
    ];
    state.workspace = parseCodeWorkspace(text, filename);
    state.audited = false;
    state.activeLineNumber = null;
    state.spanOverrides = {};
    state.symbolEmbeddings = null;
    state.rankedSymbols = [];
    state.neuralPiiSpans = [];
    state.evaluation = null;
    state.reviewOutput = "";
    state.diagnostics = {
      embedMs: null,
      piiMs: null,
      reviewTtftMs: null,
      reviewGenMs: null,
      reviewTokPerSec: null,
      reviewTokens: 0,
      totalMs: null,
      nanCount: 0,
    };

    symbolQueryInput.value = state.query;
    codeEditor.value = state.workspace.text;
    editorCharMeta.textContent = `${state.workspace.text.length} chars · ${state.workspace.lines.length} lines`;
    clearCustomHighlight();
    renderQueryChips();
    refreshAllViews();

    const allReady = state.ready.embeddings && state.ready.pii && state.ready.reviewer;
    if (autoAuditIfReady && allReady) {
      void runFullArchitectAudit();
    } else {
      setStatus(
        allReady
          ? `Loaded "${title}" (${state.workspace.symbols.length} symbols). Click Run 3-Stage PR Audit.`
          : `Loaded "${title}". Click Download & Audit PR (~${TOTAL_PACK_SIZE_MB.toFixed(1)} MB) to run all 3 local ONNX models.`,
      );
    }
  }

  // ── 3-Stage Off-Main-Thread Inference Pipeline ─────────────────────────────

  async function ensureAllModelsReady() {
    if (state.ready.embeddings && state.ready.pii && state.ready.reviewer) return;
    if (studioPack && typeof studioPack.triggerPrimaryAction === "function") {
      await studioPack.triggerPrimaryAction();
    } else {
      if (!state.ready.embeddings && embedLoader?.load) await embedLoader.load();
      if (!state.ready.pii && piiLoader?.load) await piiLoader.load();
      if (!state.ready.reviewer && reviewerLoader?.load) await reviewerLoader.load();
    }
    if (!state.ready.embeddings || !state.ready.pii || !state.ready.reviewer) {
      throw new Error("One or more local ONNX models did not finish loading.");
    }
  }

  async function runSemanticQueryOnly() {
    const query = symbolQueryInput.value.trim();
    if (!query || !state.symbolEmbeddings || !state.ready.embeddings || state.running) return;
    state.query = query;
    const myEpoch = state.runEpoch;
    try {
      setStatus(`Stage 1 · Embedding semantic query "${query}" with Jina Code Embeddings…`);
      const qRes = await embeddingsClient.request({ type: "run", texts: [query] });
      if (myEpoch !== state.runEpoch) return;
      const qVec = qRes.embeddings?.[0];
      if (qVec) {
        const qNaN = qVec.filter((v) => !Number.isFinite(v)).length;
        state.diagnostics.nanCount += qNaN;
        state.rankedSymbols = rankSymbolsByEmbedding(
          state.workspace.symbols,
          state.symbolEmbeddings,
          qVec,
        );
        refreshAllViews();
        const top = state.rankedSymbols[0];
        if (top) {
          focusLineInDiff(top.startLine);
          setStatus(
            `Semantic search matched "${top.name}" (${top.file}:L${top.startLine}, cosine ${top.score.toFixed(3)}) in ${qRes.ms} ms.`,
            "ok",
          );
        }
      }
    } catch (err) {
      if (!isDisposedError(err)) {
        setStatus(`Semantic query failed: ${String(err?.message || err)}`, "err");
      }
    }
  }

  async function runStage3ReviewOnly() {
    if (!state.audited || !state.evaluation || !state.ready.reviewer || state.running) return null;
    const myEpoch = ++state.runEpoch;
    state.running = true;
    state.reviewStreaming = true;
    state.reviewOutput = "";
    syncControls();
    renderVerdictAndReview();

    try {
      const promptSpec = buildGroundedReviewPrompt({
        title: state.title,
        query: state.query,
        lensId: state.policy.reviewLens,
        evaluation: state.evaluation,
        topSymbols: state.rankedSymbols,
      });
      setProgress(55, true);
      setStatus(
        `Stage 3 · Streaming "${promptSpec.lens.label}" review from MNN-Pocket 0.3B int8 (redacted diff only)…`,
      );
      await yieldToMain();

      const revRes = await reviewerClient.request(
        {
          type: "generate",
          systemPrompt: promptSpec.systemPrompt,
          prompt: promptSpec.userPrompt,
          maxNewTokens: state.policy.maxReviewTokens,
        },
        {
          onToken: (tok) => {
            if (myEpoch !== state.runEpoch) return;
            state.reviewOutput = tok.raw || "";
            reviewOutputEl.textContent = state.reviewOutput;
            reviewOutputEl.dataset.empty = "false";
            reviewTelemetryMeta.textContent = `Streaming ${tok.tokenCount} chunks · TTFT ${tok.ttftMs} ms`;
          },
        },
      );
      if (myEpoch !== state.runEpoch) return null;

      state.reviewOutput = revRes.output || state.reviewOutput;
      state.diagnostics.reviewTtftMs = revRes.ttftMs ?? 0;
      state.diagnostics.reviewGenMs = revRes.genMs ?? 0;
      state.diagnostics.reviewTokPerSec = revRes.decodeTokPerSec ?? 0;
      state.diagnostics.reviewTokens = revRes.generatedTokens ?? 0;
      state.diagnostics.nanCount += revRes.nanCount ?? 0;
      state.diagnostics.totalMs =
        (state.diagnostics.embedMs ?? 0) +
        (state.diagnostics.piiMs ?? 0) +
        (state.diagnostics.reviewGenMs ?? 0);

      setProgress(100, true);
      state.reviewStreaming = false;
      refreshAllViews();
      setStatus(
        `Stage 3 review complete (${revRes.generatedTokens} tok · ${revRes.decodeTokPerSec} tok/s · TTFT ${revRes.ttftMs} ms · ${state.diagnostics.nanCount} NaN).`,
        "ok",
      );
      return revRes;
    } catch (err) {
      state.reviewStreaming = false;
      if (!isDisposedError(err)) {
        setStatus(`Local PR reviewer failed: ${String(err?.message || err)}`, "err");
      }
      return null;
    } finally {
      if (myEpoch === state.runEpoch) {
        state.running = false;
        state.reviewStreaming = false;
        setProgress(0, false);
        syncControls();
      }
    }
  }

  async function runFullArchitectAudit() {
    if (state.running) return null;
    const myEpoch = ++state.runEpoch;
    state.running = true;
    state.query = symbolQueryInput.value.trim() || state.query;
    syncControls();

    try {
      setProgress(8, true);
      setStatus("Preparing 3-stage CPU WASM models (Jina Code + BERT-Small PII + MNN-Pocket 0.3B)…");
      await ensureAllModelsReady();
      if (myEpoch !== state.runEpoch) return null;

      // Stage 1: Semantic Symbol Indexing with Jina Code Embeddings (162 MB q8 CPU WASM)
      setProgress(32, true);
      setStatus(
        `Stage 1/3 · Indexing ${state.workspace.symbols.length} symbols with Jina Code Embeddings (768-d q8 WASM)…`,
      );
      await yieldToMain();
      const textsToEmbed = [state.query, ...state.workspace.symbols.map((s) => s.embedText)];
      const embedRes = await embeddingsClient.request({ type: "run", texts: textsToEmbed });
      if (myEpoch !== state.runEpoch) return null;

      const allVecs = embedRes.embeddings || [];
      let embedNaN = 0;
      for (const vec of allVecs) {
        for (const v of vec) {
          if (!Number.isFinite(v)) embedNaN += 1;
        }
      }
      const queryVec = allVecs[0] || [];
      const symVecs = allVecs.slice(1);
      state.symbolEmbeddings = symVecs;
      state.rankedSymbols = rankSymbolsByEmbedding(state.workspace.symbols, symVecs, queryVec);

      // Stage 2: Chunked BERT-Small 49-Label PII + Explicit Deterministic Secret Rules (28.75 MB q8 WASM)
      setProgress(58, true);
      setStatus("Stage 2/3 · Scanning diff & comments with BERT-Small 49-Label PII + deterministic secret guard…");
      await yieldToMain();
      const chunks = buildPiiScanChunks(state.workspace.text);
      const collectedNeuralSpans = [];
      let piiTotalMs = 0;
      let piiNaN = 0;
      for (const chunk of chunks) {
        const res = await piiClient.request({
          type: "analyze",
          text: chunk.text,
          minScore: 0.35, // Capture down to lowest slider bound for instant 0 ms refiltering
        });
        if (myEpoch !== state.runEpoch) return null;
        piiTotalMs += res.ms ?? 0;
        piiNaN += res.nanCount ?? 0;
        const spans = res.allSpans || res.spans || [];
        for (const sp of spans) {
          collectedNeuralSpans.push({
            ...sp,
            start: Number(sp.start) + chunk.start,
            end: Number(sp.end) + chunk.start,
          });
        }
        await yieldToMain();
      }

      state.neuralPiiSpans = collectedNeuralSpans;
      state.audited = true;
      state.spanOverrides = {};
      state.diagnostics.embedMs = embedRes.ms ?? 0;
      state.diagnostics.piiMs = piiTotalMs;
      state.diagnostics.nanCount = embedNaN + piiNaN;
      recomputeEvaluation();
      renderRankStrip();
      renderDiffView();
      renderFindingsLedger();

      // Stage 3: Grounded Streaming PR Review with MNN-Pocket 0.3B int8 (368.5 MB CPU WASM)
      const promptSpec = buildGroundedReviewPrompt({
        title: state.title,
        query: state.query,
        lensId: state.policy.reviewLens,
        evaluation: state.evaluation,
        topSymbols: state.rankedSymbols,
      });

      setProgress(76, true);
      state.reviewStreaming = true;
      state.reviewOutput = "";
      renderVerdictAndReview();
      setStatus(
        "Stage 3/3 · Streaming grounded PR review from MNN-Pocket 0.3B int8 (secrets redacted before prompt)…",
      );
      await yieldToMain();

      const revRes = await reviewerClient.request(
        {
          type: "generate",
          systemPrompt: promptSpec.systemPrompt,
          prompt: promptSpec.userPrompt,
          maxNewTokens: state.policy.maxReviewTokens,
        },
        {
          onToken: (tok) => {
            if (myEpoch !== state.runEpoch) return;
            state.reviewOutput = tok.raw || "";
            reviewOutputEl.textContent = state.reviewOutput;
            reviewOutputEl.dataset.empty = "false";
            reviewTelemetryMeta.textContent = `Streaming ${tok.tokenCount} chunks · TTFT ${tok.ttftMs} ms`;
          },
        },
      );
      if (myEpoch !== state.runEpoch) return null;

      state.reviewStreaming = false;
      state.reviewOutput = revRes.output || state.reviewOutput;
      state.diagnostics.reviewTtftMs = revRes.ttftMs ?? 0;
      state.diagnostics.reviewGenMs = revRes.genMs ?? 0;
      state.diagnostics.reviewTokPerSec = revRes.decodeTokPerSec ?? 0;
      state.diagnostics.reviewTokens = revRes.generatedTokens ?? 0;
      state.diagnostics.nanCount += revRes.nanCount ?? 0;
      state.diagnostics.totalMs =
        (state.diagnostics.embedMs ?? 0) +
        (state.diagnostics.piiMs ?? 0) +
        (state.diagnostics.reviewGenMs ?? 0);

      setProgress(100, true);
      refreshAllViews();
      const ev = state.evaluation;
      setStatus(
        `3-Stage PR Audit complete in ${state.diagnostics.totalMs} ms (${state.diagnostics.nanCount} NaN) · ` +
          `Gate: ${ev.verdict} · ${ev.counts.secretCount} secrets, ${ev.counts.piiCount} PII · ` +
          `MNN-Pocket ${state.diagnostics.reviewTokPerSec} tok/s.`,
        ev.verdictKey === "pass" ? "ok" : "",
      );
      return ev;
    } catch (err) {
      state.reviewStreaming = false;
      if (!isDisposedError(err)) {
        setStatus(`3-Stage PR Audit failed: ${String(err?.message || err)}`, "err");
      }
      return null;
    } finally {
      if (myEpoch === state.runEpoch) {
        state.running = false;
        state.reviewStreaming = false;
        setProgress(0, false);
        syncControls();
      }
    }
  }

  // ── Export & File Upload Handlers ──────────────────────────────────────────

  async function copySafePatch() {
    const out = state.evaluation?.scrubbedPatch || state.workspace.text;
    if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
      try {
        await navigator.clipboard.writeText(out);
        setStatus("Copied scrubbed safe patch to clipboard.", "ok");
        return;
      } catch {
        // Fall through
      }
    }
    setStatus("Clipboard write unavailable — use Download .patch instead.", "err");
  }

  function slugFilePart() {
    return state.presetId.replace(/[^a-z0-9-]+/gi, "-").toLowerCase() || "workspace";
  }

  function downloadSafePatch() {
    const name = `code-architect-safe-${slugFilePart()}.patch`;
    triggerBlobDownload(
      state.evaluation?.scrubbedPatch || state.workspace.text,
      name,
      "text/x-diff; charset=utf-8",
    );
    setStatus(`Downloaded scrubbed safe patch (${name}).`, "ok");
  }

  function downloadReviewMd() {
    const name = `code-architect-review-${slugFilePart()}.md`;
    const md = buildReviewMarkdown({
      title: state.title,
      query: state.query,
      evaluation: state.evaluation,
      reviewOutput: state.reviewOutput,
      diagnostics: state.diagnostics,
      omitRawSecrets: state.omitRawSecrets,
    });
    triggerBlobDownload(md, name, "text/markdown; charset=utf-8");
    setStatus(`Downloaded OWASP-safe PR review report (${name}).`, "ok");
  }

  function downloadAuditJson() {
    const name = `code-architect-audit-${slugFilePart()}.json`;
    const json = buildReviewAuditJson({
      title: state.title,
      presetId: state.presetId,
      query: state.query,
      evaluation: state.evaluation,
      policy: state.policy,
      reviewOutput: state.reviewOutput,
      diagnostics: state.diagnostics,
      omitRawSecrets: state.omitRawSecrets,
    });
    triggerBlobDownload(json, name, "application/json; charset=utf-8");
    setStatus(`Downloaded OWASP-safe audit JSON (${name}).`, "ok");
  }

  async function loadUploadedFile(file) {
    if (!file) return;
    if (file.size > MAX_UPLOAD_BYTES) {
      setStatus(
        `File "${file.name}" exceeds the ${Math.round(MAX_UPLOAD_BYTES / 1024)} KB local workspace limit.`,
        "err",
      );
      return;
    }
    try {
      const raw = await file.text();
      const parsed = parseUploadedCodeFile(raw, file.name);
      if (!parsed) {
        setStatus(`"${file.name}" contained no readable source code or diff lines.`, "err");
        return;
      }
      loadWorkspace({
        presetId: "custom",
        title: file.name,
        slugLabel: "LOCAL FILE · ZERO EGRESS",
        query: "security bugs hardcoded secrets and refactor opportunities",
        text: parsed,
        filename: file.name,
        autoAuditIfReady: true,
      });
    } catch (err) {
      setStatus(`Could not read "${file.name}": ${String(err?.message || err)}`, "err");
    }
  }

  // ── UI Event Wiring ────────────────────────────────────────────────────────

  auditPrimaryBtn.addEventListener("click", () => {
    void runFullArchitectAudit();
  });

  symbolSearchBtn.addEventListener("click", () => {
    void runSemanticQueryOnly();
  });

  symbolQueryInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      void runSemanticQueryOnly();
    }
  });

  regenerateReviewBtn.addEventListener("click", () => {
    void runStage3ReviewOnly();
  });

  for (const btn of viewModeGroup.querySelectorAll("[data-view-mode]")) {
    btn.addEventListener("click", () => {
      state.viewMode = btn.dataset.viewMode === "scrubbed" ? "scrubbed" : "annotated";
      clearCustomHighlight();
      renderDiffView();
      syncControls();
    });
  }

  for (const btn of ledgerFilterGroup.querySelectorAll("[data-filter]")) {
    btn.addEventListener("click", () => {
      state.ledgerFilter = btn.dataset.filter || "all";
      renderFindingsLedger();
      syncControls();
    });
  }

  for (const btn of lensGroup.querySelectorAll("[data-lens]")) {
    btn.addEventListener("click", () => {
      state.policy.reviewLens = btn.dataset.lens || "security";
      renderVerdictAndReview();
      syncControls();
    });
  }

  for (const btn of redactionStyleGroup.querySelectorAll("[data-redaction-style]")) {
    btn.addEventListener("click", () => {
      state.policy.redactionStyle = btn.dataset.redactionStyle === "mask" ? "mask" : "typed";
      refreshAllViews();
    });
  }

  piiThresholdInput.addEventListener("input", () => {
    state.policy.piiThreshold = clamp(Number(piiThresholdInput.value), 0.35, 0.95);
    refreshAllViews();
  });

  maxTokensInput.addEventListener("input", () => {
    state.policy.maxReviewTokens = clamp(Math.round(Number(maxTokensInput.value)), 64, 240);
    renderVerdictAndReview();
    syncControls();
  });

  blockOnPiiCheck.addEventListener("change", () => {
    state.policy.blockOnPii = blockOnPiiCheck.checked;
    refreshAllViews();
  });

  redactAllBtn.addEventListener("click", () => {
    state.spanOverrides = {};
    refreshAllViews();
    setStatus("Enabled redaction for all detected secrets and neural PII spans.");
  });

  keepAllBtn.addEventListener("click", () => {
    if (!state.evaluation) return;
    for (const f of state.evaluation.findings) {
      state.spanOverrides[f.id] = "keep";
    }
    refreshAllViews();
    setStatus("Temporarily kept all detected spans unredacted for local inspection.");
  });

  resetPolicyBtn.addEventListener("click", () => {
    state.policy = { ...DEFAULT_POLICY };
    state.spanOverrides = {};
    refreshAllViews();
    setStatus("Reset secret/PII policy thresholds and overrides to defaults.");
  });

  codeEditor.addEventListener("input", () => {
    const lines = codeEditor.value ? codeEditor.value.split(/\r\n?|\n/).length : 0;
    editorCharMeta.textContent = `${codeEditor.value.length} chars · ${lines} lines`;
  });

  applyEditorBtn.addEventListener("click", () => {
    const edited = codeEditor.value.trim();
    if (!edited) {
      setStatus("Source code or diff cannot be empty.", "err");
      return;
    }
    editorDetails.open = false;
    loadWorkspace({
      presetId: "custom",
      title: state.presetId === "custom" ? state.title : `${state.title} (Edited)`,
      slugLabel: "CUSTOM WORKSPACE · LOCAL AUDIT",
      query: symbolQueryInput.value.trim() || state.query,
      quickQueries: state.quickQueries,
      text: edited,
      filename: "custom.diff",
      autoAuditIfReady: true,
    });
  });

  // Declarative <dialog id="exportDialog" closedby="any"> + progressive fallback
  inspectExportBtn.addEventListener("click", () => {
    refreshExportDialog();
    if (!("commandForElement" in HTMLButtonElement.prototype) && !exportDialog.open) {
      exportDialog.showModal?.();
    }
  });
  exportDialogCloseBtn.addEventListener("click", () => {
    if (exportDialog.open) exportDialog.close();
  });
  exportDialogDoneBtn.addEventListener("click", () => {
    if (exportDialog.open) exportDialog.close();
  });
  exportDialog.addEventListener("click", (e) => {
    if (e.target === exportDialog && exportDialog.open) exportDialog.close();
  });

  for (const btn of exportTabGroup.querySelectorAll("[data-export-tab]")) {
    btn.addEventListener("click", () => {
      state.exportTab = btn.dataset.exportTab || "patch";
      refreshExportDialog();
    });
  }

  omitRawSecretsCheck.addEventListener("change", () => {
    state.omitRawSecrets = omitRawSecretsCheck.checked;
    refreshExportDialog();
  });

  dialogCopyBtn.addEventListener("click", async () => {
    const txt = exportDialogPre.textContent || "";
    if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
      try {
        await navigator.clipboard.writeText(txt);
        setStatus("Copied active export preview to clipboard.", "ok");
        return;
      } catch {
        // Fall through
      }
    }
    setStatus("Clipboard write unavailable — use Download buttons below.", "err");
  });

  copySafePatchBtn.addEventListener("click", () => void copySafePatch());
  downloadPatchBtn.addEventListener("click", downloadSafePatch);
  downloadReviewMdBtn.addEventListener("click", downloadReviewMd);
  dialogDownloadPatchBtn.addEventListener("click", downloadSafePatch);
  dialogDownloadMdBtn.addEventListener("click", downloadReviewMd);
  dialogDownloadJsonBtn.addEventListener("click", downloadAuditJson);

  // File input, drag-drop, and PWA launchQueue
  let dragDepth = 0;
  function clearDropHover() {
    dragDepth = 0;
    delete workspaceFrame.dataset.dropHover;
  }

  codeFileInput.addEventListener("change", () => {
    clearDropHover();
    const file = codeFileInput.files?.[0];
    if (file) void loadUploadedFile(file);
    codeFileInput.value = "";
  });

  workspaceFrame.addEventListener("dragenter", (e) => {
    if (e.dataTransfer?.types?.includes("Files")) {
      e.preventDefault();
      dragDepth += 1;
      workspaceFrame.dataset.dropHover = "true";
    }
  });
  workspaceFrame.addEventListener("dragover", (e) => {
    if (e.dataTransfer?.types?.includes("Files")) e.preventDefault();
  });
  workspaceFrame.addEventListener("dragleave", () => {
    dragDepth = Math.max(0, dragDepth - 1);
    if (dragDepth === 0) clearDropHover();
  });
  workspaceFrame.addEventListener("drop", (e) => {
    e.preventDefault();
    clearDropHover();
    const file = e.dataTransfer?.files?.[0];
    if (file) void loadUploadedFile(file);
  });

  if (globalThis.launchQueue && typeof globalThis.launchQueue.setConsumer === "function") {
    globalThis.launchQueue.setConsumer(async (launchParams) => {
      const handle = launchParams?.files?.[0];
      if (!handle) return;
      try {
        const file = await handle.getFile();
        await loadUploadedFile(file);
      } catch (err) {
        setStatus(`Could not open launched file: ${String(err?.message || err)}`, "err");
      }
    });
  }

  // ── Shared createModelLoader (Literal Quoted modelIds) + Tucked Model Pack ─

  function checkAllAutoReadyBanner() {
    if (state.ready.embeddings && state.ready.pii && state.ready.reviewer && !state.running && !state.audited) {
      setStatus(
        "All 3 local code architect models auto-initialised from device cache. Click Run 3-Stage PR Audit.",
        "ok",
      );
    }
  }

  embedLoader = createModelLoader({
    mount: $("loader-embeddings"),
    group: false,
    label: "Stage 1 · Jina Code Embeddings",
    model: {
      modelId: "jinaai/jina-embeddings-v2-base-code",
      revision: CODE_EMBED_REVISION,
      runtime: SHARED_RUNTIME_LABEL,
      dtype: CODE_EMBED_DTYPE,
      sizeMB: CODE_EMBED_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => embeddingsClient.load(onProgress),
    onReady: () => {
      state.ready.embeddings = true;
      renderVerdictAndReview();
      renderDiagnostics();
      syncControls();
      checkAllAutoReadyBanner();
    },
    onError: (err) => {
      state.ready.embeddings = false;
      setStatus(`Jina Code Embeddings load error: ${String(err?.message || err)}`, "err");
      syncControls();
    },
    dispose: () => embeddingsClient.dispose("Jina Code Embeddings released from memory"),
    onDispose: () => {
      state.ready.embeddings = false;
      renderVerdictAndReview();
      renderDiagnostics();
      syncControls();
    },
  });

  piiLoader = createModelLoader({
    mount: $("loader-pii"),
    group: false,
    label: "Stage 2 · BERT-Small 49-Label PII",
    model: {
      modelId: "onnx-community/bert-small-pii-detection-ONNX",
      revision: PII_REVISION,
      runtime: SHARED_RUNTIME_LABEL,
      dtype: PII_DTYPE,
      sizeMB: PII_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => piiClient.load(onProgress),
    onReady: () => {
      state.ready.pii = true;
      renderVerdictAndReview();
      renderDiagnostics();
      syncControls();
      checkAllAutoReadyBanner();
    },
    onError: (err) => {
      state.ready.pii = false;
      setStatus(`BERT-Small PII load error: ${String(err?.message || err)}`, "err");
      syncControls();
    },
    dispose: () => piiClient.dispose("BERT-Small PII released from memory"),
    onDispose: () => {
      state.ready.pii = false;
      renderVerdictAndReview();
      renderDiagnostics();
      syncControls();
    },
  });

  reviewerLoader = createModelLoader({
    mount: $("loader-reviewer"),
    group: false,
    label: "Stage 3 · MNN-Pocket 0.3B Reviewer",
    model: {
      modelId: "onnx-community/MNN-Pocket-0.3B-ONNX",
      revision: REVIEWER_REVISION,
      runtime: SHARED_RUNTIME_LABEL,
      dtype: REVIEWER_DTYPE,
      sizeMB: REVIEWER_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => reviewerClient.load(onProgress),
    onReady: () => {
      state.ready.reviewer = true;
      renderVerdictAndReview();
      renderDiagnostics();
      syncControls();
      checkAllAutoReadyBanner();
    },
    onError: (err) => {
      state.ready.reviewer = false;
      setStatus(`MNN-Pocket 0.3B load error: ${String(err?.message || err)}`, "err");
      syncControls();
    },
    dispose: () => reviewerClient.dispose("MNN-Pocket 0.3B released from memory"),
    onDispose: () => {
      state.ready.reviewer = false;
      renderVerdictAndReview();
      renderDiagnostics();
      syncControls();
    },
  });

  const packMount = dom.querySelector("[data-model-pack]");
  if (packMount && typeof createModelPack === "function") {
    studioPack = createModelPack({
      mount: packMount,
      loaders: [embedLoader, piiLoader, reviewerLoader],
      title: `Code Architect 3-Stage Pack (~${TOTAL_PACK_SIZE_MB.toFixed(1)} MB CPU WASM · 3 Apache-2.0 Models)`,
      description:
        "Cached privately on your device: Jina Code Embeddings (162 MB q8), BERT-Small 49-Label PII (28.75 MB q8), and Alibaba MNN-Pocket 0.3B (368.5 MB int8).",
      tuckIndividual: true,
      concurrency: 1,
    });
    if (typeof studioPack.subscribe === "function") {
      studioPack.subscribe((snap) => {
        if (!state.running || snap?.state !== "busy") return;
        const pct = Number.isFinite(snap?.progress?.percent) ? snap.progress.percent : null;
        if (pct != null) setProgress(clamp(Math.round(pct * 0.28), 6, 30), true);
        if (snap.activeStageText) {
          setStatus(
            pct != null
              ? `Preparing local code architect (${pct}%) — ${snap.activeStageText}`
              : `Preparing local code architect — ${snap.activeStageText}`,
          );
        }
      });
    }
  }

  // Register WebMCP imperative tools with pagehide teardown
  const webMcp = registerCodeArchitectWebMcpTools({
    getState: () => state,
    searchSymbols: async (args = {}) => {
      if (args.presetId) {
        const p = getWorkspacePreset(args.presetId);
        loadWorkspace({
          presetId: p.id,
          title: p.title,
          slugLabel: p.slugLabel,
          query: args.query || p.defaultQuery,
          quickQueries: [...p.quickQueries],
          text: p.text,
          filename: `${p.id}.diff`,
          autoAuditIfReady: false,
        });
      } else if (args.query) {
        symbolQueryInput.value = String(args.query);
        state.query = String(args.query);
      }
      if (state.symbolEmbeddings && state.ready.embeddings) {
        await runSemanticQueryOnly();
      }
      return {
        ok: true,
        query: state.query,
        topSymbols: state.rankedSymbols.slice(0, 4).map((s) => ({
          name: s.name,
          file: s.file,
          startLine: s.startLine,
          score: s.score,
        })),
      };
    },
    exportReport: (args = {}) => {
      const omit = typeof args.omitRawSecrets === "boolean" ? args.omitRawSecrets : state.omitRawSecrets;
      if (args.format === "patch") {
        return state.evaluation?.scrubbedPatch || state.workspace.text;
      }
      if (args.format === "markdown") {
        return buildReviewMarkdown({
          title: state.title,
          query: state.query,
          evaluation: state.evaluation,
          reviewOutput: state.reviewOutput,
          diagnostics: state.diagnostics,
          omitRawSecrets: omit,
        });
      }
      return buildReviewAuditJson({
        title: state.title,
        presetId: state.presetId,
        query: state.query,
        evaluation: state.evaluation,
        policy: state.policy,
        reviewOutput: state.reviewOutput,
        diagnostics: state.diagnostics,
        omitRawSecrets: omit,
      });
    },
  });

  globalThis.addEventListener("pagehide", () => {
    webMcp.cleanup();
    shell.destroy?.();
    embeddingsClient.terminate();
    piiClient.terminate();
    reviewerClient.terminate();
  });

  // Initial render (zero synthetic outputs on cold load)
  renderPresetButtons();
  renderQueryChips();
  symbolQueryInput.value = state.query;
  codeEditor.value = state.workspace.text;
  editorCharMeta.textContent = `${state.workspace.text.length} chars · ${state.workspace.lines.length} lines`;
  refreshAllViews();
  void detectHardwareCapabilities();

  // Lightweight diagnostic hook for automated headless Chrome acceptance runs
  globalThis.__codeArchitectStudio = {
    getState: () => ({
      presetId: state.presetId,
      title: state.title,
      query: state.query,
      audited: state.audited,
      running: state.running,
      hasWebGPU: state.hasWebGPU,
      ready: { ...state.ready },
      policy: { ...state.policy },
      diagnostics: { ...state.diagnostics },
      verdict: state.evaluation?.verdict || "PENDING",
      rationale: state.evaluation?.rationale || "",
      counts: state.evaluation?.counts || null,
      topSymbols: state.rankedSymbols.slice(0, 4).map((s) => ({
        name: s.name,
        file: s.file,
        startLine: s.startLine,
        score: s.score,
      })),
      findingCount: state.evaluation?.findings?.length || 0,
      reviewOutput: state.reviewOutput,
      scrubbedPatch: state.evaluation?.scrubbedPatch || "",
    }),
    runAudit: () => runFullArchitectAudit(),
    runQuery: (q) => {
      if (q) symbolQueryInput.value = q;
      return runSemanticQueryOnly();
    },
    runReviewOnly: () => runStage3ReviewOnly(),
    loadPreset: (id) => {
      const p = getWorkspacePreset(id);
      loadWorkspace({
        presetId: p.id,
        title: p.title,
        slugLabel: p.slugLabel,
        query: p.defaultQuery,
        quickQueries: [...p.quickQueries],
        text: p.text,
        filename: `${p.id}.diff`,
        autoAuditIfReady: false,
      });
    },
    setViewMode: (mode) => {
      state.viewMode = mode === "scrubbed" ? "scrubbed" : "annotated";
      renderDiffView();
      syncControls();
    },
  };

  return { state, runFullArchitectAudit };
}
