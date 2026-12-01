// Form X-Ray Controller (/showcases/form-xray/, standalone PWA: forms.webai.show)
// Chains two CPU-WASM ONNX models strictly off the main thread:
//   Stage 1: ./autofill-worker.js                        (Mozilla/tinybert-address-autofill, 16.24 MB int8, 66 classes)
//   Stage 2: ../../models/nym-pii-multilingual/worker.js (onnx-community/nym-pii-multilingual-ONNX, 195.27 MB q4, 81 BIO labels)
//
// Zero DOM access at module top level so Node 22 unit tests can import WORKER_URLS, StageWorkerClient,
// isDisposedError, yieldToMain, and registerFormXrayWebMcpTools cleanly.

import {
  auditFieldPrediction,
  buildAuditReportJson,
  buildMozillaFeatureString,
  COMBINED_PACK_SIZE_MB,
  computeFormAuditSummary,
  DEFAULT_PII_THRESHOLD,
  detectCrossStageLeaks,
  extractFormFromInertDocument,
  FORM_PRESETS,
  generateFixedFormHtml,
  getFormPreset,
  MAX_HTML_INPUT_BYTES,
  parseFormHtmlSafe,
  redactPayloadWithSpans,
  serializeFormPayload,
  STAGE1_DTYPE,
  STAGE1_RUNTIME,
  STAGE1_SIZE_MB,
  STAGE2_DTYPE,
  STAGE2_RUNTIME,
  STAGE2_SIZE_MB,
} from "./form-xray-core.mjs";

export const WORKER_URLS = Object.freeze({
  autofill: new URL("./autofill-worker.js", import.meta.url),
  pii: new URL("../../models/nym-pii-multilingual/worker.js", import.meta.url),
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
    if (!this.worker) return;
    const next = this._queue.shift();
    if (next.disposeSeq !== this.disposeSeq) {
      next.reject(makeDisposedError(`${this.label} released from memory`));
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
    if (typeof onProgress === "function") this.onProgress = onProgress;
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
          const waiters = this._loadWaiters.splice(0);
          for (const w of waiters) w.reject(err);
        }
      }
    });
  }

  request(payload, transfer = []) {
    const worker = this._ensureWorker();
    if (!worker) return Promise.reject(new Error(`${this.label} worker unavailable`));
    const id = ++this._id;
    const seq = this.disposeSeq;
    return new Promise((resolve, reject) => {
      this._queue.push({
        id,
        disposeSeq: seq,
        message: { ...payload, id },
        transfer,
        resolve,
        reject,
      });
      this._drainQueue();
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

  terminate() {
    this.disposeSeq += 1;
    this._teardown(this.worker, makeDisposedError("Page closed"), { sendDispose: false });
  }
}

// ── WebMCP Imperative Tool Registration (document.modelContext || navigator.modelContext) ──

export function registerFormXrayWebMcpTools(handlers, explicitContext = null) {
  const modelContext =
    explicitContext ||
    (typeof document !== "undefined" ? document.modelContext : null) ||
    (typeof navigator !== "undefined" ? navigator.modelContext : null);

  if (!modelContext || typeof modelContext.registerTool !== "function") {
    return { registered: [], cleanup: () => {} };
  }

  const controller = new AbortController();
  const registered = [];

  const defs = [
    {
      name: "inspect_form_xray_audit",
      description:
        "Inspect the active Form X-Ray audit state, Firefox TinyBERT 66-class predictions, HTML autofill issues, and Stage 2 PII scrub summary.",
      inputSchema: { type: "object", properties: {} },
      annotations: { readOnlyHint: true },
      execute: () => {
        const s = handlers.getState();
        return {
          presetId: s.presetId,
          method: s.parsedForm?.method || "post",
          fieldCount: s.parsedForm?.fields?.length || 0,
          stage1Ready: s.ready.autofill,
          stage2Ready: s.ready.pii,
          summary: s.summary,
          crossStageLeakCount: s.crossStageLeaks.length,
          detectedPiiSpans: s.stage2Result?.spans?.length || 0,
        };
      },
    },
    {
      name: "load_form_preset",
      description: "Load one of the built-in Form X-Ray presets or parse a raw HTML <form> snippet safely.",
      inputSchema: {
        type: "object",
        properties: {
          presetId: {
            type: "string",
            enum: FORM_PRESETS.map((p) => p.id),
            description: "Preset identifier to load.",
          },
          rawHtml: {
            type: "string",
            description: "Optional raw HTML <form> snippet to parse safely.",
          },
        },
      },
      execute: (input = {}) => handlers.loadFormOrPreset(input),
    },
    {
      name: "export_form_audit_report",
      description: "Export the OWASP-safe JSON audit report and fixed semantic HTML for the active form.",
      inputSchema: { type: "object", properties: {} },
      annotations: { readOnlyHint: true },
      execute: () => handlers.exportReport(),
    },
  ];

  for (const def of defs) {
    try {
      modelContext.registerTool(def, { signal: controller.signal });
      registered.push(def.name);
    } catch {
      // Feature-detected registration is optional.
    }
  }

  return {
    registered,
    cleanup: () => controller.abort(),
  };
}

// ── Main Showcase Controller ─────────────────────────────────────────────────

export function initFormXray({
  createModelLoader,
  createModelPack,
  initStudioBar,
  hydrateShowCode,
  doc = globalThis.document,
} = {}) {
  const dom = doc;
  const $ = (id) => dom.getElementById(id);

  const shell = initStudioBar?.({
    root: dom,
    standaloneHost: "forms.webai.show",
    canonicalUrl: "https://webai.show/showcases/form-xray/",
  }) || {};

  hydrateShowCode?.(dom);

  const workspaceFrame = $("workspaceFrame");
  const presetGroup = $("presetGroup");
  const htmlFileInput = $("htmlFileInput");
  const runXrayBtn = $("runXrayBtn");
  const viewModeGroup = $("viewModeGroup");
  const overlayToggleBtn = $("overlayToggleBtn");
  const contextToggleBtn = $("contextToggleBtn");
  const blindToggleBtn = $("blindToggleBtn");
  const previewPane = $("previewPane");
  const rawHtmlPane = $("rawHtmlPane");
  const fixedHtmlPane = $("fixedHtmlPane");
  const stageMethodBadge = $("stageMethodBadge");
  const stageFieldMeta = $("stageFieldMeta");
  const sanitizeBanner = $("sanitizeBanner");
  const liveFormEl = $("livePreviewForm");
  const formFieldsGrid = $("formFieldsGrid");
  const simulatedSubmitBtn = $("simulatedSubmitBtn");
  const applyAllFixesBtn = $("applyAllFixesBtn");
  const openDiffModalBtn = $("openDiffModalBtn");
  const rawHtmlInput = $("rawHtmlInput");
  const parseRawHtmlBtn = $("parseRawHtmlBtn");
  const fixedHtmlCode = $("fixedHtmlCode");
  const copyFixedHtmlBtn = $("copyFixedHtmlBtn");
  const downloadFixedHtmlBtn = $("downloadFixedHtmlBtn");
  const studioStatus = $("studioStatus");
  const pipelineProgress = $("pipelineProgress");

  // Right column — Audit Scorecard & Selected Field Inspector
  const auditSummaryMeta = $("auditSummaryMeta");
  const metricReadiness = $("metricReadiness");
  const metricMissing = $("metricMissing");
  const metricIssues = $("metricIssues");
  const metricLatency = $("metricLatency");
  const inspectorFieldName = $("inspectorFieldName");
  const applyFieldFixBtn = $("applyFieldFixBtn");
  const inspectorFeatureLine = $("inspectorFeatureLine");
  const inspectorProbList = $("inspectorProbList");
  const inspectorIssueList = $("inspectorIssueList");
  const inspectorGuidance = $("inspectorGuidance");

  // Right column — Stage 2 Zero-Egress PII Payload Scrubber
  const piiSummaryMeta = $("piiSummaryMeta");
  const payloadFormatSelect = $("payloadFormatSelect");
  const redactionPolicySelect = $("redactionPolicySelect");
  const piiThresholdInput = $("piiThresholdInput");
  const piiThresholdOut = $("piiThresholdOut");
  const runPiiScrubBtn = $("runPiiScrubBtn");
  const payloadRawMeta = $("payloadRawMeta");
  const payloadRawSurface = $("payloadRawSurface");
  const payloadScrubbedMeta = $("payloadScrubbedMeta");
  const payloadScrubbedSurface = $("payloadScrubbedSurface");
  const entityChipsRow = $("entityChipsRow");
  const crossStageLeakBox = $("crossStageLeakBox");
  const crossStageLeakList = $("crossStageLeakList");
  const copyScrubbedBtn = $("copyScrubbedBtn");
  const downloadReportBtn = $("downloadReportBtn");

  // Diagnostics & Export Dialog
  const diagStage1 = $("diagStage1");
  const diagStage2 = $("diagStage2");
  const diagLeaks = $("diagLeaks");
  const diagIntegrity = $("diagIntegrity");
  const exportDialog = $("exportDialog");
  const diffTableBody = $("diffTableBody");
  const dialogFixedHtmlCode = $("dialogFixedHtmlCode");
  const dialogCopyHtmlBtn = $("dialogCopyHtmlBtn");
  const dialogDownloadHtmlBtn = $("dialogDownloadHtmlBtn");
  const dialogDownloadReportBtn = $("dialogDownloadReportBtn");
  const dialogCloseBtn = $("dialogCloseBtn");
  const dialogDoneBtn = $("dialogDoneBtn");

  const autofillClient = new StageWorkerClient({
    label: "Stage 1 · Mozilla TinyBERT Autofill",
    workerUrl: WORKER_URLS.autofill,
    resultTypes: ["result"],
    supportsDispose: true,
  });

  const piiClient = new StageWorkerClient({
    label: "Stage 2 · Nym Multilingual PII",
    workerUrl: WORKER_URLS.pii,
    resultTypes: ["result"],
    supportsDispose: true,
  });

  const state = {
    presetId: FORM_PRESETS[0].id,
    rawHtml: FORM_PRESETS[0].html,
    parsedForm: null,
    valuesByKey: {},
    selectedFieldKey: null,
    viewMode: "preview", // preview | raw | fixed
    showOverlay: true,
    includeContext: true,
    blindMode: false,
    payloadFormat: "json",
    redactionPolicy: "mask",
    piiThreshold: DEFAULT_PII_THRESHOLD,
    stage1ByKey: {},
    auditsByKey: {},
    summary: null,
    fixedOutput: { html: "", changes: [] },
    payloadText: "",
    stage2Result: null,
    redactionOutput: null,
    crossStageLeaks: [],
    ready: { autofill: false, pii: false },
    busyStage1: false,
    busyStage2: false,
    pendingStage1Rerun: false,
    pendingStage2Rerun: false,
    epoch: 0,
    diagnostics: {
      stage1Ms: null,
      stage1Fields: 0,
      stage1Nan: 0,
      stage2Ms: null,
      stage2Spans: 0,
      stage2Nan: 0,
    },
  };

  let autofillLoader = null;
  let piiLoader = null;
  let studioPack = null;

  // ── Status & Progress Helpers ──────────────────────────────────────────────

  function setStatus(message, tone = "") {
    if (!studioStatus) return;
    studioStatus.textContent = message;
    studioStatus.classList.remove("ok", "err");
    if (tone === "ok") studioStatus.classList.add("ok");
    else if (tone === "err") studioStatus.classList.add("err");
  }

  function setProgress(value, max = 100, visible = true) {
    if (!pipelineProgress) return;
    pipelineProgress.hidden = !visible;
    if (!visible) return;
    pipelineProgress.max = max;
    if (value == null) pipelineProgress.removeAttribute("value");
    else pipelineProgress.value = value;
  }

  function triggerBlobDownload(blob, filename) {
    const url = URL.createObjectURL(blob);
    try {
      const a = dom.createElement("a");
      a.href = url;
      a.download = filename;
      dom.body.appendChild(a);
      a.click();
      a.remove();
    } finally {
      URL.revokeObjectURL(url);
    }
  }

  async function copyTextSafe(text, label) {
    if (!navigator.clipboard || typeof navigator.clipboard.writeText !== "function") {
      setStatus(`Clipboard write unavailable in this browser — use Download instead.`, "err");
      return;
    }
    try {
      await navigator.clipboard.writeText(text);
      setStatus(`Copied ${label} to clipboard.`, "ok");
    } catch (err) {
      setStatus(`Could not copy ${label}: ${String(err?.message || err)}`, "err");
    }
  }

  // ── Safe Inert HTML Parsing (DOMParser -> Allowlisted Extraction) ──────────

  function parseHtmlSafely(rawHtml, sampleValues = null) {
    const bounded = String(rawHtml || "").slice(0, MAX_HTML_INPUT_BYTES);
    if (typeof globalThis.DOMParser === "function") {
      try {
        const docParsed = new globalThis.DOMParser().parseFromString(bounded, "text/html");
        return extractFormFromInertDocument(docParsed, sampleValues);
      } catch {
        // Fallback to pure parser if DOMParser is unavailable.
      }
    }
    return parseFormHtmlSafe(bounded, sampleValues);
  }

  function recomputeDerivedState() {
    const fields = state.parsedForm?.fields || [];
    const audits = {};
    fields.forEach((f, idx) => {
      audits[f.key] = auditFieldPrediction(f, state.stage1ByKey[f.key] || null, {
        isLastField: idx === fields.length - 1,
      });
    });
    state.auditsByKey = audits;
    state.summary = computeFormAuditSummary(state.parsedForm, audits);
    state.fixedOutput = generateFixedFormHtml(state.parsedForm, audits);
    state.payloadText = serializeFormPayload(fields, state.valuesByKey, state.payloadFormat);

    if (state.stage2Result && state.stage2Result.text === state.payloadText) {
      const filteredSpans = (state.stage2Result.allSpans || state.stage2Result.spans || []).filter(
        (s) => Number(s.score) >= state.piiThreshold,
      );
      state.redactionOutput = redactPayloadWithSpans(state.payloadText, filteredSpans, {
        policy: state.redactionPolicy,
      });
      state.crossStageLeaks = detectCrossStageLeaks(
        state.parsedForm,
        state.valuesByKey,
        state.stage1ByKey,
        state.redactionOutput.appliedSpans,
      );
    } else {
      state.redactionOutput = null;
      state.crossStageLeaks = [];
    }
  }

  // ── Renderers (Strict Safe DOM Construction, Zero HTML String Injection) ───

  function renderPresetButtons() {
    if (!presetGroup) return;
    const frag = dom.createDocumentFragment();
    for (const preset of FORM_PRESETS) {
      const btn = dom.createElement("button");
      btn.type = "button";
      btn.className = "fx-preset-btn";
      btn.dataset.preset = preset.id;
      btn.setAttribute("aria-pressed", state.presetId === preset.id ? "true" : "false");
      const title = dom.createElement("strong");
      title.textContent = preset.label;
      const sub = dom.createElement("span");
      sub.textContent = preset.shortSummary;
      btn.append(title, sub);
      btn.addEventListener("click", () => {
        loadPreset(preset.id);
      });
      frag.appendChild(btn);
    }
    presetGroup.replaceChildren(frag);
  }

  function renderLiveFormPreview() {
    const form = state.parsedForm;
    if (!form || !formFieldsGrid) return;

    const methodUpper = (form.method || "post").toUpperCase();
    if (stageMethodBadge) {
      stageMethodBadge.textContent = `method="${methodUpper}" · action="${form.action}"`;
      stageMethodBadge.dataset.risk = form.method === "get" ? "high" : "ok";
    }
    if (stageFieldMeta) {
      stageFieldMeta.textContent = `${form.fields.length} interactive control${form.fields.length === 1 ? "" : "s"}`;
    }

    if (sanitizeBanner) {
      const s = form.sanitized || { scriptsStripped: 0, handlersStripped: 0, unsafeUrlsStripped: 0 };
      const strippedTotal = s.scriptsStripped + s.handlersStripped + s.unsafeUrlsStripped;
      if (strippedTotal > 0) {
        sanitizeBanner.hidden = false;
        sanitizeBanner.textContent =
          `Inert DOMParser security scrub neutralized ${strippedTotal} unsafe artifact(s) ` +
          `(${s.scriptsStripped} script/embed, ${s.handlersStripped} inline on* handler, ${s.unsafeUrlsStripped} unsafe URL) before rendering.`;
      } else {
        sanitizeBanner.hidden = true;
      }
    }

    if (simulatedSubmitBtn) {
      simulatedSubmitBtn.textContent = `${form.submitLabel || "Submit Form"} (Simulate Local Payload)`;
    }

    const frag = dom.createDocumentFragment();
    if (form.fields.length === 0) {
      const empty = dom.createElement("p");
      empty.className = "muted";
      empty.textContent = "No <input>, <select>, or <textarea> controls found in this HTML snippet.";
      frag.appendChild(empty);
      formFieldsGrid.replaceChildren(frag);
      return;
    }

    form.fields.forEach((field) => {
      const audit = state.auditsByKey[field.key];
      const pred = state.stage1ByKey[field.key];
      const card = dom.createElement("div");
      card.className = "fx-field-card";
      card.dataset.fieldKey = field.key;
      card.dataset.selected = state.selectedFieldKey === field.key ? "true" : "false";
      card.dataset.audit = audit?.status || "pending";
      const isWide =
        field.tag === "textarea" ||
        ["street-address", "address-line1", "email", "cc-number", "other"].includes(audit?.predictedLabel || "") ||
        /addr|email|card|promo|referral|vat/i.test(field.key);
      if (isWide) card.dataset.wide = "true";

      // Header row: accessible label + Inspect X-Ray button
      const head = dom.createElement("div");
      head.className = "fx-field-head";

      const controlId = `preview-input-${field.key}`;
      const lbl = dom.createElement("label");
      lbl.className = "fx-field-label";
      lbl.setAttribute("for", controlId);
      if (field.labelSource === "none") {
        lbl.dataset.missing = "true";
        lbl.textContent = `[No <label>] ${field.placeholder || field.name || field.key}`;
      } else {
        lbl.textContent = field.label + (field.required ? " *" : "");
      }

      const inspectBtn = dom.createElement("button");
      inspectBtn.type = "button";
      inspectBtn.className = "fx-inspect-btn";
      inspectBtn.textContent = state.selectedFieldKey === field.key ? "Inspecting" : "Inspect";
      inspectBtn.setAttribute(
        "aria-label",
        `Inspect Firefox TinyBERT X-Ray features for ${field.label || field.name || field.key}`,
      );
      inspectBtn.addEventListener("click", () => {
        state.selectedFieldKey = field.key;
        renderLiveFormPreview();
        renderAuditAndInspector();
      });

      head.append(lbl, inspectBtn);
      card.appendChild(head);

      // Safe allowlisted interactive form control
      let ctrl;
      if (field.tag === "textarea") {
        ctrl = dom.createElement("textarea");
        ctrl.rows = 2;
        ctrl.value = state.valuesByKey[field.key] ?? field.value ?? "";
      } else if (field.tag === "select") {
        ctrl = dom.createElement("select");
        for (const opt of field.options || []) {
          const o = dom.createElement("option");
          o.value = opt.value;
          o.textContent = opt.label;
          ctrl.appendChild(o);
        }
        ctrl.value = state.valuesByKey[field.key] ?? field.value ?? "";
      } else {
        ctrl = dom.createElement("input");
        // Keep type="text" visually for preview when broken preset uses type="number" on values containing spaces (like card numbers)
        // while preserving semantic reporting in X-Ray overlay, so realistic card numbers stay editable cleanly.
        const valStr = String(state.valuesByKey[field.key] ?? field.value ?? "");
        const needsTextPreview = field.type === "number" && /[^0-9.\-eE]/.test(valStr);
        ctrl.type = needsTextPreview ? "text" : field.type;
        ctrl.value = valStr;
      }

      ctrl.className = "fx-field-control";
      ctrl.id = controlId;
      ctrl.name = field.name || field.key;
      if (field.placeholder) ctrl.placeholder = field.placeholder;
      if (field.autocomplete) ctrl.setAttribute("autocomplete", field.autocomplete);
      if (field.inputmode) ctrl.setAttribute("inputmode", field.inputmode);
      if (field.enterkeyhint) ctrl.setAttribute("enterkeyhint", field.enterkeyhint);
      if (field.maxlength) ctrl.maxLength = field.maxlength;

      ctrl.addEventListener("focus", () => {
        if (state.selectedFieldKey !== field.key) {
          state.selectedFieldKey = field.key;
          for (const el of formFieldsGrid.querySelectorAll(".fx-field-card")) {
            el.dataset.selected = el.dataset.fieldKey === field.key ? "true" : "false";
          }
          renderAuditAndInspector();
        }
      });
      ctrl.addEventListener("input", () => {
        state.valuesByKey[field.key] = ctrl.value;
        recomputeDerivedState();
        renderPayloadScrubber();
      });

      card.appendChild(ctrl);

      // X-Ray Overlay Strip (honest pending state before Stage 1, real TinyBERT class + confidence after!)
      if (state.showOverlay) {
        const overlay = dom.createElement("div");
        overlay.className = "fx-xray-overlay";

        const predSpan = dom.createElement("span");
        predSpan.className = "fx-xray-pred";
        if (pred && audit) {
          predSpan.dataset.tone = audit.status;
          predSpan.textContent = `${audit.statusIcon} ${pred.label} (${(pred.score * 100).toFixed(1)}%)`;
        } else {
          predSpan.textContent = "· Awaiting TinyBERT X-Ray";
        }

        const declSpan = dom.createElement("span");
        declSpan.className = "fx-xray-declared";
        const acDesc = field.autocomplete ? `ac="${field.autocomplete}"` : "ac=(none)";
        declSpan.textContent = `type="${field.type}" · ${acDesc}`;

        overlay.append(predSpan, declSpan);
        card.appendChild(overlay);
      }

      frag.appendChild(card);
    });

    formFieldsGrid.replaceChildren(frag);
  }

  function renderAuditAndInspector() {
    const s = state.summary;
    const fields = state.parsedForm?.fields || [];
    const hasStage1 = Object.keys(state.stage1ByKey).length > 0;

    if (auditSummaryMeta) {
      auditSummaryMeta.textContent = hasStage1
        ? `${s.validCount} valid · ${s.missingCount + s.errorCount} need fix · ${s.otherCount} other`
        : "Run Stage 1 TinyBERT";
    }

    if (metricReadiness) {
      metricReadiness.textContent = s?.readinessPct == null ? "—" : `${s.readinessPct}%`;
      metricReadiness.dataset.tone =
        s?.readinessPct == null ? "" : s.readinessPct >= 85 ? "good" : s.readinessPct >= 50 ? "warn" : "bad";
    }
    if (metricMissing) {
      const fixCount = (s?.missingCount || 0) + (s?.errorCount || 0);
      metricMissing.textContent = hasStage1 ? String(fixCount) : "—";
      metricMissing.dataset.tone = !hasStage1 ? "" : fixCount === 0 ? "good" : "warn";
    }
    if (metricIssues) {
      metricIssues.textContent = hasStage1 ? String(s?.totalIssues || 0) : "—";
      metricIssues.dataset.tone = !hasStage1 ? "" : s.totalIssues === 0 ? "good" : "bad";
    }
    if (metricLatency) {
      metricLatency.textContent = state.diagnostics.stage1Ms != null ? `${state.diagnostics.stage1Ms} ms` : "—";
    }

    // Selected Field Deep-Dive
    const idx = Math.max(0, fields.findIndex((f) => f.key === state.selectedFieldKey));
    const field = fields[idx] || fields[0] || null;
    if (!field) return;
    state.selectedFieldKey = field.key;

    const audit = state.auditsByKey[field.key];
    const pred = state.stage1ByKey[field.key];
    const feat = buildMozillaFeatureString(fields, idx, {
      includeAutocomplete: !state.blindMode,
      includeContext: state.includeContext,
    });

    if (inspectorFieldName) {
      inspectorFieldName.textContent = `<${field.tag} id="${field.id || field.key}" name="${field.name || field.key}" type="${field.type}">`;
    }
    if (applyFieldFixBtn) {
      const needsFix = Boolean(audit && (audit.status === "missing" || audit.status === "error"));
      applyFieldFixBtn.disabled = !needsFix;
    }
    if (inspectorFeatureLine) {
      inspectorFeatureLine.textContent = `TinyBERT input: ${feat.text}`;
    }

    if (inspectorProbList) {
      const frag = dom.createDocumentFragment();
      if (pred?.topPredictions?.length) {
        for (const p of pred.topPredictions.slice(0, 3)) {
          const li = dom.createElement("li");
          li.className = "fx-prob-row";
          const lbl = dom.createElement("span");
          lbl.className = "fx-prob-label";
          lbl.textContent = p.label;
          const track = dom.createElement("span");
          track.className = "fx-prob-track";
          const fill = dom.createElement("span");
          fill.className = "fx-prob-fill";
          fill.style.inlineSize = `${Math.max(2, Math.min(100, Math.round(p.score * 100)))}%`;
          track.appendChild(fill);
          const sc = dom.createElement("span");
          sc.className = "fx-prob-score";
          sc.textContent = `${(p.score * 100).toFixed(1)}%`;
          li.append(lbl, track, sc);
          frag.appendChild(li);
        }
      } else {
        const li = dom.createElement("li");
        li.className = "muted";
        li.textContent = "Run X-Ray Form to inspect live 66-class TinyBERT probabilities.";
        frag.appendChild(li);
      }
      inspectorProbList.replaceChildren(frag);
    }

    if (inspectorIssueList) {
      const frag = dom.createDocumentFragment();
      const allIssues = [
        ...(state.summary?.formIssues || []),
        ...(audit?.issues || []),
      ];
      if (allIssues.length === 0 && pred) {
        const li = dom.createElement("li");
        li.className = "fx-issue-item";
        li.textContent =
          audit?.status === "other"
            ? "✓ Correctly skipped by browser autofill (predicted non-autofill class)."
            : "✓ Field attributes match Firefox TinyBERT prediction & HTML autofill guidance.";
        frag.appendChild(li);
      } else {
        for (const iss of allIssues) {
          const li = dom.createElement("li");
          li.className = "fx-issue-item";
          li.dataset.severity = iss.severity;
          li.textContent = `${iss.severity === "error" ? "✕" : "⚠"} ${iss.summary}`;
          frag.appendChild(li);
        }
      }
      inspectorIssueList.replaceChildren(frag);
    }

    if (inspectorGuidance) {
      inspectorGuidance.textContent = audit?.guidanceNote || "";
    }

    // Sync Fixed HTML views & diff modal table
    if (fixedHtmlCode) fixedHtmlCode.textContent = state.fixedOutput.html;
    if (dialogFixedHtmlCode) dialogFixedHtmlCode.textContent = state.fixedOutput.html;
    if (diffTableBody) {
      const frag = dom.createDocumentFragment();
      const changes = state.fixedOutput.changes || [];
      if (changes.length === 0) {
        const tr = dom.createElement("tr");
        const td = dom.createElement("td");
        td.colSpan = 4;
        td.textContent = hasStage1
          ? "No attribute patches required — every field meets semantic autofill rules."
          : "Run Mozilla TinyBERT X-Ray first to compute semantic attribute patches.";
        tr.appendChild(td);
        frag.appendChild(tr);
      } else {
        for (const ch of changes) {
          const tr = dom.createElement("tr");
          for (const val of [ch.field, ch.attribute, `${ch.before} → ${ch.after}`, ch.reason]) {
            const td = dom.createElement("td");
            td.textContent = val;
            tr.appendChild(td);
          }
          frag.appendChild(tr);
        }
      }
      diffTableBody.replaceChildren(frag);
    }
  }

  // Render Raw Payload with CSS Custom Highlight API (+ <mark> fallback) & Scrubbed Payload
  function renderPayloadScrubber() {
    const raw = state.payloadText || "";
    const red = state.redactionOutput;
    const spans = red?.appliedSpans || [];

    if (payloadRawMeta) {
      payloadRawMeta.textContent = `${raw.length} chars · ${state.payloadFormat.toUpperCase()}`;
    }

    // Clear previous CSS Custom Highlight registration cleanly
    if (globalThis.CSS?.highlights) {
      try {
        globalThis.CSS.highlights.delete("fx-pii-span");
      } catch {
        // Ignore highlight cleanup errors in older engines.
      }
    }

    if (payloadRawSurface) {
      if (spans.length > 0 && globalThis.CSS?.highlights && typeof globalThis.Highlight === "function") {
        // modern-web-guidance: highlight-text-ranges (single text node + Range objects + CSS.highlights)
        payloadRawSurface.textContent = raw;
        const textNode = payloadRawSurface.firstChild;
        if (textNode && textNode.nodeType === 3) {
          const ranges = [];
          for (const sp of spans) {
            if (sp.start >= 0 && sp.end <= textNode.length && sp.end > sp.start) {
              const range = new Range();
              range.setStart(textNode, sp.start);
              range.setEnd(textNode, sp.end);
              ranges.push(range);
            }
          }
          if (ranges.length > 0) {
            globalThis.CSS.highlights.set("fx-pii-span", new globalThis.Highlight(...ranges));
          }
        }
      } else if (spans.length > 0) {
        // Accessible <mark> fallback when CSS Custom Highlight API is unavailable
        const frag = dom.createDocumentFragment();
        let pos = 0;
        for (const sp of spans) {
          if (sp.start > pos) frag.append(raw.slice(pos, sp.start));
          const mark = dom.createElement("mark");
          mark.className = "fx-pii-mark";
          mark.textContent = raw.slice(sp.start, sp.end);
          frag.appendChild(mark);
          pos = sp.end;
        }
        if (pos < raw.length) frag.append(raw.slice(pos));
        payloadRawSurface.replaceChildren(frag);
      } else {
        payloadRawSurface.textContent = raw;
      }
    }

    if (payloadScrubbedSurface) {
      if (red) {
        payloadScrubbedSurface.textContent = red.redactedText;
      } else {
        payloadScrubbedSurface.textContent =
          "Run Stage 2 Nym Multilingual PII above to detect and redact personal data strictly on-device. Zero bytes leave your browser.";
      }
    }

    if (payloadScrubbedMeta) {
      payloadScrubbedMeta.textContent = red
        ? `${red.redactedCount} span${red.redactedCount === 1 ? "" : "s"} scrubbed · ${state.redactionPolicy}`
        : "Not scrubbed yet";
    }
    if (piiSummaryMeta) {
      piiSummaryMeta.textContent = red
        ? `${red.redactedCount} PII spans · ${state.diagnostics.stage2Ms ?? 0} ms`
        : "Nym PII · 40 Types · 8192 ctx";
    }

    if (entityChipsRow) {
      const frag = dom.createDocumentFragment();
      if (spans.length > 0) {
        const counts = new Map();
        for (const s of spans) {
          counts.set(s.type, (counts.get(s.type) || 0) + 1);
        }
        for (const [type, count] of [...counts.entries()].sort((a, b) => b[1] - a[1])) {
          const chip = dom.createElement("span");
          chip.className = "fx-entity-chip";
          chip.textContent = `${type} ×${count}`;
          frag.appendChild(chip);
        }
      }
      entityChipsRow.replaceChildren(frag);
    }

    if (crossStageLeakBox && crossStageLeakList) {
      if (state.crossStageLeaks.length > 0) {
        crossStageLeakBox.hidden = false;
        const frag = dom.createDocumentFragment();
        for (const leak of state.crossStageLeaks) {
          const li = dom.createElement("li");
          li.textContent = `[${leak.fieldName}] ${leak.reason}`;
          frag.appendChild(li);
        }
        crossStageLeakList.replaceChildren(frag);
      } else {
        crossStageLeakBox.hidden = true;
      }
    }

    if (copyScrubbedBtn) copyScrubbedBtn.disabled = !red;
  }

  function renderDiagnostics() {
    if (diagStage1) {
      diagStage1.textContent =
        state.diagnostics.stage1Ms != null
          ? `${state.diagnostics.stage1Ms} ms · ${state.diagnostics.stage1Fields} fields · int8`
          : state.ready.autofill
            ? "Ready (WASM int8)"
            : "Not run";
    }
    if (diagStage2) {
      diagStage2.textContent =
        state.diagnostics.stage2Ms != null
          ? `${state.diagnostics.stage2Ms} ms · ${state.diagnostics.stage2Spans} spans · q4`
          : state.ready.pii
            ? "Ready (WASM q4)"
            : "Optional · Not run";
    }
    if (diagLeaks) {
      diagLeaks.textContent = state.redactionOutput
        ? `${state.crossStageLeaks.length} shadow leak${state.crossStageLeaks.length === 1 ? "" : "s"}`
        : "Awaiting Stage 2";
    }
    if (diagIntegrity) {
      const totalNan = (state.diagnostics.stage1Nan || 0) + (state.diagnostics.stage2Nan || 0);
      diagIntegrity.textContent = `${totalNan} NaN · CPU WASM`;
    }
  }

  function syncControls() {
    if (runXrayBtn) {
      runXrayBtn.disabled = state.busyStage1;
      runXrayBtn.textContent = state.busyStage1
        ? "X-Raying Form…"
        : state.ready.autofill
          ? "X-Ray Form"
          : `Download & X-Ray Form (~${STAGE1_SIZE_MB.toFixed(1)} MB)`;
    }
    if (runPiiScrubBtn) {
      runPiiScrubBtn.disabled = state.busyStage2;
      runPiiScrubBtn.textContent = state.busyStage2
        ? "Scrubbing Payload…"
        : state.ready.pii
          ? "Scrub Payload Locally"
          : `Download & Scrub Payload (~${STAGE2_SIZE_MB.toFixed(1)} MB)`;
    }
    if (applyAllFixesBtn) {
      const fixable = (state.fixedOutput?.changes?.length || 0) > 0;
      applyAllFixesBtn.disabled = !fixable;
    }
    if (previewPane) previewPane.hidden = state.viewMode !== "preview";
    if (rawHtmlPane) rawHtmlPane.hidden = state.viewMode !== "raw";
    if (fixedHtmlPane) fixedHtmlPane.hidden = state.viewMode !== "fixed";

    for (const btn of viewModeGroup?.querySelectorAll("[data-view]") || []) {
      btn.setAttribute("aria-pressed", btn.dataset.view === state.viewMode ? "true" : "false");
    }
    if (overlayToggleBtn) overlayToggleBtn.setAttribute("aria-pressed", String(state.showOverlay));
    if (contextToggleBtn) contextToggleBtn.setAttribute("aria-pressed", String(state.includeContext));
    if (blindToggleBtn) blindToggleBtn.setAttribute("aria-pressed", String(state.blindMode));

    renderDiagnostics();
  }

  function renderAll() {
    recomputeDerivedState();
    renderPresetButtons();
    renderLiveFormPreview();
    renderAuditAndInspector();
    renderPayloadScrubber();
    syncControls();
  }

  // ── Preset & Custom HTML Loading ───────────────────────────────────────────

  function loadPreset(presetId) {
    const preset = getFormPreset(presetId);
    state.epoch += 1;
    state.presetId = preset.id;
    state.rawHtml = preset.html;
    state.parsedForm = parseHtmlSafely(preset.html, preset.sampleValues);
    state.valuesByKey = {};
    for (const f of state.parsedForm.fields) {
      state.valuesByKey[f.key] = f.value || "";
    }
    state.selectedFieldKey = state.parsedForm.fields[0]?.key || null;
    state.stage1ByKey = {};
    state.stage2Result = null;
    state.viewMode = "preview";
    if (rawHtmlInput) rawHtmlInput.value = preset.html;
    renderAll();
    if (state.ready.autofill) {
      void runStage1AutofillXray();
    } else {
      setStatus(`Loaded "${preset.label}" (${state.parsedForm.fields.length} fields). Click Download & X-Ray Form (~${STAGE1_SIZE_MB.toFixed(1)} MB) to classify.`);
    }
  }

  function loadRawHtmlSnippet(rawHtml, label = "custom-snippet") {
    const trimmed = String(rawHtml || "").trim();
    if (!trimmed) {
      setStatus("Paste an HTML <form> snippet before parsing.", "err");
      return { ok: false, fieldCount: 0 };
    }
    if (trimmed.length > MAX_HTML_INPUT_BYTES) {
      setStatus(`HTML snippet exceeds ${Math.round(MAX_HTML_INPUT_BYTES / 1000)} KB limit.`, "err");
      return { ok: false, fieldCount: 0 };
    }
    state.epoch += 1;
    state.presetId = label;
    state.rawHtml = trimmed;
    state.parsedForm = parseHtmlSafely(trimmed, null);
    state.valuesByKey = {};
    for (const f of state.parsedForm.fields) {
      state.valuesByKey[f.key] = f.value || "";
    }
    state.selectedFieldKey = state.parsedForm.fields[0]?.key || null;
    state.stage1ByKey = {};
    state.stage2Result = null;
    state.viewMode = "preview";
    if (rawHtmlInput) rawHtmlInput.value = trimmed;
    renderAll();
    if (state.parsedForm.fields.length === 0) {
      setStatus("Parsed snippet safely, but found 0 interactive form fields (<input>, <select>, <textarea>).", "err");
      return { ok: true, fieldCount: 0 };
    }
    if (state.ready.autofill) {
      void runStage1AutofillXray();
    } else {
      setStatus(`Safely parsed ${state.parsedForm.fields.length} form field(s) via inert DOMParser. Click Download & X-Ray Form to classify.`, "ok");
    }
    return { ok: true, fieldCount: state.parsedForm.fields.length };
  }

  async function loadUploadedFile(file) {
    if (!file) return;
    if (file.size > MAX_HTML_INPUT_BYTES) {
      setStatus(`File "${file.name}" exceeds ${Math.round(MAX_HTML_INPUT_BYTES / 1000)} KB limit.`, "err");
      return;
    }
    try {
      const text = await file.text();
      loadRawHtmlSnippet(text, file.name);
    } catch (err) {
      setStatus(`Could not read file: ${String(err?.message || err)}`, "err");
    }
  }

  // ── Apply Semantic Fixes In-Place ──────────────────────────────────────────

  function applyPatchToField(field) {
    const audit = state.auditsByKey[field.key];
    const patch = audit?.recommendedPatch;
    if (!patch) return false;
    let changed = false;
    if (field.labelSource === "none" && patch.label) {
      field.label = patch.label;
      field.labelSource = "label-for";
      changed = true;
    }
    if (field.tag === "input" && patch.type && patch.type !== field.type) {
      field.type = patch.type;
      changed = true;
    }
    if ((patch.autocomplete || "") !== (field.autocomplete || "")) {
      field.autocomplete = patch.autocomplete || "";
      changed = true;
    }
    if (patch.inputmode && patch.inputmode !== field.inputmode) {
      field.inputmode = patch.inputmode;
      changed = true;
    }
    if (patch.enterkeyhint && patch.enterkeyhint !== field.enterkeyhint) {
      field.enterkeyhint = patch.enterkeyhint;
      changed = true;
    }
    return changed;
  }

  function applyAllSemanticFixes() {
    if (!state.parsedForm) return;
    let patched = 0;
    if (state.parsedForm.method === "get") {
      state.parsedForm.method = "post";
      patched += 1;
    }
    for (const f of state.parsedForm.fields) {
      if (applyPatchToField(f)) patched += 1;
    }
    if (patched === 0) return;
    renderAll();
    if (rawHtmlInput) rawHtmlInput.value = state.fixedOutput.html;
    if (state.ready.autofill) {
      void runStage1AutofillXray();
    } else {
      setStatus(`Applied semantic fixes to ${patched} item(s).`, "ok");
    }
  }

  // ── Model Loader Helpers & Off-Main-Thread Stage Execution ─────────────────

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
      unsub = controller.subscribe?.((nextSnap) => {
        if (nextSnap && nextSnap.state !== "checking") finish(nextSnap);
      }) || (() => {});
    });
  }

  async function ensureStage1Ready() {
    if (state.ready.autofill) return true;
    if (!autofillLoader) return false;
    setStatus(`Downloading Mozilla TinyBERT Address Autofill (~${STAGE1_SIZE_MB.toFixed(1)} MB CPU WASM int8)…`);
    setProgress(null, 100, true);
    await waitUntilNotChecking(autofillLoader);
    if (state.ready.autofill) return true;
    await autofillLoader.triggerPrimaryAction();
    return state.ready.autofill;
  }

  async function ensureStage2Ready() {
    if (state.ready.pii) return true;
    if (!piiLoader) return false;
    setStatus(`Downloading Nym Multilingual ModernBERT PII (~${STAGE2_SIZE_MB.toFixed(1)} MB CPU WASM q4)…`);
    setProgress(null, 100, true);
    await waitUntilNotChecking(piiLoader);
    if (state.ready.pii) return true;
    await piiLoader.triggerPrimaryAction();
    return state.ready.pii;
  }

  async function runStage1AutofillXray() {
    if (!state.parsedForm || state.parsedForm.fields.length === 0) return;
    if (state.busyStage1) {
      state.pendingStage1Rerun = true;
      return;
    }
    state.busyStage1 = true;
    state.pendingStage1Rerun = false;
    syncControls();
    const myEpoch = state.epoch;

    try {
      const ok = await ensureStage1Ready();
      if (!ok || myEpoch !== state.epoch) return;

      const fields = state.parsedForm.fields;
      const items = fields.map((f, idx) => {
        const feat = buildMozillaFeatureString(fields, idx, {
          includeAutocomplete: !state.blindMode,
          includeContext: state.includeContext,
        });
        return { key: f.key, text: feat.text };
      });

      setProgress(55, 100, true);
      setStatus(`Classifying ${items.length} form fields with Mozilla TinyBERT (66 classes)…`);
      await yieldToMain();

      const res = await autofillClient.request({
        type: "classifyBatch",
        items,
        topK: 5,
      });
      if (myEpoch !== state.epoch) return;

      const map = {};
      for (const r of res.results || []) map[r.key] = r;
      state.stage1ByKey = map;
      state.diagnostics.stage1Ms = res.totalMs ?? 0;
      state.diagnostics.stage1Fields = res.fieldCount ?? items.length;
      state.diagnostics.stage1Nan = res.nanCount ?? 0;

      renderAll();
      setProgress(100, 100, true);
      setStatus(
        `X-Ray complete in ${res.totalMs} ms (${res.avgMs} ms/field, ${res.nanCount} NaN): ` +
          `${state.summary.validCount} valid, ${state.summary.missingCount + state.summary.errorCount} fixable, ${state.summary.otherCount} non-autofill.`,
        "ok",
      );
    } catch (err) {
      if (!isDisposedError(err)) {
        setStatus(`Stage 1 TinyBERT X-Ray failed: ${String(err?.message || err)}`, "err");
      }
    } finally {
      state.busyStage1 = false;
      setProgress(0, 100, false);
      syncControls();
      if (state.pendingStage1Rerun) {
        state.pendingStage1Rerun = false;
        void runStage1AutofillXray();
      }
    }
  }

  async function runStage2PayloadScrub() {
    if (!state.parsedForm) return;
    if (state.busyStage2) {
      state.pendingStage2Rerun = true;
      return;
    }
    state.busyStage2 = true;
    state.pendingStage2Rerun = false;
    syncControls();
    const myEpoch = state.epoch;

    try {
      const ok = await ensureStage2Ready();
      if (!ok || myEpoch !== state.epoch) return;

      recomputeDerivedState();
      const payload = state.payloadText;
      if (!payload.trim()) {
        setStatus("Enter sample values into the preview form before scrubbing.", "err");
        return;
      }

      setProgress(65, 100, true);
      setStatus("Scanning live submission payload with Nym Multilingual ModernBERT PII (81 BIO labels)…");
      await yieldToMain();

      const res = await piiClient.request({
        type: "analyze",
        text: payload,
        minScore: 0.25,
        aggregationStrategy: "simple",
      });
      if (myEpoch !== state.epoch) return;

      state.stage2Result = res;
      state.diagnostics.stage2Ms = res.ms ?? 0;
      state.diagnostics.stage2Spans = (res.spans || []).length;
      state.diagnostics.stage2Nan = res.nanCount ?? 0;

      renderAll();
      setProgress(100, 100, true);
      const scrubbedCount = state.redactionOutput?.redactedCount || 0;
      const leakNote = state.crossStageLeaks.length > 0
        ? ` · ${state.crossStageLeaks.length} shadow PII leak alert(s)`
        : "";
      setStatus(
        `Payload scrubbed locally in ${res.ms} ms (${scrubbedCount} PII span(s), ${res.nanCount ?? 0} NaN${leakNote}). Zero bytes sent over the network.`,
        "ok",
      );
    } catch (err) {
      if (!isDisposedError(err)) {
        setStatus(`Stage 2 PII scrub failed: ${String(err?.message || err)}`, "err");
      }
    } finally {
      state.busyStage2 = false;
      setProgress(0, 100, false);
      syncControls();
      if (state.pendingStage2Rerun) {
        state.pendingStage2Rerun = false;
        void runStage2PayloadScrub();
      }
    }
  }

  // ── UI Event Wiring ────────────────────────────────────────────────────────

  runXrayBtn?.addEventListener("click", () => {
    void runStage1AutofillXray();
  });

  runPiiScrubBtn?.addEventListener("click", () => {
    void runStage2PayloadScrub();
  });

  liveFormEl?.addEventListener("submit", (e) => {
    e.preventDefault();
    recomputeDerivedState();
    renderPayloadScrubber();
    if (state.ready.pii) {
      void runStage2PayloadScrub();
    } else {
      setStatus(
        `Captured local form submission (${state.payloadText.length} chars, zero network requests). Click "Download & Scrub Payload" to run Stage 2 PII redaction.`,
        "ok",
      );
    }
  });

  for (const btn of viewModeGroup?.querySelectorAll("[data-view]") || []) {
    btn.addEventListener("click", () => {
      state.viewMode = btn.dataset.view;
      if (state.viewMode === "raw" && rawHtmlInput) {
        rawHtmlInput.value = state.rawHtml;
      }
      syncControls();
    });
  }

  overlayToggleBtn?.addEventListener("click", () => {
    state.showOverlay = !state.showOverlay;
    renderLiveFormPreview();
    syncControls();
  });

  contextToggleBtn?.addEventListener("click", () => {
    state.includeContext = !state.includeContext;
    renderAuditAndInspector();
    syncControls();
    if (state.ready.autofill) void runStage1AutofillXray();
  });

  blindToggleBtn?.addEventListener("click", () => {
    state.blindMode = !state.blindMode;
    renderAuditAndInspector();
    syncControls();
    if (state.ready.autofill) void runStage1AutofillXray();
  });

  parseRawHtmlBtn?.addEventListener("click", () => {
    loadRawHtmlSnippet(rawHtmlInput?.value || "", "pasted-snippet");
  });

  applyFieldFixBtn?.addEventListener("click", () => {
    const field = state.parsedForm?.fields?.find((f) => f.key === state.selectedFieldKey);
    if (!field) return;
    if (applyPatchToField(field)) {
      renderAll();
      if (rawHtmlInput) rawHtmlInput.value = state.fixedOutput.html;
      if (state.ready.autofill) void runStage1AutofillXray();
    }
  });

  applyAllFixesBtn?.addEventListener("click", () => {
    applyAllSemanticFixes();
  });

  payloadFormatSelect?.addEventListener("change", () => {
    state.payloadFormat = payloadFormatSelect.value;
    state.stage2Result = null;
    recomputeDerivedState();
    renderPayloadScrubber();
    if (state.ready.pii) void runStage2PayloadScrub();
  });

  redactionPolicySelect?.addEventListener("change", () => {
    state.redactionPolicy = redactionPolicySelect.value;
    recomputeDerivedState();
    renderPayloadScrubber();
  });

  piiThresholdInput?.addEventListener("input", () => {
    state.piiThreshold = Number(piiThresholdInput.value) || DEFAULT_PII_THRESHOLD;
    if (piiThresholdOut) piiThresholdOut.textContent = state.piiThreshold.toFixed(2);
    recomputeDerivedState();
    renderPayloadScrubber();
  });

  copyFixedHtmlBtn?.addEventListener("click", () => {
    void copyTextSafe(state.fixedOutput.html, "fixed semantic HTML");
  });

  downloadFixedHtmlBtn?.addEventListener("click", () => {
    const blob = new Blob([state.fixedOutput.html + "\n"], { type: "text/html;charset=utf-8" });
    triggerBlobDownload(blob, `form-xray-${state.presetId}-fixed.html`);
    setStatus(`Downloaded form-xray-${state.presetId}-fixed.html.`, "ok");
  });

  copyScrubbedBtn?.addEventListener("click", () => {
    if (!state.redactionOutput) return;
    void copyTextSafe(state.redactionOutput.redactedText, "scrubbed payload");
  });

  function exportAuditReportFile() {
    const json = buildAuditReportJson({
      presetId: state.presetId,
      parsedForm: state.parsedForm,
      stage1ByKey: state.stage1ByKey,
      auditsByKey: state.auditsByKey,
      summary: state.summary,
      stage2Result: state.stage2Result,
      crossStageLeaks: state.crossStageLeaks,
      redactionPolicy: state.redactionPolicy,
      fixedHtml: state.fixedOutput.html,
      diagnostics: state.diagnostics,
    });
    const blob = new Blob([json + "\n"], { type: "application/json;charset=utf-8" });
    triggerBlobDownload(blob, `form-xray-${state.presetId}-audit.json`);
    setStatus(`Downloaded form-xray-${state.presetId}-audit.json.`, "ok");
  }

  downloadReportBtn?.addEventListener("click", exportAuditReportFile);
  dialogCopyHtmlBtn?.addEventListener("click", () => {
    void copyTextSafe(state.fixedOutput.html, "fixed semantic HTML");
  });
  dialogDownloadHtmlBtn?.addEventListener("click", () => {
    const blob = new Blob([state.fixedOutput.html + "\n"], { type: "text/html;charset=utf-8" });
    triggerBlobDownload(blob, `form-xray-${state.presetId}-fixed.html`);
  });
  dialogDownloadReportBtn?.addEventListener("click", exportAuditReportFile);

  // Dialog fallback when Invoker Commands are unsupported
  const hasNativeInvokers = Boolean(
    globalThis.HTMLButtonElement?.prototype && "commandForElement" in globalThis.HTMLButtonElement.prototype,
  );
  if (!hasNativeInvokers && exportDialog) {
    openDiffModalBtn?.addEventListener("click", () => {
      if (typeof exportDialog.showModal === "function" && !exportDialog.open) {
        exportDialog.showModal();
      }
    });
    for (const closer of [dialogCloseBtn, dialogDoneBtn]) {
      closer?.addEventListener("click", () => {
        if (exportDialog.open) exportDialog.close();
      });
    }
  }
  exportDialog?.addEventListener("click", (e) => {
    if (e.target === exportDialog && exportDialog.open) exportDialog.close();
  });

  // File upload, drag-drop, and PWA launchQueue support
  htmlFileInput?.addEventListener("change", () => {
    const file = htmlFileInput.files?.[0];
    if (file) void loadUploadedFile(file);
    htmlFileInput.value = "";
  });

  if (workspaceFrame) {
    workspaceFrame.addEventListener("dragover", (e) => {
      e.preventDefault();
      workspaceFrame.dataset.dropHover = "true";
    });
    workspaceFrame.addEventListener("dragleave", () => {
      delete workspaceFrame.dataset.dropHover;
    });
    workspaceFrame.addEventListener("drop", (e) => {
      e.preventDefault();
      delete workspaceFrame.dataset.dropHover;
      const file = e.dataTransfer?.files?.[0];
      if (file) void loadUploadedFile(file);
    });
  }

  if (globalThis.launchQueue?.setConsumer) {
    globalThis.launchQueue.setConsumer(async (launchParams) => {
      const handle = launchParams?.files?.[0];
      if (!handle) return;
      try {
        const file = await handle.getFile();
        await loadUploadedFile(file);
      } catch (err) {
        setStatus(`Could not open launched form file: ${String(err?.message || err)}`, "err");
      }
    });
  }

  // ── Shared createModelLoader + createModelPack({ tuckIndividual: true }) ───

  autofillLoader = createModelLoader({
    mount: $("loader-autofill"),
    group: false,
    label: "Stage 1 · Mozilla TinyBERT Autofill",
    model: {
      modelId: "Mozilla/tinybert-address-autofill",
      runtime: STAGE1_RUNTIME,
      dtype: STAGE1_DTYPE,
      sizeMB: STAGE1_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => autofillClient.load(onProgress),
    onReady: () => {
      state.ready.autofill = true;
      syncControls();
    },
    onError: (err) => {
      state.ready.autofill = false;
      setStatus(`Stage 1 TinyBERT load error: ${String(err?.message || err)}`, "err");
      syncControls();
    },
    dispose: () => autofillClient.dispose("TinyBERT Autofill released from memory"),
    onDispose: () => {
      state.ready.autofill = false;
      syncControls();
    },
  });

  piiLoader = createModelLoader({
    mount: $("loader-pii"),
    group: false,
    label: "Stage 2 · Nym Multilingual PII",
    model: {
      modelId: "onnx-community/nym-pii-multilingual-ONNX",
      runtime: STAGE2_RUNTIME,
      dtype: STAGE2_DTYPE,
      sizeMB: STAGE2_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => piiClient.load(onProgress),
    onReady: () => {
      state.ready.pii = true;
      syncControls();
    },
    onError: (err) => {
      state.ready.pii = false;
      setStatus(`Stage 2 Nym PII load error: ${String(err?.message || err)}`, "err");
      syncControls();
    },
    dispose: () => piiClient.dispose("Nym PII released from memory"),
    onDispose: () => {
      state.ready.pii = false;
      syncControls();
    },
  });

  const packMount = dom.querySelector("[data-model-pack]");
  if (packMount && typeof createModelPack === "function") {
    studioPack = createModelPack({
      mount: packMount,
      loaders: [autofillLoader, piiLoader],
      title: `Form X-Ray Local Engine (~${COMBINED_PACK_SIZE_MB.toFixed(1)} MB CPU WASM · 2 Models)`,
      description:
        "Stage 1 (~16.2 MB) runs Mozilla TinyBERT 66-class form X-Ray standalone; Stage 2 (~195.3 MB) adds Nym Multilingual ModernBERT 81-label payload PII scrubbing.",
      tuckIndividual: true,
    });
  }

  // Register WebMCP tools with clean pagehide teardown
  const webMcp = registerFormXrayWebMcpTools({
    getState: () => state,
    loadFormOrPreset: ({ presetId, rawHtml } = {}) => {
      if (rawHtml) return loadRawHtmlSnippet(rawHtml, "webmcp-snippet");
      loadPreset(presetId || FORM_PRESETS[0].id);
      return { ok: true, presetId: state.presetId, fieldCount: state.parsedForm?.fields?.length || 0 };
    },
    exportReport: () => ({
      reportJson: buildAuditReportJson({
        presetId: state.presetId,
        parsedForm: state.parsedForm,
        stage1ByKey: state.stage1ByKey,
        auditsByKey: state.auditsByKey,
        summary: state.summary,
        stage2Result: state.stage2Result,
        crossStageLeaks: state.crossStageLeaks,
        redactionPolicy: state.redactionPolicy,
        fixedHtml: state.fixedOutput.html,
        diagnostics: state.diagnostics,
      }),
      fixedHtml: state.fixedOutput.html,
    }),
  });

  globalThis.addEventListener("pagehide", () => {
    webMcp.cleanup();
    shell.destroy?.();
    autofillClient.terminate();
    piiClient.terminate();
  });

  // Initial render with Broken Checkout preset
  loadPreset(FORM_PRESETS[0].id);

  return {
    state,
    runStage1AutofillXray,
    runStage2PayloadScrub,
    loadPreset,
    loadRawHtmlSnippet,
    applyAllSemanticFixes,
  };
}
