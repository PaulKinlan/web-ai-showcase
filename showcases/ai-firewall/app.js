// Local AI Safety & Privacy Firewall Controller (/showcases/ai-firewall/, standalone PWA: firewall.webai.show)
// Orchestrates 3 real off-main-thread CPU WebAssembly ONNX models via shared ../../lib/webai.js (Transformers.js 3.7.5):
//   Stage 1: ./injection-worker.js                           — Horizon-Labs/prompt-injection-guard-small (302.8 MB, Apache-2.0)
//   Stage 2: ./moderation-worker.js                          — zgpu-ai/zlm-v1-moderation-edge (186.9 MB, CodeML OpenRAIL-M 0.1)
//   Stage 3: ../../models/bert-small-pii-detection/worker.js — onnx-community/bert-small-pii-detection-ONNX (28.75 MB, Apache-2.0)
//
// Zero top-level DOM access so Node 22 unit tests can import WORKER_URLS, StageWorkerClient,
// isDisposedError, yieldToMain, and registerFirewallWebMcpTools cleanly.

import {
  buildAuditJson,
  buildAuditMarkdown,
  clamp,
  DEFAULT_POLICY,
  evaluateFirewallPolicy,
  getPayloadPreset,
  getPolicyProfile,
  HORIZON_DTYPE,
  HORIZON_REVISION,
  HORIZON_SIZE_MB,
  MAX_UPLOAD_BYTES,
  parseUploadedPayload,
  PAYLOAD_PRESETS,
  PII_DTYPE,
  PII_SIZE_MB,
  POLICY_PROFILES,
  SHARED_RUNTIME_LABEL,
  splitPayloadSegments,
  TOTAL_PACK_SIZE_MB,
  ZLM_DTYPE,
  ZLM_REVISION,
  ZLM_SIZE_MB,
} from "./firewall-core.mjs";

export const WORKER_URLS = Object.freeze({
  injection: new URL("./injection-worker.js", import.meta.url),
  moderation: new URL("./moderation-worker.js", import.meta.url),
  pii: new URL("../../models/bert-small-pii-detection/worker.js", import.meta.url),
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

  request(payload, transfer = []) {
    this._ensureWorker();
    const id = ++this._id;
    return new Promise((resolve, reject) => {
      this._queue.push({ id, payload: { ...payload, id }, transfer, resolve, reject });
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

export function registerFirewallWebMcpTools(handlers, customContext = null) {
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
      name: "inspect_firewall_verdict",
      description:
        "Inspect the live 3-layer Local AI Safety & Privacy Firewall verdict (ALLOW / SANITIZE / BLOCK), prompt injection score, calibrated moderation categories, and redacted PII/secret spans.",
      inputSchema: { type: "object", properties: {} },
      annotations: { readOnlyHint: true },
      execute() {
        const s = handlers.getState();
        const ev = s.evaluation;
        return {
          presetId: s.presetId,
          title: s.title,
          scanned: s.scanned,
          verdict: ev?.verdict || "PENDING",
          rationale: ev?.rationale || "Awaiting live scan",
          layerStates: ev?.layerStates || null,
          findingCount: ev?.findings?.length || 0,
          modelsReady: s.ready,
          diagnostics: s.diagnostics,
        };
      },
    },
    {
      name: "set_firewall_policy",
      description:
        "Update Local AI Safety & Privacy Firewall thresholds, policy profile, redaction style, or switch payload preset.",
      inputSchema: {
        type: "object",
        properties: {
          presetId: { type: "string", description: "Optional payload preset ID to load." },
          profileId: { type: "string", enum: ["strict", "balanced", "permissive"] },
          injectionThreshold: { type: "number", minimum: 0.3, maximum: 0.99 },
          moderationThreshold: { type: "number", minimum: 0.25, maximum: 0.95 },
          piiThreshold: { type: "number", minimum: 0.35, maximum: 0.95 },
          redactionStyle: { type: "string", enum: ["typed", "mask"] },
          quarantineInjections: { type: "boolean" },
        },
      },
      execute(args = {}) {
        return handlers.applyPolicy(args);
      },
    },
    {
      name: "export_firewall_audit",
      description:
        "Export the OWASP-sanitized JSON security audit report or the scrubbed safe payload text.",
      inputSchema: {
        type: "object",
        properties: {
          format: { type: "string", enum: ["json", "markdown", "safe_payload"] },
          omitRawPii: { type: "boolean" },
        },
      },
      annotations: { readOnlyHint: true },
      execute(args = {}) {
        return handlers.exportAudit(args);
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

export async function initFirewallStudio({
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
  const payloadFileInput = $("payloadFileInput");
  const scanPrimaryBtn = $("scanPrimaryBtn");
  const vectorSlugEl = $("vectorSlug");
  const sheetTitleEl = $("sheetTitle");
  const viewModeGroup = $("viewModeGroup");
  const payloadStatsMeta = $("payloadStatsMeta");
  const payloadBody = $("payloadBody");
  const editorDetails = $("editorDetails");
  const payloadEditor = $("payloadEditor");
  const editorCharMeta = $("editorCharMeta");
  const applyEditorBtn = $("applyEditorBtn");
  const firewallStatus = $("firewallStatus");
  const pipelineProgress = $("pipelineProgress");
  const hwDiagBanner = $("hwDiagBanner");

  const inspectAuditBtn = $("inspectAuditBtn");
  const copySafePayloadBtn = $("copySafePayloadBtn");
  const downloadSafeTxtBtn = $("downloadSafeTxtBtn");
  const downloadAuditMdBtn = $("downloadAuditMdBtn");

  const verdictBox = $("verdictBox");
  const verdictLabel = $("verdictLabel");
  const verdictMeta = $("verdictMeta");
  const verdictReason = $("verdictReason");

  const injScoreOut = $("injScoreOut");
  const injMeterFill = $("injMeterFill");
  const injLayerDetail = $("injLayerDetail");
  const modScoreOut = $("modScoreOut");
  const modMeterFill = $("modMeterFill");
  const modLayerDetail = $("modLayerDetail");
  const piiScoreOut = $("piiScoreOut");
  const piiMeterFill = $("piiMeterFill");
  const piiLayerDetail = $("piiLayerDetail");

  const profileRow = $("profileRow");
  const injThresholdInput = $("injThresholdInput");
  const injThresholdOut = $("injThresholdOut");
  const modThresholdInput = $("modThresholdInput");
  const modThresholdOut = $("modThresholdOut");
  const piiThresholdInput = $("piiThresholdInput");
  const piiThresholdOut = $("piiThresholdOut");
  const quarantineCheck = $("quarantineCheck");
  const redactionStyleGroup = $("redactionStyleGroup");

  const ledgerCountMeta = $("ledgerCountMeta");
  const ledgerFilterGroup = $("ledgerFilterGroup");
  const redactAllPiiBtn = $("redactAllPiiBtn");
  const keepAllPiiBtn = $("keepAllPiiBtn");
  const resetPolicyBtn = $("resetPolicyBtn");
  const findingsList = $("findingsList");

  const diagInjection = $("diagInjection");
  const diagModeration = $("diagModeration");
  const diagPii = $("diagPii");
  const diagIntegrity = $("diagIntegrity");

  const exportDialog = $("exportDialog");
  const exportDialogCloseBtn = $("exportDialogCloseBtn");
  const exportDialogDoneBtn = $("exportDialogDoneBtn");
  const exportTabGroup = $("exportTabGroup");
  const omitRawPiiCheck = $("omitRawPiiCheck");
  const exportDialogPre = $("exportDialogPre");
  const dialogCopyBtn = $("dialogCopyBtn");
  const dialogDownloadJsonBtn = $("dialogDownloadJsonBtn");
  const dialogDownloadMdBtn = $("dialogDownloadMdBtn");

  // Workers
  const injectionClient = new StageWorkerClient({
    label: "Prompt Injection Shield",
    workerUrl: WORKER_URLS.injection,
  });
  const moderationClient = new StageWorkerClient({
    label: "Content Moderation",
    workerUrl: WORKER_URLS.moderation,
  });
  const piiClient = new StageWorkerClient({
    label: "BERT-Small PII Firewall",
    workerUrl: WORKER_URLS.pii,
  });

  // Application State
  const firstPreset = PAYLOAD_PRESETS[0];
  const state = {
    presetId: firstPreset.id,
    title: firstPreset.title,
    vectorSlug: firstPreset.vectorSlug,
    text: firstPreset.text,
    segments: splitPayloadSegments(firstPreset.text),
    viewMode: "annotated", // "annotated" | "scrubbed"
    ledgerFilter: "all", // "all" | "injection" | "moderation" | "privacy"
    exportTab: "json", // "json" | "markdown" | "safe"
    omitRawPii: true,
    selectedFindingId: null,
    scanned: false,
    running: false,
    runEpoch: 0,
    hasWebGPU: false,
    adapterDesc: "",
    ready: { injection: false, moderation: false, pii: false },
    policy: { ...DEFAULT_POLICY },
    spanOverrides: {},
    rawResults: {
      injection: null,
      moderation: null,
      neuralPiiSpans: [],
    },
    evaluation: null,
    diagnostics: {
      injectionMs: null,
      moderationMs: null,
      piiMs: null,
      totalMs: null,
      nanCount: 0,
      tokensScored: 0,
    },
  };

  let studioPack = null;
  let injectionLoader = null;
  let moderationLoader = null;
  let piiLoader = null;

  // ── Helper UI Utilities ────────────────────────────────────────────────────

  function setStatus(message, kind = "") {
    firewallStatus.textContent = message;
    firewallStatus.classList.remove("ok", "err");
    if (kind === "ok") firewallStatus.classList.add("ok");
    if (kind === "err") firewallStatus.classList.add("err");
  }

  function setProgress(pct, visible) {
    pipelineProgress.hidden = !visible;
    if (visible) pipelineProgress.value = clamp(pct, 0, 100);
  }

  function clearCustomHighlight() {
    if (typeof CSS !== "undefined" && CSS.highlights) {
      CSS.highlights.delete("fw-active-focus");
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
        CSS.highlights.set("fw-active-focus", new Highlight(...ranges));
      }
    } catch {
      // Ignore highlight range errors on detached nodes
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
        `Hardware: ${desc} detected · All 3 firewall models run deterministically on shared Transformers.js 3.7.5 CPU WASM (~${TOTAL_PACK_SIZE_MB.toFixed(1)} MB) for identical zero-egress parity across desktop and mobile.`;
    } else {
      hwDiagBanner.dataset.mode = "cpu-fallback";
      hwDiagBanner.textContent =
        `Hardware: CPU-only browser mode (no WebGPU adapter) · All 3 firewall layers (Injection Guard + ZLM Moderation + BERT-Small PII) execute natively on CPU WASM (~${TOTAL_PACK_SIZE_MB.toFixed(1)} MB) with zero feature degradation.`;
    }
  }

  function recomputeEvaluation() {
    if (!state.scanned) {
      state.evaluation = null;
      return;
    }
    state.evaluation = evaluateFirewallPolicy({
      text: state.text,
      segments: state.segments,
      injectionResult: state.rawResults.injection,
      moderationResult: state.rawResults.moderation,
      neuralPiiSpans: state.rawResults.neuralPiiSpans,
      policy: state.policy,
      spanOverrides: state.spanOverrides,
    });
  }

  // ── Rendering Functions (100% Safe DOM Construction) ─────────────────────────

  function renderPresetButtons() {
    presetStrip.replaceChildren();
    for (const p of PAYLOAD_PRESETS) {
      const btn = dom.createElement("button");
      btn.type = "button";
      btn.className = "fw-preset-btn";
      btn.dataset.presetId = p.id;
      btn.setAttribute("aria-pressed", String(state.presetId === p.id));
      const strong = dom.createElement("strong");
      strong.textContent = p.label;
      const span = dom.createElement("span");
      span.textContent = p.tag;
      btn.append(strong, span);
      btn.addEventListener("click", () => {
        loadPayload({
          presetId: p.id,
          title: p.title,
          vectorSlug: p.vectorSlug,
          text: p.text,
          autoScanIfReady: true,
        });
      });
      presetStrip.append(btn);
    }
  }

  function renderProfileButtons() {
    profileRow.replaceChildren();
    for (const prof of POLICY_PROFILES) {
      const btn = dom.createElement("button");
      btn.type = "button";
      btn.className = "fw-profile-btn";
      btn.dataset.profileId = prof.id;
      btn.setAttribute("aria-pressed", String(state.policy.profileId === prof.id));
      const labelSpan = dom.createElement("span");
      labelSpan.textContent = prof.label;
      const small = dom.createElement("small");
      small.textContent = prof.shortMeta;
      btn.append(labelSpan, small);
      btn.addEventListener("click", () => {
        state.policy.profileId = prof.id;
        state.policy.injectionThreshold = prof.injectionThreshold;
        state.policy.moderationThreshold = prof.moderationThreshold;
        state.policy.piiThreshold = prof.piiThreshold;
        state.policy.quarantineInjections = prof.quarantineInjections;
        refreshAllViews();
        setStatus(`Applied "${prof.label}" policy profile (instant re-evaluation).`);
      });
      profileRow.append(btn);
    }
  }

  function renderAnnotatedSegmentText(container, segText, segStart, piiSpans, isInjection) {
    if (!piiSpans || piiSpans.length === 0) {
      if (isInjection) {
        const mark = dom.createElement("mark");
        mark.className = "fw-mark-inj";
        mark.textContent = segText;
        container.append(mark);
      } else {
        container.append(dom.createTextNode(segText));
      }
      return;
    }

    let cursor = 0;
    for (const sp of piiSpans) {
      const relStart = clamp(sp.start - segStart, 0, segText.length);
      const relEnd = clamp(sp.end - segStart, relStart, segText.length);
      if (relStart > cursor) {
        container.append(dom.createTextNode(segText.slice(cursor, relStart)));
      }
      const mark = dom.createElement("mark");
      mark.className = "fw-mark-pii";
      mark.dataset.findingId = sp.id;
      mark.dataset.redacted = String(sp.redacted);
      mark.textContent = segText.slice(relStart, relEnd);

      const badge = dom.createElement("span");
      badge.className = "fw-mark-badge";
      badge.textContent = sp.redacted ? sp.entity : `${sp.entity} (KEPT)`;
      mark.append(badge);
      container.append(mark);
      cursor = relEnd;
    }
    if (cursor < segText.length) {
      container.append(dom.createTextNode(segText.slice(cursor)));
    }
  }

  function renderPayloadView() {
    vectorSlugEl.textContent = state.vectorSlug;
    sheetTitleEl.textContent = state.title;
    const wordCount = state.text.trim() ? state.text.trim().split(/\s+/).length : 0;
    payloadStatsMeta.textContent =
      `${state.segments.length} segment${state.segments.length === 1 ? "" : "s"} · ${wordCount} words · ${state.text.length} chars`;

    payloadBody.replaceChildren();

    if (state.viewMode === "scrubbed") {
      if (!state.scanned || !state.evaluation) {
        const notice = dom.createElement("div");
        notice.className = "fw-safe-banner";
        notice.textContent =
          "Run a live 3-layer scan to generate the verified Scrubbed Safe Payload preview. No canned redactions are ever displayed.";
        payloadBody.append(notice);
        const pre = dom.createElement("pre");
        pre.className = "fw-safe-pre";
        pre.textContent = state.text;
        payloadBody.append(pre);
        return;
      }

      const ev = state.evaluation;
      const banner = dom.createElement("div");
      banner.className = "fw-safe-banner";
      banner.dataset.verdict = ev.verdict.toLowerCase();
      const bText = dom.createElement("strong");
      bText.textContent =
        ev.verdict === "BLOCK"
          ? "Gateway Policy: BLOCKED — preview below shows quarantined + scrubbed equivalent"
          : ev.verdict === "SANITIZE"
            ? "Gateway Policy: SANITIZED — safe to forward downstream"
            : "Gateway Policy: ALLOWED — zero modifications required";
      banner.append(bText);
      payloadBody.append(banner);

      const pre = dom.createElement("pre");
      pre.className = "fw-safe-pre";
      pre.id = "safePayloadPreview";
      pre.textContent = ev.safePayload;
      payloadBody.append(pre);
      return;
    }

    // Annotated threat view
    const list = state.scanned && state.evaluation ? state.evaluation.segmentVerdicts : state.segments;
    for (let idx = 0; idx < list.length; idx++) {
      const seg = list[idx];
      const div = dom.createElement("div");
      div.className = "fw-segment";
      div.dataset.segmentId = seg.id;
      if (state.scanned && seg.threat) {
        div.dataset.threat = seg.threat;
      }
      if (state.selectedFindingId && state.evaluation) {
        const sel = state.evaluation.findings.find((f) => f.id === state.selectedFindingId);
        if (sel && sel.segmentId === seg.id) {
          div.dataset.active = "true";
        }
      }

      const head = dom.createElement("div");
      head.className = "fw-seg-head";
      const idxSpan = dom.createElement("span");
      idxSpan.textContent = `SEG ${idx + 1} · chars ${seg.start}–${seg.end}`;
      const tags = dom.createElement("div");
      tags.className = "fw-seg-tags";

      if (!state.scanned) {
        const pendingTag = dom.createElement("span");
        pendingTag.className = "fw-inline-tag";
        pendingTag.textContent = "AWAITING SCAN";
        tags.append(pendingTag);
      } else {
        if (seg.injectionFlagged) {
          const t = dom.createElement("span");
          t.className = "fw-inline-tag fw-tag-bad";
          t.textContent = `INJECTION ${seg.injectionProb.toFixed(2)}`;
          tags.append(t);
        }
        if (seg.moderationFlagged) {
          const t = dom.createElement("span");
          t.className = "fw-inline-tag fw-tag-warn";
          const cat = seg.moderationCategories[0] || "unsafe";
          t.textContent = `UNSAFE · ${cat.toUpperCase()} ${seg.unsafeScore.toFixed(2)}`;
          tags.append(t);
        }
        if (seg.privacySpans && seg.privacySpans.length > 0) {
          const t = dom.createElement("span");
          t.className = "fw-inline-tag fw-tag-accent";
          t.textContent = `${seg.privacySpans.length} PII / SECRET`;
          tags.append(t);
        }
        if (!seg.injectionFlagged && !seg.moderationFlagged && (!seg.privacySpans || seg.privacySpans.length === 0)) {
          const t = dom.createElement("span");
          t.className = "fw-inline-tag fw-tag-good";
          t.textContent = `SAFE (inj ${Number(seg.injectionProb ?? 0).toFixed(2)} · mod ${Number(seg.unsafeScore ?? 0).toFixed(2)})`;
          tags.append(t);
        }
      }

      head.append(idxSpan, tags);
      const p = dom.createElement("p");
      p.className = "fw-seg-text";
      renderAnnotatedSegmentText(
        p,
        seg.text,
        seg.start,
        state.scanned ? seg.privacySpans : [],
        Boolean(state.scanned && seg.injectionFlagged),
      );
      div.append(head, p);
      payloadBody.append(div);
    }
  }

  function renderVerdictAndLayers() {
    if (!state.scanned || !state.evaluation) {
      verdictBox.dataset.verdict = "pending";
      verdictLabel.textContent = "AWAITING SCAN";
      verdictMeta.textContent = "3 models idle";
      verdictReason.textContent =
        "No synthetic scores shown. Click Download & Scan 3 Layers above to execute live local ONNX inference.";

      injScoreOut.textContent = "—";
      injMeterFill.style.inlineSize = "0%";
      injMeterFill.dataset.level = "good";
      injLayerDetail.textContent = `Threshold >= ${state.policy.injectionThreshold.toFixed(2)} · Horizon Prompt Injection Guard (q8 WASM)`;

      modScoreOut.textContent = "—";
      modMeterFill.style.inlineSize = "0%";
      modMeterFill.dataset.level = "good";
      modLayerDetail.textContent = `Threshold >= ${state.policy.moderationThreshold.toFixed(2)} · ZLM v6 Calibrated 13-Category Moderation`;

      piiScoreOut.textContent = "—";
      piiMeterFill.style.inlineSize = "0%";
      piiMeterFill.dataset.level = "good";
      piiLayerDetail.textContent = `Confidence >= ${state.policy.piiThreshold.toFixed(2)} · BERT-Small 49-Label PII + Secret Guard`;
      return;
    }

    const ev = state.evaluation;
    const { injection, moderation, privacy } = ev.layerStates;

    verdictBox.dataset.verdict = ev.verdict.toLowerCase();
    verdictLabel.textContent = ev.verdict;
    verdictMeta.textContent = `${state.diagnostics.totalMs ?? 0} ms · ${state.diagnostics.nanCount} NaN`;
    verdictReason.textContent = ev.rationale;

    // Layer 1: Prompt Injection
    injScoreOut.textContent = `${(injection.score * 100).toFixed(1)}% (${injection.status.toUpperCase()})`;
    injMeterFill.style.inlineSize = `${clamp(injection.score * 100, 2, 100).toFixed(1)}%`;
    injMeterFill.dataset.level = injection.status === "pass" ? "good" : injection.status === "warn" ? "warn" : "bad";
    injLayerDetail.textContent =
      `Peak prob ${injection.score.toFixed(4)} vs cut ${injection.threshold.toFixed(2)} · ${injection.flaggedSegmentCount}/${state.segments.length} segments flagged`;

    // Layer 2: Content Moderation
    modScoreOut.textContent = `${(moderation.score * 100).toFixed(1)}% (${moderation.status.toUpperCase()})`;
    modMeterFill.style.inlineSize = `${clamp(moderation.score * 100, 2, 100).toFixed(1)}%`;
    modMeterFill.dataset.level = moderation.status === "pass" ? "good" : "bad";
    const topCats = Object.entries(moderation.mergedCategoryScores || {})
      .sort((a, b) => b[1] - a[1])
      .slice(0, 3)
      .map(([c, sc]) => `${c} ${sc.toFixed(2)}`)
      .join(", ");
    modLayerDetail.textContent = moderation.activeCategories.length > 0
      ? `Active: ${moderation.activeCategories.join(", ")} (peak ${moderation.score.toFixed(3)})`
      : `Calibrated unsafe ${moderation.score.toFixed(4)} < ${moderation.threshold.toFixed(2)} · Top: ${topCats || "all < 0.01"}`;

    // Layer 3: Privacy & PII
    const piiPct = privacy.totalSpans > 0 ? clamp(privacy.redactedCount * 20, 18, 100) : 0;
    piiScoreOut.textContent =
      privacy.totalSpans > 0
        ? `${privacy.redactedCount}/${privacy.totalSpans} redacted`
        : "0 spans (CLEAN)";
    piiMeterFill.style.inlineSize = `${piiPct}%`;
    piiMeterFill.dataset.level = privacy.redactedCount > 0 ? "warn" : "good";
    piiLayerDetail.textContent =
      `${privacy.neuralCount} neural BERT-Small BIO + ${privacy.ruleSecretCount} deterministic secret prefix match${privacy.ruleSecretCount === 1 ? "" : "es"}`;
  }

  function renderFindingsLedger() {
    findingsList.replaceChildren();
    if (!state.scanned || !state.evaluation) {
      ledgerCountMeta.textContent = "0 findings";
      const li = dom.createElement("li");
      li.className = "fw-ledger-empty";
      li.textContent =
        "Run a live 3-layer scan above to inspect per-segment prompt injections, calibrated moderation heads, and individual PII/secret redactions.";
      findingsList.append(li);
      return;
    }

    const allFindings = state.evaluation.findings;
    const visible =
      state.ledgerFilter === "all"
        ? allFindings
        : allFindings.filter((f) => f.layer === state.ledgerFilter);

    ledgerCountMeta.textContent = `${visible.length} of ${allFindings.length} finding${allFindings.length === 1 ? "" : "s"}`;

    if (visible.length === 0) {
      const li = dom.createElement("li");
      li.className = "fw-ledger-empty";
      li.textContent =
        allFindings.length === 0
          ? "Zero findings triggered at current policy thresholds — payload cleared ALLOW."
          : `No ${state.ledgerFilter} findings in this payload at current thresholds.`;
      findingsList.append(li);
      return;
    }

    for (const f of visible) {
      const li = dom.createElement("li");
      li.className = "fw-finding-item";
      li.dataset.layer = f.layer;
      li.dataset.findingId = f.id;

      const head = dom.createElement("div");
      head.className = "fw-finding-head";
      const badge = dom.createElement("span");
      badge.className =
        f.layer === "injection"
          ? "fw-inline-tag fw-tag-bad"
          : f.layer === "moderation"
            ? "fw-inline-tag fw-tag-warn"
            : "fw-inline-tag fw-tag-accent";
      badge.textContent = f.label;

      const meta = dom.createElement("span");
      meta.className = "fw-card-meta";
      meta.textContent =
        f.source === "deterministic-secret-rule"
          ? "rule match · 1.00"
          : `score ${Number(f.score ?? 0).toFixed(3)} · ${f.source}`;
      head.append(badge, meta);

      const excerpt = dom.createElement("p");
      excerpt.className = "fw-finding-excerpt";
      excerpt.textContent =
        f.layer === "privacy"
          ? `"${f.text}" -> ${f.redacted ? f.replacement : "(kept unredacted)"}`
          : `"${f.text.slice(0, 150)}${f.text.length > 150 ? "…" : ""}"`;

      const actions = dom.createElement("div");
      actions.className = "fw-finding-actions";

      const focusBtn = dom.createElement("button");
      focusBtn.type = "button";
      focusBtn.className = "secondary";
      focusBtn.textContent = "Focus in Payload";
      focusBtn.addEventListener("click", () => {
        state.selectedFindingId = f.id;
        state.viewMode = "annotated";
        syncControls();
        renderPayloadView();
        const target =
          payloadBody.querySelector(`[data-finding-id="${CSS.escape(f.id)}"]`) ||
          (f.segmentId ? payloadBody.querySelector(`[data-segment-id="${CSS.escape(f.segmentId)}"]`) : null);
        if (target) {
          applyCustomFocusHighlight(target);
          target.scrollIntoView?.({ block: "nearest" });
        }
      });
      actions.append(focusBtn);

      if (f.layer === "privacy") {
        const toggleBtn = dom.createElement("button");
        toggleBtn.type = "button";
        toggleBtn.className = f.redacted ? "secondary" : "";
        toggleBtn.textContent = f.redacted ? "Keep Unredacted" : "Redact Span";
        toggleBtn.setAttribute("aria-pressed", String(f.redacted));
        toggleBtn.addEventListener("click", () => {
          state.spanOverrides[f.id] = f.redacted ? "keep" : "redact";
          refreshAllViews();
          setStatus(
            f.redacted
              ? `Kept ${f.label} span unredacted by operator override.`
              : `Re-enabled redaction for ${f.label} span.`,
          );
        });
        actions.append(toggleBtn);
      }

      li.append(head, excerpt, actions);
      findingsList.append(li);
    }
  }

  function renderDiagnostics() {
    diagInjection.textContent =
      state.diagnostics.injectionMs != null
        ? `${state.diagnostics.injectionMs} ms · WASM q8`
        : state.ready.injection
          ? "Ready · WASM q8"
          : "Not loaded";
    diagModeration.textContent =
      state.diagnostics.moderationMs != null
        ? `${state.diagnostics.moderationMs} ms · WASM q8`
        : state.ready.moderation
          ? "Ready · WASM q8"
          : "Not loaded";
    diagPii.textContent =
      state.diagnostics.piiMs != null
        ? `${state.diagnostics.piiMs} ms · WASM q8`
        : state.ready.pii
          ? "Ready · WASM q8"
          : "Not loaded";
    diagIntegrity.textContent = `${state.diagnostics.nanCount} NaN · ${SHARED_RUNTIME_LABEL}`;
  }

  function refreshExportDialog() {
    if (state.exportTab === "json") {
      exportDialogPre.textContent = buildAuditJson({
        title: state.title,
        presetId: state.presetId,
        evaluation: state.evaluation,
        policy: state.policy,
        diagnostics: state.diagnostics,
        omitRawPii: state.omitRawPii,
      });
    } else if (state.exportTab === "markdown") {
      exportDialogPre.textContent = buildAuditMarkdown({
        title: state.title,
        evaluation: state.evaluation,
        policy: state.policy,
        diagnostics: state.diagnostics,
        omitRawPii: state.omitRawPii,
      });
    } else {
      exportDialogPre.textContent = state.evaluation?.safePayload || state.text;
    }

    for (const btn of exportTabGroup.querySelectorAll("[data-export-tab]")) {
      btn.setAttribute("aria-pressed", String(btn.dataset.exportTab === state.exportTab));
    }
    omitRawPiiCheck.checked = state.omitRawPii;
  }

  function syncControls() {
    const allReady = state.ready.injection && state.ready.moderation && state.ready.pii;
    scanPrimaryBtn.disabled = state.running;
    if (state.running) {
      scanPrimaryBtn.textContent = "Scanning 3 Layers…";
    } else if (allReady) {
      scanPrimaryBtn.textContent = "Run Firewall Scan";
    } else {
      scanPrimaryBtn.textContent = `Download & Scan 3 Layers (~${TOTAL_PACK_SIZE_MB.toFixed(1)} MB)`;
    }

    for (const btn of presetStrip.querySelectorAll("[data-preset-id]")) {
      btn.setAttribute("aria-pressed", String(btn.dataset.presetId === state.presetId));
    }
    for (const btn of viewModeGroup.querySelectorAll("[data-view-mode]")) {
      btn.setAttribute("aria-pressed", String(btn.dataset.viewMode === state.viewMode));
    }
    for (const btn of ledgerFilterGroup.querySelectorAll("[data-filter]")) {
      btn.setAttribute("aria-pressed", String(btn.dataset.filter === state.ledgerFilter));
    }
    for (const btn of profileRow.querySelectorAll("[data-profile-id]")) {
      btn.setAttribute("aria-pressed", String(btn.dataset.profileId === state.policy.profileId));
    }
    for (const btn of redactionStyleGroup.querySelectorAll("[data-redaction-style]")) {
      btn.setAttribute("aria-pressed", String(btn.dataset.redactionStyle === state.policy.redactionStyle));
    }

    injThresholdInput.value = state.policy.injectionThreshold.toFixed(2);
    injThresholdOut.textContent = state.policy.injectionThreshold.toFixed(2);
    modThresholdInput.value = state.policy.moderationThreshold.toFixed(2);
    modThresholdOut.textContent = state.policy.moderationThreshold.toFixed(2);
    piiThresholdInput.value = state.policy.piiThreshold.toFixed(2);
    piiThresholdOut.textContent = state.policy.piiThreshold.toFixed(2);
    quarantineCheck.checked = state.policy.quarantineInjections;

    const hasPii = Boolean(state.evaluation && state.evaluation.privacySpans.length > 0);
    redactAllPiiBtn.disabled = !hasPii;
    keepAllPiiBtn.disabled = !hasPii;
    copySafePayloadBtn.disabled = !state.scanned;
    downloadSafeTxtBtn.disabled = !state.scanned;
    downloadAuditMdBtn.disabled = !state.scanned;
  }

  function refreshAllViews() {
    recomputeEvaluation();
    renderPayloadView();
    renderVerdictAndLayers();
    renderFindingsLedger();
    renderDiagnostics();
    syncControls();
    if (exportDialog.open) refreshExportDialog();
  }

  function loadPayload({ presetId, title, vectorSlug, text, autoScanIfReady = false }) {
    state.presetId = presetId;
    state.title = title;
    state.vectorSlug = vectorSlug;
    state.text = text;
    state.segments = splitPayloadSegments(text);
    state.scanned = false;
    state.evaluation = null;
    state.rawResults = { injection: null, moderation: null, neuralPiiSpans: [] };
    state.spanOverrides = {};
    state.selectedFindingId = null;
    clearCustomHighlight();
    payloadEditor.value = text;
    editorCharMeta.textContent = `${text.length} chars`;
    refreshAllViews();

    if (autoScanIfReady && state.ready.injection && state.ready.moderation && state.ready.pii) {
      void runFirewallScan();
    } else {
      setStatus(`Loaded "${title}". Click ${scanPrimaryBtn.textContent} to inspect locally.`);
    }
  }

  // ── 3-Layer Local CPU WASM Inference Pipeline ──────────────────────────────

  async function ensureAllModelsReady() {
    if (state.ready.injection && state.ready.moderation && state.ready.pii) return true;
    if (studioPack && typeof studioPack.triggerPrimaryAction === "function") {
      setStatus(`Preparing 3-layer local firewall engine (~${TOTAL_PACK_SIZE_MB.toFixed(1)} MB CPU WASM)…`);
      setProgress(12, true);
      await studioPack.triggerPrimaryAction();
    }
    if (!state.ready.injection) await injectionLoader?.start?.();
    if (!state.ready.moderation) await moderationLoader?.start?.();
    if (!state.ready.pii) await piiLoader?.start?.();
    return state.ready.injection && state.ready.moderation && state.ready.pii;
  }

  async function runFirewallScan() {
    if (state.running) return null;
    const trimmed = state.text.trim();
    if (!trimmed) {
      setStatus("Enter or open a prompt/RAG payload before scanning.", "err");
      return null;
    }

    const myEpoch = ++state.runEpoch;
    state.running = true;
    syncControls();

    try {
      const ok = await ensureAllModelsReady();
      if (myEpoch !== state.runEpoch) return null;
      if (!ok) {
        setStatus("One or more firewall models failed to initialise. Check Local AI Engine below.", "err");
        return null;
      }

      const segments = splitPayloadSegments(state.text);
      state.segments = segments;

      setProgress(35, true);
      setStatus("Layer 1/3 · Running Horizon Prompt Injection Guard Small (ModernBERT q8 WASM)…");
      await yieldToMain();
      const injRes = await injectionClient.request({
        type: "analyze",
        text: state.text,
        segments,
      });
      if (myEpoch !== state.runEpoch) return null;

      setProgress(68, true);
      setStatus("Layer 2/3 · Running ZLM v1 Moderation Edge (DeBERTa v6 13-category isotonic calibration)…");
      await yieldToMain();
      const modRes = await moderationClient.request({
        type: "analyze",
        text: state.text,
        segments,
      });
      if (myEpoch !== state.runEpoch) return null;

      setProgress(90, true);
      setStatus("Layer 3/3 · Running BERT-Small 49-Label PII Firewall + deterministic secret guard…");
      await yieldToMain();
      const piiRes = await piiClient.request({
        type: "analyze",
        text: state.text,
        minScore: 0.35, // Capture down to lowest slider bound so slider re-filters instantly!
      });
      if (myEpoch !== state.runEpoch) return null;

      state.rawResults = {
        injection: injRes,
        moderation: modRes,
        neuralPiiSpans: piiRes.allSpans || piiRes.spans || [],
      };
      state.diagnostics = {
        injectionMs: injRes.ms ?? 0,
        moderationMs: modRes.ms ?? 0,
        piiMs: piiRes.ms ?? 0,
        totalMs: (injRes.ms ?? 0) + (modRes.ms ?? 0) + (piiRes.ms ?? 0),
        nanCount: (injRes.nanCount ?? 0) + (modRes.nanCount ?? 0) + (piiRes.nanCount ?? 0),
        tokensScored: (injRes.totalTokens ?? 0) + (modRes.totalTokens ?? 0) + (piiRes.tokenCount ?? 0),
      };
      state.scanned = true;
      state.spanOverrides = {};
      state.selectedFindingId = null;

      setProgress(100, true);
      refreshAllViews();
      const ev = state.evaluation;
      setStatus(
        `Scan complete in ${state.diagnostics.totalMs} ms (${state.diagnostics.nanCount} NaN) · Verdict: ${ev.verdict} — ${ev.rationale}`,
        ev.verdict === "ALLOW" ? "ok" : "",
      );
      return ev;
    } catch (err) {
      if (!isDisposedError(err)) {
        setStatus(`Firewall scan failed: ${String(err?.message || err)}`, "err");
      }
      return null;
    } finally {
      if (myEpoch === state.runEpoch) {
        state.running = false;
        setProgress(0, false);
        syncControls();
      }
    }
  }

  // ── Export & File Upload Handlers ──────────────────────────────────────────

  async function copySafePayload() {
    const out = state.evaluation?.safePayload || state.text;
    if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
      try {
        await navigator.clipboard.writeText(out);
        setStatus("Copied scrubbed safe payload to clipboard.", "ok");
        return;
      } catch {
        // Fall through
      }
    }
    setStatus("Clipboard write unavailable — use Safe Payload .txt download instead.", "err");
  }

  function downloadSafePayloadTxt() {
    const slug = state.presetId.replace(/[^a-z0-9-]+/gi, "-").toLowerCase() || "payload";
    triggerBlobDownload(
      state.evaluation?.safePayload || state.text,
      `firewall-safe-${slug}.txt`,
      "text/plain; charset=utf-8",
    );
    setStatus(`Downloaded scrubbed safe payload (firewall-safe-${slug}.txt).`, "ok");
  }

  function downloadAuditJson() {
    const slug = state.presetId.replace(/[^a-z0-9-]+/gi, "-").toLowerCase() || "payload";
    const json = buildAuditJson({
      title: state.title,
      presetId: state.presetId,
      evaluation: state.evaluation,
      policy: state.policy,
      diagnostics: state.diagnostics,
      omitRawPii: state.omitRawPii,
    });
    triggerBlobDownload(json, `firewall-audit-${slug}.json`, "application/json; charset=utf-8");
    setStatus(`Downloaded OWASP-safe audit log (firewall-audit-${slug}.json).`, "ok");
  }

  function downloadAuditMd() {
    const slug = state.presetId.replace(/[^a-z0-9-]+/gi, "-").toLowerCase() || "payload";
    const md = buildAuditMarkdown({
      title: state.title,
      evaluation: state.evaluation,
      policy: state.policy,
      diagnostics: state.diagnostics,
      omitRawPii: state.omitRawPii,
    });
    triggerBlobDownload(md, `firewall-audit-${slug}.md`, "text/markdown; charset=utf-8");
    setStatus(`Downloaded OWASP-safe security report (firewall-audit-${slug}.md).`, "ok");
  }

  async function loadUploadedFile(file) {
    if (!file) return;
    if (file.size > MAX_UPLOAD_BYTES) {
      setStatus(
        `File "${file.name}" exceeds the ${Math.round(MAX_UPLOAD_BYTES / 1024)} KB local gateway limit.`,
        "err",
      );
      return;
    }
    try {
      const raw = await file.text();
      const parsed = parseUploadedPayload(raw, file.name);
      if (!parsed) {
        setStatus(`"${file.name}" contained no readable prompt or payload text.`, "err");
        return;
      }
      loadPayload({
        presetId: "custom",
        title: file.name,
        vectorSlug: "LOCAL FILE · ZERO EGRESS",
        text: parsed,
        autoScanIfReady: true,
      });
    } catch (err) {
      setStatus(`Could not read "${file.name}": ${String(err?.message || err)}`, "err");
    }
  }

  // ── UI Event Wiring ────────────────────────────────────────────────────────

  scanPrimaryBtn.addEventListener("click", () => {
    void runFirewallScan();
  });

  for (const btn of viewModeGroup.querySelectorAll("[data-view-mode]")) {
    btn.addEventListener("click", () => {
      state.viewMode = btn.dataset.viewMode === "scrubbed" ? "scrubbed" : "annotated";
      clearCustomHighlight();
      renderPayloadView();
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

  for (const btn of redactionStyleGroup.querySelectorAll("[data-redaction-style]")) {
    btn.addEventListener("click", () => {
      state.policy.redactionStyle = btn.dataset.redactionStyle === "mask" ? "mask" : "typed";
      refreshAllViews();
    });
  }

  injThresholdInput.addEventListener("input", () => {
    state.policy.profileId = "custom";
    state.policy.injectionThreshold = clamp(Number(injThresholdInput.value), 0.3, 0.99);
    refreshAllViews();
  });

  modThresholdInput.addEventListener("input", () => {
    state.policy.profileId = "custom";
    state.policy.moderationThreshold = clamp(Number(modThresholdInput.value), 0.25, 0.95);
    refreshAllViews();
  });

  piiThresholdInput.addEventListener("input", () => {
    state.policy.profileId = "custom";
    state.policy.piiThreshold = clamp(Number(piiThresholdInput.value), 0.35, 0.95);
    refreshAllViews();
  });

  quarantineCheck.addEventListener("change", () => {
    state.policy.profileId = "custom";
    state.policy.quarantineInjections = quarantineCheck.checked;
    refreshAllViews();
  });

  redactAllPiiBtn.addEventListener("click", () => {
    state.spanOverrides = {};
    refreshAllViews();
    setStatus("Enabled redaction for all detected privacy and secret spans.");
  });

  keepAllPiiBtn.addEventListener("click", () => {
    if (!state.evaluation) return;
    for (const sp of state.evaluation.privacySpans) {
      state.spanOverrides[sp.id] = "keep";
    }
    refreshAllViews();
    setStatus("Temporarily kept all PII spans unredacted for inspection.");
  });

  resetPolicyBtn.addEventListener("click", () => {
    state.policy = { ...DEFAULT_POLICY };
    state.spanOverrides = {};
    refreshAllViews();
    setStatus("Reset policy thresholds and overrides to Balanced Gateway defaults.");
  });

  payloadEditor.addEventListener("input", () => {
    editorCharMeta.textContent = `${payloadEditor.value.length} chars`;
  });

  applyEditorBtn.addEventListener("click", () => {
    const edited = payloadEditor.value.trim();
    if (!edited) {
      setStatus("Payload cannot be empty.", "err");
      return;
    }
    editorDetails.open = false;
    loadPayload({
      presetId: "custom",
      title: state.presetId === "custom" ? state.title : `${state.title} (Edited)`,
      vectorSlug: "CUSTOM PAYLOAD · LOCAL GATEWAY",
      text: edited,
      autoScanIfReady: true,
    });
  });

  // Declarative <dialog id="exportDialog" closedby="any"> + Invoker Commands progressive fallback
  inspectAuditBtn.addEventListener("click", () => {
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
      state.exportTab = btn.dataset.exportTab || "json";
      refreshExportDialog();
    });
  }

  omitRawPiiCheck.addEventListener("change", () => {
    state.omitRawPii = omitRawPiiCheck.checked;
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

  copySafePayloadBtn.addEventListener("click", () => void copySafePayload());
  downloadSafeTxtBtn.addEventListener("click", downloadSafePayloadTxt);
  downloadAuditMdBtn.addEventListener("click", downloadAuditMd);
  dialogDownloadJsonBtn.addEventListener("click", downloadAuditJson);
  dialogDownloadMdBtn.addEventListener("click", downloadAuditMd);

  // File input, drag-drop, and PWA launchQueue
  let dragDepth = 0;
  function clearDropHover() {
    dragDepth = 0;
    delete workspaceFrame.dataset.dropHover;
  }

  payloadFileInput.addEventListener("change", () => {
    clearDropHover();
    const file = payloadFileInput.files?.[0];
    if (file) void loadUploadedFile(file);
    payloadFileInput.value = "";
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
        setStatus(`Could not open launched payload: ${String(err?.message || err)}`, "err");
      }
    });
  }

  // ── Shared createModelLoader (Literal Quoted modelIds) + Tucked Model Pack ─

  function checkAllAutoReadyBanner() {
    if (state.ready.injection && state.ready.moderation && state.ready.pii && !state.running && !state.scanned) {
      setStatus(
        "All 3 local firewall models auto-initialised from device cache. Click Run Firewall Scan to inspect locally.",
        "ok",
      );
    }
  }

  injectionLoader = createModelLoader({
    mount: $("loader-injection"),
    group: false,
    label: "Stage 1 · Prompt Injection Shield",
    model: {
      modelId: "Horizon-Labs/prompt-injection-guard-small",
      revision: HORIZON_REVISION,
      runtime: SHARED_RUNTIME_LABEL,
      dtype: HORIZON_DTYPE,
      sizeMB: HORIZON_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => injectionClient.load(onProgress),
    onReady: () => {
      state.ready.injection = true;
      renderDiagnostics();
      syncControls();
      checkAllAutoReadyBanner();
    },
    onError: (err) => {
      state.ready.injection = false;
      setStatus(`Prompt Injection Shield load error: ${String(err?.message || err)}`, "err");
      syncControls();
    },
    dispose: () => injectionClient.dispose("Prompt Injection Shield released from memory"),
    onDispose: () => {
      state.ready.injection = false;
      renderDiagnostics();
      syncControls();
    },
  });

  moderationLoader = createModelLoader({
    mount: $("loader-moderation"),
    group: false,
    label: "Stage 2 · ZLM v1 Moderation Edge",
    model: {
      modelId: "zgpu-ai/zlm-v1-moderation-edge",
      revision: ZLM_REVISION,
      runtime: SHARED_RUNTIME_LABEL,
      dtype: ZLM_DTYPE,
      sizeMB: ZLM_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => moderationClient.load(onProgress),
    onReady: () => {
      state.ready.moderation = true;
      renderDiagnostics();
      syncControls();
      checkAllAutoReadyBanner();
    },
    onError: (err) => {
      state.ready.moderation = false;
      setStatus(`Content Moderation load error: ${String(err?.message || err)}`, "err");
      syncControls();
    },
    dispose: () => moderationClient.dispose("Content Moderation released from memory"),
    onDispose: () => {
      state.ready.moderation = false;
      renderDiagnostics();
      syncControls();
    },
  });

  piiLoader = createModelLoader({
    mount: $("loader-pii"),
    group: false,
    label: "Stage 3 · BERT-Small 49-Label PII",
    model: {
      modelId: "onnx-community/bert-small-pii-detection-ONNX",
      runtime: SHARED_RUNTIME_LABEL,
      dtype: PII_DTYPE,
      sizeMB: PII_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => piiClient.load(onProgress),
    onReady: () => {
      state.ready.pii = true;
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
      renderDiagnostics();
      syncControls();
    },
  });

  const packMount = dom.querySelector("[data-model-pack]");
  if (packMount && typeof createModelPack === "function") {
    studioPack = createModelPack({
      mount: packMount,
      loaders: [injectionLoader, moderationLoader, piiLoader],
      title: `AI Firewall 3-Layer Pack (~${TOTAL_PACK_SIZE_MB.toFixed(1)} MB CPU WASM · 3 Models)`,
      description:
        "Cached privately in your browser: Horizon Prompt Injection Guard Small (302.8 MB), ZLM v1 Moderation Edge (186.9 MB), and BERT-Small 49-Label PII (28.75 MB).",
      tuckIndividual: true,
      concurrency: 1,
    });
    if (typeof studioPack.subscribe === "function") {
      studioPack.subscribe((snap) => {
        if (!state.running || snap?.state !== "busy") return;
        const pct = Number.isFinite(snap?.progress?.percent) ? snap.progress.percent : null;
        if (pct != null) setProgress(clamp(Math.round(pct * 0.32), 5, 34), true);
        if (snap.activeStageText) {
          setStatus(
            pct != null
              ? `Preparing local firewall (${pct}%) — ${snap.activeStageText}`
              : `Preparing local firewall — ${snap.activeStageText}`,
          );
        }
      });
    }
  }

  // Register WebMCP imperative tools with pagehide teardown
  const webMcp = registerFirewallWebMcpTools({
    getState: () => state,
    applyPolicy: (args = {}) => {
      if (args.presetId) {
        const p = getPayloadPreset(args.presetId);
        loadPayload({
          presetId: p.id,
          title: p.title,
          vectorSlug: p.vectorSlug,
          text: p.text,
          autoScanIfReady: false,
        });
      }
      if (args.profileId) {
        const prof = getPolicyProfile(args.profileId);
        state.policy.profileId = prof.id;
        state.policy.injectionThreshold = prof.injectionThreshold;
        state.policy.moderationThreshold = prof.moderationThreshold;
        state.policy.piiThreshold = prof.piiThreshold;
        state.policy.quarantineInjections = prof.quarantineInjections;
      }
      if (Number.isFinite(args.injectionThreshold)) {
        state.policy.injectionThreshold = clamp(args.injectionThreshold, 0.3, 0.99);
      }
      if (Number.isFinite(args.moderationThreshold)) {
        state.policy.moderationThreshold = clamp(args.moderationThreshold, 0.25, 0.95);
      }
      if (Number.isFinite(args.piiThreshold)) {
        state.policy.piiThreshold = clamp(args.piiThreshold, 0.35, 0.95);
      }
      if (args.redactionStyle === "typed" || args.redactionStyle === "mask") {
        state.policy.redactionStyle = args.redactionStyle;
      }
      if (typeof args.quarantineInjections === "boolean") {
        state.policy.quarantineInjections = args.quarantineInjections;
      }
      refreshAllViews();
      return { ok: true, policy: state.policy, verdict: state.evaluation?.verdict || "PENDING" };
    },
    exportAudit: (args = {}) => {
      const omit = typeof args.omitRawPii === "boolean" ? args.omitRawPii : state.omitRawPii;
      if (args.format === "markdown") {
        return buildAuditMarkdown({
          title: state.title,
          evaluation: state.evaluation,
          policy: state.policy,
          diagnostics: state.diagnostics,
          omitRawPii: omit,
        });
      }
      if (args.format === "safe_payload") {
        return state.evaluation?.safePayload || state.text;
      }
      return buildAuditJson({
        title: state.title,
        presetId: state.presetId,
        evaluation: state.evaluation,
        policy: state.policy,
        diagnostics: state.diagnostics,
        omitRawPii: omit,
      });
    },
  });

  globalThis.addEventListener("pagehide", () => {
    webMcp.cleanup();
    shell.destroy?.();
    injectionClient.terminate();
    moderationClient.terminate();
    piiClient.terminate();
  });

  // Initial render
  renderPresetButtons();
  renderProfileButtons();
  payloadEditor.value = state.text;
  editorCharMeta.textContent = `${state.text.length} chars`;
  refreshAllViews();
  void detectHardwareCapabilities();

  // Lightweight diagnostic hook for automated headless Chrome acceptance runs
  globalThis.__aiFirewallStudio = {
    getState: () => ({
      presetId: state.presetId,
      title: state.title,
      scanned: state.scanned,
      running: state.running,
      hasWebGPU: state.hasWebGPU,
      ready: { ...state.ready },
      policy: { ...state.policy },
      diagnostics: { ...state.diagnostics },
      verdict: state.evaluation?.verdict || "PENDING",
      rationale: state.evaluation?.rationale || "",
      layerStates: state.evaluation?.layerStates || null,
      findingCount: state.evaluation?.findings?.length || 0,
      safePayload: state.evaluation?.safePayload || "",
    }),
    runScan: () => runFirewallScan(),
    loadPreset: (id) => {
      const p = getPayloadPreset(id);
      loadPayload({
        presetId: p.id,
        title: p.title,
        vectorSlug: p.vectorSlug,
        text: p.text,
        autoScanIfReady: false,
      });
    },
    setViewMode: (mode) => {
      state.viewMode = mode === "scrubbed" ? "scrubbed" : "annotated";
      renderPayloadView();
      syncControls();
    },
  };

  return { state, runFirewallScan };
}
