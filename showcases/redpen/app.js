// Redpen Desk Controller (/showcases/redpen/, standalone PWA: redpen.webai.show)
// Orchestrates two complementary CPU WebAssembly workers strictly off the main thread:
//   Stage 1: ./redpen-worker.js  (dempfi/redpen-slop-11m, 44.52 MB fp32 BERT, Transformers.js 3.7.5, CC-BY-NC-4.0)
//   Stage 2: ./tinyfix-worker.js (paperweight/tinyfix wrong-word.onnx + 80k lexicon, 3.55 MB, onnxruntime-web 1.21.0, MIT)
//
// Zero top-level DOM access so Node 22 unit tests can import WORKER_URLS, StageWorkerClient,
// isDisposedError, yieldToMain, and registerRedpenWebMcpTools cleanly.

import {
  applyEditorialDecisions,
  buildAuditReportJson,
  buildProofReportMarkdown,
  buildUnifiedDiff,
  clamp,
  computeEditorialMetrics,
  CORE_PACK_SIZE_MB,
  countWords,
  DEFAULT_SLOP_THRESHOLD,
  DEFAULT_TINYFIX_MODE,
  extractSlopSpans,
  getManuscriptPreset,
  MANUSCRIPT_PRESETS,
  MAX_UPLOAD_BYTES,
  parseUploadedDraft,
  REDPEN_DTYPE,
  REDPEN_RUNTIME,
  REDPEN_SIZE_MB,
  splitSentencesWithOffsets,
  THRESHOLD_PRESETS,
  TINYFIX_DTYPE,
  TINYFIX_MODES,
  TINYFIX_RUNTIME,
  TINYFIX_SIZE_MB,
} from "./redpen-core.mjs";

export const WORKER_URLS = Object.freeze({
  redpen: new URL("./redpen-worker.js", import.meta.url),
  tinyfix: new URL("./tinyfix-worker.js", import.meta.url),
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
          for (const w of this._loadWaiters.splice(0)) w.reject(err);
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

  async dispose(reason = `${this.label} released from memory`) {
    this.disposeSeq += 1;
    const worker = this.worker;
    this._teardown(worker, makeDisposedError(reason), { sendDispose: true });
  }

  terminate() {
    this.disposeSeq += 1;
    const worker = this.worker;
    this._teardown(worker, makeDisposedError(`${this.label} worker terminated`), { sendDispose: false });
  }
}

// ── WebMCP Imperative Tool Registration (2-arg registerTool + AbortController) ─

export function registerRedpenWebMcpTools(handlers, customContext = null) {
  const ctx =
    customContext ||
    (typeof document !== "undefined" && document.modelContext) ||
    (typeof navigator !== "undefined" && navigator.modelContext) ||
    null;
  if (!ctx || typeof ctx.registerTool !== "function") {
    return { registered: [], cleanup() {} };
  }

  const controller = new AbortController();
  const { signal } = controller;
  const registered = [];

  const register = (def) => {
    try {
      ctx.registerTool(def, { signal });
      registered.push(def.name);
    } catch {
      // Ignore if host browser rejects WebMCP registration outside secure context
    }
  };

  register({
    name: "inspect_redpen_manuscript",
    description:
      "Inspect the current Redpen Desk manuscript state, Human-Voice vs. Slop density score, flagged spans, and TinyFix contextual typos.",
    inputSchema: { type: "object", properties: {} },
    annotations: { readOnlyHint: true },
    execute() {
      const st = handlers.getState();
      return {
        title: st.title,
        threshold: st.threshold,
        tinyfixMode: st.tinyfixMode,
        metrics: st.metrics,
        slopSpanCount: st.slopSpans.length,
        typoFixCount: st.typoFixes.length,
        diagnostics: st.diagnostics,
      };
    },
  });

  register({
    name: "set_redpen_sensitivity",
    description:
      "Adjust the Redpen AI-slop probability threshold (0.50–0.99) and/or TinyFix contextual mode ('careful' or 'eager').",
    inputSchema: {
      type: "object",
      properties: {
        threshold: { type: "number", minimum: 0.5, maximum: 0.99 },
        tinyfixMode: { type: "string", enum: ["careful", "eager"] },
      },
    },
    execute(input) {
      return handlers.applySettings(input || {});
    },
  });

  register({
    name: "export_redpen_report",
    description: "Export an OWASP-sanitized JSON copy-desk audit report with slop spans, typo margins, and model timings.",
    inputSchema: { type: "object", properties: {} },
    annotations: { readOnlyHint: true },
    execute() {
      return handlers.exportReport();
    },
  });

  return {
    registered,
    cleanup() {
      controller.abort();
    },
  };
}

// ── Main Redpen Desk Application Initializer ─────────────────────────────────

export function initRedpenDesk({
  createModelLoader,
  createModelPack,
  initStudioBar,
  hydrateShowCode,
  doc = globalThis.document,
} = {}) {
  const dom = doc;
  const $ = (id) => dom.getElementById(id);

  const shell = initStudioBar?.() || {};
  hydrateShowCode?.();

  // DOM References
  const workspaceFrame = $("workspaceFrame");
  const presetStrip = $("presetStrip");
  const draftFileInput = $("draftFileInput");
  const proofDraftBtn = $("proofDraftBtn");
  const deskSlug = $("deskSlug");
  const galleyHeading = $("galleyHeading");
  const sheetModeGroup = $("sheetModeGroup");
  const galleyWordMeta = $("galleyWordMeta");
  const galleyBody = $("galleyBody");
  const manuscriptEditor = $("manuscriptEditor");
  const editorCharMeta = $("editorCharMeta");
  const applyEditorBtn = $("applyEditorBtn");
  const deskStatus = $("deskStatus");
  const pipelineProgress = $("pipelineProgress");

  const exportSummaryMeta = $("exportSummaryMeta");
  const inspectDiffBtn = $("inspectDiffBtn");
  const copyCleanBtn = $("copyCleanBtn");
  const downloadCleanMdBtn = $("downloadCleanMdBtn");
  const downloadReportMdBtn = $("downloadReportMdBtn");

  const meterModelMeta = $("meterModelMeta");
  const humanVoiceScore = $("humanVoiceScore");
  const voiceVerdictTag = $("voiceVerdictTag");
  const densityBar = $("densityBar");
  const barHuman = $("barHuman");
  const barSlop = $("barSlop");
  const statFlaggedSentences = $("statFlaggedSentences");
  const statSlopDensity = $("statSlopDensity");
  const statTypoCount = $("statTypoCount");
  const statSlopActions = $("statSlopActions");

  const thresholdPresetRow = $("thresholdPresetRow");
  const thresholdNote = $("thresholdNote");
  const thresholdRange = $("thresholdRange");
  const thresholdOutput = $("thresholdOutput");
  const tinyfixModeRow = $("tinyfixModeRow");
  const tinyfixModeNote = $("tinyfixModeNote");

  const ledgerCountMeta = $("ledgerCountMeta");
  const ledgerFilterGroup = $("ledgerFilterGroup");
  const acceptAllTyposBtn = $("acceptAllTyposBtn");
  const cutStrictSlopBtn = $("cutStrictSlopBtn");
  const revertAllBtn = $("revertAllBtn");
  const proofLedgerList = $("proofLedgerList");

  const diagRedpen = $("diagRedpen");
  const diagTinyfix = $("diagTinyfix");
  const diagCounts = $("diagCounts");
  const diagIntegrity = $("diagIntegrity");

  const diffDialog = $("diffDialog");
  const diffDialogSub = $("diffDialogSub");
  const diffDialogBody = $("diffDialogBody");
  const diffDialogCloseBtn = $("diffDialogCloseBtn");
  const diffDialogDoneBtn = $("diffDialogDoneBtn");
  const diffDownloadJsonBtn = $("diffDownloadJsonBtn");
  const diffDownloadMdBtn = $("diffDownloadMdBtn");
  const diffCopyCleanBtn = $("diffCopyCleanBtn");

  // Application State
  const initialPreset = getManuscriptPreset("noir-galley");
  const state = {
    presetId: initialPreset.id,
    title: initialPreset.title,
    deskSlug: initialPreset.deskSlug,
    text: initialPreset.text,
    sheetMode: "marked", // "marked" | "clean"
    ledgerFilter: "all", // "all" | "slop" | "typo"
    threshold: DEFAULT_SLOP_THRESHOLD,
    tinyfixMode: DEFAULT_TINYFIX_MODE,
    sentences: [],
    slopSpans: [],
    typoFixes: [],
    decisions: { slop: {}, typos: {} },
    selectedId: null,
    running: false,
    runEpoch: 0,
    ready: { redpen: false, tinyfix: false },
    metrics: null,
    diagnostics: {
      redpenMs: null,
      tinyfixMs: null,
      totalTokensScored: 0,
      wordsChecked: 0,
      nanCount: 0,
    },
  };

  const redpenClient = new StageWorkerClient({
    label: "Redpen Slop 11M",
    workerUrl: WORKER_URLS.redpen,
    resultTypes: ["result"],
  });
  const tinyfixClient = new StageWorkerClient({
    label: "TinyFix Contextual Autocorrect",
    workerUrl: WORKER_URLS.tinyfix,
    resultTypes: ["result"],
  });

  let redpenLoader = null;
  let tinyfixLoader = null;
  let studioPack = null;

  // ── Status & Progress Helpers ──────────────────────────────────────────────

  function setStatus(message, tone = "") {
    deskStatus.textContent = message;
    deskStatus.classList.remove("ok", "err");
    if (tone === "ok") deskStatus.classList.add("ok");
    if (tone === "err") deskStatus.classList.add("err");
  }

  function setProgress(pct, visible = true) {
    if (!visible) {
      pipelineProgress.hidden = true;
      pipelineProgress.value = 0;
      return;
    }
    pipelineProgress.hidden = false;
    pipelineProgress.value = clamp(Math.round(pct), 0, 100);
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
    setTimeout(() => URL.revokeObjectURL(url), 5000);
  }

  // ── Transient Focus Highlight via CSS Custom Highlight API ─────────────────

  function applyCustomFocusHighlight(targetEl) {
    if (typeof CSS === "undefined" || !CSS.highlights || typeof globalThis.Highlight !== "function") {
      return;
    }
    try {
      CSS.highlights.delete("rp-active-focus");
      if (!targetEl) return;
      const walker = dom.createTreeWalker(targetEl, NodeFilter.SHOW_TEXT);
      const ranges = [];
      let node = walker.nextNode();
      while (node) {
        if (node.textContent && node.textContent.trim().length > 0) {
          const r = dom.createRange();
          r.selectNodeContents(node);
          ranges.push(r);
        }
        node = walker.nextNode();
      }
      if (ranges.length > 0) {
        const hl = new globalThis.Highlight(...ranges);
        hl.priority = 2;
        CSS.highlights.set("rp-active-focus", hl);
      }
    } catch {
      // Feature-detected fallback: .is-active class styling already highlights the element
    }
  }

  // ── Metrics, Spans & Controls Sync ─────────────────────────────────────────

  function recomputeSpansAndMetrics() {
    state.slopSpans = extractSlopSpans(state.text, state.sentences, state.threshold);
    // Prune stale slop decisions whose IDs shifted on threshold change while preserving active keys
    const validSlopIds = new Set(state.slopSpans.map((s) => s.id));
    for (const k of Object.keys(state.decisions.slop)) {
      if (!validSlopIds.has(k)) delete state.decisions.slop[k];
    }
    state.metrics = computeEditorialMetrics(
      state.text,
      state.sentences,
      state.slopSpans,
      state.typoFixes,
      state.decisions,
      state.threshold,
    );
  }

  function buildParagraphRanges(text) {
    const ranges = [];
    const re = /[^\n]+/g;
    let m;
    let idx = 0;
    while ((m = re.exec(text)) !== null) {
      ranges.push({ index: idx, start: m.index, end: m.index + m[0].length, text: m[0] });
      idx += 1;
    }
    return ranges;
  }

  function createTypoNode(fx) {
    const decision = state.decisions.typos[fx.id] || "pending";
    if (decision === "accept") {
      const ins = dom.createElement("ins");
      ins.className = "rp-typo-accepted";
      ins.dataset.markId = fx.id;
      ins.title = `Accepted TinyFix: ${fx.original} → ${fx.replacement} (click to inspect in ledger)`;
      ins.textContent = fx.replacement;
      if (state.selectedId === fx.id) ins.classList.add("is-active");
      ins.addEventListener("click", (e) => {
        e.stopPropagation();
        selectLedgerItem(fx.id, ins);
      });
      return ins;
    }

    if (decision === "revert") {
      const sp = dom.createElement("span");
      sp.className = "rp-typo-reverted";
      sp.dataset.markId = fx.id;
      sp.title = `Kept original "${fx.original}" (TinyFix suggested "${fx.replacement}")`;
      sp.textContent = fx.original;
      if (state.selectedId === fx.id) sp.classList.add("is-active");
      sp.addEventListener("click", (e) => {
        e.stopPropagation();
        selectLedgerItem(fx.id, sp);
      });
      return sp;
    }

    const wrap = dom.createElement("span");
    wrap.className = "rp-typo-inline";
    wrap.dataset.markId = fx.id;
    wrap.title = `TinyFix (${fx.kind}): ${fx.original} → ${fx.replacement}`;
    if (state.selectedId === fx.id) wrap.classList.add("is-active");

    const del = dom.createElement("del");
    del.className = "rp-typo-old";
    del.textContent = fx.original;

    const arrow = dom.createElement("span");
    arrow.className = "rp-typo-arrow";
    arrow.setAttribute("aria-hidden", "true");
    arrow.textContent = "→";

    const ins = dom.createElement("ins");
    ins.className = "rp-typo-new";
    ins.textContent = fx.replacement;

    wrap.append(del, arrow, ins);
    wrap.addEventListener("click", (e) => {
      e.stopPropagation();
      selectLedgerItem(fx.id, wrap);
    });
    return wrap;
  }

  function appendTextWithTypos(parent, sliceStart, sliceEnd, typosInRange) {
    let cursor = sliceStart;
    for (const fx of typosInRange) {
      if (fx.from < cursor || fx.to > sliceEnd) continue;
      if (fx.from > cursor) {
        parent.append(dom.createTextNode(state.text.slice(cursor, fx.from)));
      }
      parent.append(createTypoNode(fx));
      cursor = fx.to;
    }
    if (cursor < sliceEnd) {
      parent.append(dom.createTextNode(state.text.slice(cursor, sliceEnd)));
    }
  }

  function renderGalleySheet() {
    galleyBody.replaceChildren();
    deskSlug.textContent = state.deskSlug;
    galleyHeading.textContent = state.title;

    const cleanText = applyEditorialDecisions(state.text, state.slopSpans, state.typoFixes, state.decisions);
    const activeText = state.sheetMode === "clean" ? cleanText : state.text;
    const words = countWords(activeText);
    const sents = splitSentencesWithOffsets(activeText).length;
    galleyWordMeta.textContent = `${words} words · ${sents} sentences`;

    if (state.sheetMode === "clean") {
      const paras = buildParagraphRanges(cleanText);
      for (const para of paras) {
        const row = dom.createElement("div");
        row.className = "rp-galley-para";

        const gutter = dom.createElement("div");
        gutter.className = "rp-margin-gutter is-clean";
        const num = dom.createElement("span");
        num.className = "rp-para-num";
        num.textContent = `¶${para.index + 1}`;
        const badge = dom.createElement("span");
        badge.className = "rp-para-badge is-clean";
        badge.textContent = "CLEAN";
        gutter.append(num, badge);

        const p = dom.createElement("p");
        p.className = "rp-para-prose";
        p.textContent = para.text;

        row.append(gutter, p);
        galleyBody.append(row);
      }
      return;
    }

    // Marked Proof Mode: render every paragraph with authentic red-pencil slop spans + inline typo badges
    const paras = buildParagraphRanges(state.text);
    const hasScan = state.sentences.length > 0;

    for (const para of paras) {
      const paraSlops = state.slopSpans
        .filter((sp) => sp.start >= para.start && sp.end <= para.end)
        .sort((a, b) => a.start - b.start);
      const paraTypos = state.typoFixes
        .filter((fx) => fx.from >= para.start && fx.to <= para.end)
        .sort((a, b) => a.from - b.from);
      const paraSentences = state.sentences.filter((s) => s.paragraphIndex === para.index);
      const paraPeak = paraSentences.reduce((m, s) => Math.max(m, s.maxSlopProb), 0);

      const row = dom.createElement("div");
      row.className = "rp-galley-para";

      const gutter = dom.createElement("div");
      gutter.className = "rp-margin-gutter";
      if (hasScan) {
        gutter.classList.add(paraSlops.length > 0 ? "has-slop" : "is-clean");
      }

      const num = dom.createElement("span");
      num.className = "rp-para-num";
      num.textContent = `¶${para.index + 1}`;
      gutter.append(num);

      if (hasScan) {
        const badge = dom.createElement("span");
        badge.className = `rp-para-badge ${paraSlops.length > 0 ? "is-slop" : "is-clean"}`;
        badge.textContent = paraSlops.length > 0 ? paraPeak.toFixed(2) : "OK";
        badge.title =
          paraSlops.length > 0
            ? `Peak Redpen slop probability in paragraph ${para.index + 1}: ${paraPeak.toFixed(3)}`
            : `Clean paragraph (peak ${paraPeak.toFixed(3)})`;
        gutter.append(badge);
      }

      const p = dom.createElement("p");
      p.className = "rp-para-prose";

      let cursor = para.start;
      for (const sp of paraSlops) {
        if (sp.start < cursor) continue;
        // Render plain text + any typos BEFORE this slop span
        if (sp.start > cursor) {
          const beforeTypos = paraTypos.filter((fx) => fx.from >= cursor && fx.to <= sp.start);
          appendTextWithTypos(p, cursor, sp.start, beforeTypos);
        }

        const decision = state.decisions.slop[sp.id] || "pending";
        const insideTypos = paraTypos.filter((fx) => fx.from >= sp.start && fx.to <= sp.end);

        if (decision === "cut") {
          const del = dom.createElement("del");
          del.className = "rp-slop-cut";
          del.dataset.markId = sp.id;
          del.title = `Cut AI-slop span (${sp.maxScore.toFixed(3)}) — click to inspect or undo`;
          del.textContent = state.text.slice(sp.start, sp.end);
          if (state.selectedId === sp.id) del.classList.add("is-active");
          del.addEventListener("click", () => selectLedgerItem(sp.id, del));
          p.append(del);
        } else {
          const mark = dom.createElement("mark");
          mark.className = "rp-slop-mark";
          mark.dataset.markId = sp.id;
          mark.dataset.severity = sp.severity;
          mark.dataset.decision = decision;
          mark.title = `Redpen AI-slop score ${sp.maxScore.toFixed(3)} (${sp.severity}) — click to inspect tokens`;
          if (state.selectedId === sp.id) mark.classList.add("is-active");
          appendTextWithTypos(mark, sp.start, sp.end, insideTypos);

          const scoreTag = dom.createElement("span");
          scoreTag.className = "rp-slop-score";
          scoreTag.textContent = sp.maxScore.toFixed(2);
          mark.append(scoreTag);

          mark.addEventListener("click", () => selectLedgerItem(sp.id, mark));
          p.append(mark);
        }
        cursor = sp.end;
      }

      if (cursor < para.end) {
        const afterTypos = paraTypos.filter((fx) => fx.from >= cursor && fx.to <= para.end);
        appendTextWithTypos(p, cursor, para.end, afterTypos);
      }

      row.append(gutter, p);
      galleyBody.append(row);
    }
  }

  function renderMeterAndDiagnostics() {
    const m = state.metrics;
    const editedCount = (m?.acceptedTypoCount || 0) + (m?.cutSlopCount || 0);
    exportSummaryMeta.textContent = `${editedCount} edit${editedCount === 1 ? "" : "s"} applied`;

    if (!m || !m.hasRedpen) {
      humanVoiceScore.textContent = "—";
      humanVoiceScore.className = "rp-voice-score";
      voiceVerdictTag.textContent = "Awaiting Redpen scan";
      voiceVerdictTag.className = "rp-verdict-tag";
      meterModelMeta.textContent = "Awaiting scan";
      barHuman.style.inlineSize = "0%";
      barSlop.style.inlineSize = "0%";
      statFlaggedSentences.textContent = "—";
      statSlopDensity.textContent = "—";
      statTypoCount.textContent = "—";
      statSlopActions.textContent = "—";
    } else {
      humanVoiceScore.textContent = `${m.humanVoicePct.toFixed(1)}% Human`;
      humanVoiceScore.className = `rp-voice-score is-${m.verdictTone}`;
      voiceVerdictTag.textContent = m.verdict;
      voiceVerdictTag.className = `rp-verdict-tag is-${m.verdictTone}`;
      meterModelMeta.textContent = `Threshold ${state.threshold.toFixed(2)} · Peak ${m.peakSlopProb.toFixed(2)}`;
      barHuman.style.inlineSize = `${m.humanVoicePct}%`;
      barSlop.style.inlineSize = `${m.activeSlopDensityPct}%`;
      densityBar.setAttribute(
        "aria-label",
        `Human voice ${m.humanVoicePct.toFixed(1)}% versus active AI-slop density ${m.activeSlopDensityPct.toFixed(1)}%`,
      );
      statFlaggedSentences.textContent = `${m.flaggedSentences} / ${m.totalSentences}`;
      statSlopDensity.textContent = `${m.activeSlopDensityPct.toFixed(1)}% (${m.activeSlopTokenCount} tok)`;
      statTypoCount.textContent = `${m.typoCount} (${m.acceptedTypoCount} fixed)`;
      statSlopActions.textContent = `${m.cutSlopCount} cut · ${m.keptSlopCount} kept`;
    }

    diagRedpen.textContent =
      state.diagnostics.redpenMs != null
        ? `${state.diagnostics.redpenMs} ms · ${state.sentences.length} sents`
        : state.ready.redpen
          ? "Ready (cached)"
          : "Not run";
    diagTinyfix.textContent =
      state.diagnostics.tinyfixMs != null
        ? `${state.diagnostics.tinyfixMs} ms · ${state.tinyfixMode}`
        : state.ready.tinyfix
          ? "Ready (cached)"
          : "Not run";
    diagCounts.textContent =
      state.diagnostics.totalTokensScored > 0 || state.diagnostics.wordsChecked > 0
        ? `${state.diagnostics.totalTokensScored} tok · ${state.diagnostics.wordsChecked} words`
        : "—";
    diagIntegrity.textContent = `${state.diagnostics.nanCount} NaN · CPU WASM`;
  }

  function renderProofLedger() {
    proofLedgerList.replaceChildren();
    const items = [];

    if (state.ledgerFilter === "all" || state.ledgerFilter === "typo") {
      for (const fx of state.typoFixes) {
        items.push({ type: "typo", pos: fx.from, data: fx });
      }
    }
    if (state.ledgerFilter === "all" || state.ledgerFilter === "slop") {
      for (const sp of state.slopSpans) {
        items.push({ type: "slop", pos: sp.start, data: sp });
      }
    }

    items.sort((a, b) => a.pos - b.pos);
    const totalAll = state.slopSpans.length + state.typoFixes.length;
    ledgerCountMeta.textContent = `${items.length} shown · ${totalAll} total`;

    if (!state.metrics?.hasRedpen && state.typoFixes.length === 0) {
      const li = dom.createElement("li");
      li.className = "rp-ledger-empty";
      li.textContent =
        "Run a local proof pass above to inspect word-level Redpen slop scores and TinyFix contextual swap margins.";
      proofLedgerList.append(li);
      return;
    }

    if (items.length === 0) {
      const li = dom.createElement("li");
      li.className = "rp-ledger-empty";
      li.textContent =
        state.ledgerFilter === "slop"
          ? `No AI-slop spans exceeded threshold ${state.threshold.toFixed(2)}. Lower the threshold to inspect milder hits.`
          : state.ledgerFilter === "typo"
            ? `No typos flagged in ${state.tinyfixMode} mode.`
            : "Clean galley — zero slop spans or typos flagged at current settings.";
      proofLedgerList.append(li);
      return;
    }

    for (const item of items) {
      if (item.type === "typo") {
        proofLedgerList.append(buildTypoLedgerCard(item.data));
      } else {
        proofLedgerList.append(buildSlopLedgerCard(item.data));
      }
    }
  }

  function buildTypoLedgerCard(fx) {
    const decision = state.decisions.typos[fx.id] || "pending";
    const li = dom.createElement("li");
    li.className = `rp-proof-card is-typo${decision !== "pending" ? " is-resolved" : ""}${state.selectedId === fx.id ? " is-selected" : ""}`;
    li.dataset.ledgerId = fx.id;

    const head = dom.createElement("div");
    head.className = "rp-proof-head";
    const tag = dom.createElement("span");
    tag.className = `rp-kind-tag ${decision === "accept" ? "is-good" : "is-typo"}`;
    tag.textContent =
      decision === "accept"
        ? "TYPO · ACCEPTED"
        : decision === "revert"
          ? "TYPO · KEPT"
          : fx.kind === "context"
            ? "TINYFIX · CONTEXT"
            : "TINYFIX · SPELLING";
    const score = dom.createElement("span");
    score.className = "rp-proof-score";
    const marginStr = Number.isFinite(fx.margin)
      ? `margin ${fx.margin >= 0 ? "+" : ""}${fx.margin.toFixed(2)}`
      : "rule";
    score.textContent = `${marginStr} · ${(fx.confidence * 100).toFixed(0)}%`;
    head.append(tag, score);

    const quote = dom.createElement("p");
    quote.className = "rp-proof-quote";
    const badSpan = dom.createElement("span");
    badSpan.className = "rp-quote-bad";
    badSpan.textContent = fx.original;
    const fixSpan = dom.createElement("span");
    fixSpan.className = "rp-quote-fix";
    fixSpan.textContent = fx.replacement;
    quote.append(
      dom.createTextNode(`…${fx.contextBefore}`),
      badSpan,
      dom.createTextNode(" → "),
      fixSpan,
      dom.createTextNode(`${fx.contextAfter}…`),
    );

    const actions = dom.createElement("div");
    actions.className = "rp-proof-actions";

    const acceptBtn = dom.createElement("button");
    acceptBtn.type = "button";
    acceptBtn.className = decision === "accept" ? "secondary" : "";
    acceptBtn.textContent = decision === "accept" ? `Accepted (${fx.replacement})` : `Accept → ${fx.replacement}`;
    acceptBtn.setAttribute("aria-pressed", String(decision === "accept"));
    acceptBtn.addEventListener("click", () => {
      state.decisions.typos[fx.id] = decision === "accept" ? "pending" : "accept";
      state.selectedId = fx.id;
      refreshAllViews();
      setStatus(
        state.decisions.typos[fx.id] === "accept"
          ? `Accepted TinyFix swap: "${fx.original}" → "${fx.replacement}".`
          : `Reset "${fx.original}" to pending review.`,
      );
    });

    const revertBtn = dom.createElement("button");
    revertBtn.type = "button";
    revertBtn.className = "secondary";
    revertBtn.textContent = decision === "revert" ? `Kept "${fx.original}"` : `Keep "${fx.original}"`;
    revertBtn.setAttribute("aria-pressed", String(decision === "revert"));
    revertBtn.addEventListener("click", () => {
      state.decisions.typos[fx.id] = decision === "revert" ? "pending" : "revert";
      state.selectedId = fx.id;
      refreshAllViews();
      setStatus(
        state.decisions.typos[fx.id] === "revert"
          ? `Kept original word "${fx.original}".`
          : `Reset "${fx.original}" to pending review.`,
      );
    });

    actions.append(acceptBtn, revertBtn);
    li.append(head, quote);

    if (fx.candidates && fx.candidates.length > 1) {
      const strip = dom.createElement("div");
      strip.className = "rp-cand-strip";
      strip.setAttribute("aria-label", "TinyFix GRU candidate scores");
      for (const cand of fx.candidates.slice(0, 3)) {
        const chip = dom.createElement("span");
        chip.className = "rp-cand-chip";
        const mText = Number.isFinite(cand.margin) ? `${cand.margin >= 0 ? "+" : ""}${cand.margin.toFixed(1)}` : "—";
        chip.textContent = `${cand.word} (${mText})`;
        strip.append(chip);
      }
      li.append(strip);
    }

    li.append(actions);
    return li;
  }

  function buildSlopLedgerCard(sp) {
    const decision = state.decisions.slop[sp.id] || "pending";
    const li = dom.createElement("li");
    li.className = `rp-proof-card is-slop${decision !== "pending" ? " is-resolved" : ""}${state.selectedId === sp.id ? " is-selected" : ""}`;
    li.dataset.ledgerId = sp.id;

    const head = dom.createElement("div");
    head.className = "rp-proof-head";
    const tag = dom.createElement("span");
    tag.className = `rp-kind-tag ${decision === "cut" ? "is-good" : "is-slop"}`;
    tag.textContent =
      decision === "cut"
        ? `REDPEN · CUT (¶${sp.paragraphIndex + 1})`
        : decision === "keep"
          ? `REDPEN · KEPT (¶${sp.paragraphIndex + 1})`
          : `REDPEN · ${sp.severity.toUpperCase()} (¶${sp.paragraphIndex + 1})`;
    const score = dom.createElement("span");
    score.className = "rp-proof-score";
    score.textContent = `peak ${sp.maxScore.toFixed(3)} · ${sp.tokenCount} tok`;
    head.append(tag, score);

    const quote = dom.createElement("p");
    quote.className = "rp-proof-quote";
    quote.textContent = `“${sp.text}”`;

    const tokStrip = dom.createElement("div");
    tokStrip.className = "rp-token-strip";
    tokStrip.setAttribute("aria-label", "Per-token Redpen slop probabilities");
    for (const tk of sp.tokens.slice(0, 8)) {
      const chip = dom.createElement("span");
      chip.className = "rp-tok-chip";
      chip.append(dom.createTextNode(`${tk.text} `));
      const em = dom.createElement("em");
      em.textContent = tk.pSlop.toFixed(2);
      chip.append(em);
      tokStrip.append(chip);
    }

    const actions = dom.createElement("div");
    actions.className = "rp-proof-actions";

    const cutBtn = dom.createElement("button");
    cutBtn.type = "button";
    cutBtn.className = decision === "cut" ? "secondary" : "";
    cutBtn.textContent = decision === "cut" ? "Undo Cut" : "Cut Span";
    cutBtn.setAttribute("aria-pressed", String(decision === "cut"));
    cutBtn.addEventListener("click", () => {
      state.decisions.slop[sp.id] = decision === "cut" ? "pending" : "cut";
      state.selectedId = sp.id;
      refreshAllViews();
      setStatus(
        state.decisions.slop[sp.id] === "cut"
          ? `Struck AI-slop span "${sp.text.slice(0, 40)}" from clean export.`
          : `Restored "${sp.text.slice(0, 40)}" to manuscript.`,
      );
    });

    const keepBtn = dom.createElement("button");
    keepBtn.type = "button";
    keepBtn.className = "secondary";
    keepBtn.textContent = decision === "keep" ? "Restored" : "Keep / Dismiss";
    keepBtn.setAttribute("aria-pressed", String(decision === "keep"));
    keepBtn.addEventListener("click", () => {
      state.decisions.slop[sp.id] = decision === "keep" ? "pending" : "keep";
      state.selectedId = sp.id;
      refreshAllViews();
      setStatus(
        state.decisions.slop[sp.id] === "keep"
          ? `Dismissed Redpen mark on "${sp.text.slice(0, 40)}".`
          : `Restored Redpen mark on "${sp.text.slice(0, 40)}".`,
      );
    });

    actions.append(cutBtn, keepBtn);
    li.append(head, quote, tokStrip, actions);
    return li;
  }

  function selectLedgerItem(id, sourceEl) {
    state.selectedId = id;
    applyCustomFocusHighlight(sourceEl);
    renderGalleySheet();
    renderProofLedger();
    const card = proofLedgerList.querySelector(`[data-ledger-id="${CSS.escape(id)}"]`);
    if (card) {
      const reduced = globalThis.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches;
      card.scrollIntoView({ block: "nearest", behavior: reduced ? "auto" : "smooth" });
    }
  }

  function syncControls() {
    const bothReady = state.ready.redpen && state.ready.tinyfix;
    proofDraftBtn.disabled = state.running;
    if (state.running) {
      proofDraftBtn.textContent = "Proofing Locally…";
    } else if (bothReady) {
      proofDraftBtn.textContent = "Proof Manuscript";
    } else {
      proofDraftBtn.textContent = `Download & Proof Draft (~${CORE_PACK_SIZE_MB.toFixed(1)} MB)`;
    }

    for (const btn of sheetModeGroup.querySelectorAll("[data-sheet-mode]")) {
      btn.setAttribute("aria-pressed", String(btn.dataset.sheetMode === state.sheetMode));
    }
    for (const btn of ledgerFilterGroup.querySelectorAll("[data-filter]")) {
      btn.setAttribute("aria-pressed", String(btn.dataset.filter === state.ledgerFilter));
    }
    for (const btn of tinyfixModeRow.querySelectorAll("[data-tinyfix-mode]")) {
      btn.setAttribute("aria-pressed", String(btn.dataset.tinyfixMode === state.tinyfixMode));
    }
    tinyfixModeNote.textContent = (TINYFIX_MODES[state.tinyfixMode] || TINYFIX_MODES.eager).note;

    const activePreset = THRESHOLD_PRESETS.find((p) => Math.abs(p.value - state.threshold) < 0.005);
    for (const btn of thresholdPresetRow.querySelectorAll("[data-threshold]")) {
      btn.setAttribute("aria-pressed", String(Number(btn.dataset.threshold) === activePreset?.value));
    }
    thresholdNote.textContent = activePreset
      ? activePreset.precisionNote
      : `Custom threshold ${state.threshold.toFixed(2)} (instant re-filter)`;
    thresholdRange.value = state.threshold.toFixed(2);
    thresholdOutput.textContent = state.threshold.toFixed(2);

    const hasTypos = state.typoFixes.length > 0;
    const hasStrictSlop = state.slopSpans.some((s) => s.maxScore >= 0.95);
    const hasAnyDecision =
      Object.values(state.decisions.typos).some((v) => v !== "pending") ||
      Object.values(state.decisions.slop).some((v) => v !== "pending");
    acceptAllTyposBtn.disabled = !hasTypos;
    cutStrictSlopBtn.disabled = !hasStrictSlop;
    revertAllBtn.disabled = !hasAnyDecision;
  }

  function refreshAllViews() {
    recomputeSpansAndMetrics();
    renderGalleySheet();
    renderMeterAndDiagnostics();
    renderProofLedger();
    syncControls();
  }

  function renderPresetButtons() {
    presetStrip.replaceChildren();
    for (const preset of MANUSCRIPT_PRESETS) {
      const btn = dom.createElement("button");
      btn.type = "button";
      btn.className = "rp-preset-btn";
      btn.dataset.presetId = preset.id;
      btn.setAttribute("aria-pressed", String(preset.id === state.presetId));
      const strong = dom.createElement("strong");
      strong.textContent = preset.title;
      const span = dom.createElement("span");
      span.textContent = preset.deskSlug;
      btn.append(strong, span);
      btn.addEventListener("click", () => {
        loadManuscript({
          presetId: preset.id,
          title: preset.title,
          deskSlug: preset.deskSlug,
          text: preset.text,
          autoProofIfReady: true,
        });
      });
      presetStrip.append(btn);
    }
  }

  function renderThresholdPresetButtons() {
    thresholdPresetRow.replaceChildren();
    for (const tp of THRESHOLD_PRESETS) {
      const btn = dom.createElement("button");
      btn.type = "button";
      btn.className = "rp-thresh-btn";
      btn.dataset.threshold = String(tp.value);
      btn.setAttribute("aria-pressed", String(Math.abs(tp.value - state.threshold) < 0.005));
      const label = dom.createElement("span");
      label.textContent = tp.label;
      const small = dom.createElement("small");
      small.textContent = tp.value.toFixed(2);
      btn.append(label, small);
      btn.addEventListener("click", () => {
        state.threshold = tp.value;
        refreshAllViews();
        setStatus(`Redpen sensitivity set to ${tp.label} (${tp.value.toFixed(2)}) — ${state.slopSpans.length} slop spans flagged.`);
      });
      thresholdPresetRow.append(btn);
    }
  }

  function loadManuscript({ presetId = "custom", title, deskSlug: slugText, text, autoProofIfReady = false }) {
    state.presetId = presetId;
    state.title = title;
    state.deskSlug = slugText || "CUSTOM DRAFT · COPY DESK";
    state.text = text;
    state.sentences = [];
    state.slopSpans = [];
    state.typoFixes = [];
    state.decisions = { slop: {}, typos: {} };
    state.selectedId = null;
    state.diagnostics.redpenMs = null;
    state.diagnostics.tinyfixMs = null;
    state.diagnostics.totalTokensScored = 0;
    state.diagnostics.wordsChecked = 0;
    state.diagnostics.nanCount = 0;

    manuscriptEditor.value = text;
    editorCharMeta.textContent = `${text.length} chars`;
    for (const btn of presetStrip.querySelectorAll("[data-preset-id]")) {
      btn.setAttribute("aria-pressed", String(btn.dataset.presetId === presetId));
    }
    applyCustomFocusHighlight(null);
    refreshAllViews();

    if (autoProofIfReady && state.ready.redpen && state.ready.tinyfix) {
      void runFullProofPipeline();
    } else {
      setStatus(`Loaded "${title}". Click ${proofDraftBtn.textContent} to run Stage 1 Redpen + Stage 2 TinyFix locally.`);
    }
  }

  // ── Two-Stage Local CPU WASM Proofing Pipeline ─────────────────────────────

  async function ensureModelsReady() {
    if (state.ready.redpen && state.ready.tinyfix) return true;
    if (studioPack && typeof studioPack.triggerPrimaryAction === "function") {
      setStatus(`Preparing local AI engine (~${CORE_PACK_SIZE_MB.toFixed(1)} MB CPU WASM)…`);
      setProgress(15, true);
      await studioPack.triggerPrimaryAction();
    }
    if (!state.ready.redpen) {
      await redpenLoader?.start?.();
    }
    if (!state.ready.tinyfix) {
      await tinyfixLoader?.start?.();
    }
    return state.ready.redpen && state.ready.tinyfix;
  }

  async function runFullProofPipeline() {
    if (state.running) return;
    const text = state.text.trim();
    if (!text) {
      setStatus("Enter or open a manuscript with prose before running the proof pass.", "err");
      return;
    }

    const myEpoch = ++state.runEpoch;
    state.running = true;
    syncControls();

    try {
      const ok = await ensureModelsReady();
      if (myEpoch !== state.runEpoch) return;
      if (!ok) {
        setStatus("Could not initialise both local models. Check Local AI Engine below for details.", "err");
        return;
      }

      setProgress(45, true);
      setStatus("Step 1/2 · Running Redpen Slop 11M (word-level BERT token classifier) off-thread…");
      await yieldToMain();

      const redpenRes = await redpenClient.request({ type: "analyze", text: state.text });
      if (myEpoch !== state.runEpoch) return;

      state.sentences = redpenRes.sentences || [];
      state.diagnostics.redpenMs = redpenRes.ms;
      state.diagnostics.totalTokensScored = redpenRes.totalTokensScored || 0;

      setProgress(75, true);
      setStatus("Step 2/2 · Running TinyFix bidirectional GRU contextual autocorrect off-thread…");
      await yieldToMain();

      const tinyRes = await tinyfixClient.request({
        type: "check",
        text: state.text,
        mode: state.tinyfixMode,
      });
      if (myEpoch !== state.runEpoch) return;

      state.typoFixes = tinyRes.fixes || [];
      state.diagnostics.tinyfixMs = tinyRes.ms;
      state.diagnostics.wordsChecked = tinyRes.wordsChecked || 0;
      state.diagnostics.nanCount = (redpenRes.nanCount || 0) + (tinyRes.nanCount || 0);
      state.decisions = { slop: {}, typos: {} };
      state.selectedId = null;

      setProgress(100, true);
      refreshAllViews();
      const totalMs = (state.diagnostics.redpenMs || 0) + (state.diagnostics.tinyfixMs || 0);
      setStatus(
        `Proof pass complete in ${totalMs} ms (${state.diagnostics.nanCount} NaN): ${state.slopSpans.length} Redpen slop span${state.slopSpans.length === 1 ? "" : "s"} · ${state.typoFixes.length} TinyFix typo${state.typoFixes.length === 1 ? "" : "s"}.`,
        "ok",
      );
    } catch (err) {
      if (!isDisposedError(err)) {
        setStatus(`Proofing failed: ${String(err?.message || err)}`, "err");
      }
    } finally {
      if (myEpoch === state.runEpoch) {
        state.running = false;
        setProgress(0, false);
        syncControls();
      }
    }
  }

  async function rerunTinyfixOnly() {
    if (!state.ready.tinyfix || state.running || !state.text.trim()) return;
    const myEpoch = ++state.runEpoch;
    state.running = true;
    syncControls();
    try {
      setStatus(`Re-scoring contextual typos in TinyFix ${state.tinyfixMode} mode…`);
      const tinyRes = await tinyfixClient.request({
        type: "check",
        text: state.text,
        mode: state.tinyfixMode,
      });
      if (myEpoch !== state.runEpoch) return;
      state.typoFixes = tinyRes.fixes || [];
      state.diagnostics.tinyfixMs = tinyRes.ms;
      state.diagnostics.wordsChecked = tinyRes.wordsChecked || 0;
      state.decisions.typos = {};
      refreshAllViews();
      setStatus(
        `TinyFix (${state.tinyfixMode}) flagged ${state.typoFixes.length} contextual/spelling suggestion${state.typoFixes.length === 1 ? "" : "s"} in ${tinyRes.ms} ms.`,
        "ok",
      );
    } catch (err) {
      if (!isDisposedError(err)) {
        setStatus(`TinyFix check failed: ${String(err?.message || err)}`, "err");
      }
    } finally {
      if (myEpoch === state.runEpoch) {
        state.running = false;
        syncControls();
      }
    }
  }

  // ── Diff Modal & Exports ───────────────────────────────────────────────────

  function renderDiffDialogBody() {
    diffDialogBody.replaceChildren();
    const cleaned = applyEditorialDecisions(state.text, state.slopSpans, state.typoFixes, state.decisions);
    const hunks = buildUnifiedDiff(state.text, cleaned);
    const changedCount = hunks.filter((h) => h.status === "changed").length;
    diffDialogSub.textContent =
      changedCount > 0
        ? `${changedCount} of ${hunks.length} paragraphs modified by accepted typos or cut slop spans.`
        : "No edits applied yet — accept TinyFix suggestions or cut Redpen slop spans to preview changes.";

    for (const h of hunks) {
      const box = dom.createElement("div");
      box.className = "rp-diff-hunk";
      const label = dom.createElement("span");
      label.className = "rp-card-meta";
      label.textContent = `Paragraph ¶${h.paragraph} · ${h.status === "changed" ? "Modified" : "Unchanged"}`;
      box.append(label);

      if (h.status === "unchanged") {
        const same = dom.createElement("div");
        same.className = "rp-diff-same";
        same.textContent = h.before;
        box.append(same);
      } else {
        const del = dom.createElement("div");
        del.className = "rp-diff-del";
        del.textContent = `− ${h.before}`;
        const add = dom.createElement("div");
        add.className = "rp-diff-add";
        add.textContent = `+ ${h.after || "(paragraph cut)"}`;
        box.append(del, add);
      }
      diffDialogBody.append(box);
    }
  }

  function openDiffModal() {
    renderDiffDialogBody();
    if (!diffDialog.open && typeof diffDialog.showModal === "function") {
      diffDialog.showModal();
    }
  }

  async function copyCleanProse() {
    const cleaned = applyEditorialDecisions(state.text, state.slopSpans, state.typoFixes, state.decisions);
    try {
      if (!navigator.clipboard?.writeText) throw new Error("Clipboard API unavailable in this context");
      await navigator.clipboard.writeText(cleaned);
      setStatus(`Copied clean prose (${countWords(cleaned)} words) to clipboard.`, "ok");
    } catch (err) {
      setStatus(`Clipboard copy failed: ${String(err?.message || err)}`, "err");
    }
  }

  function downloadCleanMarkdown() {
    const cleaned = applyEditorialDecisions(state.text, state.slopSpans, state.typoFixes, state.decisions);
    const safeSlug = state.presetId.replace(/[^a-z0-9-]+/gi, "-").toLowerCase() || "manuscript";
    const fname = `redpen-clean-${safeSlug}.md`;
    triggerBlobDownload(`# ${state.title}\n\n${cleaned}\n`, fname, "text/markdown; charset=utf-8");
    setStatus(`Downloaded clean Markdown (${fname}).`, "ok");
  }

  function downloadDiffReportMarkdown() {
    const cleaned = applyEditorialDecisions(state.text, state.slopSpans, state.typoFixes, state.decisions);
    const md = buildProofReportMarkdown({
      title: state.title,
      originalText: state.text,
      cleanedText: cleaned,
      threshold: state.threshold,
      tinyfixMode: state.tinyfixMode,
      metrics: state.metrics,
      slopSpans: state.slopSpans,
      typoFixes: state.typoFixes,
      decisions: state.decisions,
      diagnostics: state.diagnostics,
    });
    const safeSlug = state.presetId.replace(/[^a-z0-9-]+/gi, "-").toLowerCase() || "manuscript";
    const fname = `redpen-diff-report-${safeSlug}.md`;
    triggerBlobDownload(md, fname, "text/markdown; charset=utf-8");
    setStatus(`Downloaded full editorial diff report (${fname}).`, "ok");
  }

  function downloadAuditJson() {
    const json = buildAuditReportJson({
      title: state.title,
      threshold: state.threshold,
      tinyfixMode: state.tinyfixMode,
      metrics: state.metrics,
      slopSpans: state.slopSpans,
      typoFixes: state.typoFixes,
      decisions: state.decisions,
      diagnostics: state.diagnostics,
    });
    const safeSlug = state.presetId.replace(/[^a-z0-9-]+/gi, "-").toLowerCase() || "manuscript";
    const fname = `redpen-audit-${safeSlug}.json`;
    triggerBlobDownload(json, fname, "application/json; charset=utf-8");
    setStatus(`Downloaded OWASP-safe audit report (${fname}).`, "ok");
  }

  // ── Local File Open / Drag-Drop / PWA file_handlers ────────────────────────

  async function loadUploadedDraftFile(file) {
    if (!file) return;
    if (file.size > MAX_UPLOAD_BYTES) {
      setStatus(
        `Draft "${file.name}" exceeds the ${Math.round(MAX_UPLOAD_BYTES / 1024)} KB local limit.`,
        "err",
      );
      return;
    }
    try {
      const raw = await file.text();
      const parsed = parseUploadedDraft(raw, file.name);
      if (!parsed) {
        setStatus(`"${file.name}" contained no readable prose text.`, "err");
        return;
      }
      loadManuscript({
        presetId: "custom",
        title: file.name,
        deskSlug: "LOCAL FILE · ZERO EGRESS",
        text: parsed,
        autoProofIfReady: true,
      });
    } catch (err) {
      setStatus(`Could not read "${file.name}": ${String(err?.message || err)}`, "err");
    }
  }

  // ── UI Event Wiring ────────────────────────────────────────────────────────

  proofDraftBtn.addEventListener("click", () => {
    void runFullProofPipeline();
  });

  for (const btn of sheetModeGroup.querySelectorAll("[data-sheet-mode]")) {
    btn.addEventListener("click", () => {
      state.sheetMode = btn.dataset.sheetMode;
      renderGalleySheet();
      syncControls();
    });
  }

  for (const btn of ledgerFilterGroup.querySelectorAll("[data-filter]")) {
    btn.addEventListener("click", () => {
      state.ledgerFilter = btn.dataset.filter;
      renderProofLedger();
      syncControls();
    });
  }

  thresholdRange.addEventListener("input", () => {
    state.threshold = clamp(Number(thresholdRange.value) || DEFAULT_SLOP_THRESHOLD, 0.5, 0.99);
    refreshAllViews();
  });

  for (const btn of tinyfixModeRow.querySelectorAll("[data-tinyfix-mode]")) {
    btn.addEventListener("click", () => {
      const next = btn.dataset.tinyfixMode === "careful" ? "careful" : "eager";
      if (next === state.tinyfixMode) return;
      state.tinyfixMode = next;
      syncControls();
      if (state.ready.tinyfix) void rerunTinyfixOnly();
    });
  }

  acceptAllTyposBtn.addEventListener("click", () => {
    for (const fx of state.typoFixes) state.decisions.typos[fx.id] = "accept";
    refreshAllViews();
    setStatus(`Accepted all ${state.typoFixes.length} TinyFix contextual/spelling corrections.`, "ok");
  });

  cutStrictSlopBtn.addEventListener("click", () => {
    let count = 0;
    for (const sp of state.slopSpans) {
      if (sp.maxScore >= 0.95) {
        state.decisions.slop[sp.id] = "cut";
        count += 1;
      }
    }
    refreshAllViews();
    setStatus(`Cut ${count} high-confidence AI-slop span${count === 1 ? "" : "s"} (score ≥ 0.95).`, "ok");
  });

  revertAllBtn.addEventListener("click", () => {
    state.decisions = { slop: {}, typos: {} };
    refreshAllViews();
    setStatus("Reverted all copy-desk decisions to original manuscript.");
  });

  manuscriptEditor.addEventListener("input", () => {
    editorCharMeta.textContent = `${manuscriptEditor.value.length} chars`;
  });

  applyEditorBtn.addEventListener("click", () => {
    const edited = manuscriptEditor.value.trim();
    if (!edited) {
      setStatus("Manuscript cannot be empty.", "err");
      return;
    }
    loadManuscript({
      presetId: "custom",
      title: state.presetId === "custom" ? state.title : `${state.title} (Edited)`,
      deskSlug: "EDITED GALLEY · LOCAL COPY",
      text: edited,
      autoProofIfReady: true,
    });
  });

  inspectDiffBtn.addEventListener("click", openDiffModal);
  copyCleanBtn.addEventListener("click", () => void copyCleanProse());
  downloadCleanMdBtn.addEventListener("click", downloadCleanMarkdown);
  downloadReportMdBtn.addEventListener("click", downloadDiffReportMarkdown);
  diffDownloadJsonBtn.addEventListener("click", downloadAuditJson);
  diffDownloadMdBtn.addEventListener("click", downloadDiffReportMarkdown);
  diffCopyCleanBtn.addEventListener("click", () => void copyCleanProse());

  diffDialogCloseBtn.addEventListener("click", () => {
    if (diffDialog.open) diffDialog.close();
  });
  diffDialogDoneBtn.addEventListener("click", () => {
    if (diffDialog.open) diffDialog.close();
  });
  diffDialog.addEventListener("click", (e) => {
    if (e.target === diffDialog && diffDialog.open) diffDialog.close();
  });

  // File input, drag-drop, and PWA launchQueue
  let dragDepth = 0;
  function clearDropHover() {
    dragDepth = 0;
    delete workspaceFrame.dataset.dropHover;
  }

  draftFileInput.addEventListener("change", () => {
    clearDropHover();
    const file = draftFileInput.files?.[0];
    if (file) void loadUploadedDraftFile(file);
    draftFileInput.value = "";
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
    if (file) void loadUploadedDraftFile(file);
  });

  if (globalThis.launchQueue?.setConsumer) {
    globalThis.launchQueue.setConsumer(async (launchParams) => {
      const handle = launchParams?.files?.[0];
      if (!handle) return;
      try {
        const file = await handle.getFile();
        await loadUploadedDraftFile(file);
      } catch (err) {
        setStatus(`Could not open launched draft: ${String(err?.message || err)}`, "err");
      }
    });
  }

  // ── Shared createModelLoader + createModelPack({ tuckIndividual: true }) ───

  redpenLoader = createModelLoader({
    mount: $("loader-redpen"),
    group: false,
    label: "Stage 1 · Redpen Slop 11M",
    model: {
      modelId: "dempfi/redpen-slop-11m",
      runtime: REDPEN_RUNTIME,
      dtype: REDPEN_DTYPE,
      sizeMB: REDPEN_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => redpenClient.load(onProgress),
    onReady: () => {
      state.ready.redpen = true;
      renderMeterAndDiagnostics();
      syncControls();
      if (state.ready.tinyfix && !state.running && state.sentences.length === 0) {
        setStatus(
          "Local models auto-initialised from device cache (Redpen 11M + TinyFix). Click Proof Manuscript to scan locally.",
          "ok",
        );
      }
    },
    onError: (err) => {
      state.ready.redpen = false;
      setStatus(`Redpen Slop 11M load error: ${String(err?.message || err)}`, "err");
      syncControls();
    },
    dispose: () => redpenClient.dispose("Redpen Slop 11M released from memory"),
    onDispose: () => {
      state.ready.redpen = false;
      renderMeterAndDiagnostics();
      syncControls();
    },
  });

  tinyfixLoader = createModelLoader({
    mount: $("loader-tinyfix"),
    group: false,
    label: "Stage 2 · TinyFix Autocorrect",
    model: {
      modelId: "paperweight/tinyfix",
      runtime: TINYFIX_RUNTIME,
      dtype: TINYFIX_DTYPE,
      sizeMB: TINYFIX_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => tinyfixClient.load(onProgress),
    onReady: () => {
      state.ready.tinyfix = true;
      renderMeterAndDiagnostics();
      syncControls();
      if (state.ready.redpen && !state.running && state.sentences.length === 0) {
        setStatus(
          "Local models auto-initialised from device cache (Redpen 11M + TinyFix). Click Proof Manuscript to scan locally.",
          "ok",
        );
      }
    },
    onError: (err) => {
      state.ready.tinyfix = false;
      setStatus(`TinyFix load error: ${String(err?.message || err)}`, "err");
      syncControls();
    },
    dispose: () => tinyfixClient.dispose("TinyFix released from memory"),
    onDispose: () => {
      state.ready.tinyfix = false;
      renderMeterAndDiagnostics();
      syncControls();
    },
  });

  const packMount = dom.querySelector("[data-model-pack]");
  if (packMount && typeof createModelPack === "function") {
    studioPack = createModelPack({
      mount: packMount,
      loaders: [redpenLoader, tinyfixLoader],
      title: `Redpen Desk Copy Engine (~${CORE_PACK_SIZE_MB.toFixed(1)} MB CPU WASM · 2 Models)`,
      description:
        "Cached privately in your browser for Redpen Slop 11M word-level cliché linting (44.52 MB) and TinyFix bidirectional contextual autocorrect (3.55 MB).",
      tuckIndividual: true,
    });
  }

  // Register WebMCP tools with clean pagehide teardown
  const webMcp = registerRedpenWebMcpTools({
    getState: () => state,
    applySettings: ({ threshold, tinyfixMode }) => {
      if (Number.isFinite(threshold)) {
        state.threshold = clamp(Number(threshold), 0.5, 0.99);
      }
      if (tinyfixMode === "careful" || tinyfixMode === "eager") {
        state.tinyfixMode = tinyfixMode;
        if (state.ready.tinyfix) void rerunTinyfixOnly();
      }
      refreshAllViews();
      return { ok: true, threshold: state.threshold, tinyfixMode: state.tinyfixMode };
    },
    exportReport: () =>
      buildAuditReportJson({
        title: state.title,
        threshold: state.threshold,
        tinyfixMode: state.tinyfixMode,
        metrics: state.metrics,
        slopSpans: state.slopSpans,
        typoFixes: state.typoFixes,
        decisions: state.decisions,
        diagnostics: state.diagnostics,
      }),
  });

  globalThis.addEventListener("pagehide", () => {
    webMcp.cleanup();
    shell.destroy?.();
    redpenClient.terminate();
    tinyfixClient.terminate();
  });

  // Initial render
  renderPresetButtons();
  renderThresholdPresetButtons();
  manuscriptEditor.value = state.text;
  editorCharMeta.textContent = `${state.text.length} chars`;
  refreshAllViews();

  return {
    state,
    runFullProofPipeline,
    rerunTinyfixOnly,
  };
}
