// Local SQL Analyst Studio Controller (/showcases/local-sql-analyst/, standalone PWA: sql.webai.show)
// Chains 2 audited on-device CPU WASM Web Workers off the main thread (~115.25 MB total):
//   1. BGE-Small Semantic Schema Linker (Xenova/bge-small-en-v1.5, q8, 34.73 MB): ./worker-embed.js
//   2. T5-Small Text-to-SQL Generator (Xenova/t5-small-awesome-text-to-sql, q8, 80.52 MB): ./worker-sql.js
//
// Zero DOM access at module top level so Node unit tests can import StageWorkerClient,
// WORKER_URLS, isDisposedError, wirePasteText, registerSqlAnalystWebMcpTools, and OpfsTableStore.

import {
  BGE_QUERY_PREFIX,
  buildChartSvgString,
  buildColumnDocuments,
  buildT5SqlPrompt,
  cloneDatasetTables,
  DISCLAIMER_TEXT,
  EMBED_DTYPE,
  EMBED_LICENSE,
  EMBED_MODEL_ID,
  EMBED_SIZE_MB,
  executeSql,
  formatResultsCsv,
  formatResultsJson,
  formatSchemaDdl,
  formatSqlNotebook,
  getSampleDatasetById,
  inferTableColumns,
  MAX_UPLOAD_BYTES,
  parseTableUpload,
  rankSchemaLinks,
  recommendChartSpec,
  SAMPLE_DATASETS,
  SQL_DTYPE,
  SQL_LICENSE,
  SQL_MODEL_ID,
  SQL_SIZE_MB,
  suggestSqlFix,
  TOTAL_PACK_SIZE_MB,
} from "./sql-engine.mjs";

export const WORKER_URLS = Object.freeze({
  embed: new URL("./worker-embed.js", import.meta.url),
  sql: new URL("./worker-sql.js", import.meta.url),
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
        job.worker.postMessage(job.payload);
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
    if (msg.type === "stream") {
      if (msg.id == null) return;
      const job = this._pending.get(msg.id);
      job?.onStream?.(msg.text || "");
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
      } else if (!this.ready || this._loadWaiters.length > 0) {
        this.disposeSeq += 1;
        this._teardown(worker, err, { sendDispose: false });
      } else if (this._inFlight != null && this._pending.has(this._inFlight)) {
        const job = this._pending.get(this._inFlight);
        this._pending.delete(this._inFlight);
        this._inFlight = null;
        job.reject(err);
        this._pumpQueue();
      }
    }
  }

  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) {
      return Promise.resolve(this.readyInfo || { device: "wasm" });
    }
    const worker = this._ensureWorker();
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (this._loadWaiters.length === 1 && !this._loading) {
        this._loading = true;
        try {
          worker.postMessage({ type: "load" });
        } catch (err) {
          this.disposeSeq += 1;
          this._teardown(worker, err instanceof Error ? err : new Error(String(err)), {
            sendDispose: false,
          });
        }
      }
    });
  }

  request(type, payload = {}, { onStream = null } = {}) {
    if (!this.worker || !this.ready) {
      return Promise.reject(makeDisposedError(`${this.label} is not initialised yet.`));
    }
    const worker = this.worker;
    const id = ++this._id;
    const msg = { ...payload, type, id };
    return new Promise((resolve, reject) => {
      this._queue.push({ id, worker, payload: msg, onStream, resolve, reject });
      this._pumpQueue();
    });
  }

  dispose(reason = "Model released from memory") {
    this.disposeSeq += 1;
    const w = this.worker;
    this._teardown(w, makeDisposedError(reason), { sendDispose: this._supportsDispose });
  }
}

// ── OPFS Local Table Persistence (Graceful Fallback) ─────────────────────────

export class OpfsTableStore {
  constructor(storageObj = globalThis.navigator?.storage) {
    this._storage = storageObj;
  }

  isSupported() {
    return Boolean(this._storage && typeof this._storage.getDirectory === "function");
  }

  async _openDir(create = false) {
    if (!this.isSupported()) return null;
    const root = await this._storage.getDirectory();
    return root.getDirectoryHandle("local-sql-analyst-tables", { create });
  }

  async saveTables(tables) {
    if (!this.isSupported()) return false;
    try {
      const dir = await this._openDir(true);
      if (!dir) return false;
      const fh = await dir.getFileHandle("workspace-tables.json", { create: true });
      const writable = await fh.createWritable();
      await writable.write(
        JSON.stringify({
          savedAt: new Date().toISOString(),
          tables: (tables || []).map((t) => ({ name: t.name, rows: t.rows })),
        }),
      );
      await writable.close();
      return true;
    } catch {
      return false;
    }
  }

  async loadTables() {
    if (!this.isSupported()) return null;
    try {
      const dir = await this._openDir(false);
      if (!dir) return null;
      const fh = await dir.getFileHandle("workspace-tables.json", { create: false });
      const file = await fh.getFile();
      const parsed = JSON.parse(await file.text());
      if (!Array.isArray(parsed?.tables) || !parsed.tables.length) return null;
      return {
        savedAt: parsed.savedAt || null,
        tables: parsed.tables.map((t) => ({
          name: t.name,
          rows: Array.isArray(t.rows) ? t.rows : [],
          columns: inferTableColumns(t.rows || []),
        })),
      };
    } catch {
      return null;
    }
  }

  async clear() {
    if (!this.isSupported()) return false;
    try {
      const dir = await this._openDir(false);
      if (!dir) return false;
      await dir.removeEntry("workspace-tables.json");
      return true;
    } catch {
      return false;
    }
  }
}

// ── Paste Helper (Respects defaultPrevented & Focused Inputs) ────────────────

export function wirePasteText(
  { target = globalThis.window, doc = globalThis.document, onFiles, onText } = {},
) {
  if (!target || typeof target.addEventListener !== "function") return () => {};
  const handler = (e) => {
    if (e.defaultPrevented) return;
    const files = e.clipboardData?.files;
    if (files && files.length > 0) {
      e.preventDefault();
      onFiles?.(files);
      return;
    }
    const active = doc?.activeElement;
    if (
      active &&
      (active.tagName === "TEXTAREA" || active.tagName === "INPUT" || active.isContentEditable)
    ) {
      return;
    }
    const text = e.clipboardData?.getData?.("text/plain");
    if (text && text.trim()) {
      e.preventDefault();
      onText?.(text);
    }
  };
  target.addEventListener("paste", handler);
  return () => target.removeEventListener?.("paste", handler);
}

// ── WebMCP Registration (describe_schema, run_sql, ask_sql + AbortController) ──

export function registerSqlAnalystWebMcpTools(
  api,
  { doc = globalThis.document, nav = globalThis.navigator, controller = null } = {},
) {
  const mc = doc?.modelContext || nav?.modelContext;
  if (!mc || typeof mc.registerTool !== "function") {
    return { registered: [], cleanup: () => {} };
  }
  const ac = controller || new AbortController();
  const signal = ac.signal;

  const toolDefs = [
    {
      name: "describe_schema",
      description:
        "Inspect the currently loaded relational tables, inferred SQLite column types, row counts, CREATE TABLE DDL, and sample values.",
      inputSchema: { type: "object", properties: {} },
      annotations: { readOnlyHint: true },
      execute: async () => api.describeSchema(),
    },
    {
      name: "run_sql",
      description:
        "Execute a read-only SELECT SQL query locally against the loaded tables and return columns, rows, execution latency, and chart recommendation.",
      inputSchema: {
        type: "object",
        properties: {
          sql: {
            type: "string",
            description: "The SELECT query to execute locally.",
          },
        },
        required: ["sql"],
      },
      annotations: { readOnlyHint: false },
      execute: async ({ sql } = {}) => api.runSql(sql),
    },
    {
      name: "ask_sql",
      description:
        "Link relevant columns with BGE-Small, generate a SELECT query from a plain-English question with T5-Small, and run it locally.",
      inputSchema: {
        type: "object",
        properties: {
          question: {
            type: "string",
            description: "Plain-English analytical question about the active tables.",
          },
        },
        required: ["question"],
      },
      annotations: { readOnlyHint: false },
      execute: async ({ question } = {}) => api.askSql(question),
    },
  ];

  const registered = [];
  for (const def of toolDefs) {
    try {
      mc.registerTool(def, { signal });
      registered.push(def.name);
    } catch {
      // Progressive enhancement: ignore unsupported signature or duplicate registration.
    }
  }

  let cleaned = false;
  const cleanup = () => {
    if (cleaned) return;
    cleaned = true;
    try {
      if (!ac.signal.aborted) ac.abort();
    } catch {
      // Ignore abort errors.
    }
    if (typeof mc.unregisterTool === "function") {
      for (const name of registered) {
        try {
          mc.unregisterTool(name);
        } catch {
          // Ignore unregister errors.
        }
      }
    }
  };
  signal.addEventListener("abort", cleanup, { once: true });
  return { registered, controller: ac, cleanup };
}

// ── DOM & Blob Helpers (Pure DOM Nodes, Safe Text Nodes Only) ───────────────

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === undefined || v === null || v === false) continue;
    if (k === "class") node.className = String(v);
    else if (k === "textContent") node.textContent = String(v);
    else if (k === "hidden") node.hidden = Boolean(v);
    else if (k === "disabled") node.disabled = Boolean(v);
    else if (k.startsWith("data-")) node.setAttribute(k, String(v));
    else node.setAttribute(k, v === true ? "" : String(v));
  }
  for (const child of children) {
    if (child === undefined || child === null || child === false) continue;
    node.append(typeof child === "string" ? document.createTextNode(child) : child);
  }
  return node;
}

const SVG_NS = "http://www.w3.org/2000/svg";
function svgEl(tag, attrs = {}) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v !== undefined && v !== null) node.setAttribute(k, String(v));
  }
  return node;
}

const pendingBlobUrls = new Set();

function triggerBlobDownload(filename, content, mimeType) {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  pendingBlobUrls.add(url);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.rel = "noopener";
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => {
    URL.revokeObjectURL(url);
    pendingBlobUrls.delete(url);
  }, 60_000);
}

function revokePendingDownloads() {
  for (const url of pendingBlobUrls) {
    try {
      URL.revokeObjectURL(url);
    } catch {
      // Ignore revoke errors.
    }
  }
  pendingBlobUrls.clear();
}

function hasFileTransfer(ev) {
  const dt = ev.dataTransfer;
  if (!dt) return false;
  const types = dt.types;
  if (types && typeof types.includes === "function") return types.includes("Files");
  if (types && typeof types.contains === "function") return types.contains("Files");
  return Boolean(dt.files && dt.files.length > 0);
}

function formatCellDisplay(val) {
  if (val === null || val === undefined) return "NULL";
  if (typeof val === "number") {
    return Number.isInteger(val) ? val.toLocaleString("en-US") : Number(val.toFixed(4)).toString();
  }
  return String(val);
}

function formatAxisTick(val) {
  if (!Number.isFinite(val)) return "0";
  const abs = Math.abs(val);
  if (abs >= 1_000_000) return `${(val / 1_000_000).toFixed(1)}M`;
  if (abs >= 10_000) return `${(val / 1_000).toFixed(1)}k`;
  return Number.isInteger(val) ? String(val) : val.toFixed(1);
}

// ── Main Studio Initialiser ──────────────────────────────────────────────────

export function initLocalSqlAnalyst({ createModelLoader, createModelPack, initStudioBar = null }) {
  const $ = (id) => document.getElementById(id);

  const shell = initStudioBar ? initStudioBar() : { isStandalone: false };
  if (shell?.isStandalone) {
    const back = $("studioBack");
    if (back) back.href = "https://webai.show/showcases/";
  }

  const opfsStore = new OpfsTableStore();

  const datasetRow = $("datasetRow");
  const tableFileInput = $("tableFileInput");
  const restoreOpfsBtn = $("restoreOpfsBtn");
  const clearOpfsBtn = $("clearOpfsBtn");
  const opfsStatusPill = $("opfsStatusPill");
  const workspaceFrame = $("workspaceFrame");

  const questionInput = $("questionInput");
  const askBtn = $("askBtn");
  const beamsSelect = $("beamsSelect");
  const cancelBtn = $("cancelBtn");
  const statusEl = $("analystStatus");
  const sourceMetaPill = $("sourceMetaPill");
  const pipelineProgressEl = $("pipelineProgress");

  const diagTablesEl = $("diagTables");
  const diagLinkedEl = $("diagLinked");
  const diagSqlEl = $("diagSql");
  const diagRowsEl = $("diagRows");
  const diagTimingEl = $("diagTiming");

  const tableTabsEl = $("tableTabs");
  const schemaSummaryPill = $("schemaSummaryPill");
  const schemaGridEl = $("schemaGrid");
  const previewTableWrap = $("previewTableWrap");
  const previewTableHead = $("previewTableHead");
  const previewTableBody = $("previewTableBody");

  const recipeRow = $("recipeRow");
  const sqlEditor = $("sqlEditor");
  const runSqlBtn = $("runSqlBtn");
  const clearSqlBtn = $("clearSqlBtn");
  const sqlFixBanner = $("sqlFixBanner");
  const sqlFixText = $("sqlFixText");
  const applyFixBtn = $("applyFixBtn");
  const queryHistoryEl = $("queryHistory");

  const resultSummaryPill = $("resultSummaryPill");
  const resultEmptyEl = $("resultEmpty");
  const resultTableWrap = $("resultTableWrap");
  const resultTableHead = $("resultTableHead");
  const resultTableBody = $("resultTableBody");

  const chartTypeRow = $("chartTypeRow");
  const chartInspectorEl = $("chartInspector");
  const chartSurfaceEl = $("chartSurface");

  const exportCsvBtn = $("exportCsvBtn");
  const exportJsonBtn = $("exportJsonBtn");
  const exportSqlBtn = $("exportSqlBtn");
  const exportSvgBtn = $("exportSvgBtn");
  const disclaimerText = $("disclaimerText");

  const insideEmptyEl = $("insideEmpty");
  const insideWrapEl = $("insideWrap");
  const insidePromptEl = $("insidePrompt");
  const insideTokensEl = $("insideTokens");
  const insideLinksListEl = $("insideLinksList");

  const clients = {
    embed: new StageWorkerClient({
      label: "Stage 1 · BGE-Small Schema Linker",
      workerUrl: WORKER_URLS.embed,
      resultTypes: ["result"],
      supportsDispose: true,
    }),
    sql: new StageWorkerClient({
      label: "Stage 2 · T5-Small Text-to-SQL",
      workerUrl: WORKER_URLS.sql,
      resultTypes: ["result"],
      supportsDispose: true,
    }),
  };

  const STAGE_LABELS = {
    embed: "BGE-Small Schema Linker",
    sql: "T5-Small Text-to-SQL",
  };

  let s1ReleasedAt = -Infinity;
  let s2ReleasedAt = -Infinity;

  const initialDs = SAMPLE_DATASETS[0];
  const state = {
    datasetId: initialDs.id,
    datasetLabel: initialDs.label,
    tables: cloneDatasetTables(initialDs),
    activeSchemaTable: "all",
    question: initialDs.defaultQuestion,
    sqlText: initialDs.recipes[0].sql,
    beams: 1,

    hasInputError: false,
    inputErrorMsg: null,
    readingFile: false,

    linkedColumns: [],
    t5Meta: null,
    queryResult: null,
    sortColIdx: null,
    sortDir: "asc",
    chartMode: "auto",
    chartSpec: null,
    sqlError: null,
    sqlFix: null,
    history: [],

    uploadSeq: 0,
    askSeq: 0,
    sourceVersion: 0,
    busy: { ask: false },
    ready: { embed: false, sql: false },
    stageSnap: { embed: null, sql: null },
    timings: { embedMs: null, sqlMs: null, queryMs: null, embedNan: 0, sqlNan: 0 },
    packing: false,
    packPercent: null,
    pendingAsk: false,
    hasSavedOpfs: false,
  };

  const loaders = {};
  let packBar = null;

  disclaimerText.textContent = DISCLAIMER_TEXT;
  questionInput.value = state.question;
  sqlEditor.value = state.sqlText;

  function setStatus(text, tone = "neutral") {
    if (state.hasInputError && tone !== "err") {
      statusEl.textContent = state.inputErrorMsg || "Invalid table input.";
      statusEl.classList.toggle("ok", false);
      statusEl.classList.toggle("err", true);
      return;
    }
    statusEl.textContent = text;
    statusEl.classList.toggle("ok", tone === "ok");
    statusEl.classList.toggle("err", tone === "err");
  }

  function clearInputError() {
    state.hasInputError = false;
    state.inputErrorMsg = null;
    if (statusEl.classList.contains("err")) {
      setStatus("Ready for local SQL & schema analysis.", "neutral");
    }
    syncControls();
  }

  function setProgress(done, total) {
    if (!total || done >= total) {
      pipelineProgressEl.hidden = true;
      pipelineProgressEl.value = 0;
      pipelineProgressEl.max = 100;
      return;
    }
    pipelineProgressEl.hidden = false;
    pipelineProgressEl.max = total;
    pipelineProgressEl.value = done;
  }

  function clearResultOutputs() {
    state.queryResult = null;
    state.chartSpec = null;
    state.sortColIdx = null;
    state.sqlError = null;
    state.sqlFix = null;
  }

  function totalRowCount() {
    return state.tables.reduce((acc, t) => acc + (t.rows?.length || 0), 0);
  }

  function totalColCount() {
    return state.tables.reduce((acc, t) => acc + (t.columns?.length || 0), 0);
  }

  function syncControls() {
    const validTables = !state.hasInputError && !state.readingFile && state.tables.length > 0;
    const busyNow = state.busy.ask;
    const anyAiReady = state.ready.embed || state.ready.sql;
    const canActivatePack = Boolean(packBar);
    const hasQuestion = Boolean(questionInput.value.trim());

    askBtn.disabled = !validTables || busyNow || state.packing || !hasQuestion ||
      (!anyAiReady && !canActivatePack);
    if (state.packing) {
      const pct = state.packPercent != null ? ` (${state.packPercent}%)` : "";
      askBtn.textContent = `Loading AI${pct}…`;
    } else if (!anyAiReady) {
      askBtn.textContent = `Enable AI & Ask (~${Math.round(TOTAL_PACK_SIZE_MB)} MB)`;
    } else {
      askBtn.textContent = "Ask in Plain English";
    }

    runSqlBtn.disabled = !validTables || busyNow || !sqlEditor.value.trim();
    cancelBtn.disabled = !busyNow;

    const hasResult = Boolean(state.queryResult && !state.sqlError && !state.hasInputError);
    exportCsvBtn.disabled = !hasResult || !state.queryResult.rows.length;
    exportJsonBtn.disabled = !hasResult;
    exportSqlBtn.disabled = !validTables || !sqlEditor.value.trim();
    exportSvgBtn.disabled = !hasResult || !state.chartSpec || state.chartSpec.chartType === "none";

    restoreOpfsBtn.hidden = !state.hasSavedOpfs;
    clearOpfsBtn.hidden = !state.hasSavedOpfs;

    for (const btn of datasetRow.querySelectorAll("button[data-dataset-id]")) {
      btn.setAttribute("aria-pressed", String(btn.dataset.datasetId === state.datasetId));
    }
    for (const btn of chartTypeRow.querySelectorAll("button[data-chart-mode]")) {
      btn.setAttribute("aria-pressed", String(btn.dataset.chartMode === state.chartMode));
    }
  }

  function renderDiagnostics() {
    diagTablesEl.textContent = state.tables.length
      ? `${state.tables.length} table${
        state.tables.length === 1 ? "" : "s"
      } · ${totalRowCount()} rows`
      : "0 tables";
    diagLinkedEl.textContent = state.linkedColumns.length
      ? `${state.linkedColumns[0].id} (${Math.round(state.linkedColumns[0].score * 100)}%)`
      : state.ready.embed
      ? "Ready to link"
      : "Awaiting Stage 1";
    diagSqlEl.textContent = state.t5Meta
      ? `${state.t5Meta.outTokens} tok · beam=${state.t5Meta.beams}`
      : state.ready.sql
      ? "Ready to generate"
      : "Awaiting Stage 2";
    diagRowsEl.textContent = state.sqlError
      ? "SQL error"
      : state.queryResult
      ? `${state.queryResult.shownCount} / ${state.queryResult.rowCount} rows`
      : "–";
    const tParts = [];
    if (state.timings.embedMs != null) tParts.push(`BGE ${state.timings.embedMs} ms`);
    if (state.timings.sqlMs != null) tParts.push(`T5 ${state.timings.sqlMs} ms`);
    if (state.timings.queryMs != null) tParts.push(`SQL ${state.timings.queryMs} ms`);
    if (state.ready.embed || state.ready.sql) {
      tParts.push(`${state.timings.embedNan + state.timings.sqlNan} NaN`);
    }
    diagTimingEl.textContent = tParts.length ? tParts.join(" · ") : "–";
  }

  function renderSchemaInspector() {
    if (state.hasInputError || !state.tables.length) {
      tableTabsEl.replaceChildren();
      schemaSummaryPill.textContent = "No tables";
      schemaGridEl.replaceChildren(
        el("p", {
          class: "lsa-empty-msg",
          textContent: state.inputErrorMsg || "Choose a dataset or drop a CSV/TSV/JSON table.",
        }),
      );
      previewTableHead.replaceChildren();
      previewTableBody.replaceChildren();
      previewTableWrap.hidden = true;
      return;
    }

    schemaSummaryPill.textContent = `${state.tables.length} tables · ${totalColCount()} cols`;

    const tabButtons = [
      el("button", {
        type: "button",
        class: "secondary lsa-tab-btn",
        "data-table": "all",
        "aria-pressed": String(state.activeSchemaTable === "all"),
        textContent: `All (${state.tables.length})`,
      }),
      ...state.tables.map((t) =>
        el("button", {
          type: "button",
          class: "secondary lsa-tab-btn",
          "data-table": t.name,
          "aria-pressed": String(state.activeSchemaTable === t.name),
          textContent: `${t.name} (${t.rows.length})`,
        })
      ),
    ];
    for (const btn of tabButtons) {
      btn.addEventListener("click", () => {
        state.activeSchemaTable = btn.dataset.table;
        renderSchemaInspector();
      });
    }
    tableTabsEl.replaceChildren(...tabButtons);

    const linkScoreById = new Map(state.linkedColumns.map((l, idx) => [l.id, { ...l, rank: idx }]));
    const visibleTables = state.activeSchemaTable === "all"
      ? state.tables
      : state.tables.filter((t) => t.name === state.activeSchemaTable);

    schemaGridEl.replaceChildren(
      ...visibleTables.map((t) =>
        el(
          "div",
          { class: "lsa-schema-card" },
          el(
            "div",
            { class: "lsa-schema-head" },
            el("strong", { textContent: t.name }),
            el("span", {
              class: "lsa-meta-pill",
              textContent: `${t.rows.length} rows · ${t.columns.length} cols`,
            }),
          ),
          el(
            "div",
            { class: "lsa-col-chips" },
            ...t.columns.map((c) => {
              const id = `${t.name}.${c.name}`;
              const match = linkScoreById.get(id);
              const isTop = match && match.rank < 4;
              const pct = match ? Math.max(4, Math.min(100, Math.round(match.score * 100))) : 0;
              const chipBtn = el(
                "button",
                {
                  type: "button",
                  class: `secondary lsa-col-chip ${isTop ? "is-linked" : ""}`,
                  title: c.samples?.length
                    ? `Samples: ${c.samples.join(", ")}`
                    : `${c.name} (${c.type})`,
                },
                el(
                  "span",
                  { class: "lsa-col-row-top" },
                  el("span", { class: "lsa-col-name", textContent: c.name }),
                  el(
                    "span",
                    { class: "lsa-col-right" },
                    el("span", { class: "lsa-col-type", textContent: c.type }),
                    match
                      ? el("span", {
                        class: "lsa-col-score",
                        textContent: `${Math.round(match.score * 100)}%`,
                      })
                      : null,
                  ),
                ),
                match
                  ? el(
                    "span",
                    { class: "lsa-col-meter-track", "aria-hidden": "true" },
                    el("span", { class: "lsa-col-meter-fill", style: `inline-size: ${pct}%` }),
                  )
                  : null,
              );
              chipBtn.addEventListener("click", () => {
                const current = sqlEditor.value;
                const insertion = state.tables.length > 1 ? `${t.name}.${c.name}` : c.name;
                sqlEditor.value = current
                  ? `${current} ${insertion}`
                  : `SELECT ${insertion} FROM ${t.name} LIMIT 20`;
                state.sqlText = sqlEditor.value;
                sqlEditor.focus();
                syncControls();
              });
              return chipBtn;
            }),
          ),
        )
      ),
    );

    // Sample rows preview for selected table (or first table)
    const previewTbl = visibleTables[0];
    if (previewTbl && previewTbl.rows.length) {
      previewTableWrap.hidden = false;
      previewTableHead.replaceChildren(
        el(
          "tr",
          {},
          ...previewTbl.columns.map((c) =>
            el("th", { scope: "col", textContent: `${previewTbl.name}.${c.name}` })
          ),
        ),
      );
      previewTableBody.replaceChildren(
        ...previewTbl.rows.slice(0, 5).map((r) =>
          el(
            "tr",
            {},
            ...previewTbl.columns.map((c) =>
              el("td", { textContent: formatCellDisplay(r[c.name]) })
            ),
          )
        ),
      );
    } else {
      previewTableWrap.hidden = true;
    }
  }

  function renderRecipesAndHistory() {
    const ds = getSampleDatasetById(state.datasetId);
    const recipes = ds?.recipes?.length ? ds.recipes : state.tables.slice(0, 2).map((t) => ({
      label: `Inspect ${t.name}`,
      question: `Show the first 20 rows from ${t.name}.`,
      sql: `SELECT * FROM ${t.name} LIMIT 20`,
    }));

    recipeRow.replaceChildren(
      ...recipes.map((rec) => {
        const btn = el("button", {
          type: "button",
          class: "secondary lsa-recipe-btn",
          textContent: rec.label,
        });
        btn.addEventListener("click", () => {
          clearInputError();
          questionInput.value = rec.question;
          state.question = rec.question;
          sqlEditor.value = rec.sql;
          state.sqlText = rec.sql;
          runLocalSqlQuery(rec.sql, { label: rec.label, source: "recipe" });
        });
        return btn;
      }),
    );

    if (!state.history.length) {
      queryHistoryEl.replaceChildren(
        el("span", { class: "lsa-empty-msg", textContent: "No queries executed yet." }),
      );
      return;
    }

    queryHistoryEl.replaceChildren(
      ...state.history.map((item) => {
        const btn = el("button", {
          type: "button",
          class: "secondary lsa-history-chip",
          textContent: `${item.label} (${item.rowCount}r · ${item.ms}ms)`,
          title: item.sql,
        });
        btn.addEventListener("click", () => {
          clearInputError();
          sqlEditor.value = item.sql;
          state.sqlText = item.sql;
          runLocalSqlQuery(item.sql, { label: item.label, source: "history" });
        });
        return btn;
      }),
    );
  }

  function renderResultTable() {
    if (state.sqlError) {
      sqlFixBanner.hidden = false;
      sqlFixText.textContent = state.sqlFix
        ? `${state.sqlError} — Suggestion: ${state.sqlFix.hint}`
        : state.sqlError;
      applyFixBtn.hidden = !state.sqlFix;
    } else {
      sqlFixBanner.hidden = true;
      sqlFixText.textContent = "";
      applyFixBtn.hidden = true;
    }

    const res = state.queryResult;
    if (!res || state.sqlError || state.hasInputError) {
      resultSummaryPill.textContent = state.sqlError ? "Query failed" : "No results";
      resultEmptyEl.hidden = false;
      resultEmptyEl.textContent = state.sqlError
        ? "Fix the SQL syntax or column reference above and click Run SQL."
        : "Run a SQL query or click Ask in Plain English to see relational results.";
      resultTableWrap.hidden = true;
      resultTableHead.replaceChildren();
      resultTableBody.replaceChildren();
      return;
    }

    resultSummaryPill.textContent =
      `${res.shownCount} rows · ${res.columns.length} cols · ${res.executionMs} ms`;
    resultEmptyEl.hidden = true;
    resultTableWrap.hidden = false;

    const sortedRows = [...res.rows];
    if (state.sortColIdx != null && state.sortColIdx < res.columns.length) {
      const idx = state.sortColIdx;
      const mul = state.sortDir === "desc" ? -1 : 1;
      sortedRows.sort((a, b) => {
        const av = a[idx];
        const bv = b[idx];
        if (av === bv) return 0;
        if (av == null) return -1 * mul;
        if (bv == null) return 1 * mul;
        if (typeof av === "number" && typeof bv === "number") return (av - bv) * mul;
        return String(av).localeCompare(String(bv), undefined, { numeric: true }) * mul;
      });
    }

    resultTableHead.replaceChildren(
      el(
        "tr",
        {},
        ...res.columns.map((col, idx) => {
          const isSorted = state.sortColIdx === idx;
          const dir = isSorted ? (state.sortDir === "desc" ? "descending" : "ascending") : "none";
          const sortBtn = el("button", {
            type: "button",
            class: "lsa-sort-btn",
          });
          const labelParts = String(col).split("_");
          labelParts.forEach((part, partIdx) => {
            if (partIdx > 0) {
              sortBtn.append(document.createTextNode("_"), document.createElement("wbr"));
            }
            sortBtn.append(document.createTextNode(part));
          });
          if (isSorted) {
            sortBtn.append(document.createTextNode(state.sortDir === "desc" ? " ↓" : " ↑"));
          }
          sortBtn.addEventListener("click", () => {
            if (state.sortColIdx === idx) {
              state.sortDir = state.sortDir === "asc" ? "desc" : "asc";
            } else {
              state.sortColIdx = idx;
              state.sortDir = "asc";
            }
            renderResultTable();
          });
          return el("th", { scope: "col", "aria-sort": dir }, sortBtn);
        }),
      ),
    );

    if (!sortedRows.length) {
      resultTableBody.replaceChildren(
        el(
          "tr",
          {},
          el("td", {
            colspan: String(res.columns.length),
            class: "lsa-empty-msg",
            textContent: "Query succeeded with 0 matching rows.",
          }),
        ),
      );
      return;
    }

    resultTableBody.replaceChildren(
      ...sortedRows.map((row) =>
        el(
          "tr",
          {},
          ...row.map((cell, idx) => {
            const isNum = typeof cell === "number";
            return el("td", {
              class: isNum ? "lsa-num-cell" : "",
              textContent: formatCellDisplay(cell),
              title: `${res.columns[idx]}: ${formatCellDisplay(cell)}`,
            });
          }),
        )
      ),
    );
  }

  function renderInteractiveChart() {
    if (!state.queryResult || state.sqlError || state.hasInputError) {
      state.chartSpec = null;
      chartInspectorEl.textContent = "Run a query to inspect chart points.";
      chartSurfaceEl.replaceChildren(
        el("p", {
          class: "lsa-empty-msg",
          textContent: "Chart renders automatically when a query returns numeric columns.",
        }),
      );
      return;
    }

    const spec = recommendChartSpec(state.queryResult, state.chartMode);
    state.chartSpec = spec;
    if (!spec || spec.chartType === "none" || !spec.points?.length) {
      chartInspectorEl.textContent = spec?.reason || "No plottable numeric columns.";
      chartSurfaceEl.replaceChildren(
        el("p", { class: "lsa-empty-msg", textContent: spec?.reason || "No chart available." }),
      );
      return;
    }

    const W = 680;
    const H = 310;
    const padL = 62;
    const padR = 24;
    const padT = 26;
    const padB = 58;
    const innerW = W - padL - padR;
    const innerH = H - padT - padB;

    const ys = spec.points.map((p) => p.y);
    const yMin = spec.chartType === "bar" ? Math.min(0, ...ys) : Math.min(...ys);
    const yMax = Math.max(yMin + 1e-6, ...ys);
    const yRange = yMax - yMin;
    const yPos = (v) => padT + innerH - ((v - yMin) / yRange) * innerH;

    const svg = svgEl("svg", {
      viewBox: `0 0 ${W} ${H}`,
      class: "lsa-chart-svg",
      role: "img",
      "aria-label": `${spec.chartType} chart of ${spec.yLabel} by ${spec.xLabel}`,
    });

    // Horizontal gridlines (4 ticks)
    for (let t = 0; t <= 4; t++) {
      const val = yMin + (yRange * t) / 4;
      const y = yPos(val);
      svg.append(
        svgEl("line", {
          x1: padL,
          y1: y.toFixed(1),
          x2: padL + innerW,
          y2: y.toFixed(1),
          class: "lsa-chart-grid",
        }),
      );
      const lbl = svgEl("text", {
        x: padL - 8,
        y: (y + 3.5).toFixed(1),
        "text-anchor": "end",
        class: "lsa-chart-tick",
      });
      lbl.textContent = formatAxisTick(val);
      svg.append(lbl);
    }

    // Axes
    svg.append(
      svgEl("line", {
        x1: padL,
        y1: padT + innerH,
        x2: padL + innerW,
        y2: padT + innerH,
        class: "lsa-chart-axis",
      }),
      svgEl("line", {
        x1: padL,
        y1: padT,
        x2: padL,
        y2: padT + innerH,
        class: "lsa-chart-axis",
      }),
    );

    const inspectPoint = (p) => {
      chartInspectorEl.textContent = spec.chartType === "scatter"
        ? `${p.label} · ${spec.xLabel}=${formatCellDisplay(p.x)}, ${spec.yLabel}=${
          formatCellDisplay(p.y)
        }`
        : `${p.label} · ${spec.yLabel}=${formatCellDisplay(p.y)}`;
    };

    chartInspectorEl.textContent =
      `${spec.chartType.toUpperCase()} · ${spec.yLabel} by ${spec.xLabel} (${spec.points.length} pts — hover or focus)`;

    if (spec.chartType === "bar") {
      const step = innerW / spec.points.length;
      const barW = Math.max(10, Math.min(48, step * 0.66));
      const zeroY = yPos(0);
      for (let i = 0; i < spec.points.length; i++) {
        const p = spec.points[i];
        const x = padL + i * step + (step - barW) / 2;
        const y = yPos(Math.max(0, p.y));
        const h = Math.max(3, Math.abs(zeroY - yPos(p.y)));
        const rect = svgEl("rect", {
          x: x.toFixed(1),
          y: y.toFixed(1),
          width: barW.toFixed(1),
          height: h.toFixed(1),
          rx: 4,
          class: "lsa-chart-bar",
          tabindex: "0",
          role: "graphics-symbol",
          "aria-label": `${p.label}: ${formatCellDisplay(p.y)}`,
        });
        rect.addEventListener("mouseenter", () => inspectPoint(p));
        rect.addEventListener("focus", () => inspectPoint(p));
        svg.append(rect);

        if (spec.points.length <= 14 || i % 2 === 0) {
          const xLbl = svgEl("text", {
            x: (x + barW / 2).toFixed(1),
            y: padT + innerH + 18,
            "text-anchor": "middle",
            class: "lsa-chart-tick",
          });
          xLbl.textContent = p.label.length > 11 ? `${p.label.slice(0, 10)}…` : p.label;
          svg.append(xLbl);
        }
      }
    } else if (spec.chartType === "line") {
      const step = spec.points.length > 1 ? innerW / (spec.points.length - 1) : innerW / 2;
      const coords = spec.points.map((p, i) => [padL + i * step, yPos(p.y)]);
      const d = coords.map(([x, y], i) => `${i === 0 ? "M" : "L"}${x.toFixed(1)} ${y.toFixed(1)}`)
        .join(" ");
      svg.append(svgEl("path", { d, class: "lsa-chart-line" }));
      for (let i = 0; i < coords.length; i++) {
        const [cx, cy] = coords[i];
        const p = spec.points[i];
        const dot = svgEl("circle", {
          cx: cx.toFixed(1),
          cy: cy.toFixed(1),
          r: 5.5,
          class: "lsa-chart-dot",
          tabindex: "0",
          role: "graphics-symbol",
          "aria-label": `${p.label}: ${formatCellDisplay(p.y)}`,
        });
        dot.addEventListener("mouseenter", () => inspectPoint(p));
        dot.addEventListener("focus", () => inspectPoint(p));
        svg.append(dot);

        if (spec.points.length <= 12 || i % 2 === 0) {
          const xLbl = svgEl("text", {
            x: cx.toFixed(1),
            y: padT + innerH + 18,
            "text-anchor": "middle",
            class: "lsa-chart-tick",
          });
          xLbl.textContent = p.label.length > 10 ? `${p.label.slice(0, 9)}…` : p.label;
          svg.append(xLbl);
        }
      }
    } else if (spec.chartType === "scatter") {
      const xs = spec.points.map((p) => p.x);
      const xMin = Math.min(...xs);
      const xMax = Math.max(xMin + 1e-6, ...xs);
      const xRange = xMax - xMin;
      for (const p of spec.points) {
        const cx = padL + ((p.x - xMin) / xRange) * innerW;
        const cy = yPos(p.y);
        const dot = svgEl("circle", {
          cx: cx.toFixed(1),
          cy: cy.toFixed(1),
          r: 5.5,
          class: "lsa-chart-dot",
          tabindex: "0",
          role: "graphics-symbol",
          "aria-label": `${p.label}: (${formatCellDisplay(p.x)}, ${formatCellDisplay(p.y)})`,
        });
        dot.addEventListener("mouseenter", () => inspectPoint(p));
        dot.addEventListener("focus", () => inspectPoint(p));
        svg.append(dot);
      }
      const axisLbl = svgEl("text", {
        x: (padL + innerW / 2).toFixed(1),
        y: padT + innerH + 22,
        "text-anchor": "middle",
        class: "lsa-chart-tick",
      });
      axisLbl.textContent = `${spec.xLabel} (${formatAxisTick(xMin)} → ${formatAxisTick(xMax)})`;
      svg.append(axisLbl);
    }

    chartSurfaceEl.replaceChildren(svg);
  }

  function renderSeeInside() {
    const hasLinks = state.linkedColumns.length > 0;
    const hasT5 = Boolean(state.t5Meta);
    if (!hasLinks && !hasT5) {
      insideEmptyEl.hidden = false;
      insideWrapEl.hidden = true;
      return;
    }

    insideEmptyEl.hidden = true;
    insideWrapEl.hidden = false;

    insidePromptEl.textContent = state.t5Meta?.input ||
      buildT5SqlPrompt(formatSchemaDdl(state.tables), questionInput.value.trim());

    const tokStrings = state.t5Meta?.inTokenStrings || [];
    if (tokStrings.length) {
      insideTokensEl.replaceChildren(
        ...tokStrings.map((tok) => el("span", { class: "lsa-tok-chip", textContent: tok })),
      );
    } else {
      insideTokensEl.replaceChildren(
        el("span", {
          class: "lsa-empty-msg",
          textContent: "Run Stage 2 T5-Small to inspect SentencePiece prompt tokens.",
        }),
      );
    }

    if (hasLinks) {
      insideLinksListEl.replaceChildren(
        ...state.linkedColumns.slice(0, 8).map((c) => {
          const pct = Math.max(0, Math.min(100, Math.round(c.score * 100)));
          return el(
            "div",
            { class: "lsa-link-row" },
            el("span", { class: "lsa-link-id", textContent: `${c.id} (${c.type})` }),
            el(
              "div",
              { class: "lsa-bar-track", role: "presentation" },
              el("div", { class: "lsa-bar-fill", style: `inline-size:${pct}%` }),
            ),
            el("span", { class: "lsa-link-score", textContent: `${pct}%` }),
          );
        }),
      );
    } else {
      insideLinksListEl.replaceChildren(
        el("p", {
          class: "lsa-empty-msg",
          textContent: "Load Stage 1 BGE-Small to inspect CLS cosine schema linking.",
        }),
      );
    }
  }

  function renderAll() {
    renderDiagnostics();
    renderSchemaInspector();
    renderRecipesAndHistory();
    renderResultTable();
    renderInteractiveChart();
    renderSeeInside();
    syncControls();
  }

  // ── SQL Execution & Error Recovery ─────────────────────────────────────────

  function runLocalSqlQuery(rawSql, { label = null, source = "manual" } = {}) {
    if (state.hasInputError || !state.tables.length) return null;
    const query = String(rawSql ?? sqlEditor.value ?? "").trim();
    state.sqlText = query;
    state.sqlError = null;
    state.sqlFix = null;
    state.sortColIdx = null;

    try {
      const result = executeSql(query, state.tables);
      state.queryResult = result;
      state.timings.queryMs = result.executionMs;
      const histLabel = label || (source === "ai" ? "AI SQL" : "SQL Query");
      const entry = {
        label: histLabel,
        sql: query,
        rowCount: result.rowCount,
        ms: result.executionMs,
      };
      state.history = [entry, ...state.history.filter((h) => h.sql !== query)].slice(0, 6);
      renderAll();
      setStatus(
        `Query returned ${result.shownCount} of ${result.rowCount} rows in ${result.executionMs} ms (0 bytes uploaded).`,
        "ok",
      );
      return result;
    } catch (err) {
      state.queryResult = null;
      state.chartSpec = null;
      state.timings.queryMs = null;
      state.sqlError = String(err?.message || err || "SQL execution failed.");
      state.sqlFix = suggestSqlFix(state.sqlError, query, state.tables);
      renderAll();
      setStatus(`SQL error: ${state.sqlError}`, "err");
      return null;
    }
  }

  // ── 2-Stage AI Pipeline (BGE-Small Schema Linking + T5-Small Text-to-SQL) ───

  async function runAskPipeline(overrideQuestion = null) {
    if (state.readingFile || state.hasInputError || !state.tables.length) return null;
    const question = String(overrideQuestion ?? questionInput.value ?? "").trim();
    if (!question) {
      setStatus("Enter a plain-English analytical question first.", "err");
      return null;
    }
    if (!state.ready.embed && !state.ready.sql) {
      setStatus("Load the local AI models in Engine & Local Models below first.", "err");
      return null;
    }

    const myAskSeq = ++state.askSeq;
    const mySourceVer = state.sourceVersion;
    const d1 = clients.embed.disposeSeq;
    const d2 = clients.sql.disposeSeq;

    state.question = question;
    state.busy.ask = true;
    state.sqlError = null;
    state.sqlFix = null;
    syncControls();

    const isStale = () => myAskSeq !== state.askSeq || mySourceVer !== state.sourceVersion;
    const totalSteps = (state.ready.embed ? 1 : 0) + (state.ready.sql ? 1 : 0);
    let doneSteps = 0;

    try {
      // Stage 1: Semantic Column & Schema Linking via Xenova/bge-small-en-v1.5
      if (state.ready.embed && d1 === clients.embed.disposeSeq) {
        setProgress(doneSteps, totalSteps);
        setStatus("Stage 1: Linking question to schema columns via BGE-Small (CLS cosine)…");
        const colDocs = buildColumnDocuments(state.tables);
        const texts = [`${BGE_QUERY_PREFIX}${question}`, ...colDocs.map((c) => c.text)];
        try {
          const r1 = await clients.embed.request("embed", { texts });
          if (isStale() || d1 !== clients.embed.disposeSeq) return null;
          const [qVec, ...docVecs] = r1.embeddings || [];
          const ranked = rankSchemaLinks(colDocs, qVec, docVecs, 8);
          state.linkedColumns = ranked.all;
          state.timings.embedMs = Number(r1.ms ?? 0);
          state.timings.embedNan = Number(r1.nanCount ?? 0);
          doneSteps += 1;
          renderAll();
          await yieldToMain();
        } catch (err) {
          if (!isDisposedError(err) && d1 === clients.embed.disposeSeq) throw err;
        }
      }

      if (isStale()) return null;

      // Stage 2: Schema-Conditioned Text-to-SQL Generation via Xenova/t5-small-awesome-text-to-sql
      if (state.ready.sql && d2 === clients.sql.disposeSeq) {
        setProgress(doneSteps, totalSteps);
        setStatus("Stage 2: Generating schema-conditioned SQL via T5-Small…");
        const ddl = formatSchemaDdl(state.tables);
        const prompt = buildT5SqlPrompt(ddl, question);
        const beams = Number(beamsSelect.value) || 1;

        try {
          const r2 = await clients.sql.request(
            "generate",
            { input: prompt, opts: { numBeams: beams, maxNewTokens: 128 } },
            {
              onStream: (partial) => {
                if (isStale() || d2 !== clients.sql.disposeSeq) return;
                sqlEditor.value = partial;
                state.sqlText = partial;
              },
            },
          );
          if (isStale() || d2 !== clients.sql.disposeSeq) return null;
          state.t5Meta = {
            input: r2.input || prompt,
            output: r2.output || "",
            inTokens: Number(r2.inTokens ?? 0),
            inTokenStrings: r2.inTokenStrings || [],
            outTokens: Number(r2.outTokens ?? 0),
            beams: Number(r2.beams ?? beams),
            ms: Number(r2.ms ?? 0),
          };
          state.timings.sqlMs = Number(r2.ms ?? 0);
          state.timings.sqlNan = Number(r2.nanCount ?? 0);
          sqlEditor.value = r2.output || "";
          state.sqlText = sqlEditor.value;
          doneSteps += 1;
          setProgress(doneSteps, totalSteps);
          await yieldToMain();

          const result = runLocalSqlQuery(sqlEditor.value, { label: "AI Generated", source: "ai" });
          return { linkedColumns: state.linkedColumns, t5Meta: state.t5Meta, result };
        } catch (err) {
          if (!isDisposedError(err) && d2 === clients.sql.disposeSeq) throw err;
        }
      }

      setProgress(totalSteps, totalSteps);
      if (state.ready.embed && !state.ready.sql) {
        setStatus(
          `BGE-Small linked top column ${
            state.linkedColumns[0]?.id || ""
          }. Load Stage 2 (T5-Small) to generate SQL.`,
          "ok",
        );
      }
      return {
        linkedColumns: state.linkedColumns,
        t5Meta: state.t5Meta,
        result: state.queryResult,
      };
    } catch (err) {
      if (isStale() || isDisposedError(err)) return null;
      setStatus(`AI SQL pipeline failed: ${String(err?.message || err)}`, "err");
      return null;
    } finally {
      if (myAskSeq === state.askSeq) {
        state.busy.ask = false;
        setProgress(0, 0);
        syncControls();
      }
    }
  }

  function cancelActiveAsk() {
    if (!state.busy.ask) return;
    state.askSeq += 1;
    state.busy.ask = false;
    setProgress(0, 0);
    renderAll();
    setStatus("AI query generation cancelled cleanly.");
  }

  // ── Dataset & File Loading ─────────────────────────────────────────────────

  function applyLoadedTables(
    { tables, datasetId = null, label = "Local Tables", question = null, initialSql = null },
  ) {
    state.uploadSeq += 1;
    state.askSeq += 1;
    state.sourceVersion += 1;
    state.readingFile = false;
    state.hasInputError = false;
    state.inputErrorMsg = null;
    state.busy.ask = false;

    state.datasetId = datasetId;
    state.datasetLabel = label;
    state.tables = tables;
    state.activeSchemaTable = "all";
    state.linkedColumns = [];
    state.t5Meta = null;
    clearResultOutputs();

    const firstTable = tables[0];
    state.question = question ||
      `Show all records from ${firstTable.name} ordered by the first numeric column descending.`;
    state.sqlText = initialSql || `SELECT * FROM ${firstTable.name} LIMIT 25`;
    questionInput.value = state.question;
    sqlEditor.value = state.sqlText;

    sourceMetaPill.textContent = `${tables.length} table${
      tables.length === 1 ? "" : "s"
    } · ${totalRowCount()} rows · 0 bytes uploaded`;
    setProgress(0, 0);
    runLocalSqlQuery(state.sqlText, {
      label: datasetId ? "Sample Recipe" : `Inspect ${firstTable.name}`,
      source: "recipe",
    });
  }

  function handleInputError(err) {
    state.uploadSeq += 1;
    state.askSeq += 1;
    state.sourceVersion += 1;
    state.readingFile = false;
    state.busy.ask = false;
    state.hasInputError = true;
    state.inputErrorMsg = String(err?.message || err || "Unable to parse table input.");
    state.tables = [];
    state.linkedColumns = [];
    state.t5Meta = null;
    clearResultOutputs();
    sourceMetaPill.textContent = "Invalid table";
    setProgress(0, 0);
    renderAll();
    setStatus(state.inputErrorMsg, "err");
  }

  function selectDataset(datasetId) {
    const ds = getSampleDatasetById(datasetId) || SAMPLE_DATASETS[0];
    applyLoadedTables({
      tables: cloneDatasetTables(ds),
      datasetId: ds.id,
      label: ds.label,
      question: ds.defaultQuestion,
      initialSql: ds.recipes[0].sql,
    });
  }

  async function handleIncomingFiles(fileList) {
    const files = Array.from(fileList || []).filter(Boolean);
    if (!files.length) return;
    const myUploadSeq = ++state.uploadSeq;
    state.readingFile = true;
    syncControls();
    try {
      const mergedTables = [];
      let totalSize = 0;
      for (const file of files) {
        totalSize += file.size || 0;
        if (totalSize > MAX_UPLOAD_BYTES) {
          throw new Error("Uploaded table files exceed the 2 MB local limit.");
        }
        const raw = await file.text();
        if (myUploadSeq !== state.uploadSeq) return;
        const parsed = parseTableUpload(raw, file.name || "uploaded.csv");
        for (const t of parsed.tables) {
          mergedTables.push(t);
        }
      }
      const primaryTitle = files.length === 1 ? files[0].name : `${files.length} Local Tables`;
      applyLoadedTables({
        tables: mergedTables,
        datasetId: null,
        label: primaryTitle,
      });
      const saved = await opfsStore.saveTables(mergedTables);
      if (saved) {
        state.hasSavedOpfs = true;
        opfsStatusPill.textContent = `OPFS saved (${mergedTables.length} table${
          mergedTables.length === 1 ? "" : "s"
        })`;
        syncControls();
      }
    } catch (err) {
      if (myUploadSeq !== state.uploadSeq) return;
      handleInputError(err);
    } finally {
      if (myUploadSeq === state.uploadSeq) {
        state.readingFile = false;
        syncControls();
      }
    }
  }

  // ── Loader & Model Pack Lifecycle ──────────────────────────────────────────

  function onStageReady(stageId) {
    state.ready[stageId] = true;
    syncControls();
    renderDiagnostics();
  }

  function formatSiblingReleaseMessage(releasedId) {
    const releaseTimes = {
      embed: s1ReleasedAt,
      sql: s2ReleasedAt,
    };
    const remaining = Object.entries(STAGE_LABELS)
      .filter(([id]) => {
        if (id === releasedId) return false;
        const siblingLoader = loaders[id];
        const snap = siblingLoader?.getSnapshot?.();
        if (snap) {
          return (
            !snap.isReleased &&
            snap.state !== "released" &&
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
      return "All loaded AI models released from memory. Weights remain cached locally.";
    }
    return `${STAGE_LABELS[releasedId]} released from memory. ${
      remaining.join(" & ")
    } remains ready.`;
  }

  function onStageDispose(stageId) {
    const now = performance.now();
    if (stageId === "embed") s1ReleasedAt = now;
    if (stageId === "sql") s2ReleasedAt = now;

    state.ready[stageId] = false;
    if (state.busy.ask) {
      state.askSeq += 1;
      state.busy.ask = false;
      setProgress(0, 0);
    }

    if (stageId === "embed") {
      state.linkedColumns = [];
      state.timings.embedMs = null;
      state.timings.embedNan = 0;
    }
    if (stageId === "sql") {
      state.t5Meta = null;
      state.timings.sqlMs = null;
      state.timings.sqlNan = 0;
    }

    if (!state.hasInputError) {
      setStatus(formatSiblingReleaseMessage(stageId));
    }
    renderAll();
  }

  function onStageError(stageId, err) {
    state.ready[stageId] = false;
    if (state.busy.ask) {
      state.askSeq += 1;
      state.busy.ask = false;
      setProgress(0, 0);
    }
    renderAll();
    setStatus(`${STAGE_LABELS[stageId] || stageId} failed: ${String(err?.message || err)}`, "err");
  }

  loaders.embed = createModelLoader({
    mount: $("loader-embed"),
    group: false,
    id: "embed",
    label: "Stage 1 · BGE-Small Schema Linker",
    model: {
      modelId: EMBED_MODEL_ID,
      runtime: "transformers.js",
      dtype: EMBED_DTYPE,
      sizeMB: EMBED_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => clients.embed.load(onProgress),
    onReady: () => onStageReady("embed"),
    onError: (err) => onStageError("embed", err),
    dispose: () => clients.embed.dispose("Stage 1 BGE-Small released from memory"),
    onDispose: () => onStageDispose("embed"),
  });

  loaders.sql = createModelLoader({
    mount: $("loader-sql"),
    group: false,
    id: "sql",
    label: "Stage 2 · T5-Small Text-to-SQL",
    model: {
      modelId: SQL_MODEL_ID,
      runtime: "transformers.js",
      dtype: SQL_DTYPE,
      sizeMB: SQL_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => clients.sql.load(onProgress),
    onReady: () => onStageReady("sql"),
    onError: (err) => onStageError("sql", err),
    dispose: () => clients.sql.dispose("Stage 2 T5-Small released from memory"),
    onDispose: () => onStageDispose("sql"),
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
      loaders: [loaders.embed, loaders.sql],
      title: "Local SQL Analyst Model Pack (~115.25 MB · CPU WASM)",
      description:
        `Downloads & initialises BGE-Small schema linker (${EMBED_SIZE_MB} MB ${EMBED_LICENSE}) + T5-Small Text-to-SQL (${SQL_SIZE_MB} MB ${SQL_LICENSE}) in CPU WASM (~${TOTAL_PACK_SIZE_MB} MB total, zero WebGPU required).`,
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
        if (!anyTeardown && !state.busy.ask) {
          if (state.packPercent != null) {
            setProgress(state.packPercent, 100);
          } else {
            pipelineProgressEl.hidden = false;
            pipelineProgressEl.removeAttribute("value");
          }
          setStatus(
            packSnap.activeStageText ||
              `Loading local SQL models (${packSnap.readyCount}/${packSnap.total} ready)…`,
          );
        }
      }
      state.packing = isBusy;
      syncControls();
      if (wasPacking && !state.packing) {
        setProgress(0, 0);
        const wasTeardown = packTeardownSeen;
        packTeardownSeen = false;
        if (wasTeardown) {
          state.pendingAsk = false;
          return;
        }
        const pSnap = packBar?.getSnapshot?.();
        if (
          (pSnap?.state === "ready" || state.ready.embed || state.ready.sql) && state.pendingAsk
        ) {
          state.pendingAsk = false;
          queueMicrotask(() => {
            if (!state.packing && !state.busy.ask && questionInput.value.trim()) {
              void runAskPipeline();
            }
          });
        } else if (state.pendingAsk) {
          state.pendingAsk = false;
        }
      }
    });
  }

  async function triggerAskOrEnablePack() {
    if (!questionInput.value.trim()) return;
    if (state.ready.embed || state.ready.sql) {
      await runAskPipeline();
      return;
    }
    if (!packBar) return;
    state.pendingAsk = true;
    setStatus(
      `Downloading & initialising BGE-Small + T5-Small SQL models (~${
        Math.round(TOTAL_PACK_SIZE_MB)
      } MB) locally…`,
    );
    syncControls();
    await packBar.triggerPrimaryAction();
  }

  // ── UI Bindings ────────────────────────────────────────────────────────────

  datasetRow.replaceChildren(
    ...SAMPLE_DATASETS.map((ds) => {
      const btn = el(
        "button",
        {
          type: "button",
          class: "lsa-dataset-btn",
          "data-dataset-id": ds.id,
          "aria-pressed": String(ds.id === state.datasetId),
          title: `${ds.label} (${ds.badge}) — ${ds.summary}`,
        },
        ds.label,
      );
      btn.addEventListener("click", () => {
        clearInputError();
        selectDataset(ds.id);
      });
      return btn;
    }),
  );

  for (const btn of chartTypeRow.querySelectorAll("button[data-chart-mode]")) {
    btn.addEventListener("click", () => {
      state.chartMode = btn.dataset.chartMode;
      renderInteractiveChart();
      syncControls();
    });
  }

  questionInput.addEventListener("input", () => {
    state.question = questionInput.value;
    syncControls();
  });
  questionInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !askBtn.disabled) {
      e.preventDefault();
      void triggerAskOrEnablePack();
    }
  });

  sqlEditor.addEventListener("input", () => {
    if (state.tables.length) clearInputError();
    state.sqlText = sqlEditor.value;
    syncControls();
  });
  sqlEditor.addEventListener("keydown", (e) => {
    if ((e.metaKey || e.ctrlKey) && e.key === "Enter" && !runSqlBtn.disabled) {
      e.preventDefault();
      runLocalSqlQuery(sqlEditor.value, { source: "manual" });
    }
  });

  askBtn.addEventListener("click", () => {
    void triggerAskOrEnablePack();
  });
  runSqlBtn.addEventListener("click", () => {
    runLocalSqlQuery(sqlEditor.value, { source: "manual" });
  });
  clearSqlBtn.addEventListener("click", () => {
    sqlEditor.value = "";
    state.sqlText = "";
    clearResultOutputs();
    renderAll();
    setStatus("SQL editor cleared.");
  });
  cancelBtn.addEventListener("click", cancelActiveAsk);
  applyFixBtn.addEventListener("click", () => {
    if (!state.sqlFix?.fixedSql) return;
    sqlEditor.value = state.sqlFix.fixedSql;
    runLocalSqlQuery(state.sqlFix.fixedSql, { label: "Quick Fix", source: "fix" });
  });

  restoreOpfsBtn.addEventListener("click", async () => {
    const saved = await opfsStore.loadTables();
    if (!saved?.tables?.length) {
      state.hasSavedOpfs = false;
      opfsStatusPill.textContent = "OPFS empty";
      syncControls();
      return;
    }
    applyLoadedTables({
      tables: saved.tables,
      datasetId: null,
      label: "OPFS Saved Tables",
    });
    setStatus(`Restored ${saved.tables.length} local table(s) from OPFS.`, "ok");
  });

  clearOpfsBtn.addEventListener("click", async () => {
    await opfsStore.clear();
    state.hasSavedOpfs = false;
    opfsStatusPill.textContent = opfsStore.isSupported()
      ? "Local storage ready"
      : "Local storage unavailable";
    syncControls();
    setStatus("Cleared OPFS saved table workspace.");
  });

  exportCsvBtn.addEventListener("click", () => {
    if (!state.queryResult || state.sqlError) return;
    triggerBlobDownload(
      "local-sql-analyst-results.csv",
      formatResultsCsv(state.queryResult),
      "text/csv;charset=utf-8",
    );
  });
  exportJsonBtn.addEventListener("click", () => {
    if (!state.queryResult || state.sqlError) return;
    triggerBlobDownload(
      "local-sql-analyst-results.json",
      formatResultsJson(state.queryResult, {
        datasetLabel: state.datasetLabel,
        question: questionInput.value.trim(),
        sql: sqlEditor.value,
      }),
      "application/json;charset=utf-8",
    );
  });
  exportSqlBtn.addEventListener("click", () => {
    if (!sqlEditor.value.trim()) return;
    const notebook = formatSqlNotebook({
      datasetLabel: state.datasetLabel,
      schemaDdl: formatSchemaDdl(state.tables),
      question: questionInput.value.trim(),
      sql: sqlEditor.value,
      linkedColumns: state.linkedColumns,
      result: state.queryResult,
      timings: state.timings,
    });
    triggerBlobDownload(
      "local-sql-analyst-notebook.sql",
      notebook,
      "application/sql;charset=utf-8",
    );
  });
  exportSvgBtn.addEventListener("click", () => {
    if (!state.chartSpec || state.chartSpec.chartType === "none") return;
    const svgText = buildChartSvgString(
      state.chartSpec,
      `${state.chartSpec.yLabel} by ${state.chartSpec.xLabel}`,
    );
    if (svgText) {
      triggerBlobDownload("local-sql-analyst-chart.svg", svgText, "image/svg+xml;charset=utf-8");
    }
  });

  // Drag-drop & File Upload (preventDefault WITHOUT stopPropagation + capture cleanup)
  let dragDepth = 0;
  function clearDropHover() {
    dragDepth = 0;
    delete workspaceFrame.dataset.dropHover;
  }

  tableFileInput.addEventListener("change", () => {
    clearDropHover();
    clearInputError();
    const files = Array.from(tableFileInput.files || []);
    tableFileInput.value = "";
    if (files.length) void handleIncomingFiles(files);
  });

  window.addEventListener("dragenter", (e) => {
    if (!hasFileTransfer(e)) return;
    dragDepth += 1;
    workspaceFrame.dataset.dropHover = "true";
  });
  window.addEventListener("dragover", (e) => {
    if (!hasFileTransfer(e)) return;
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
    const files = e.dataTransfer?.files;
    if (!files || !files.length) return;
    e.preventDefault();
    clearInputError();
    void handleIncomingFiles(files);
  });

  const cleanupPaste = wirePasteText({
    target: window,
    doc: document,
    onFiles: (files) => {
      clearInputError();
      void handleIncomingFiles(files);
    },
    onText: (text) => {
      try {
        clearInputError();
        const parsed = parseTableUpload(text, "pasted_table.csv");
        applyLoadedTables({ tables: parsed.tables, datasetId: null, label: "Pasted Table" });
      } catch (err) {
        handleInputError(err);
      }
    },
  });

  if (typeof window !== "undefined" && window.launchQueue?.setConsumer) {
    window.launchQueue.setConsumer(async (launchParams) => {
      const handles = Array.from(launchParams?.files || []);
      if (!handles.length) return;
      try {
        const files = await Promise.all(handles.map((h) => h.getFile()));
        await handleIncomingFiles(files);
      } catch (err) {
        handleInputError(err);
      }
    });
  }

  const webMcp = registerSqlAnalystWebMcpTools({
    describeSchema: () => ({
      dataset: state.datasetLabel,
      ddl: formatSchemaDdl(state.tables),
      tables: state.tables.map((t) => ({
        name: t.name,
        rowCount: t.rows.length,
        columns: t.columns,
      })),
    }),
    runSql: (sql) => {
      if (typeof sql !== "string" || !sql.trim()) {
        throw new Error("Provide a SELECT query string.");
      }
      sqlEditor.value = sql;
      const res = runLocalSqlQuery(sql, { label: "WebMCP SQL", source: "webmcp" });
      if (!res) throw new Error(state.sqlError || "SQL execution failed.");
      return {
        columns: res.columns,
        rows: res.rowObjects,
        rowCount: res.rowCount,
        executionMs: res.executionMs,
        chartType: state.chartSpec?.chartType || "none",
      };
    },
    askSql: async (question) => {
      if (typeof question !== "string" || !question.trim()) {
        throw new Error("Provide a plain-English analytical question.");
      }
      questionInput.value = question;
      const res = await runAskPipeline(question);
      return {
        question,
        generatedSql: sqlEditor.value,
        linkedColumns: (res?.linkedColumns || []).slice(0, 6),
        rowCount: res?.result?.rowCount ?? 0,
        rows: res?.result?.rowObjects ?? [],
        sqlError: state.sqlError,
      };
    },
  });

  const scrollHints = setupTableScrollHints(document);

  window.addEventListener("pagehide", () => {
    cleanupPaste();
    scrollHints.destroy();
    webMcp.cleanup();
    shell?.destroy?.();
    clients.embed.dispose("Page unloading");
    clients.sql.dispose("Page unloading");
    revokePendingDownloads();
  });

  // Probe OPFS workspace cleanly without blocking initial paint
  void (async () => {
    if (!opfsStore.isSupported()) {
      opfsStatusPill.textContent = "OPFS unavailable";
      return;
    }
    const existing = await opfsStore.loadTables();
    state.hasSavedOpfs = Boolean(existing?.tables?.length);
    opfsStatusPill.textContent = state.hasSavedOpfs
      ? `OPFS saved (${existing.tables.length} tbl)`
      : "Local storage ready";
    syncControls();
  })();

  // Boot initial bundled dataset & run first query
  selectDataset(SAMPLE_DATASETS[0].id);
  scrollHints.refresh();

  return {
    state,
    clients,
    loaders,
    packBar,
    selectDataset,
    handleIncomingFiles,
    runAskPipeline,
    runLocalSqlQuery,
    cancelActiveAsk,
    clearInputError,
  };
}

/**
 * Progressive horizontal scrollability affordances (edge shadows, visible directional cue,
 * and keyboard-focusable scroll region when overflowing) for `.lsa-table-wrap`.
 */
export function setupTableScrollHints(root = globalThis.document) {
  if (!root || typeof root.querySelectorAll !== "function") {
    return { refresh: () => {}, destroy: () => {} };
  }
  const cleanups = [];
  const updaters = [];

  for (const shell of root.querySelectorAll("[data-scroll-shell]")) {
    const wrap = shell.querySelector("[data-scroll-wrap]");
    if (!wrap) continue;
    const table = wrap.querySelector("table");
    const hint = shell.querySelector("[data-scroll-hint]");
    const hintText = shell.querySelector("[data-scroll-hint-text]") || hint;
    const baseLabel = table?.getAttribute("aria-label") || "Scrollable data table";
    let rafId = 0;

    const update = () => {
      rafId = 0;
      const isHidden = Boolean(wrap.hidden);
      const maxScroll = Math.max(0, wrap.scrollWidth - wrap.clientWidth);
      const scrollable = !isHidden && maxScroll > 2;
      const left = wrap.scrollLeft;
      const canLeft = scrollable && left > 2;
      const canRight = scrollable && left < maxScroll - 2;

      shell.dataset.scrollable = scrollable ? "true" : "false";
      shell.dataset.canScrollLeft = canLeft ? "true" : "false";
      shell.dataset.canScrollRight = canRight ? "true" : "false";

      if (scrollable) {
        wrap.setAttribute("tabindex", "0");
        wrap.setAttribute("role", "region");
        wrap.setAttribute("aria-label", `${baseLabel} (horizontally scrollable)`);
        if (hint?.id) wrap.setAttribute("aria-describedby", hint.id);
        if (hint) hint.hidden = false;
        if (hintText) {
          hintText.textContent = canLeft && canRight
            ? "← Swipe or scroll columns →"
            : canRight
            ? "Scroll horizontally for all columns →"
            : "← Scrolled to last column";
        }
      } else {
        wrap.removeAttribute("tabindex");
        wrap.removeAttribute("role");
        wrap.removeAttribute("aria-label");
        wrap.removeAttribute("aria-describedby");
        if (hint) hint.hidden = true;
      }
    };

    const schedule = () => {
      if (rafId || typeof requestAnimationFrame !== "function") {
        if (!rafId) update();
        return;
      }
      rafId = requestAnimationFrame(update);
    };

    wrap.addEventListener("scroll", schedule, { passive: true });
    cleanups.push(() => wrap.removeEventListener("scroll", schedule));

    if (typeof ResizeObserver === "function") {
      const ro = new ResizeObserver(schedule);
      ro.observe(wrap);
      if (table) ro.observe(table);
      cleanups.push(() => ro.disconnect());
    }
    if (typeof MutationObserver === "function") {
      const mo = new MutationObserver(schedule);
      mo.observe(wrap, {
        childList: true,
        subtree: true,
        attributes: true,
        attributeFilter: ["hidden"],
      });
      cleanups.push(() => mo.disconnect());
    }
    cleanups.push(() => {
      if (rafId && typeof cancelAnimationFrame === "function") cancelAnimationFrame(rafId);
    });

    updaters.push(update);
    update();
  }

  const onResize = () => {
    for (const fn of updaters) fn();
  };
  if (typeof window !== "undefined" && typeof window.addEventListener === "function") {
    window.addEventListener("resize", onResize, { passive: true });
    cleanups.push(() => window.removeEventListener("resize", onResize));
  }

  return {
    refresh: onResize,
    destroy() {
      for (const fn of cleanups) fn();
    },
  };
}
