// Ink Notes Controller (/showcases/ink-notes/, standalone PWA: ink-notes.webai.show)
// Orchestrates four isolated CPU WebAssembly workers strictly off the main thread via
// ../../lib/worker-protocol.js (WorkerClient) and ../../lib/model-store.mjs (OPFS atomic cache):
//   Stage 1: ./uvdoc-worker.js   (PaddlePaddle/UVDoc_onnx, 30.0 MB fp32, onnxruntime-web 1.21.0, Apache-2.0)
//   Stage 2: ./det-worker.js     (breezedeus/cnstd-ppocr-en_PP-OCRv3_det, 3.0 MB cat / 2.4 MB ONNX, Apache-2.0)
//   Stage 3: ./trocr-worker.js   (Xenova/trocr-small-handwritten, 64.0 MB q8, Transformers.js 3.7.5, MIT)
//   Stage 4: ./tinyfix-worker.js (paperweight/tinyfix, 3.55 MB quint8 bidirectional GRU, optional, MIT)
//
// Zero top-level DOM access so Node 22 unit tests can import WORKER_URLS, StageProtocolClient,
// OpfsNotebookStore, yieldToMain, scheduleBackgroundTask, and registerInkNotesWebMcpTools directly.

import { WorkerClient } from "../../lib/worker-protocol.js";
import {
  applyProofDecisions,
  buildAuditJsonExport,
  buildMarkdownExport,
  buildPlainTextExport,
  clamp,
  computeBoxStats,
  computeCropRect,
  CORE_PACK_SIZE_MB,
  countWords,
  createManualBox,
  DEFAULT_TINYFIX_MODE,
  DET_DTYPE,
  DET_RUNTIME,
  DET_SIZE_MB,
  DET_URL,
  FULL_PACK_SIZE_MB,
  getNotebookPlate,
  hitTestBox,
  joinTranscriptLines,
  mapFixesToLines,
  MAX_IMAGE_UPLOAD_BYTES,
  mergeLineFragments,
  moveBox,
  normalizeDbnetRegions,
  normalizeSavedNotebook,
  NOTEBOOK_PLATES,
  reorderLines,
  resizeBox,
  sortReadingOrder,
  TINYFIX_DTYPE,
  TINYFIX_MODES,
  TINYFIX_RUNTIME,
  TINYFIX_SIZE_MB,
  TINYFIX_URLS,
  TROCR_DTYPE,
  TROCR_RUNTIME,
  TROCR_SIZE_MB,
  UVDOC_DTYPE,
  UVDOC_RUNTIME,
  UVDOC_SIZE_MB,
  UVDOC_URL,
} from "./ink-notes-core.mjs";

export const WORKER_URLS = Object.freeze({
  uvdoc: new URL("./uvdoc-worker.js", import.meta.url),
  det: new URL("./det-worker.js", import.meta.url),
  trocr: new URL("./trocr-worker.js", import.meta.url),
  tinyfix: new URL("./tinyfix-worker.js", import.meta.url),
});

export function yieldToMain() {
  if (globalThis.scheduler && typeof globalThis.scheduler.yield === "function") {
    return globalThis.scheduler.yield();
  }
  return new Promise((resolve) => setTimeout(resolve, 0));
}

export function scheduleBackgroundTask(fn) {
  if (globalThis.scheduler && typeof globalThis.scheduler.postTask === "function") {
    return globalThis.scheduler.postTask(fn, { priority: "background" });
  }
  return new Promise((resolve, reject) => {
    setTimeout(() => {
      try {
        resolve(fn());
      } catch (err) {
        reject(err);
      }
    }, 0);
  });
}

// ── Lifecycle-Safe Protocol Worker Wrapper (lib/worker-protocol.js) ──────────

export class StageProtocolClient {
  constructor({ label, name, workerUrl, clientFactory = null }) {
    this.label = label;
    this.name = name || label;
    this.workerUrl = workerUrl;
    this._clientFactory = clientFactory;
    this.client = null;
    this.ready = false;
    this.loadInfo = null;
    this._loadingPromise = null;
    this.state = "idle";
  }

  _ensureClient() {
    if (this.client && this.client.state !== "terminated" && this.client.state !== "error") {
      return this.client;
    }
    this.client = this._clientFactory
      ? this._clientFactory({ url: this.workerUrl, name: this.name })
      : new WorkerClient({
          url: this.workerUrl,
          name: this.name,
          maxInFlight: 1,
          maxQueue: 16,
          onState: (s) => {
            this.state = s;
          },
        });
    this.ready = false;
    return this.client;
  }

  async load(onProgress) {
    if (this.ready && this.client && this.client.state !== "terminated" && this.client.state !== "error") {
      return this.loadInfo;
    }
    if (this._loadingPromise) return this._loadingPromise;

    const client = this._ensureClient();
    this._loadingPromise = (async () => {
      await client.ready;
      const { result } = await client.request("load", {}, { onProgress });
      this.ready = true;
      this.loadInfo = result;
      return result;
    })();

    try {
      return await this._loadingPromise;
    } catch (err) {
      this.ready = false;
      throw err;
    } finally {
      this._loadingPromise = null;
    }
  }

  async run(method, payload, { transfer, signal, onProgress, channel } = {}) {
    const client = this._ensureClient();
    await client.ready;
    const { result } = await client.request(method, payload, {
      transfer,
      signal,
      onProgress,
      channel,
    });
    return result;
  }

  async dispose(reason = `${this.label} released from memory`) {
    this.ready = false;
    this.loadInfo = null;
    this._loadingPromise = null;
    const current = this.client;
    this.client = null;
    if (current) {
      await current.terminate(reason);
    }
  }
}

// ── OPFS Notebook Persistence Store (with graceful localStorage fallback) ────

const OPFS_NOTEBOOK_DIR = "webai-ink-notes-v1";
const FALLBACK_LS_KEY = "webai.ink-notes.saved.v1";

export class OpfsNotebookStore {
  constructor({ getDirectory = null, dirName = OPFS_NOTEBOOK_DIR, storage = null } = {}) {
    this._getDirectory =
      getDirectory ||
      (() =>
        typeof navigator !== "undefined" && typeof navigator.storage?.getDirectory === "function"
          ? navigator.storage.getDirectory()
          : Promise.resolve(null));
    this._dirName = dirName;
    this._storage = storage || (typeof globalThis.localStorage !== "undefined" ? globalThis.localStorage : null);
    this.backend = "opfs";
  }

  async _getDir(create = false) {
    try {
      const root = await this._getDirectory();
      if (!root || typeof root.getDirectoryHandle !== "function") return null;
      return await root.getDirectoryHandle(this._dirName, { create });
    } catch {
      return null;
    }
  }

  _readFallback() {
    if (!this._storage) return [];
    try {
      const raw = this._storage.getItem(FALLBACK_LS_KEY);
      const parsed = raw ? JSON.parse(raw) : [];
      return Array.isArray(parsed) ? parsed.map(normalizeSavedNotebook).filter(Boolean) : [];
    } catch {
      return [];
    }
  }

  _writeFallback(list) {
    if (!this._storage) return;
    try {
      this._storage.setItem(FALLBACK_LS_KEY, JSON.stringify(list.slice(0, 20)));
    } catch {
      // Ignore quota errors
    }
  }

  async list() {
    let root = null;
    try {
      root = await this._getDirectory();
    } catch {
      root = null;
    }
    if (!root || typeof root.getDirectoryHandle !== "function") {
      this.backend = "localStorage";
      return this._readFallback().sort((a, b) => b.savedAt.localeCompare(a.savedAt));
    }
    this.backend = "opfs";
    let dir = null;
    try {
      dir = await root.getDirectoryHandle(this._dirName, { create: false });
    } catch {
      return [];
    }
    if (!dir || typeof dir.entries !== "function") return [];
    const items = [];
    for await (const [name, handle] of dir.entries()) {
      if (!name.endsWith(".json") || handle?.kind !== "file") continue;
      try {
        const file = await handle.getFile();
        const parsed = normalizeSavedNotebook(JSON.parse(await file.text()));
        if (parsed) items.push(parsed);
      } catch {
        // Ignore malformed entry
      }
    }
    items.sort((a, b) => b.savedAt.localeCompare(a.savedAt));
    return items;
  }

  async save(record) {
    const clean = normalizeSavedNotebook(record);
    if (!clean) throw new Error("Invalid notebook record");
    const dir = await this._getDir(true);
    if (!dir) {
      this.backend = "localStorage";
      const list = this._readFallback().filter((it) => it.id !== clean.id);
      list.unshift(clean);
      this._writeFallback(list);
      return { record: clean, backend: "localStorage" };
    }
    this.backend = "opfs";
    const fh = await dir.getFileHandle(`${clean.id}.json`, { create: true });
    const writable = await fh.createWritable();
    try {
      await writable.write(JSON.stringify(clean, null, 2));
      await writable.close();
    } catch (err) {
      await writable.abort?.().catch(() => {});
      throw err;
    }
    return { record: clean, backend: "opfs" };
  }

  async remove(id) {
    const safeId = String(id || "").replace(/[^a-z0-9_-]/gi, "");
    if (!safeId) return false;
    const dir = await this._getDir(false);
    if (!dir) {
      this.backend = "localStorage";
      const prev = this._readFallback();
      const next = prev.filter((it) => it.id !== safeId);
      this._writeFallback(next);
      return next.length !== prev.length;
    }
    this.backend = "opfs";
    try {
      await dir.removeEntry(`${safeId}.json`);
      return true;
    } catch {
      return false;
    }
  }
}

// ── Procedural Curled Handwritten Notebook Plate Generator ───────────────────

function drawFlatNotebookSheet(plate, width, height) {
  const sheet = document.createElement("canvas");
  sheet.width = width;
  sheet.height = height;
  const ctx = sheet.getContext("2d");

  // Warm cream notebook paper base
  const paperGrad = ctx.createLinearGradient(0, 0, width, height);
  paperGrad.addColorStop(0, "rgb(253 250 242)");
  paperGrad.addColorStop(0.55, "rgb(249 245 235)");
  paperGrad.addColorStop(1, "rgb(243 238 225)");
  ctx.fillStyle = paperGrad;
  ctx.fillRect(0, 0, width, height);

  // Subtle paper fiber grain (deterministic, lightweight)
  ctx.fillStyle = "rgb(140 128 112 / 0.04)";
  for (let i = 0; i < 420; i++) {
    const gx = (i * 197) % width;
    const gy = (i * 313) % height;
    ctx.fillRect(gx, gy, 2, 1);
  }

  // Render authentic dark fountain-pen handwritten lines sitting cleanly on the ruling
  const lines = plate.lines || [];
  const startY = 92;
  const stepY = Math.min(104, Math.floor((height - 130) / Math.max(1, lines.length)));

  // Faint paper ruling / engineering grid positioned cleanly below baselines so glyphs read crisply
  if (plate.paper === "grid") {
    ctx.strokeStyle = "rgb(154 176 196 / 0.18)";
    ctx.lineWidth = 1;
    for (let x = 28; x < width - 20; x += 28) {
      ctx.beginPath();
      ctx.moveTo(x, 24);
      ctx.lineTo(x, height - 24);
      ctx.stroke();
    }
    for (let y = 36; y < height - 24; y += 28) {
      ctx.beginPath();
      ctx.moveTo(24, y);
      ctx.lineTo(width - 24, y);
      ctx.stroke();
    }
  } else {
    ctx.strokeStyle = "rgb(148 176 204 / 0.24)";
    ctx.lineWidth = 1;
    for (let idx = 0; idx < lines.length + 1; idx++) {
      const ruleY = startY + idx * stepY + 10;
      if (ruleY >= height - 24) break;
      ctx.beginPath();
      ctx.moveTo(26, ruleY);
      ctx.lineTo(width - 26, ruleY);
      ctx.stroke();
    }
    ctx.strokeStyle = "rgb(206 118 118 / 0.24)";
    ctx.beginPath();
    ctx.moveTo(46, 24);
    ctx.lineTo(46, height - 24);
    ctx.stroke();
  }

  // Crisp page border
  ctx.strokeStyle = "rgb(204 196 182)";
  ctx.lineWidth = 1.5;
  ctx.strokeRect(1, 1, width - 2, height - 2);

  ctx.textBaseline = "alphabetic";
  ctx.font = 'italic 32px "Bradley Hand", "Noteworthy", "Segoe Print", Georgia, serif';

  lines.forEach((line, idx) => {
    const baseY = startY + idx * stepY;
    const words = line.split(" ");
    let x = 62;
    words.forEach((word, wIdx) => {
      ctx.save();
      const wobbleY = Math.sin(idx * 2.1 + wIdx * 1.4) * 1.4;
      const tilt = Math.sin(idx * 1.7 + wIdx * 2.3) * 0.012;
      ctx.translate(x, baseY + wobbleY);
      ctx.rotate(tilt);
      ctx.fillStyle = "rgb(18 24 44)";
      ctx.fillText(word, 0, 0);
      ctx.restore();
      const m = ctx.measureText(`${word} `);
      x += m.width + 3;
    });
  });

  return sheet;
}

/**
 * Render a bundled procedural curled/skewed handwritten notebook plate on an HTMLCanvasElement.
 * Applies a realistic 3D cylindrical curl, perspective right-edge shrink, book-spine lighting,
 * and warm desk surface so Stage 1 UVDoc performs a real geometric rectification.
 */
export async function renderProceduralNotebookPlate(plate) {
  const canvasW = 680;
  const canvasH = 740;
  const sheetW = 590;
  const sheetH = 620;
  const flatSheet = drawFlatNotebookSheet(plate, sheetW, sheetH);

  const out = document.createElement("canvas");
  out.width = canvasW;
  out.height = canvasH;
  const ctx = out.getContext("2d");

  // Warm slate-wood desk surface behind the curled page
  const desk = ctx.createLinearGradient(0, 0, canvasW, canvasH);
  desk.addColorStop(0, "rgb(78 70 62)");
  desk.addColorStop(0.5, "rgb(66 59 52)");
  desk.addColorStop(1, "rgb(54 48 42)");
  ctx.fillStyle = desk;
  ctx.fillRect(0, 0, canvasW, canvasH);

  // Subtle woodgrain lines
  ctx.strokeStyle = "rgb(255 248 236 / 0.04)";
  ctx.lineWidth = 1;
  for (let y = 14; y < canvasH; y += 18) {
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(canvasW, y + ((y % 36) - 18) * 0.12);
    ctx.stroke();
  }

  const amount = clamp(Number(plate.curlAmount ?? 0.54), 0, 0.9);
  const marginX = Math.round((canvasW - sheetW) / 2);
  const baseTop = Math.round((canvasH - sheetH) / 2) + 18;
  const strips = 64;
  const bowMax = sheetH * 0.115 * amount;
  const perspMax = 0.2 * amount;

  // Soft cast shadow beneath curled notebook sheet
  ctx.save();
  ctx.fillStyle = "rgb(18 14 10 / 0.36)";
  ctx.beginPath();
  for (let i = 0; i <= strips; i++) {
    const t = i / strips;
    const dx = marginX + t * sheetW;
    const bow = Math.sin(t * Math.PI) * bowMax;
    const persp = 1 - perspMax * t;
    const dh = sheetH * persp;
    const dy = baseTop + (sheetH - dh) / 2 - bow + 12;
    if (i === 0) ctx.moveTo(dx + 8, dy);
    else ctx.lineTo(dx + 8, dy);
  }
  for (let i = strips; i >= 0; i--) {
    const t = i / strips;
    const dx = marginX + t * sheetW;
    const bow = Math.sin(t * Math.PI) * bowMax;
    const persp = 1 - perspMax * t;
    const dh = sheetH * persp;
    const dy = baseTop + (sheetH - dh) / 2 - bow + dh + 14;
    ctx.lineTo(dx + 8, dy);
  }
  ctx.closePath();
  ctx.fill();
  ctx.restore();

  // Draw curled page vertical strips with cylindrical spine shading
  for (let i = 0; i < strips; i++) {
    const sx = (i * sheetW) / strips;
    const sw = sheetW / strips + 1.1;
    const t = i / strips;
    const bow = Math.sin(t * Math.PI) * bowMax;
    const persp = 1 - perspMax * t;
    const dh = sheetH * persp;
    const dx = marginX + sx;
    const dy = baseTop + (sheetH - dh) / 2 - bow;

    ctx.drawImage(flatSheet, sx, 0, sw, sheetH, dx, dy, sw, dh);

    // Subtle curvature lighting (slightly darker near left spine & far right roll)
    const spineShade = Math.max(0, 1 - t * 5.2) * 0.14 * amount;
    const rollShade = Math.max(0, (t - 0.72) / 0.28) * 0.1 * amount;
    const totalShade = spineShade + rollShade;
    if (totalShade > 0.005) {
      ctx.fillStyle = `rgb(28 24 20 / ${totalShade.toFixed(3)})`;
      ctx.fillRect(dx, dy, sw, dh);
    }
  }

  return createImageBitmap(out);
}

// ── WebMCP Imperative Tool Registration (2-arg registerTool + AbortController) ──

export function registerInkNotesWebMcpTools(handlers, customContext = null) {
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
      // Ignore outside secure context
    }
  };

  register({
    name: "inspect_ink_notes",
    description:
      "Inspect the active Ink Notes notebook page, UVDoc dewarp metrics, DBNet line boxes, TrOCR transcript, and TinyFix proof suggestions.",
    inputSchema: { type: "object", properties: {} },
    annotations: { readOnlyHint: true },
    execute() {
      const st = handlers.getState();
      return {
        title: st.title,
        plateId: st.plateId,
        viewMode: st.viewMode,
        lineCount: st.lines.length,
        wordCount: countWords(buildPlainTextExport(st.lines, st.proofFixes, st.proofDecisions)),
        proofFixCount: st.proofFixes.length,
        diagnostics: st.diagnostics,
      };
    },
  });

  register({
    name: "set_ink_notes_view",
    description:
      "Switch the Ink Notes canvas view mode ('boxes', 'wipe', 'original', or 'heatmap'), Before/After wipe percentage (0-100), or TinyFix mode ('careful' or 'eager').",
    inputSchema: {
      type: "object",
      properties: {
        viewMode: { type: "string", enum: ["boxes", "wipe", "original", "heatmap"] },
        splitPct: { type: "number", minimum: 0, maximum: 100 },
        tinyfixMode: { type: "string", enum: ["careful", "eager"] },
      },
    },
    execute(input) {
      return handlers.applySettings(input || {});
    },
  });

  register({
    name: "export_ink_notes",
    description: "Export the current digitized handwritten notebook as Markdown, plain text, or OWASP-safe JSON.",
    inputSchema: {
      type: "object",
      properties: {
        format: { type: "string", enum: ["markdown", "text", "json"] },
      },
    },
    annotations: { readOnlyHint: true },
    execute(input) {
      return handlers.exportContent(input?.format || "markdown");
    },
  });

  return {
    registered,
    cleanup() {
      controller.abort();
    },
  };
}

// ── Main Studio Controller ───────────────────────────────────────────────────

export function initInkNotes({
  createModelLoader,
  createModelPack,
  deleteOpfsEntries,
  createCapture,
  CAPTURE_CSS,
  injectOnce,
  initStudioBar,
  hydrateShowCode,
} = {}) {
  const dom = globalThis.document;
  const $ = (id) => dom.getElementById(id);

  const shell = initStudioBar?.() || { isStandalone: false, destroy: () => {} };
  hydrateShowCode?.();
  if (typeof injectOnce === "function" && CAPTURE_CSS) {
    injectOnce("capture-ux-css", CAPTURE_CSS);
  }

  // DOM Elements
  const workspaceFrame = $("workspaceFrame");
  const plateStrip = $("plateStrip");
  const photoFileInput = $("photoFileInput");
  const pasteImageBtn = $("pasteImageBtn");
  const openCameraBtn = $("openCameraBtn");
  const digitizeBtn = $("digitizeBtn");

  const stepDewarp = $("stepDewarp");
  const stepDet = $("stepDet");
  const stepOcr = $("stepOcr");
  const stepProof = $("stepProof");

  const viewModeGroup = $("viewModeGroup");
  const toolSelectBtn = $("toolSelectBtn");
  const toolDrawBtn = $("toolDrawBtn");
  const sortOrderBtn = $("sortOrderBtn");
  const mergeLinesBtn = $("mergeLinesBtn");
  const deleteBoxBtn = $("deleteBoxBtn");
  const rereadLineBtn = $("rereadLineBtn");
  const skipDewarpBtn = $("skipDewarpBtn");

  const notebookCanvas = $("notebookCanvas");
  const canvasCtx = notebookCanvas.getContext("2d");
  const canvasFallbackDesc = $("canvasFallbackDesc");
  const splitControlBar = $("splitControlBar");
  const splitRange = $("splitRange");
  const splitOutput = $("splitOutput");
  const stageReadoutLeft = $("stageReadoutLeft");
  const stageReadoutRight = $("stageReadoutRight");
  const studioStatus = $("studioStatus");
  const pipelineProgress = $("pipelineProgress");
  const plateCredit = $("plateCredit");

  const transcriptMeta = $("transcriptMeta");
  const transcriptModeGroup = $("transcriptModeGroup");
  const proofBtn = $("proofBtn");
  const tinyfixModeGroup = $("tinyfixModeGroup");
  const acceptAllFixesBtn = $("acceptAllFixesBtn");
  const revertFixesBtn = $("revertFixesBtn");
  const lineCardsList = $("lineCardsList");
  const proofSheetWrap = $("proofSheetWrap");
  const proofSheet = $("proofSheet");
  const fixChips = $("fixChips");

  const proofPopover = $("proofPopover");
  const proofPopOriginal = $("proofPopOriginal");
  const proofPopReplacement = $("proofPopReplacement");
  const proofPopMeta = $("proofPopMeta");
  const proofPopAcceptBtn = $("proofPopAcceptBtn");
  const proofPopKeepBtn = $("proofPopKeepBtn");
  const proofPopCloseBtn = $("proofPopCloseBtn");

  const notebookTitleInput = $("notebookTitleInput");
  const saveNotebookBtn = $("saveNotebookBtn");
  const shelfMeta = $("shelfMeta");
  const savedList = $("savedList");

  const copyMdBtn = $("copyMdBtn");
  const exportMdBtn = $("exportMdBtn");
  const exportTxtBtn = $("exportTxtBtn");
  const exportPngBtn = $("exportPngBtn");
  const exportWebpBtn = $("exportWebpBtn");
  const exportJsonBtn = $("exportJsonBtn");
  const previewExportsBtn = $("previewExportsBtn");

  const exportDialog = $("exportDialog");
  const exportPreviewTabs = $("exportPreviewTabs");
  const exportPreviewPre = $("exportPreviewPre");
  const exportDialogCloseBtn = $("exportDialogCloseBtn");
  const exportDialogDoneBtn = $("exportDialogDoneBtn");
  const exportDialogCopyBtn = $("exportDialogCopyBtn");

  const cameraDialog = $("cameraDialog");
  const cameraCaptureMount = $("cameraCaptureMount");
  const cameraDialogCloseBtn = $("cameraDialogCloseBtn");

  const diagDewarp = $("diagDewarp");
  const diagDet = $("diagDet");
  const diagOcr = $("diagOcr");
  const diagProof = $("diagProof");
  const diagIntegrity = $("diagIntegrity");

  // Worker Clients
  const uvdocClient = new StageProtocolClient({
    label: "UVDoc Dewarp",
    name: "uvdoc",
    workerUrl: WORKER_URLS.uvdoc,
  });
  const detClient = new StageProtocolClient({
    label: "DBNet Detection",
    name: "dbnet",
    workerUrl: WORKER_URLS.det,
  });
  const trocrClient = new StageProtocolClient({
    label: "TrOCR Handwriting",
    name: "trocr",
    workerUrl: WORKER_URLS.trocr,
  });
  const tinyfixClient = new StageProtocolClient({
    label: "TinyFix Proof",
    name: "tinyfix",
    workerUrl: WORKER_URLS.tinyfix,
  });

  const notebookStore = new OpfsNotebookStore();

  // Application State
  const state = {
    plateId: NOTEBOOK_PLATES[0].id,
    title: NOTEBOOK_PLATES[0].title,
    attribution: NOTEBOOK_PLATES[0].attribution,
    sourceBmp: null,
    dewarpedBmp: null,
    heatCanvas: null,
    skipDewarp: false,
    viewMode: "boxes", // "boxes" | "wipe" | "original" | "heatmap"
    toolMode: "select", // "select" | "draw"
    transcriptMode: "cards", // "cards" | "proof"
    splitPct: 50,
    lines: [],
    selectedLineId: null,
    proofFixes: [],
    proofDecisions: {},
    activeFixId: null,
    tinyfixMode: DEFAULT_TINYFIX_MODE,
    savedNotebooks: [],
    exportTab: "markdown",
    running: false,
    runAbort: null,
    ready: {
      uvdoc: false,
      det: false,
      trocr: false,
      tinyfix: false,
    },
    stageStates: {
      dewarp: "idle",
      det: "idle",
      ocr: "idle",
      proof: "idle",
    },
    diagnostics: {
      dewarpMs: null,
      correction: null,
      detMs: null,
      ocrTotalMs: null,
      ocrTokens: 0,
      tinyfixMs: null,
      nanCount: 0,
      storageSource: "opfs",
    },
  };

  let uvdocLoader = null;
  let detLoader = null;
  let trocrLoader = null;
  let tinyfixLoader = null;
  let studioPack = null;
  let cameraCapture = null;
  let dragState = null;
  let drawRaf = 0;

  // ── Status & Diagnostics Helpers ───────────────────────────────────────────

  function setStatus(text, tone = "") {
    studioStatus.textContent = text;
    studioStatus.classList.remove("ok", "err");
    if (tone) studioStatus.classList.add(tone);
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

  function setStageState(stage, statusState, badgeText) {
    state.stageStates[stage] = statusState;
    const elMap = {
      dewarp: stepDewarp,
      det: stepDet,
      ocr: stepOcr,
      proof: stepProof,
    };
    const el = elMap[stage];
    if (!el) return;
    el.dataset.state = statusState;
    const span = el.querySelector("span");
    if (span && badgeText !== undefined) span.textContent = badgeText;
  }

  function updateDiagnosticsUi() {
    diagDewarp.textContent =
      state.diagnostics.dewarpMs != null
        ? `${state.diagnostics.dewarpMs} ms · RMS ${Number(state.diagnostics.correction || 0).toFixed(3)}`
        : state.skipDewarp
          ? "Skipped (flat photo)"
          : state.ready.uvdoc
            ? "Ready (WASM)"
            : "Not loaded";

    diagDet.textContent =
      state.diagnostics.detMs != null
        ? `${state.diagnostics.detMs} ms · ${state.lines.length} lines`
        : state.ready.det
          ? "Ready (WASM)"
          : "Not loaded";

    diagOcr.textContent =
      state.diagnostics.ocrTotalMs != null
        ? `${state.diagnostics.ocrTotalMs} ms · ${state.diagnostics.ocrTokens} tok`
        : state.ready.trocr
          ? "Ready (WASM)"
          : "Not loaded";

    diagProof.textContent =
      state.diagnostics.tinyfixMs != null
        ? `${state.diagnostics.tinyfixMs} ms · ${state.proofFixes.length} marks`
        : state.ready.tinyfix
          ? "Ready (WASM)"
          : "Optional (+3.55 MB)";

    diagIntegrity.textContent = `${state.diagnostics.nanCount} NaN · ${state.diagnostics.storageSource.toUpperCase()} · CPU WASM`;
  }

  function corePackReady() {
    return state.ready.uvdoc && state.ready.det && state.ready.trocr;
  }

  function activeBitmap() {
    if (state.viewMode === "original") return state.sourceBmp;
    return state.dewarpedBmp || state.sourceBmp;
  }

  // ── Canvas Rendering (Dewarp Wipe, DBNet Boxes, Handles, Heatmap) ──────────

  function getCssToken(name, fallback) {
    try {
      const v = getComputedStyle(dom.documentElement).getPropertyValue(name).trim();
      return v || fallback;
    } catch {
      return fallback;
    }
  }

  function scheduleCanvasDraw() {
    if (drawRaf) return;
    drawRaf = requestAnimationFrame(() => {
      drawRaf = 0;
      renderCanvas();
    });
  }

  function syncCanvasFallback() {
    const stats = computeBoxStats(state.lines);
    const modeLabel =
      state.viewMode === "wipe"
        ? `Before/After UVDoc split wipe at ${state.splitPct}% flattened`
        : state.viewMode === "heatmap"
          ? "DBNet text probability heatmap overlay"
          : state.viewMode === "original"
            ? "Original curled notebook photograph"
            : "Flattened notebook page with interactive handwritten line boxes";
    const selIdx = state.lines.findIndex((b) => b.id === state.selectedLineId);
    const selInfo =
      selIdx >= 0
        ? ` Line #${selIdx + 1} selected: "${state.lines[selIdx].text || "unread"}".`
        : "";
    canvasFallbackDesc.textContent = `${state.title}. ${modeLabel}. ${stats.count} line box${stats.count === 1 ? "" : "es"} detected.${selInfo}`;
  }

  function renderCanvas() {
    const baseBmp = activeBitmap();
    if (!baseBmp) return;

    const maxW = 680;
    const scale = Math.min(maxW / baseBmp.width, 1);
    const cw = Math.max(1, Math.round(baseBmp.width * scale));
    const ch = Math.max(1, Math.round(baseBmp.height * scale));
    if (notebookCanvas.width !== cw || notebookCanvas.height !== ch) {
      notebookCanvas.width = cw;
      notebookCanvas.height = ch;
    }

    const accent = getCssToken("--accent", "rgb(63 53 232)");
    const good = getCssToken("--good", "rgb(21 108 50)");
    const warn = getCssToken("--warn", "rgb(138 90 0)");
    const raised = getCssToken("--bg-raised", "rgb(255 255 255)");

    canvasCtx.clearRect(0, 0, cw, ch);

    if (state.viewMode === "wipe" && state.sourceBmp && state.dewarpedBmp) {
      // Left: UVDoc Flattened; Right: Original Curled
      const splitX = Math.round((cw * state.splitPct) / 100);
      canvasCtx.drawImage(state.sourceBmp, 0, 0, cw, ch);
      canvasCtx.save();
      canvasCtx.beginPath();
      canvasCtx.rect(0, 0, splitX, ch);
      canvasCtx.clip();
      canvasCtx.drawImage(state.dewarpedBmp, 0, 0, cw, ch);
      canvasCtx.restore();

      // Divider handle
      canvasCtx.save();
      canvasCtx.strokeStyle = accent;
      canvasCtx.lineWidth = 3;
      canvasCtx.beginPath();
      canvasCtx.moveTo(splitX, 0);
      canvasCtx.lineTo(splitX, ch);
      canvasCtx.stroke();

      // Label pills on wipe
      canvasCtx.font = "600 12px system-ui, sans-serif";
      const drawTag = (text, x, alignRight = false) => {
        const padX = 8;
        const tw = canvasCtx.measureText(text).width + padX * 2;
        const rx = alignRight ? Math.max(8, x - tw) : Math.min(cw - tw - 8, x);
        canvasCtx.fillStyle = "rgb(25 24 22 / 0.78)";
        canvasCtx.fillRect(rx, 10, tw, 24);
        canvasCtx.fillStyle = "rgb(255 255 255)";
        canvasCtx.fillText(text, rx + padX, 26);
      };
      if (splitX > 90) drawTag("UVDoc Flattened", 10, false);
      if (cw - splitX > 90) drawTag("Original Curled", cw - 10, true);

      // Center grab knob
      canvasCtx.fillStyle = accent;
      canvasCtx.beginPath();
      canvasCtx.arc(splitX, ch / 2, 13, 0, Math.PI * 2);
      canvasCtx.fill();
      canvasCtx.strokeStyle = raised;
      canvasCtx.lineWidth = 2;
      canvasCtx.stroke();
      canvasCtx.restore();
      syncCanvasFallback();
      return;
    }

    canvasCtx.drawImage(baseBmp, 0, 0, cw, ch);

    if (state.viewMode === "heatmap" && state.heatCanvas) {
      canvasCtx.save();
      canvasCtx.globalAlpha = 0.65;
      canvasCtx.drawImage(state.heatCanvas, 0, 0, cw, ch);
      canvasCtx.restore();
    }

    if (state.viewMode === "boxes" || state.viewMode === "heatmap") {
      state.lines.forEach((box, idx) => {
        const rx = box.x * cw;
        const ry = box.y * ch;
        const rw = box.w * cw;
        const rh = box.h * ch;
        const isSel = box.id === state.selectedLineId;
        const hasFixes = state.proofFixes.some(
          (fx) => fx.lineId === box.id && state.proofDecisions[fx.id] !== "accept" && state.proofDecisions[fx.id] !== "keep",
        );

        canvasCtx.save();
        const strokeColor = isSel ? accent : hasFixes ? warn : box.text ? good : accent;
        canvasCtx.fillStyle = isSel
          ? "rgb(63 53 232 / 0.16)"
          : hasFixes
            ? "rgb(138 90 0 / 0.1)"
            : "rgb(21 108 50 / 0.08)";
        canvasCtx.fillRect(rx, ry, rw, rh);

        canvasCtx.strokeStyle = strokeColor;
        canvasCtx.lineWidth = isSel ? 2.6 : 1.7;
        canvasCtx.strokeRect(rx, ry, rw, rh);

        // Number badge at top-left
        const badgeText = `#${idx + 1}`;
        canvasCtx.font = "700 11px ui-monospace, monospace";
        const bw = canvasCtx.measureText(badgeText).width + 10;
        const bh = 18;
        const by = ry >= bh + 2 ? ry - bh : ry;
        canvasCtx.fillStyle = strokeColor;
        canvasCtx.fillRect(rx, by, bw, bh);
        canvasCtx.fillStyle = "rgb(255 255 255)";
        canvasCtx.fillText(badgeText, rx + 5, by + 13);

        // Draw 8 resize handles on selected box
        if (isSel && state.viewMode === "boxes") {
          const hs = 8;
          const pts = [
            [rx, ry],
            [rx + rw, ry],
            [rx, ry + rh],
            [rx + rw, ry + rh],
            [rx + rw / 2, ry],
            [rx + rw / 2, ry + rh],
            [rx, ry + rh / 2],
            [rx + rw, ry + rh / 2],
          ];
          for (const [hx, hy] of pts) {
            canvasCtx.fillStyle = raised;
            canvasCtx.fillRect(hx - hs / 2, hy - hs / 2, hs, hs);
            canvasCtx.strokeStyle = accent;
            canvasCtx.lineWidth = 1.8;
            canvasCtx.strokeRect(hx - hs / 2, hy - hs / 2, hs, hs);
          }
        }
        canvasCtx.restore();
      });

      // Live draft box while drawing a new box
      if (dragState && dragState.kind === "draw") {
        const x0 = Math.min(dragState.startX, dragState.curX) * cw;
        const y0 = Math.min(dragState.startY, dragState.curY) * ch;
        const w = Math.abs(dragState.curX - dragState.startX) * cw;
        const h = Math.abs(dragState.curY - dragState.startY) * ch;
        canvasCtx.save();
        canvasCtx.fillStyle = "rgb(63 53 232 / 0.14)";
        canvasCtx.fillRect(x0, y0, w, h);
        canvasCtx.strokeStyle = accent;
        canvasCtx.lineWidth = 2.2;
        canvasCtx.strokeRect(x0, y0, w, h);
        canvasCtx.restore();
      }
    }

    syncCanvasFallback();
  }

  function buildHeatmapCanvas(heat, mapW, mapH) {
    const c = document.createElement("canvas");
    c.width = mapW;
    c.height = mapH;
    const ctx = c.getContext("2d");
    const img = ctx.createImageData(mapW, mapH);
    const d = img.data;
    for (let i = 0; i < heat.length; i++) {
      const v = heat[i];
      d[i * 4] = 63;
      d[i * 4 + 1] = 53;
      d[i * 4 + 2] = 232;
      d[i * 4 + 3] = v > 20 ? Math.min(230, v) : 0;
    }
    ctx.putImageData(img, 0, 0);
    return c;
  }

  // ── Crop Helper for TrOCR Single-Line Reading (Adaptive Paper Whitening + Tight Ink Bounds) ──

  function cropLineToDataUrl(bmp, box) {
    const rect = computeCropRect(box, bmp.width, bmp.height, { padXRatio: 0.03, padYRatio: 0.22 });
    const raw = document.createElement("canvas");
    raw.width = rect.sw;
    raw.height = rect.sh;
    const rctx = raw.getContext("2d", { willReadFrequently: true });
    rctx.drawImage(bmp, rect.sx, rect.sy, rect.sw, rect.sh, 0, 0, rect.sw, rect.sh);

    const imgData = rctx.getImageData(0, 0, rect.sw, rect.sh);
    const d = imgData.data;
    const N = rect.sw * rect.sh;
    const hist = new Uint32Array(256);
    const luma = new Uint8Array(N);

    for (let i = 0; i < N; i++) {
      const y = Math.round(0.299 * d[i * 4] + 0.587 * d[i * 4 + 1] + 0.114 * d[i * 4 + 2]);
      luma[i] = y;
      hist[y] += 1;
    }

    // Find 80th-percentile background paper brightness and 5th-percentile ink brightness
    let acc = 0;
    let bgVal = 235;
    let inkVal = 40;
    let gotInk = false;
    for (let v = 0; v < 256; v++) {
      acc += hist[v];
      if (!gotInk && acc >= N * 0.03) {
        inkVal = v;
        gotInk = true;
      }
      if (acc >= N * 0.78) {
        bgVal = v;
        break;
      }
    }

    // Contrast-stretch onto clean IAM-style white paper + dark grayscale ink, and detect tight ink bounds
    const whiteCut = Math.max(inkVal + 36, Math.round(bgVal * 0.88));
    const darkCut = Math.max(0, inkVal - 8);
    const span = Math.max(24, whiteCut - darkCut);

    let minX = rect.sw;
    let maxX = 0;
    let minY = rect.sh;
    let maxY = 0;
    let inkPixels = 0;

    for (let py = 0; py < rect.sh; py++) {
      for (let px = 0; px < rect.sw; px++) {
        const idx = py * rect.sw + px;
        const norm = clamp((luma[idx] - darkCut) / span, 0, 1);
        // Gentle S-curve keeps anti-aliased strokes smooth while pushing faint paper/rules to pure white
        const outV = norm >= 0.86 ? 255 : Math.round(Math.pow(norm, 0.92) * 255);
        d[idx * 4] = outV;
        d[idx * 4 + 1] = outV;
        d[idx * 4 + 2] = outV;
        d[idx * 4 + 3] = 255;
        if (outV < 190) {
          inkPixels += 1;
          if (px < minX) minX = px;
          if (px > maxX) maxX = px;
          if (py < minY) minY = py;
          if (py > maxY) maxY = py;
        }
      }
    }
    rctx.putImageData(imgData, 0, 0);

    // Tighten around actual ink bounds (drops wide empty left/right margins that squash TrOCR's 384px ViT)
    const hasTight = inkPixels > 20 && maxX > minX + 8 && maxY > minY + 4;
    const tx = hasTight ? Math.max(0, minX - 6) : 0;
    const ty = hasTight ? Math.max(0, minY - 4) : 0;
    const tw = hasTight ? Math.min(rect.sw - tx, maxX - minX + 12) : rect.sw;
    const th = hasTight ? Math.min(rect.sh - ty, maxY - minY + 8) : rect.sh;

    // Upscale line cleanly to IAM-like ~84px height with crisp white margins
    const targetH = clamp(Math.round(th * 2.2), 68, 128);
    const scale = targetH / Math.max(1, th);
    const targetW = clamp(Math.round(tw * scale), 96, 1024);
    const padX = 18;
    const padY = 14;

    const c = document.createElement("canvas");
    c.width = targetW + padX * 2;
    c.height = targetH + padY * 2;
    const ctx = c.getContext("2d");
    ctx.fillStyle = "rgb(255 255 255)";
    ctx.fillRect(0, 0, c.width, c.height);
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(raw, tx, ty, tw, th, padX, padY, targetW, targetH);
    return c.toDataURL("image/png");
  }

  // ── CSS Custom Highlight API + Click-to-Accept Proof Popover ───────────────

  function clearCustomHighlights() {
    if (typeof CSS !== "undefined" && CSS.highlights) {
      CSS.highlights.delete("ink-proof-typo");
      CSS.highlights.delete("ink-proof-active");
    }
  }

  function applyCustomHighlights() {
    clearCustomHighlights();
    if (state.transcriptMode !== "proof") return;
    if (typeof CSS === "undefined" || !CSS.highlights || typeof Highlight !== "function") return;
    if (state.proofFixes.length === 0) return;

    const lineNodes = proofSheet.querySelectorAll("[data-line-id]");
    const pendingRanges = [];
    const activeRanges = [];

    for (const p of lineNodes) {
      const lineId = p.dataset.lineId;
      const lineFixes = state.proofFixes.filter((fx) => fx.lineId === lineId);
      if (lineFixes.length === 0) continue;

      const walker = dom.createTreeWalker(p, NodeFilter.SHOW_TEXT);
      const textNode = walker.nextNode();
      if (!textNode) continue;
      const content = textNode.textContent || "";

      for (const fx of lineFixes) {
        const decision = state.proofDecisions[fx.id] || "pending";
        if (decision === "keep" || decision === "accept") continue;
        const start = clamp(fx.localFrom, 0, content.length);
        const end = clamp(fx.localTo, start, content.length);
        if (end <= start) continue;
        const range = new Range();
        range.setStart(textNode, start);
        range.setEnd(textNode, end);
        pendingRanges.push(range);
        if (fx.id === state.activeFixId) activeRanges.push(range);
      }
    }

    if (pendingRanges.length > 0) {
      const typoHl = new Highlight(...pendingRanges);
      typoHl.priority = 0;
      CSS.highlights.set("ink-proof-typo", typoHl);
    }
    if (activeRanges.length > 0) {
      const activeHl = new Highlight(...activeRanges);
      activeHl.priority = 1;
      CSS.highlights.set("ink-proof-active", activeHl);
    }
  }

  function openProofPopoverForFix(fixId, anchorRect = null) {
    const fx = state.proofFixes.find((item) => item.id === fixId);
    if (!fx) return;
    state.activeFixId = fx.id;
    if (fx.lineId) {
      state.selectedLineId = fx.lineId;
      scheduleCanvasDraw();
    }

    proofPopOriginal.textContent = fx.original;
    proofPopReplacement.textContent = fx.replacement;
    const marginStr = Number.isFinite(fx.margin)
      ? `GRU margin ${fx.margin >= 0 ? "+" : ""}${fx.margin.toFixed(2)}`
      : "lexicon rule";
    const confStr = Number.isFinite(fx.confidence) ? `${Math.round(fx.confidence * 100)}% conf` : "";
    proofPopMeta.textContent = `${fx.kind === "context" ? "Contextual word swap" : "Spelling match"} · ${marginStr}${confStr ? ` · ${confStr}` : ""}`;

    const decision = state.proofDecisions[fx.id] || "pending";
    proofPopAcceptBtn.textContent = decision === "accept" ? "Accepted ✓" : `Accept "${fx.replacement}"`;
    proofPopKeepBtn.textContent = decision === "keep" ? "Kept Original" : `Keep "${fx.original}"`;

    if (anchorRect) {
      const left = clamp(Math.round(anchorRect.left), 12, Math.max(12, globalThis.innerWidth - 348));
      const top = clamp(Math.round(anchorRect.bottom + 8), 12, Math.max(12, globalThis.innerHeight - 190));
      proofPopover.style.insetInlineStart = `${left}px`;
      proofPopover.style.insetBlockStart = `${top}px`;
    } else {
      proofPopover.style.insetInlineStart = "";
      proofPopover.style.insetBlockStart = "";
    }

    if (typeof proofPopover.showPopover === "function") {
      try {
        if (!proofPopover.matches(":popover-open")) proofPopover.showPopover();
      } catch {
        proofPopover.removeAttribute("hidden");
      }
    } else {
      proofPopover.removeAttribute("hidden");
    }
    applyCustomHighlights();
  }

  function closeProofPopover() {
    if (typeof proofPopover.hidePopover === "function") {
      try {
        if (proofPopover.matches(":popover-open")) proofPopover.hidePopover();
      } catch {
        proofPopover.setAttribute("hidden", "");
      }
    } else {
      proofPopover.setAttribute("hidden", "");
    }
  }

  // ── UI Rendering (Line Cards, Proof Sheet, Presets, Saved OPFS Shelf) ──────

  function renderPlateButtons() {
    plateStrip.replaceChildren();
    for (const plate of NOTEBOOK_PLATES) {
      const btn = dom.createElement("button");
      btn.type = "button";
      btn.className = "in-plate-btn";
      btn.dataset.plateId = plate.id;
      btn.setAttribute("aria-pressed", plate.id === state.plateId ? "true" : "false");

      const title = dom.createElement("strong");
      title.textContent = plate.title;
      const kicker = dom.createElement("span");
      kicker.textContent = plate.kicker;

      btn.append(title, kicker);
      btn.addEventListener("click", () => {
        void loadBundledPlate(plate.id);
      });
      plateStrip.append(btn);
    }
  }

  function renderLineCards() {
    lineCardsList.replaceChildren();
    if (state.lines.length === 0) {
      const empty = dom.createElement("li");
      empty.className = "in-line-empty";
      empty.textContent =
        "Click Digitize Page to flatten curl with UVDoc, detect lines with DBNet, and transcribe each handwritten line with TrOCR — or switch to Draw Box to box any line manually.";
      lineCardsList.append(empty);
      return;
    }

    state.lines.forEach((line, idx) => {
      const li = dom.createElement("li");
      li.className = "in-line-card";
      li.dataset.lineId = line.id;
      li.dataset.selected = line.id === state.selectedLineId ? "true" : "false";

      const head = dom.createElement("div");
      head.className = "in-line-head";

      const badge = dom.createElement("span");
      badge.className = "in-line-badge";
      badge.textContent = `Line #${idx + 1} · ${line.source === "manual" ? "Manual Box" : `DBNet ${Math.round((line.score || 0) * 100)}%`}`;

      const meta = dom.createElement("span");
      meta.className = "in-line-meta";
      meta.textContent = line.ocrMs
        ? `${line.tokens || 0} tok · ${line.ocrMs} ms`
        : line.needsReread
          ? "Box edited — click Re-read"
          : "Pending OCR";
      head.append(badge, meta);

      const input = dom.createElement("input");
      input.type = "text";
      input.className = "in-line-input";
      input.value = line.text || "";
      input.placeholder = "Awaiting TrOCR handwriting read…";
      input.setAttribute("aria-label", `Transcribed text for line ${idx + 1}`);
      input.addEventListener("focus", () => {
        selectLine(line.id, { scrollCard: false });
      });
      input.addEventListener("input", () => {
        line.text = input.value;
        line.edited = true;
        state.proofFixes = [];
        state.proofDecisions = {};
        syncTranscriptSummary();
      });

      const controls = dom.createElement("div");
      controls.className = "in-line-controls";
      controls.setAttribute("role", "group");
      controls.setAttribute("aria-label", `Actions for line ${idx + 1}`);

      const upBtn = dom.createElement("button");
      upBtn.type = "button";
      upBtn.className = "secondary in-line-btn";
      upBtn.textContent = "↑";
      upBtn.disabled = idx === 0 || state.running;
      upBtn.setAttribute("aria-label", `Move line ${idx + 1} up`);
      upBtn.addEventListener("click", () => {
        state.lines = reorderLines(state.lines, idx, idx - 1);
        invalidateProof();
        refreshAllUi();
      });

      const downBtn = dom.createElement("button");
      downBtn.type = "button";
      downBtn.className = "secondary in-line-btn";
      downBtn.textContent = "↓";
      downBtn.disabled = idx === state.lines.length - 1 || state.running;
      downBtn.setAttribute("aria-label", `Move line ${idx + 1} down`);
      downBtn.addEventListener("click", () => {
        state.lines = reorderLines(state.lines, idx, idx + 1);
        invalidateProof();
        refreshAllUi();
      });

      const readBtn = dom.createElement("button");
      readBtn.type = "button";
      readBtn.className = "secondary in-line-btn";
      readBtn.textContent = "Re-read";
      readBtn.disabled = state.running || !activeBitmap();
      readBtn.setAttribute("aria-label", `Run TrOCR handwriting recognition on line ${idx + 1}`);
      readBtn.addEventListener("click", () => {
        selectLine(line.id, { scrollCard: false });
        void runSingleLineOcr(line.id);
      });

      const delBtn = dom.createElement("button");
      delBtn.type = "button";
      delBtn.className = "secondary in-line-btn";
      delBtn.textContent = "Delete";
      delBtn.disabled = state.running;
      delBtn.setAttribute("aria-label", `Delete line box ${idx + 1}`);
      delBtn.addEventListener("click", () => {
        deleteLineBox(line.id);
      });

      controls.append(upBtn, downBtn, readBtn, delBtn);
      li.addEventListener("click", (ev) => {
        if (ev.target.closest("button, input")) return;
        selectLine(line.id, { scrollCard: false });
      });
      li.append(head, input, controls);
      lineCardsList.append(li);
    });
  }

  function renderProofSheet() {
    proofSheet.replaceChildren();
    fixChips.replaceChildren();

    const useNativeHighlights =
      typeof CSS !== "undefined" && Boolean(CSS.highlights) && typeof Highlight === "function";

    if (state.lines.length === 0) {
      const p = dom.createElement("p");
      p.className = "muted";
      p.textContent = "Digitize a notebook page first to inspect the proofed transcript and run TinyFix.";
      proofSheet.append(p);
      clearCustomHighlights();
      return;
    }

    state.lines.forEach((line, idx) => {
      const p = dom.createElement("p");
      p.className = "in-proof-line";
      p.dataset.lineId = line.id;
      p.dataset.selected = line.id === state.selectedLineId ? "true" : "false";
      p.style.margin = "0 0 0.25rem";

      const rawText = String(line.text || "").trim() || `(Line #${idx + 1} unread)`;
      const lineFixes = state.proofFixes
        .filter((fx) => fx.lineId === line.id)
        .sort((a, b) => a.localFrom - b.localFrom);

      const hasAccepted = lineFixes.some((fx) => state.proofDecisions[fx.id] === "accept");

      if (useNativeHighlights && !hasAccepted) {
        // Pure text node -> styled non-destructively via CSS.highlights (TreeWalker + Range)!
        p.textContent = rawText;
      } else if (lineFixes.length === 0) {
        p.textContent = rawText;
      } else {
        let cursor = 0;
        for (const fx of lineFixes) {
          const decision = state.proofDecisions[fx.id] || "pending";
          if (fx.localFrom > cursor) {
            p.append(dom.createTextNode(rawText.slice(cursor, fx.localFrom)));
          }
          const mark = dom.createElement("mark");
          mark.className = "in-proof-mark";
          mark.dataset.fixId = fx.id;
          mark.dataset.decision = decision;
          mark.textContent = decision === "accept" ? fx.replacement : rawText.slice(fx.localFrom, fx.localTo);
          p.append(mark);
          cursor = fx.localTo;
        }
        if (cursor < rawText.length) p.append(dom.createTextNode(rawText.slice(cursor)));
      }

      proofSheet.append(p);
    });

    // Accessible >=44px proof action chips for every flagged fix
    for (const fx of state.proofFixes) {
      const decision = state.proofDecisions[fx.id] || "pending";
      const chip = dom.createElement("button");
      chip.type = "button";
      chip.className = "in-fix-chip";
      chip.dataset.fixId = fx.id;
      chip.dataset.decision = decision;
      const marginBadge = Number.isFinite(fx.margin)
        ? ` (${fx.margin >= 0 ? "+" : ""}${fx.margin.toFixed(1)})`
        : "";
      chip.textContent =
        decision === "accept"
          ? `✓ ${fx.replacement}`
          : decision === "keep"
            ? `Kept: ${fx.original}`
            : `${fx.original} → ${fx.replacement}${marginBadge}`;
      chip.setAttribute(
        "aria-label",
        `Inspect TinyFix suggestion: replace ${fx.original} with ${fx.replacement}`,
      );
      chip.addEventListener("click", () => {
        openProofPopoverForFix(fx.id, chip.getBoundingClientRect());
      });
      fixChips.append(chip);
    }

    applyCustomHighlights();
  }

  function renderSavedShelf() {
    savedList.replaceChildren();
    shelfMeta.textContent = `${state.savedNotebooks.length} saved · ${notebookStore.backend.toUpperCase()}`;

    if (state.savedNotebooks.length === 0) {
      const empty = dom.createElement("li");
      empty.className = "in-line-empty";
      empty.textContent = "Save any digitized notebook page locally in OPFS — persists offline across reloads.";
      savedList.append(empty);
      return;
    }

    for (const item of state.savedNotebooks) {
      const li = dom.createElement("li");
      li.className = "in-saved-item";

      const info = dom.createElement("div");
      info.className = "in-saved-info";
      const strong = dom.createElement("strong");
      strong.textContent = item.title;
      const sub = dom.createElement("span");
      const day = (item.savedAt || "").slice(0, 16).replace("T", " ");
      sub.textContent = `${item.lines.length} lines · ${day}`;
      info.append(strong, sub);

      const btns = dom.createElement("div");
      btns.className = "in-saved-btns";

      const openBtn = dom.createElement("button");
      openBtn.type = "button";
      openBtn.className = "secondary in-line-btn";
      openBtn.textContent = "Open";
      openBtn.setAttribute("aria-label", `Open saved notebook ${item.title}`);
      openBtn.addEventListener("click", () => {
        void openSavedNotebook(item);
      });

      const delBtn = dom.createElement("button");
      delBtn.type = "button";
      delBtn.className = "secondary in-line-btn";
      delBtn.textContent = "Remove";
      delBtn.setAttribute("aria-label", `Remove saved notebook ${item.title}`);
      delBtn.addEventListener("click", async () => {
        await notebookStore.remove(item.id);
        state.savedNotebooks = await notebookStore.list();
        renderSavedShelf();
        setStatus(`Removed "${item.title}" from local ${notebookStore.backend.toUpperCase()} shelf.`);
      });

      btns.append(openBtn, delBtn);
      li.append(info, btns);
      savedList.append(li);
    }
  }

  function syncTranscriptSummary() {
    const cleanText = buildPlainTextExport(state.lines, state.proofFixes, state.proofDecisions);
    const words = countWords(cleanText);
    const fixNote = state.proofFixes.length > 0 ? ` · ${state.proofFixes.length} proof marks` : "";
    transcriptMeta.textContent = `${state.lines.length} lines · ${words} words${fixNote}`;
  }

  function syncControls() {
    // Primary CTA reflects honest cold vs warm state
    if (state.running) {
      digitizeBtn.disabled = true;
      digitizeBtn.textContent = "Digitizing Page…";
    } else if (corePackReady()) {
      digitizeBtn.disabled = !state.sourceBmp;
      digitizeBtn.textContent = "Digitize Page";
    } else {
      digitizeBtn.disabled = !state.sourceBmp;
      digitizeBtn.textContent = `Download & Digitize (~${CORE_PACK_SIZE_MB.toFixed(1)} MB)`;
    }

    // View mode buttons
    for (const btn of viewModeGroup.querySelectorAll("[data-view]")) {
      const v = btn.dataset.view;
      btn.setAttribute("aria-pressed", v === state.viewMode ? "true" : "false");
      if (v === "wipe") btn.disabled = !(state.sourceBmp && state.dewarpedBmp);
      if (v === "heatmap") btn.disabled = !state.heatCanvas;
    }

    splitControlBar.hidden = state.viewMode !== "wipe";
    splitRange.value = String(state.splitPct);
    splitOutput.textContent = `${state.splitPct}%`;
    splitRange.setAttribute("aria-valuetext", `${state.splitPct}% flattened`);

    toolSelectBtn.setAttribute("aria-pressed", state.toolMode === "select" ? "true" : "false");
    toolDrawBtn.setAttribute("aria-pressed", state.toolMode === "draw" ? "true" : "false");
    skipDewarpBtn.setAttribute("aria-checked", state.skipDewarp ? "true" : "false");
    skipDewarpBtn.textContent = state.skipDewarp ? "Dewarp: Off" : "Dewarp: On";

    const hasSel = Boolean(state.selectedLineId && state.lines.some((b) => b.id === state.selectedLineId));
    sortOrderBtn.disabled = state.running || state.lines.length < 2;
    mergeLinesBtn.disabled = state.running || state.lines.length < 2;
    deleteBoxBtn.disabled = state.running || !hasSel;
    rereadLineBtn.disabled = state.running || !hasSel || !activeBitmap();

    // Transcript view toggle
    for (const btn of transcriptModeGroup.querySelectorAll("[data-tmode]")) {
      btn.setAttribute("aria-pressed", btn.dataset.tmode === state.transcriptMode ? "true" : "false");
    }
    lineCardsList.hidden = state.transcriptMode !== "cards";
    proofSheetWrap.hidden = state.transcriptMode !== "proof";

    // TinyFix controls
    const hasText = state.lines.some((l) => String(l.text || "").trim().length > 0);
    proofBtn.disabled = state.running || !hasText;
    proofBtn.textContent = state.ready.tinyfix
      ? "Proofread with TinyFix"
      : `Proofread (+${TINYFIX_SIZE_MB.toFixed(2)} MB TinyFix)`;
    for (const btn of tinyfixModeGroup.querySelectorAll("[data-tf-mode]")) {
      btn.setAttribute("aria-pressed", btn.dataset.tfMode === state.tinyfixMode ? "true" : "false");
    }
    acceptAllFixesBtn.disabled = state.proofFixes.length === 0;
    revertFixesBtn.disabled = Object.keys(state.proofDecisions).length === 0;

    // Plate selection buttons
    for (const btn of plateStrip.querySelectorAll("[data-plate-id]")) {
      btn.setAttribute("aria-pressed", btn.dataset.plateId === state.plateId ? "true" : "false");
    }

    // Export buttons
    const hasBitmap = Boolean(activeBitmap());
    exportPngBtn.disabled = !hasBitmap;
    exportWebpBtn.disabled = !hasBitmap;
    saveNotebookBtn.disabled = state.running || (!hasBitmap && state.lines.length === 0);

    // Stage readout strip
    const bmp = activeBitmap();
    stageReadoutLeft.textContent = bmp
      ? `${bmp.width}×${bmp.height} px · ${state.dewarpedBmp ? "UVDoc Flattened" : "Source Curled"}`
      : "No page loaded";
    stageReadoutRight.textContent =
      state.viewMode === "wipe"
        ? "Drag canvas or slider to compare curl vs. flattened"
        : state.toolMode === "draw"
          ? "Drag on canvas to add a new handwritten line box"
          : "Click box to select · drag edges to resize · Arrow keys cycle";

    plateCredit.textContent = state.attribution || "";
    syncTranscriptSummary();
    updateDiagnosticsUi();
  }

  function refreshAllUi() {
    renderLineCards();
    renderProofSheet();
    syncControls();
    scheduleCanvasDraw();
  }

  function invalidateProof() {
    state.proofFixes = [];
    state.proofDecisions = {};
    state.activeFixId = null;
    closeProofPopover();
    clearCustomHighlights();
  }

  function selectLine(lineId, { scrollCard = true } = {}) {
    state.selectedLineId = lineId;
    for (const card of lineCardsList.querySelectorAll(".in-line-card")) {
      const sel = card.dataset.lineId === lineId;
      card.dataset.selected = sel ? "true" : "false";
      if (sel && scrollCard) card.scrollIntoView({ block: "nearest", behavior: "smooth" });
    }
    for (const p of proofSheet.querySelectorAll(".in-proof-line")) {
      p.dataset.selected = p.dataset.lineId === lineId ? "true" : "false";
    }
    syncControls();
    scheduleCanvasDraw();
  }

  function deleteLineBox(lineId) {
    state.lines = state.lines.filter((b) => b.id !== lineId);
    if (state.selectedLineId === lineId) {
      state.selectedLineId = state.lines[0]?.id || null;
    }
    invalidateProof();
    refreshAllUi();
    setStatus("Deleted line box. Transcript updated.");
  }

  // ── Loading Notebook Plates & User Images ──────────────────────────────────

  function replaceSourceBitmap(bmp, { plateId, title, attribution, skipDewarp = false }) {
    if (state.sourceBmp && state.sourceBmp !== bmp) state.sourceBmp.close?.();
    if (state.dewarpedBmp) {
      state.dewarpedBmp.close?.();
      state.dewarpedBmp = null;
    }
    state.sourceBmp = bmp;
    state.heatCanvas = null;
    state.plateId = plateId;
    state.title = title;
    state.attribution = attribution;
    state.skipDewarp = skipDewarp;
    state.viewMode = "boxes";
    state.lines = [];
    state.selectedLineId = null;
    state.diagnostics.dewarpMs = null;
    state.diagnostics.correction = null;
    state.diagnostics.detMs = null;
    state.diagnostics.ocrTotalMs = null;
    state.diagnostics.ocrTokens = 0;
    state.diagnostics.tinyfixMs = null;
    invalidateProof();

    notebookTitleInput.value = title;
    setStageState("dewarp", "idle", skipDewarp ? "Skipped" : "Pending");
    setStageState("det", "idle", "Pending");
    setStageState("ocr", "idle", "Pending");
    setStageState("proof", "idle", "Optional");
    refreshAllUi();
  }

  async function loadBundledPlate(plateId) {
    const plate = getNotebookPlate(plateId);
    try {
      setStatus(`Preparing "${plate.title}"…`);
      let bmp;
      if (plate.kind === "procedural") {
        bmp = await renderProceduralNotebookPlate(plate);
      } else {
        const res = await fetch(plate.src);
        if (!res.ok) throw new Error(`HTTP ${res.status} loading sample notebook`);
        bmp = await createImageBitmap(await res.blob());
      }
      replaceSourceBitmap(bmp, {
        plateId: plate.id,
        title: plate.title,
        attribution: plate.attribution,
        skipDewarp: false,
      });
      setStatus(
        corePackReady()
          ? `Loaded "${plate.title}". Click Digitize Page to flatten curl, detect lines, and read handwriting locally.`
          : `Loaded "${plate.title}". Click Download & Digitize (~${CORE_PACK_SIZE_MB.toFixed(1)} MB) to run UVDoc, DBNet, and TrOCR locally.`,
      );
    } catch (err) {
      setStatus(`Could not load "${plate.title}": ${String(err?.message || err)}`, "err");
    }
  }

  async function loadUploadedImageBlob(blob, filename = "Uploaded Notebook") {
    if (!blob) return;
    if (blob.size > MAX_IMAGE_UPLOAD_BYTES) {
      setStatus(
        `"${filename}" exceeds the ${Math.round(MAX_IMAGE_UPLOAD_BYTES / (1024 * 1024))} MB local photo limit.`,
        "err",
      );
      return;
    }
    if (blob.type && !blob.type.startsWith("image/")) {
      setStatus(`"${filename}" is not a supported image file (${blob.type}).`, "err");
      return;
    }
    try {
      const bmp = await createImageBitmap(blob);
      replaceSourceBitmap(bmp, {
        plateId: "custom-upload",
        title: filename.replace(/\.[^.]+$/, "") || "Uploaded Notebook",
        attribution: `Local device image "${filename}" — processed 100% on-device with zero upload.`,
        skipDewarp: false,
      });
      setStatus(`Loaded local image "${filename}" (${bmp.width}×${bmp.height} px). Ready to digitize locally.`, "ok");
    } catch (err) {
      setStatus(`Could not decode "${filename}": ${String(err?.message || err)}`, "err");
    }
  }

  // ── 4-Stage Off-Main-Thread Inference Pipeline ─────────────────────────────

  async function ensureCoreModelsLoaded() {
    if (corePackReady()) return true;
    setStatus(`Downloading core CPU WASM engine (~${CORE_PACK_SIZE_MB.toFixed(1)} MB across UVDoc + DBNet + TrOCR)…`);
    setProgress(5, true);

    if (studioPack && typeof studioPack.triggerPrimaryAction === "function") {
      await studioPack.triggerPrimaryAction();
    } else {
      await Promise.all([
        uvdocLoader?.load?.(),
        detLoader?.load?.(),
        trocrLoader?.load?.(),
      ]);
    }
    return corePackReady();
  }

  async function runFullDigitizePipeline() {
    if (state.running || !state.sourceBmp) return;

    state.running = true;
    state.runAbort?.abort();
    state.runAbort = new AbortController();
    const { signal } = state.runAbort;
    invalidateProof();
    syncControls();

    try {
      const ok = await ensureCoreModelsLoaded();
      if (!ok) {
        throw new Error("One or more core models did not finish loading — inspect Local AI Engine below.");
      }

      // Stage 1 — UVDoc Curled-Page Dewarp
      let workBmp = state.sourceBmp;
      if (!state.skipDewarp) {
        setStageState("dewarp", "running", "Flattening…");
        setStatus("Stage 1/3 — Flattening curled page geometry with UVDoc (WASM)…");
        setProgress(18, true);

        const inputClone = await createImageBitmap(state.sourceBmp);
        const dewarpRes = await uvdocClient.run(
          "dewarp",
          { bitmap: inputClone, maxSide: 640 },
          { transfer: [inputClone], signal },
        );
        if (state.dewarpedBmp) state.dewarpedBmp.close?.();
        state.dewarpedBmp = dewarpRes.flatBmp;
        state.diagnostics.dewarpMs = dewarpRes.ms;
        state.diagnostics.correction = dewarpRes.correction;
        state.diagnostics.nanCount += dewarpRes.nanCount || 0;
        if (dewarpRes.storageSource) state.diagnostics.storageSource = dewarpRes.storageSource;
        workBmp = state.dewarpedBmp;
        setStageState("dewarp", "done", `${dewarpRes.ms} ms · RMS ${dewarpRes.correction.toFixed(2)}`);
        scheduleCanvasDraw();
      } else {
        if (state.dewarpedBmp) {
          state.dewarpedBmp.close?.();
          state.dewarpedBmp = null;
        }
        setStageState("dewarp", "done", "Skipped");
      }

      await yieldToMain();

      // Stage 2 — DBNet Handwritten Line Detection
      setStageState("det", "running", "Detecting…");
      setStatus("Stage 2/3 — Detecting handwritten text regions with DBNet (WASM)…");
      setProgress(42, true);

      const detClone = await createImageBitmap(workBmp);
      const detRes = await detClient.run(
        "detect",
        { bitmap: detClone, limit: 736, thresh: 0.28, boxThresh: 0.42 },
        { transfer: [detClone], signal },
      );

      state.heatCanvas = buildHeatmapCanvas(detRes.heat, detRes.mapW, detRes.mapH);
      const rawBoxes = normalizeDbnetRegions(detRes.regions, detRes.imgW, detRes.imgH);
      const merged = mergeLineFragments(rawBoxes);
      state.lines = merged.slice(0, 18); // Cap extreme dense photos for snappy CPU WASM loop; user can box more
      state.selectedLineId = state.lines[0]?.id || null;
      state.diagnostics.detMs = detRes.ms;
      state.diagnostics.nanCount += detRes.nanCount || 0;
      setStageState("det", "done", `${state.lines.length} lines · ${detRes.ms} ms`);
      refreshAllUi();

      if (state.lines.length === 0) {
        setStageState("ocr", "done", "0 lines");
        setProgress(100, false);
        setStatus(
          "UVDoc finished, but DBNet found no clear text boxes. Switch to Draw Box to outline handwritten lines manually.",
        );
        return;
      }

      await yieldToMain();

      // Stage 3 — Per-line TrOCR Handwritten Recognition
      setStageState("ocr", "running", `0/${state.lines.length} lines`);
      let totalOcrMs = 0;
      let totalTokens = 0;

      for (let i = 0; i < state.lines.length; i++) {
        if (signal.aborted) break;
        const line = state.lines[i];
        selectLine(line.id, { scrollCard: false });
        setStatus(`Stage 3/3 — Reading handwritten line ${i + 1} of ${state.lines.length} with TrOCR…`);
        setStageState("ocr", "running", `${i + 1}/${state.lines.length}`);
        setProgress(50 + ((i + 0.5) / state.lines.length) * 48, true);

        const cropUrl = cropLineToDataUrl(workBmp, line);
        let streamed = "";
        const ocrRes = await trocrClient.run(
          "recognize",
          { lineId: line.id, imageUrl: cropUrl, maxTokens: 48 },
          {
            signal,
            onProgress: (p) => {
              if (p?.status === "token" && p.token) {
                streamed += p.token;
                const cardInput = lineCardsList.querySelector(
                  `.in-line-card[data-line-id="${line.id}"] .in-line-input`,
                );
                if (cardInput) cardInput.value = streamed.trim();
              }
            },
          },
        );

        line.text = ocrRes.text || "";
        line.tokens = ocrRes.tokens || 0;
        line.ocrMs = ocrRes.ms || 0;
        line.needsReread = false;
        totalOcrMs += line.ocrMs;
        totalTokens += line.tokens;
        state.diagnostics.ocrTotalMs = totalOcrMs;
        state.diagnostics.ocrTokens = totalTokens;

        renderLineCards();
        syncTranscriptSummary();
        updateDiagnosticsUi();
        scheduleCanvasDraw();
        await yieldToMain();
      }

      setStageState("ocr", "done", `${state.lines.length} lines · ${totalOcrMs} ms`);
      setProgress(100, false);
      refreshAllUi();
      setStatus(
        `Digitized ${state.lines.length} handwritten lines locally (${state.diagnostics.dewarpMs ?? 0} ms UVDoc · ${state.diagnostics.detMs} ms DBNet · ${totalOcrMs} ms TrOCR). Drag any box to refine or click Proofread with TinyFix.`,
        "ok",
      );
    } catch (err) {
      if (err?.name !== "AbortError") {
        setStageState("ocr", "error", "Failed");
        setStatus(`Digitization failed: ${String(err?.message || err)}`, "err");
      }
      setProgress(0, false);
    } finally {
      state.running = false;
      syncControls();
    }
  }

  async function runSingleLineOcr(lineId) {
    const line = state.lines.find((b) => b.id === lineId);
    const bmp = activeBitmap();
    if (!line || !bmp || state.running) return;

    state.running = true;
    syncControls();
    try {
      if (!state.ready.trocr) {
        setStatus(`Loading TrOCR handwriting recognizer (~${TROCR_SIZE_MB.toFixed(0)} MB)…`);
        await trocrLoader?.triggerPrimaryAction?.();
        if (!state.ready.trocr) throw new Error("TrOCR model is not ready yet.");
      }

      setStageState("ocr", "running", "Re-reading…");
      setStatus("Re-reading selected line box with TrOCR…");
      const cropUrl = cropLineToDataUrl(bmp, line);
      const res = await trocrClient.run("recognize", { lineId: line.id, imageUrl: cropUrl, maxTokens: 48 });
      line.text = res.text || "";
      line.tokens = res.tokens || 0;
      line.ocrMs = res.ms || 0;
      line.needsReread = false;
      state.diagnostics.ocrTotalMs = state.lines.reduce((s, l) => s + (l.ocrMs || 0), 0);
      state.diagnostics.ocrTokens = state.lines.reduce((s, l) => s + (l.tokens || 0), 0);
      invalidateProof();
      setStageState("ocr", "done", `Updated · ${res.ms} ms`);
      refreshAllUi();
      setStatus(`Re-read line: "${line.text || "(empty)"}" (${res.ms} ms, ${res.tokens} tokens).`, "ok");
    } catch (err) {
      setStatus(`Line OCR failed: ${String(err?.message || err)}`, "err");
    } finally {
      state.running = false;
      syncControls();
    }
  }

  async function runTinyfixProofPass() {
    if (state.running) return;
    const { text, ranges } = joinTranscriptLines(state.lines);
    if (!text.trim()) {
      setStatus("Digitize or enter notebook lines before running TinyFix proofreading.", "err");
      return;
    }

    state.running = true;
    syncControls();
    try {
      if (!state.ready.tinyfix) {
        setStageState("proof", "running", "Downloading…");
        setStatus(`Downloading optional Stage 4 TinyFix contextual proofreader (~${TINYFIX_SIZE_MB.toFixed(2)} MB)…`);
        if (tinyfixLoader && typeof tinyfixLoader.triggerPrimaryAction === "function") {
          await tinyfixLoader.triggerPrimaryAction();
        } else {
          await tinyfixClient.load();
          state.ready.tinyfix = true;
        }
        if (!state.ready.tinyfix) throw new Error("TinyFix did not finish loading.");
      }

      setStageState("proof", "running", "Checking…");
      setStatus("Stage 4 — Checking digitized lines with TinyFix bidirectional GRU…");
      const res = await tinyfixClient.run("check", { text, mode: state.tinyfixMode });
      state.proofFixes = mapFixesToLines(res.fixes || [], ranges);
      state.proofDecisions = {};
      state.diagnostics.tinyfixMs = res.ms;
      state.diagnostics.nanCount += res.nanCount || 0;
      state.transcriptMode = "proof";
      setStageState("proof", "done", `${state.proofFixes.length} marks · ${res.ms} ms`);
      refreshAllUi();
      setStatus(
        state.proofFixes.length > 0
          ? `TinyFix found ${state.proofFixes.length} contextual suggestion${state.proofFixes.length === 1 ? "" : "s"} across ${res.wordsChecked} words (${res.ms} ms, 0 NaN). Click any underlined word or badge to accept.`
          : `TinyFix checked ${res.wordsChecked} words in ${res.ms} ms — no typos or contextual swaps flagged.`,
        "ok",
      );
    } catch (err) {
      setStageState("proof", "error", "Failed");
      setStatus(`TinyFix proof failed: ${String(err?.message || err)}`, "err");
    } finally {
      state.running = false;
      syncControls();
    }
  }

  // ── OPFS Save / Open Notebook ──────────────────────────────────────────────

  async function saveCurrentNotebook() {
    const bmp = activeBitmap();
    let previewDataUrl = null;
    if (bmp) {
      const c = document.createElement("canvas");
      const scale = Math.min(360 / bmp.width, 1);
      c.width = Math.max(1, Math.round(bmp.width * scale));
      c.height = Math.max(1, Math.round(bmp.height * scale));
      c.getContext("2d").drawImage(bmp, 0, 0, c.width, c.height);
      previewDataUrl = c.toDataURL("image/webp", 0.78);
    }
    const cleanTitle = (notebookTitleInput.value || state.title || "Untitled Note").trim().slice(0, 120);
    const id = `note-${Date.now().toString(36)}`;
    const record = {
      id,
      title: cleanTitle,
      plateId: state.plateId,
      savedAt: new Date().toISOString(),
      lines: state.lines.map((l) => ({
        id: l.id,
        x: l.x,
        y: l.y,
        w: l.w,
        h: l.h,
        score: l.score,
        angle: l.angle,
        source: l.source,
        mergedCount: l.mergedCount || 1,
        text: l.text || "",
        tokens: l.tokens || 0,
        ocrMs: l.ocrMs || 0,
        edited: Boolean(l.edited),
      })),
      previewDataUrl,
      diagnostics: { ...state.diagnostics },
    };

    try {
      const { backend } = await notebookStore.save(record);
      state.title = cleanTitle;
      state.savedNotebooks = await notebookStore.list();
      renderSavedShelf();
      setStatus(`Saved "${cleanTitle}" (${record.lines.length} lines) locally to ${backend.toUpperCase()}.`, "ok");
    } catch (err) {
      setStatus(`Could not save notebook locally: ${String(err?.message || err)}`, "err");
    }
  }

  async function openSavedNotebook(record) {
    try {
      if (record.previewDataUrl) {
        const res = await fetch(record.previewDataUrl);
        const bmp = await createImageBitmap(await res.blob());
        replaceSourceBitmap(bmp, {
          plateId: record.plateId || "saved",
          title: record.title,
          attribution: `Restored from local ${notebookStore.backend.toUpperCase()} notebook shelf (${record.savedAt.slice(0, 10)}).`,
          skipDewarp: true,
        });
      }
      state.lines = (record.lines || []).map((l) => ({ ...l }));
      state.selectedLineId = state.lines[0]?.id || null;
      notebookTitleInput.value = record.title;
      refreshAllUi();
      setStatus(`Restored "${record.title}" (${state.lines.length} lines) from local ${notebookStore.backend.toUpperCase()}.`, "ok");
    } catch (err) {
      setStatus(`Could not restore saved notebook: ${String(err?.message || err)}`, "err");
    }
  }

  // ── Real Exports (.md, .txt, .png, .webp, .json, Clipboard) ────────────────

  function triggerDownload(blobOrText, filename, mime) {
    const blob = blobOrText instanceof Blob ? blobOrText : new Blob([blobOrText], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = dom.createElement("a");
    a.href = url;
    a.download = filename;
    dom.body.append(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 4000);
  }

  function safeFileSlug() {
    return (
      (notebookTitleInput.value || state.title || "ink-notes")
        .toLowerCase()
        .replace(/[^a-z0-9]+/g, "-")
        .replace(/^-|-$/g, "")
        .slice(0, 48) || "ink-notes"
    );
  }

  function getExportContent(format = "markdown") {
    const payload = {
      title: notebookTitleInput.value || state.title,
      plateId: state.plateId,
      lines: state.lines,
      fixes: state.proofFixes,
      decisions: state.proofDecisions,
      diagnostics: state.diagnostics,
    };
    if (format === "text") return buildPlainTextExport(state.lines, state.proofFixes, state.proofDecisions);
    if (format === "json") return buildAuditJsonExport(payload);
    return buildMarkdownExport(payload);
  }

  async function exportFlattenedImage(format = "png") {
    const bmp = state.dewarpedBmp || state.sourceBmp;
    if (!bmp) return;
    const c = document.createElement("canvas");
    c.width = bmp.width;
    c.height = bmp.height;
    c.getContext("2d").drawImage(bmp, 0, 0);
    const mime = format === "webp" ? "image/webp" : "image/png";
    const blob = await new Promise((resolve) => c.toBlob(resolve, mime, 0.92));
    if (!blob) {
      setStatus(`Browser could not encode ${format.toUpperCase()} image.`, "err");
      return;
    }
    const fname = `${safeFileSlug()}-flattened.${format}`;
    triggerDownload(blob, fname, mime);
    setStatus(`Downloaded flattened page (${fname}, ${Math.round(blob.size / 1024)} KB).`, "ok");
  }

  function updateExportPreviewModal() {
    exportPreviewPre.textContent = getExportContent(state.exportTab);
    for (const btn of exportPreviewTabs.querySelectorAll("[data-export-tab]")) {
      btn.setAttribute("aria-pressed", btn.dataset.exportTab === state.exportTab ? "true" : "false");
    }
  }

  // ── Canvas Pointer & Keyboard Direct Manipulation ──────────────────────────

  function pointerToNorm(ev) {
    const r = notebookCanvas.getBoundingClientRect();
    return {
      x: clamp((ev.clientX - r.left) / Math.max(1, r.width), 0, 1),
      y: clamp((ev.clientY - r.top) / Math.max(1, r.height), 0, 1),
    };
  }

  notebookCanvas.addEventListener("pointerdown", (ev) => {
    if (!activeBitmap()) return;
    const p = pointerToNorm(ev);
    notebookCanvas.setPointerCapture(ev.pointerId);

    if (state.viewMode === "wipe") {
      dragState = { kind: "wipe" };
      state.splitPct = Math.round(p.x * 100);
      syncControls();
      scheduleCanvasDraw();
      return;
    }

    if (state.viewMode !== "boxes") return;

    if (state.toolMode === "draw" || ev.shiftKey) {
      dragState = { kind: "draw", startX: p.x, startY: p.y, curX: p.x, curY: p.y };
      scheduleCanvasDraw();
      return;
    }

    const hit = hitTestBox(state.lines, p.x, p.y, {
      selectedId: state.selectedLineId,
      handleRadius: 0.032,
    });
    if (hit) {
      selectLine(hit.id, { scrollCard: true });
      const orig = state.lines.find((b) => b.id === hit.id);
      dragState = {
        kind: hit.part === "move" ? "move" : "resize",
        part: hit.part,
        lineId: hit.id,
        startX: p.x,
        startY: p.y,
        origBox: { ...orig },
      };
    } else {
      state.selectedLineId = null;
      syncControls();
      scheduleCanvasDraw();
    }
  });

  notebookCanvas.addEventListener("pointermove", (ev) => {
    if (!dragState) return;
    const p = pointerToNorm(ev);

    if (dragState.kind === "wipe") {
      state.splitPct = clamp(Math.round(p.x * 100), 0, 100);
      syncControls();
      scheduleCanvasDraw();
      return;
    }
    if (dragState.kind === "draw") {
      dragState.curX = p.x;
      dragState.curY = p.y;
      scheduleCanvasDraw();
      return;
    }
    const idx = state.lines.findIndex((b) => b.id === dragState.lineId);
    if (idx < 0) return;
    const dx = p.x - dragState.startX;
    const dy = p.y - dragState.startY;
    if (dragState.kind === "move") {
      state.lines[idx] = { ...moveBox(dragState.origBox, dx, dy), needsReread: true };
    } else if (dragState.kind === "resize") {
      state.lines[idx] = { ...resizeBox(dragState.origBox, dragState.part, dx, dy), needsReread: true };
    }
    scheduleCanvasDraw();
  });

  function finishCanvasDrag() {
    if (!dragState) return;
    const finished = dragState;
    dragState = null;

    if (finished.kind === "draw") {
      const box = createManualBox(finished.startX, finished.startY, finished.curX, finished.curY);
      if (box) {
        state.lines.push(box);
        state.selectedLineId = box.id;
        state.toolMode = "select";
        invalidateProof();
        refreshAllUi();
        setStatus("Added manual line box. Click Re-read Line to transcribe it with TrOCR.", "ok");
      } else {
        scheduleCanvasDraw();
      }
      return;
    }

    if (finished.kind === "move" || finished.kind === "resize") {
      renderLineCards();
      syncControls();
      scheduleCanvasDraw();
    }
  }

  notebookCanvas.addEventListener("pointerup", finishCanvasDrag);
  notebookCanvas.addEventListener("pointercancel", finishCanvasDrag);

  notebookCanvas.addEventListener("keydown", (ev) => {
    if (state.viewMode === "wipe") {
      if (ev.key === "ArrowLeft" || ev.key === "ArrowRight") {
        ev.preventDefault();
        state.splitPct = clamp(state.splitPct + (ev.key === "ArrowRight" ? 5 : -5), 0, 100);
        syncControls();
        scheduleCanvasDraw();
      }
      return;
    }
    if (state.lines.length === 0) return;
    const curIdx = state.lines.findIndex((b) => b.id === state.selectedLineId);

    if (ev.shiftKey && curIdx >= 0 && ["ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight"].includes(ev.key)) {
      ev.preventDefault();
      const step = 0.008;
      const dx = ev.key === "ArrowLeft" ? -step : ev.key === "ArrowRight" ? step : 0;
      const dy = ev.key === "ArrowUp" ? -step : ev.key === "ArrowDown" ? step : 0;
      state.lines[curIdx] = { ...moveBox(state.lines[curIdx], dx, dy), needsReread: true };
      renderLineCards();
      scheduleCanvasDraw();
      return;
    }

    if (ev.key === "ArrowDown" || ev.key === "ArrowRight") {
      ev.preventDefault();
      const next = state.lines[(curIdx + 1) % state.lines.length];
      selectLine(next.id);
    } else if (ev.key === "ArrowUp" || ev.key === "ArrowLeft") {
      ev.preventDefault();
      const next = state.lines[(curIdx - 1 + state.lines.length) % state.lines.length];
      selectLine(next.id);
    } else if ((ev.key === "Delete" || ev.key === "Backspace") && curIdx >= 0) {
      ev.preventDefault();
      deleteLineBox(state.lines[curIdx].id);
    } else if (ev.key === "Enter" && curIdx >= 0) {
      ev.preventDefault();
      void runSingleLineOcr(state.lines[curIdx].id);
    }
  });

  // ── Proof Sheet Click-to-Accept Handler (works with CSS.highlights AND <mark> fallback) ──

  proofSheet.addEventListener("click", (ev) => {
    // 1. Direct fallback <mark data-fix-id>
    const mark = ev.target.closest?.("[data-fix-id]");
    if (mark) {
      openProofPopoverForFix(mark.dataset.fixId, mark.getBoundingClientRect());
      return;
    }

    // 2. Native CSS.highlights hit-test via caret position
    const lineEl = ev.target.closest?.("[data-line-id]");
    if (!lineEl) return;
    const lineId = lineEl.dataset.lineId;
    selectLine(lineId, { scrollCard: false });

    const lineFixes = state.proofFixes.filter((fx) => fx.lineId === lineId);
    if (lineFixes.length === 0) return;

    let offset = -1;
    let rect = null;
    if (typeof dom.caretPositionFromPoint === "function") {
      const pos = dom.caretPositionFromPoint(ev.clientX, ev.clientY);
      if (pos && lineEl.contains(pos.offsetNode)) {
        offset = pos.offset;
        const r = new Range();
        r.setStart(pos.offsetNode, pos.offset);
        r.collapse(true);
        rect = r.getBoundingClientRect();
      }
    } else if (typeof dom.caretRangeFromPoint === "function") {
      const r = dom.caretRangeFromPoint(ev.clientX, ev.clientY);
      if (r && lineEl.contains(r.startContainer)) {
        offset = r.startOffset;
        rect = r.getBoundingClientRect();
      }
    }

    if (offset >= 0) {
      const match = lineFixes.find((fx) => offset >= fx.localFrom && offset <= fx.localTo);
      if (match) {
        openProofPopoverForFix(match.id, rect || lineEl.getBoundingClientRect());
      }
    }
  });

  // ── Event Wiring ───────────────────────────────────────────────────────────

  digitizeBtn.addEventListener("click", () => {
    void runFullDigitizePipeline();
  });

  for (const btn of viewModeGroup.querySelectorAll("[data-view]")) {
    btn.addEventListener("click", () => {
      state.viewMode = btn.dataset.view;
      syncControls();
      scheduleCanvasDraw();
    });
  }

  splitRange.addEventListener("input", () => {
    state.splitPct = clamp(Number(splitRange.value) || 50, 0, 100);
    syncControls();
    scheduleCanvasDraw();
  });

  toolSelectBtn.addEventListener("click", () => {
    state.toolMode = "select";
    syncControls();
  });

  toolDrawBtn.addEventListener("click", () => {
    state.toolMode = "draw";
    state.viewMode = "boxes";
    syncControls();
    scheduleCanvasDraw();
    setStatus("Draw Box mode active — drag on the notebook page to outline any handwritten line.");
  });

  sortOrderBtn.addEventListener("click", () => {
    state.lines = sortReadingOrder(state.lines);
    invalidateProof();
    refreshAllUi();
    setStatus("Re-sorted line boxes into top-to-bottom reading order.", "ok");
  });

  mergeLinesBtn.addEventListener("click", () => {
    const before = state.lines.length;
    state.lines = mergeLineFragments(state.lines);
    invalidateProof();
    refreshAllUi();
    setStatus(`Merged ${before} fragments into ${state.lines.length} full notebook lines.`, "ok");
  });

  deleteBoxBtn.addEventListener("click", () => {
    if (state.selectedLineId) deleteLineBox(state.selectedLineId);
  });

  rereadLineBtn.addEventListener("click", () => {
    if (state.selectedLineId) void runSingleLineOcr(state.selectedLineId);
  });

  skipDewarpBtn.addEventListener("click", () => {
    state.skipDewarp = !state.skipDewarp;
    syncControls();
    setStatus(
      state.skipDewarp
        ? "Stage 1 UVDoc dewarp disabled (for already-flat scans)."
        : "Stage 1 UVDoc curled-page dewarp enabled.",
    );
  });

  for (const btn of transcriptModeGroup.querySelectorAll("[data-tmode]")) {
    btn.addEventListener("click", () => {
      state.transcriptMode = btn.dataset.tmode;
      syncControls();
      if (state.transcriptMode === "proof") renderProofSheet();
      else clearCustomHighlights();
    });
  }

  proofBtn.addEventListener("click", () => {
    void runTinyfixProofPass();
  });

  for (const btn of tinyfixModeGroup.querySelectorAll("[data-tf-mode]")) {
    btn.addEventListener("click", () => {
      const next = btn.dataset.tfMode === "careful" ? "careful" : "eager";
      if (next === state.tinyfixMode) return;
      state.tinyfixMode = next;
      syncControls();
      if (state.ready.tinyfix && state.lines.some((l) => l.text)) void runTinyfixProofPass();
    });
  }

  acceptAllFixesBtn.addEventListener("click", () => {
    for (const fx of state.proofFixes) state.proofDecisions[fx.id] = "accept";
    closeProofPopover();
    renderProofSheet();
    syncControls();
    setStatus(`Accepted all ${state.proofFixes.length} TinyFix contextual suggestions.`, "ok");
  });

  revertFixesBtn.addEventListener("click", () => {
    state.proofDecisions = {};
    closeProofPopover();
    renderProofSheet();
    syncControls();
    setStatus("Reverted all TinyFix edits to raw TrOCR transcription.");
  });

  proofPopAcceptBtn.addEventListener("click", () => {
    if (!state.activeFixId) return;
    state.proofDecisions[state.activeFixId] = "accept";
    closeProofPopover();
    renderProofSheet();
    syncControls();
  });

  proofPopKeepBtn.addEventListener("click", () => {
    if (!state.activeFixId) return;
    state.proofDecisions[state.activeFixId] = "keep";
    closeProofPopover();
    renderProofSheet();
    syncControls();
  });

  proofPopCloseBtn.addEventListener("click", closeProofPopover);

  // OPFS Shelf
  saveNotebookBtn.addEventListener("click", () => {
    void saveCurrentNotebook();
  });

  // Exports
  copyMdBtn.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(getExportContent("markdown"));
      setStatus("Copied Markdown notebook to clipboard.", "ok");
    } catch {
      setStatus("Clipboard access unavailable — use Export .md instead.", "err");
    }
  });

  exportMdBtn.addEventListener("click", () => {
    const fname = `${safeFileSlug()}.md`;
    triggerDownload(getExportContent("markdown"), fname, "text/markdown; charset=utf-8");
    setStatus(`Downloaded ${fname}.`, "ok");
  });

  exportTxtBtn.addEventListener("click", () => {
    const fname = `${safeFileSlug()}.txt`;
    triggerDownload(getExportContent("text"), fname, "text/plain; charset=utf-8");
    setStatus(`Downloaded ${fname}.`, "ok");
  });

  exportPngBtn.addEventListener("click", () => void exportFlattenedImage("png"));
  exportWebpBtn.addEventListener("click", () => void exportFlattenedImage("webp"));

  exportJsonBtn.addEventListener("click", () => {
    const fname = `${safeFileSlug()}.json`;
    triggerDownload(getExportContent("json"), fname, "application/json; charset=utf-8");
    setStatus(`Downloaded OWASP-safe notebook JSON (${fname}).`, "ok");
  });

  previewExportsBtn.addEventListener("click", () => {
    updateExportPreviewModal();
    if (!exportDialog.open && typeof exportDialog.showModal === "function") exportDialog.showModal();
  });

  for (const btn of exportPreviewTabs.querySelectorAll("[data-export-tab]")) {
    btn.addEventListener("click", () => {
      state.exportTab = btn.dataset.exportTab;
      updateExportPreviewModal();
    });
  }

  exportDialogCopyBtn.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(getExportContent(state.exportTab));
      setStatus(`Copied ${state.exportTab.toUpperCase()} export to clipboard.`, "ok");
    } catch {
      setStatus("Clipboard copy blocked by browser policy.", "err");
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

  // Camera Scan Dialog powered by lib/capture-ux.js (user-initiated permission behind rationale)
  function ensureCameraCapture() {
    if (cameraCapture || typeof createCapture !== "function") return;
    cameraCapture = createCapture({
      mount: cameraCaptureMount,
      kind: "photo",
      facing: "environment",
      rationale:
        "Point your camera at a handwritten notebook page. Capture runs 100% locally in your browser — no frame ever leaves your device, and camera tracks stop immediately on capture or dialog close.",
      fallback: {
        label: "Use Bundled Exercise Book Photo",
        url: "../../models/trocr-handwriting/sample-note.jpg",
      },
      onResult: async (result) => {
        try {
          if (result?.blob) {
            await loadUploadedImageBlob(result.blob, "Camera Notebook Scan.png");
          } else if (result?.imageBitmap) {
            const clone = await createImageBitmap(result.imageBitmap);
            replaceSourceBitmap(clone, {
              plateId: "camera-scan",
              title: "Camera Notebook Scan",
              attribution: "Captured locally via device camera (zero bytes uploaded).",
              skipDewarp: false,
            });
          }
        } finally {
          result?.cleanup?.();
          if (cameraDialog.open) cameraDialog.close();
        }
      },
    });
  }

  openCameraBtn.addEventListener("click", () => {
    ensureCameraCapture();
    if (!cameraDialog.open && typeof cameraDialog.showModal === "function") cameraDialog.showModal();
  });

  cameraDialogCloseBtn.addEventListener("click", () => {
    cameraCapture?.reset?.();
    if (cameraDialog.open) cameraDialog.close();
  });
  cameraDialog.addEventListener("close", () => {
    cameraCapture?.reset?.();
  });
  cameraDialog.addEventListener("click", (e) => {
    if (e.target === cameraDialog && cameraDialog.open) cameraDialog.close();
  });

  // Upload, Drag-Drop, Clipboard Paste & PWA File Handlers
  photoFileInput.addEventListener("change", () => {
    const file = photoFileInput.files?.[0];
    if (file) void loadUploadedImageBlob(file, file.name);
    photoFileInput.value = "";
  });

  pasteImageBtn.addEventListener("click", async () => {
    if (!navigator.clipboard?.read) {
      setStatus("Press Ctrl+V / Cmd+V anywhere on the page to paste a notebook image.", "ok");
      return;
    }
    try {
      const items = await navigator.clipboard.read();
      for (const item of items) {
        const imgType = item.types.find((t) => t.startsWith("image/"));
        if (imgType) {
          const blob = await item.getType(imgType);
          await loadUploadedImageBlob(blob, "Pasted Notebook Photo");
          return;
        }
      }
      setStatus("No image found on the clipboard — copy a photo or press Ctrl+V.", "err");
    } catch {
      setStatus("Clipboard read declined — press Ctrl+V / Cmd+V or use Open Photo.", "err");
    }
  });

  globalThis.addEventListener("paste", (e) => {
    const item = Array.from(e.clipboardData?.items || []).find(
      (it) => it.kind === "file" && it.type.startsWith("image/"),
    );
    const file = item?.getAsFile?.();
    if (file) {
      e.preventDefault();
      void loadUploadedImageBlob(file, file.name || "Pasted Notebook Photo");
    }
  });

  let dragDepth = 0;
  function clearDropHover() {
    dragDepth = 0;
    delete workspaceFrame.dataset.dropHover;
  }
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
    if (file) void loadUploadedImageBlob(file, file.name);
  });

  if (globalThis.launchQueue?.setConsumer) {
    globalThis.launchQueue.setConsumer(async (launchParams) => {
      const handle = launchParams?.files?.[0];
      if (!handle) return;
      try {
        const file = await handle.getFile();
        await loadUploadedImageBlob(file, file.name);
      } catch (err) {
        setStatus(`Could not open launched image: ${String(err?.message || err)}`, "err");
      }
    });
  }

  // ── Shared createModelLoader + createModelPack({ tuckIndividual: true }) ───

  uvdocLoader = createModelLoader({
    mount: $("loader-uvdoc"),
    group: false,
    label: "Stage 1 · UVDoc Curled-Page Dewarp",
    model: {
      modelId: "PaddlePaddle/UVDoc_onnx",
      runtime: UVDOC_RUNTIME,
      dtype: UVDOC_DTYPE,
      sizeMB: UVDOC_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => uvdocClient.load(onProgress),
    onReady: (info) => {
      state.ready.uvdoc = true;
      if (info?.storageSource) state.diagnostics.storageSource = info.storageSource;
      syncControls();
      if (corePackReady() && !state.running && state.lines.length === 0) {
        setStatus("All 3 core local models auto-initialised from device cache. Click Digitize Page.", "ok");
      }
    },
    onError: (err) => {
      state.ready.uvdoc = false;
      setStatus(`UVDoc load error: ${String(err?.message || err)}`, "err");
      syncControls();
    },
    dispose: async (_inst, reason) => {
      await uvdocClient.dispose(reason || "UVDoc released from memory");
      if (
        typeof deleteOpfsEntries === "function" &&
        (reason === "Cached model cleared" || reason === "Model update requested")
      ) {
        await deleteOpfsEntries([UVDOC_URL]).catch(() => {});
      }
    },
    onDispose: () => {
      state.ready.uvdoc = false;
      syncControls();
    },
  });

  detLoader = createModelLoader({
    mount: $("loader-det"),
    group: false,
    label: "Stage 2 · DBNet Line Detection",
    model: {
      modelId: "breezedeus/cnstd-ppocr-en_PP-OCRv3_det",
      runtime: DET_RUNTIME,
      dtype: DET_DTYPE,
      sizeMB: DET_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => detClient.load(onProgress),
    onReady: () => {
      state.ready.det = true;
      syncControls();
      if (corePackReady() && !state.running && state.lines.length === 0) {
        setStatus("All 3 core local models auto-initialised from device cache. Click Digitize Page.", "ok");
      }
    },
    onError: (err) => {
      state.ready.det = false;
      setStatus(`DBNet load error: ${String(err?.message || err)}`, "err");
      syncControls();
    },
    dispose: async (_inst, reason) => {
      await detClient.dispose(reason || "DBNet released from memory");
      if (
        typeof deleteOpfsEntries === "function" &&
        (reason === "Cached model cleared" || reason === "Model update requested")
      ) {
        await deleteOpfsEntries([DET_URL]).catch(() => {});
      }
    },
    onDispose: () => {
      state.ready.det = false;
      syncControls();
    },
  });

  trocrLoader = createModelLoader({
    mount: $("loader-trocr"),
    group: false,
    label: "Stage 3 · TrOCR Small Handwritten",
    model: {
      modelId: "Xenova/trocr-small-handwritten",
      runtime: TROCR_RUNTIME,
      dtype: TROCR_DTYPE,
      sizeMB: TROCR_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => trocrClient.load(onProgress),
    onReady: () => {
      state.ready.trocr = true;
      syncControls();
      if (corePackReady() && !state.running && state.lines.length === 0) {
        setStatus("All 3 core local models auto-initialised from device cache. Click Digitize Page.", "ok");
      }
    },
    onError: (err) => {
      state.ready.trocr = false;
      setStatus(`TrOCR load error: ${String(err?.message || err)}`, "err");
      syncControls();
    },
    dispose: async (_inst, reason) => {
      await trocrClient.dispose(reason || "TrOCR released from memory");
    },
    onDispose: () => {
      state.ready.trocr = false;
      syncControls();
    },
  });

  tinyfixLoader = createModelLoader({
    mount: $("loader-tinyfix"),
    group: false,
    label: "Stage 4 (Optional) · TinyFix Proof",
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
      syncControls();
    },
    onError: (err) => {
      state.ready.tinyfix = false;
      setStatus(`TinyFix load error: ${String(err?.message || err)}`, "err");
      syncControls();
    },
    dispose: async (_inst, reason) => {
      await tinyfixClient.dispose(reason || "TinyFix released from memory");
      if (
        typeof deleteOpfsEntries === "function" &&
        (reason === "Cached model cleared" || reason === "Model update requested")
      ) {
        await deleteOpfsEntries(Object.values(TINYFIX_URLS)).catch(() => {});
      }
    },
    onDispose: () => {
      state.ready.tinyfix = false;
      syncControls();
    },
  });

  const packMount = dom.querySelector("[data-model-pack]");
  if (packMount && typeof createModelPack === "function") {
    studioPack = createModelPack({
      mount: packMount,
      loaders: [uvdocLoader, detLoader, trocrLoader],
      title: `Ink Notes Core Engine (~${CORE_PACK_SIZE_MB.toFixed(1)} MB CPU WASM · 3 Models)`,
      description:
        `Cached privately in OPFS/browser storage for UVDoc dewarp (30.0 MB), DBNet line detection (3.0 MB), and TrOCR handwriting recognition (64.0 MB). Optional Stage 4 TinyFix adds +${TINYFIX_SIZE_MB.toFixed(2)} MB (${FULL_PACK_SIZE_MB.toFixed(2)} MB total).`,
      tuckIndividual: true,
    });
  }

  // Register WebMCP tools with clean pagehide teardown
  const webMcp = registerInkNotesWebMcpTools({
    getState: () => state,
    applySettings: ({ viewMode, splitPct, tinyfixMode }) => {
      if (["boxes", "wipe", "original", "heatmap"].includes(viewMode)) {
        state.viewMode = viewMode;
      }
      if (Number.isFinite(splitPct)) {
        state.splitPct = clamp(Math.round(Number(splitPct)), 0, 100);
      }
      if (tinyfixMode === "careful" || tinyfixMode === "eager") {
        state.tinyfixMode = tinyfixMode;
      }
      syncControls();
      scheduleCanvasDraw();
      return { ok: true, viewMode: state.viewMode, splitPct: state.splitPct, tinyfixMode: state.tinyfixMode };
    },
    exportContent: (format) => getExportContent(format),
  });

  const darkMedia = globalThis.matchMedia?.("(prefers-color-scheme: dark)");
  darkMedia?.addEventListener?.("change", scheduleCanvasDraw);

  globalThis.addEventListener("pagehide", () => {
    state.runAbort?.abort();
    webMcp.cleanup();
    cameraCapture?.destroy?.();
    shell.destroy?.();
    void uvdocClient.dispose("pagehide");
    void detClient.dispose("pagehide");
    void trocrClient.dispose("pagehide");
    void tinyfixClient.dispose("pagehide");
  });

  // Boot initial plate + background OPFS shelf load
  renderPlateButtons();
  void loadBundledPlate(NOTEBOOK_PLATES[0].id);
  void scheduleBackgroundTask(async () => {
    state.savedNotebooks = await notebookStore.list();
    renderSavedShelf();
  });

  return {
    state,
    runFullDigitizePipeline,
    runTinyfixProofPass,
    saveCurrentNotebook,
    loadBundledPlate,
  };
}
