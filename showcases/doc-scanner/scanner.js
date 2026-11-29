// Interactive dual-worker controller for /showcases/doc-scanner/
// (Tactile Document-to-Markdown & Table Scanner).
//
// Chains TWO existing local workers with ZERO weight duplication (~51.8 MB total):
//   Stage 1: ../../models/pp-ocrv5-mobile/worker.js (21.5 MB, onnxruntime-web@1.21.0 WASM)
//   Stage 2: ../../models/table-transformer-structure/worker.js (30.3 MB, transformers.js 3.7.5 q8 WASM)
//
// Zero DOM access at module top-level so Node unit tests can directly import and test
// OcrStageClient and TableStageClient without a browser.

import {
  detectTableCropRegion,
  DOCUMENT_PRESETS,
  formatCsv,
  formatMarkdown,
  formatStructuredJson,
  hitTestElement,
  OVERLAY_COLORS,
  PRESET_HEIGHT,
  PRESET_WIDTH,
  reconstructDocument,
  renderDocumentPreset,
} from "./scanner-core.mjs";

const OCR_WORKER_URL = new URL("../../models/pp-ocrv5-mobile/worker.js", import.meta.url);
const TABLE_WORKER_URL = new URL(
  "../../models/table-transformer-structure/worker.js",
  import.meta.url,
);
const MAX_UPLOAD_SIDE = 1280;

// ── Lifecycle-Safe Local Worker Clients ─────────────────────────────────────────────────────────

export class OcrStageClient {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = "wasm";
    this.dictSize = 18383;
    this.onProgress = null;
    this._loading = false;
    this._loadWaiters = [];
    this._pending = new Map();
    this._running = false;
    this._runQueue = [];
    this._id = 0;
  }

  _ensureWorker() {
    if (this.worker) return this.worker;
    const worker = this._workerFactory
      ? this._workerFactory(OCR_WORKER_URL)
      : new Worker(OCR_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      try {
        worker.terminate();
      } catch { /* ignore */ }
      this.worker = null;
      this.ready = false;
      this._loading = false;
      this._rejectAll(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "PP-OCRv5 Mobile worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("PP-OCRv5 Mobile worker sent an unreadable message"));
    });

    this.worker = worker;
    return worker;
  }

  _rejectAll(err) {
    this._running = false;

    const waiters = this._loadWaiters;
    this._loadWaiters = [];
    for (const w of waiters) w.reject(err);

    const pending = [...this._pending.values()];
    this._pending.clear();
    for (const p of pending) p.reject(err);

    const queued = this._runQueue;
    this._runQueue = [];
    for (const q of queued) {
      q.bitmap?.close?.();
      q.reject(err);
    }
  }

  _drainRunQueue() {
    while (!this._running && this._runQueue.length > 0) {
      const next = this._runQueue.shift();
      if (this.worker !== next.worker || !this.ready) {
        next.bitmap?.close?.();
        next.reject(new Error("PP-OCRv5 Mobile was released before this scan started."));
        continue;
      }
      this._running = true;
      const id = ++this._id;
      this._pending.set(id, { resolve: next.resolve, reject: next.reject });
      const transfer = next.bitmap ? [next.bitmap] : [];
      next.worker.postMessage({ type: "run", id, bitmap: next.bitmap, opts: next.opts }, transfer);
    }
  }

  _onMessage(msg) {
    if (!msg) return;
    if (msg.type === "progress") {
      this.onProgress?.(msg.p);
    } else if (msg.type === "ready") {
      this.ready = true;
      this._loading = false;
      this.device = msg.device || "wasm";
      if (msg.dictSize) this.dictSize = msg.dictSize;
      const info = { device: this.device, dictSize: this.dictSize };
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      for (const w of waiters) w.resolve(info);
    } else if (msg.type === "result") {
      const p = this._pending.get(msg.id);
      if (p) {
        this._pending.delete(msg.id);
        this._running = false;
        p.resolve(msg);
        this._drainRunQueue();
      }
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "PP-OCRv5 Mobile inference failed");
      if (msg.id != null && this._pending.has(msg.id)) {
        const p = this._pending.get(msg.id);
        this._pending.delete(msg.id);
        this._running = false;
        p.reject(err);
        this._drainRunQueue();
      } else {
        this._loading = false;
        this._rejectAll(err);
      }
    }
  }

  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) {
      return Promise.resolve({ device: this.device, dictSize: this.dictSize });
    }
    const worker = this._ensureWorker();
    const shouldPost = !this._loading;
    this._loading = true;
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (shouldPost) {
        worker.postMessage({ type: "load" });
      }
    });
  }

  recognize(bitmap, opts = {}) {
    if (!this.worker || !this.ready) {
      bitmap?.close?.();
      return Promise.reject(new Error("PP-OCRv5 Mobile is not initialised yet."));
    }
    const worker = this.worker;
    return new Promise((resolve, reject) => {
      this._runQueue.push({ worker, bitmap, opts, resolve, reject });
      this._drainRunQueue();
    });
  }

  async dispose() {
    const w = this.worker;
    this.worker = null;
    this.ready = false;
    this._loading = false;
    this._rejectAll(new Error("PP-OCRv5 Mobile released from memory"));
    if (!w) return;
    try {
      await new Promise((resolve) => {
        const timer = setTimeout(resolve, 350);
        w.addEventListener("message", (e) => {
          if (e.data?.type === "disposed") {
            clearTimeout(timer);
            resolve();
          }
        });
        w.postMessage({ type: "dispose" });
      });
    } catch {
      /* ignore teardown errors */
    } finally {
      try {
        w.terminate();
      } catch { /* ignore */ }
    }
  }
}

export class TableStageClient {
  constructor({ workerFactory = null } = {}) {
    this._workerFactory = workerFactory;
    this.worker = null;
    this.ready = false;
    this.device = "wasm";
    this.modelId = "Xenova/table-transformer-structure-recognition-v1.1-all";
    this.onProgress = null;
    this._loading = false;
    this._loadWaiters = [];
    this._pending = new Map();
    this._running = false;
    this._runQueue = [];
    this._id = 0;
  }

  _ensureWorker() {
    if (this.worker) return this.worker;
    const worker = this._workerFactory
      ? this._workerFactory(TABLE_WORKER_URL)
      : new Worker(TABLE_WORKER_URL, { type: "module" });

    const onFatal = (err) => {
      if (this.worker !== worker) return;
      try {
        worker.terminate();
      } catch { /* ignore */ }
      this.worker = null;
      this.ready = false;
      this._loading = false;
      this._rejectAll(err);
    };

    worker.addEventListener("message", (e) => {
      if (this.worker !== worker) return;
      this._onMessage(e.data);
    });
    worker.addEventListener("error", (e) => {
      onFatal(new Error(e?.message || "Table Transformer worker crashed or failed to start"));
    });
    worker.addEventListener("messageerror", () => {
      onFatal(new Error("Table Transformer worker sent an unreadable message"));
    });

    this.worker = worker;
    return worker;
  }

  _rejectAll(err) {
    this._running = false;

    const waiters = this._loadWaiters;
    this._loadWaiters = [];
    for (const w of waiters) w.reject(err);

    const pending = [...this._pending.values()];
    this._pending.clear();
    for (const p of pending) p.reject(err);

    const queued = this._runQueue;
    this._runQueue = [];
    for (const q of queued) q.reject(err);
  }

  _drainRunQueue() {
    while (!this._running && this._runQueue.length > 0) {
      const next = this._runQueue.shift();
      if (this.worker !== next.worker || !this.ready) {
        next.reject(
          new Error("Table Transformer Structure was released before this scan started."),
        );
        continue;
      }
      this._running = true;
      const id = ++this._id;
      this._pending.set(id, { resolve: next.resolve, reject: next.reject });
      next.worker.postMessage({ type: "run", id, image: next.imageURL, threshold: next.threshold });
    }
  }

  _onMessage(msg) {
    if (!msg) return;
    if (msg.type === "progress") {
      this.onProgress?.(msg.p);
    } else if (msg.type === "ready") {
      this.ready = true;
      this._loading = false;
      this.device = msg.device || "wasm";
      if (msg.modelId) this.modelId = msg.modelId;
      const info = { device: this.device, modelId: this.modelId };
      const waiters = this._loadWaiters;
      this._loadWaiters = [];
      for (const w of waiters) w.resolve(info);
    } else if (msg.type === "result") {
      const p = this._pending.get(msg.id);
      if (p) {
        this._pending.delete(msg.id);
        this._running = false;
        p.resolve(msg);
        this._drainRunQueue();
      }
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "Table Transformer inference failed");
      if (msg.id != null && this._pending.has(msg.id)) {
        const p = this._pending.get(msg.id);
        this._pending.delete(msg.id);
        this._running = false;
        p.reject(err);
        this._drainRunQueue();
      } else {
        this._loading = false;
        this._rejectAll(err);
      }
    }
  }

  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) {
      return Promise.resolve({ device: this.device, modelId: this.modelId });
    }
    const worker = this._ensureWorker();
    const shouldPost = !this._loading;
    this._loading = true;
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      if (shouldPost) {
        worker.postMessage({ type: "load" });
      }
    });
  }

  recognize(imageURL, threshold = 0.25) {
    if (!this.worker || !this.ready) {
      return Promise.reject(new Error("Table Transformer Structure is not initialised yet."));
    }
    const worker = this.worker;
    return new Promise((resolve, reject) => {
      this._runQueue.push({ worker, imageURL, threshold, resolve, reject });
      this._drainRunQueue();
    });
  }

  async dispose() {
    const w = this.worker;
    this.worker = null;
    this.ready = false;
    this._loading = false;
    this._rejectAll(new Error("Table Transformer Structure released from memory"));
    if (!w) return;
    try {
      const id = ++this._id;
      await new Promise((resolve) => {
        const timer = setTimeout(resolve, 400);
        w.addEventListener("message", (e) => {
          if (e.data?.type === "disposed" && (e.data.id == null || e.data.id === id)) {
            clearTimeout(timer);
            resolve();
          }
        });
        w.postMessage({ type: "dispose", id });
      });
    } catch {
      /* ignore teardown errors */
    } finally {
      try {
        w.terminate();
      } catch { /* ignore */ }
    }
  }
}

// ── File Download & Clipboard Helpers ───────────────────────────────────────────────────────────

const activeDownloadUrls = new Map();

function downloadTextFile(filename, text, mime) {
  const blob = new Blob([text], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.append(a);
  a.click();
  a.remove();
  const timerId = setTimeout(() => {
    activeDownloadUrls.delete(url);
    URL.revokeObjectURL(url);
  }, 3000);
  activeDownloadUrls.set(url, timerId);
}

function revokeAllDownloadUrls() {
  for (const [url, timerId] of activeDownloadUrls) {
    clearTimeout(timerId);
    URL.revokeObjectURL(url);
  }
  activeDownloadUrls.clear();
}

async function copyToClipboard(text) {
  if (navigator.clipboard?.writeText) {
    await navigator.clipboard.writeText(text);
    return;
  }
  const ta = document.createElement("textarea");
  ta.value = text;
  ta.setAttribute("readonly", "");
  ta.style.position = "fixed";
  ta.style.opacity = "0";
  document.body.append(ta);
  ta.select();
  const ok = document.execCommand("copy");
  ta.remove();
  if (!ok) throw new Error("Clipboard unavailable");
}

// ── Main Interactive Studio Controller ──────────────────────────────────────────────────────────

const OCR_SIZE_MB = 21.5;
const TABLE_SIZE_MB = 30.3;
const PACK_TOTAL_MB = 51.8;

function waitForSettledCheck(controller, timeoutMs = 3000) {
  if (!controller?.getSnapshot || !controller?.subscribe) return Promise.resolve();
  if (controller.getSnapshot()?.state !== "checking") return Promise.resolve();
  return new Promise((resolve) => {
    let done = false;
    const finish = () => {
      if (done) return;
      done = true;
      clearTimeout(timer);
      unsub();
      resolve();
    };
    const timer = setTimeout(finish, timeoutMs);
    const unsub = controller.subscribe((snap) => {
      if (snap?.state !== "checking") finish();
    });
  });
}

export function initDocScanner({ createModelLoader, createModelPack = null }) {
  const $ = (id) => document.getElementById(id);

  const stageFrame = $("stageFrame");
  const stageCanvas = $("stageCanvas");
  const stageCtx = stageCanvas.getContext("2d", { willReadFrequently: true });
  const presetStrip = $("presetStrip");
  const fileInput = $("fileInput");
  const uploadBtn = $("uploadBtn");
  const runFullBtn = $("runFullBtn");
  const runOcrBtn = $("runOcrBtn");
  const runTableBtn = $("runTableBtn");
  const stageStatus = $("stageStatus");
  const scanProgress = $("scanProgress");
  const docMeta = $("docMeta");
  const selectionHint = $("selectionHint");

  const toggleOcrBtn = $("toggleOcrBtn");
  const toggleGridBtn = $("toggleGridBtn");
  const toggleLinkBtn = $("toggleLinkBtn");
  const threshInput = $("threshInput");
  const threshOut = $("threshOut");

  const tableHost = $("interactiveTableHost");
  const mdCode = $("mdCode");
  const csvCode = $("csvCode");
  const jsonCode = $("jsonCode");

  const copyMdBtn = $("copyMdBtn");
  const dlMdBtn = $("dlMdBtn");
  const copyCsvBtn = $("copyCsvBtn");
  const dlCsvBtn = $("dlCsvBtn");
  const copyJsonBtn = $("copyJsonBtn");
  const dlJsonBtn = $("dlJsonBtn");

  const sourceCanvas = document.createElement("canvas");
  const sourceCtx = sourceCanvas.getContext("2d", { willReadFrequently: true });

  const ocrClient = new OcrStageClient();
  const tableClient = new TableStageClient();

  let ocrReady = false;
  let tableReady = false;
  let ocrBusy = false;
  let tableBusy = false;
  let ocrLoading = false;
  let tableLoading = false;
  let packBusy = false;
  let pendingAction = null; // "full" | "ocr" | "table" | null
  let runSeq = 0;
  let docSeq = 0;

  let currentDocKey = DOCUMENT_PRESETS[0].id;
  let currentDocLabel = DOCUMENT_PRESETS[0].label;

  let showOcrBoxes = true;
  let showTableGrid = true;
  let showCrossLink = true;
  let tableThreshold = 0.5;

  let lastOcrRes = null;
  let lastTableRes = null;
  let currentDoc = null;
  let hoveredElement = null;
  let selectedElement = null;
  let lastMarkdown = "";
  let lastCsv = "";
  let lastJson = "";

  // Scan sweep animation state (disabled automatically under prefers-reduced-motion: reduce)
  let scanRaf = null;
  let scanStartedAt = 0;
  let scanStageLabel = "";

  const anyBusy = () => ocrBusy || tableBusy;
  const prefersReducedMotion = () =>
    typeof window !== "undefined" &&
    Boolean(window.matchMedia?.("(prefers-reduced-motion: reduce)").matches);

  function setStatus(text, cls = "") {
    stageStatus.textContent = text;
    stageStatus.className = cls ? `status ${cls}` : "status";
  }

  function setInlineProgress(ratio, indeterminate = false) {
    if (!scanProgress) return;
    if (ratio == null) {
      scanProgress.hidden = true;
      scanProgress.value = 0;
      return;
    }
    scanProgress.hidden = false;
    if (indeterminate) {
      scanProgress.removeAttribute("value");
    } else {
      scanProgress.value = Math.max(0, Math.min(100, Math.round(ratio * 100)));
    }
  }

  function setCodeOutput(el, text) {
    if (!el) return;
    if ("value" in el) el.value = text;
    else el.textContent = text;
  }

  function syncControls() {
    const busy = anyBusy();
    const loadingAny = packBusy || ocrLoading || tableLoading;
    const ocrUp = ocrReady && ocrClient.ready;
    const tableUp = tableReady && tableClient.ready;
    const bothUp = ocrUp && tableUp;

    runFullBtn.disabled = busy || loadingAny;
    runFullBtn.textContent = bothUp
      ? "Scan document"
      : loadingAny
      ? `Downloading (~${PACK_TOTAL_MB} MB)…`
      : `Download & Scan (~${PACK_TOTAL_MB} MB)`;

    runOcrBtn.disabled = busy || loadingAny;
    runOcrBtn.textContent = ocrUp
      ? "Text only"
      : ocrLoading
      ? "Downloading OCR…"
      : `Text only (~${OCR_SIZE_MB} MB)`;

    runTableBtn.disabled = busy || loadingAny;
    runTableBtn.textContent = tableUp
      ? "Table grid"
      : tableLoading
      ? "Downloading Table…"
      : `Table grid (~${TABLE_SIZE_MB} MB)`;

    const hasMd = Boolean(lastMarkdown);
    const hasCsv = Boolean(lastCsv);
    const hasJson = Boolean(lastJson);
    copyMdBtn.disabled = !hasMd;
    dlMdBtn.disabled = !hasMd;
    copyCsvBtn.disabled = !hasCsv;
    dlCsvBtn.disabled = !hasCsv;
    copyJsonBtn.disabled = !hasJson;
    dlJsonBtn.disabled = !hasJson;
  }

  function startScanAnimation(label) {
    scanStageLabel = label;
    if (prefersReducedMotion()) {
      drawStage();
      return;
    }
    if (scanRaf !== null) return;
    scanStartedAt = performance.now();
    const tick = () => {
      if (!anyBusy()) {
        scanRaf = null;
        drawStage();
        return;
      }
      drawStage(performance.now());
      scanRaf = requestAnimationFrame(tick);
    };
    scanRaf = requestAnimationFrame(tick);
  }

  function stopScanAnimation() {
    if (scanRaf !== null) {
      cancelAnimationFrame(scanRaf);
      scanRaf = null;
    }
    scanStageLabel = "";
  }

  // ── High-DPI Document Canvas & Overlay Rendering ──────────────────────────────────────────────

  function drawStage(now = 0) {
    const W = sourceCanvas.width || PRESET_WIDTH;
    const H = sourceCanvas.height || PRESET_HEIGHT;
    if (stageCanvas.width !== W || stageCanvas.height !== H) {
      stageCanvas.width = W;
      stageCanvas.height = H;
    }

    stageCtx.clearRect(0, 0, W, H);
    stageCtx.drawImage(sourceCanvas, 0, 0, W, H);

    // 1. Table Transformer structural bands (rows, columns, headers, spanning cells)
    if (showTableGrid && currentDoc?.tableParts?.length) {
      const order = [
        "table",
        "table row",
        "table column",
        "table column header",
        "table projected row header",
        "table spanning cell",
      ];
      for (const label of order) {
        const color = OVERLAY_COLORS[label] || OVERLAY_COLORS.table;
        for (const p of currentDoc.tableParts) {
          if (p.label !== label) continue;
          const { xmin, ymin, xmax, ymax } = p.box;
          const bw = xmax - xmin;
          const bh = ymax - ymin;
          stageCtx.save();
          if (label === "table") {
            stageCtx.setLineDash([8, 5]);
            stageCtx.lineWidth = 2.2;
            stageCtx.strokeStyle = color;
            stageCtx.strokeRect(xmin, ymin, bw, bh);
          } else if (label === "table column header" || label === "table spanning cell") {
            stageCtx.fillStyle = `${color}26`;
            stageCtx.fillRect(xmin, ymin, bw, bh);
            stageCtx.lineWidth = 2;
            stageCtx.strokeStyle = color;
            stageCtx.strokeRect(xmin, ymin, bw, bh);
          } else {
            stageCtx.fillStyle = `${color}12`;
            stageCtx.fillRect(xmin, ymin, bw, bh);
            stageCtx.lineWidth = 1.4;
            stageCtx.strokeStyle = color;
            stageCtx.strokeRect(xmin, ymin, bw, bh);
          }
          stageCtx.restore();
        }
      }
    } else if (showTableGrid && currentDoc?.table?.source === "fallback") {
      // Honest visual cue when displaying geometric fallback cells
      stageCtx.save();
      stageCtx.strokeStyle = OVERLAY_COLORS["table column"];
      stageCtx.setLineDash([5, 4]);
      stageCtx.lineWidth = 1.4;
      for (const cell of currentDoc.table.cells) {
        const b = cell.box;
        stageCtx.strokeRect(b.xmin, b.ymin, b.xmax - b.xmin, b.ymax - b.ymin);
      }
      stageCtx.restore();
    }

    // 2. PP-OCRv5 Mobile oriented polygons
    if (showOcrBoxes && currentDoc?.ocrLines?.length) {
      stageCtx.save();
      stageCtx.strokeStyle = OVERLAY_COLORS.ocr;
      stageCtx.fillStyle = OVERLAY_COLORS.ocrFill;
      stageCtx.lineWidth = 1.6;
      for (const line of currentDoc.ocrLines) {
        if (line.points && line.points.length >= 4) {
          stageCtx.beginPath();
          stageCtx.moveTo(line.points[0].x, line.points[0].y);
          for (let k = 1; k < line.points.length; k++) {
            stageCtx.lineTo(line.points[k].x, line.points[k].y);
          }
          stageCtx.closePath();
          stageCtx.fill();
          stageCtx.stroke();
        } else {
          const b = line.box;
          stageCtx.fillRect(b.xmin, b.ymin, b.xmax - b.xmin, b.ymax - b.ymin);
          stageCtx.strokeRect(b.xmin, b.ymin, b.xmax - b.xmin, b.ymax - b.ymin);
        }
      }
      stageCtx.restore();
    }

    // 3. Cross-Link Spotlight (hovered or clicked cell/prose block)
    const active = showCrossLink ? (hoveredElement || selectedElement) : null;
    if (active?.box) {
      const b = active.box;
      const bw = Math.max(4, b.xmax - b.xmin);
      const bh = Math.max(4, b.ymax - b.ymin);
      stageCtx.save();
      stageCtx.fillStyle = OVERLAY_COLORS.activeFill;
      stageCtx.fillRect(b.xmin, b.ymin, bw, bh);
      stageCtx.lineWidth = 3;
      stageCtx.strokeStyle = OVERLAY_COLORS.activeStroke;
      stageCtx.strokeRect(b.xmin, b.ymin, bw, bh);

      // Callout pill anchored cleanly inside canvas bounds
      const tag = active.kind === "cell"
        ? `${active.id} · ${active.text || "(empty)"}`
        : `${active.role || "text"} · ${active.text || ""}`;
      const clipped = tag.length > 42 ? `${tag.slice(0, 41)}…` : tag;
      stageCtx.font = "600 13px ui-monospace, SFMono-Regular, Menlo, monospace";
      const pillW = Math.min(W - 16, stageCtx.measureText(clipped).width + 16);
      const pillH = 24;
      const pillX = Math.max(8, Math.min(W - pillW - 8, b.xmin));
      const pillY = b.ymin >= pillH + 8 ? b.ymin - pillH - 4 : Math.min(H - pillH - 8, b.ymax + 4);
      stageCtx.fillStyle = OVERLAY_COLORS.activeStroke;
      stageCtx.beginPath();
      stageCtx.roundRect(pillX, pillY, pillW, pillH, 6);
      stageCtx.fill();
      stageCtx.fillStyle = "#ffffff";
      stageCtx.textBaseline = "middle";
      stageCtx.fillText(clipped, pillX + 8, pillY + pillH / 2);
      stageCtx.restore();
    }

    // 4. Live scan sweep line during active inference
    if (anyBusy()) {
      stageCtx.save();
      if (!prefersReducedMotion() && now > 0) {
        const period = 1900;
        const phase = ((now - scanStartedAt) % period) / period;
        const sweepY = phase * H;
        const grad = stageCtx.createLinearGradient(0, Math.max(0, sweepY - 64), 0, sweepY);
        grad.addColorStop(0, "rgba(63, 53, 232, 0)");
        grad.addColorStop(1, "rgba(63, 53, 232, 0.22)");
        stageCtx.fillStyle = grad;
        stageCtx.fillRect(0, Math.max(0, sweepY - 64), W, Math.min(64, sweepY));

        stageCtx.strokeStyle = "#3f35e8";
        stageCtx.lineWidth = 2.5;
        stageCtx.beginPath();
        stageCtx.moveTo(0, sweepY);
        stageCtx.lineTo(W, sweepY);
        stageCtx.stroke();
      }
      if (scanStageLabel) {
        stageCtx.font = "600 13px ui-monospace, SFMono-Regular, Menlo, monospace";
        const tw = stageCtx.measureText(scanStageLabel).width + 22;
        stageCtx.fillStyle = "rgba(15, 23, 42, 0.88)";
        stageCtx.beginPath();
        stageCtx.roundRect(14, 14, Math.min(W - 28, tw), 28, 8);
        stageCtx.fill();
        stageCtx.fillStyle = "#ffffff";
        stageCtx.textBaseline = "middle";
        stageCtx.fillText(scanStageLabel, 25, 28);
      }
      stageCtx.restore();
    }
  }

  // ── Cross-Linked Selection & Inspector Highlighting ───────────────────────────────────────────

  function updateSelectionReadout() {
    const active = hoveredElement || selectedElement;
    if (!active) {
      selectionHint.textContent = currentDoc
        ? "Hover or click any box on the document or any cell in the table to highlight it."
        : "Download the local models below and run a scan to link document regions with extracted table cells.";
      return;
    }
    const b = active.box;
    const confStr = active.confidence != null
      ? ` · OCR ${(active.confidence * 100).toFixed(1)}%`
      : "";
    const prefix = active.kind === "cell"
      ? `Cell ${active.id}${active.isHeader ? " (Header)" : ""}`
      : active.kind === "prose"
      ? `Prose (${active.role})`
      : `OCR Box ${active.id}`;
    const lockTag = selectedElement && active.id === selectedElement.id ? " [pinned]" : "";
    selectionHint.textContent = `${prefix}${lockTag}: "${
      active.text || "(empty)"
    }"${confStr} · box [${b.xmin}, ${b.ymin}, ${b.xmax}, ${b.ymax}]`;
  }

  function syncInspectorHighlights(scrollToSelected = false) {
    const activeId = (hoveredElement || selectedElement)?.id || null;
    const selectedId = selectedElement?.id || null;
    for (const el of tableHost.querySelectorAll("[data-el-id]")) {
      const id = el.dataset.elId;
      el.classList.toggle("is-linked-hover", Boolean(activeId && id === activeId));
      el.setAttribute("aria-pressed", String(Boolean(selectedId && id === selectedId)));
      if (scrollToSelected && selectedId && id === selectedId) {
        el.scrollIntoView({ block: "nearest", inline: "nearest" });
      }
    }
  }

  function setHoveredElement(el) {
    if (hoveredElement?.id === el?.id) return;
    hoveredElement = el;
    drawStage();
    updateSelectionReadout();
    syncInspectorHighlights(false);
  }

  function toggleSelectedElement(el, scrollInspector = false) {
    if (!el) {
      selectedElement = null;
    } else if (selectedElement?.id === el.id) {
      selectedElement = null;
    } else {
      selectedElement = el;
    }
    drawStage();
    updateSelectionReadout();
    syncInspectorHighlights(scrollInspector);
  }

  // ── Reconstruction & Structured Inspector Rendering ───────────────────────────────────────────

  function renderInteractiveInspector(doc) {
    tableHost.replaceChildren();
    if (!doc || (!doc.prose.length && !doc.table)) {
      const p = document.createElement("p");
      p.className = "muted empty-hint";
      p.textContent =
        "Run a local scan to reconstruct linked prose blocks, interactive table cells, Markdown, CSV, and JSON.";
      tableHost.append(p);
      return;
    }

    const bindLinkedControl = (btn, el) => {
      btn.dataset.elId = el.id;
      btn.setAttribute("aria-pressed", String(selectedElement?.id === el.id));
      btn.addEventListener("pointerenter", () => setHoveredElement(el));
      btn.addEventListener("pointerleave", () => {
        if (hoveredElement?.id === el.id) setHoveredElement(null);
      });
      btn.addEventListener("focus", () => setHoveredElement(el));
      btn.addEventListener("blur", () => {
        if (hoveredElement?.id === el.id) setHoveredElement(null);
      });
      btn.addEventListener("click", () => toggleSelectedElement(el, false));
    };

    const appendProseGroup = (blocks, headingText) => {
      if (!blocks.length) return;
      const group = document.createElement("div");
      group.className = "prose-group";
      const lbl = document.createElement("p");
      lbl.className = "inspector-subhead";
      lbl.textContent = headingText;
      group.append(lbl);

      for (const block of blocks) {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = `secondary prose-chip prose-${block.role}`;
        const badge = document.createElement("span");
        badge.className = "chip-tag";
        badge.textContent = block.role;
        const txt = document.createElement("span");
        txt.className = "chip-text";
        txt.textContent = block.text;
        btn.append(badge, txt);
        bindLinkedControl(btn, {
          kind: "prose",
          id: block.id,
          role: block.role,
          text: block.text,
          confidence: block.confidence,
          box: block.box,
        });
        group.append(btn);
      }
      tableHost.append(group);
    };

    appendProseGroup(doc.proseBefore, "Detected Header & Context Prose");

    if (doc.table && doc.table.grid.length > 0) {
      const metaRow = document.createElement("p");
      metaRow.className = "inspector-subhead";
      metaRow.textContent = doc.table.source === "neural"
        ? `Reconstructed Table (${doc.table.rows.length} rows × ${doc.table.cols.length} cols · Table Transformer Structure v1.1)`
        : `Reconstructed Table (${doc.table.rows.length} rows × ${doc.table.cols.length} cols · Geometric Fallback)`;
      tableHost.append(metaRow);

      const scrollWrap = document.createElement("div");
      scrollWrap.className = "recon-table-wrap";

      const tbl = document.createElement("table");
      tbl.className = "recon-table";

      const headerSet = new Set(doc.table.headerRows);
      const thead = document.createElement("thead");
      const tbody = document.createElement("tbody");

      for (let r = 0; r < doc.table.grid.length; r++) {
        const tr = document.createElement("tr");
        const isHead = headerSet.has(r);
        for (const cell of doc.table.grid[r]) {
          const td = document.createElement(isHead ? "th" : "td");
          if (isHead) td.scope = "col";
          const btn = document.createElement("button");
          btn.type = "button";
          btn.className = "cell-link-btn";
          btn.textContent = cell.text || "—";
          btn.setAttribute(
            "aria-label",
            `Row ${cell.row + 1}, Column ${cell.col + 1}${isHead ? " header" : ""}: ${
              cell.text || "empty"
            }`,
          );
          bindLinkedControl(btn, {
            kind: "cell",
            id: cell.id,
            row: cell.row,
            col: cell.col,
            isHeader: cell.isHeader,
            text: cell.text,
            confidence: cell.confidence,
            box: cell.box,
          });
          td.append(btn);
          tr.append(td);
        }
        if (isHead) thead.append(tr);
        else tbody.append(tr);
      }

      if (thead.childElementCount > 0) tbl.append(thead);
      if (tbody.childElementCount > 0) tbl.append(tbody);
      scrollWrap.append(tbl);
      tableHost.append(scrollWrap);
    }

    appendProseGroup(doc.proseAfter, "Detected Footer & Trailing Notes");
  }

  function updateTelemetry() {
    const ocrLinesCount = lastOcrRes?.lines?.length;
    $("mOcrCount").textContent = ocrLinesCount != null ? String(ocrLinesCount) : "—";

    if (currentDoc?.table) {
      const src = currentDoc.table.source === "neural" ? "neural" : "fallback";
      $("mGridDims").textContent =
        `${currentDoc.table.rows.length} × ${currentDoc.table.cols.length} (${src})`;
    } else if (lastTableRes) {
      $("mGridDims").textContent = "0 × 0";
    } else {
      $("mGridDims").textContent = "—";
    }

    const ocrMs = lastOcrRes?.totalMs ?? null;
    const tableMs = lastTableRes?.ms ?? null;
    $("mOcrMs").textContent = ocrMs != null ? `${ocrMs} ms` : "—";
    $("mTableMs").textContent = tableMs != null ? `${tableMs} ms` : "—";
    const totalMs = (ocrMs ?? 0) + (tableMs ?? 0);
    $("mTotalMs").textContent = ocrMs != null || tableMs != null ? `${totalMs} ms` : "—";

    const meanConf = currentDoc?.stats?.meanConfidence;
    $("mMeanConf").textContent = meanConf != null ? `${(meanConf * 100).toFixed(1)}%` : "—";
  }

  function rebuildDocument() {
    hoveredElement = null;
    selectedElement = null;

    if (!lastOcrRes && !lastTableRes) {
      currentDoc = null;
      lastMarkdown = "";
      lastCsv = "";
      lastJson = "";
      setCodeOutput(mdCode, "// Run a scan to generate editable GitHub Flavored Markdown.");
      setCodeOutput(csvCode, "// Run a scan to generate RFC 4180 CSV.");
      setCodeOutput(jsonCode, "// Run a scan to inspect and edit structured JSON output.");
      renderInteractiveInspector(null);
      updateTelemetry();
      updateSelectionReadout();
      drawStage();
      syncControls();
      return;
    }

    currentDoc = reconstructDocument(
      lastOcrRes?.lines || [],
      lastTableRes?.parts || [],
      {
        imgWidth: sourceCanvas.width || PRESET_WIDTH,
        imgHeight: sourceCanvas.height || PRESET_HEIGHT,
        tableThreshold,
      },
    );

    lastMarkdown = formatMarkdown(currentDoc);
    lastCsv = formatCsv(currentDoc);
    lastJson = formatStructuredJson(currentDoc);

    setCodeOutput(
      mdCode,
      lastMarkdown || "// No OCR text detected yet (run Text only or Download & Scan).",
    );
    setCodeOutput(csvCode, lastCsv || "// No tabular cells detected yet.");
    setCodeOutput(jsonCode, lastJson);

    renderInteractiveInspector(currentDoc);
    updateTelemetry();
    updateSelectionReadout();
    drawStage();
    syncControls();
  }

  // ── Document Preset & Local Image Loading ─────────────────────────────────────────────────────

  function resetScanResults() {
    lastOcrRes = null;
    lastTableRes = null;
    currentDoc = null;
    hoveredElement = null;
    selectedElement = null;
    rebuildDocument();
  }

  function selectPreset(presetId) {
    const spec = DOCUMENT_PRESETS.find((p) => p.id === presetId) || DOCUMENT_PRESETS[0];
    runSeq++;
    docSeq++;
    ocrBusy = false;
    tableBusy = false;
    stopScanAnimation();

    currentDocKey = spec.id;
    currentDocLabel = spec.label;

    sourceCanvas.width = PRESET_WIDTH;
    sourceCanvas.height = PRESET_HEIGHT;
    renderDocumentPreset(sourceCtx, spec.id, PRESET_WIDTH, PRESET_HEIGHT);

    stageCanvas.width = PRESET_WIDTH;
    stageCanvas.height = PRESET_HEIGHT;
    stageCanvas.setAttribute(
      "aria-label",
      `Document preview: ${spec.label}. ${spec.summary}`,
    );
    docMeta.textContent = `${spec.label} · ${PRESET_WIDTH} × ${PRESET_HEIGHT}`;

    for (const btn of presetStrip.querySelectorAll("[data-preset]")) {
      const active = btn.dataset.preset === spec.id;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-pressed", String(active));
    }

    resetScanResults();
    if (ocrReady && ocrClient.ready && tableReady && tableClient.ready) {
      runFullScan();
    } else {
      setStatus(
        `Loaded "${spec.label}". Click Download & Scan (~${PACK_TOTAL_MB} MB) to extract tables, Markdown, CSV, and JSON locally.`,
      );
    }
  }

  async function loadUploadedFile(file) {
    if (!file || !file.type.startsWith("image/")) {
      setStatus("Please choose a valid PNG, JPEG, or WebP document image.", "err");
      return;
    }
    const uploadDocSeq = docSeq;
    try {
      const bitmap = await createImageBitmap(file);
      if (uploadDocSeq !== docSeq) {
        bitmap?.close?.();
        return;
      }
      if (!bitmap || bitmap.width <= 0 || bitmap.height <= 0) {
        bitmap?.close?.();
        throw new Error("Decoded image has empty dimensions.");
      }
      const scale = Math.min(1, MAX_UPLOAD_SIDE / Math.max(bitmap.width, bitmap.height));
      const W = Math.max(32, Math.round(bitmap.width * scale));
      const H = Math.max(32, Math.round(bitmap.height * scale));

      runSeq++;
      docSeq++;
      ocrBusy = false;
      tableBusy = false;
      stopScanAnimation();

      sourceCanvas.width = W;
      sourceCanvas.height = H;
      // Composite transparent PNG uploads onto solid white so OCR & table-crop luma stay accurate
      sourceCtx.fillStyle = "#ffffff";
      sourceCtx.fillRect(0, 0, W, H);
      sourceCtx.drawImage(bitmap, 0, 0, W, H);
      bitmap.close?.();

      stageCanvas.width = W;
      stageCanvas.height = H;
      currentDocKey =
        file.name.replace(/\.[^.]+$/, "").replace(/[^a-z0-9_-]+/gi, "-").toLowerCase() ||
        "document";
      currentDocLabel = file.name;
      stageCanvas.setAttribute(
        "aria-label",
        `Uploaded local document: ${file.name} (${W}×${H} px)`,
      );
      docMeta.textContent = `${file.name} · ${W} × ${H}`;

      for (const btn of presetStrip.querySelectorAll("[data-preset]")) {
        btn.classList.remove("active");
        btn.setAttribute("aria-pressed", "false");
      }

      resetScanResults();
      if (ocrReady && ocrClient.ready && tableReady && tableClient.ready) {
        runFullScan();
      } else {
        setStatus(`Loaded "${file.name}" locally. Download the local models below to scan.`);
      }
    } catch (err) {
      if (uploadDocSeq === docSeq) {
        setStatus(`Could not decode uploaded image: ${err?.message || err}`, "err");
      }
    }
  }

  // ── Chained Two-Stage Inference Pipeline ──────────────────────────────────────────────────────

  async function runOcrOnly() {
    if (!ocrReady || !ocrClient.ready || anyBusy()) return;
    const seq = ++runSeq;
    const activeDocSeq = docSeq;
    ocrBusy = true;
    syncControls();
    startScanAnimation("Stage 1 · PP-OCRv5 Mobile reading text…");
    setStatus("Stage 1: Running PP-OCRv5 Mobile text detection + CTC recognition locally…");

    try {
      const bitmap = await createImageBitmap(sourceCanvas);
      if (seq !== runSeq || activeDocSeq !== docSeq) {
        bitmap.close?.();
        return;
      }
      const res = await ocrClient.recognize(bitmap, {
        limit: 960,
        maxLines: 100,
        detThresh: 0.3,
        boxThresh: 0.5,
        unclipRatio: 1.5,
        minRecScore: 0.3,
      });
      if (seq !== runSeq || activeDocSeq !== docSeq) return;
      lastOcrRes = res;
      ocrBusy = false;
      stopScanAnimation();
      rebuildDocument();
      setStatus(
        `Stage 1 OCR complete: ${res.lines.length} text boxes in ${res.totalMs} ms (det ${res.detMs} ms + rec ${res.recMs} ms).`,
        "ok",
      );
    } catch (err) {
      ocrReady = ocrReady && ocrClient.ready;
      if (seq === runSeq && activeDocSeq === docSeq) {
        const recovery = !ocrClient.ready
          ? " Worker terminated — click Release from memory and reload Stage 1 above."
          : "";
        setStatus(`Stage 1 OCR failed: ${err?.message || err}.${recovery}`, "err");
      }
    } finally {
      if (seq === runSeq) {
        ocrBusy = false;
        stopScanAnimation();
        drawStage();
        syncControls();
      }
    }
  }

  // Run Stage 2 Table Transformer Structure v1.1-all on the detected table ROI when a full-page
  // document contains a distinct ruled table region, then translate boxes back to page coordinates.
  async function recognizeTableOnSource() {
    const W = sourceCanvas.width || PRESET_WIDTH;
    const H = sourceCanvas.height || PRESET_HEIGHT;
    const imgData = sourceCtx.getImageData(0, 0, W, H);
    const crop = detectTableCropRegion(imgData.data, W, H);

    let dataUrl;
    let offsetX = 0;
    let offsetY = 0;
    if (crop) {
      const roi = document.createElement("canvas");
      roi.width = crop.width;
      roi.height = crop.height;
      roi.getContext("2d").drawImage(
        sourceCanvas,
        crop.x,
        crop.y,
        crop.width,
        crop.height,
        0,
        0,
        crop.width,
        crop.height,
      );
      dataUrl = roi.toDataURL("image/png");
      offsetX = crop.x;
      offsetY = crop.y;
    } else {
      dataUrl = sourceCanvas.toDataURL("image/png");
    }

    const res = await tableClient.recognize(dataUrl, 0.25);
    if (!offsetX && !offsetY) return res;
    return {
      ...res,
      crop,
      parts: (res.parts || []).map((p) => ({
        ...p,
        box: {
          xmin: p.box.xmin + offsetX,
          ymin: p.box.ymin + offsetY,
          xmax: p.box.xmax + offsetX,
          ymax: p.box.ymax + offsetY,
        },
      })),
    };
  }

  async function runTableOnly() {
    if (!tableReady || !tableClient.ready || anyBusy()) return;
    const seq = ++runSeq;
    const activeDocSeq = docSeq;
    tableBusy = true;
    syncControls();
    startScanAnimation("Stage 2 · Table Transformer parsing grid…");
    setStatus("Stage 2: Running Table Transformer Structure v1.1-all locally…");

    try {
      const res = await recognizeTableOnSource();
      if (seq !== runSeq || activeDocSeq !== docSeq) return;
      lastTableRes = res;
      tableBusy = false;
      stopScanAnimation();
      rebuildDocument();
      const rows = currentDoc?.table?.rows?.length ?? 0;
      const cols = currentDoc?.table?.cols?.length ?? 0;
      setStatus(
        `Stage 2 Table Grid complete: detected ${rows} × ${cols} structure (${res.parts.length} raw DETR boxes) in ${res.ms} ms.`,
        "ok",
      );
    } catch (err) {
      tableReady = tableReady && tableClient.ready;
      if (seq === runSeq && activeDocSeq === docSeq) {
        const recovery = !tableClient.ready
          ? " Worker terminated — click Release from memory and reload Stage 2 above."
          : "";
        setStatus(`Stage 2 Table Grid failed: ${err?.message || err}.${recovery}`, "err");
      }
    } finally {
      if (seq === runSeq) {
        tableBusy = false;
        stopScanAnimation();
        drawStage();
        syncControls();
      }
    }
  }

  async function runFullScan() {
    if (!ocrReady || !ocrClient.ready || !tableReady || !tableClient.ready || anyBusy()) return;
    const seq = ++runSeq;
    const activeDocSeq = docSeq;
    ocrBusy = true;
    syncControls();
    startScanAnimation("Stage 1/2 · PP-OCRv5 Mobile reading text…");
    setStatus("Stage 1/2: Running PP-OCRv5 Mobile text detection + CTC recognition…");

    try {
      const bitmap = await createImageBitmap(sourceCanvas);
      if (seq !== runSeq || activeDocSeq !== docSeq) {
        bitmap.close?.();
        return;
      }
      const ocrRes = await ocrClient.recognize(bitmap, {
        limit: 960,
        maxLines: 100,
        detThresh: 0.3,
        boxThresh: 0.5,
        unclipRatio: 1.5,
        minRecScore: 0.3,
      });
      if (seq !== runSeq || activeDocSeq !== docSeq) return;

      lastOcrRes = ocrRes;
      ocrBusy = false;

      // If Stage 2 was released during Stage 1, preserve and render the completed OCR output cleanly.
      if (!tableReady || !tableClient.ready) {
        stopScanAnimation();
        rebuildDocument();
        setStatus(
          `Stage 1 OCR complete (${ocrRes.lines.length} boxes in ${ocrRes.totalMs} ms); Stage 2 Table Transformer was released before grid parsing.`,
          "ok",
        );
        return;
      }

      tableBusy = true;
      syncControls();
      startScanAnimation("Stage 2/2 · Table Transformer parsing grid…");
      setStatus(
        `Stage 2/2: OCR recognized ${ocrRes.lines.length} boxes (${ocrRes.totalMs} ms) — parsing table structure…`,
      );

      const tableRes = await recognizeTableOnSource();
      if (seq !== runSeq || activeDocSeq !== docSeq) return;

      lastTableRes = tableRes;
      tableBusy = false;
      stopScanAnimation();
      rebuildDocument();

      const totalMs = ocrRes.totalMs + tableRes.ms;
      const rows = currentDoc?.table?.rows?.length ?? 0;
      const cols = currentDoc?.table?.cols?.length ?? 0;
      const srcNote = currentDoc?.table?.source === "fallback" ? " (geometric fallback)" : "";
      setStatus(
        `Scan complete for "${currentDocLabel}": ${ocrRes.lines.length} OCR boxes + ${rows}×${cols} table${srcNote} joined in ${totalMs} ms (${ocrRes.totalMs} ms OCR + ${tableRes.ms} ms Table · 0 bytes uploaded).`,
        "ok",
      );
    } catch (err) {
      ocrReady = ocrReady && ocrClient.ready;
      tableReady = tableReady && tableClient.ready;
      if (seq === runSeq && activeDocSeq === docSeq) {
        const crashed = !ocrClient.ready || !tableClient.ready;
        const recovery = crashed
          ? " A worker terminated unexpectedly — use Release from memory and reload above."
          : "";
        setStatus(`Local document scan failed: ${err?.message || err}.${recovery}`, "err");
      }
    } finally {
      if (seq === runSeq) {
        ocrBusy = false;
        tableBusy = false;
        stopScanAnimation();
        drawStage();
        syncControls();
      }
    }
  }

  // ── Shared Auto-Init Loaders (Exact Cache Keys — Zero Weight Duplication) ─────────────────────

  const ocrLoader = createModelLoader({
    mount: $("loader-ocr"),
    group: false,
    label: "PP-OCRv5 Mobile",
    model: {
      modelId: "PaddlePaddle/PP-OCRv5_mobile_det_onnx",
      runtime: "onnxruntime-web",
      dtype: "fp32",
      sizeMB: OCR_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => ocrClient.load(onProgress),
    dispose: () => ocrClient.dispose(),
    onReady: () => {
      ocrReady = true;
      ocrLoading = false;
      syncControls();
      if (pendingAction === "ocr" && !anyBusy()) {
        pendingAction = null;
        runOcrOnly();
      } else if (tableReady && tableClient.ready && !anyBusy()) {
        pendingAction = null;
        runFullScan();
      } else if (!anyBusy() && !packBusy) {
        setStatus(
          "Text recognition ready. Run Text only, or Download & Scan (~51.8 MB) for full table structure.",
        );
      }
    },
    onDispose: () => {
      ocrReady = false;
      ocrLoading = false;
      if (ocrBusy) {
        runSeq++;
        ocrBusy = false;
        stopScanAnimation();
        drawStage();
      }
      syncControls();
      if (!anyBusy()) {
        setStatus(
          "Text recognition model released from memory. Reload it below or click Download & Scan to run again.",
        );
      }
    },
    onError: (err) => {
      ocrReady = false;
      ocrLoading = false;
      pendingAction = null;
      setInlineProgress(null);
      syncControls();
      setStatus(`Text recognition model failed to load: ${err?.message || err}`, "err");
    },
  });

  const tableLoader = createModelLoader({
    mount: $("loader-table"),
    group: false,
    label: "Table Transformer v1.1",
    model: {
      modelId: "Xenova/table-transformer-structure-recognition-v1.1-all",
      runtime: "transformers.js",
      dtype: "q8",
      sizeMB: TABLE_SIZE_MB,
      requiresWebGPU: false,
    },
    load: (onProgress) => tableClient.load(onProgress),
    dispose: () => tableClient.dispose(),
    onReady: () => {
      tableReady = true;
      tableLoading = false;
      syncControls();
      if (pendingAction === "table" && !anyBusy()) {
        pendingAction = null;
        runTableOnly();
      } else if (ocrReady && ocrClient.ready && !anyBusy()) {
        pendingAction = null;
        runFullScan();
      } else if (!anyBusy() && !packBusy) {
        setStatus(
          "Table structure model ready. Run Table grid, or Download & Scan (~51.8 MB) for full OCR + table join.",
        );
      }
    },
    onDispose: () => {
      tableReady = false;
      tableLoading = false;
      if (tableBusy) {
        runSeq++;
        tableBusy = false;
        stopScanAnimation();
        drawStage();
      }
      syncControls();
      if (!anyBusy()) {
        setStatus(
          "Table structure model released from memory. Reload it below or click Download & Scan to parse tables again.",
        );
      }
    },
    onError: (err) => {
      tableReady = false;
      tableLoading = false;
      pendingAction = null;
      setInlineProgress(null);
      syncControls();
      setStatus(`Table structure model failed to load: ${err?.message || err}`, "err");
    },
  });

  let packBar = null;
  const packMount = document.querySelector("[data-model-pack]");
  if (packMount && typeof createModelPack === "function") {
    packBar = createModelPack({
      mount: packMount,
      loaders: [ocrLoader, tableLoader],
      title: `Document Scanner Models (~${PACK_TOTAL_MB} MB)`,
      description:
        "Downloads and initialises PP-OCRv5 Mobile (21.5 MB) and Table Transformer Structure v1.1 (30.3 MB) locally in WebAssembly.",
      tuckIndividual: true,
    });
    packBar.subscribe((snap) => {
      packBusy = snap?.state === "busy";
      if (packBusy) {
        const pct = Number.isFinite(snap?.progress?.percent) ? snap.progress.percent : null;
        setInlineProgress(
          pct != null ? pct / 100 : 0,
          snap?.progress?.indeterminate || pct == null,
        );
        if (pct != null) {
          setStatus(`Downloading & initialising local scanner models (${pct}%)…`);
        }
      } else if (!ocrLoading && !tableLoading) {
        setInlineProgress(null);
      }
      syncControls();
    });
  }

  ocrLoader?.subscribe?.((snap) => {
    ocrLoading = snap?.state === "downloading" || snap?.state === "initialising";
    if (ocrLoading && !packBusy) {
      const pct = Number.isFinite(snap?.progress?.percent) ? snap.progress.percent : null;
      setInlineProgress(pct != null ? pct / 100 : 0, pct == null);
      setStatus(
        pct != null
          ? `Downloading PP-OCRv5 Mobile (~${OCR_SIZE_MB} MB · ${pct}%)…`
          : `Initialising PP-OCRv5 Mobile (~${OCR_SIZE_MB} MB)…`,
      );
    } else if (!ocrLoading && !tableLoading && !packBusy) {
      setInlineProgress(null);
    }
    syncControls();
  });

  tableLoader?.subscribe?.((snap) => {
    tableLoading = snap?.state === "downloading" || snap?.state === "initialising";
    if (tableLoading && !packBusy) {
      const pct = Number.isFinite(snap?.progress?.percent) ? snap.progress.percent : null;
      setInlineProgress(pct != null ? pct / 100 : 0, pct == null);
      setStatus(
        pct != null
          ? `Downloading Table Transformer v1.1 (~${TABLE_SIZE_MB} MB · ${pct}%)…`
          : `Initialising Table Transformer v1.1 (~${TABLE_SIZE_MB} MB)…`,
      );
    } else if (!ocrLoading && !tableLoading && !packBusy) {
      setInlineProgress(null);
    }
    syncControls();
  });

  // ── UI Event Wiring ───────────────────────────────────────────────────────────────────────────

  // Build preset document switcher buttons cleanly via DOM APIs
  for (const preset of DOCUMENT_PRESETS) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "preset-btn";
    btn.dataset.preset = preset.id;
    btn.setAttribute("aria-pressed", "false");

    const title = document.createElement("strong");
    title.textContent = preset.shortLabel;
    btn.append(title);

    btn.addEventListener("click", () => selectPreset(preset.id));
    presetStrip.append(btn);
  }

  if (uploadBtn) uploadBtn.addEventListener("click", () => fileInput.click());
  fileInput.addEventListener("change", () => {
    const file = fileInput.files?.[0];
    if (file) loadUploadedFile(file);
    fileInput.value = "";
  });

  stageFrame.addEventListener("dragover", (e) => {
    e.preventDefault();
    stageFrame.dataset.dropHover = "true";
  });
  stageFrame.addEventListener("dragleave", () => {
    delete stageFrame.dataset.dropHover;
  });
  stageFrame.addEventListener("drop", (e) => {
    e.preventDefault();
    delete stageFrame.dataset.dropHover;
    const file = e.dataTransfer?.files?.[0];
    if (file) loadUploadedFile(file);
  });

  runFullBtn.addEventListener("click", async () => {
    if (ocrReady && ocrClient.ready && tableReady && tableClient.ready) {
      void runFullScan();
      return;
    }
    pendingAction = "full";
    if (packBar?.triggerPrimaryAction) {
      await waitForSettledCheck(packBar);
      if (ocrReady && ocrClient.ready && tableReady && tableClient.ready) {
        pendingAction = null;
        void runFullScan();
        return;
      }
      setStatus(`Starting local model download (~${PACK_TOTAL_MB} MB, cached for offline reuse)…`);
      setInlineProgress(0, true);
      await packBar.triggerPrimaryAction();
      return;
    }
    await Promise.all([
      ocrLoader?.triggerPrimaryAction?.(),
      tableLoader?.triggerPrimaryAction?.(),
    ]);
  });

  runOcrBtn.addEventListener("click", async () => {
    if (ocrReady && ocrClient.ready) {
      void runOcrOnly();
      return;
    }
    pendingAction = "ocr";
    if (ocrLoader?.triggerPrimaryAction) {
      await waitForSettledCheck(ocrLoader);
      if (ocrReady && ocrClient.ready) {
        pendingAction = null;
        void runOcrOnly();
        return;
      }
      setStatus(
        `Starting PP-OCRv5 Mobile download (~${OCR_SIZE_MB} MB, cached for offline reuse)…`,
      );
      setInlineProgress(0, true);
      await ocrLoader.triggerPrimaryAction();
    }
  });

  runTableBtn.addEventListener("click", async () => {
    if (tableReady && tableClient.ready) {
      void runTableOnly();
      return;
    }
    pendingAction = "table";
    if (tableLoader?.triggerPrimaryAction) {
      await waitForSettledCheck(tableLoader);
      if (tableReady && tableClient.ready) {
        pendingAction = null;
        void runTableOnly();
        return;
      }
      setStatus(
        `Starting Table Transformer v1.1 download (~${TABLE_SIZE_MB} MB, cached for offline reuse)…`,
      );
      setInlineProgress(0, true);
      await tableLoader.triggerPrimaryAction();
    }
  });

  if (mdCode && "value" in mdCode) {
    mdCode.addEventListener("input", () => {
      lastMarkdown = mdCode.value;
      syncControls();
    });
  }
  if (jsonCode && "value" in jsonCode) {
    jsonCode.addEventListener("input", () => {
      lastJson = jsonCode.value;
      syncControls();
    });
  }

  // Accessible switch toggles for canvas overlays
  const wireSwitch = (btn, getter, setter) => {
    btn.addEventListener("click", () => {
      const next = !getter();
      setter(next);
      btn.setAttribute("aria-checked", String(next));
      btn.classList.toggle("active", next);
      drawStage();
    });
  };
  wireSwitch(toggleOcrBtn, () => showOcrBoxes, (v) => {
    showOcrBoxes = v;
  });
  wireSwitch(toggleGridBtn, () => showTableGrid, (v) => {
    showTableGrid = v;
  });
  wireSwitch(toggleLinkBtn, () => showCrossLink, (v) => {
    showCrossLink = v;
  });

  threshInput.addEventListener("input", () => {
    tableThreshold = Number(threshInput.value);
    threshOut.textContent = tableThreshold.toFixed(2);
    if (lastOcrRes || lastTableRes) rebuildDocument();
  });

  // Bidirectional canvas pointer hover + click hit-testing
  function canvasCoordsFromEvent(e) {
    const rect = stageCanvas.getBoundingClientRect();
    if (!rect.width || !rect.height) return null;
    return {
      x: ((e.clientX - rect.left) / rect.width) * stageCanvas.width,
      y: ((e.clientY - rect.top) / rect.height) * stageCanvas.height,
    };
  }

  stageCanvas.addEventListener("pointermove", (e) => {
    if (!currentDoc || !showCrossLink) return;
    const pt = canvasCoordsFromEvent(e);
    if (!pt) return;
    const hit = hitTestElement(pt.x, pt.y, currentDoc);
    setHoveredElement(hit);
  });
  stageCanvas.addEventListener("pointerleave", () => {
    if (hoveredElement) setHoveredElement(null);
  });
  stageCanvas.addEventListener("click", (e) => {
    if (!currentDoc) return;
    const pt = canvasCoordsFromEvent(e);
    if (!pt) return;
    const hit = hitTestElement(pt.x, pt.y, currentDoc);
    toggleSelectedElement(hit, true);
  });

  // Accessible output format tablist with keyboard navigation
  const tabButtons = [...document.querySelectorAll('[role="tab"][data-tab]')];
  const tabPanels = [...document.querySelectorAll('[role="tabpanel"][data-panel]')];

  function activateTab(tabName) {
    for (const btn of tabButtons) {
      const active = btn.dataset.tab === tabName;
      btn.setAttribute("aria-selected", String(active));
      btn.tabIndex = active ? 0 : -1;
      btn.classList.toggle("active", active);
    }
    for (const panel of tabPanels) {
      panel.hidden = panel.dataset.panel !== tabName;
    }
  }

  tabButtons.forEach((btn, idx) => {
    btn.addEventListener("click", () => activateTab(btn.dataset.tab));
    btn.addEventListener("keydown", (e) => {
      let targetIdx = null;
      if (e.key === "ArrowRight") targetIdx = (idx + 1) % tabButtons.length;
      else if (e.key === "ArrowLeft") targetIdx = (idx - 1 + tabButtons.length) % tabButtons.length;
      else if (e.key === "Home") targetIdx = 0;
      else if (e.key === "End") targetIdx = tabButtons.length - 1;
      if (targetIdx !== null) {
        e.preventDefault();
        activateTab(tabButtons[targetIdx].dataset.tab);
        tabButtons[targetIdx].focus();
      }
    });
  });

  // Copy & Download actions
  const wireCopy = (btn, getter, label) => {
    btn.addEventListener("click", async () => {
      const content = getter();
      if (!content) return;
      try {
        await copyToClipboard(content);
        setStatus(`Copied ${label} to clipboard.`, "ok");
      } catch {
        setStatus(`Clipboard permission unavailable — select the ${label} block manually.`, "err");
      }
    });
  };
  wireCopy(copyMdBtn, () => lastMarkdown, "GitHub Markdown");
  wireCopy(copyCsvBtn, () => lastCsv, "CSV");
  wireCopy(copyJsonBtn, () => lastJson, "JSON");

  dlMdBtn.addEventListener("click", () => {
    if (!lastMarkdown) return;
    downloadTextFile(`${currentDocKey}.md`, lastMarkdown, "text/markdown;charset=utf-8");
    setStatus(`Downloaded ${currentDocKey}.md locally.`, "ok");
  });
  dlCsvBtn.addEventListener("click", () => {
    if (!lastCsv) return;
    downloadTextFile(`${currentDocKey}.csv`, lastCsv, "text/csv;charset=utf-8");
    setStatus(`Downloaded ${currentDocKey}.csv locally.`, "ok");
  });
  dlJsonBtn.addEventListener("click", () => {
    if (!lastJson) return;
    downloadTextFile(`${currentDocKey}.json`, lastJson, "application/json;charset=utf-8");
    setStatus(`Downloaded ${currentDocKey}.json locally.`, "ok");
  });

  // Clean worker & ObjectURL release on navigation/pagehide
  window.addEventListener("pagehide", () => {
    runSeq++;
    ocrBusy = false;
    tableBusy = false;
    stopScanAnimation();
    revokeAllDownloadUrls();
    ocrClient.dispose();
    tableClient.dispose();
  });

  // Boot with first high-DPI procedural document preset
  activateTab("table");
  selectPreset(DOCUMENT_PRESETS[0].id);
}
